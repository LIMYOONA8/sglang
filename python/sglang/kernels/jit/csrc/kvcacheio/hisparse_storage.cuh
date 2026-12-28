#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <initializer_list>

namespace sglang {

namespace hisparse_storage {

// Keep in sync with HiSparseStorageMap. A block number is relative to the link.
struct Entry {
  int64_t base_block, block_count, generation, row_limit, published_rows, state;
};
static_assert(sizeof(Entry) == 6 * sizeof(int64_t));
constexpr int64_t kActive = 2;
constexpr int64_t kError = 3;

struct Geometry {
  int64_t rows_per_group;  // Logical rows per group, one for multi-block rows.
  int64_t blocks_per_group;
  int64_t row_bytes;
  int64_t capacity;

  __device__ bool valid(const Entry& e, int64_t generation) const {
    return e.state == kActive && generation > 0 && e.generation == generation && e.base_block >= 0 &&
           e.block_count > 0 && e.block_count <= capacity && e.base_block <= capacity - e.block_count &&
           e.row_limit > 0 && (e.row_limit - 1) / rows_per_group < e.block_count / blocks_per_group &&
           e.published_rows >= 0 && e.published_rows <= e.row_limit;
  }
};

template <typename Index>
__global__ void resolve(
    const Entry* table,
    int64_t slots,
    int64_t layers,
    int64_t layer,
    Geometry geometry,
    const Index* indices,
    const int64_t* generations,
    const int32_t* real,
    const int64_t* rows,
    const int32_t* counts,
    int64_t width,
    bool write,
    int64_t* blocks,
    int32_t* offsets,
    bool* success) {
  const int64_t b = blockIdx.x;
  const bool valid_batch = *real >= 0 && *real <= gridDim.x;
  const bool padding = valid_batch && b >= *real;
  const int64_t slot = padding ? -1 : indices[b];
  const auto n = padding ? 0 : counts[b];
  const bool in_range = valid_batch && slot >= 0 && slot < slots && n >= 0 && n <= width;
  const Entry e = in_range ? table[slot * layers + layer] : Entry{};
  const bool valid = in_range && geometry.valid(e, generations[b]);
  const auto limit = write ? e.row_limit : e.published_rows;
  bool ok = padding || valid;
  for (int64_t i = threadIdx.x; i < width; i += blockDim.x) {
    const int64_t idx = b * width + i;
    const int64_t row = valid && i < n ? rows[idx] : -1;
    const bool selected = row >= 0 && row < limit && (!write || row >= e.published_rows);
    ok &= i >= n || selected;
    blocks[idx] = selected ? e.base_block + row / geometry.rows_per_group * geometry.blocks_per_group : -1;
    offsets[idx] = selected ? (row % geometry.rows_per_group) * geometry.row_bytes : 0;
  }
  const bool accepted = __syncthreads_and(ok);
  if (!accepted) {
    for (int64_t i = threadIdx.x; i < width; i += blockDim.x) {
      blocks[b * width + i] = -1;
      offsets[b * width + i] = 0;
    }
  }
  if (threadIdx.x == 0) success[b] = accepted;
}

// One writer per real slot. An out-of-order completion cannot skip a gap.
template <typename Index>
__global__ void publish(
    Entry* table,
    int64_t slots,
    int64_t layers,
    int64_t layer,
    Geometry geometry,
    const Index* indices,
    const int64_t* generations,
    const int32_t* real,
    const int64_t* starts,
    const int64_t* ends,
    const bool* completed,
    bool* success,
    int64_t batch) {
  const int64_t b = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= batch) return;
  success[b] = false;
  if (*real < 0 || *real > batch) return;
  if (b >= *real) {
    success[b] = true;
    return;
  }
  const int64_t slot = indices[b];
  if (slot < 0 || slot >= slots) return;
  auto& e = table[slot * layers + layer];
  if (!geometry.valid(e, generations[b]) || starts[b] != e.published_rows || ends[b] <= starts[b] ||
      ends[b] > e.row_limit || (ends[b] != e.row_limit && ends[b] % geometry.rows_per_group != 0))
    return;
  if (!completed[b]) {
    e.state = kError;
    return;
  }
  e.published_rows = ends[b];
  success[b] = true;
}

using tvm::ffi::TensorView;

// Compare contiguous byte ranges so adjacent slices of a shared workspace remain valid.
struct ByteRange {
  uintptr_t begin, end;

  ByteRange(const TensorView& view)
      : begin(reinterpret_cast<uintptr_t>(view.data_ptr())), end(begin + view.numel() * (view.dtype().bits / 8)) {}
};

inline void check_workspace(std::initializer_list<ByteRange> outputs, std::initializer_list<ByteRange> inputs) {
  auto check = [](ByteRange a, ByteRange b) {
    CHECK_HOST(a.begin == a.end || b.begin == b.end || a.end <= b.begin || b.end <= a.begin)
        << "HiSparse storage buffers overlap";
  };
  for (auto out = outputs.begin(); out != outputs.end(); ++out) {
    for (auto prev = outputs.begin(); prev != out; ++prev)
      check(*out, *prev);
    for (auto input : inputs)
      check(*out, input);
  }
}

template <typename Index>
Geometry check_inputs(
    TensorView table,
    int64_t layer,
    int64_t row_bytes,
    int64_t capacity,
    TensorView indices,
    TensorView generations,
    TensorView real,
    TensorView success,
    host::SymbolicDevice& device,
    host::SymbolicSize& B) {
  using namespace host;
  device.set_options<kDLGPU>();
  auto S = SymbolicSize{"slots"};
  auto L = SymbolicSize{"layers"};
  TensorMatcher({S, L, 6}).with_dtype<int64_t>().with_device(device).verify(table);
  TensorMatcher({B}).with_dtype<Index>().with_device(device).verify(indices);
  TensorMatcher({B}).with_dtype<int64_t>().with_device(device).verify(generations);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(real);
  const auto boolean = DLDataType{kDLBool, 8, 1};
  TensorMatcher({B}).with_dtype(boolean).with_device(device).verify(success);
  CHECK_HOST(layer >= 0 && layer < L.unwrap() && row_bytes > 0 && capacity > 0 && B.unwrap() <= INT32_MAX)
      << "Invalid HiSparse storage geometry";
  return {row_bytes > 4096 ? 1 : 4096 / row_bytes, 1 + (row_bytes - 1) / 4096, row_bytes, capacity};
}

template <typename Index>
void resolve_rows(
    TensorView table,
    int64_t layer,
    int64_t row_bytes,
    int64_t capacity,
    TensorView indices,
    TensorView generations,
    TensorView real,
    TensorView rows,
    TensorView counts,
    TensorView blocks,
    TensorView offsets,
    TensorView success,
    bool write) {
  using namespace host;
  auto device = SymbolicDevice{};
  auto B = SymbolicSize{"batch"};
  const auto geometry =
      check_inputs<Index>(table, layer, row_bytes, capacity, indices, generations, real, success, device, B);
  auto W = SymbolicSize{"width"};
  TensorMatcher({B, W}).with_dtype<int64_t>().with_device(device).verify(rows).verify(blocks);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(counts);
  TensorMatcher({B, W}).with_dtype<int32_t>().with_device(device).verify(offsets);
  if (!B.unwrap()) return;
  check_workspace({blocks, offsets, success}, {table, indices, generations, real, rows, counts});
  LaunchKernel(B.unwrap(), 256, table.device())(
      resolve<Index>,
      static_cast<const Entry*>(table.data_ptr()),
      table.size(0),
      table.size(1),
      layer,
      geometry,
      static_cast<const Index*>(indices.data_ptr()),
      static_cast<const int64_t*>(generations.data_ptr()),
      static_cast<const int32_t*>(real.data_ptr()),
      static_cast<const int64_t*>(rows.data_ptr()),
      static_cast<const int32_t*>(counts.data_ptr()),
      int64_t(W.unwrap()),
      write,
      static_cast<int64_t*>(blocks.data_ptr()),
      static_cast<int32_t*>(offsets.data_ptr()),
      static_cast<bool*>(success.data_ptr()));
}

template <typename Index>
void publish_rows(
    TensorView table,
    int64_t layer,
    int64_t row_bytes,
    int64_t capacity,
    TensorView indices,
    TensorView generations,
    TensorView real,
    TensorView starts,
    TensorView ends,
    TensorView completed,
    TensorView success) {
  using namespace host;
  auto device = SymbolicDevice{};
  auto B = SymbolicSize{"batch"};
  const auto geometry =
      check_inputs<Index>(table, layer, row_bytes, capacity, indices, generations, real, success, device, B);
  TensorMatcher({B}).with_dtype<int64_t>().with_device(device).verify(starts).verify(ends);
  TensorMatcher({B}).with_dtype(DLDataType{kDLBool, 8, 1}).with_device(device).verify(completed);
  const int64_t batch = B.unwrap();
  if (!batch) return;
  check_workspace({table, success}, {indices, generations, real, starts, ends, completed});
  LaunchKernel((batch + 255) / 256, 256, table.device())(
      publish<Index>,
      static_cast<Entry*>(table.data_ptr()),
      table.size(0),
      table.size(1),
      layer,
      geometry,
      static_cast<const Index*>(indices.data_ptr()),
      static_cast<const int64_t*>(generations.data_ptr()),
      static_cast<const int32_t*>(real.data_ptr()),
      static_cast<const int64_t*>(starts.data_ptr()),
      static_cast<const int64_t*>(ends.data_ptr()),
      static_cast<const bool*>(completed.data_ptr()),
      static_cast<bool*>(success.data_ptr()),
      batch);
}
}  // namespace hisparse_storage
}  // namespace sglang
