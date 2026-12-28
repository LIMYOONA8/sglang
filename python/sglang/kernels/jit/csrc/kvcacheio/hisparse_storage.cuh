#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/deepseek_v4/kvcacheio.cuh>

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

struct Segment {
  uint8_t* base;
  int64_t page_stride, slot_stride, bytes;
};

template <typename Index>
struct Transfer {
  const Index* slots;
  const int64_t* page_ids;
  const int32_t* offsets;
  const int32_t* counts;
  const int32_t* real;
  bool* success;
  uint8_t* pages;
  int64_t width, slot_count, page_count, row_bytes, page_slots;
};

// Validate the whole request before any segment can mutate its destination.
template <typename Index>
__global__ void check_transfer(Transfer<Index> t) {
  const int64_t b = blockIdx.x;
  const bool valid = *t.real >= 0 && *t.real <= gridDim.x;
  const bool padding = valid && b >= *t.real;
  const int64_t n = valid && !padding ? t.counts[b] : 0;
  const int64_t span = 1 + (t.row_bytes - 1) / 4096;
  bool ok = valid && (padding || t.success[b]) && n >= 0 && n <= t.width;
  for (int64_t i = threadIdx.x; ok && i < n; i += blockDim.x) {
    const int64_t j = b * t.width + i;
    const int64_t offset = t.offsets[j];
    ok = t.slots[j] >= 0 && t.slots[j] < t.slot_count && t.page_ids[j] >= 0 && t.page_ids[j] <= t.page_count - span &&
         offset >= 0 && (offset == 0 || (offset <= 4096 - t.row_bytes && offset % t.row_bytes == 0));
  }
  const bool accepted = __syncthreads_and(ok);
  if (threadIdx.x == 0) t.success[b] = accepted;
}

template <typename Index>
__global__ void clear_groups(Transfer<Index> t) {
  const int64_t j = blockIdx.x;
  const int64_t b = j / t.width;
  if (b >= *t.real || !t.success[b] || j % t.width >= t.counts[b] || t.offsets[j] != 0) return;
  auto* dst = reinterpret_cast<int32_t*>(t.pages + t.page_ids[j] * 4096);
  const int64_t words = (1 + (t.row_bytes - 1) / 4096) * 1024;
  for (int64_t i = threadIdx.x; i < words; i += blockDim.x)
    dst[i] = 0;
}

template <bool Pack>
__device__ void copy_bytes(uint8_t* kv, uint8_t* staging, int64_t bytes) {
  auto* src = Pack ? kv : staging;
  auto* dst = Pack ? staging : kv;
  if ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) | bytes) % 8 == 0) {
    for (int64_t i = threadIdx.x; i < bytes / 8; i += blockDim.x)
      reinterpret_cast<int64_t*>(dst)[i] = reinterpret_cast<const int64_t*>(src)[i];
  } else {
    for (int64_t i = threadIdx.x; i < bytes; i += blockDim.x)
      dst[i] = src[i];
  }
}

template <typename Index, bool Pack>
__global__ void transfer(Transfer<Index> t, Segment first, Segment second, int64_t start, bool paged) {
  const int64_t j = blockIdx.x;
  const int64_t b = j / t.width;
  if (b >= *t.real || !t.success[b] || j % t.width >= t.counts[b]) return;
  const int64_t slot = t.slots[j];
  auto* staging = t.pages + t.page_ids[j] * 4096 + t.offsets[j] + start;
  if (paged) {
    const auto ptrs = device::hisparse::get_pointer_paged(first.base, static_cast<int32_t>(slot));
    copy_bytes<Pack>(reinterpret_cast<uint8_t*>(ptrs.value_ptr), staging, first.bytes);
    copy_bytes<Pack>(reinterpret_cast<uint8_t*>(ptrs.scale_ptr), staging + first.bytes, second.bytes);
    return;
  }
  const auto page = slot / t.page_slots;
  const auto row = slot % t.page_slots;
  copy_bytes<Pack>(first.base + page * first.page_stride + row * first.slot_stride, staging, first.bytes);
  if (second.base)
    copy_bytes<Pack>(
        second.base + page * second.page_stride + row * second.slot_stride, staging + first.bytes, second.bytes);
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

template <typename Index, bool Pack>
void transfer_rows(
    TensorView first,
    tvm::ffi::Optional<TensorView> second,
    TensorView pages,
    TensorView slots,
    TensorView page_ids,
    TensorView offsets,
    TensorView counts,
    TensorView real,
    TensorView success,
    int64_t row_bytes,
    int64_t start,
    bool initialize) {
  using namespace host;
  auto device_id = SymbolicDevice{};
  device_id.set_options<kDLGPU>();
  auto B = SymbolicSize{"batch"};
  auto W = SymbolicSize{"width"};
  auto P = SymbolicSize{"pool pages"};
  auto S = SymbolicSize{"page slots"};
  TensorMatcher({B, W}).with_dtype<Index>().with_device(device_id).verify(slots);
  TensorMatcher({B, W}).with_dtype<int64_t>().with_device(device_id).verify(page_ids);
  TensorMatcher({B, W}).with_dtype<int32_t>().with_device(device_id).verify(offsets);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device_id).verify(counts);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device_id).verify(real);
  TensorMatcher({B}).with_dtype(DLDataType{kDLBool, 8, 1}).with_device(device_id).verify(success);
  TensorMatcher({-1, 4096}).with_dtype<uint8_t>().with_device(device_id).verify(pages);
  CHECK_HOST(reinterpret_cast<uintptr_t>(pages.data_ptr()) % 4 == 0) << "Unaligned HiSparse staging pages";
  auto segment = [&](TensorView view) {
    TensorMatcher({P, S, -1}).with_strides({-1, -1, 1}).with_dtype<uint8_t>().with_device(device_id).verify(view);
    CHECK_HOST(
        view.size(0) > 0 && view.size(1) > 0 && view.size(2) > 0 &&
        (view.size(1) == 1 || view.stride(1) >= view.size(2)) &&
        (view.size(0) == 1 || view.stride(0) >= (view.size(1) - 1) * view.stride(1) + view.size(2)))
        << "Invalid HiSparse segment strides";
    return Segment{static_cast<uint8_t*>(view.data_ptr()), view.stride(0), view.stride(1), view.size(2)};
  };
  const auto a = segment(first);
  const auto z = second.has_value() ? segment(second.value()) : Segment{};
  CHECK_HOST(
      start >= 0 && start < row_bytes && a.bytes <= row_bytes - start && z.bytes <= row_bytes - start - a.bytes &&
      B.unwrap() <= INT32_MAX && W.unwrap() <= INT32_MAX && B.unwrap() * W.unwrap() <= INT32_MAX)
      << "Invalid HiSparse transfer dimensions";
  if (!B.unwrap()) return;
  if (start == 0) {
    if constexpr (Pack) {
      check_workspace({pages, success}, {slots, page_ids, offsets, counts, real});
    } else {
      check_workspace({success}, {pages, slots, page_ids, offsets, counts, real});
    }
  }
  const Transfer<Index> t{
      static_cast<const Index*>(slots.data_ptr()),
      static_cast<const int64_t*>(page_ids.data_ptr()),
      static_cast<const int32_t*>(offsets.data_ptr()),
      static_cast<const int32_t*>(counts.data_ptr()),
      static_cast<const int32_t*>(real.data_ptr()),
      static_cast<bool*>(success.data_ptr()),
      static_cast<uint8_t*>(pages.data_ptr()),
      slots.size(1),
      first.size(0) * first.size(1),
      pages.size(0),
      row_bytes,
      first.size(1)};
  if (start == 0) LaunchKernel(B.unwrap(), 128, pages.device())(check_transfer<Index>, t);
  if (!W.unwrap()) return;
  const auto grid = B.unwrap() * W.unwrap();
  if (Pack && initialize && start == 0) LaunchKernel(grid, 256, pages.device())(clear_groups<Index>, t);
  using namespace device::hisparse;
  const bool paged = t.page_slots == kPageSize && t.slot_count <= INT32_MAX && a.bytes == kValueBytes &&
                     z.bytes == kScaleBytes && a.page_stride == kPageBytes && z.page_stride == kPageBytes &&
                     a.slot_stride == kValueBytes && z.slot_stride == kScaleBytes && z.base == a.base + kScaleOffset;
  LaunchKernel(grid, 128, pages.device())(transfer<Index, Pack>, t, a, z, start, paged);
}
}  // namespace hisparse_storage
}  // namespace sglang
