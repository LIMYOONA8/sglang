#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <mflashkv/cuda.hpp>
#include <mflashkv/local_uapi.h>
#include <sys/ioctl.h>
#include <tvm/ffi/memory.h>

#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <string>
#include <unistd.h>

namespace sglang {
namespace {

namespace io = mflashkv::cuda;
using mflashkv::IoBatch, mflashkv::IoCode, mflashkv::IoRequest, mflashkv::IoStatus;
using tvm::ffi::TensorView;

static_assert(MFLASHKV_ABI == 6 && mflashkv::kBlockBytes == 4096);
static_assert(sizeof(IoBatch) == 40 && sizeof(IoRequest) == 24 && sizeof(IoStatus) == 64);

struct LocalLink : tvm::ffi::Object {
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("sgl.MFlashKVLocalLink", LocalLink, tvm::ffi::Object);
  static constexpr bool _type_mutable = true;
  io::IoLink link;
  int32_t gpu = -1;
  bool ready = false;
};

struct LinkRef : tvm::ffi::ObjectRef {
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NOTNULLABLE(LinkRef, tvm::ffi::ObjectRef, LocalLink);
  LinkRef() : ObjectRef(tvm::ffi::make_object<LocalLink>()) {}
};

LinkRef make_link() {
  return LinkRef{};
}

// An Exclusive claim consumes the QID even if we reject its buffer kind later.
int32_t query_hbm(const io::LocalLinkOptions& options) {
  mflashkv_local_claim query{};
  query.target.index = options.index;
  query.target.qid = options.qid;
  const int fd = ::open(options.target_device, O_RDWR | O_CLOEXEC);
  if (fd < 0) return -errno;
  const int rc = ::ioctl(fd, MFLASHKV_LOCAL_QUERY, &query) ? -errno : 0;
  if (::close(fd) && !rc) return -errno;
  if (rc) return rc;
  const auto& ep = query.target.endpoint;
  CHECK_HOST(ep.abi == MFLASHKV_ABI && ep.buffer_kind == MFLASHKV_BUFFER_HBM)
      << "MFlashKV requires an ABI-compatible Exclusive HBM target";
  CHECK_HOST(ep.nsid == 1 && ep.qid == options.qid && io::valid_queue_depth(ep.depth))
      << "Invalid MFlashKV queue geometry";
  return 0;
}

int32_t open_link(
    LinkRef ref,
    int32_t gpu,
    const std::string& target,
    uint32_t index,
    uint32_t qid,
    int64_t first,
    int64_t count,
    int64_t timeout_ns) {
  CHECK_HOST(ref->gpu == -1 && gpu >= 0 && index < MFLASHKV_MAX_TARGETS && qid > 0 && qid <= MFLASHKV_QPS)
      << "Invalid or reused MFlashKV link";
  CHECK_HOST(first >= 0 && count > 0 && timeout_ns > 0) << "Invalid MFlashKV range or timeout";
  io::LocalLinkOptions options{};
  options.gpu = gpu;
  options.target_device = target.c_str();
  options.index = index;
  options.qid = qid;
  options.first_block = first;
  options.block_count = count;
  options.timeout_ns = timeout_ns;
  if (const auto rc = query_hbm(options)) return rc;
  auto& link = ref->link;
  ref->gpu = gpu;
  if (const auto rc = io::open_local_link(options, &link)) return rc;
  io::LinkLifecycle state{};
  if (const auto rc = io::query_link_state(&link, &state)) return rc;
  const auto& nv = link.remote.nvme;
  CHECK_HOST(
      state == io::LinkLifecycle::Ready && link.transport == io::LinkTransport::Local && link.device && !link.context &&
      link.remote.memory.buffer_kind == MFLASHKV_BUFFER_HBM)
      << "MFlashKV Local HBM link is not ready";
  CHECK_HOST(
      nv.ssd_id == index && nv.nsid == 1 && nv.qid == qid && io::valid_queue_depth(nv.depth) &&
      nv.first_block == options.first_block && nv.block_count == options.block_count)
      << "MFlashKV opened a different queue or block range";
  ref->ready = true;
  return 0;
}

int32_t close_link(LinkRef ref) {
  ref->ready = false;
  return io::close_link(&ref->link);
}

int64_t capture_id(LinkRef ref) {
  CHECK_HOST(ref->ready) << "MFlashKV link is closed";
  const auto stream = host::LaunchKernel::resolve_device({kDLCUDA, ref->gpu});
  cudaStreamCaptureStatus status{};
  unsigned long long id = 0;
  const auto rc = cudaStreamGetCaptureInfo(stream, &status, &id);
  CHECK_HOST(rc == cudaSuccess && status == cudaStreamCaptureStatusActive) << "Expected active MFlashKV capture";
  return static_cast<int64_t>(id);
}

// Matches the int64 device report returned by MFlashKVRuntime.complete.
struct BatchReport {
  int64_t success, index, block, code, sct, sc, fault, count;
};
static_assert(sizeof(BatchReport) == 8 * sizeof(int64_t));

// The first invalid row suppresses the whole batch, including otherwise valid
// earlier waves. Addresses always point into the runtime's staging allocation.
__global__ void prepare_batch(
    io::DeviceLink* link,
    const int64_t* __restrict__ blocks,
    const int32_t* __restrict__ count,
    const int32_t* __restrict__ enabled,
    uint8_t* pages,
    IoRequest* items,
    IoStatus* results,
    IoBatch* batch,
    uint32_t* issued,
    BatchReport* report,
    uint32_t capacity) {
  __shared__ uint32_t invalid;
  const bool active = *enabled == 1;
  const uint32_t n = active ? static_cast<uint32_t>(*count) : 0;
  if (threadIdx.x == 0) invalid = capacity;
  __syncthreads();
  if (n <= capacity) {
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
      const auto block = static_cast<uint64_t>(blocks[i]);
      if (block >= link->remote.nvme.block_count) atomicMin(&invalid, i);
      items[i] = {block, pages + static_cast<uint64_t>(i) * mflashkv::kBlockBytes, 0};
      results[i] = {};
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const bool valid = active && n <= capacity && invalid == capacity && !link->state.fault;
    *issued = valid ? n : 0;
    *batch = {link, {items, issued, capacity}, results};
    *report = {
        0,
        invalid == capacity ? -1 : static_cast<int64_t>(invalid),
        invalid == capacity ? -1 : blocks[invalid],
        static_cast<int64_t>(IoCode::NotCompleted),
        0,
        0,
        link->state.fault,
        valid ? static_cast<int64_t>(n) : -1};
  }
}

__global__ void check_batch(const IoBatch* batch, BatchReport* report) {
  __shared__ uint32_t first_error;
  const auto n = *batch->requests.count;
  if (threadIdx.x == 0) first_error = n;
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    if (batch->results[i].code != IoCode::Success) atomicMin(&first_error, i);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    // A CQ acknowledgement can fault after all per-request results succeeded.
    report->fault = static_cast<const io::DeviceLink*>(batch->link)->state.fault;
    if (first_error < n) {
      const auto& status = batch->results[first_error];
      report->index = first_error;
      report->block = batch->requests.items[first_error].block_id;
      report->code = static_cast<int64_t>(status.code);
      report->sct = status.nvme_sct;
      report->sc = status.nvme_sc;
    } else if (report->count >= 0 && !report->fault) {
      report->success = 1;
      report->code = static_cast<int64_t>(IoCode::Success);
    }
  }
}

void check_batch_workspace(TensorView batch, TensorView report, DLDevice device) {
  using namespace host;
  TensorMatcher({sizeof(IoBatch)}).with_dtype<uint8_t>().with_device(device).verify(batch);
  TensorMatcher({8}).with_dtype<int64_t>().with_device(device).verify(report);
  CHECK_HOST(
      reinterpret_cast<uintptr_t>(batch.data_ptr()) % alignof(IoBatch) == 0 &&
      reinterpret_cast<uintptr_t>(report.data_ptr()) % alignof(BatchReport) == 0)
      << "Misaligned MFlashKV batch or report";
}

int32_t submit(
    LinkRef ref,
    bool write,
    TensorView blocks,
    TensorView count,
    TensorView enabled,
    TensorView pages,
    TensorView requests,
    TensorView results,
    TensorView batch,
    TensorView issued,
    TensorView report) {
  using namespace host;
  CHECK_HOST(ref->ready) << "MFlashKV link is closed";
  const DLDevice device{kDLCUDA, ref->gpu};
  auto capacity = SymbolicSize{"capacity"};
  TensorMatcher({capacity}).with_dtype<int64_t>().with_device(device).verify(blocks);
  CHECK_HOST(capacity.unwrap() > 0 && capacity.unwrap() <= INT32_MAX) << "Invalid MFlashKV capacity";
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(count).verify(enabled).verify(issued);
  TensorMatcher({capacity, mflashkv::kBlockBytes}).with_dtype<uint8_t>().with_device(device).verify(pages);
  TensorMatcher({capacity, sizeof(IoRequest)}).with_dtype<uint8_t>().with_device(device).verify(requests);
  TensorMatcher({capacity, sizeof(IoStatus)}).with_dtype<uint8_t>().with_device(device).verify(results);
  check_batch_workspace(batch, report, device);
  CHECK_HOST(
      reinterpret_cast<uintptr_t>(results.data_ptr()) % alignof(IoStatus) == 0 &&
      reinterpret_cast<uintptr_t>(requests.data_ptr()) % alignof(IoRequest) == 0)
      << "Misaligned MFlashKV workspace";
  auto* descriptor = static_cast<IoBatch*>(batch.data_ptr());
  const auto stream = LaunchKernel::resolve_device(device);
  LaunchKernel(1, 256, stream)(
      prepare_batch,
      ref->link.device,
      static_cast<const int64_t*>(blocks.data_ptr()),
      static_cast<const int32_t*>(count.data_ptr()),
      static_cast<const int32_t*>(enabled.data_ptr()),
      static_cast<uint8_t*>(pages.data_ptr()),
      static_cast<IoRequest*>(requests.data_ptr()),
      static_cast<IoStatus*>(results.data_ptr()),
      descriptor,
      static_cast<uint32_t*>(issued.data_ptr()),
      static_cast<BatchReport*>(report.data_ptr()),
      static_cast<uint32_t>(capacity.unwrap()));
  return io::submit_batches(descriptor, 1, stream, write ? mflashkv::Operation::Write : mflashkv::Operation::Read);
}

int32_t finish(LinkRef ref, TensorView batch, TensorView report) {
  using namespace host;
  CHECK_HOST(ref->ready) << "MFlashKV link is closed";
  const DLDevice device{kDLCUDA, ref->gpu};
  check_batch_workspace(batch, report, device);
  const auto* descriptor = static_cast<const IoBatch*>(batch.data_ptr());
  const auto stream = LaunchKernel::resolve_device(device);
  if (const auto rc = io::finish_batches(descriptor, 1, stream)) return rc;
  LaunchKernel(1, 256, stream)(check_batch, descriptor, static_cast<BatchReport*>(report.data_ptr()));
  return 0;
}

}  // namespace
}  // namespace sglang
