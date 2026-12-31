"""Compile device templates from this checkout without a GPU. Does not build host FFI."""

import argparse
import ctypes as ct
import ctypes.util
import os
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--arch", nargs="+", default=["sm_90"])
parser.add_argument("--libnvrtc", help="Explicit libnvrtc.so path on Linux")
args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = ""
TOOLS = Path(__file__).resolve().parent
JIT = (
    Path(os.environ.get("HISPARSE_REPO", TOOLS.parent / "sglang"))
    / "python/sglang/kernels/jit"
)
source = (JIT / "csrc/kvcacheio/hisparse.cuh").read_text(encoding="utf-8")
c4 = (JIT / "include/sgl_kernel/deepseek_v4/kvcacheio.cuh").read_text(encoding="utf-8")


def section(first, after):
    start = source.index(first)
    return source[start : source.index(after, start)]


# Standalone NVRTC has no system headers. Provide the integer aliases and two
# helpers required by the C4 header, and exclude the CPU-only TVM launchers.
unit = """
using int16_t = short;
using int32_t = int;
using int64_t = long long;
using uint32_t = unsigned int;
using uint64_t = unsigned long long;
#define SGL_DEVICE __device__ __forceinline__
namespace sglang {
namespace host {
__device__ constexpr int64_t div_ceil(int64_t n, int64_t d) { return (n + d - 1) / d; }
}
namespace device::pointer {
SGL_DEVICE void* offset(void* p, int64_t n) { return static_cast<char*>(p) + n; }
}
}
"""
unit += c4[c4.index("namespace sglang {") :]
unit += section(
    "namespace sglang {", "template <int BLOCK_SIZE>\n__global__ __launch_bounds__"
)
unit += section(
    "__device__ __forceinline__ int warp_inclusive_scan",
    "template <\n    int BLOCK_SIZE,\n    int NUM_TOP_K,\n    int HOT_BUFFER_SIZE,\n    bool IsMLA,\n    bool IsDsv4Layout,\n    int SPARSE_BLOCK_SIZE,\n    bool TopKIsBlocks,\n    bool RecordMissPlan,\n    bool SkipIO,\n    bool PassThroughDeviceLocs,\n    bool LateBoundHostBase>",
)
unit += section(
    "template <typename ReqT>\n__global__ void commit_hisparse",
    "template <typename ReqT>\nvoid commit_hisparse",
)
unit += "\n}\n"

dll = TOOLS / ".deps/nvidia/cuda_nvrtc/bin/nvrtc64_120_0.dll"
if os.name == "nt":
    dll_dir = os.add_dll_directory(str(dll.parent))
    builtins = ct.WinDLL(str(dll.with_name("nvrtc-builtins64_129.dll")))
    lib = ct.WinDLL(str(dll))
else:
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    candidates = [cuda / folder / "libnvrtc.so" for folder in ("lib64", "lib")]
    for entry in sys.path:
        for package in ("nvidia/cu13", "nvidia/cuda_nvrtc", "nvidia/cu12"):
            candidates.extend(
                sorted((Path(entry) / package / "lib").glob("libnvrtc.so*"))
            )
    toolkit_lib = next((str(p) for p in candidates if p.is_file()), None)
    lib = ct.CDLL(
        args.libnvrtc or toolkit_lib or ct.util.find_library("nvrtc") or "libnvrtc.so"
    )


def check(result):
    if result:
        lib.nvrtcGetErrorString.restype = ct.c_char_p
        raise RuntimeError(lib.nvrtcGetErrorString(result))


expressions = [
    "sglang::load_cache_to_device_buffer_kernel<256,4,4,true,false,1,false,true,true,false,false,int32_t,int64_t,true>",
    "sglang::load_cache_to_device_buffer_kernel<256,2,4,true,false,2,true,true,true,false,false,int32_t,int64_t,true>",
    "sglang::load_cache_to_device_buffer_kernel<256,2,4,true,false,1,false,true,true,false,false,int64_t,int32_t,true>",
    "sglang::load_cache_to_device_buffer_kernel<960,2048,4096,true,false,1,false,true,true,false,false,int32_t,int64_t,true>",
    "sglang::load_cache_to_device_buffer_kernel<960,16,4096,true,false,128,true,true,true,false,false,int64_t,int64_t,true>",
    "sglang::load_cache_to_device_buffer_kernel<256,4,4,true,false,1,false,false,false,false,false,int32_t,int64_t>",
    "sglang::load_cache_to_device_buffer_kernel<256,2,8,false,false,4,true,false,false,false,false,int32_t,int64_t>",
    "sglang::load_cache_to_device_buffer_kernel<256,4,4,true,true,1,false,true,false,false,false,int32_t,int32_t>",
    "sglang::commit_hisparse_swap_in_kernel<int32_t>",
    "sglang::commit_hisparse_swap_in_kernel<int64_t>",
]
major, minor = ct.c_int(), ct.c_int()
check(lib.nvrtcVersion(ct.byref(major), ct.byref(minor)))
print(f"NVRTC {major.value}.{minor.value}", flush=True)
for arch in args.arch:
    p = ct.c_void_p()
    check(
        lib.nvrtcCreateProgram(
            ct.byref(p), unit.encode(), b"hisparse_device.cu", 0, None, None
        )
    )
    try:
        for name in expressions:
            check(lib.nvrtcAddNameExpression(p, name.encode()))
        options = (ct.c_char_p * 2)(
            b"--std=c++20", f"--gpu-architecture={arch}".encode()
        )
        status = lib.nvrtcCompileProgram(p, len(options), options)
        n = ct.c_size_t()
        check(lib.nvrtcGetProgramLogSize(p, ct.byref(n)))
        log = ct.create_string_buffer(n.value)
        check(lib.nvrtcGetProgramLog(p, log))
        if log.value:
            print(log.value.decode(errors="replace"))
        check(status)
        check(lib.nvrtcGetCUBINSize(p, ct.byref(n)))
        assert n.value > 0
        print(arch, len(expressions), "device specializations, CUBIN bytes", n.value)
    finally:
        check(lib.nvrtcDestroyProgram(ct.byref(p)))
