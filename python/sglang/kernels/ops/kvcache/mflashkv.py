from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.jit.utils.compile.toolchain import cuda_home

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def load_mflashkv_module(source_dir: str) -> Module:
    root = Path(source_dir).resolve()
    include = root / "include"
    src = root / "src" / "cuda"
    host = src / "local_host.cc"
    kernels = src / "batch_kernels.cu"
    for path in (include / "mflashkv" / "cuda.hpp", host, kernels):
        if not path.is_file():
            raise FileNotFoundError(f"Missing MFlashKV CUDA Local source: {path}")

    # Queue depth changes the IoLink layout, so both wrappers need the same flags.
    flags = ["-DMFLASHKV_CUDA_LOCAL_ONLY", "-DMFLASHKV_IO_DEPTH=2048"]
    cuda = Path(cuda_home())
    return load_jit(
        "mflashkv_local",
        cpp_files=[str(host)],
        cuda_files=[str(kernels), "kvcacheio/mflashkv.cuh"],
        cuda_wrappers=[
            ("make_link", "make_link"),
            ("open_link", "open_link"),
            ("close_link", "close_link"),
            ("capture_id", "capture_id"),
            ("submit", "submit"),
            ("finish", "finish"),
        ],
        extra_include_paths=[str(include), str(cuda / "include")],
        extra_cflags=flags,
        extra_cuda_cflags=flags,
        extra_ldflags=[f"-L{cuda / 'lib64' / 'stubs'}", "-lcuda"],
    )
