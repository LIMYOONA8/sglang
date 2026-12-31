"""CPU and compile-only checks for PR1. This entry point never launches CUDA kernels."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parent
REPO = Path(os.environ.get("HISPARSE_REPO", TOOLS.parent / "sglang")).resolve()
KERNEL_REV = "aeca32484fc64cc945447826b082db3926678af2"
INTEGRATION_REV = "ab912b99ae415c308adad9e9df6b668aa8a77685"


def offline_jit(dry_run):
    # Use SGLang's Python launchers and Ninja generator, supplying the target
    # explicitly, and stop before dlopen. nm reads ELF symbols without executing it.
    if sys.platform == "win32":
        if not dry_run:
            raise RuntimeError(
                "Full compile-only checks require Linux, nvcc, ninja and nm"
            )
        from types import ModuleType

        for name in ("resource", "fcntl", "sglang.srt.utils.triton_utils"):
            sys.modules[name] = ModuleType(name)
    import torch
    from sglang.kernels.jit.utils.arch import CompileArch
    from sglang.kernels.jit.utils.compile import loader, toolchain
    from sglang.kernels.ops.kvcache import hisparse as hs

    if not Path(hs.__file__).resolve().is_relative_to(REPO / "python"):
        raise RuntimeError(f"Wrong SGLang import: {hs.__file__}")
    if torch.cuda.is_initialized():
        raise RuntimeError("Unexpected CUDA initialization")
    if not dry_run:
        import shutil

        for exe in (
            toolchain.device_compiler_path(),
            toolchain.host_compiler_path(),
            "ninja",
            "nm",
        ):
            if not shutil.which(exe):
                raise RuntimeError(f"Missing executable: {exe}")
        subprocess.run([toolchain.device_compiler_path(), "--version"], check=True)
    arch = CompileArch(9, 0, "a")
    seen = []

    def build(spec, *, build_file):
        units = spec.translation_units()
        if (
            len(units) != 1
            or not units[0].is_cuda
            or "code=sm_90a" not in build_file
            or "-DSGL_CUDA_ARCH=900" not in build_file
        ):
            raise RuntimeError("Unexpected build target")
        export, cpp = spec.cuda_wrappers[0]
        source = units[0].source.replace("\\", "/")
        if cpp not in source or "kvcacheio/hisparse.cuh" not in source:
            raise RuntimeError("Missing wrapper or source")
        print("PLAN" if dry_run else "BUILD", cpp, flush=True)
        if not dry_run:
            target = Path(os.environ["SGLANG_JIT_CACHE_DIR"]) / str(len(seen))
            so = loader.ninja.build(spec=spec, build_dir=target, build_file=build_file)
            symbols = subprocess.check_output(
                ["nm", "-D", "--defined-only", str(so)], text=True
            )
            if "__tvm_ffi_" + export not in symbols.split():
                raise RuntimeError(f"Missing export {export}")
        seen.append(export)
        raise BuildComplete

    class BuildComplete(Exception):
        pass

    def invoke(fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
        except BuildComplete:
            return
        raise RuntimeError("Unexpected JIT cache hit")

    # At compute_build_key both the exact wrapper and the build file are ready.
    # Avoid touching the serving cache, loading .so files or probing hardware.
    from contextlib import ExitStack

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(loader, "resolve_compile_arch", return_value=arch)
        )
        stack.enter_context(patch.object(loader.cache, "compute_build_key", build))
        stack.enter_context(
            patch.object(
                loader, "_load", side_effect=RuntimeError("Module loading forbidden")
            )
        )
        if dry_run:
            stack.enter_context(
                patch.object(toolchain, "base_include_paths", return_value=[])
            )
            stack.enter_context(
                patch.object(
                    toolchain, "base_link_flags", return_value=["-shared", "-lcudart"]
                )
            )
        for threads, k, hot, block, seq, req in [
            (256, 4, 4, 1, torch.int32, torch.int64),
            (256, 2, 4, 2, torch.int32, torch.int64),
            (256, 2, 4, 1, torch.int64, torch.int32),
            (960, 2048, 4096, 1, torch.int32, torch.int64),
            (960, 16, 4096, 128, torch.int64, torch.int64),
        ]:
            invoke(hs._jit_hisparse_plan_module, threads, k, hot, block, seq, req)
        for dtype in (torch.int32, torch.int64):
            invoke(hs._jit_hisparse_commit_module, dtype)
        invoke(hs._jit_sparse_module, 32, 256, 4, 4, is_mla=True)
        invoke(
            hs._jit_sparse_module,
            32,
            256,
            2,
            4,
            top_k_block_size=2,
            top_k_is_blocks=True,
        )
        invoke(hs._jit_sparse_module, 584, 256, 4, 4, is_mla=True, is_dsv4_layout=True)
    if len(seen) != 10 or torch.cuda.is_initialized():
        raise RuntimeError("Unexpected JIT count or CUDA state")
    print(
        "PASS",
        len(seen),
        "wrapper plans only"
        if dry_run
        else "compiled and linked sm_90a wrappers, exports verified",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checks", nargs="+", choices=["cpu", "pp", "nvrtc", "plan", "nvcc", "all"]
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        NVIDIA_VISIBLE_DEVICES="void",
        MAX_JOBS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_ADDOPTS="-p no:cacheprovider",
        HF_HUB_OFFLINE="1",
        HISPARSE_REPO=str(REPO),
        PYTHONPATH=str(REPO / "python"),
    )
    sys.path.insert(0, str(REPO / "python"))
    if sys.platform == "win32":
        sys.path.insert(1, str(TOOLS / ".deps"))
    if not (REPO / "test/registered/kernels/ops/kvcache/test_hisparse.py").is_file():
        raise RuntimeError(f"PR1 tests missing under {REPO}")
    if (REPO / ".git").exists():

        def git(*args):
            return subprocess.check_output(
                ["git", "-C", str(REPO), *args], text=True
            ).strip()

        rev = git("rev-parse", "HEAD")
        if rev not in (KERNEL_REV, INTEGRATION_REV) or git(
            "status",
            "--porcelain",
            "--",
            "python/sglang",
            "test/registered/kernels/ops/kvcache",
            "test/registered/unit/mem_cache",
            "test/registered/mem_cache/test_hisparse_refill_gpu.py",
        ):
            raise RuntimeError(
                "Use the isolated PR1 snapshot, not a dirty or different checkout"
            )
    else:
        raise RuntimeError(f"Expected a git checkout at {REPO}")
    kernel = rev == KERNEL_REV
    scope = "PR1 kernel" if kernel else "Development integration"
    print(scope, rev, "CUDA_VISIBLE_DEVICES is empty, MAX_JOBS=1", flush=True)
    if kernel and {"cpu", "pp"}.intersection(args.checks):
        parser.error("Refill and Coordinator checks require the integration branch")
    checks = args.checks
    if "all" in checks:
        checks = ["nvrtc", "nvcc"] if kernel else ["cpu", "pp", "nvrtc", "nvcc"]
    if "plan" in checks and "nvcc" in checks:
        parser.error("Run plan and nvcc in separate processes")
    with tempfile.TemporaryDirectory(prefix="pr1-", dir=TOOLS) as tmp:
        for key in (
            "SGLANG_CACHE_DIR",
            "SGLANG_JIT_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR",
            "CUDA_CACHE_PATH",
            "TMPDIR",
        ):
            path = Path(tmp) / key
            path.mkdir()
            os.environ[key] = str(path)
        failed = []
        for check in checks:
            print("==", check, flush=True)
            try:

                def run(*args):
                    subprocess.run([sys.executable, "-B", *args], cwd=REPO, check=True)

                if check == "cpu":
                    run(str(TOOLS / "check_hisparse_refill.py"))
                    run(str(TOOLS / "check_hisparse_mock.py"))
                elif check == "pp":
                    run(
                        "-m",
                        "pytest",
                        "-q",
                        "test/registered/unit/mem_cache/test_hisparse_pp_layer_ids.py",
                    )
                elif check == "nvrtc":
                    run(
                        str(TOOLS / "compile_hisparse_device.py"),
                        "--arch",
                        "sm_90",
                        "sm_90a",
                    )
                else:
                    offline_jit(check == "plan")
            except Exception as exc:
                print("FAIL", check, exc, file=sys.stderr, flush=True)
                failed.append(check)
        if failed:
            raise SystemExit("Failed: " + ", ".join(failed))
        print("PASS", ", ".join(checks), "(no GPU execution)")


if __name__ == "__main__":
    main()
