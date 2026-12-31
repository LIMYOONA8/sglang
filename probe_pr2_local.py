"""Build the real CUDA Local binding against pinned sources. Only query /dev/null."""

import argparse
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

from benchmark_pr1 import TREES
from run_pr1_gpu import HERE, export, pythonpath, resolve_pr2

MIRROR = "14f83c7da4ea5621ebc1e455324fe9e83e8f5e7a"
SOURCE_TREE = "d722bebda6b4af2637964f0f3395e4ac21b2d0b8"
TEST = "test/manual/mem_cache/test_mflashkv_runtime_local.py"
CASE = "test_local_jit_rejects_non_target"


def check_tree(repo, rev, expected):
    tree = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", rev + "^{tree}"], text=True
    ).strip()
    if tree != expected:
        raise RuntimeError(f"Unexpected source tree for {rev}: {tree}")
    print(repo, rev, tree, flush=True)


def prepare(work, mirror):
    repo = HERE.parent / "sglang"
    rev = resolve_pr2(repo)
    check_tree(repo, rev, TREES["pr2"])
    check_tree(mirror, MIRROR, SOURCE_TREE)
    root, source = work / "pr2", work / "MFlashKV"
    with tempfile.TemporaryFile(dir=work) as packed:
        subprocess.run(
            [
                "git",
                "-C",
                mirror,
                "archive",
                "--format=zip",
                MIRROR,
                "LICENSE",
                "include",
                "src",
            ],
            stdout=packed,
            check=True,
        )
        with ZipFile(packed) as archive:
            archive.extractall(source)
    export(repo, root, rev)
    for path in (
        root / TEST,
        source / "include/mflashkv/cuda.hpp",
        source / "src/cuda/local_host.cc",
        source / "src/cuda/batch_kernels.cu",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    return root, source


def worker(xml):
    import pytest
    import torch
    from sglang.kernels.ops.kvcache import mflashkv

    if not Path(mflashkv.__file__).resolve().is_relative_to(Path.cwd() / "python"):
        raise RuntimeError("Imported SGLang outside the pinned source")
    print(
        torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, flush=True
    )
    module = mflashkv.load_mflashkv_module(os.environ["MFLASHKV_SOURCE_DIR"])
    for name in (
        "make_link",
        "open_link",
        "close_link",
        "capture_id",
        "submit",
        "finish",
    ):
        if not callable(getattr(module, name)):
            raise RuntimeError(f"Missing JIT function {name}")
    print("PASS Local JIT load and 6 callable exports", flush=True)
    return pytest.main(
        ["-v", "-s", "-p", "no:cacheprovider", f"--junitxml={xml}", f"{TEST}::{CASE}"]
    )


def verify(xml):
    cases = ET.parse(xml).findall(".//testcase")
    if (
        len(cases) != 1
        or cases[0].get("name") != CASE
        or any(
            cases[0].find(tag) is not None for tag in ("failure", "error", "skipped")
        )
    ):
        raise RuntimeError(f"Expected one passing /dev/null test, see {xml}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root, source = prepare(Path(tmp), HERE)
        if args.prepare_only:
            print("PASS source preparation only")
            return
        out = HERE / "results" / datetime.now().strftime("local-%Y%m%d-%H%M%S-%f")
        out.mkdir(parents=True)
        print(out, flush=True)
        xml = out / "local.xml"
        env = dict(
            os.environ,
            PYTHONPATH=pythonpath(root),
            MFLASHKV_SOURCE_DIR=str(source),
            SGLANG_JIT_CACHE_DIR=str(out / "jit"),
            SGLANG_CACHE_DIR=str(out / "cache"),
            PYTEST_ADDOPTS="",
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        )
        subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve()), "_worker", str(xml)],
            cwd=root,
            env=env,
            check=True,
        )
        verify(xml)
        print("PASS MFlashKV Local JIT and /dev/null ENOTTY rejection")


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        sys.exit(worker(sys.argv[2]))
    main()
