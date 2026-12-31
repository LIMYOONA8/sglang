"""Exercise the pinned PR2 Python runtime with CUDA graphs and fake storage."""

import ctypes
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from benchmark_pr1 import TREES
from run_pr1_gpu import resolve_pr2

HERE = Path(__file__).resolve().parent
SOURCE = "python/sglang/srt/mem_cache/hisparse/runtime.py"
BRIDGE = """
#include <cuda_runtime.h>
#include <stdint.h>
extern "C" int query(uintptr_t stream, unsigned long long *id) {
    cudaStreamCaptureStatus status;
    auto rc = cudaStreamGetCaptureInfo(reinterpret_cast<cudaStream_t>(stream), &status, id);
    if (rc != cudaSuccess) return int(rc);
    return status == cudaStreamCaptureStatusActive ? 0 : -1;
}
"""


def load_runtime(repo):
    git = ["git", "-C", str(repo)]
    rev = resolve_pr2(repo)
    tree = subprocess.check_output(git + ["rev-parse", rev + "^{tree}"], text=True)
    if tree.strip() != TREES["pr2"]:
        raise RuntimeError("PR2 tree mismatch")
    source = subprocess.check_output(git + ["show", f"{rev}:{SOURCE}"])
    module = ModuleType("pr2_runtime")
    sys.modules[module.__name__] = module
    exec(compile(source, SOURCE, "exec"), module.__dict__)
    return module


@pytest.fixture(scope="module")
def setup_cuda(tmp_path_factory):
    if (
        sys.platform != "linux"
        or not torch.version.cuda
        or not torch.cuda.is_available()
    ):
        pytest.fail("Linux with CUDA PyTorch and a visible GPU is required")
    runtime = load_runtime(HERE.parent / "sglang")
    print(resolve_pr2(HERE.parent / "sglang"), torch.cuda.get_device_name(), torch.__version__)
    work = tmp_path_factory.mktemp("capture")
    (work / "query.cu").write_text(BRIDGE)
    subprocess.run(
        [
            "nvcc",
            "--shared",
            "--cudart=shared",
            "-Xcompiler",
            "-fPIC",
            "query.cu",
            "-o",
            "query.so",
        ],
        cwd=work,
        check=True,
    )
    query = ctypes.CDLL(str(work / "query.so")).query
    query.argtypes = [ctypes.c_size_t, ctypes.POINTER(ctypes.c_ulonglong)]
    query.restype = ctypes.c_int
    return runtime, query


class FakeStorage:
    def __init__(self, query):
        self.query = query
        self.ids = []
        self.calls = []
        self.marker = torch.zeros(1, device="cuda", dtype=torch.int32)
        self.marker.add_(1).zero_()
        torch.cuda.current_stream().synchronize()

    def make_link(self):
        return object()

    def open_link(self, *args):
        return 0

    def capture_id(self, link):
        value = ctypes.c_ulonglong()
        rc = self.query(torch.cuda.current_stream().cuda_stream, ctypes.byref(value))
        if rc:
            raise RuntimeError(f"cudaStreamGetCaptureInfo returned {rc}")
        self.ids.append(value.value)
        return value.value

    def submit(self, *args):
        self.calls.append("submit")
        self.marker.add_(1)
        return 0

    def finish(self, *args):
        self.calls.append("finish")
        self.marker.mul_(2)
        return 0

    def close_link(self, link):
        self.calls.append("close")
        return 0


@pytest.fixture
def link(setup_cuda, monkeypatch):
    runtime, query = setup_cuda
    with torch.cuda.stream(torch.cuda.Stream()):
        io = FakeStorage(query)
        monkeypatch.setitem(
            sys.modules,
            "sglang.kernels.ops.kvcache.mflashkv",
            SimpleNamespace(load_mflashkv_module=lambda _: io),
        )
        cfg = runtime.MFlashKVConfig(
            source_dir="mock",
            target_device="/dev/null",
            first_block=0,
            block_count=1,
            qid=1,
        )
        rt = runtime.MFlashKVRuntime(cfg, capacity=1)
        rt.open()
        try:
            yield rt, io
        finally:
            rt.close()
            torch.cuda.current_stream().synchronize()
            print("capture IDs", io.ids, "calls", io.calls)


def capture(graph):
    return torch.cuda.graph(graph, stream=torch.cuda.current_stream())


def test_eager(link):
    rt, io = link
    rt.submit_read()
    rt.complete()
    assert io.marker.item() == 2 and not io.ids


def test_same_capture_replay(link):
    rt, io = link
    graph = torch.cuda.CUDAGraph()
    with capture(graph):
        rt.submit_write()
        rt.complete()
    assert len(io.ids) == 2 and io.ids[0] == io.ids[1]
    assert io.marker.item() == 0
    graph.replay()
    graph.replay()
    assert io.marker.item() == 6
    graph.reset()


def test_cross_capture(link):
    rt, io = link
    a, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with capture(a):
        rt.submit_read()
    with capture(b):
        io.marker.zero_()
        with pytest.raises(RuntimeError, match="must share a CUDA capture"):
            rt.complete()
    assert len(set(io.ids)) == 2
    a.reset()
    b.reset()
    rt.close()
    assert io.calls == ["submit", "close"]


def test_graph_to_eager(link):
    rt, io = link
    graph = torch.cuda.CUDAGraph()
    with capture(graph):
        rt.submit_read()
    with pytest.raises(RuntimeError, match="must share a CUDA capture"):
        rt.complete()
    graph.reset()
    rt.close()
    assert io.calls == ["submit", "close"]


def test_eager_to_graph(link):
    rt, io = link
    rt.submit_read()
    graph = torch.cuda.CUDAGraph()
    with capture(graph):
        io.marker.zero_()
        with pytest.raises(RuntimeError, match="must share a CUDA capture"):
            rt.complete()
    graph.reset()
    assert io.calls == ["submit"]
    rt.close()
    assert io.calls == ["submit", "finish", "close"]
    assert io.marker.item() == 2


def test_abandoned_capture(link):
    rt, io = link
    graph = torch.cuda.CUDAGraph()
    with capture(graph):
        rt.submit_write()
        with pytest.raises(RuntimeError, match="Cannot close"):
            rt.close()
    graph.reset()
    rt.close()
    assert io.calls == ["submit", "close"] and io.marker.item() == 0


def test_same_stream_distinct_ids(link):
    rt, io = link
    for _ in range(2):
        graph = torch.cuda.CUDAGraph()
        with capture(graph):
            rt.submit_read()
            rt.complete()
        graph.replay()
        torch.cuda.current_stream().synchronize()
        graph.reset()
    a, b, c, d = io.ids
    assert a == b and c == d and a != c
    assert io.marker.item() == 6


if __name__ == "__main__":
    out = HERE / "results" / datetime.now().strftime("capture-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    sys.exit(
        pytest.main(
            [__file__, "-vs", "-p", "no:cacheprovider", f"--junitxml={out}/e1.xml"]
        )
    )
