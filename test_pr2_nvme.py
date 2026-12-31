"""CPU controls for the hardware probe. No device nodes or CUDA access."""

import sys
from types import SimpleNamespace

import pytest
import torch

import probe_pr2_nvme as probe

BASE = "--index 2 --qid 3".split()
RANGE = "--first-block 12 --block-count 6".split()
OWNER = "00112233445566778899aabbccddeeff"


@pytest.mark.parametrize(
    "extra",
    [
        "--mode read",
        "--mode write",
        "--mode write --first-block 12 --block-count 6",
        "--mode write --first-block 12 --block-count 6 --confirm-overwrite 2:3:13:6",
        "--first-block -1 --block-count 6",
        "--first-block 0 --block-count 0",
        "--first-block 12 --block-count 2052",
        "--confirm-overwrite 2:3:12:6",
    ],
)
def test_refuse(extra):
    with pytest.raises(SystemExit):
        probe.options(BASE + extra.split())


def test_bounds():
    assert probe.options(BASE).mode == "query"
    a = probe.options(
        BASE + RANGE + ["--mode", "write", "--confirm-overwrite", "2:3:12:6"]
    )
    assert probe.geometry("256 144 512 " + OWNER, OWNER, a)["capacity_4k"] == 18
    for geom in ("256 143 512 ", "123 144 512 ", "256 144 0 "):
        with pytest.raises(RuntimeError):
            probe.geometry(geom + OWNER, OWNER, a)
    with pytest.raises(RuntimeError):
        probe.geometry("256 144 512 " + OWNER, "f" * 32, a)


class Disk:
    def __init__(self, n):
        self.pages = torch.zeros((max(n, 257), 4096), dtype=torch.uint8)
        self.disk = torch.randint(256, (n, 4096), dtype=torch.uint8)
        self.blocks = torch.zeros(len(self.pages), dtype=torch.int64)
        self.count = torch.zeros(1, dtype=torch.int32)
        self.report = torch.zeros(8, dtype=torch.int64)
        self.writes = 0

    def submit_write(self):
        self.write = True

    def submit_read(self):
        self.write = False

    def complete(self):
        n = int(self.count)
        ids = self.blocks[:n]
        bad = ((ids < 0) | (ids >= len(self.disk))).nonzero()
        if len(bad):
            i = int(bad[0])
            status = [0, i, int(ids[i]), 4, 0, 0, 0, -1]
        else:
            if self.write:
                self.writes += 1
                self.disk[ids] = self.pages[:n]
            else:
                self.pages[:n].copy_(self.disk[ids])
            status = [1, -1, -1, 1, 0, 0, 0, n]
        self.report.copy_(torch.tensor(status))
        return self.report


class Simulated(probe.Session):
    def capture(self, write):
        def replay():
            (self.rt.submit_write if write else self.rt.submit_read)()
            self.rt.complete()

        self.graphs[write] = (SimpleNamespace(replay=replay), self.rt.report)


def pack(src, pages, *args, **kwargs):
    data = torch.cat(src, dim=2).flatten()
    pages.zero_().flatten()[: len(data)].copy_(data)


def unpack(dst, pages, *args, **kwargs):
    rows = dst[0].shape[1]
    width = kwargs["row_bytes"]
    data = pages.flatten()[: width * rows].view(1, rows, width)
    for segment in dst:
        w = segment.shape[2]
        segment.copy_(data[:, :, :w])
        data = data[:, :, w:]


@pytest.fixture
def sim(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "sglang.kernels.ops.kvcache.hisparse_storage",
        SimpleNamespace(pack_hisparse_rows=pack, unpack_hisparse_rows=unpack),
    )
    monkeypatch.setattr(
        torch.cuda,
        "Event",
        lambda **kw: SimpleNamespace(record=lambda: None, elapsed_time=lambda _: 0.1),
    )
    return Simulated(Disk(6), 6, 256, lambda *args, **kw: None)


def test_whole_flow(sim):
    original = sim.rt.disk.clone()
    with pytest.raises(RuntimeError, match="Read checks"):
        sim.write()
    sim.readonly()
    sim.benchmark(1)
    assert sim.rt.writes == 0 and torch.equal(original, sim.rt.disk)
    sim.write()
    sim.benchmark(2)
    assert sim.rt.writes > 0 and torch.equal(
        original[sim.guards], sim.rt.disk[sim.guards]
    )
    assert torch.equal(sim.rt.disk[sim.inner], sim.reference)
    for ids in ([0], [5], [1, 1], [-1], [6]):
        with pytest.raises(RuntimeError, match="Refuse"):
            sim.run(torch.tensor(ids), sim.reference[: len(ids)])


def test_guards(sim):
    sim.readonly()
    sim.rt.disk[0, 0] ^= 255
    with pytest.raises(RuntimeError, match="guard"):
        sim.guard()


@pytest.mark.parametrize(
    "report",
    [
        [0, 0, 1, 3, 0, 0, 1, 1],
        [0, 0, 1, 4, 0, 0, 0, 1],
        [1, -1, -1, 1, 0, 0, 1, 1],
        [1, -1, -1, 1, 0, 0, 0, 0],
        [0, 0, 1, 2, 1, 2, 0, 1],
    ],
)
def test_fail_closed(sim, report):
    sim.rt.complete = lambda: torch.tensor(report)
    with pytest.raises(RuntimeError, match="IO report"):
        sim.run(sim.inner[:1])


def test_stale_graph(sim):
    sim.readonly()
    sim.graphs[False][0].replay = lambda: None
    with pytest.raises(RuntimeError, match="IO report"):
        sim.run(sim.inner[:1], graph=True)


def test_corruption(sim):
    sim.readonly()
    sim.rt.disk[1, 0] ^= 1
    with pytest.raises(RuntimeError, match="timed read"):
        sim.benchmark(1)


def test_measurement():
    result = probe.measure([10, 30, 20], 2)
    assert result["iops"] == 100000 and result["GBps"] == 0.4096
    assert result["p50_us"] == 20 and result["p99_us"] == 30


def test_max_depth_and_nonzero_offset():
    a = probe.options(
        BASE
        + "--first-block 12 --block-count 2051 --mode write --confirm-overwrite 2:3:12:2051".split()
    )
    assert probe.geometry("2048 2063 4096 " + OWNER, OWNER, a)["depth"] == 2048
    run = Simulated(Disk(a.block_count), a.block_count, 2048, lambda *args, **kw: None)
    run.readonly()
    run.writable = True
    payload = run.reference.bitwise_not()
    run.run(run.inner, payload)
    assert torch.equal(run.run(run.inner, graph=True), payload)
    run.guard()
