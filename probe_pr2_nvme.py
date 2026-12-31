"""PR2 hardware acceptance. Default is QUERY only. See PR2-HARDWARE.md."""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from uuid import UUID

import torch

from probe_pr2_local import HERE, MIRROR, prepare, pythonpath
from run_pr1_gpu import resolve_pr2


def options(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--qid", required=True, type=int)
    parser.add_argument("--first-block", type=int)
    parser.add_argument("--block-count", type=int)
    parser.add_argument("--mode", choices=["query", "read", "write"], default="query")
    parser.add_argument(
        "--confirm-overwrite", help="INDEX:QID:FIRST:COUNT in 4 KiB units"
    )
    parser.add_argument("--samples", type=int, default=20)
    a = parser.parse_args(argv)
    if not (0 <= a.index < 8 and 1 <= a.qid <= 160 and 1 <= a.samples <= 1000):
        parser.error("Invalid target, QID or sample count")
    if a.mode != "query" or a.first_block is not None or a.block_count is not None:
        if (
            a.first_block is None
            or a.first_block < 0
            or a.block_count is None
            or not 4 <= a.block_count <= 2051
            or a.first_block + a.block_count > 2**63
        ):
            parser.error(
                "Specify first-block >= 0 and block-count 4..2051 including guards"
            )
    if a.mode == "write":
        if a.confirm_overwrite != f"{a.index}:{a.qid}:{a.first_block}:{a.block_count}":
            parser.error(
                "Write destroys scratch data. Confirm the dedicated range explicitly."
            )
    elif a.confirm_overwrite is not None:
        parser.error("Overwrite confirmation only applies to write mode")
    return a


def geometry(line, gpu_uuid, a):
    depth, blocks, lba, owner = line.split()
    depth, blocks, lba = map(int, (depth, blocks, lba))
    if depth not in (256, 512, 1024, 2048) or lba not in (512, 1024, 2048, 4096):
        raise RuntimeError("Unsupported depth or LBA size")
    total = blocks // (4096 // lba)
    if total < 1 or (
        a.first_block is not None and a.first_block + a.block_count > total
    ):
        raise RuntimeError("Range outside namespace")
    if UUID(owner) != UUID(str(gpu_uuid).removeprefix("GPU-")):
        raise RuntimeError(f"HBM belongs to {owner}, visible GPU is {gpu_uuid}")
    return dict(depth=depth, capacity_4k=total, lba_bytes=lba, owner=owner)


def check(report, n, invalid=None):
    expected = (
        [1, -1, -1, 1, 0, 0, 0, n]
        if invalid is None
        else [0, invalid[0], invalid[1], 4, 0, 0, 0, -1]
    )
    if report != expected:
        raise RuntimeError(f"IO report {report}, expected {expected}")


def identical(got, expected, stage):
    if not torch.equal(got, expected):
        raise RuntimeError(f"{stage}: GPU byte mismatch")


def measure(times, n):
    ordered = sorted(times)
    if not ordered or not all(math.isfinite(x) and x > 0 for x in ordered):
        raise RuntimeError("Invalid CUDA event timing")
    rate = n * len(times) * 1e6 / sum(times)
    return dict(
        samples_us=times,
        iops=rate,
        GBps=rate * 4096 / 1e9,
        **{
            f"p{p}_us": ordered[math.ceil(p * len(times) / 100) - 1]
            for p in (50, 95, 99)
        },
    )


class Session:
    def __init__(self, rt, count, depth, log):
        self.rt, self.count, self.depth, self.log = rt, count, depth, log
        self.graphs = {}
        self.writable = False
        self.ready = False
        self.poison = 0
        self.device = rt.pages.device
        self.inner = torch.arange(1, count - 1, device=self.device)
        self.guards = torch.tensor([0, count - 1], device=self.device)

    def capture(self, write):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            (self.rt.submit_write if write else self.rt.submit_read)()
            report = self.rt.complete()
        self.graphs[write] = (graph, report)

    def run(self, ids, data=None, graph=False, invalid=None, timer=None):
        rt = self.rt
        n = ids.numel()
        write = data is not None
        if write:
            if (
                not self.writable
                or n != torch.unique(ids).numel()
                or not ((ids > 0) & (ids < self.count - 1)).all().item()
            ):
                raise RuntimeError("Refuse write outside distinct scratch blocks")
            rt.pages[:n].copy_(data)
        else:
            self.poison ^= 255
            rt.pages[:n].fill_(self.poison)
        rt.blocks[:n].copy_(ids)
        rt.count.fill_(n)
        if graph:
            executable, report = self.graphs[write]
            report.fill_(-99)
        if timer:
            timer[0].record()
        if graph:
            executable.replay()
        else:
            (rt.submit_write if write else rt.submit_read)()
            report = rt.complete()
        if timer:
            timer[1].record()
        values = report.tolist()
        try:
            check(values, n, invalid)
        except RuntimeError:
            self.log("io_failure", report=values, pages=n, graph=graph, write=write)
            raise
        if invalid is None and not write:
            return rt.pages[:n]

    def readonly(self):
        self.run(self.inner[:0])
        for bad in (-1, self.count):
            self.run(torch.tensor([1, bad], device=self.device), invalid=(1, bad))
        self.before = self.run(self.guards).clone()
        self.guard()
        self.reference = self.run(self.inner).clone()
        identical(self.run(self.inner), self.reference, "repeat read")
        self.run(self.inner[:0])
        self.capture(False)
        for n in (0, 1, self.depth - 1, self.depth, self.depth + 1):
            pos = torch.arange(n, device=self.device) % len(self.inner)
            identical(
                self.run(self.inner[pos], graph=True),
                self.reference[pos],
                "read replay",
            )
        self.ready = True
        self.log("read", empty=True, rejected=2, cross_wave=self.depth + 1)

    def write(self):
        if not self.ready:
            raise RuntimeError("Read checks must pass before write")
        self.writable = True
        self.log("begin_overwrite", first_relative=1, last_relative=self.count - 2)
        self.capture(True)
        for graph in (False, True, True):
            pos = torch.randperm(len(self.inner), device=self.device)
            data = torch.randint(
                256, self.reference.shape, device=self.device, dtype=torch.uint8
            )
            self.run(self.inner[pos], data[pos], graph)
            identical(self.run(self.inner, graph=graph), data, "random write")
            self.reference = data
            self.guard()
        self.log(
            "write", pages=len(self.inner), cross_wave=len(self.inner) >= self.depth
        )
        self.layouts()

    def layouts(self):
        from sglang.kernels.ops.kvcache.hisparse_storage import (
            pack_hisparse_rows,
            unpack_hisparse_rows,
        )

        for widths in ((656,), (384, 128), (576, 8), (6144, 2048)):
            width = sum(widths)
            span = (width + 4095) // 4096
            rows = max(1, 4096 // width)
            dev = self.device
            src = tuple(
                torch.randint(256, (1, rows, w), dtype=torch.uint8, device=dev)
                for w in widths
            )
            dst = tuple(torch.zeros_like(x) for x in src)
            slots = torch.arange(rows, device=dev, dtype=torch.int32)[None, :]
            ok = torch.ones(1, dtype=torch.bool, device=dev)
            args = (
                self.rt.pages[:span],
                slots,
                torch.zeros_like(slots, dtype=torch.int64),
                slots * width,
                torch.tensor([rows], dtype=torch.int32, device=dev),
                torch.ones(1, dtype=torch.int32, device=dev),
                ok,
            )
            pack_hisparse_rows(src, *args, row_bytes=width)
            if not ok.item():
                raise RuntimeError("Pack failed")
            expected = torch.zeros_like(args[0])
            expected.flatten()[: rows * width].copy_(torch.cat(src, dim=2).flatten())
            identical(args[0], expected, "pack")
            self.run(self.inner[:span], args[0], graph=True)
            identical(self.run(self.inner[:span], graph=True), expected, "KV read")
            unpack_hisparse_rows(dst, *args, row_bytes=width)
            if not ok.item():
                raise RuntimeError("Unpack failed")
            for a, b in zip(src, dst):
                identical(a, b, "unpack")
            self.reference[:span].copy_(expected)
            identical(self.run(self.inner), self.reference, "sibling pages")
            self.guard()
            self.log("layout", widths=widths)

    def guard(self):
        identical(self.run(self.guards), self.before, "guard pages")

    def benchmark(self, samples):
        timer = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        nmax = len(self.inner)
        sizes = {
            1,
            4,
            8,
            16,
            32,
            64,
            128,
            255,
            256,
            257,
            self.depth - 1,
            self.depth,
            self.depth + 1,
            nmax,
        }
        for graph in (False, True):
            for n in sorted(x for x in sizes if x <= nmax):
                for write in [False, True] if self.writable else [False]:
                    times = []
                    for i in range(samples + 1):
                        payload = self.reference[:n].bitwise_not() if write else None
                        got = self.run(self.inner[:n], payload, graph, timer=timer)
                        if write:
                            self.reference[:n].copy_(payload)
                        else:
                            identical(got, self.reference[:n], "timed read")
                        if i:
                            times.append(timer[0].elapsed_time(timer[1]) * 1000)
                    if write:
                        identical(
                            self.run(self.inner[:n]), payload, "timed write readback"
                        )
                    self.log(
                        "timing", graph=graph, write=write, pages=n, **measure(times, n)
                    )
        self.guard()

    def retire(self):
        torch.cuda.current_stream().synchronize()
        for graph, _ in self.graphs.values():
            graph.reset()
        self.graphs.clear()


def execute(a, work, log):
    root, source = prepare(work, HERE)
    sys.path[:0] = pythonpath(root).split(os.pathsep)
    props = torch.cuda.get_device_properties(0)
    query = work / "query"
    subprocess.run(
        ["cc", "-I", source / "include", HERE / "query_pr2_local.c", "-o", query],
        check=True,
    )
    result = subprocess.check_output([query, str(a.index), str(a.qid)], text=True)
    geo = geometry(result, props.uuid, a)
    log(
        "query",
        gpu=props.name,
        torch_version=str(torch.__version__),
        cuda=torch.version.cuda,
        **geo,
    )
    if a.mode == "query":
        return
    from sglang.srt.mem_cache.hisparse import runtime

    if not Path(runtime.__file__).resolve().is_relative_to(root / "python"):
        raise RuntimeError("Unexpected runtime source")

    cfg = runtime.MFlashKVConfig(
        source_dir=str(source),
        index=a.index,
        qid=a.qid,
        first_block=a.first_block,
        block_count=a.block_count,
    )
    with torch.cuda.stream(torch.cuda.Stream(device=0)):
        log("claim_attempt", qid=a.qid, first=a.first_block, count=a.block_count)
        rt = runtime.MFlashKVRuntime(cfg, capacity=max(a.block_count, geo["depth"] + 1))
        rt.open()
        try:
            log("opened", qid=a.qid)
            session = Session(rt, a.block_count, geo["depth"], log)
            try:
                session.readonly()
                if a.mode == "write":
                    session.write()
                session.benchmark(a.samples)
            finally:
                session.retire()
        finally:
            rt.close()
            log("closed")


def main():
    a = options(sys.argv[1:])
    out = HERE / "results" / datetime.now().strftime("nvme-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    os.environ["SGLANG_JIT_CACHE_DIR"] = str(out / "jit")
    with (out / "events.jsonl").open("w", encoding="utf8") as f:

        def log(stage, **values):
            print(json.dumps(dict(stage=stage, **values)), file=f, flush=True)
            print(
                stage,
                {k: v for k, v in values.items() if k != "samples_us"},
                flush=True,
            )

        log("start", pr2=resolve_pr2(HERE.parent / "sglang"), mirror=MIRROR, **vars(a))
        try:
            with tempfile.TemporaryDirectory(dir=HERE) as tmp:
                execute(a, Path(tmp), log)
        except BaseException as exc:
            log("FAIL", error=repr(exc))
            raise
        log("PASS", mode=a.mode)


if __name__ == "__main__":
    main()
