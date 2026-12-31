"""Isolated CUDA worker for one revision, device and round."""

import json
import sys
import importlib.util
from pathlib import Path
from functools import partial

REVS = {
    "base": "ee08a3c52a29ae934b92ae6b59fd2275e4abfbfc",
    "pr1": "aeca32484fc64cc945447826b082db3926678af2",
    "pr2": "34cc978cbc2e3ecca1cbf894b81d1d42b1853a26",
}
INTERNAL_REVS = {
    "base": "864c73d2e4b17d65c848c784857ed6cb723edda8",
    "pr1": "123533945b99a162b6de07d2c73e6bd51f77904a",
    "pr2": "1875bc6bc198ab98a291834e7fbfb823bb7aa92e",
}
TREES = {
    "base": "ed0182c8484b087c4a1eeeffe96defc6ffa2475c",
    "pr1": "9382c1c50a0aa03ce3d58ed8b5210516feac4110",
    "pr2": "e2e8b0e2718462377f441ede6dff7b6e907d3305",
}
NATIVE = "test/registered/kernels/benchmark/kvcache/bench_hisparse.py"


def cases(smoke, logical, recheck=False):
    # batch, hot slots, selected tokens, miss fraction, row bytes, CTA threads
    matrix = [
        (1, 4096, 512, 0.2, 512, 256),
        (8, 4096, 1024, 0.05, 584, 960),
        (32, 4096, 2048, 0, 512, 1024),
        (64, 8192, 2048, 0.001, 656, 960),
        (128, 4096, 2048, 0.01, 512, 1024),
        (8, 4096, 1024, 0.5, 1152, 256),
        (32, 4096, 2048, 1, 512, 1024),
        (32, 4096, 2048, 0.2, 512, 1024),
    ]
    if recheck:
        target = (
            (32, 4096, 2048, 0, 512, 1024)
            if recheck == "all-hit"
            else (64, 8192, 2048, 0.001, 656, 960)
        )
        if target not in matrix:
            raise ValueError("Recheck target missing from the main sweep")
        if not logical:
            for mode in ["eager", "graph"]:
                yield "host", mode, *target
        return
    if not logical:
        for b in [1] if smoke else [1, 10, 100]:
            for h in [4096] if smoke else [4096, 8192]:
                for rate in [0.2] if smoke else [0.2, 0.001]:
                    for op in ["native_swap", "native_copy"]:
                        yield op, "eager", b, h, 2048, rate, 512, 1024
    for config in matrix[:2] if smoke else matrix:
        for mode in ["eager", "graph"]:
            for op in ["plan", "commit"] if logical else ["host"]:
                yield op, mode, *config


def measure(torch, call, reset, mode, warmup, count):
    cuda = torch.cuda
    for _ in range(warmup):
        reset()
        call()
    cuda.synchronize()
    if mode == "graph":
        graph = cuda.CUDAGraph()
        reset()
        with cuda.graph(graph, stream=cuda.current_stream()):
            call()
        call = graph.replay
        reset()
        call()
    events = [
        (cuda.Event(enable_timing=True), cuda.Event(enable_timing=True))
        for _ in range(count)
    ]
    for a, b in events:
        a.record()
        b.record()
    cuda.synchronize()
    for a, b in events:
        reset()
        a.record()
        call()
        b.record()
    cuda.synchronize()
    return [a.elapsed_time(b) * 1000 for a, b in events]


def read_rows(cache, indices, width):
    if width != 584:
        return cache.flatten(1)[indices]
    page, offset = indices // 64, indices % 64
    return tuple(
        cache[:, start : start + 64 * size].view(-1, 64, size)[page, offset]
        for start, size in [(0, 576), (64 * 576, 8)]
    )


def enhanced(torch, ops, bench, case, settings):
    op, mode, b, h, k, rate, width, threads = case
    bench.TOP_K = k
    bench.ITEM_SIZE_BYTES = width
    s = bench._build_inputs(b, h, rate)
    if width == 584:
        for name, n, device in [
            ("host_cache", b * (h + k + 1), "cpu"),
            ("device_buffer", b * (h + 1), "cuda"),
        ]:
            s[name] = torch.empty(
                ((n + 63) // 64, 37440),
                device=device,
                dtype=torch.uint8,
                pin_memory=device == "cpu",
            ).random_(256)

    def reset():
        for key in ["device_buffer_tokens", "lru_slots"]:
            s[key].copy_(s["initial_" + key])

    locs = s["top_k_device_locs"]
    if op == "host":
        fn = (
            ops.load_cache_to_device_buffer_dsv4_mla
            if width == 584
            else ops.load_cache_to_device_buffer_mla
        )
        call = partial(
            fn,
            **{key: v for key, v in s.items() if not key.startswith("initial_")},
            item_size_bytes=width,
            num_top_k=k,
            hot_buffer_size=h,
            block_size=threads,
        )
    else:
        plan = ops.HiSparseSwapPlan(
            locs,
            torch.empty_like(locs, dtype=torch.int64),
            torch.empty_like(locs),
            torch.empty_like(s["seq_lens"]),
            torch.empty_like(locs, dtype=torch.int16),
            torch.empty_like(s["lru_slots"]),
        )
        common = {
            key: s[key]
            for key in [
                "device_buffer_tokens",
                "lru_slots",
                "req_pool_indices",
                "num_real_reqs",
            ]
        }
        prepare = partial(
            ops.plan_hisparse_swap_in,
            **common,
            plan=plan,
            top_k=s["top_k_tokens"],
            device_buffer_locs=s["device_buffer_locs"],
            seq_lens=s["seq_lens"],
            block_size=threads,
        )
        commit = partial(
            ops.commit_hisparse_swap_in,
            **common,
            plan=plan,
            success=torch.ones(b, device=locs.device, dtype=torch.bool),
        )
        prepare()
        call = prepare if op == "plan" else commit
    times = measure(torch, call, reset, mode, settings["warmup"], settings["samples"])
    if op != "host" and not (plan.miss_count == round(k * rate)).all().item():
        raise RuntimeError("Unexpected logical miss count")
    if op == "plan":
        for key in ["device_buffer_tokens", "lru_slots"]:
            if not torch.equal(s[key], s["initial_" + key]):
                raise RuntimeError("Plan mutated " + key)
        commit()
    slots = locs.long() - s["req_pool_indices"][:, None] * (h + 1)
    if not ((slots >= 0) & (slots < h)).all().item() or not torch.equal(
        s["device_buffer_tokens"].gather(1, slots), s["top_k_tokens"]
    ):
        raise RuntimeError(f"Invalid slot mapping {case}")
    if op == "host" and round(k * rate):
        # Probe first and last misses of every request, outside the event interval.
        cols = [k - round(k * rate), k - 1]
        src = s["host_cache_locs"].gather(1, s["top_k_tokens"][:, cols].long())
        expected = read_rows(s["host_cache"], src.cpu(), width)
        actual = read_rows(s["device_buffer"], locs[:, cols].long(), width)
        if width != 584:
            expected, actual = (expected,), (actual,)
        if not all(
            torch.equal(a.cpu().view(torch.uint8), e.view(torch.uint8))
            for a, e in zip(actual, expected)
        ):
            raise RuntimeError(f"Invalid refill bytes {case}")
    return times


def worker(root, out, gpu, rev, r, group):
    import torch
    from sglang.kernels.ops.kvcache import hisparse as ops

    root = Path(root)
    if not Path(ops.__file__).resolve().is_relative_to(root / "python"):
        raise RuntimeError(f"Wrong SGLang import {ops.__file__}")
    settings = json.loads((Path(out) / "run.json").read_text())
    props = torch.cuda.get_device_properties(0)
    meta = dict(
        gpu=gpu,
        revision=settings["revs"][rev],
        round=int(r),
        name=props.name,
        uuid=str(getattr(props, "uuid", gpu)),
        torch=torch.__version__,
        cuda=torch.version.cuda,
    )
    spec = importlib.util.spec_from_file_location("native", root / NATIVE)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        (Path(out) / "samples.jsonl").open("a") as f,
    ):
        for case in cases(
            settings["smoke"], group == "logical", settings.get("recheck", False)
        ):
            torch.manual_seed(42)
            op, _, b, h, _, rate, *_ = case
            print(gpu, rev, r, case, flush=True)
            if op.startswith("native"):
                fn = (
                    bench._time_kernel
                    if op == "native_swap"
                    else bench._time_planned_copy
                )
                times = [fn(b, h, rate)]
            else:
                times = enhanced(torch, ops, bench, case, settings)
            print(json.dumps(dict(**meta, case=case, us=times)), file=f, flush=True)


if __name__ == "__main__":
    worker(*sys.argv[1:])
