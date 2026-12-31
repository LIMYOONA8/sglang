"""Isolate the two extra Host arguments in the B=32 all-hit benchmark."""

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from statistics import median

import benchmark_pr1 as bench
from run_pr1_gpu import HERE, export, pythonpath, resolve

HEADER = "python/sglang/kernels/jit/csrc/kvcacheio/hisparse.cuh"
NAMES = ("base", "args", "pr1")


def add_args(text):
    for old, new in (
        (
            "int64_t plan_stride) {",
            """int64_t plan_stride,
    int16_t* __restrict__ miss_slots,
    int16_t* __restrict__ next_lru) {""",
        ),
        (
            "        plan_stride);",
            """        plan_stride,
        /*miss_slots=*/nullptr,
        /*next_lru=*/nullptr);""",
        ),
    ):
        if text.count(old) != 1:
            raise ValueError("Unexpected baseline signature or launch")
        text = text.replace(old, new)
    return text


def trace(out, name, torch, call, reset, mode, count):
    # Reuse the same graph capture and single-call CUDA event boundaries.
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        times = measure(torch, call, reset, mode, 0, count)
    file = out / f"{name}-{mode}.json"
    prof.export_chrome_trace(str(file))
    events = json.loads(file.read_text())["traceEvents"]
    kernels = [
        e["dur"]
        for e in events
        if e.get("cat") == "kernel"
        and "load_cache_to_device_buffer_kernel" in e["name"]
    ]
    if len(kernels) < count:
        raise RuntimeError(f"Missing CUDA kernel events in {file}. Check CUPTI access.")
    api = "cudaGraphLaunch" if mode == "graph" else "cudaLaunchKernel"
    calls = [
        e["dur"]
        for e in events
        if e.get("cat") == "cuda_runtime" and e["name"].startswith(api)
    ]
    row = dict(
        variant=name,
        mode=mode,
        kernel_n=len(kernels),
        kernel_median_us=median(kernels[-count:]),
        runtime_api=api,
        runtime_n=len(calls),
        runtime_median_us=median(calls[-count:]) if len(calls) >= count else None,
    )
    with (out / "trace-summary.jsonl").open("a") as f:
        print(json.dumps(row), file=f)
    print(row, flush=True)
    return times


measure = bench.measure


def child(root, out, name, r):
    if r == "0":

        def profile(torch, call, reset, mode, warmup, count):
            measure(torch, call, reset, mode, warmup, 5)
            return trace(Path(out), name, torch, call, reset, mode, 100)

        bench.measure = profile
    bench.worker(root, out, "0", name, r, "paired")


def report(out, rounds):
    rows = [
        json.loads(line) for line in (out / "samples.jsonl").read_text().splitlines()
    ]
    lines = ["B=32 all hit, paired round medians, positive means slower (us)"]
    for mode in ("eager", "graph"):
        vals = {
            (row["round"], row["revision"]): median(row["us"])
            for row in rows
            if row["case"][1] == mode and row["round"] > 0
        }
        for a, b in itertools.combinations(NAMES, 2):
            delta = [vals[r, b] - vals[r, a] for r in range(1, rounds + 1)]
            lines.append(
                f"{mode} {b}-{a} {median(delta):+.4f} us, slower {sum(d > 0 for d in delta)}/{rounds}, pairs "
                + str([round(d, 4) for d in delta])
            )
    print(*lines, sep="\n")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=HERE.parent / "sglang")
    p.add_argument(
        "--profile", action="store_true", help="additional separate CUPTI traces"
    )
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    repo = a.repo.resolve()
    rev = resolve(repo, True)
    out = HERE / "results" / datetime.now().strftime("args-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    orders = list(itertools.permutations(NAMES))
    orders = orders[:1] if a.smoke else orders + orders[::-1]
    cfg = dict(
        revs={n: n for n in NAMES},
        commits={n: rev[n] for n in ("base", "pr1")},
        orders=orders,
        warmup=20 if a.smoke else 200,
        samples=20 if a.smoke else 1000,
        smoke=False,
        recheck="all-hit",
    )
    (out / "run.json").write_text(json.dumps(cfg, indent=2))
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        for name in NAMES:
            root = Path(tmp) / name
            export(repo, root, rev["base" if name == "args" else name])
            if name == "args":
                header = root / HEADER
                header.write_text(
                    add_args(header.read_text(encoding="utf8")), encoding="utf8"
                )
        if a.prepare_only:
            print("Three variants prepared. No CUDA execution.")
            return

        def run(name, r):
            root = Path(tmp) / name
            cache = out / "jit" / name
            env = dict(
                os.environ,
                PYTHONPATH=pythonpath(root),
                SGLANG_JIT_CACHE_DIR=str(cache),
                SGLANG_CACHE_DIR=str(cache / "sglang"),
                TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
            )
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "_child",
                    root,
                    out,
                    name,
                    str(r),
                ],
                cwd=root,
                env=env,
                check=True,
            )

        for r, order in enumerate(orders, 1):
            for name in order:
                run(name, r)
        report(out, len(orders))
        if shutil.which("cuobjdump"):
            for name in NAMES:
                with (out / f"{name}-resources.txt").open("w") as log:
                    for so in (out / "jit" / name).rglob(
                        "*sparse_cache_512_1024_2048_4096*.so"
                    ):
                        print(so, file=log, flush=True)
                        subprocess.run(
                            ["cuobjdump", "--dump-resource-usage", so],
                            stdout=log,
                            check=True,
                        )
        if a.profile:
            for name in NAMES:
                run(name, 0)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_child"]:
        child(*sys.argv[2:])
    else:
        main()
