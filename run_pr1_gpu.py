import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime
from benchmark_pr1 import REVS, cases

HERE = Path(__file__).resolve().parent
SUITES = {
    "pr1": ["kernels/ops/kvcache/test_hisparse.py"],
    "pr2": ["kernels/ops/kvcache/test_hisparse_storage_kernel.py"],
    "cpu": [
        "unit/mem_cache/test_hisparse_storage.py",
        "unit/mem_cache/test_mflashkv_runtime.py",
    ],
}


def validate(path, suite):
    tests = ET.parse(path).findall(".//testcase")
    passed = {
        t.attrib["name"]
        for t in tests
        if all(t.find(tag) is None for tag in ["skipped", "failure", "error"])
    }
    expected = {"pr1": 38, "pr2": 17, "cpu": 24}[suite]
    required = {
        "test_logical_swap_plan_matches_host_refill[1]",
        "test_logical_swap_plan_matches_host_refill[2]",
        "test_logical_swap_validates_workspace",
        "test_logical_swap_replay_skips_failed_and_padded_requests",
    }
    if (
        len(passed) != expected
        or any(
            t.find("failure") is not None or t.find("error") is not None for t in tests
        )
        or len(tests) != expected + (8 if suite == "pr1" else 0)
        or (suite == "pr1" and not required <= passed)
    ):
        raise ValueError(
            f"{suite} expected {expected} passes, got {len(passed)} of {len(tests)}. See {path}"
        )
    return f"{len(passed)} passed, {len(tests) - len(passed)} skipped"


def schedule(gpus, rounds):
    for r in range(1, rounds + 1):
        for i, gpu in enumerate(gpus):
            for rev in ["base", "pr1"] if (r + i) % 2 else ["pr1", "base"]:
                yield gpu, rev, r, "paired"
    for r in range(1, rounds + 1):
        for gpu in gpus:
            yield gpu, "pr1", r, "logical"


def export(repo, root, sha):
    root.mkdir()
    with subprocess.Popen(
        ["git", "-C", repo, "archive", sha, "python", "test"], stdout=subprocess.PIPE
    ) as git:
        subprocess.run(["tar", "-xf", "-", "-C", root], stdin=git.stdout, check=True)
        if git.wait():
            raise RuntimeError(f"Missing commit {sha} in {repo}. See GPU.md")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=HERE.parent / "sglang")
    parser.add_argument("--gpus", default="0,1")
    for opt in ["smoke", "dry-run", "pr1-only"]:
        parser.add_argument("--" + opt, action="store_true")
    for opt in ["rounds", "samples", "warmup"]:
        parser.add_argument("--" + opt, type=int)
    a = parser.parse_args()
    gpus = a.gpus.split(",")
    if any(not g.isdecimal() or str(int(g)) != g for g in gpus) or len(
        set(gpus)
    ) != len(gpus):
        parser.error("Use distinct CUDA indices, e.g. 0,1")
    cfg = dict(gpus=gpus, smoke=a.smoke, revs=REVS, pr1_only=a.pr1_only)
    for key, n, short in [("rounds", 5, 1), ("samples", 200, 10), ("warmup", 50, 3)]:
        v = getattr(a, key)
        cfg[key] = (short if a.smoke else n) if v is None else v
        if cfg[key] < 1:
            parser.error(key + " must be positive")
    jobs = list(schedule(gpus, cfg["rounds"]))
    suites = [("pr1", g) for g in gpus]
    if not a.pr1_only:
        suites += [("cpu", "")] + [("pr2", g) for g in gpus]
    cfg["suites"] = suites
    if a.dry_run:
        print(
            json.dumps(
                dict(
                    **cfg,
                    jobs=jobs,
                    paired=len(list(cases(a.smoke, False))),
                    logical=len(list(cases(a.smoke, True))),
                ),
                indent=2,
            )
        )
        return
    allowed = os.environ.get("CUDA_VISIBLE_DEVICES")
    if allowed is not None:
        visible = allowed.split(",")
        if any(int(g) >= len(visible) or not visible[int(g)] for g in gpus):
            parser.error("Requested GPU outside CUDA_VISIBLE_DEVICES")
    devices = {g: visible[int(g)] if allowed is not None else g for g in gpus}
    cfg["devices"] = devices
    out = HERE / "results" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    (out / "run.json").write_text(json.dumps(cfg, indent=2))
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:

        def run(g, rev, *args):
            root = Path(tmp) / rev
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=devices.get(g, ""),
                PYTHONPATH=str(root / "python"),
                SGLANG_JIT_CACHE_DIR=str(HERE / ".jit" / REVS[rev]),
                PYTEST_ADDOPTS="",
            )
            subprocess.run(
                [sys.executable, "-B", *args],
                env=env,
                cwd=root if root.exists() else HERE,
                check=True,
            )

        for g in gpus:
            run(
                g,
                "pr1",
                "-c",
                "import torch,sys; sys.exit('NVIDIA CUDA GPU required') if not torch.version.cuda or not torch.cuda.is_available() else print(torch.cuda.get_device_properties(0))",
            )
        for rev, sha in REVS.items():
            if rev != "pr2" or not a.pr1_only:
                export(a.repo.resolve(), Path(tmp) / rev, sha)
        for suite, g in suites:
            xml = out / f"{suite}{g}.xml"
            run(
                g,
                "pr1" if suite == "pr1" else "pr2",
                "-m",
                "pytest",
                "-p",
                "no:cacheprovider",
                "-q",
                "-rs",
                f"--junitxml={xml}",
                *["test/registered/" + p for p in SUITES[suite]],
            )
            print(suite, g, validate(xml, suite))
        for g, rev, r, group in jobs:
            if shutil.which("nvidia-smi"):
                with (out / "devices.log").open("a") as log:
                    print(
                        datetime.now().isoformat(),
                        g,
                        rev,
                        r,
                        group,
                        file=log,
                        flush=True,
                    )
                    subprocess.run(
                        [
                            "nvidia-smi",
                            "--query-gpu=index,uuid,name,driver_version,pci.bus_id,temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used",
                            "--format=csv",
                        ],
                        stdout=log,
                        stderr=log,
                        timeout=30,
                    )
            run(
                g,
                rev,
                HERE / "benchmark_pr1.py",
                Path(tmp) / rev,
                out,
                g,
                rev,
                str(r),
                group,
            )
    from compare_pr1 import report

    report(out)


if __name__ == "__main__":
    main()
