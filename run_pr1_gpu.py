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
from benchmark_pr1 import REVS, INTERNAL_REVS, TREES, cases

HERE = Path(__file__).resolve().parent
DEPS = HERE / ".deps" / f"{sys.platform}-{sys.implementation.cache_tag}"


def pythonpath(root):
    # Keep the pinned source first. Resolve relative paths before changing cwd.
    paths = [root / "python", HERE, DEPS]
    if os.name == "nt":
        paths.append(HERE / ".deps")
    paths.extend(
        Path(p).absolute()
        for p in os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if p
    )
    return os.pathsep.join(dict.fromkeys(map(str, paths)))


SUITES = {
    "pr1": ["kernels/ops/kvcache/test_hisparse.py"],
    "pr2": ["kernels/ops/kvcache/test_hisparse_storage_kernel.py"],
    "cpu": [
        "unit/mem_cache/test_hisparse_storage.py",
        "unit/mem_cache/test_mflashkv_runtime.py",
    ],
}


def resolve(repo, pr1_only, internal=False):
    keys = ["base", "pr1"] if pr1_only else list(TREES)
    for revs in [INTERNAL_REVS] if internal else [REVS, INTERNAL_REVS]:
        cmd = [
            "git",
            "-C",
            str(repo),
            "rev-parse",
            *[revs[k] + "^{tree}" for k in keys],
        ]
        check = subprocess.run(cmd, capture_output=True, text=True)
        if check.returncode == 0 and check.stdout.split() == [TREES[k] for k in keys]:
            return revs
    raise RuntimeError(
        "Missing or mismatched PR1 snapshots. Fetch feat/hisparse-kernel-plan with --depth 4. See GPU.md"
    )


def resolve_pr2(repo):
    for revs in (REVS, INTERNAL_REVS):
        rev = revs["pr2"]
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", rev + "^{tree}"],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0 and result.stdout.strip() == TREES["pr2"]:
            return rev
    raise RuntimeError("Missing or mismatched PR2 snapshot. Fetch feat/hisparse-storage-mflashkv.")


def validate(path, suite):
    tests = ET.parse(path).findall(".//testcase")
    passed = {
        t.attrib["name"]
        for t in tests
        if all(t.find(tag) is None for tag in ["skipped", "failure", "error"])
    }
    expected = {"pr1": 43, "pr2": 18, "cpu": 28}[suite]
    required = {
        "test_logical_swap_plan_matches_host_refill[1]",
        "test_logical_swap_plan_matches_host_refill[2]",
        "test_logical_swap_validates_workspace",
        "test_logical_swap_replay_skips_failed_and_padded_requests",
        *(
            f"test_logical_swap_repeated_selection[{case}]"
            for case in ["hit", "miss", "nonadjacent", "block", "newest"]
        ),
    }
    if (
        len(passed) != expected
        or any(
            t.find("failure") is not None or t.find("error") is not None for t in tests
        )
        or len(tests) != expected + (8 if suite == "pr1" else 0)
        or (suite == "pr1" and not required <= passed)
        or (suite == "pr2" and "test_logical_plan_storage_commit_replay" not in passed)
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
    paths = ["python", "test", ".isort.cfg"]
    if os.name == "nt":
        # Windows tar needs symlink privileges for unrelated vendored headers.
        from zipfile import ZipFile

        with tempfile.TemporaryFile(dir=root.parent) as stream:
            subprocess.run(
                ["git", "-C", repo, "archive", "--format=zip", "-0", sha, *paths],
                stdout=stream,
                check=True,
            )
            with ZipFile(stream) as archive:
                archive.extractall(root)
        return
    with subprocess.Popen(
        ["git", "-C", repo, "archive", sha, *paths], stdout=subprocess.PIPE
    ) as git:
        subprocess.run(["tar", "-xf", "-", "-C", root], stdin=git.stdout, check=True)
        if git.wait():
            raise RuntimeError(f"Missing commit {sha} in {repo}. See GPU.md")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=HERE.parent / "sglang")
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--out", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--recheck", action="store_true")
    modes.add_argument(
        "--recheck-all-hit", action="store_const", dest="recheck", const="all-hit"
    )
    for opt in ["smoke", "dry-run", "pr1-only", "internal"]:
        parser.add_argument("--" + opt, action="store_true")
    for opt in ["rounds", "samples", "warmup"]:
        parser.add_argument("--" + opt, type=int)
    a = parser.parse_args()
    gpus = a.gpus.split(",")
    if any(not g.isdecimal() or str(int(g)) != g for g in gpus) or len(
        set(gpus)
    ) != len(gpus):
        parser.error("Use distinct CUDA indices, e.g. 0,1")
    if a.recheck and a.smoke:
        parser.error("Cannot combine recheck and smoke")
    revs = resolve(a.repo, a.pr1_only, a.internal)
    cfg = dict(
        gpus=gpus,
        smoke=a.smoke,
        revs=revs,
        pr1_only=a.pr1_only,
        recheck=a.recheck,
        trees={k: v for k, v in TREES.items() if k != "pr2" or not a.pr1_only},
    )
    for key, n, short, targeted in [
        ("rounds", 5, 1, 10),
        ("samples", 200, 10, 1000),
        ("warmup", 50, 3, 200),
    ]:
        v = getattr(a, key)
        if a.recheck:
            n = targeted
        cfg[key] = (short if a.smoke else n) if v is None else v
        if cfg[key] < 1:
            parser.error(key + " must be positive")
    jobs = list(schedule(gpus, cfg["rounds"]))
    if a.recheck:
        jobs = [job for job in jobs if job[-1] == "paired"]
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
                    paired=len(list(cases(a.smoke, False, a.recheck))),
                    logical=len(list(cases(a.smoke, True, a.recheck))),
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
    out = (
        a.out.resolve()
        if a.out
        else HERE / "results" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    out.mkdir(parents=True)
    print(out, flush=True)
    (out / "run.json").write_text(json.dumps(cfg, indent=2))
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:

        def run(g, rev, *args):
            root = Path(tmp) / rev
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=devices.get(g, ""),
                PYTHONPATH=pythonpath(root),
                SGLANG_JIT_CACHE_DIR=str(HERE / ".jit" / revs[rev]),
                SGLANG_CACHE_DIR=str(HERE / ".jit" / revs[rev] / "sglang"),
                TORCHINDUCTOR_CACHE_DIR=str(HERE / ".jit" / revs[rev] / "inductor"),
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
        for rev, sha in revs.items():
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
