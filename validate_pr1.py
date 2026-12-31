"""Run all PR1 checks against pinned Git snapshots. Default: one CUDA GPU."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from benchmark_pr1 import TREES
from run_pr1_gpu import DEPS, HERE, export, pythonpath, resolve

METEORJSON = "meteorjson>=3.13.0,<4"
PROBE = """
from importlib.metadata import version
import sys
from packaging.version import Version
import meteorjson
v = version('meteorjson')
print(sys.executable, 'meteorjson', v, meteorjson.__file__)
if not Version('3.13.0') <= Version(v) < Version('4'):
    sys.exit('Incompatible meteorjson version')
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parent / "sglang")
    parser.add_argument("--gpus", default="0")
    for name in ("internal", "dry-run", "with-pr2", "strict-style", "install-missing"):
        parser.add_argument("--" + name, action="store_true")
    mode = parser.add_mutually_exclusive_group()
    for name in ("offline", "smoke", "recheck", "recheck-all-hit"):
        mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.offline and args.with_pr2:
        parser.error("--with-pr2 requires GPU execution")
    repo = args.repo.resolve()
    revs = resolve(repo, not args.with_pr2, args.internal)
    gpu = [
        sys.executable,
        "-B",
        HERE / "run_pr1_gpu.py",
        "--repo",
        repo,
        "--gpus",
        args.gpus,
    ]
    if args.internal:
        gpu.append("--internal")
    if not args.with_pr2:
        gpu.append("--pr1-only")
    if args.smoke:
        gpu.append("--smoke")
    elif args.recheck or args.recheck_all_hit:
        gpu.append("--recheck-all-hit" if args.recheck_all_hit else "--recheck")
    else:
        gpu.extend(["--rounds", "6"])
    if args.dry_run:
        print(
            "Tree + diff, style, runner tests, CPU edge oracle, NVRTC sm_89/sm_90a, JIT",
            flush=True,
        )
        if not args.offline:
            subprocess.run([*gpu, "--dry-run"], check=True)
        return
    result = HERE / "results" / datetime.now().strftime("validation-%Y%m%d-%H%M%S-%f")
    result.mkdir(parents=True)
    print(result, flush=True)
    summary = result / "report.md"
    lines = [
        "# HiSparse PR1 validation",
        "",
        f"{revs['base']} -> {revs['pr1']}",
        f"Candidate tree {TREES['pr1']}",
        "",
        "[Console log](validation.log)",
        "",
    ]

    def status(msg):
        print(msg, flush=True)
        lines.append("- " + msg)
        summary.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with (
        tempfile.TemporaryDirectory(dir=HERE) as temp,
        (result / "validation.log").open("w", encoding="utf-8") as log,
    ):
        root = Path(temp) / "pr1"
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONUTF8="1",
            HF_HUB_OFFLINE="1",
            MAX_JOBS="1",
            HISPARSE_REPO=str(root),
            SGLANG_JIT_CACHE_DIR=str(Path(temp) / "jit"),
            PYTEST_ADDOPTS="",
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        )
        for key in (
            "SGLANG_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR",
            "CUDA_CACHE_PATH",
        ):
            env[key] = str(Path(temp) / key)
        if os.name == "nt":
            env["PATH"] = str(HERE / ".deps/bin") + os.pathsep + env["PATH"]
        env["PYTHONPATH"] = pythonpath(root)

        def run(name, *cmd, where=HERE, cuda=False):
            print("==", name, flush=True)
            print("==", name, file=log, flush=True)
            with subprocess.Popen(
                cmd,
                cwd=where,
                env=dict(os.environ, PYTHONUTF8="1") if cuda else env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            ) as child:
                for line in child.stdout:
                    print(line, end="", flush=True)
                    print(line, end="", file=log, flush=True)
                if child.wait():
                    status("FAIL " + name)
                    raise SystemExit(child.returncode)
            status("PASS " + name)

        python = [sys.executable, "-B"]
        probe = [*python, "-c", PROBE]
        if subprocess.run(probe, env=env, cwd=HERE, capture_output=True).returncode:
            if args.install_missing:
                run(
                    "Install isolated meteorjson",
                    *python,
                    "-m",
                    "pip",
                    "install",
                    "--only-binary=:all:",
                    "--no-deps",
                    "--upgrade",
                    "--target",
                    DEPS,
                    METEORJSON,
                )
            else:
                status(
                    f"Missing or incompatible {METEORJSON}. Retry with --install-missing (target {DEPS})."
                )
        run("meteorjson import and version", *probe)
        run(
            "Git whitespace",
            "git",
            "-C",
            repo,
            "diff",
            "--check",
            revs["base"],
            revs["pr1"],
        )
        try:
            export(repo, root, revs["pr1"])
        except Exception:
            status("FAIL pinned source snapshot")
            raise
        status("PASS pinned source snapshot")
        files = subprocess.check_output(
            ["git", "-C", repo, "diff", "--name-only", revs["base"], revs["pr1"]],
            text=True,
        ).splitlines()
        py = [p for p in files if p.endswith(".py")]
        cu = [p for p in files if p.endswith(".cuh")]
        for tool, options in [
            ("ruff", ["check", "--no-cache", "--select", "F401,F821,F823,UP037", *py]),
            ("ruff", ["format", "--no-cache", "--check", *py]),
            ("isort", ["--check-only", *py]),
            ("clang-format", ["--dry-run", "--Werror", "--style=file", *cu]),
            ("codespell", files),
        ]:
            path = shutil.which(tool, path=env["PATH"])
            if path:
                run(tool + " " + options[0], path, *options, where=root)
            elif tool == "isort" and (HERE / ".deps/isort").exists():
                run(tool, sys.executable, "-B", "-m", tool, *options, where=root)
            elif args.strict_style:
                status("FAIL missing " + tool)
                raise SystemExit(1)
            else:
                status("SKIP missing " + tool)
        run(
            "Validation tool tests",
            *python,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            HERE / "test_pr1_tools.py",
            f"--junitxml={result / 'tools.xml'}",
        )
        run("CPU selection and workspace checks", *python, HERE / "check_pr1_edges.py")
        run(
            "NVRTC sm_89 and sm_90a",
            *python,
            HERE / "compile_hisparse_device.py",
            "--arch",
            "sm_89",
            "sm_90a",
        )
        dry = os.name == "nt"
        run(
            "JIT plans" if dry else "NVCC sm_90a link and exports",
            *python,
            "-c",
            f"from verify_pr1 import offline_jit; offline_jit({dry})",
            where=root,
        )
        if dry:
            status("SKIP Linux NVCC wrapper link on Windows")
        if args.offline:
            status("OFFLINE ONLY. CUDA execution and timings pending.")
            print(summary, flush=True)
            return
        run("CUDA tests and benchmarks", *gpu, "--out", result / "gpu", cuda=True)
        status("[GPU summary and timing data](gpu/summary.csv)")
        summary.write_text(
            summary.read_text(encoding="utf-8")
            + "\n"
            + (result / "gpu/report.md").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    print(summary, flush=True)


if __name__ == "__main__":
    main()
