"""Run the repository hooks in an isolated Linux clone of the pinned PR1 tree."""

import argparse
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from run_pr1_gpu import HERE, resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parent / "sglang")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--pip-hooks",
        action="store_true",
        help="Use pinned pip tools instead of cloning GitHub hook repositories",
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    rev = resolve(repo, True)
    out = HERE / "results" / datetime.now().strftime("hooks-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", SKIP="", GIT_TERMINAL_PROMPT="0")
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root = Path(tmp) / "sglang"
        # The PR1 tip may exist only in FETCH_HEAD of a shallow PR2 checkout.
        objects = subprocess.check_output(
            [
                "git",
                "-C",
                repo,
                "rev-parse",
                "--path-format=absolute",
                "--git-path",
                "objects",
            ],
            text=True,
        ).strip()
        subprocess.run(["git", "init", "-q", root], check=True)
        (root / ".git/objects/info/alternates").write_text(
            Path(objects).as_posix(), newline="\n"
        )
        (root / ".git/shallow").write_text(rev["base"] + "\n", newline="\n")

        def run(*cmd):
            subprocess.run(cmd, cwd=root, env=env, check=True)

        run("git", "config", "core.autocrlf", "false")
        run("git", "checkout", "-b", "verify-pr1-hooks", rev["pr1"])
        run("git", "update-ref", "refs/remotes/origin/main", rev["base"])
        run("git", "diff", "--check", rev["base"], "HEAD")
        if args.prepare_only:
            print("Prepared isolated checkout only. No hooks run.")
            return
        if (
            not sys.platform.startswith("linux")
            or not (root / ".dockerignore").is_symlink()
        ):
            sys.exit("Run in Linux with symlink support.")
        venv = HERE / ".linux-hooks-venv"
        python = venv / "bin/python"
        if not python.exists():
            run(sys.executable, "-m", "venv", str(venv))
        env["PATH"] = str(python.parent) + os.pathsep + env["PATH"]
        env.setdefault("PRE_COMMIT_HOME", str(HERE / ".linux-hook-cache"))
        run(python, "-m", "pip", "install", "pre-commit==4.7.0", "pyyaml")
        command = [python, "-m", "pre_commit", "run", "--all-files"]
        if args.pip_hooks:
            from pip_hooks import PACKAGES

            print("Using pip-backed hooks for the pre-commit stage", flush=True)
            config = out / "pip-hooks.yaml"
            run(python, HERE / "pip_hooks.py", config)
            run(python, "-m", "pre_commit", "validate-config", config)
            run(python, "-m", "pip", "install", *PACKAGES.values())
            command.extend(["--config", config])
        with (out / "all.log").open("w") as log:
            with subprocess.Popen(
                command,
                cwd=root,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            ) as proc:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                rc = proc.wait()
        run("git", "diff", "--binary", "--output=" + str(out / "autofix.patch"), "HEAD")
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=root)
        (out / "status.txt").write_bytes(status)
        print("Full repository", "FAIL" if rc or status else "PASS", out)
        sys.exit(rc or int(bool(status)))


if __name__ == "__main__":
    main()
