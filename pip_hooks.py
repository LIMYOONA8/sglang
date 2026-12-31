"""Build a pip-backed pre-commit config for the pinned PR1 pre-commit stage."""

import sys
from pathlib import Path

PACKAGES = {
    "pre-commit-hooks": "pre-commit-hooks==6.0.0",
    "isort": "isort==7.0.0",
    "ruff-pre-commit": "ruff==0.15.1",
    "codespell": "codespell==2.4.1",
    "mirrors-clang-format": "clang-format==20.1.7",
    "nbstripout": "nbstripout==0.9.0",
}

# Entry points and file selectors for the pinned hook versions. Project overrides
# (including clang-format types_or and both ruff invocations) take precedence.
ENTRIES = {
    "trailing-whitespace": "trailing-whitespace-fixer",
    "debug-statements": "debug-statement-hook",
    "ruff": "ruff check --force-exclude",
    "ruff-format": "ruff format --force-exclude",
    "clang-format": "clang-format -i",
}
TYPES = {
    "check-symlinks": "symlink",
    "destroyed-symlinks": "file",
    "check-yaml": "yaml",
    "check-toml": "toml",
    "check-ast": "python",
    "debug-statements": "python",
    "nbstripout": "jupyter",
    "check-added-large-files": "file",
    "no-commit-to-branch": "file",
}


def build(config):
    repos = []
    for repo in config["repos"]:
        if repo["repo"] == "local":
            repos.append(repo)
            continue
        if all(h.get("stages") == ["manual"] for h in repo["hooks"]):
            continue
        project = repo["repo"].split("/")[-1]
        if PACKAGES[project].split("==")[1] != repo["rev"].removeprefix("v"):
            raise ValueError("Hook version mismatch for " + project)
        hooks = []
        for hook in repo["hooks"]:
            key = hook["id"]
            opts = dict(name=key, entry=ENTRIES.get(key, key), language="system")
            if key == "isort":
                opts.update(
                    types_or=["cython", "pyi", "python"],
                    require_serial=True,
                    args=["--filter-files"],
                )
            elif key in ("ruff", "ruff-format"):
                opts.update(types_or=["python", "pyi", "jupyter"], require_serial=True)
            elif key != "clang-format":
                opts["types"] = [TYPES.get(key, "text")]
            if key == "no-commit-to-branch":
                opts.update(pass_filenames=False, always_run=True)
            hooks.append({**opts, **hook})
        repos.append(dict(repo="local", hooks=hooks))
    return {**config, "repos": repos}


if __name__ == "__main__":
    import yaml

    src = yaml.safe_load(Path(".pre-commit-config.yaml").read_text(encoding="utf8"))
    Path(sys.argv[1]).write_text(
        yaml.safe_dump(build(src), sort_keys=False), encoding="utf8"
    )
