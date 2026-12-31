"""Rebuild a report from a complete result directory. No CUDA imports."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import median
from benchmark_pr1 import REVS, INTERNAL_REVS, cases
from run_pr1_gpu import schedule, validate


def summarize(cfg, records, details=None):
    if cfg["revs"] not in (REVS, INTERNAL_REVS):
        raise ValueError("Revision mismatch")
    data = {}
    cards = {}
    for row in records:
        gpu = row["gpu"]
        key = gpu, tuple(row["case"]), row["round"], row["revision"]
        card = tuple(row[k] for k in ["uuid", "name", "torch", "cuda"])
        if cards.setdefault(gpu, card) != card or len(
            {v[0] for v in cards.values()}
        ) != len(cards):
            raise ValueError("GPU or environment mismatch")
        us = row["us"]
        n = 1 if row["case"][0].startswith("native") else cfg["samples"]
        if (
            key in data
            or len(us) != n
            or not all(math.isfinite(t) and t > 0 for t in us)
        ):
            raise ValueError(f"Duplicate or invalid samples {key}")
        data[key] = us
    groups = {}
    for gpu, rev, r, group in schedule(cfg["gpus"], cfg["rounds"]):
        for case in cases(cfg["smoke"], group == "logical", cfg.get("recheck", False)):
            key = gpu, case, r, cfg["revs"][rev]
            if key not in data:
                raise ValueError(f"Missing samples {key}")
            groups.setdefault((gpu, case), {}).setdefault(rev, []).append(data.pop(key))
    if data:
        raise ValueError("Unexpected samples")
    rows = []
    for (gpu, case), versions in groups.items():
        op, mode, b, h, k, rate, width, threads = case
        item = dict(
            gpu=gpu,
            op=op,
            mode=mode,
            batch=b,
            hot=h,
            k=k,
            miss_rate=rate,
            row_bytes=width,
            threads=threads,
            rounds=cfg["rounds"],
        )
        for rev in ["base", "pr1"]:
            vals = sorted(x for run in versions.get(rev, []) for x in run)
            item[rev + "_n"] = len(vals)
            for p in [50, 95, 99]:
                value = ""
                if vals:
                    if p == 50:
                        value = median(vals)
                    elif not op.startswith("native"):
                        value = vals[math.ceil(p * len(vals) / 100) - 1]
                item[f"{rev}_p{p}_us"] = value
            item[rev + "_GBps"] = (
                b * round(k * rate) * width / median(vals) / 1000
                if vals and "base" in versions
                else ""
            )
        item.update(delta_pct="", min_pct="", max_pct="", status="PR1 only")
        if "base" in versions:
            ds = [
                100 * (median(c) / median(a) - 1)
                for a, c in zip(versions["base"], versions["pr1"])
            ]
            d = median(ds)
            status = (
                "recheck"
                if cfg["smoke"] or len(ds) < 3
                else (
                    "flag"
                    if d > 5
                    else "investigate"
                    if d > 3
                    else "inspect"
                    if d > 1
                    else "ok"
                )
            )
            item.update(delta_pct=d, min_pct=min(ds), max_pct=max(ds), status=status)
            ab = [x for i, x in enumerate(ds) if (i + cfg["gpus"].index(gpu)) % 2 == 0]
            ba = [x for i, x in enumerate(ds) if (i + cfg["gpus"].index(gpu)) % 2 == 1]
            item.update(
                ab_pct=median(ab) if ab else "",
                ba_pct=median(ba) if ba else "",
                slower_rounds=sum(x > 0 for x in ds),
            )
            if details is not None and cfg.get("recheck"):
                details.extend(
                    [
                        "",
                        f"### GPU {gpu} · {mode} · B={b} · miss={rate}",
                        "",
                        "|Round|Order|Base µs|PR1 µs|Δ µs|Δ %|",
                        "|---:|---|---:|---:|---:|---:|",
                    ]
                )
                for i, delta in enumerate(ds):
                    order = "AB" if (i + cfg["gpus"].index(gpu)) % 2 == 0 else "BA"
                    base, pr1 = (median(versions[key][i]) for key in ("base", "pr1"))
                    details.append(
                        f"|{i + 1}|{order}|{base:.3f}|{pr1:.3f}|{pr1 - base:+.3f}|{delta:+.3f}|"
                    )
                details.extend(
                    [
                        "",
                        f"Paired median {d:+.3f}% · PR1 slower {item['slower_rounds']}/{len(ds)}",
                    ]
                )
                for label, group in (("AB", ab), ("BA", ba)):
                    if group:
                        details.append(f"- {label} median {median(group):+.3f}%")
                for p in (50, 95, 99):
                    details.append(
                        f"- P{p} {item[f'base_p{p}_us']:.3f} → {item[f'pr1_p{p}_us']:.3f} µs"
                    )
        rows.append(item)
    return cards, rows


def report(out):
    cfg = json.loads((out / "run.json").read_text())
    tests = [
        f"- {suite} {g} · " + validate(out / f"{suite}{g}.xml", suite)
        for suite, g in cfg["suites"]
    ]
    details = []
    with (out / "samples.jsonl").open() as f:
        cards, rows = summarize(cfg, map(json.loads, f), details)
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# HiSparse CUDA",
        "",
        f"{cfg['revs']['base'][:8]} → {cfg['revs']['pr1'][:8]} · {cfg['rounds']} rounds · smoke={cfg['smoke']}",
        f"PR1 tree {cfg.get('trees', {}).get('pr1', 'unknown')} · warmup={cfg.get('warmup')} · samples={cfg['samples']}",
        *tests,
    ]
    for gpu, (uuid, name, torch, cuda) in cards.items():
        lines.extend(
            [
                "",
                f"## GPU {gpu} · {name} · {uuid} · Torch {torch} · CUDA {cuda}",
                "",
                "Native values are medians of five-call means. Enhanced values are CUDA event medians in µs. Positive paired changes indicate slower execution.",
                "",
                "|Op|Mode|B/H/K/miss/bytes/threads|Base|PR1|Paired Δ %|Review|",
                "|---|---|---|---:|---:|---:|---|",
            ]
        )
        for row in rows:
            if row["gpu"] == gpu:
                keys = [
                    "op",
                    "mode",
                    "batch",
                    "hot",
                    "k",
                    "miss_rate",
                    "row_bytes",
                    "threads",
                    "base_p50_us",
                    "pr1_p50_us",
                    "delta_pct",
                    "status",
                ]
                vals = [
                    str(row[k])
                    if not isinstance(row[k], float) or k == "miss_rate"
                    else f"{row[k]:.3f}"
                    for k in keys
                ]
                lines.append(
                    "|" + "|".join(vals[:2] + ["/".join(vals[2:8])] + vals[8:]) + "|"
                )
    lines.extend(details)
    if details:
        print("\n".join(details))
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out / "report.md")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
