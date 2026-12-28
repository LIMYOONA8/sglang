"""Rebuild a report from a complete result directory. No CUDA imports."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import median
from benchmark_pr1 import REVS, cases
from run_pr1_gpu import schedule, validate


def summarize(cfg, records):
    if cfg["revs"] != REVS:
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
        for case in cases(cfg["smoke"], group == "logical"):
            key = gpu, case, r, REVS[rev]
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
        rows.append(item)
    return cards, rows


def report(out):
    cfg = json.loads((out / "run.json").read_text())
    tests = [
        f"- {suite} {g} · " + validate(out / f"{suite}{g}.xml", suite)
        for suite, g in cfg["suites"]
    ]
    with (out / "samples.jsonl").open() as f:
        cards, rows = summarize(cfg, map(json.loads, f))
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# HiSparse CUDA",
        "",
        f"ee08a3c5 → d79dc6d6 · {cfg['rounds']} rounds · smoke={cfg['smoke']}",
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
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out / "report.md")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
