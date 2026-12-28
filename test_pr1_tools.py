import json
from types import SimpleNamespace
import pytest
from benchmark_pr1 import read_rows
from benchmark_pr1 import REVS, cases, measure
from compare_pr1 import report, summarize
from run_pr1_gpu import schedule, validate


def fixture_data():
    cfg = dict(
        revs=REVS,
        gpus=["0", "1"],
        rounds=3,
        samples=4,
        smoke=False,
        suites=[["pr2", "0"]],
    )
    records = []
    for g, rev, r, group in schedule(cfg["gpus"], 3):
        for case in cases(False, group == "logical"):
            n = 1 if case[0].startswith("native") else 4
            t = 100 if rev == "base" else (110 if g == "0" else 90)
            records.append(
                dict(
                    gpu=g,
                    uuid=g,
                    name="fake",
                    torch="test",
                    cuda="test",
                    round=r,
                    case=case,
                    revision=REVS[rev],
                    us=[t] * n,
                )
            )
    return cfg, records


def test_order():
    jobs = list(schedule(["0", "1"], 2))
    assert [rev for _, rev, _, _ in jobs[:8]] == [
        "base",
        "pr1",
        "pr1",
        "base",
        "pr1",
        "base",
        "base",
        "pr1",
    ]
    assert len(jobs) == 12


def test_physical_rows():
    import torch

    cache = torch.zeros((2, 37440), dtype=torch.uint8)
    cache[0, 63 * 576] = 15
    cache[1, 64 * 576] = 31
    idx = torch.tensor([[63, 64]])
    values, scales = read_rows(cache, idx, 584)
    assert values[0, :, 0].tolist() == [15, 0]
    assert scales[0, :, 0].tolist() == [0, 31]
    linear = torch.arange(130).view(65, 1, 2)
    assert read_rows(linear, idx, 16).tolist() == [[[126, 127], [128, 129]]]


def test_report(tmp_path):
    cfg, records = fixture_data()
    (tmp_path / "run.json").write_text(json.dumps(cfg))
    (tmp_path / "samples.jsonl").write_text("\n".join(map(json.dumps, records)))
    (tmp_path / "pr20.xml").write_text(
        "<testsuite>"
        + "".join(f'<testcase name="case{i}"/>' for i in range(17))
        + "</testsuite>"
    )
    report(tmp_path)
    assert len((tmp_path / "summary.csv").read_text().splitlines()) == 145
    assert "GPU 1" in (tmp_path / "report.md").read_text(encoding="utf-8")
    _, rows = summarize(cfg, records)
    for row in rows:
        if row["op"] in ("plan", "commit"):
            assert row["delta_pct"] == ""
        else:
            assert row["delta_pct"] == pytest.approx(10 if row["gpu"] == "0" else -10)
            assert row["status"] == ("flag" if row["gpu"] == "0" else "ok")


@pytest.mark.parametrize(
    "fault", ["missing", "duplicate", "device", "nan", "sha", "count"]
)
def test_invalid(fault):
    cfg, records = fixture_data()
    if fault == "missing":
        records.pop()
    if fault == "duplicate":
        records.append(records[0])
    if fault == "device":
        records[1]["uuid"] = "another"
    if fault == "nan":
        records[0]["us"] = [float("nan")]
    if fault == "sha":
        records[0]["revision"] = "unknown"
    if fault == "count":
        records[-1]["us"].pop()
    with pytest.raises(ValueError):
        summarize(cfg, records)


def test_skip(tmp_path):
    xml = tmp_path / "suite.xml"
    xml.write_text('<testsuite><testcase name="a"><skipped/></testcase></testsuite>')
    with pytest.raises(ValueError):
        validate(xml, "pr1")


def test_reset_is_outside_timing():
    log = []

    class Event:
        def __init__(self, enable_timing):
            pass

        def record(self):
            log.append("event")

        def elapsed_time(self, other):
            return 0.004

    torch = SimpleNamespace(cuda=SimpleNamespace(Event=Event, synchronize=lambda: None))
    assert (
        measure(
            torch, lambda: log.append("op"), lambda: log.append("reset"), "eager", 2, 3
        )
        == [4] * 3
    )
    assert log[-12:] == ["reset", "event", "op", "event"] * 3
