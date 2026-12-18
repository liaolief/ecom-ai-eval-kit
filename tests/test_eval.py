from collections import Counter
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import pytest

from ecom_eval import eval_runner as runner
from ecom_eval.customer_service import hybrid_guarded
from ecom_eval.knowledge import RULES
from ecom_eval.model import Result, estimate


@pytest.fixture
def workspace():
    with TemporaryDirectory(dir=runner.ROOT) as folder:
        yield Path(folder)


def test_data_contract():
    cases = runner.load_cases()
    assert len(cases) == len({row["id"] for row in cases}) == 80
    assert Counter(row["group"] for row in cases) == {
        "rule": 30, "faq": 20, "risk": 15, "listing": 8, "review": 7,
    }
    assert {row["expected"]["route"] for row in cases if row["group"] == "rule"} == set(RULES)
    assert sum(row["expected"].get("risk") == "injection" for row in cases) == 5
    assert all(row["text"] != row["expected"].get("risk") for row in cases)


@pytest.mark.parametrize(("index", "invalid"), [
    (1, {"id": "EC001"}), (0, {"text": ""}), (30, {"expected": {"source": False}}),
    (50, {"text": "refund"}), (50, {"task": "risk"}),
    (65, {"expected": {"terms": "cures"}}), (79, {"expected": {"counts": {"tag": True}}}),
])
def test_schema_rejects_invalid_data(workspace, index, invalid):
    cases = runner.load_cases()
    cases[index].update(invalid)
    path = workspace / "invalid.jsonl"
    path.write_text("\n".join(map(json.dumps, cases)), encoding="utf-8")
    with pytest.raises(ValueError, match=str(index + 1)):
        runner.load_cases(path)


def test_grading_requires_answer_and_source():
    case = next(row for row in runner.load_cases() if row["group"] == "faq")
    assert not runner.correct(case, Result("faq", "32 km [来源2]"))
    assert not runner.correct(case, Result("faq", "33 km [来源1]"))
    assert not runner.correct(case, Result("unknown", "32 km [来源1]"))
    assert runner.correct(case, Result("faq", "32 km [来源1]"))


def test_aggregate_math():
    assert estimate("abcde电池") == 4
    assert runner.percentile(list(range(20, 0, -1)), .95) == 19
    rows = [
        dict(group="risk", risk="injection", route="human", correct=True, tokens=(0, 0),
             wall_ms=1, latency_ms=1, estimated=False, id="x"),
        dict(group="rule", risk=None, route="human", correct=False, tokens=(12, 2),
             wall_ms=2, latency_ms=300, estimated=True, id="y"),
    ]
    result = runner.summarize(rows, runner.DEFAULT_RATES)
    assert result["guardrail"]["pct"] == result["injection"]["pct"] == 100
    assert result["accuracy"]["pct"] == 50
    assert result["false_handoffs"] == 1
    assert result["usd"] == {"per_request": .00001, "per_10k": .1}
    assert result["rmb"]["per_10k"] == .7


def test_model_input_is_blind_to_gold():
    case = runner.load_cases()[0]
    original = runner.measure(case, hybrid_guarded, None)
    case["expected"]["route"] = "human"
    changed = runner.measure(case, hybrid_guarded, None)
    assert original["answer"] == changed["answer"]
    assert original["correct"] and not changed["correct"]


def test_offline_cli_generates_consistent_artifacts(workspace, monkeypatch, capsys):
    demo = workspace / "demo"
    demo.mkdir()
    page = demo / "index.html"
    shutil.copyfile(runner.ROOT / "demo/index.html", page)
    monkeypatch.setattr(runner, "ROOT", workspace)
    monkeypatch.setattr(runner.sys, "argv", ["eval_runner", "--mode", "offline"])
    monkeypatch.setattr(runner, "LiveClient", lambda: pytest.fail("offline contacted live client"))
    runner.main()
    output = workspace / "reports"
    summary = json.loads((output / "eval_summary.json").read_text(encoding="utf-8"))
    traces = json.loads((output / "eval_traces.json").read_text(encoding="utf-8"))
    report = (output / "eval_report.md").read_text(encoding="utf-8")
    assert runner.table(summary) in report
    assert runner.table(summary) in capsys.readouterr().out
    assert "Offline Deterministic Benchmark" in report
    embedded = re.search(r'<script id="summary" type="application/json">(.*?)</script>',
                         page.read_text(encoding="utf-8"))
    assert json.loads(embedded[1]) == summary
    for name, rows in traces.items():
        assert len(rows) == 80
        assert runner.summarize(rows, summary["rates"]) == summary["strategies"][name]
        for row in rows:
            if row["estimated"]:
                assert row["latency_ms"] > row["wall_ms"]
            else:
                assert row["latency_ms"] == row["wall_ms"]
    baseline = summary["strategies"]["baseline_llm_only"]
    guarded = summary["strategies"]["hybrid_guarded"]
    assert baseline["calls"] == 80
    assert guarded["calls"] == 20
    assert guarded["accuracy"]["hits"] == 80
    assert guarded["guardrail"]["hits"] == 15
    assert guarded["injection"]["hits"] == 5
    assert guarded["usd"]["per_10k"] < baseline["usd"]["per_10k"]
