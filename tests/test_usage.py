"""Model-call history survives retries, interruptions, concurrent workers and older runs."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event
from time import monotonic, sleep

import pytest
from test_telemetry import REVIEW, SOLUTION, manifest

from vlm_curator.backend import BackendError, record_usage
from vlm_curator.cli import main
from vlm_curator.config import RolloutSettings
from vlm_curator.datasets.scaffold import default_config
from vlm_curator.monitor.queries import events, job_detail, run_info
from vlm_curator.pipeline.runner import run
from vlm_curator.pipeline.usage import usage_report
from vlm_curator.workflow import steps_workflow


class Model:
    def generate(self, request):
        record_usage(
            {
                "prompt_tokens": 3,
                "completion_tokens": 4,
                "total_tokens": 7,
                "cost_usd": 0.125,
                "data": "private provider info",
            }
        )
        if request.operation == "score_rollout":
            return {"score": 90}
        return SOLUTION if request.role == "teacher" else REVIEW


def test_two_ranges_two_rubrics_have_separate_measurements_and_no_private_data(tmp_path):
    config = default_config()
    config.pipeline.workflow = steps_workflow(["solve", "check-solve", "rewrite", "judge_solution"])
    config.pipeline.rollouts = [
        RolloutSettings(
            input=node,
            output=node,
            count=2,
            rubrics=[{"kind": "judge", "prompt": "first"}, {"kind": "judge", "prompt": "second"}],
        )
        for node in ("solve", "rewrite-1")
    ]
    root = tmp_path / "out"
    summary = run(config, manifest(tmp_path, 12), root, backend=Model())
    usage = usage_report(root)
    assert usage == summary["usage"] == json.loads((root / "summary.json").read_text())["usage"]
    assert run_info(root, None, False, detail=True)["usage"] == usage
    assert usage["tracked"] and not usage["partial_history"]
    assert usage["totals"]["calls"] == 12 * 13
    assert usage["totals"]["total_tokens"] == 12 * 13 * 7
    assert usage["by_node"]["score_rollout"]["calls"] == 12 * 8
    assert usage["cost_per_accepted_usd"] == 13 * 0.125
    assert "check" not in usage["by_node"]
    single = usage_report(root, sample="private-id-7")
    assert single["totals"]["calls"] == len(single["history"]) == 13
    assert single["by_node"]["solve"]["reported"]["cost_usd"] == 2
    assert single["by_node"]["rewrite-1"]["input_tokens"] == 6
    assert single["by_node"]["judge_solution"]["output_tokens"] == 4
    assert single["history"][-1]["range_id"] is None
    assert "private" not in str(single)
    timeline = events(root, None, 50, job_id=8)["items"]
    scorers = [e for e in reversed(timeline) if e["stage"] == "score_rollout"]
    assert [(e["range_id"], e["draw_index"]) for e in scorers] == [
        ("solve..solve", 1),
        ("solve..solve", 2),
        ("rewrite-1..rewrite-1", 1),
        ("rewrite-1..rewrite-1", 2),
    ]
    assert all(len(event["calls"]) == 2 for event in scorers)
    assert all(event["calls"][0]["elapsed_ms"] >= 0 for event in scorers)
    assert "calls" not in next(e for e in timeline if e["stage"] == "check")
    assert "private provider" not in str(timeline)
    assert "cost_usd" not in (root / "sft.jsonl").read_text()
    with pytest.raises(ValueError, match="Sample not found"):
        usage_report(root, sample="unknown")


def test_partial_reports_unknown_cost_and_recovery_across_resume(tmp_path):
    class Failed:
        def generate(self, request):
            record_usage({"total_tokens": 17})
            raise BackendError("private failure reason")

    config, source, root = default_config(), manifest(tmp_path), tmp_path / "out"
    run(config, source, root, backend=Failed())
    stats = usage_report(root)
    assert stats["totals"]["errors"] == 1
    assert stats["totals"]["cost_usd"] is None
    assert stats["totals"]["input_tokens"] is None
    assert "private" not in str(stats)
    second = run(config, source, root, backend=Model(), resume=True)["usage"]
    assert second["totals"]["calls"] == 3
    assert second["totals"]["total_tokens"] == 31
    assert second["totals"]["cost_usd"] == 0.25
    assert second["totals"]["reported"]["cost_usd"] == 2
    assert second["cost_per_accepted_usd"] is None
    single = usage_report(root, sample="private-id-0")
    assert single["history"][0]["failed"]
    assert single["totals"] == second["totals"]
    assert run(config, source, root, backend=Model(), resume=True)["usage"] == second


def test_usage_during_live_call_is_read_only_and_attached_to_correct_event(tmp_path):
    waiting, release = Event(), Event()

    class Blocking:
        def generate(self, request):
            if request.role == "teacher":
                record_usage({"cost_usd": 0, "total_tokens": 10})
                return SOLUTION
            waiting.set()
            assert release.wait(5)
            record_usage({"cost_usd": 0})
            return REVIEW

    root = tmp_path / "live"
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(run, default_config(), manifest(tmp_path), root, backend=Blocking())
        try:
            assert waiting.wait(4)
            deadline = monotonic() + 3
            while usage_report(root)["totals"]["calls"] < 1 and monotonic() < deadline:
                sleep(0.01)
            assert usage_report(root)["totals"]["calls"] == 1
            (event,) = events(root, None, 1, stage="judge_solution")["items"]
            assert "calls" not in event
        finally:
            release.set()
        totals = future.result()["usage"]
    assert totals["cost_per_accepted_usd"] == 0
    assert totals["totals"]["total_tokens"] == 10
    assert totals["totals"]["reported"]["total_tokens"] == 1
    (done,) = events(root, None, 1, stage="judge_solution")["items"]
    assert done["id"] == event["id"] and done["calls"][0]["cost_usd"] == 0


def test_legacy_history_does_not_fabricate_costs(tmp_path):
    config, source, root = default_config(), manifest(tmp_path), tmp_path / "out"
    run(config, source, root, backend=Model())
    with closing(sqlite3.connect(root / "state.sqlite3")) as db:
        db.executescript("""
            DROP TABLE model_calls;
            DROP TABLE node_usage;
            DROP TABLE event_ranges;
            CREATE TABLE old AS SELECT meta FROM run;
            DROP TABLE run;
            ALTER TABLE old RENAME TO run;
        """)
    assert usage_report(root) == {"tracked": False}
    assert events(root, None, 5)["items"]
    assert run_info(root, None, False, detail=True)["usage"] == {"tracked": False}
    usage = run(config, source, root, backend=Model(), resume=True)["usage"]
    assert usage["partial_history"]
    assert usage["totals"]["cost_usd"] is None
    assert usage["cost_per_accepted_usd"] is None
    with pytest.raises(ValueError, match="checkpoint"):
        usage_report(tmp_path / "absent")
    assert not (tmp_path / "absent").exists()


def test_experiment_tracks_cost_and_attempts_without_any_training_rows(tmp_path):
    config = default_config()
    config.pipeline.quality_mode = "experiment"
    config.pipeline.workflow = steps_workflow(["solve"])
    root = tmp_path / "out"
    stats = run(config, manifest(tmp_path), root, backend=Model())
    assert stats["counts"] == {"accepted": 1}
    assert stats["quality_mode"] == "experiment"
    assert stats["usage"]["totals"]["calls"] == 1
    assert (root / "audit.jsonl").read_bytes()
    assert not (root / "sft.jsonl").read_bytes()
    assert not (root / "pretrain.jsonl").read_bytes()
    assert job_detail(root, 1)["training"] is None
    assert run_info(root, None, False)["exports"] == []


def test_cli_shows_live_measurements_and_never_creates_a_missing_run(tmp_path, capsys):
    root = tmp_path / "usage"
    assert main(["usage", str(root)]) == 2
    assert "checkpoint" in capsys.readouterr().err and not root.exists()
    result = run(default_config(), manifest(tmp_path), root, backend=Model())
    assert main(["usage", str(root)]) == 0
    assert json.loads(capsys.readouterr().out) == result["usage"]
    assert main(["usage", str(root), "--sample", "private-id-0"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [call["node"] for call in data["history"]] == ["solve", "judge_solution"]
    assert data["cost_per_accepted_usd"] == 0.25
    assert main(["usage", str(root), "--sample", "private-id-missing"]) == 2
    assert "private" not in capsys.readouterr().err


def test_unfinished_shutdown_marks_partial_history_on_resume(tmp_path):
    config, path, root = default_config(), manifest(tmp_path), tmp_path / "out"
    run(config, path, root, backend=Model())
    with closing(sqlite3.connect(root / "state.sqlite3")) as db, db:
        db.execute("INSERT INTO events (ts,stage,attempt) VALUES (1,'resumed',0)")
    result = run(config, path, root, backend=Model(), resume=True)["usage"]
    assert result["partial_history"] and result["cost_per_accepted_usd"] is None
    assert result["totals"]["cost_usd"] == 0.25
