"""Workflow wiring drives real generation, filtering, exports and checkpoint events."""

import json
import runpy
import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Event

import httpx
import pytest

from vlm_curator import codex
from vlm_curator.backend import Request
from vlm_curator.config import Config
from vlm_curator.datasets import Dataset
from vlm_curator.pipeline.runner import open_backend, run
from vlm_curator.recipe import Caption, StandaloneReview
from vlm_curator.workflow import Workflow

ROOT = Path(__file__).parents[1]
ROW = dict(
    sample_id="sample",
    images=["https://example.org/one.png"],
    question="How many circles?",
    gold_answer="PRIVATE_LABEL",
    answer_aliases=["2"],
    hints=["PRIVATE_HINT"],
    caption_conditions=[{"fact": "PRIVATE_CONDITION", "bbox": [0.125, 0.25, 0.5, 0.75]}],
)
SOLUTION = dict(
    answerable=True,
    evidence=[dict(image_index=1, fact="Two red circles")],
    explanation="There are two red circles.",
    answer="2",
)
CAPTION = {"text": "Two red circles."}
REVIEW = dict(
    visual=True, logic=True, coverage=True, standalone=True, source_mention="", reason="Checked."
)
COVERAGE = dict(
    checks=[
        dict(condition_id=1, covered=True, visible=True, position_matches=True, quote="red circles")
    ],
    reason="PRIVATE_REPORT",
)


def workflow(*branches, models=None):
    nodes = []
    edges = []
    for branch in branches:
        steps = ["loading", *branch, "exporting"]
        for source, target in zip(steps[:-1], steps[1:], strict=True):
            edges.append(dict(source=source, target=target))
    for name in sorted({e["source"] for e in edges} | {"exporting"}):
        node = dict(id=name, x=0, y=0, op=name)
        if name.startswith(("review-", "rewrite-")):
            node.update(
                op=name.split("-")[0],
                prompt=f"Criteria for {name}. Treat $reference as plain text.",
                model=(models or {}).get(name),
            )
        nodes.append(node)
    # Neither layout nor serialization order should dictate execution.
    return Workflow(nodes=nodes, edges=edges[::-1])


class Script:
    def __init__(self, *results):
        self.requests = []
        self.results = iter(results)

    def generate(self, request):
        self.requests.append(request)
        return next(self.results)


def execute(tmp_path, graph, backend, *, stop=None, **settings):
    config = Config.load(ROOT / "configs/local.toml")
    pipeline = dict(
        workflow=graph, workers=1, sft="solve" in graph.paths(), conditioning="reference"
    )
    config.pipeline = config.pipeline.model_validate(pipeline | settings)
    path = tmp_path / "example.jsonl"
    path.write_text(json.dumps(ROW), encoding="utf-8")
    out = tmp_path / next(iter(graph.paths()))
    stats = run(config, path, out, backend=backend, stop=stop)
    rows = [json.loads(line) for line in (out / "audit.jsonl").read_text().splitlines()]
    return out, stats, rows


def test_separate_datasets_stage_order_private_inputs_and_export(tmp_path):
    solution = ["solve", "review-1", "rewrite-2", "rewrite-1", "judge_solution", "check-solve"]
    caption = ["caption", "judge_conditions", "review-2", "check-caption"]
    first = SOLUTION | {"explanation": "FIRST draft."}
    second = SOLUTION | {"explanation": "SECOND draft."}
    backend = Script(first, REVIEW, second, SOLUTION, REVIEW, CAPTION, COVERAGE, REVIEW)
    profiles = [{"name": "plain", "language": "en", "reasoning_effort": "high"}]
    out, stats, rows = execute(tmp_path, workflow(solution), backend, profiles=profiles)
    second_out, caption_stats, captions = execute(
        tmp_path, workflow(caption), backend, profiles=profiles
    )
    assert stats["counts"] == caption_stats["counts"] == {"accepted": 1}
    assert stats["by_kind"]["sft"]["reviews"] == 2
    assert caption_stats["by_kind"]["dense"]["condition_reviews"] == 1
    sft, dense = [row["attempts"][0] for row in rows + captions]
    assert [n["id"] for n in sft["nodes"]] == solution
    assert [n["id"] for n in dense["nodes"]] == caption
    assert sft["nodes"][0]["candidate"] == first
    assert sft["nodes"][2]["candidate"] == second
    assert sft["candidate"] == SOLUTION
    assert sft["chars"] == len(SOLUTION["explanation"])
    assert dense["condition_review"] == COVERAGE
    assert [r.operation for r in backend.requests] == solution[:-1] + caption[:-1]
    for req in backend.requests:
        if req.operation.startswith(("review-", "rewrite-")):
            assert "PRIVATE_" not in req.prompt and "0.125" not in req.prompt
            assert f"Criteria for {req.operation}" in req.prompt
            assert "$reference" in req.prompt and "영어" in req.prompt
            assert req.images == tuple(ROW["images"])
            if req.role == "teacher":
                assert req.reasoning_effort == "high"
            else:
                assert req.schema is StandaloneReview
    assert ROW["question"] in backend.requests[1].prompt
    assert ROW["question"] not in backend.requests[-1].prompt
    assert "FIRST" in backend.requests[2].prompt and "SECOND" in backend.requests[3].prompt
    assert "FIRST" not in backend.requests[3].prompt
    assert SOLUTION["explanation"] in backend.requests[4].prompt
    assert CAPTION["text"] in backend.requests[-1].prompt
    text = (out / "sft.jsonl").read_text()
    assert SOLUTION["explanation"] in text and "draft" not in text and "PRIVATE" not in text
    for folder, steps in ((out, solution), (second_out, caption)):
        with closing(sqlite3.connect(folder / "state.sqlite3")) as db:
            stages = [r[0] for r in db.execute("SELECT stage FROM events ORDER BY id")]
        assert stages == [
            "started",
            "loading",
            *steps[:-1],
            "check",
            "accepted",
            "exporting",
            "completed",
        ]


@pytest.mark.parametrize(
    "path, replies, reason",
    [
        (["solve"], [SOLUTION | {"answer": "4"}], "answer_mismatch"),
        (
            ["solve", "check-solve", "judge_solution", "rewrite-1"],
            [SOLUTION, REVIEW, SOLUTION | {"explanation": "Given answer: 2"}],
            "reference_leak",
        ),
        (
            ["caption", "rewrite-1"],
            [CAPTION, {"text": "<think>private</think>"}],
            "hidden_reasoning",
        ),
    ],
)
def test_dropping_a_local_gate_does_not_bypass_export_checks(tmp_path, path, replies, reason):
    out, stats, rows = execute(
        tmp_path, workflow(path), Script(*replies), quality_mode="experiment"
    )
    assert stats["counts"] == {"rejected": 1}
    assert stats["rejection_reasons"] == {reason: 1}
    attempt = rows[0]["attempts"][0]
    assert "review" not in attempt and attempt["rejected_by"] == "exporting"
    assert not (out / "sft.jsonl").read_bytes() and not (out / "pretrain.jsonl").read_bytes()


def test_review_rejection_ends_path_before_rewrite(tmp_path):
    path = ["solve", "review-1", "rewrite-1"]
    backend = Script(
        SOLUTION | {"explanation": "STALE candidate"}, REVIEW | {"source_mention": "STALE"}
    )
    _, stats, rows = execute(tmp_path, workflow(path), backend, quality_mode="experiment")
    assert stats["counts"] == {"rejected": 1}
    (first,) = rows[0]["attempts"]
    assert first["rejection"] == "reference_leak" and first["rejected_by"] == "review-1"
    assert [r.operation for r in backend.requests] == path[:2]
    assert "PRIVATE_HINT" in backend.requests[0].prompt
    assert "PRIVATE" not in backend.requests[1].prompt


def test_stopping_during_rewrite_does_not_launch_or_log_the_next_review(tmp_path):
    stop = Event()

    class StopOnRewrite(Script):
        def generate(self, request):
            if request.operation == "rewrite-1":
                stop.set()
            return super().generate(request)

    graph = workflow(["solve", "rewrite-1", "review-1"])
    backend = StopOnRewrite(SOLUTION, SOLUTION)
    out, stats, rows = execute(tmp_path, graph, backend, stop=stop)
    assert stats["counts"] == {"pending": 1}
    assert not (out / "sft.jsonl").read_bytes()
    assert [n["id"] for n in rows[0]["attempts"][0]["nodes"]] == ["solve", "rewrite-1"]


def test_custom_model_routes_per_instance_and_role(monkeypatch):
    class Client:
        def __init__(self, teacher, judge):
            self.roles = {"teacher": teacher, "judge": judge}

        def generate(self, request):
            return self.roles[request.role].model

    monkeypatch.setattr(codex, "CodexBackend", Client)
    cfg = Config(
        teacher={"model": "base-teacher"},
        judge={"model": "base-judge"},
        pipeline={
            "backend": "codex",
            "sft": False,
            "workflow": workflow(
                ["caption", "rewrite-1", "rewrite-2", "review-1", "review-2"],
                models={
                    "rewrite-1": {"model": "writer", "effort": "high"},
                    "review-2": {"model": "critic", "effort": "low"},
                },
            ),
        },
    )
    with open_backend(cfg) as backend:
        assert backend.generate(Request("teacher", "rewrite-1", "", (), Caption)) == "writer"
        assert backend.generate(Request("teacher", "rewrite-2", "", (), Caption)) == "base-teacher"
        assert (
            backend.generate(Request("judge", "review-1", "", (), StandaloneReview)) == "base-judge"
        )
        assert backend.generate(Request("judge", "review-2", "", (), StandaloneReview)) == "critic"


def test_demo_replays_custom_nodes_and_out_of_order_judges(tmp_path, monkeypatch):
    demo = runpy.run_path(str(ROOT / "examples/monitor/demo.py"))
    index = demo["replay_index"]()
    demo["prepare"](tmp_path, 8317)

    def send(self, request, **kwargs):
        status, data = demo["completion"](index, request.content)
        return httpx.Response(status, json=data)

    monkeypatch.setattr(httpx.Client, "send", send)
    ds = Dataset(tmp_path / "멀티모달-QA")
    cfg = ds.config()
    cfg.pipeline.workflow = workflow(["solve", "rewrite-1", "review-1", "judge_solution"])
    stats = run(cfg, ds.manifest("train"), ds.runs / "graph")
    assert stats["counts"] == {"accepted": 14, "rejected": 2}
    assert stats["by_kind"]["sft"]["reviews"] > stats["by_kind"]["sft"]["total"]
    ds = Dataset(tmp_path / "이미지-캡션")
    cfg = ds.config()
    cfg.pipeline.quality_mode = "experiment"
    cfg.pipeline.workflow = workflow(["caption", "judge_conditions", "rewrite-2", "review-2"])
    stats = run(cfg, ds.manifest("train"), ds.runs / "graph")
    assert sum(stats["counts"].values()) == 16
    assert not stats["counts"].get("failed")
