"""Optional SFT repairs preserve ordinary quality gates and private label boundaries."""

import json
from pathlib import Path

import pytest
from test_workflow_runner import REVIEW, ROW, SOLUTION, Script

from vlm_curator.config import Config, PipelineSettings
from vlm_curator.models import Job, Sample
from vlm_curator.monitor.trials import _result
from vlm_curator.pipeline import debug_disk
from vlm_curator.pipeline.debug import DebugPlan
from vlm_curator.pipeline.debug_cache import RecipePath, checkpoint
from vlm_curator.pipeline.inference import Generator
from vlm_curator.pipeline.media import identify
from vlm_curator.pipeline.runner import run
from vlm_curator.quality.measurement import trace
from vlm_curator.quality.repair import normalize_answer, numeric_only
from vlm_curator.recipe import Prompts
from vlm_curator.workflow import steps_workflow
from vlm_curator.workflow.compiler import compile_plan

QUESTION = "How much did the items cost? Write only the number on the last line."


@pytest.mark.parametrize(
    ("question", "answer", "expected"),
    [
        (QUESTION, "$2.00", "2.00"),
        ("마지막 줄에는 숫자로만 쓰세요.", "−12.50 kg", "−12.50"),
        ("숫자만 적어라.", "+2분", "+2"),
        ("개수만 숫자로 써 주세요.", "2개", "2"),
        ("Answer with digits only", "3.1e-2 m", "3.1e-2"),
        ("숫자만 쓰지 말고 단위를 적어라.", "3 kg", "3 kg"),
        ("Do not write only the number.", "$2", "$2"),
        ("How much?", "$2", "$2"),
        (QUESTION, "2 kg or 5 kg", "2 kg or 5 kg"),
        (QUESTION, "5, 9, 11, 15, 20\n5", "5, 9, 11, 15, 20\n5"),
        (QUESTION, "1–3", "1–3"),
        (QUESTION, "2 + 2 = 4", "2 + 2 = 4"),
        (QUESTION, "flight 122", "flight 122"),
    ],
)
def test_only_explicit_and_unambiguous_quantities(question, answer, expected):
    assert normalize_answer(question, answer) == expected
    if answer != expected:
        assert numeric_only(question)


def settings(*edits):
    return PipelineSettings(
        conditioning="reference",
        workflow=steps_workflow(["solve", *edits, "check-solve", "judge_solution"]),
    )


@pytest.fixture
def job(tmp_path):
    sample = Sample.model_validate(ROW | {"question": QUESTION})
    return Job(kind="sft", sample=sample, image_ids=[identify(tmp_path, sample.images[0])[0]])


def test_local_repair_updates_all_exports_and_caches_without_model_call(job, tmp_path):
    cfg = Config.load(Path(__file__).parents[1] / "configs/local.toml")
    cfg.pipeline = settings("normalize-answer", "retry-solve")
    assert compile_plan(cfg.pipeline).max_calls == 3
    source = tmp_path / "input.jsonl"
    source.write_text(job.sample.model_dump_json() + "\n")
    backend = Script(SOLUTION | {"answer": "$2"}, REVIEW)
    output = tmp_path / "out"
    summary = run(cfg, source, output, backend=backend)
    assert summary["counts"] == {"accepted": 1}
    assert [r.operation for r in backend.requests] == ["solve", "judge_solution"]
    audit = json.loads((output / "audit.jsonl").read_text())
    steps = audit["attempts"][0]["nodes"]
    assert steps[0]["candidate"]["answer"] == "$2"
    assert steps[1]["applied"] and steps[1]["trigger"] == "numeric_format"
    assert not steps[2]["applied"] and steps[1]["candidate"] == steps[2]["candidate"] == SOLUTION
    exported = json.loads((output / "sft.jsonl").read_text())["messages"][-1]["content"]
    generations, final = trace(audit)
    assert len(generations) == 2 and generations[final].text == exported
    assert exported.endswith("\n2")
    meta = json.loads((output / "run.json").read_text())
    saved = checkpoint("key", job, audit, meta)
    disk = tmp_path / "cache.json"
    debug_disk.write(disk, saved, job)
    restored = debug_disk.read(disk, "key", job)
    assert restored.steps[1].source["answer"] == "$2"
    assert restored.steps[2].source == restored.steps[-1].source == SOLUTION


@pytest.mark.parametrize(
    ("defect", "reason", "hint"),
    [
        ({"answer": "$2"}, "numeric_format", "bare number"),
        ({"evidence": []}, "missing_evidence", "each required image"),
        ({"evidence": [{"image_index": 9, "fact": "x"}]}, "invalid_image_index", "valid indices"),
        ({"answer": ""}, "empty_solution", "nonempty answer"),
        ({"answerable": False}, "unanswerable", "evidence is sufficient"),
        ({"explanation": "<think>PRIVATE_THOUGHT"}, "hidden_reasoning", "without private tags"),
    ],
)
def test_public_defect_gets_one_fresh_targeted_retry(job, tmp_path, defect, reason, hint):
    backend = Script(SOLUTION | {"explanation": "PRIVATE_DRAFT"} | defect, SOLUTION, REVIEW)
    pipeline = settings("retry-solve")
    prompts = Prompts.from_settings(pipeline)
    debug = DebugPlan()
    result = Generator(backend, prompts, pipeline, tmp_path).run(job, debug=debug)
    assert result["status"] == "accepted" and debug.calls == 3
    assert [r.operation for r in backend.requests] == ["solve", "retry-solve", "judge_solution"]
    initial, retry, judge = backend.requests
    assert "PRIVATE_LABEL" in initial.prompt
    assert "PRIVATE_" not in retry.prompt and "PRIVATE_" not in judge.prompt
    assert QUESTION in retry.prompt and hint in retry.prompt and retry.images == initial.images
    node = result["attempts"][0]["nodes"][1]
    assert node["applied"] and node["trigger"] == reason
    config = {"pipeline": pipeline.model_dump(), "teacher": {"model": "t"}, "judge": {"model": "j"}}
    path = RecipePath.for_job(job, config, prompts.templates)
    steps, _ = path.collect(job, "key", debug.events)
    assert steps[1]["output"]["answer"] == "2" and steps[1]["model"] == "t"


@pytest.mark.parametrize(("raw", "calls"), [("7", 1), ("$7", 2)])
def test_wrong_answer_alone_never_triggers_retry_and_bad_retry_is_rejected(
    job, tmp_path, raw, calls
):
    pipeline = settings("retry-solve")
    backend = Script(SOLUTION | {"answer": raw}, SOLUTION | {"answer": "$7"})
    result = Generator(backend, Prompts.from_settings(pipeline), pipeline, tmp_path).run(job)
    assert result["status"] == "rejected" and len(backend.requests) == calls
    assert result["attempts"][0]["rejection"] == "answer_mismatch"


@pytest.mark.parametrize(("node", "cost"), [("normalize-answer", 0), ("retry-solve", 1)])
def test_repair_is_sft_only_and_invalidates_prior_judgments(node, cost):
    assert compile_plan(settings(node)).max_calls == 2 + cost
    with pytest.raises(ValueError):
        steps_workflow(["caption", node, "judge_caption"])
    stale = PipelineSettings(workflow=steps_workflow(["solve", "judge_solution", node]))
    assert compile_plan(stale).missing_reviews == ("judge_solution",)


@pytest.mark.parametrize(("raw", "models"), [("2", "first"), ("$2", "first → retry")])
def test_preview_only_names_retry_model_if_called(job, tmp_path, raw, models):
    cfg = settings("retry-solve")
    replies = [SOLUTION | {"answer": raw}]
    if raw == "$2":
        replies.append(SOLUTION)
    backend = Script(*replies, REVIEW)
    record = Generator(backend, Prompts.from_settings(cfg), cfg, tmp_path).run(job)
    output = _result(
        job,
        record,
        "base",
        {
            "pipeline": {"node_models": {"retry-solve": {"model": "retry"}}},
            "teacher": {"model": "first"},
        },
    )
    assert output["model"] == models
