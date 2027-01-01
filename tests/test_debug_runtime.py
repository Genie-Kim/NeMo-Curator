"""Debug runs share the production node evaluator but never implicitly restart a slice."""

from itertools import pairwise

import pytest

from vlm_curator.backend import BackendError, EndpointError, record_usage
from vlm_curator.config import PipelineSettings
from vlm_curator.models import Job, Sample
from vlm_curator.pipeline.debug import DebugPlan
from vlm_curator.pipeline.inference import Generator
from vlm_curator.pipeline.media import identify
from vlm_curator.profiles import Profile
from vlm_curator.recipe import Prompts
from vlm_curator.workflow import Workflow

SOLUTION = dict(
    answerable=True,
    evidence=[dict(image_index=1, fact="Three visible circles.")],
    explanation="I count three circles.",
    answer="3",
)
REVIEW = dict(
    visual=True, logic=True, coverage=True, standalone=True, source_mention="", reason="Correct."
)


class Script:
    def __init__(self, *results):
        self.calls = []
        self.results = iter(results)

    def generate(self, request):
        self.calls.append(request)
        record_usage({"total_tokens": len(self.calls) * 10})
        result = next(self.results)
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def job(tmp_path):
    sample = Sample(
        sample_id="same",
        images=["https://example.org/a.png"],
        question="How many circles?",
        gold_answer="3",
        hints=["PRIVATE_HINT"],
    )
    return Job(kind="sft", sample=sample, image_ids=[identify(tmp_path, sample.images[0])[0]])


def generator(root, *results, **options):
    settings = PipelineSettings(conditioning="reference", candidates=3, **options)
    return Generator(Script(*results), Prompts.from_settings(settings), settings, root)


def test_all_retains_trace_per_attempt_and_frozen_retry_omits_references(job, tmp_path):
    run = generator(tmp_path, SOLUTION | {"answer": "4"}, SOLUTION, REVIEW, blind_retry=True)
    plan = DebugPlan()
    result = run.run(job, debug=plan)
    assert result["status"] == "accepted"
    assert [n.id for n in plan.events] == [
        "solve",
        "check-solve",
        "solve",
        "check-solve",
        "judge_solution",
    ]
    first, invalid, retry, local, judge = plan.events
    assert first.attempt == 1 and "PRIVATE_HINT" in first.prompt
    assert invalid.output == {"passed": False} and invalid.rejection == "answer_mismatch"
    assert invalid.candidate == first.output
    assert retry.attempt == 2 and retry.candidate is None and retry.output == SOLUTION
    assert local.prompt is local.usage is None and local.output == {"passed": True}
    assert judge.candidate == SOLUTION and judge.output == REVIEW
    assert [event.usage for event in (first, retry, judge)] == [
        {"total_tokens": 10},
        {"total_tokens": 20},
        {"total_tokens": 30},
    ]
    assert "PRIVATE_HINT" not in retry.prompt and "PRIVATE_HINT" not in repr(first)
    assert all(e.elapsed_ms >= 0 for e in plan.events)
    assert result["attempts"][1]["nodes"][-1]["review"] == REVIEW
    pin = DebugPlan("node", retry.id, attempt=retry.attempt, feedback="NEVER_SEND")
    replay = generator(tmp_path, SOLUTION, blind_retry=True)
    assert replay.run(job, debug=pin)["status"] == "completed"
    assert len(replay.backend.calls) == 1
    assert pin.events[0].prompt == retry.prompt
    assert "NEVER_SEND" not in pin.events[0].prompt


def test_node_accepts_only_its_input_and_from_checks_the_export_boundary(job, tmp_path):
    wrong = SOLUTION | {"answer": "7"}
    run = generator(tmp_path, wrong, REVIEW, REVIEW)
    first = DebugPlan("node", "solve")
    assert run.run(job, debug=first)["status"] == "completed"
    source = first.events[0].output
    judge = DebugPlan("node", "judge_solution", source)
    assert run.run(job, debug=judge)["status"] == "completed"
    assert judge.events[0].output == REVIEW and "PRIVATE_HINT" not in judge.events[0].prompt
    suffix = DebugPlan("from", "judge_solution", source)
    out = run.run(job, debug=suffix)
    assert out["status"] == "rejected"
    assert out["attempts"][0]["rejected_by"] == "exporting"
    assert len(out["attempts"]) == 1
    local = DebugPlan("node", "check-solve", source)
    assert run.run(job, debug=local)["status"] == "rejected"
    assert local.events[0].rejection == "answer_mismatch"
    assert [r.operation for r in run.backend.calls] == ["solve", "judge_solution", "judge_solution"]


def test_profile_retry_replays_attempt_and_public_feedback(job, tmp_path):
    profile = Profile(name="english", language="en", required_terms=["circles"])
    job = job.model_copy(update={"profile": profile})
    run = generator(
        tmp_path,
        SOLUTION | {"explanation": "Three dots."},
        SOLUTION,
        REVIEW,
        SOLUTION,
        profiles=[profile],
    )
    trace = DebugPlan()
    assert run.run(job, debug=trace)["status"] == "accepted"
    retry = trace.events[2]
    assert retry.id == "solve" and retry.attempt == 2 and retry.feedback
    assert retry.feedback in retry.prompt and "Three dots" not in retry.prompt
    pinned = DebugPlan("node", "solve", attempt=retry.attempt, feedback=retry.feedback)
    assert run.run(job, debug=pinned)["status"] == "completed"
    assert pinned.events[0].prompt == retry.prompt


def test_pinned_comparative_condition_check_uses_both_images(tmp_path):
    sample = Sample(
        sample_id="pair",
        images=["https://example.org/a.png", "https://example.org/b.png"],
        caption_conditions=[dict(image_index=2, fact="PRIVATE_CONDITION")],
    )
    job = Job(
        kind="comparative",
        sample=sample,
        image_ids=[identify(tmp_path, ref)[0] for ref in sample.images],
    )
    output = dict(
        checks=[
            dict(condition_id=1, covered=True, visible=True, position_matches=True, quote="second")
        ],
        reason="correct",
    )
    run = generator(tmp_path, output)
    plan = DebugPlan("node", "judge_conditions", {"text": "The second image is darker."})
    assert run.run(job, debug=plan)["status"] == "completed"
    (call,) = run.backend.calls
    assert call.operation == "judge_conditions" and call.images == tuple(sample.images)
    assert "PRIVATE_CONDITION" in call.prompt
    assert plan.events[0].output == output


def test_to_stops_at_target_or_earlier_failure(job, tmp_path):
    run = generator(tmp_path, SOLUTION, SOLUTION | {"answer": "7"})
    plan = DebugPlan("to", "check-solve")
    assert run.run(job, debug=plan)["status"] == "completed"
    assert [step.id for step in plan.events] == ["solve", "check-solve"]
    until_judge = DebugPlan("to", "judge_solution")
    assert run.run(job, debug=until_judge)["status"] == "rejected"
    assert [s.id for s in until_judge.events] == ["solve", "check-solve"]
    assert [r.operation for r in run.backend.calls] == ["solve", "solve"]


def test_from_custom_rewrite_passes_new_caption_to_each_following_node(job, tmp_path):
    ids = ["loading", "caption", "rewrite-1", "review-1", "check-caption", "exporting"]
    graph = Workflow(
        nodes=[
            dict(id=i, op=i.split("-")[0], prompt="Recheck the numbers.", x=0, y=0)
            if i.endswith("-1")
            else dict(id=i, op=i, x=0, y=0)
            for i in reversed(ids)
        ],
        edges=[dict(source=a, target=b) for a, b in pairwise(ids)],
    )
    old = {"text": "Old caption."}
    new = {"text": "New caption."}
    run = generator(tmp_path, new, REVIEW, workflow=graph)
    pin = DebugPlan("from", "rewrite-1", old)
    out = run.run(job.model_copy(update={"kind": "dense"}), debug=pin)
    assert out["status"] == "accepted"
    assert [r.operation for r in run.backend.calls] == ["rewrite-1", "review-1"]
    rewrite, judge, local = pin.events
    assert rewrite.candidate == old and rewrite.output == new
    assert judge.candidate == local.candidate == new
    assert "New caption" in judge.prompt and "Old caption" not in judge.prompt
    assert out["attempts"][0]["candidate"] == new


@pytest.mark.parametrize(
    "plan",
    [
        DebugPlan("node", "judge_solution"),
        DebugPlan("node", "check-caption", SOLUTION),
        DebugPlan("node", "solve", SOLUTION),
        DebugPlan("node", "judge_solution", {"text": "Wrong schema."}),
        DebugPlan("from", "loading"),
        DebugPlan("to", "exporting"),
        DebugPlan("to", "judge_solution", SOLUTION),
        DebugPlan("unknown", "solve"),
        DebugPlan("all", attempt=2),
    ],
)
def test_invalid_slice_does_not_call_a_model(tmp_path, job, plan):
    run = generator(tmp_path)
    with pytest.raises(ValueError):
        run.run(job, debug=plan)
    assert not run.backend.calls and not plan.events


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (BackendError("Provider failure"), "backend_error"),
        (EndpointError("Service outage"), "endpoint_error"),
        ({"wrong": "response"}, "invalid_model_response"),
    ],
)
def test_failed_steps_are_timed_without_caching_a_candidate(tmp_path, job, response, error):
    run = generator(tmp_path, response)
    plan = DebugPlan("node", "solve")
    assert run.run(job, debug=plan)["status"] == "failed"
    (event,) = plan.events
    assert event.error == error and event.output is None
    assert event.elapsed_ms >= 0 and event.usage == {"total_tokens": 10}


def test_stop_after_first_call_skips_even_local_nodes(tmp_path, job):
    run = generator(tmp_path, SOLUTION)
    plan = DebugPlan("all")
    original = run.backend.generate

    def cancel(request):
        run.stop.set()
        return original(request)

    run.backend.generate = cancel
    assert run.run(job, debug=plan)["status"] == "pending"
    assert [step.id for step in plan.events] == ["solve"]
