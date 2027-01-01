"""Unit tests for eligibility, rubric scoring, and the judge's data boundary."""

import json
from threading import Event
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from vlm_curator.backend import BackendError
from vlm_curator.config import PipelineSettings
from vlm_curator.models import Job, Sample
from vlm_curator.pipeline.scoring import evaluate
from vlm_curator.profiles import Profile

IMAGES = ("image-one", "image-two")
SOLUTION = dict(
    answerable=True,
    explanation="Six dots.\n6",
    answer="6",
    evidence=[dict(image_index=1, fact="private-evidence")],
)
ANSWER = dict(kind="answer")
JUDGE = dict(kind="judge", prompt="Is the description grounded?")


@pytest.fixture
def job():
    sample = Sample(
        sample_id="private-id",
        images=["private-path-1", "private-path-2"],
        question="How many dots?",
        gold_answer="private-gold",
        answer_aliases=["6", "private-alias"],
        hints=["private-hint"],
        caption_conditions=[dict(fact="private-condition", bbox=[0.1, 0.2, 0.3, 0.4])],
        requires_both=True,
    )
    return Job(kind="sft", sample=sample, image_ids=["a", "b"])


def settings(*rubrics, tolerance=0.0, node="solve"):
    spec = dict(input=node, output=node, count=2, rubrics=list(rubrics))
    return PipelineSettings(sft=node != "caption", tolerance=tolerance, rollouts=[spec])


def _score(backend, job, cfg, *, candidate=None, stop=None, eligible=True, on_judge=None):
    return evaluate(
        backend,
        job,
        IMAGES,
        SOLUTION if candidate is None else candidate,
        cfg,
        stop or Event(),
        spec=cfg.rollouts[0],
        eligible=eligible,
        on_judge=on_judge or Mock(),
    )


def test_multiple_judges_are_independent_and_only_public_text_is_sent(job):
    job.profile = Profile(name="private-name", language="en", required_terms=["dots"])
    second = "Check $answer literally."
    cfg = settings(ANSWER, JUDGE | dict(weight=3), JUDGE | dict(prompt=second, weight=2))
    backend = Mock()
    callback = Mock()
    backend.generate.side_effect = [{"score": 87.5}, {"score": 0}]
    total, scores = _score(backend, job, cfg, on_judge=callback)
    assert total == (100 + 3 * 87.5) / 6
    assert scores == [
        dict(index=1, kind="answer", weight=1, score=100),
        dict(index=2, kind="judge", weight=3, score=87.5),
        dict(index=3, kind="judge", weight=2, score=0),
    ]
    assert callback.call_count == backend.generate.call_count == 2
    for call, prompt in zip(
        backend.generate.call_args_list, [JUDGE["prompt"], second], strict=True
    ):
        request = call.args[0]
        assert request.role == "judge" and request.operation == "score_rollout"
        assert request.images == IMAGES and "private-" not in request.prompt
        payload = json.loads(request.prompt.split("\n\n")[-1])
        assert payload["rubric"] == prompt
        assert payload["task"]["question"] == job.sample.question
        assert payload["task"]["profile"]["required_terms"] == ["dots"]
        assert payload["candidate"] == "Six dots.\n6"
        assert "decision" not in payload


def test_wrong_answer_in_a_generation_range_skips_even_an_earlier_judge(job):
    cfg = settings(JUDGE, ANSWER, dict(kind="length", min_chars=1))
    backend, callback = Mock(), Mock()
    total, scores = _score(
        backend, job, cfg, candidate=SOLUTION | {"answer": "7"}, on_judge=callback
    )
    assert total is None
    assert scores == [
        dict(index=2, kind="answer", weight=1, score=0),
        dict(index=3, kind="length", weight=1, score=100),
    ]
    callback.assert_not_called()
    backend.generate.assert_not_called()


@pytest.mark.parametrize(
    "node, decision",
    [
        ("check-solve", {"passed": True}),
        ("judge_solution", {"visual": True, "logic": False, "coverage": True}),
    ],
)
def test_second_range_scores_its_decision_with_public_text_as_context(job, node, decision):
    rule = {"kind": "judge", "prompt": "Is this check accurate?"}
    cfg = PipelineSettings(
        rollouts=[
            dict(input="solve", output="solve", count=2, rubrics=[ANSWER]),
            dict(input=node, output=node, count=3, rubrics=[rule]),
        ]
    )
    backend = Mock()
    backend.generate.return_value = {"score": 72.5}
    total, scores = evaluate(
        backend,
        job,
        IMAGES,
        SOLUTION,
        cfg,
        Event(),
        spec=cfg.rollouts[1],
        decision=decision,
        eligible=True,
        on_judge=Mock(),
    )
    assert total == 72.5
    assert scores == [dict(index=1, kind="judge", weight=1, score=72.5)]
    request = backend.generate.call_args.args[0]
    assert request.images == IMAGES and "private-" not in request.prompt
    assert "Score the decision" in request.prompt
    payload = json.loads(request.prompt.split("\n\n")[-1])
    assert payload["decision"] == decision
    assert payload["candidate"] == "Six dots.\n6"
    assert payload["rubric"] == rule["prompt"]


def test_answer_only_and_caption_length_match_training_targets(job):
    cfg = settings(ANSWER, dict(kind="length", min_chars=1, max_chars=1), JUDGE)
    backend = Mock()
    backend.generate.return_value = {"score": 100}
    job.sample.answer_only = True
    total, _ = _score(backend, job, cfg)
    assert total == 100
    assert "Six dots" not in backend.generate.call_args.args[0].prompt

    job.kind = "comparative"
    cfg = settings(dict(kind="length", min_chars=1, max_chars=1), JUDGE, node="caption")
    result, scores = _score(backend, job, cfg, candidate={"text": "차이"})
    assert result == 50
    assert [item["index"] for item in scores] == [1, 2]
    prompt = backend.generate.call_args.args[0].prompt
    assert "private-" not in prompt and job.sample.question not in prompt
    assert "comparative" in prompt and "차이" in prompt


@pytest.mark.parametrize("answer, expected", [("5.99", 100), ("5.98", 0), ("6 kg", 0)])
def test_rejections_keep_local_diagnostics_without_a_rank_or_model_call(job, answer, expected):
    cfg = settings(JUDGE, ANSWER, dict(kind="length", min_chars=9, max_chars=9), tolerance=0.01)
    backend, callback = Mock(), Mock()
    candidate = SOLUTION | dict(answer=answer, explanation=f"Six dots.\n{answer}")
    total, scores = _score(
        backend, job, cfg, candidate=candidate, eligible=False, on_judge=callback
    )
    assert total is None
    assert scores == [
        dict(index=2, kind="answer", weight=1, score=expected),
        dict(index=3, kind="length", weight=1, score=100),
    ]
    callback.assert_not_called()
    backend.generate.assert_not_called()


def test_local_only_uses_one_sided_bounds_and_never_calls_a_judge(job):
    cfg = settings(ANSWER, dict(kind="length", min_chars=9), dict(kind="length", max_chars=8))
    backend, callback = Mock(), Mock()
    total, scores = _score(backend, job, cfg, on_judge=callback)
    assert [item["score"] for item in scores] == [100, 100, 0]
    assert total == 200 / 3
    callback.assert_not_called()
    backend.generate.assert_not_called()


@pytest.mark.parametrize(
    "response",
    [
        {"score": -1},
        {"score": 100.1},
        {"score": "75"},
        {"score": True},
        {"score": float("nan")},
        {"score": 80, "reason": "private-note"},
        {},
    ],
)
def test_invalid_judge_responses_cannot_produce_scores(job, response):
    backend = Mock()
    backend.generate.return_value = response
    cfg = settings(JUDGE)
    with pytest.raises(ValidationError) as error:
        _score(backend, job, cfg)
    assert "private-note" not in str(error.value)


def test_stop_between_judges_and_failed_request_cannot_yield_partial_totals(job):
    stop = Event()
    backend = Mock()
    cfg = settings(JUDGE, JUDGE)

    def finish_one(request):
        stop.set()
        return {"score": 40}

    backend.generate.side_effect = finish_one
    total, scores = _score(backend, job, cfg, stop=stop)
    assert total is None and len(scores) == 1 and backend.generate.call_count == 1
    stop.clear()
    backend.generate.side_effect = BackendError("offline")
    with pytest.raises(BackendError, match="offline"):
        _score(backend, job, cfg, stop=stop)
