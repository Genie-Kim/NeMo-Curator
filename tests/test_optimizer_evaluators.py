"""Score fixed pipeline audits without model or network access."""

import json

import pytest

from vlm_curator.optimizer.evaluators import evaluate, evaluate_many

PERFECT = dict(grounding=4, reasoning=4, fluency=4, conciseness=4, coverage=4, spatial=4, style=4)


def job(kind="sft", *, profile=None, **review):
    sample = {"sample_id": "PRIVATE", "images": ["PRIVATE.png"]}
    if kind == "sft":
        sample.update(question="PRIVATE", gold_answer="4")
        candidate = {
            "answerable": True,
            "explanation": "There are two rows of two dots.",
            "answer": "4",
            "evidence": [{"image_index": 1, "fact": "Two rows of two dots."}],
        }
    else:
        candidate = {"text": "Four dots."}
        if kind == "comparative":
            sample["images"].append("second.png")
    grades = dict(
        visual=True,
        logic=True,
        coverage=True,
        standalone=True,
        source_mention="",
        reason="PRIVATE",
        rubric=PERFECT,
    )
    row = {
        "sample": sample,
        "kind": kind,
        "status": "accepted",
        "attempts": [{"attempt": 1, "candidate": candidate, "review": grades | review}],
    }
    if profile:
        row["profile"] = {"name": profile, "language": "en"}
    return row


def audit(tmp_path, *rows):
    tmp_path.mkdir(exist_ok=True)
    path = tmp_path / "audit.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_each_objective_selects_its_own_jobs_and_weights(tmp_path):
    solve = job(rubric=PERFECT | dict(reasoning=3, fluency=2, conciseness=1, style=0))
    caption = job("dense", rubric=PERFECT | dict(coverage=2, spatial=3, fluency=1, style=0))
    path = audit(tmp_path, solve, caption, job("short"), job("comparative"))
    result = evaluate(path, target="solve")
    assert result["score"] == pytest.approx(0.65)
    assert result["total"] == result["accepted"] == 1
    assert result["feedback"]["rubric_means"] == {
        "grounding": 4,
        "reasoning": 3,
        "fluency": 2,
        "conciseness": 1,
        "style": 0,
    }
    result = evaluate(path, target="caption")
    assert result["total"] == result["accepted"] == 3
    assert result["score"] == pytest.approx((0.60 + 1 + 1) / 3)
    assert result["feedback"]["rubric_means"]["coverage"] == pytest.approx(10 / 3)


def test_hard_failures_count_in_denominator_and_profile_summary(tmp_path):
    wrong = job(profile="brief")
    wrong["attempts"][0]["candidate"]["answer"] = "5"
    visual = job(profile="brief", visual=False, coverage=False)
    circular = job(profile="brief", standalone=False, source_mention="")
    path = audit(tmp_path, wrong, visual, circular, job(profile="full"), job(profile="brief"))
    result = evaluate(path, target="solve")
    assert result["score"] == 2 / 5
    assert result["accepted"] == 2
    assert result["rejections"] == {
        "answer_mismatch": 1,
        "judge_rejected": 1,
        "not_standalone": 1,
    }
    assert result["feedback"]["judge_failures"] == {"visual": 1, "coverage": 1, "standalone": 1}
    assert result["by_profile"]["brief"]["score"] == 1 / 4
    assert result["by_profile"]["full"]["score"] == 1


def test_rejected_pending_and_failed_rows_cannot_score(tmp_path):
    rejected = job()
    rejected["status"] = "rejected"
    rejected["attempts"][0]["rejection"] = "missing_required_term"
    failed = job() | {"status": "failed", "error": "PRIVATE"}
    pending = job() | {"status": "pending", "attempts": []}
    result = evaluate(audit(tmp_path, rejected, failed, pending), target="solve")
    assert result["total"] == 3
    assert result["incomplete"] == 2
    assert result["score"] == result["accepted"] == 0
    assert result["rejections"] == {"missing_required_term": 1, "failed": 1, "pending": 1}
    assert result["feedback"]["rubric_means"] == {}


@pytest.mark.parametrize("key", ["visual", "logic", "coverage", "standalone", "source_mention"])
def test_incomplete_review_cannot_score_even_with_a_perfect_rubric(tmp_path, key):
    row = job()
    del row["attempts"][0]["review"][key]
    result = evaluate(audit(tmp_path, row), target="solve")
    assert result["incomplete"] == 1
    assert result["score"] == 0


def test_feedback_never_includes_examples_private_fields_or_unknown_codes(tmp_path):
    rejected = job(profile="PRIVATE")
    rejected["status"] = "rejected"
    rejected["attempts"][0].update(rejection="PRIVATE", feedback="PRIVATE")
    leaked = job(source_mention="PRIVATE")
    path = audit(tmp_path, rejected, leaked, job(profile="PRIVATE"))
    result = evaluate(path, target="solve")
    assert result["rejections"] == {"other": 1, "reference_leak": 1}
    assert result["leaks"] == 1
    assert result["accepted"] == 1
    assert "PRIVATE" not in json.dumps(result["feedback"])


def test_score_uses_final_attempt_and_leak_count_is_per_job(tmp_path):
    first = {"attempt": 1, "rejection": "reference_leak"}
    recovered = job("dense")
    recovered["attempts"] = [first, {**recovered["attempts"][0], "attempt": 2}]
    leaked = job("short", source_mention="the annotation")
    leaked["attempts"] = [first, {**leaked["attempts"][0], "attempt": 2}]
    exposed = job("dense")
    exposed["attempts"][0]["candidate"]["text"] = "The provided caption lists four dots."
    result = evaluate(audit(tmp_path, recovered, leaked, exposed), target="caption")
    assert result["score"] == 1 / 3
    assert result["leaks"] == 3
    assert result["rejections"] == {"reference_leak": 2}


@pytest.mark.parametrize(
    "rubric", [None, {}, *(PERFECT | {"style": n} for n in (-1, 5, True, 3.5))]
)
def test_invalid_rubric_never_receives_credit(tmp_path, rubric):
    result = evaluate(audit(tmp_path, job(rubric=rubric)), target="solve")
    assert result["rejections"] == {"invalid_rubric": 1}
    assert result["incomplete"] == 1
    assert result["score"] == 0


def test_condition_gate_requires_matching_visual_evidence(tmp_path):
    row = job("dense", standalone=True, source_mention="")
    row["sample"]["caption_conditions"] = [{"fact": "Four dots."}]
    result = evaluate(audit(tmp_path, row), target="caption")
    assert result["incomplete"] == 1
    check = dict(condition_id=1, visible=True, position_matches=False, covered=True, quote="dots")
    row["attempts"][0]["condition_review"] = {"checks": [check], "reason": "PRIVATE"}
    result = evaluate(audit(tmp_path, row), target="caption")
    assert result["rejections"] == {"condition_position_mismatch": 1}
    check["position_matches"] = True
    assert evaluate(audit(tmp_path, row), target="caption")["score"] == 1


def test_answer_recheck_respects_run_tolerance(tmp_path):
    row = job()
    row["attempts"][0]["candidate"]["answer"] = "4.01"
    path = audit(tmp_path, row)
    assert evaluate(path, target="solve")["accepted"] == 0
    config = {"config": {"pipeline": {"tolerance": 0.01}}}
    (tmp_path / "run.json").write_text(json.dumps(config), encoding="utf-8")
    assert evaluate(path, target="solve")["accepted"] == 1


def test_do_not_compare_an_empty_or_invalid_target(tmp_path):
    path = audit(tmp_path, job())
    with pytest.raises(ValueError, match="No audit jobs"):
        evaluate(path, target="caption")
    with pytest.raises(ValueError, match="target"):
        evaluate(path, target="judge")


def test_repeats_pool_jobs_and_profiles_without_diluting_rejections(tmp_path):
    first = [job("dense", profile="brief"), job()]
    second = [
        job("dense", profile="brief", visual=False),
        job("short", profile="full", source_mention="PRIVATE"),
        job("dense", profile="full") | {"status": "failed"},
        job("comparative", profile="brief", rubric=PERFECT | {"style": 0}),
    ]
    paths = [audit(tmp_path / "one", *first), audit(tmp_path / "two", *second)]
    result = evaluate_many(paths, target="caption")
    assert result["repeat_scores"] == [1.0, 0.9 / 4]
    assert result["score"] == pytest.approx(1.9 / 5)
    assert result["by_profile"]["brief"]["score"] == pytest.approx(1.9 / 3)
    assert result["by_profile"]["full"]["leaks"] == result["incomplete"] == 1
    assert result["feedback"]["rubric_means"]["style"] == 2
    # Pooling is equivalent to one concatenated audit, including all counts and feedback.
    pooled = evaluate(audit(tmp_path / "all", *first, *second), target="caption")
    assert result == {**pooled, "repeat_scores": result["repeat_scores"]}
    assert "repeat_scores" not in result["feedback"]
    assert "repeat_scores" not in result["by_profile"]["brief"]


def test_each_repeat_uses_its_own_tolerance_in_path_order(tmp_path):
    row = job()
    row["attempts"][0]["candidate"]["answer"] = "4.01"
    tolerant = audit(tmp_path / "relaxed", row)
    exact = audit(tmp_path / "exact", row)
    config = {"config": {"pipeline": {"tolerance": 0.01}}}
    tolerant.with_name("run.json").write_text(json.dumps(config), encoding="utf-8")

    result = evaluate_many([tolerant, exact], target="solve")
    assert result["repeat_scores"] == [1.0, 0.0]
    assert result["rejections"] == {"answer_mismatch": 1}
    assert result["score"] == 0.5
    assert evaluate_many([exact, tolerant], target="solve")["repeat_scores"] == [0.0, 1.0]
    single = evaluate(exact, target="solve")
    assert "repeat_scores" not in single
    assert evaluate_many([exact], target="solve") == {**single, "repeat_scores": [0.0]}


def test_cannot_silently_drop_a_missing_repeat(tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        evaluate_many([], target="solve")
    paths = [audit(tmp_path / "one", job()), audit(tmp_path / "two", job("dense"))]
    with pytest.raises(ValueError, match="No audit jobs"):
        evaluate_many(paths, target="solve")
