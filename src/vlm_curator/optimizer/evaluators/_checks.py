"""Fixed gates for the final candidate. No judge text crosses into optimizer feedback."""

from dataclasses import dataclass

from pydantic import ValidationError

from ...conditioning import check_conditions, leaks_reference
from ...models import Sample
from ...recipe import (
    Caption,
    ConditionReview,
    Solution,
    StandaloneReview,
    check_caption,
    check_solution,
)

# Integer percentages avoid a rounding dependency on the order of jobs in an audit.
WEIGHTS = {
    "solve": {"grounding": 30, "reasoning": 30, "fluency": 20, "conciseness": 10, "style": 10},
    "caption": {"coverage": 30, "grounding": 30, "spatial": 15, "fluency": 15, "style": 10},
}
_DIMENSIONS = WEIGHTS["solve"].keys() | WEIGHTS["caption"].keys()
_FLAGS = ("visual", "logic", "coverage", "standalone")
# Only these codes may be copied from audit rows into a proposal.
REJECTION_CODES = frozenset(
    """
    unanswerable missing_gold_answer empty_solution hidden_reasoning invalid_image_index
    missing_evidence answer_mismatch empty_caption not_standalone reference_leak
    language_mismatch missing_required_term term_mismatch length_mismatch judge_rejected
    invalid_condition_ids condition_not_visible condition_position_mismatch condition_missing
    invalid_condition_quote interrupted failed pending incomplete invalid_rubric other
    """.split()
)


@dataclass(frozen=True)
class Verdict:
    rejection: str | None
    leaked: bool
    judge_failures: tuple[str, ...]
    rubric: dict[str, int]


def _leaked(attempt: dict) -> bool:
    review = attempt.get("review")
    return attempt.get("rejection") == "reference_leak" or (
        isinstance(review, dict) and bool(review.get("source_mention"))
    )


def _verify_candidate(row: dict, final: dict, tolerance: float) -> str | None:
    """Use the pipeline's own answer, attribution and region checks for accepted rows."""
    try:
        sample = Sample.model_validate(row.get("sample"))
        if row["kind"] == "sft":
            solution = Solution.model_validate(final.get("candidate"))
            if leaks_reference(solution):
                return "reference_leak"
            return check_solution(solution, sample, tolerance=tolerance)

        caption = Caption.model_validate(final.get("candidate"))
        if leaks_reference(caption):
            return "reference_leak"
        if reason := check_caption(caption):
            return reason
        if sample.caption_conditions or "condition_review" in final:
            review = ConditionReview.model_validate(final.get("condition_review"))
            return check_conditions(review, caption.text, len(sample.caption_conditions))
    except ValidationError:
        return "incomplete"
    return None


def _gate(row: dict, final: dict, review: dict, tolerance: float) -> str | None:
    status = row.get("status")
    if status in ("failed", "pending"):
        return status
    if not final or status not in ("accepted", "rejected"):
        return "incomplete"
    if _leaked(final):
        return "reference_leak"
    if status == "rejected" or "rejection" in final:
        code = final.get("rejection")
        return code if isinstance(code, str) and code in REJECTION_CODES else "other"
    try:
        fixed = StandaloneReview.model_validate({k: v for k, v in review.items() if k != "rubric"})
    except ValidationError:
        return "incomplete"
    if not fixed.standalone:
        return "not_standalone"
    if not (fixed.visual and fixed.logic and fixed.coverage):
        return "judge_rejected"
    rubric = review.get("rubric")
    if (
        not isinstance(rubric, dict)
        or rubric.keys() != _DIMENSIONS
        or any(type(value) is not int or not 0 <= value <= 4 for value in rubric.values())
    ):
        return "invalid_rubric"
    return _verify_candidate(row, final, tolerance)


def assess(row: dict, tolerance: float) -> Verdict:
    """Score what the pipeline exports, but count a disclosure on any attempt once per job."""
    attempts = row.get("attempts")
    if not isinstance(attempts, list) or not all(isinstance(a, dict) for a in attempts):
        return Verdict("incomplete", False, (), {})
    final = attempts[-1] if attempts else {}
    review = final.get("review")
    if not isinstance(review, dict):
        review = {}
    rejection = _gate(row, final, review, tolerance)
    leaked = rejection == "reference_leak" or any(_leaked(a) for a in attempts)
    failures = tuple(key for key in _FLAGS if review.get(key) is False)
    return Verdict(rejection, leaked, failures, {} if rejection else review["rubric"])
