"""Shared cheap checks for local nodes, ranking eligibility and final export."""

from ..conditioning import leaks_reference
from ..config import PipelineSettings
from ..models import Job
from ..profiles import check_text
from ..recipe import Caption, Solution, check_caption, check_solution, matches_answer
from ..workflow.registry import DEFAULT_FILTERS


def check_candidate(
    candidate: Solution | Caption,
    job: Job,
    settings: PipelineSettings,
    *,
    filters: list[str] | None = None,
    strict_review: bool = False,
    record: dict | None = None,
) -> str | None:
    """Return the first failing gate. Selecting a subset never relaxes final export."""
    selected = DEFAULT_FILTERS if filters is None else filters
    reference = settings.conditioning == "reference"
    if "format" in selected:
        if isinstance(candidate, Solution):
            reason = check_solution(
                candidate, job.sample, tolerance=settings.tolerance, check_answer=False
            )
            if not reason and reference and candidate.explanation == candidate.answer:
                reason = "not_standalone"
        else:
            reason = check_caption(candidate)
        if reason:
            return reason
    if (
        "answer" in selected
        and isinstance(candidate, Solution)
        and not matches_answer(candidate.answer, job.sample, tolerance=settings.tolerance)
    ):
        return "answer_mismatch"
    if "leakage" in selected and (reference or strict_review) and leaks_reference(candidate):
        return "reference_leak"
    if "profile" in selected and job.profile:
        body = candidate.body if isinstance(candidate, Solution) else candidate.text
        if record is not None:
            record["chars"] = len(body)
        return check_text(body, job.profile, job.kind)
    return None
