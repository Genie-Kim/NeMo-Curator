"""Evaluate cheap rules first and rank only eligible outputs."""

from collections.abc import Callable
from math import fsum
from threading import Event

from ..backend import Backend
from ..config import PipelineSettings, RolloutSettings
from ..models import Job
from ..rubrics.registry import RUBRICS, ScoringInput


def evaluate(
    backend: Backend,
    job: Job,
    images: tuple[str, ...],
    candidate: dict,
    settings: PipelineSettings,
    stop: Event,
    *,
    spec: RolloutSettings,
    decision: dict | None = None,
    eligible: bool,
    on_judge: Callable[[], None],
) -> tuple[float | None, list[dict]]:
    """Only eligible, fully scored outputs of this range receive a weighted total."""
    data = ScoringInput(job, images, candidate, decision, settings.tolerance, backend)
    scores = []
    # Preserve declaration order in reports even when local checks precede model calls.
    rules = list(enumerate(spec.rubrics, 1))
    for index, rubric in sorted(rules, key=lambda pair: RUBRICS[pair[1].kind].calls_model):
        if stop.is_set():
            return None, scores
        handler = RUBRICS[rubric.kind]
        if handler.calls_model:
            if not eligible:
                continue
            on_judge()
            if stop.is_set():
                return None, scores
        score = handler.score(data, rubric)
        if handler.required and not score:
            eligible = False
        scores.append(dict(index=index, kind=rubric.kind, score=score, weight=rubric.weight))
    scores.sort(key=lambda row: row["index"])
    if not eligible or not scores or stop.is_set():
        return None, scores
    points = fsum(s["score"] * s["weight"] for s in scores)
    return points / sum(s["weight"] for s in scores), scores
