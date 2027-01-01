"""Score contracts are shared by the CLI, validation, editor and execution engine."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from ..backend import Backend
    from ..config import Rubric
    from ..models import Job


@dataclass(frozen=True)
class ScoringInput:
    job: Job
    images: tuple[str, ...]
    candidate: dict
    decision: dict | None
    tolerance: float
    backend: Backend


@dataclass(frozen=True)
class RubricSpec:
    title: str
    outputs: tuple[str, ...]
    options: Literal["prompt", "bounds", "none"]
    score: Callable[[ScoringInput, Rubric], float]
    calls_model: bool = False
    required: bool = False

    def describe(self) -> dict:
        return dict(
            title=self.title,
            outputs=self.outputs,
            options=self.options,
            calls_model=self.calls_model,
            required=self.required,
        )


def answer(data: ScoringInput, rule: Rubric) -> float:
    from ..recipe import matches_answer

    return (
        100
        if matches_answer(data.candidate["answer"], data.job.sample, tolerance=data.tolerance)
        else 0
    )


def length(data: ScoringInput, rule: Rubric) -> float:
    from ..recipe import Solution

    if data.job.kind != "sft":
        size = len(data.candidate["text"])
    elif data.job.sample.answer_only:
        size = len(data.candidate["answer"])
    else:
        size = len(Solution.model_validate(data.candidate).body)
    within = (rule.min_chars is None or size >= rule.min_chars) and (
        rule.max_chars is None or size <= rule.max_chars
    )
    return 100 if within else 0


def judge(data: ScoringInput, rule: Rubric) -> float:
    from .judge import judge_score

    return judge_score(data, rule)


RUBRICS = {
    "answer": RubricSpec("정답 일치", ("solve",), "none", answer, required=True),
    "length": RubricSpec("글자 수", ("solve", "caption"), "bounds", length),
    "judge": RubricSpec(
        "LLM Judge", ("solve", "caption", "decision"), "prompt", judge, calls_model=True
    ),
}
