"""Fixed, offline objectives for comparing prompt variants on identical jobs."""

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from ._checks import REJECTION_CODES, WEIGHTS, Verdict, assess

__all__ = ["REJECTION_CODES", "Observer", "evaluate", "evaluate_many"]

Observer = Callable[[dict, Verdict], None]


@dataclass
class _Stats:
    total: int = 0
    accepted: int = 0
    leaks: int = 0
    rejections: Counter = field(default_factory=Counter)
    judge_failures: Counter = field(default_factory=Counter)
    points: Counter = field(default_factory=Counter)

    def add(self, verdict: Verdict) -> None:
        self.total += 1
        self.leaks += verdict.leaked
        self.judge_failures.update(verdict.judge_failures)
        if verdict.rejection:
            self.rejections[verdict.rejection] += 1
        else:
            self.accepted += 1
            self.points.update(verdict.rubric)

    def score(self, weights: dict[str, int]) -> float:
        # Each dimension is a rating out of four. Every rejected job contributes zero.
        weighted = sum(self.points[key] * weight for key, weight in weights.items())
        return weighted / (400 * self.total)

    def summary(self, weights: dict[str, int]) -> dict:
        incomplete = ("failed", "pending", "incomplete", "invalid_rubric")
        return {
            "score": self.score(weights),
            "total": self.total,
            "accepted": self.accepted,
            "incomplete": sum(self.rejections[code] for code in incomplete),
            "leaks": self.leaks,
            "rejections": dict(self.rejections),
            "judge_failures": dict(self.judge_failures),
            "rubric_means": {
                key: self.points[key] / self.accepted for key in weights if self.accepted
            },
        }


def _verdicts(audit_path: Path, target: str) -> Iterator[tuple[dict, Verdict]]:
    run = audit_path.with_name("run.json")
    tolerance = 0.0
    if run.is_file():
        meta = json.loads(run.read_text(encoding="utf-8"))
        tolerance = meta.get("config", {}).get("pipeline", {}).get("tolerance", 0.0)

    with audit_path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("kind") not in (
                "sft",
                "short",
                "dense",
                "comparative",
            ):
                raise ValueError(f"Invalid audit job on line {number}")
            if (row["kind"] == "sft") != (target == "solve"):
                continue
            yield row, assess(row, tolerance)


def evaluate_many(audit_paths: list[Path], *, target: str, observe: Observer | None = None) -> dict:
    """Pool jobs across repeats, retaining individual scores in the supplied path order."""
    if target not in WEIGHTS:
        raise ValueError("target must be solve or caption")
    if not audit_paths:
        raise ValueError("Provide at least one audit path")
    weights = WEIGHTS[target]
    overall = _Stats()
    profiles = defaultdict(_Stats)
    repeat_scores = []
    for path in audit_paths:
        repeat = _Stats()
        for row, verdict in _verdicts(path, target):
            if observe is not None:
                observe(row, verdict)
            profile = row.get("profile")
            repeat.add(verdict)
            overall.add(verdict)
            if profile is not None:
                profiles[profile["name"]].add(verdict)
        if not repeat.total:
            raise ValueError(f"No audit jobs for target {target} in {path}")
        repeat_scores.append(repeat.score(weights))

    feedback = overall.summary(weights)
    return {
        **feedback,
        "feedback": feedback,
        "by_profile": {name: stats.summary(weights) for name, stats in profiles.items()},
        "repeat_scores": repeat_scores,
    }


def evaluate(audit_path: Path, *, target: str) -> dict:
    """Return job-weighted quality, local profile reports and text-free proposal feedback."""
    result = evaluate_many([audit_path], target=target)
    del result["repeat_scores"]
    return result
