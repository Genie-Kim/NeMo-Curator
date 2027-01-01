"""Elitist selection with reflection, mutation and two-parent recombination."""

import random
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Protocol

from ..backend import Backend
from ..workflow.registry import Task
from .strategies import validate_instruction
from .trials import Meter


class Proposer(Protocol):
    """Extension point for proposal providers. Evaluation and selection stay fixed."""

    def __call__(
        self,
        backend: Backend,
        *,
        target: str,
        parents: list[str],
        feedback: dict,
        scope: str,
        strategy: str,
    ) -> str: ...


@dataclass
class Candidate:
    name: str
    instruction: str
    metrics: dict

    def rank(self) -> tuple:
        return (self.metrics["score"], -self.metrics["leaks"], self.metrics["accepted"])


def improves(metrics: dict, baseline: dict) -> bool:
    """Only promote a strict gain with no decline in pass counts or leakage by profile."""

    def safe(new: dict, old: dict) -> bool:
        return (
            new["total"] == old["total"]
            and new["accepted"] >= old["accepted"]
            and new["leaks"] <= old["leaks"]
        )

    return (
        metrics["score"] > baseline["score"]
        and safe(metrics, baseline)
        and metrics["by_profile"].keys() == baseline["by_profile"].keys()
        and all(
            safe(metrics["by_profile"][key], old) for key, old in baseline["by_profile"].items()
        )
    )


def breed(elites: list[Candidate], index: int, rng: random.Random) -> tuple[str, list[Candidate]]:
    if index == 0:
        return "reflection", [elites[0]]
    parents = [c for c in elites if c.instruction]
    if len(parents) >= 2 and index % 2:
        return "crossover", [parents[0], rng.choice(parents[1:])]
    return "mutation", [rng.choice(elites)]


def search(
    *,
    baseline: Candidate,
    scope: str,
    target: Task,
    seed: int,
    generations: int,
    population: int,
    propose: Proposer,
    meter: Meter,
    measure: Callable[[str, str], dict],
    record: Callable[[dict], None],
    can_afford: Callable[[], bool],
) -> Candidate | None:
    rng = random.Random(seed)
    elites = [baseline]
    seen = {baseline.instruction}
    best = None
    for generation in range(1, generations + 1):
        children = []
        for index in range(population):
            if not can_afford():
                return best
            name = f"g{generation:03d}-{index + 1:03d}"
            method, parents = breed(elites, index, rng)
            event = {
                "name": name,
                "generation": generation,
                "strategy": method,
                "parents": [p.name for p in parents],
            }
            try:
                text = validate_instruction(
                    propose(
                        meter,
                        target=target,
                        parents=[p.instruction for p in parents],
                        feedback=parents[0].metrics["feedback"],
                        scope=scope,
                        strategy=method,
                    )
                )
            except ValueError:
                record({**event, "skipped": "invalid_proposal"})
                continue
            if text in seen:
                record({**event, "skipped": "duplicate"})
                continue
            seen.add(text)
            candidate = Candidate(name, text, measure(name, text))
            children.append(candidate)
            record({**event, **asdict(candidate)})
            if improves(candidate.metrics, baseline.metrics) and (
                best is None or candidate.rank() > best.rank()
            ):
                best = candidate
        elites = sorted(elites + children, key=Candidate.rank, reverse=True)[: max(3, population)]
    return best
