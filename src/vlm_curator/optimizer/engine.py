"""Tune one teacher operation in a dataset without changing its active prompts."""

import tomllib
from contextlib import nullcontext
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from ..backend import Backend
from ..config import Config
from ..datasets import Dataset
from ..pipeline.export import write_json
from ..pipeline.manifest import digest
from ..pipeline.runner import open_backend
from ..recipes.versions import Registry
from ..workflow.registry import Task
from .search import Candidate, Proposer, improves, search
from .strategies import propose
from .trials import Meter, TrialSet, for_target, judge_hash, metered, with_guidance
from .workspace import experiment_path, frozen_splits, snapshot


class SearchSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    generations: int = Field(default=2, ge=1)
    population: int = Field(default=3, ge=1)
    repeats: int = Field(default=1, ge=1)
    max_calls: int = Field(default=300, ge=1)
    seed: int = 42

    @classmethod
    def load(cls, path: Path, **overrides) -> "SearchSettings":
        with path.open("rb") as stream:
            values = tomllib.load(stream)
        return cls.model_validate(values | {k: v for k, v in overrides.items() if v is not None})


def _scope(config: Config, target: Task) -> str:
    profiles = config.pipeline.profiles
    if len(profiles) != 1:
        return "Respect the language and length requested for each task."
    profile = profiles[0]
    limits = profile.limits("sft" if target == "solve" else "dense")
    scope = f"language={profile.language}"
    if limits:
        scope += f", length={limits.min_chars}..{limits.max_chars} characters"
    return scope


class Experiment:
    def __init__(
        self,
        dataset: Dataset,
        target: Task,
        settings: SearchSettings,
        *,
        profile: str | None = None,
        version: str | None = None,
    ):
        self.dataset = dataset
        self.registry = Registry(dataset)
        self.parent = version or self.registry.active
        config, self.base = self.registry.load(self.parent)
        # Freeze the actual production recipe, including profiles and rollout
        # sections excluded from a trial, even when starting from base or V1.
        self.snapshot_config = config
        self.config = for_target(config, target, profile)
        self.target = target
        self.key = profile or "*"
        self.settings = settings

    def execute(
        self,
        name: str | None = None,
        *,
        plan_only: bool = False,
        backend: Backend | None = None,
        proposer: Proposer = propose,
    ) -> dict:
        with frozen_splits(self.dataset) as folder:
            dev = self._split(folder, "dev")
            holdout = self._split(folder, "holdout")
            plan = self._plan(dev, holdout)
            if plan_only:
                return plan
            if not plan["affordable_candidates"]:
                raise ValueError(
                    f"max_calls too low. Reserve at least {plan['minimum_calls']} calls."
                )
            root = experiment_path(self.registry, name)
            root.mkdir(parents=True)
            write_json(root / "plan.json", plan)
            self.base.save(root / "base")
            client = nullcontext(backend) if backend is not None else open_backend(self.config)
            with client as live, metered(live, self.settings.max_calls, root) as meter:
                return self._run(root, dev, holdout, meter, proposer)

    def _split(self, folder: Path, split: str) -> TrialSet:
        path = folder / f"{split}-tasks.jsonl"
        snapshot(folder / f"{split}.jsonl", path, self.target)
        try:
            return TrialSet(self.config, self.base, path, self.target, self.settings.repeats)
        except ValueError as exc:
            raise ValueError(f"{split}: {exc}") from exc

    def _plan(self, dev: TrialSet, holdout: TrialSet) -> dict:
        fixed = dev.max_calls + 2 * holdout.max_calls
        per_candidate = dev.max_calls + 1
        desired = self.settings.generations * self.settings.population
        affordable = max(0, (self.settings.max_calls - fixed) // per_candidate)
        return {
            "target": self.target,
            "profile": self.key,
            "parent": self.parent,
            "settings": self.settings.model_dump(),
            "baseline_sha256": digest(self.base.templates),
            "judge_sha256": judge_hash(self.base),
            "dev": dev.plan,
            "holdout": holdout.plan,
            "minimum_calls": fixed + per_candidate,
            "full_search_max_calls": fixed + desired * per_candidate,
            "affordable_candidates": min(desired, affordable),
        }

    def _run(
        self,
        root: Path,
        dev: TrialSet,
        holdout: TrialSet,
        meter: Meter,
        proposer: Proposer,
    ) -> dict:
        name = root.name
        initial = self.base.guidance.get(self.target, {}).get(self.key, "")
        original = Candidate(
            "baseline", initial, dev.measure(self.base, root / "dev/baseline", meter)
        )

        def record(event: dict) -> None:
            meter.record(root, event)

        def measure(label: str, text: str) -> dict:
            prompts = with_guidance(self.base, self.target, self.key, text)
            return dev.measure(prompts, root / "dev" / label, meter)

        record({"name": original.name, "instruction": initial, "metrics": original.metrics})
        reserve = 2 * holdout.max_calls + dev.max_calls + 1
        best = search(
            baseline=original,
            target=self.target,
            scope=_scope(self.config, self.target),
            seed=self.settings.seed,
            population=self.settings.population,
            generations=self.settings.generations,
            meter=meter,
            propose=proposer,
            measure=measure,
            record=record,
            can_afford=lambda: meter.used + reserve <= meter.maximum,
        )
        result = {
            "experiment": name,
            "parent": self.parent,
            "target": self.target,
            "profile": self.key,
            "baseline_dev": original.metrics["score"],
            "candidate": None,
            "version": None,
            "outcome": "no_dev_gain",
        }
        if best is not None:
            # Selection is complete. No further proposals are made after accessing holdout.
            winner = with_guidance(self.base, self.target, self.key, best.instruction)
            before = holdout.measure(self.base, root / "holdout/baseline", meter)
            after = holdout.measure(winner, root / "holdout/finalist", meter)
            result.update(
                candidate=best.name,
                candidate_dev=best.metrics["score"],
                baseline_holdout=before["score"],
                candidate_holdout=after["score"],
                outcome="no_holdout_gain",
            )
            write_json(root / "holdout/metrics.json", {"baseline": before, "finalist": after})
            if improves(after, before):
                result.update(outcome="validated", version=name)
                self.registry.publish(name, winner, result, config=self.snapshot_config)
        result["calls_used"] = meter.used
        write_json(root / "result.json", result)
        return result
