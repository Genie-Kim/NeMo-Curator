"""Tune one teacher operation in a dataset without changing its active prompts."""

import shutil
import tomllib
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel, ConfigDict, Field

from ..backend import Backend
from ..config import Config
from ..datasets import Dataset
from ..datasets.splits import check
from ..pipeline.export import write_json
from ..pipeline.manifest import digest
from ..pipeline.runner import open_backend
from ..pipeline.store import encode
from ..recipe import Prompts
from .registry import Registry, named_path
from .search import Candidate, Proposer, improves, search
from .strategies import propose
from .trials import Meter, Target, TrialSet, for_target, judge_hash, snapshot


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


def _scope(config: Config, target: Target) -> str:
    profiles = config.pipeline.profiles
    if len(profiles) != 1:
        return "Respect the language and length requested for each task."
    profile = profiles[0]
    limits = profile.limits("sft" if target == "solve" else "dense")
    scope = f"language={profile.language}"
    if limits:
        scope += f", length={limits.min_chars}..{limits.max_chars} characters"
    return scope


def _variant(base: Prompts, target: Target, key: str, instruction: str) -> Prompts:
    result = deepcopy(base)
    guidance = deepcopy(base.guidance)
    guidance.setdefault(target, {})[key] = instruction
    result.set_guidance(guidance)
    return result


class Experiment:
    def __init__(
        self,
        dataset: Dataset,
        target: Target,
        settings: SearchSettings,
        *,
        profile: str | None = None,
        version: str | None = None,
    ):
        self.dataset = dataset
        self.registry = Registry(dataset)
        self.parent = version or self.registry.active
        config, self.base = self.registry.load(self.parent)
        # A manual recipe pins the whole configuration, including profiles outside
        # this trial. Legacy prompt-only lineages continue to follow pipeline.toml.
        self.snapshot_config = config if "settings" in self.registry.metadata(self.parent) else None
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
        with TemporaryDirectory(prefix="curator-splits-") as tmp:
            folder = Path(tmp)
            # Check the frozen rows that will actually be evaluated, not a previous read.
            manifests = {"train": self.dataset.manifest("train")}
            for split in ("dev", "holdout"):
                manifests[split] = folder / f"{split}.jsonl"
                shutil.copyfile(self.dataset.manifest(split), manifests[split])
            counts = check(self.dataset.data, manifests)
            if not counts["dev"] or not counts["holdout"]:
                raise ValueError("Optimization needs nonempty dev.jsonl and holdout.jsonl")
            dev = self._split(folder, "dev")
            holdout = self._split(folder, "holdout")
            plan = self._plan(dev, holdout)
            if plan_only:
                return plan
            if not plan["affordable_candidates"]:
                raise ValueError(
                    f"max_calls too low. Reserve at least {plan['minimum_calls']} calls."
                )
            if not name or name == "base":
                raise ValueError("Choose a unique --name other than base")
            if named_path(self.registry.versions, name).exists():
                raise ValueError(f"Version {name} already exists")
            root = named_path(self.dataset.experiments, name)
            root.mkdir(parents=True)
            write_json(root / "plan.json", plan)
            self.base.save(root / "base")
            client = nullcontext(backend) if backend is not None else open_backend(self.config)
            with client as live:
                meter = Meter(live, self.settings.max_calls)
                try:
                    return self._run(name, root, dev, holdout, meter, proposer)
                finally:
                    write_json(
                        root / "calls.json", {"used": meter.used, "by_operation": meter.counts}
                    )

    def _split(self, folder: Path, split: str) -> TrialSet:
        path = folder / f"{split}-tasks.jsonl"
        snapshot(folder / f"{split}.jsonl", path, self.target, split)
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
        name: str,
        root: Path,
        dev: TrialSet,
        holdout: TrialSet,
        meter: Meter,
        proposer: Proposer,
    ) -> dict:
        initial = self.base.guidance.get(self.target, {}).get(self.key, "")
        original = Candidate(
            "baseline", initial, dev.measure(self.base, root / "dev/baseline", meter)
        )

        def record(event: dict) -> None:
            with (root / "history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(encode({**event, "calls_used": meter.used}) + "\n")

        def measure(label: str, text: str) -> dict:
            prompts = _variant(self.base, self.target, self.key, text)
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
            winner = _variant(self.base, self.target, self.key, best.instruction)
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
