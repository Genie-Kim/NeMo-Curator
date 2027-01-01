"""Evaluate a graph edit against a fixed baseline and expose aggregate diagnostics only."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event

from ..config import Config
from ..pipeline.export import write_json
from ..quality.repair import repair_trigger
from ..recipe import Prompts, Solution
from ..workflow.registry import node_spec
from .pipeline_edits import AFTER, OPTIONAL, placement
from .search import improves
from .strategies.validation import aggregate_feedback
from .trials import Meter, TrialSet, for_target
from .workspace import PipelineError

Reporter = Callable[[str, int], None]


@dataclass
class Trial:
    config: Config
    prompts: Prompts
    metrics: dict
    passed: set[str]
    info: dict

    def rank(self):
        return (self.info["score"], -self.info["calls"], -self.metrics["leaks"])

    def diagnostics(self):
        # No raw job IDs, private text, prompts, model explanations or images in proposals.
        return {
            "placement": self.info["placement"],
            "action": self.info["action"],
            "calls": self.info["calls"],
            "applied": self.info["applied"],
            "public_defects": self.info["public_defects"],
            "feedback": aggregate_feedback(self.metrics["feedback"]),
        }


def _contrast(reference: Trial, passed: set[str], reached: set[str]) -> dict:
    return dict(
        fixed=len(passed - reference.passed),
        regressed=len(reference.passed - passed),
        unresolved=reference.metrics["total"] - len(reference.passed | passed),
        failures_reaching_rewrite=len(reached - reference.passed),
    )


def _saves_calls(trial: Trial, base: Trial) -> bool:
    """Allow pruning only if it actually saves calls while preserving quality and cases."""
    return (
        trial.info["action"] == "remove"
        and base.info["placement"] != "off"
        and trial.info["score"] == base.info["score"]
        and trial.info["calls"] < base.info["calls"]
        and trial.passed == base.passed
        and trial.metrics["leaks"] <= base.metrics["leaks"]
        and trial.metrics["by_profile"].keys() == base.metrics["by_profile"].keys()
        and all(
            trial.metrics["by_profile"][key]["score"] >= old["score"]
            and trial.metrics["by_profile"][key]["leaks"] <= old["leaks"]
            for key, old in base.metrics["by_profile"].items()
        )
    )


def condition(trial: Trial, base: Trial) -> str:
    info = trial.info
    if info["regressed"]:
        return "regression"
    if (
        info["placement"] == AFTER
        and base.metrics["total"] > len(base.passed)
        and not info["failures_reaching_rewrite"]
    ):
        return "target_blocked_before_rewrite"
    if _saves_calls(trial, base):
        return "cost_gain"
    if improves(trial.metrics, base.metrics):
        return "quality_gain"
    return "no_gain"


def eligible(trial: Trial, base: Trial) -> bool:
    if (
        trial.info["structure_changed"]
        and trial.info["placement"] != "off"
        and not trial.info["applied"]
    ):
        return False
    return improves(trial.metrics, base.metrics) or _saves_calls(trial, base)


@dataclass(frozen=True)
class TrialRunner:
    """Keep model budget, cancellation and pinned inputs local to one experiment."""

    root: Path
    sources: dict[str, TrialSet]
    meter: Meter
    stop: Event | None
    report: Reporter | None

    def stage(self, label: str, attempt: int) -> None:
        if self.stop and self.stop.is_set():
            raise InterruptedError()
        if self.report:
            self.report(label, attempt)

    def log(self, **event) -> None:
        self.meter.record(self.root, event)

    def measure(
        self,
        split: str,
        name: str,
        config: Config,
        prompts: Prompts,
        *,
        edit: dict | None = None,
        base: Trial | None = None,
    ) -> Trial:
        """Score and collect paired evidence in the same pass over the audit file."""
        source = self.sources[split]
        root = self.root / split / name
        evaluation = source
        if base is not None:
            evaluation = TrialSet(
                for_target(config, source.target, None), prompts, source.source, source.target, 1
            )
            if evaluation.plan["input_sha256"] != source.plan["input_sha256"]:
                raise PipelineError("실험 도중 입력이 변경되었습니다.")
        passed, reached, applied = set(), set(), set()
        defects = Counter()

        def observe(row, verdict):
            key = row["job_key"]
            if verdict.rejection is None:
                passed.add(key)
            attempt = row["attempts"][-1]
            for node in attempt["nodes"]:
                if node_spec(node["id"]).op in OPTIONAL:
                    reached.add(key)
                    if node.get("applied", True):
                        applied.add(key)
            if source.target == "solve":
                sample = row["sample"]
                defect = repair_trigger(
                    sample["question"],
                    Solution.model_validate(attempt["candidate"]),
                    len(sample["images"]),
                    sample.get("requires_both", False),
                )
                if defect:
                    defects[defect] += 1

        start = self.meter.used
        metrics = evaluation.measure(prompts, root, self.meter, stop=self.stop, observe=observe)
        position = placement(config, source.target)
        info = dict(
            name=root.name,
            placement=position,
            action=edit["action"] if edit else "baseline",
            reason=edit["reason"] if edit else "기준 경로",
            score=metrics["score"],
            accepted=metrics["accepted"],
            total=metrics["total"],
            calls=self.meter.used - start,
            reached=len(reached),
            applied=len(applied),
            public_defects=dict(defects),
            structure_changed=base is not None and position != base.info["placement"],
        )
        trial = Trial(config, prompts, metrics, passed, info)
        info.update(_contrast(base or trial, passed, reached))
        write_json(root / "metrics.json", metrics)
        return trial
