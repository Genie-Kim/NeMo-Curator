"""At most two voluntary pipeline edits, followed by one locked comparison."""

import json
import shutil
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from ..config import Config
from ..datasets import Dataset
from ..datasets.splits import check
from ..models import Sample
from ..pipeline.export import write_json
from ..pipeline.manifest import digest
from ..pipeline.media import identify
from ..pipeline.runner import open_backend
from ..pipeline.store import encode
from ..quality.repair import repair_trigger
from ..recipe import Prompts, Solution
from ..recipes.snapshots import frozen_settings, revision
from ..recipes.versions import Registry, named_path
from ..workflow import resolve_workflow
from ..workflow.registry import Task
from .engine import _variant
from .pipeline_edits import AFTER, BEFORE, SOLVE_NODES, PipelineError, decide, placement, rewire
from .search import improves
from .strategies.validation import aggregate_feedback, validate_instruction
from .trials import Meter, TrialSet, for_target, judge_hash


def _select(ds, manifest, dest, target, n, seed):
    """Sample distinct sources deterministically, skipping overlapping images within a split."""
    split = manifest.stem
    rows = []
    with manifest.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = Sample.model_validate_json(line)
            if target == "solve" and (row.answer_only or row.question is None):
                continue
            rows.append(row)
    seen = set()
    selected = []
    with dest.open("w", encoding="utf-8") as out:
        for row in sorted(rows, key=lambda x: digest([seed, split, x.sample_id])):
            sources = {identify(ds.data, ref)[0] for ref in row.images}
            if row.source_id:
                sources.add("source:" + row.source_id)
            if sources & seen:
                continue
            seen.update(sources)
            row.split = split
            out.write(row.model_dump_json() + "\n")
            selected.append(row.sample_id)
            if len(selected) == n:
                return selected
    raise PipelineError(
        f"{split}.jsonl에 서로 다른 원본의 작업이 {n}건 필요합니다. 현재 {len(selected)}건입니다."
    )


@dataclass
class _Trial:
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


def _contrast(reference, passed, reached):
    return dict(
        fixed=len(passed - reference.passed),
        regressed=len(reference.passed - passed),
        unresolved=reference.metrics["total"] - len(reference.passed | passed),
        failures_reaching_rewrite=len(reached - reference.passed),
    )


def _saves_calls(trial, base):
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


def _condition(trial, base):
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


class PipelineExperiment:
    """The agent edits a copy. Only a validated full recipe may become an inactive version."""

    def __init__(
        self,
        dataset: Dataset,
        *,
        learn=6,
        test=3,
        max_calls=300,
        seed=42,
        version=None,
        recipe: tuple[Config, Prompts] | None = None,
        audit_finalist=False,
    ):
        if any(type(x) is not int or x < 1 for x in (learn, test, max_calls)):
            raise PipelineError("샘플 수와 호출 상한은 양의 정수여야 합니다.")
        self.dataset = dataset
        self.registry = Registry(dataset)
        self.parent = version or self.registry.active
        config, self.prompts = recipe or self.registry.load(self.parent)
        self.target: Task = "solve" if dataset.kind == "sft" else "caption"
        self.initial = placement(config, self.target)
        self.config = config.model_copy(deep=True)
        self.config.pipeline.workflow = resolve_workflow(self.config.pipeline)
        self.learn, self.test = learn, test
        self.seed, self.max_calls = seed, max_calls
        self.audit_finalist = audit_finalist

    def _prepare(self, folder):
        ds = self.dataset
        manifests = {"train": ds.manifest("train")}
        for split in ("dev", "holdout"):
            path = ds.manifest(split)
            if not path.is_file():
                raise PipelineError(f"{split}.jsonl이 필요합니다.")
            manifests[split] = folder / path.name
            shutil.copyfile(path, manifests[split])
        check(ds.data, manifests)
        sources, selected = {}, {}
        cfg = for_target(self.config, self.target, None)
        for split, n in (("dev", self.learn), ("holdout", self.test)):
            source = folder / f"{split}-selected.jsonl"
            selected[split] = _select(ds, manifests[split], source, self.target, n, self.seed)
            sources[split] = TrialSet(cfg, self.prompts, source, self.target, 1)
            if sources[split].jobs != n:
                raise PipelineError(f"{split}의 유효한 작업 수와 선택한 샘플 수가 다릅니다.")
        dev, holdout = sources["dev"], sources["holdout"]
        extra = int(self.initial in ("off", "normalize"))
        # One optional stage can cost at most one call per sample.
        maximum = (
            3 * dev.max_calls + 2 * holdout.max_calls + extra * (2 * self.learn + self.test) + 3
        )
        plan = dict(
            mode="rsi",
            initial_actions=self._actions(self.initial),
            parent=self.parent,
            profile="*",
            target=self.target,
            seed=self.seed,
            learn=self.learn,
            test=self.test,
            max_calls=self.max_calls,
            full_search_max_calls=maximum,
            audit_finalist=self.audit_finalist,
            baseline_sha256=revision(self.config, self.prompts),
            judge_sha256=judge_hash(self.prompts),
            inputs={key: trial.plan["input_sha256"] for key, trial in sources.items()},
        )
        return plan, sources, selected

    def execute(self, name=None, *, plan_only=False, backend=None, stop=None, report=None):
        with TemporaryDirectory(prefix="curator-rsi-") as tmp:
            plan, sources, selected = self._prepare(Path(tmp))
            if plan_only:
                return plan
            if plan["full_search_max_calls"] > self.max_calls:
                raise PipelineError(
                    f"호출 상한을 {plan['full_search_max_calls']}회 이상으로 설정하세요."
                )
            if not name or name.casefold() == "base":
                raise PipelineError("base 이외의 실험 이름을 지정하세요.")
            root = named_path(self.dataset.experiments, name)
            if named_path(self.registry.versions, name).exists() or root.exists():
                raise PipelineError("같은 이름의 실험 또는 버전이 이미 있습니다.")
            if stop and stop.is_set():
                raise InterruptedError()
            root.mkdir(parents=True)
            write_json(root / "plan.json", plan)
            write_json(root / "samples.json", selected)
            self.prompts.save(root / "base", source=True)
            write_json(root / "base/settings.json", frozen_settings(self.config))
            provider = (
                nullcontext(backend) if backend is not None else open_backend(sources["dev"].config)
            )
            with provider as client:
                meter = Meter(client, self.max_calls)
                try:
                    return self._search(root, sources, meter, stop, report)
                finally:
                    write_json(
                        root / "calls.json", {"used": meter.used, "by_operation": meter.counts}
                    )

    def _measure(self, root, source, config, prompts, meter, stop, action, reason, base=None):
        evaluation = TrialSet(
            for_target(config, self.target, None), prompts, source.source, self.target, 1
        )
        if evaluation.plan["input_sha256"] != source.plan["input_sha256"]:
            raise PipelineError("실험 도중 입력이 변경되었습니다.")
        start = meter.used
        metrics = evaluation.measure(prompts, root, meter, stop=stop)
        passed, reached, applied = set(), set(), set()
        defects = Counter()
        with (root / "audit.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["status"] == "accepted":
                    passed.add(row["job_key"])
                attempt = row["attempts"][-1]
                for node in attempt["nodes"]:
                    if node["id"].startswith("rewrite-") or node["id"] in SOLVE_NODES.values():
                        reached.add(row["job_key"])
                        if node.get("applied", node["id"].startswith("rewrite-")):
                            applied.add(row["job_key"])
                if self.target == "solve":
                    sample = row["sample"]
                    defect = repair_trigger(
                        sample["question"],
                        Solution.model_validate(attempt["candidate"]),
                        len(sample["images"]),
                        sample.get("requires_both", False),
                    )
                    if defect:
                        defects[defect] += 1
        info = dict(
            name=root.name,
            placement=placement(config, self.target),
            action=action,
            reason=reason,
            score=metrics["score"],
            accepted=metrics["accepted"],
            total=metrics["total"],
            calls=meter.used - start,
            reached=len(reached),
            applied=len(applied),
            public_defects=dict(defects),
        )
        info["structure_changed"] = info["placement"] != self.initial
        trial = _Trial(config, prompts, metrics, passed, info)
        info.update(_contrast(base or trial, passed, reached))
        write_json(root / "metrics.json", metrics)
        return trial

    def _search(self, root, sources, meter, stop, report):
        def stage(label, attempt):
            if stop and stop.is_set():
                raise InterruptedError()
            if report:
                report(label, attempt)

        def log(**event):
            with (root / "history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(encode({**event, "calls_used": meter.used}) + "\n")

        stage("baseline", 0)
        dev = sources["dev"]
        base = self._measure(
            root / "dev/baseline",
            dev,
            self.config,
            self.prompts,
            meter,
            stop,
            "baseline",
            "기준 경로",
        )
        log(trial=base.info)
        trials = [base]
        parent = base
        rule = None
        for i in (1, 2):
            context = {"task": self.target, "baseline": base.diagnostics(), "round": i}
            allowed = self._actions(parent.info["placement"], trials)
            if i == 2:
                first = trials[-1]
                signal = _condition(first, base)
                context.update(
                    first=first.diagnostics(),
                    parent=parent.info["name"],
                    contrast={
                        k: first.info[k]
                        for k in ("fixed", "regressed", "unresolved", "failures_reaching_rewrite")
                    },
                    observed=signal,
                )
                stage("reflect", i)
                rule = {
                    "when": signal,
                    **decide(meter, context=context, actions=allowed, reflect=True, log=log),
                }
                log(rule=rule)
                if rule["prefer"] == "stop":
                    break
                context["rule"] = rule

            stage("propose", i)
            proposal = decide(meter, context=context, actions=allowed, log=log)
            if i == 1:
                decision = proposal
            log(round=i, parent=parent.info["name"], proposal=proposal)
            action = proposal["action"]
            if action == "stop":
                break
            cfg, prompts = parent.config, parent.prompts
            if action == "guidance":
                try:
                    suffix = validate_instruction(proposal["instruction"])
                except ValueError:
                    raise PipelineError("허용되지 않는 생성 지시문입니다.") from None
                prompts = _variant(prompts, self.target, "*", suffix)
                if prompts.templates == parent.prompts.templates:
                    raise PipelineError("기존 지시문과 같은 제안입니다.")
            else:
                # When a removed custom node is reinserted, retain its model and prompt.
                if action in (BEFORE, AFTER) and self.initial in (BEFORE, AFTER):
                    cfg = self.config
                cfg = rewire(cfg, self.target, action)
            stage("evaluate", i)
            trial = self._measure(
                root / "dev" / f"probe-{i}",
                dev,
                cfg,
                prompts,
                meter,
                stop,
                action,
                proposal["reason"],
                base,
            )
            log(trial=trial.info)
            trials.append(trial)
            if self._eligible(trial, base) and trial.rank() > parent.rank():
                parent = trial

        # Selection is final before either holdout run. Never return to the agent after this.
        gain = parent is not base
        unchanged = len(trials) == 1
        finalist = parent if gain or unchanged else max(trials[1:], key=_Trial.rank)
        result = dict(
            experiment=root.name,
            parent=self.parent,
            target=self.target,
            profile="*",
            baseline_dev=base.info["score"],
            decision=decision,
            candidate_dev=finalist.info["score"] if not unchanged else None,
            candidate=finalist.info["name"] if not unchanged else None,
            version=None,
            outcome="unchanged" if unchanged else "no_dev_gain",
            trials=[t.info for t in trials],
        )
        if rule:
            result["rule"] = rule
        log(finalist=result["candidate"], eligible=gain)
        if gain or self.audit_finalist:
            stage("holdout", 1)
            test = sources["holdout"]
            before = self._measure(
                root / "holdout/baseline",
                test,
                base.config,
                base.prompts,
                meter,
                stop,
                "baseline",
                "기준 경로",
            )
            result.update(baseline_holdout=before.info["score"], baseline_test=before.info)
            if unchanged:
                result.update(audit_only=True, calls_used=meter.used)
                write_json(root / "result.json", result)
                return result
            stage("holdout", 2)
            after = self._measure(
                root / "holdout/finalist",
                test,
                finalist.config,
                finalist.prompts,
                meter,
                stop,
                finalist.info["action"],
                finalist.info["reason"],
                before,
            )
            result.update(
                candidate_holdout=after.info["score"],
                test=after.info,
                audit_only=not gain,
            )
            write_json(
                root / "holdout/metrics.json",
                {"baseline": before.metrics, "finalist": after.metrics},
            )
            if gain:
                result["outcome"] = "no_holdout_gain"
            if gain and self._eligible(after, before):
                stage("publish", 2)
                result.update(outcome="validated", version=root.name)
                self.registry.publish(
                    root.name,
                    finalist.prompts,
                    {**result, "source": "rsi", "calls_used": meter.used},
                    config=finalist.config,
                )
        result["calls_used"] = meter.used
        write_json(root / "result.json", result)
        return result

    @staticmethod
    def _eligible(trial, base):
        if (
            trial.info["structure_changed"]
            and trial.info["placement"] != "off"
            and not trial.info["applied"]
        ):
            return False
        return improves(trial.metrics, base.metrics) or _saves_calls(trial, base)

    def _actions(self, current, trials=()):
        # Neither a previous proposal nor a recommendation can require a structure change.
        choices = {BEFORE, AFTER}
        if self.target == "solve":
            choices.update(SOLVE_NODES)
        tried = {current, *(t.info["placement"] for t in trials)}
        actions = (choices - tried) | {"guidance", "stop"}
        if current != "off" and "off" not in tried:
            actions.add("remove")
        return sorted(actions)
