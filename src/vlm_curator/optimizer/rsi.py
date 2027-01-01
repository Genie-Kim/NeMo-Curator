"""At most two voluntary pipeline edits, followed by one locked comparison."""

from contextlib import nullcontext
from pathlib import Path
from threading import Event

from ..backend import Backend
from ..config import Config
from ..datasets import Dataset
from ..pipeline.export import write_json
from ..pipeline.runner import open_backend
from ..recipe import Prompts
from ..recipes.snapshots import frozen_settings, revision
from ..recipes.versions import Registry
from ..workflow import resolve_workflow
from ..workflow.registry import Task
from .pipeline_edits import AFTER, BEFORE, SOLVE_NODES, decide, placement, rewire
from .rsi_trial import Reporter, Trial, TrialRunner, condition, eligible
from .strategies.validation import validate_instruction
from .trials import TrialSet, for_target, judge_hash, metered, with_guidance
from .workspace import (
    ExperimentExists,
    PipelineError,
    experiment_path,
    frozen_splits,
    select_sources,
)


class PipelineExperiment:
    """The agent edits a copy. Only a validated full recipe may become an inactive version."""

    def __init__(
        self,
        dataset: Dataset,
        *,
        learn: int = 6,
        test: int = 3,
        max_calls: int = 300,
        seed: int = 42,
        version: str | None = None,
        recipe: tuple[Config, Prompts] | None = None,
        audit_finalist: bool = False,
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

    def experiment_path(self, name: str | None) -> Path:
        try:
            return experiment_path(self.registry, name)
        except ExperimentExists:
            raise PipelineError(
                "이미 사용 중인 실험 또는 버전 이름입니다. 새 이름을 지정하세요."
            ) from None

    def _prepare(self, folder: Path) -> tuple[dict, dict[str, TrialSet], dict[str, list[str]]]:
        sources, selected = {}, {}
        cfg = for_target(self.config, self.target, None)
        for split, n in (("dev", self.learn), ("holdout", self.test)):
            source = folder / f"{split}-selected.jsonl"
            selected[split] = select_sources(
                self.dataset, folder / f"{split}.jsonl", source, self.target, n, self.seed
            )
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

    def execute(
        self,
        name: str | None = None,
        *,
        plan_only: bool = False,
        backend: Backend | None = None,
        stop: Event | None = None,
        report: Reporter | None = None,
    ) -> dict:
        with frozen_splits(self.dataset) as folder:
            plan, sources, selected = self._prepare(folder)
            if plan_only:
                return plan
            if plan["full_search_max_calls"] > self.max_calls:
                raise PipelineError(
                    f"호출 상한을 {plan['full_search_max_calls']}회 이상으로 설정하세요."
                )
            root = self.experiment_path(name)
            if stop and stop.is_set():
                raise InterruptedError()
            root.mkdir(parents=True)
            write_json(root / "plan.json", plan)
            write_json(root / "samples.json", selected)
            self.prompts.save(root / "base", source=True)
            write_json(root / "base/settings.json", frozen_settings(self.config))
            # An inserted repair must use the same model here and in the published version.
            optional = SOLVE_NODES.values() if self.target == "solve" else ()
            provider = (
                nullcontext(backend)
                if backend is not None
                else open_backend(sources["dev"].config, extra_operations=optional)
            )
            with provider as client, metered(client, self.max_calls, root) as meter:
                return self._search(TrialRunner(root, sources, meter, stop, report))

    def _search(self, run: TrialRunner) -> dict:
        stage, log = run.stage, run.log
        stage("baseline", 0)
        base = run.measure("dev", "baseline", self.config, self.prompts)
        log(trial=base.info)
        trials = [base]
        parent = base
        rule = None
        for i in (1, 2):
            context = {"task": self.target, "baseline": base.diagnostics(), "round": i}
            allowed = self._actions(parent.info["placement"], trials)
            if i == 2:
                first = trials[-1]
                signal = condition(first, base)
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
                    **decide(run.meter, context=context, actions=allowed, reflect=True, log=log),
                }
                log(rule=rule)
                if rule["prefer"] == "stop":
                    break
                context["rule"] = rule

            stage("propose", i)
            proposal = decide(run.meter, context=context, actions=allowed, log=log)
            if i == 1:
                decision = proposal
            log(round=i, parent=parent.info["name"], proposal=proposal)
            if proposal["action"] == "stop":
                break
            cfg, prompts = self._edit(parent, proposal)
            stage("evaluate", i)
            trial = run.measure("dev", f"probe-{i}", cfg, prompts, edit=proposal, base=base)
            log(trial=trial.info)
            trials.append(trial)
            if eligible(trial, base) and trial.rank() > parent.rank():
                parent = trial

        # Selection is final before either holdout run. Never return to the agent after this.
        gain = parent is not base
        unchanged = len(trials) == 1
        finalist = parent if gain or unchanged else max(trials[1:], key=Trial.rank)
        result = dict(
            experiment=run.root.name,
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
            self._holdout(run, base, finalist, result, gain)
        result["calls_used"] = run.meter.used
        write_json(run.root / "result.json", result)
        return result

    def _edit(self, parent: Trial, proposal: dict) -> tuple[Config, Prompts]:
        action = proposal["action"]
        if action == "guidance":
            try:
                suffix = validate_instruction(proposal["instruction"])
            except ValueError:
                raise PipelineError("허용되지 않는 생성 지시문입니다.") from None
            prompts = with_guidance(parent.prompts, self.target, "*", suffix)
            if prompts.templates == parent.prompts.templates:
                raise PipelineError("기존 지시문과 같은 제안입니다.")
            return parent.config, prompts

        # Reinserting a removed rewrite must restore the user's model and instruction.
        restore = action in (BEFORE, AFTER) and self.initial in (BEFORE, AFTER)
        return rewire(
            self.config if restore else parent.config, self.target, action
        ), parent.prompts

    def _holdout(
        self,
        run: TrialRunner,
        base: Trial,
        finalist: Trial,
        result: dict,
        gain: bool,
    ) -> None:
        """Compare only the locked finalist. An audit cannot promote an ineligible edit."""
        run.stage("holdout", 1)
        before = run.measure("holdout", "baseline", base.config, base.prompts)
        result.update(
            baseline_holdout=before.info["score"], baseline_test=before.info, audit_only=not gain
        )
        if finalist is base:
            return
        run.stage("holdout", 2)
        after = run.measure(
            "holdout",
            "finalist",
            finalist.config,
            finalist.prompts,
            edit=finalist.info,
            base=before,
        )
        result.update(candidate_holdout=after.info["score"], test=after.info)
        write_json(
            run.root / "holdout/metrics.json",
            {"baseline": before.metrics, "finalist": after.metrics},
        )
        if not gain:
            return
        if not eligible(after, before):
            result["outcome"] = "no_holdout_gain"
            return
        run.stage("publish", 2)
        result.update(outcome="validated", version=run.root.name)
        self.registry.publish(
            run.root.name,
            finalist.prompts,
            {**result, "source": "rsi", "calls_used": run.meter.used},
            config=finalist.config,
        )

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
