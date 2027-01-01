"""Read-only CLI preflight. No database in the workspace and no provider initialization."""

from pathlib import Path

from ..pipeline.runner import validate
from ..recipes.snapshots import revision
from ..recipes.versions import Registry
from ..rubrics.registry import RUBRICS
from ..workflow.compiler import compile_plan
from ..workflow.registry import NODES
from .workspace import Dataset, select_profile


def plan_dataset(
    root: Path,
    *,
    version: str | None,
    profile: str | None,
    limit: int | None,
    recipe_only: bool,
) -> dict:
    dataset = Dataset(root)
    registry = Registry(dataset)
    version = version or registry.active
    config, prompts = registry.load(version)
    recipe_hash = revision(config, prompts)
    select_profile(config, profile)
    plan = compile_plan(config.pipeline)
    plan.require_valid()
    models = {}
    for node in plan.path:
        if role := NODES[node.op].role:
            model = node.model or config.pipeline.node_models.get(node.id) or getattr(config, role)
            models[node.id] = model.model
    report = {
        "dataset": dataset.root.name,
        "version": version,
        "revision": recipe_hash,
        "backend": config.pipeline.backend,
        "workers": config.pipeline.workers,
        "profile": profile,
        "models": models,
        **plan.describe(),
    }
    if config.pipeline.curation:
        report["curation"] = config.pipeline.curation.model_dump(mode="json")
    if any(
        RUBRICS[rule.kind].calls_model
        for rollout in config.pipeline.rollouts
        for rule in rollout.rubrics
    ):
        models["score_rollout"] = config.judge.model
    if not recipe_only:
        sizes = dataset.check_splits()
        if sizes["train"]:
            inputs = validate(config, dataset.manifest("train"), limit=limit, prompts=prompts)
            report.update(inputs)
            total = sum(inputs["jobs"].values())
        else:
            report.update(rows=0, jobs={}, duplicates=0)
            total = 0
        report.update(samples=total, max_calls=total * plan.max_calls)
    return report
