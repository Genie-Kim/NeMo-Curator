"""Workspace-aware CLI. Explicit names keep data production and tuning outputs separate."""

import argparse
from pathlib import Path

from ..optimizer.engine import Experiment, SearchSettings
from ..pipeline.runner import run, show_progress, validate
from ..recipes.snapshots import frozen_settings, revision
from ..recipes.versions import Registry, named_path
from ..workflow.compiler import compile_plan
from .status import status
from .workspace import Dataset, create, select_profile


def register(commands, positive) -> None:
    dataset = commands.add_parser(
        "dataset", help="manage per-dataset inputs, runs and workflow versions"
    )
    actions = dataset.add_subparsers(dest="action", required=True)
    listing = actions.add_parser("list", help="list workspaces under a directory")
    listing.add_argument("root", nargs="?", default=Path("datasets"), type=Path)
    init = actions.add_parser("init", help="create an empty dataset workspace")
    init.add_argument("root", type=Path)
    init.add_argument("--kind", choices=("sft", "caption"), default="sft")
    init.add_argument("--config", type=Path, help="copy endpoint, prompt and profile settings")
    activate = actions.add_parser(
        "activate", help="select a validated snapshot or roll back to base"
    )
    activate.add_argument("root", type=Path)
    activate.add_argument("version")
    versions = actions.add_parser("versions", help="list workflow snapshots")
    versions.add_argument("root", type=Path)
    snapshot = actions.add_parser(
        "snapshot", help="freeze a recipe without changing the active version"
    )
    snapshot.add_argument("root", type=Path)
    snapshot.add_argument("--name", required=True, help="unused version name")
    snapshot.add_argument("--version", default="base", help="source recipe (default: base)")
    snapshot.add_argument("--note", default="", help="short description of the change")
    show = actions.add_parser("show", help="print effective recipe settings without credentials")
    show.add_argument("root", type=Path)
    show.add_argument("--version", help="default: active version")
    show.add_argument("--templates", action="store_true", help="include source prompt templates")
    overview = actions.add_parser("status", help="summarize runs, experiments and prompt versions")
    overview.add_argument("root", type=Path)
    check = actions.add_parser(
        "check", help="validate splits and count planned jobs without inference"
    )
    generate = actions.add_parser("run", help="generate training rows for this dataset")
    optimize = commands.add_parser(
        "optimize", help="search teacher prompts on dev and verify on holdout"
    )
    rsi = commands.add_parser("rsi", help="optimize a pipeline with two agent-guided probes")
    rsi.add_argument("root", type=Path)
    rsi.add_argument("--version", help="start from this version instead of the active recipe")
    rsi.add_argument("--learn", type=positive, default=6, help="distinct dev samples")
    rsi.add_argument("--test", type=positive, default=3, help="reserved holdout samples")
    rsi.add_argument("--max-calls", type=positive)
    rsi.add_argument("--seed", type=int)
    rsi.add_argument("--name", help="experiment and potential inactive version name")
    rsi.add_argument("--plan", action="store_true", help="check sample counts and call budget")
    rsi.add_argument(
        "--audit-finalist",
        action="store_true",
        help="also compare a non-improving finalist once on holdout, never promote it",
    )
    for action in (check, generate, optimize):
        action.add_argument("root", type=Path)
        action.add_argument("--version", help="default: active workflow version")
        action.add_argument("--profile", help="restrict to a named language and length profile")
    generate.add_argument("--name", required=True, help="run directory name under runs/")
    generate.add_argument("--limit", type=positive)
    generate.add_argument("--workers", type=positive)
    generate.add_argument("--resume", action="store_true")
    optimize.add_argument("--name", help="new experiment and potential version name")
    optimize.add_argument("--target", choices=("solve", "caption"), required=True)
    optimize.add_argument(
        "--plan", action="store_true", help="show a call budget estimate without inference"
    )
    for key in ("generations", "population", "max-calls", "repeats"):
        optimize.add_argument("--" + key, type=positive)
    optimize.add_argument("--seed", type=int)


def dispatch(args: argparse.Namespace) -> dict:
    if args.command == "rsi":
        from ..optimizer.rsi import PipelineExperiment

        ds = Dataset(args.root)
        settings = SearchSettings.load(ds.optimizer_path, seed=args.seed, max_calls=args.max_calls)
        experiment = PipelineExperiment(
            ds,
            learn=args.learn,
            test=args.test,
            version=args.version,
            max_calls=settings.max_calls,
            seed=settings.seed,
            audit_finalist=args.audit_finalist,
        )
        return experiment.execute(args.name, plan_only=args.plan)
    if args.command == "optimize":
        dataset = Dataset(args.root)
        settings = SearchSettings.load(
            dataset.optimizer_path,
            generations=args.generations,
            population=args.population,
            repeats=args.repeats,
            seed=args.seed,
            max_calls=args.max_calls,
        )
        experiment = Experiment(
            dataset, args.target, settings, profile=args.profile, version=args.version
        )
        return experiment.execute(args.name, plan_only=args.plan)
    if args.action == "list":
        datasets = []
        for path in sorted(args.root.glob("*/dataset.toml")):
            dataset = Dataset(path.parent)
            datasets.append(
                {"path": str(path.parent), "kind": dataset.kind, "active": Registry(dataset).active}
            )
        return {"datasets": datasets}
    if args.action == "init":
        ds = create(args.root, kind=args.kind, config=args.config)
        return {"path": str(ds.root), "kind": ds.kind}
    ds = Dataset(args.root)
    registry = Registry(ds)
    if args.action == "status":
        return status(ds)
    if args.action == "versions":
        return registry.list()
    if args.action == "activate":
        return registry.activate(args.version)
    version = args.version or registry.active
    config, prompts = registry.load(version)
    if args.action == "show":
        meta = registry.metadata(version)
        return {
            "version": version,
            "active": registry.active,
            "snapshot_format": None if version == "base" else meta.get("snapshot_format", 1),
            "revision": revision(config, prompts),
            "settings": frozen_settings(config),
            **({"templates": prompts.source_templates} if args.templates else {}),
        }
    if args.action == "snapshot":
        compile_plan(config.pipeline).require_valid()
        if len(args.note) > 500:
            raise ValueError("Version notes cannot exceed 500 characters")
        metadata = {"source": "manual", "parent": version, "note": args.note.strip()}
        registry.publish(args.name, prompts, metadata, config=config)
        return {
            "version": args.name,
            "parent": version,
            "active": registry.active,
            "revision": revision(config, prompts),
        }
    select_profile(config, args.profile)
    if args.action == "check":
        compile_plan(config.pipeline).require_valid()
    counts = ds.check_splits()
    if args.action == "check":
        SearchSettings.load(ds.optimizer_path)
        jobs = {
            split: validate(config, ds.manifest(split), prompts=prompts)["jobs"]
            for split, size in counts.items()
            if size
        }
        return {"kind": ds.kind, "version": version, "rows": counts, "jobs": jobs}
    if not counts["train"]:
        raise ValueError("Add input rows to data/train.jsonl first")
    if args.workers:
        config.pipeline.workers = args.workers
    return run(
        config,
        ds.manifest("train"),
        named_path(ds.runs, args.name),
        resume=args.resume,
        limit=args.limit,
        progress=show_progress,
        prompts=prompts,
        prompt_version=version,
    )
