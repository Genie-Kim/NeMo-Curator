"""Command-line interface for generation and prompt experiments."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from . import debug_cli, monitor
from .backend import BackendError
from .compare import compare
from .config import Config
from .datasets import cli as dataset_cli
from .datasets.planning import plan_dataset
from .datasets.workspace import select_profile
from .leakage import measure, worksheet
from .pipeline.runner import run, show_progress, validate
from .pipeline.usage import usage_report
from .recipe import Prompts
from .workflow.registry import catalog


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="vlm-curator")
    commands = cli.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("validate", "check the input without inference"),
        ("run", "generate training data"),
    ]:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--input", required=True, type=Path)
        sub.add_argument("--config", default=Path("configs/local.toml"), type=Path)
        sub.add_argument("--limit", type=positive, help="first N nonblank rows")
        sub.add_argument("--prompt-dir", type=Path, help="override the selected prompt set")
        sub.add_argument("--profile", help="use one named output profile from the config")
        if name == "run":
            sub.add_argument("--output", type=Path, required=True)
            sub.add_argument("--workers", type=positive, help="concurrent jobs (default 10)")
            sub.add_argument(
                "--resume", action="store_true", help="process pending and failed jobs only"
            )
    prompts = commands.add_parser("prompts", help="copy built-in templates into a new directory")
    prompts.add_argument("--conditioning", choices=["blind", "reference"], default="blind")
    prompts.add_argument(
        "--profiles", action="store_true", help="include language and length controls"
    )
    prompts.add_argument("--output", required=True, type=Path)
    audit = commands.add_parser("leakage", help="blind external review of all candidate texts")
    audit.add_argument("run", type=Path)
    action = audit.add_mutually_exclusive_group(required=True)
    action.add_argument("--worksheet", type=Path, help="write an unlabeled review JSONL file")
    action.add_argument("--labels", type=Path, help="score a fully annotated worksheet")
    diff = commands.add_parser("compare", help="pair two runs on the same input")
    diff.add_argument("baseline", type=Path)
    diff.add_argument("variant", type=Path)
    diff.add_argument(
        "--changes", type=Path, help="write changed attempts side by side to a new JSONL file"
    )
    dedup = commands.add_parser(
        "nemo-dedup", help="prepare new JSONL input shards with NVIDIA GPU exact deduplication"
    )
    dedup.add_argument("root", type=Path, metavar="DATASET")
    dedup.add_argument(
        "--output", required=True, type=Path, help="new directory for deduplicated inputs"
    )
    dedup.add_argument("--version", help="dataset version used to identify tasks (default: active)")
    dedup.add_argument("--gpus", type=positive, default=1)
    dedup.add_argument("--shard-rows", type=positive, default=100000)
    commands.add_parser("nodes", help="list registered node contracts and scoring rubrics")
    plan = commands.add_parser(
        "plan", help="compile a dataset recipe and estimate model calls offline"
    )
    plan.add_argument("root", type=Path)
    plan.add_argument("--version", help="default: active version")
    plan.add_argument("--profile", help="restrict the plan to one profile")
    plan.add_argument("--limit", type=positive, help="plan the first N nonblank rows")
    plan.add_argument(
        "--recipe-only", action="store_true", help="skip reading data and image files"
    )
    usage = commands.add_parser(
        "usage", help="show measured model calls, latency, tokens and costs"
    )
    usage.add_argument("run", type=Path)
    usage.add_argument("--sample", help="show history for a single sample ID")
    debug_cli.register(commands)
    monitor.register(commands, positive)
    dataset_cli.register(commands, positive)
    return cli


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "monitor":
            monitor.serve(args)
            return 0
        if args.command == "prompts":
            prompts = Prompts(conditioning=args.conditioning, profiled=args.profiles)
            prompts.save(args.output)
            return 0
        if args.command in ("dataset", "optimize", "rsi"):
            result = dataset_cli.dispatch(args)
        elif args.command == "debug":
            result = debug_cli.dispatch(args)
        elif args.command == "nemo-dedup":
            from .curation.gpu import identify_duplicates
            from .datasets import Dataset

            result = identify_duplicates(
                Dataset(args.root),
                args.output,
                version=args.version,
                gpus=args.gpus,
                shard_rows=args.shard_rows,
            )
        elif args.command == "nodes":
            result = catalog()
        elif args.command == "plan":
            result = plan_dataset(
                args.root,
                version=args.version,
                profile=args.profile,
                limit=args.limit,
                recipe_only=args.recipe_only,
            )
        elif args.command == "usage":
            result = usage_report(args.run, sample=args.sample)
        elif args.command == "compare":
            result = compare(args.baseline, args.variant, args.changes)
        elif args.command == "leakage":
            result = (
                worksheet(args.run, args.worksheet)
                if args.worksheet
                else measure(args.run, args.labels)
            )
        else:
            config = Config.load(args.config)
            select_profile(config, args.profile)
            if args.prompt_dir:
                config.pipeline.prompt_dir = args.prompt_dir.resolve()
            if args.command == "validate":
                result = validate(config, args.input, limit=args.limit)
            else:
                if args.workers:
                    config.pipeline.workers = args.workers
                result = run(
                    config,
                    args.input,
                    args.output,
                    resume=args.resume,
                    limit=args.limit,
                    progress=show_progress,
                )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        failed = result.get("counts", {}).get("failed") or result.get("status") == "failed"
        return 1 if failed else 0
    except (OSError, ValueError, sqlite3.Error, BackendError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        if args.command in ("optimize", "rsi"):
            print(
                "Search interrupted. Start a new experiment with a different --name.",
                file=sys.stderr,
            )
        else:
            print("Interrupted. Use --resume to continue this run.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
