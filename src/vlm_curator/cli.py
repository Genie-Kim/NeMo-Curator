"""Command-line interface for generation and prompt experiments."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from . import monitor
from .backend import BackendError
from .compare import compare
from .config import Config
from .datasets import cli as dataset_cli
from .leakage import measure, worksheet
from .pipeline.runner import run, show_progress, validate
from .recipe import Prompts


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
    prompts.add_argument("--blind-retry", action="store_true", help="include fresh retry prompts")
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
            prompts = Prompts(
                conditioning=args.conditioning, blind_retry=args.blind_retry, profiled=args.profiles
            )
            prompts.save(args.output)
            return 0
        if args.command in ("dataset", "optimize"):
            result = dataset_cli.dispatch(args)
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
            dataset_cli.select_profile(config, args.profile)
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
        return 1 if result.get("counts", {}).get("failed") else 0
    except (OSError, ValueError, sqlite3.Error, BackendError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        if args.command == "optimize":
            print(
                "Search interrupted. Start a new experiment with a different --name.",
                file=sys.stderr,
            )
        else:
            print("Interrupted. Use --resume to continue this run.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
