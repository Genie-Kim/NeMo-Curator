"""Debug a single sample without starting the monitoring service."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import get_args

from pydantic import ValidationError

from .datasets import Dataset
from .models import Sample
from .pipeline import debug_disk
from .pipeline.debug import Mode
from .pipeline.debug_cache import NodeInput, RecipePath, checkpoint
from .pipeline.debug_session import DebugSession, variant, verified_images
from .pipeline.inputs import rows
from .pipeline.lease import exclusive
from .pipeline.manifest import digest, job_for_sample
from .pipeline.media import identify
from .pipeline.reader import saved_job, snapshot
from .recipes.versions import Registry, named_path
from .workflow.registry import node_spec


def register(commands) -> None:
    sub = commands.add_parser("debug", help="test one sample or node without exporting data")
    sub.add_argument("root", type=Path, metavar="DATASET")
    sub.add_argument("--sample", required=True, metavar="SAMPLE_ID")
    sub.add_argument("--run", help="use this saved run's sample and baseline instead of train")
    sub.add_argument("--version", help="recipe version to test (default: active)")
    sub.add_argument("--profile", help="use a named output profile")
    sub.add_argument("--mode", choices=get_args(Mode), default="all")
    sub.add_argument("--node", help="node ID to compare, required except in all mode")
    sub.add_argument(
        "--pin",
        action="store_true",
        help="reuse and retain the previous input and comparison in node/from mode",
    )


def _train(ds: Dataset, sample_id: str) -> Sample:
    stream = rows(ds.manifest("train"))
    for line in stream:
        if not line.strip():
            continue
        sample = Sample.model_validate_json(line)
        if sample.sample_id == sample_id:
            return sample
    raise ValueError("Sample ID not found in train.jsonl")


def _execute(args: argparse.Namespace, ds: Dataset, cache: Path) -> dict:
    registry = Registry(ds)
    version = args.version or registry.active
    config, prompts = registry.load(version)
    if args.run is None:
        sample = _train(ds, args.sample)
        ids = [identify(ds.data, ref)[0] for ref in sample.images]
        original = job_for_sample(sample, ids, config.pipeline)
        # Bind even hidden references that the current blind recipe discards.
        origin = sample.model_dump(mode="json")
        result, meta = None, {}
    else:
        with snapshot(named_path(ds.runs, args.run), timeout=5) as db:
            original, result, meta = saved_job(db, args.sample)
        origin = [args.run, result, meta.get("recipe_sha256")]
    verified_images(ds.data, config, original, args.sample)
    profile = args.profile
    if (
        args.run
        and profile is None
        and original.profile
        and original.profile in config.pipeline.profiles
    ):
        # A run may have explicitly selected a different profile than the hash assignment.
        profile = original.profile.name
    job = variant(original, config, profile)
    path = RecipePath.for_job(job, config.model_dump(mode="json"), prompts.templates)
    node = args.node or next(
        n.id for n in reversed(path.nodes) if node_spec(n.id).role == "teacher"
    )
    if node not in path.signatures:
        raise ValueError("Choose a node in the sample's path: " + ", ".join(path.signatures))

    key = digest([str(ds.root), origin, job.model_dump(mode="json")])
    baseline = debug_disk.read(cache, key, job)
    source = "cache" if baseline else None
    value = NodeInput.resolve(path, node, baseline)
    if result and (not baseline or value.issue and not value.candidate):
        baseline = checkpoint(key, original, result, meta)
        source = "checkpoint" if baseline else None
        value = NodeInput.resolve(path, node, baseline)
    if args.pin and value.candidate and (source != "checkpoint" or original.profile == job.profile):
        # Explicit pinning may reuse a previous upstream prompt or model's output.
        # The job digest still binds the source, task, images, profile and references.
        value = replace(value, issue="")
    session = DebugSession(ds.data, config, prompts, job, key, path, value)
    response, trace = session.run(session.plan(args.mode), Event(), lambda *_: None)
    if trace:
        # Match the monitor's pin behavior. A newly inserted node has an input
        # but no previous output. Its first successful run establishes "before".
        if args.pin and baseline and value.before:
            if source == "checkpoint":
                debug_disk.write(cache, baseline, job)
        else:
            debug_disk.write(cache, trace, job)
    for step in response["steps"]:
        step.pop("prompt", None)
    return {
        "sample_id": args.sample,
        "run": args.run,
        "version": version,
        "profile": job.profile.name if job.profile else None,
        "node": node,
        "pinned": args.pin,
        "source": source,
        "before": value.before,
        **response,
    }


def dispatch(args: argparse.Namespace) -> dict:
    if args.mode != "all" and not args.node:
        raise ValueError("--node is required for node, from and to modes")
    if args.pin and args.mode not in ("node", "from"):
        raise ValueError("--pin requires --mode node or --mode from")
    ds = Dataset(args.root)
    directory = named_path(ds.root, "runs") / ".debug"
    if directory.is_symlink():
        raise ValueError("Invalid debug cache directory")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        with exclusive(directory / ".lock"):
            return _execute(args, ds, named_path(directory, "latest.json"))
    except BlockingIOError:
        raise ValueError("Another debug command is running for this dataset") from None
    except (ValidationError, json.JSONDecodeError):
        raise ValueError("Invalid recipe, sample or checkpoint data") from None
