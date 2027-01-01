"""Pair aligned jobs from the same input, never aggregate disjoint runs."""

import json
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from .config import PipelineSettings
from .pipeline.store import encode
from .workflow import resolve_workflow


def _review_settings(run: dict) -> dict:
    config = run["config"]
    pipeline = config["pipeline"]
    overrides = pipeline.get("node_models", {})
    graph = resolve_workflow(PipelineSettings.model_validate(pipeline))
    # Ignore layout and generator prompts. Retain the order of checks and
    # whether a judge scored the final candidate or an earlier draft.
    paths = {
        task: [
            node.model_dump(exclude={"x", "y"}) if node.op == "review" else node.op for node in path
        ]
        for task, path in graph.paths().items()
    }
    # Generation budgets never change the instructions received by the judge.
    profiles = [
        {
            key: value
            for key, value in profile.items()
            if key not in {"reasoning_effort", "caption_effort"}
        }
        for profile in pipeline.get("profiles", [])
    ]
    return {
        "judge": config["judge"],
        "paths": paths,
        "rollouts": pipeline.get("rollouts", []),
        "node_models": {k: v for k, v in overrides.items() if k.startswith("judge_")},
        "profiles": profiles,
    }


@contextmanager
def _changes_file(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"File already exists: {path}")
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent) as tmp:
        yield tmp
        tmp.flush()
        # Only publish a complete comparison. Never overwrite a previous experiment.
        path.hardlink_to(tmp.name)


def compare(baseline: Path, variant: Path, changes: Path | None = None) -> dict:
    a, b = [json.loads((p / "run.json").read_text(encoding="utf-8")) for p in (baseline, variant)]
    if a["input_sha256"] != b["input_sha256"] or a["jobs"] != b["jobs"]:
        raise ValueError("Different datasets or enabled tasks. Use the same manifest and limit.")
    keys = a["templates"].keys() | b["templates"].keys()
    modes = {run["config"]["pipeline"].get("conditioning", "blind") for run in (a, b)}
    altered = sorted(k for k in keys if a["templates"].get(k) != b["templates"].get(k))
    judge_changed = any(
        k.startswith("judge_") or k == "profile" for k in altered
    ) or _review_settings(a) != _review_settings(b)
    groups = defaultdict(Counter)
    with ExitStack() as stack:
        left, right = [
            stack.enter_context((p / "audit.jsonl").open(encoding="utf-8"))
            for p in (baseline, variant)
        ]
        out = stack.enter_context(_changes_file(changes)) if changes else None
        observed = Counter()
        for before, after in zip(left, right, strict=True):
            old, new = json.loads(before), json.loads(after)
            # Conditioned captions incorporate the annotations into their identity.
            # Across modes pair only the exact same source row and ordered images.
            same_caption = (
                len(modes) == 2
                and old["kind"] == new["kind"] != "sft"
                and (old.get("profile") or {}).get("name") == (new.get("profile") or {}).get("name")
                and old["sample"]["sample_id"] == new["sample"]["sample_id"]
                and old["image_ids"] == new["image_ids"]
            )
            if old["job_key"] != new["job_key"] and not same_caption:
                raise ValueError("Job order or input rows differ. Check caption order and scope.")
            group = groups[old["kind"]]
            observed[old["kind"]] += 1
            if {old["status"], new["status"]} & {"pending", "failed"}:
                group["incomplete"] += 1
                continue
            group["paired"] += 1
            for name, item in (("baseline", old), ("variant", new)):
                group[name + "_accepted"] += int(item["status"] == "accepted")
                group[name + "_attempts"] += len(item["attempts"])
                group[name + "_first_pass"] += int(
                    item["status"] == "accepted" and len(item["attempts"]) == 1
                )
            if old["status"] != new["status"]:
                group["gained" if new["status"] == "accepted" else "lost"] += 1
            if out and old["attempts"] != new["attempts"]:
                out.write(encode({"baseline": old, "variant": new}) + "\n")
        if observed != a["jobs"]:
            raise ValueError("Incomplete audit logs. Re-export with --resume first.")
    return {
        "changed_prompts": altered,
        "config_changed": a["config"] != b["config"],
        "judge_changed": judge_changed,
        "by_kind": groups,
    }
