"""Summarize artifacts without reading private rows or contacting a provider."""

import json
from pathlib import Path

from ..recipes.versions import Registry
from .workspace import Dataset


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def status(ds: Dataset) -> dict:
    runs = {}
    for path in sorted(ds.runs.glob("*/run.json")):
        info = _read(path)
        summary = _read(path.parent / "summary.json")
        runs[path.parent.name] = {
            "version": info.get("prompt_version"),
            "prompt_sha256": info.get("prompt_sha256"),
            "counts": summary.get("counts"),
            **({"curation": summary["curation"]} if "curation" in summary else {}),
        }

    experiments = {}
    for path in sorted(ds.experiments.glob("*/plan.json")):
        info = _read(path)
        report = _read(path.parent / "result.json")
        experiments[path.parent.name] = {
            "target": info["target"],
            "profile": info["profile"],
            "outcome": report.get("outcome", "unfinished"),
            "calls_used": _read(path.parent / "calls.json").get("used"),
            "version": report.get("version"),
        }
    return {"kind": ds.kind, **Registry(ds).list(), "runs": runs, "experiments": experiments}
