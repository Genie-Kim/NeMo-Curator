"""Measure source disclosures with independent annotations, not the filter's own verdict."""

import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from .models import Job
from .pipeline.export import training_row
from .pipeline.manifest import digest
from .pipeline.store import encode


def _collect(directory: Path) -> dict:
    """Require a complete run and align each selected target with the actual training file."""
    meta = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    jobs = Counter()
    rows = {}
    with ExitStack() as stack:

        def stream(name):
            handle = stack.enter_context((directory / f"{name}.jsonl").open(encoding="utf-8"))
            return (json.loads(line) for line in handle if line.strip())

        training = {kind: stream(kind) for kind in ("sft", "pretrain")}
        for entry in stream("audit"):
            if entry["status"] not in ("accepted", "rejected") or not entry["attempts"]:
                raise ValueError("Finish failed and pending jobs before measuring leakage.")
            job = Job.model_validate(entry)
            jobs[job.kind] += 1
            group = "sft" if job.kind == "sft" else "pretrain"
            for i, attempt in enumerate(entry["attempts"], 1):
                if "candidate" not in attempt or attempt["attempt"] != i:
                    raise ValueError("Missing or misordered candidate in audit log.")
                selected = entry["status"] == "accepted" and i == len(entry["attempts"])
                rendered = training_row(job, attempt["candidate"])
                if selected:
                    expected = {"job_key": entry["job_key"], **rendered}
                    if expected != next(training[group], None):
                        raise ValueError("Audit and training data disagree.")
                text = rendered["messages"][-1]["content"] if group == "sft" else rendered["text"]
                rid = digest([entry["job_key"], i, text])[:24]
                if rid in rows:
                    raise ValueError("Duplicate candidate in audit log.")
                rows[rid] = {
                    "kind": job.kind,
                    "text": text,
                    "question": job.sample.question if group == "sft" else None,
                    "first": i == 1,
                    "selected": selected,
                    "flagged": attempt.get("rejection") == "reference_leak",
                }
        if jobs != meta["jobs"] or any(next(it, None) is not None for it in training.values()):
            raise ValueError("Incomplete audit or unexpected training rows.")
    return rows


def worksheet(directory: Path, output: Path) -> dict:
    """Blind the reviewer to job order, acceptance, supplied answers and internal evidence."""
    rows = _collect(directory)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        for rid, data in sorted(rows.items()):
            if not data["text"].strip():
                continue
            public = {field: data[field] for field in ("kind", "question", "text")}
            stream.write(encode({"id": rid, **public, "leak_quote": None}) + "\n")
    return {"texts_to_review": sum(bool(r["text"].strip()) for r in rows.values())}


def _labels(path: Path, rows: dict) -> dict:
    labels = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            label = json.loads(line)
            if not isinstance(label, dict) or not isinstance(label.get("id"), str):
                raise ValueError(f"{path}:{number} missing id")
            rid = label["id"]
            if rid not in rows or rid in labels or not rows[rid]["text"].strip():
                raise ValueError(f"{path}:{number} unknown or duplicate id")
            quote = label.get("leak_quote")
            text = rows[rid]["text"]
            if label.get("text", text) != text:
                raise ValueError(f"{path}:{number} candidate text was changed")
            if not isinstance(quote, str) or (quote and (not quote.strip() or quote not in text)):
                raise ValueError(f"{path}:{number} expected a verbatim leak_quote or empty string")
            labels[rid] = bool(quote)
    if len(labels) != sum(bool(item["text"].strip()) for item in rows.values()):
        raise ValueError("Every nonempty candidate needs an independent label.")
    return labels


def measure(directory: Path, path: Path) -> dict:
    """Keep first generations, retries and final acceptance denominators separate."""
    rows = _collect(directory)
    labels = _labels(path, rows)
    counts = defaultdict(Counter)
    for rid, data in rows.items():
        groups = ["all", data["kind"]]
        if data["kind"] != "sft":
            groups.append("captions")
        for group in groups:
            counter = counts[group]
            if data["first"]:
                counter["jobs"] += 1
            if not data["text"].strip():
                counter["empty"] += 1
                continue
            phases = ["generated", "first" if data["first"] else "retry"]
            if data["selected"]:
                phases.append("accepted")
                counter["first_pass" if data["first"] else "recovered"] += 1
            for phase in phases:
                counter[phase] += 1
                counter[phase + "_leaks"] += labels[rid]
            counter["filter_flags"] += data["flagged"]
            counter["confirmed_flags"] += data["flagged"] and labels[rid]

    def summarize(c):
        def rate(phase):
            n, leaked = c[phase], c[phase + "_leaks"]
            return {"leaks": leaked, "n": n, "rate": leaked / n if n else None}

        return {
            "jobs": c["jobs"],
            "empty": c["empty"],
            "first_pass": c["first_pass"],
            "recovered": c["recovered"],
            **{phase: rate(phase) for phase in ("first", "retry", "generated", "accepted")},
            "filter_flags": c["filter_flags"],
            "confirmed_flags": c["confirmed_flags"],
        }

    return {name: summarize(counter) for name, counter in counts.items()}
