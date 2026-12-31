"""Select the pilot's rejected and language-mismatched tasks and combine approved repairs."""

import argparse
import json
from pathlib import Path

from vlm_curator.leakage import measure

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "results"
# These English questions received correct but Korean-language explanations in the pilot.
REVIEW = {"t-departures", "t-label"}


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def selected(row):
    return row["status"] == "rejected" or (
        row["kind"] == "sft" and row["sample"]["sample_id"] in REVIEW
    )


def prepare():
    tasks = []
    for row in read(BASE / "audit.jsonl"):
        if not selected(row):
            continue
        s = row["sample"]
        fields = ["sample_id", "images", "split"]
        if row["kind"] == "sft":
            fields.extend(["question", "gold_answer", "hints", "answer_aliases", "requires_both"])
        elif row["kind"] == "comparative":
            fields.append("caption_conditions")
        else:
            raise ValueError("Expected a QA or comparison task")
        tasks.append({key: s[key] for key in fields} | {"compare": row["kind"] == "comparative"})
    write(ROOT / "quality.jsonl", tasks)


def combine():
    # Only release verified targets. Keep rejected drafts in the audit directories.
    for directory in (BASE, ROOT / "quality-results"):
        stats = measure(directory, directory / "labels.jsonl")
        if stats["all"]["accepted"]["leaks"]:
            raise ValueError(f"Source disclosure in accepted data from {directory}")
    dest = ROOT / "training"
    dest.mkdir(exist_ok=True)
    audit = read(BASE / "audit.jsonl")
    provenance = []
    for name in ("sft.jsonl", "pretrain.jsonl"):
        rows = []
        original = {row["job_key"]: row for row in read(BASE / name)}
        updates = {row["job_key"]: row for row in read(ROOT / "quality-results" / name)}
        for job in audit:
            if (job["kind"] == "sft") != (name == "sft.jsonl"):
                continue
            key = job["job_key"]
            revise = selected(job)
            item = updates.pop(key, None) if revise else original.get(key)
            if not item:
                raise ValueError(f"Missing approved result for {key}")
            rows.append(item)
            provenance.append(
                {
                    "job_key": key,
                    "sample_id": item["sample_id"],
                    "source": "quality-results" if revise else "results",
                }
            )
        if updates:
            raise ValueError("Unexpected tasks in the quality run")
        write(dest / name, rows)
    write(dest / "provenance.jsonl", provenance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "combine"])
    if parser.parse_args().action == "prepare":
        prepare()
    else:
        combine()
