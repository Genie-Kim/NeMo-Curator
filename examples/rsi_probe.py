"""Compare three existing SFT workflows with scripted replies, offline.

This isolates the effect of node placement. No agent or VLM is run.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from vlm_curator.datasets import create
from vlm_curator.optimizer.registry import Registry
from vlm_curator.optimizer.search import improves
from vlm_curator.optimizer.trials import Meter, Rubric, TrialSet, for_target, snapshot
from vlm_curator.workflow import Workflow, resolve_workflow

CONFIG = Path(__file__).resolve().parents[1] / "configs/local.toml"


class Replay:
    def generate(self, request):
        if request.operation == "judge_solution":
            return dict(
                visual=True,
                logic=True,
                coverage=True,
                standalone=True,
                reason="mock",
                source_mention="",
                rubric=dict.fromkeys(Rubric.model_fields, 4),
            )
        assert request.operation in ("solve", "rewrite-1")
        image = request.images[0]
        wrong = "/persistent/" in image or (
            "/repairable/" in image and request.operation == "solve"
        )
        count = "3" if wrong else "2"
        return dict(
            answerable=True,
            evidence=[dict(image_index=1, fact=f"{count} objects")],
            explanation=f"Counted {count} objects.",
            answer=count,
        )


def samples(path, n, fault):
    with path.open("w", encoding="utf-8") as stream:
        for i in range(n):
            key = f"{path.stem}-{i}"
            scenario = fault if i % 3 == 0 else "correct"
            row = dict(
                sample_id=key,
                source_id=key,
                question="Count objects.",
                gold_answer="2",
                images=[f"https://example.invalid/{scenario}/{key}.png"],
            )
            print(json.dumps(row), file=stream)


def variant(base, placement):
    cfg = base.model_copy(deep=True)
    if placement == "off":
        return cfg
    graph = resolve_workflow(cfg.pipeline).model_dump()
    left = "solve" if placement == "before" else "check-solve"
    edge = next(e for e in graph["edges"] if e["source"] == left)
    graph["nodes"].append(
        dict(
            id="rewrite-1",
            op="rewrite",
            x=345 if left == "solve" else 575,
            y=0,
            prompt="Recount the objects in the picture.",
        )
    )
    graph["edges"].append(dict(source="rewrite-1", target=edge["target"]))
    edge["target"] = "rewrite-1"
    cfg.pipeline.workflow = Workflow.model_validate(graph)
    return cfg


def experiment(root, learn, test, no_transfer):
    ds = create(root / "sample", config=CONFIG)
    samples(ds.manifest("dev"), learn, "repairable")
    samples(ds.manifest("holdout"), test, "persistent" if no_transfer else "repairable")
    ds.check_splits()
    registry = Registry(ds)
    base, prompts = registry.load()
    meter = Meter(Replay(), 8 * learn + 5 * test)
    for split in ("dev", "holdout"):
        snapshot(ds.manifest(split), root / f"{split}.jsonl", "solve", split)

    def measure(split, placement):
        cfg = for_target(variant(base, placement), "solve", None)
        trial = TrialSet(cfg, prompts, root / f"{split}.jsonl", "solve", 1)
        before = meter.counts.copy()
        metrics = trial.measure(prompts, root / f"{split}-{placement}", meter)
        delta = meter.counts - before
        print(
            f"{split:8} {placement:6} {metrics['accepted']}/{metrics['total']} "
            f"rewrite={delta['rewrite-1']} calls={delta.total()}"
        )
        return metrics

    original = measure("dev", "off")
    late = measure("dev", "after")
    early = measure("dev", "before")
    assert original["accepted"] == late["accepted"] == learn - (learn + 2) // 3
    assert early["accepted"] == learn and improves(early, original)
    original_test = measure("holdout", "off")
    selected_test = measure("holdout", "before")
    if improves(selected_test, original_test):
        winner = variant(base, "before")
        registry.publish("trial", prompts, {"source": "offline"}, config=winner)
        restored, _ = registry.load("trial")
        assert restored.pipeline.workflow == winner.pipeline.workflow
    assert registry.active == "base"
    assert ("trial" in registry.list()["versions"]) == (not no_transfer)
    print(f"Temporary versions: {registry.list()}   Total calls: {meter.used}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learn", type=int, default=6)
    parser.add_argument("--test", type=int, default=3)
    parser.add_argument(
        "--no-transfer", action="store_true", help="Simulate an unchanged test score"
    )
    args = parser.parse_args()
    if min(args.learn, args.test) < 1:
        parser.error("--learn and --test must both be positive")
    print("Offline simulation with scripted responses. Temporary files only.")
    with TemporaryDirectory() as tmp:
        experiment(Path(tmp), args.learn, args.test, args.no_transfer)
