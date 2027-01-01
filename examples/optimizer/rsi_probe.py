"""Run the production pipeline optimizer offline with scripted decisions and VLM replies."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from vlm_curator.datasets import create
from vlm_curator.optimizer import PipelineExperiment, Registry
from vlm_curator.optimizer.pipeline_edits import AFTER, BEFORE, placement
from vlm_curator.optimizer.trials import Rubric

CONFIG = Path(__file__).resolve().parents[2] / "configs/local.toml"


class Replay:
    def __init__(self):
        self.edits = iter((AFTER, BEFORE))

    def generate(self, request):
        if request.operation == "rsi_propose":
            return dict(action=next(self.edits), reason="Recount the objects.", instruction="")
        if request.operation == "rsi_reflect":
            return dict(prefer=BEFORE, reason="Reach the drafts rejected by the local check.")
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


def experiment(root, learn, test, no_transfer):
    ds = create(root / "sample", config=CONFIG)
    samples(ds.manifest("dev"), learn, "repairable")
    samples(ds.manifest("holdout"), test, "persistent" if no_transfer else "repairable")
    # Size the offline budget from the same plan the CLI and editor display.
    options = dict(learn=learn, test=test)
    plan = PipelineExperiment(ds, **options).execute(plan_only=True)
    run = PipelineExperiment(ds, **options, max_calls=plan["full_search_max_calls"])
    result = run.execute("trial", backend=Replay())

    def show(split, trial):
        print(
            f"{split:8} {trial['placement']:12} {trial['accepted']}/{trial['total']} "
            f"rewrite={trial['applied']} calls={trial['calls']}"
        )

    for trial in result["trials"]:
        show("dev", trial)
    show("holdout", result["baseline_test"])
    show("holdout", result["test"])
    registry = Registry(ds)
    assert registry.active == "base"
    assert result["outcome"] == ("no_holdout_gain" if no_transfer else "validated")
    if result["version"]:
        restored, _ = registry.load(result["version"])
        assert placement(restored, "solve") == BEFORE
    print(f"Temporary versions: {registry.list()}   Total calls: {result['calls_used']}")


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
