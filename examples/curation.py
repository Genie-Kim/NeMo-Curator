"""Run a sharded input → curation → fake VLM → curation smoke test without model access."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from vlm_curator.curation.settings import Curation
from vlm_curator.datasets import create
from vlm_curator.datasets.scaffold import pipeline_toml
from vlm_curator.pipeline.runner import run
from vlm_curator.recipes.versions import Registry


class Fixture:
    """URL ordinals identify fixtures. Never downloads images or contacts a provider."""

    def generate(self, request):
        if request.role == "judge":
            return dict(
                visual=True,
                logic=True,
                coverage=True,
                standalone=True,
                source_mention="",
                reason="OK",
            )
        token = int(request.images[0].rsplit("/", 1)[1])
        if token % 10 == 4:
            token -= 1
        return {
            "answerable": True,
            "explanation": "Two." if token % 10 == 2 else f"Card {token} shows two circles.",
            "answer": "2",
            "evidence": [{"image_index": 1, "fact": "Two circles"}],
        }


def check(root: Path, engine: str, groups: int) -> dict:
    dataset = create(root)
    config = dataset.config()
    config.pipeline.curation = Curation(
        engine=engine,
        batch_size=512,
        min_input_chars=8,
        min_output_chars=15,
        dedup_input="whitespace",
        dedup_output="text",
        shard_rows=1000,
    )
    dataset.config_path.write_text(pipeline_toml(config), encoding="utf-8")
    directory = dataset.data / "train"
    directory.mkdir()
    # Put duplicates in a different shard, usually also a different batch.
    for index in range(10):
        with (directory / f"part-{index}.jsonl").open("w", encoding="utf-8") as stream:
            for group in range(groups):
                token = group * 10 + (0 if index == 9 else index)
                question = "How many circles?" if index != 9 else "How   many circles?"
                row = {
                    "sample_id": f"{group}-{index}",
                    "images": [f"https://fixture.invalid/{token}"],
                    "question": "Count?" if index == 1 else question,
                    "gold_answer": "2",
                }
                stream.write(json.dumps(row) + "\n")
    assert dataset.check_splits()["train"] == 10 * groups
    config, prompts = Registry(dataset).load("base")
    summary = run(
        config, dataset.manifest("train"), dataset.runs / "test", prompts=prompts, backend=Fixture()
    )
    expected = {
        "input_filtered": groups,
        "input_duplicates": groups,
        "output_filtered": groups,
        "output_duplicates": groups,
        "exported": 6 * groups,
        "shards": (6 * groups + 999) // 1000,
    }
    assert summary["curation"] == expected, summary["curation"]
    assert summary["usage"]["totals"]["calls"] == 16 * groups
    return {
        "engine": engine,
        "rows": summary["rows"],
        "accepted": summary["counts"]["accepted"],
        "mock_model_calls": 16 * groups,
        **summary["curation"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["local", "nemo"], default="local")
    parser.add_argument("--groups", type=int, default=100, help="ten input rows per group")
    args = parser.parse_args()
    if args.groups < 1:
        parser.error("--groups must be positive")
    with TemporaryDirectory() as temp:
        print(json.dumps(check(Path(temp) / "fixture", args.engine, args.groups), indent=2))
