"""Create isolated, editable workspaces from the repository's public image fixtures."""

import argparse
import json
import shutil
from pathlib import Path

from vlm_curator.datasets import create

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples/natural"
# Each tuple contains the training, development and held-out sample IDs, in order.
DATASETS = {
    "diagram-sft": ("sft", ("d-frame", "d-stacks", "d-lever")),
    "image-caption": ("caption", ("p-support", "p-cat", "p-coffee")),
    "document-sft": ("sft", ("x-bakery", "t-chart", "t-receipt")),
    "document-caption": ("caption", ("x-bakery", "t-chart", "t-receipt")),
}


def build(root: Path) -> None:
    rows = (EXAMPLES / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    samples = {sample["sample_id"]: sample for sample in map(json.loads, rows)}
    for name, (kind, ids) in DATASETS.items():
        directory = root / name
        if directory.exists():
            print(f"Keeping existing workspace: {directory}")
            continue
        ds = create(directory, kind=kind, config=ROOT / "configs/conditioned-luna.toml")
        for split, sample_id in zip(("train", "dev", "holdout"), ids, strict=True):
            sample = samples[sample_id].copy()
            if kind == "sft":
                sample.pop("caption_conditions")
            if kind == "caption":
                for key in ("question", "gold_answer", "hints", "answer_aliases"):
                    sample.pop(key, None)
            for ref in sample["images"]:
                shutil.copyfile(EXAMPLES / ref, ds.data / ref)
            sample["split"] = split
            ds.manifest(split).write_text(
                json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        print(f"{directory} ({kind}) {ds.check_splits()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "datasets")
    build(parser.parse_args().root)
