"""Prepare an offline, blind SFT evaluation workspace from the public image fixtures."""

import argparse
import json
import shutil
from pathlib import Path

from vlm_curator.datasets import Dataset, create
from vlm_curator.datasets.scaffold import pipeline_toml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "examples/natural"
# Two diagrams, two documents and two image pairs for search, one of each for testing.
SPLITS = {
    "dev": ("d-stacks", "d-routes", "t-chart", "t-parking", "x-seats", "x-bakery"),
    "holdout": ("d-speed", "t-receipt", "x-clocks"),
}
# Reserve different images when testing the second optimizer.
FRESH_TEST = ("d-frame", "t-departures", "p-support")
# Translate English questions while keeping the original images and numeric targets.
SEATS_KO = (
    "첫 번째 그림에서 흰색이었다가 두 번째 그림에서 청록색으로 바뀐 칸은 몇 번인가요? "
    "해당 번호를 나열하고 비교 과정을 설명한 뒤 마지막 줄에는 칸의 개수만 숫자로 써 주세요."
)


DEPARTURES_KO = (
    "평일 08시 40분에 중앙역에 도착했습니다. 다음 셔틀을 타고 6번 부두에 도착할 때까지 "
    "기다리는 시간을 포함해 총 몇 분이 걸리나요? 이용할 셔틀의 편명과 시간 계산 과정을 "
    "설명하고 마지막 줄에는 숫자만 써 주세요."
)


def build(root: Path, *, fresh_test: bool = False) -> Dataset:
    rows = (SOURCE / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    samples = {s["sample_id"]: s for s in map(json.loads, rows)}
    ds = create(root, kind="sft", config=ROOT / "configs/codex-luna.toml")
    # The entire workspace is reproducible and local, including any trial versions.
    (ds.root / ".gitignore").write_text("*\n", encoding="utf-8")
    config = ds.config()
    config.pipeline.workers = 4
    config.teacher.effort = config.judge.effort = "low"
    ds.config_path.write_text(pipeline_toml(config), encoding="utf-8")
    splits = {**SPLITS, "holdout": FRESH_TEST} if fresh_test else SPLITS
    for split, keys in splits.items():
        with ds.manifest(split).open("w", encoding="utf-8") as stream:
            for key in keys:
                source = samples[key]
                row = {k: source[k] for k in ("sample_id", "images", "question", "gold_answer")}
                row.update(
                    split=split, source_id=key, requires_both=source.get("requires_both", False)
                )
                if key == "x-seats":
                    row["question"] = SEATS_KO
                elif key == "t-departures":
                    row["question"] = DEPARTURES_KO
                for ref in row["images"]:
                    shutil.copyfile(SOURCE / ref, ds.data / ref)
                print(json.dumps(row, ensure_ascii=False), file=stream)
    return ds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument(
        "--fresh-test",
        action="store_true",
        help="Keep the six dev rows and use three new test rows",
    )
    args = parser.parse_args()
    root = args.root or ROOT / "datasets" / ("rsi-free" if args.fresh_test else "rsi-sft")
    if root.exists():
        parser.error(f"Workspace already exists, choose another --root: {root}")
    dataset = build(root, fresh_test=args.fresh_test)
    print(dataset.root, dataset.check_splits())
