"""Workspace creation, independent configuration and cross-split isolation."""

import json
import shutil
import tomllib
from pathlib import Path

import pytest
from PIL import Image

from vlm_curator.config import Config
from vlm_curator.datasets import Dataset, create
from vlm_curator.pipeline.runner import validate
from vlm_curator.recipe import Prompts


def _write(path: Path, *rows: dict) -> None:
    path.write_text("\n" + "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8-sig")


def _sample(name: str, *images: str, **options) -> dict:
    return {"sample_id": name, "images": list(images), **options}


def test_create_default_workspace_and_run_preflight(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("datasets/도형 연습")
    ds = create(root)
    assert ds.root == root.resolve()
    assert ds.kind == "sft"
    assert ds.config_path == ds.root / "pipeline.toml"
    assert ds.optimizer_path == ds.root / "optimizer.toml"
    assert ds.prompts == ds.root / "prompts/base"
    assert ds.runs == ds.root / "runs" and ds.runs.is_dir()
    assert ds.experiments == ds.root / "experiments" and ds.experiments.is_dir()
    assert (ds.root / "prompts/versions").is_dir()
    assert (ds.root / "README.md").read_text(encoding="utf-8")
    ignore = (ds.root / ".gitignore").read_text().splitlines()
    assert {"/data/", "/runs/", "/experiments/", ".env"} <= set(ignore)
    assert tomllib.loads(ds.optimizer_path.read_text()) == {
        "generations": 2,
        "population": 3,
        "max_calls": 300,
        "seed": 42,
    }
    assert ds.check_splits() == {"train": 0, "dev": 0, "holdout": 0}
    for split in ("train", "dev", "holdout"):
        assert ds.manifest(split) == ds.root / f"data/{split}.jsonl"
        assert not ds.manifest(split).read_bytes()

    config = ds.config()
    assert config.pipeline.backend == "openai"
    assert config.pipeline.workers == 10 and config.pipeline.conditioning == "reference"
    assert config.pipeline.image_root == ds.root / "data"
    assert config.pipeline.prompt_dir == ds.prompts
    assert Config.load(ds.config_path) == config
    assert "질문과 같은 언어" in Prompts.from_settings(config.pipeline).templates["solve"]
    assert (ds.prompts / "profile.txt").is_file()
    assert (
        Prompts(ds.prompts, conditioning="reference", profiled=True).templates
        == Prompts(conditioning="reference", profiled=True).templates
    )

    Image.new("RGB", (12, 12), "red").save(ds.data / "images/red.png")
    row = _sample(
        "a",
        "images/red.png",
        question="색은?",
        gold_answer="빨간색",
        caption_conditions=[{"fact": "빨간 이미지다."}],
    )
    _write(ds.manifest("dev"), row)
    assert ds.check_splits() == {"train": 0, "dev": 1, "holdout": 0}
    assert validate(config, ds.manifest("dev"))["jobs"] == {"sft": 1}


@pytest.mark.parametrize(
    ("kind", "sft", "captions"),
    [("sft", True, []), ("caption", False, ["short"])],
)
def test_snapshot_preserves_custom_prompts_profiles_and_backend(tmp_path, kind, sft, captions):
    custom = tmp_path / "custom"
    prompts = Prompts(conditioning="reference", profiled=True)
    prompts.templates["solve"] += "\n추가 설명을 작성한다."
    prompts.set_guidance({"solve": {"korean": "단위를 밝혀 주세요."}})
    prompts.save(custom)
    config = tmp_path / "source.toml"
    config.write_text(
        """
[pipeline]
backend = "codex"
conditioning = "reference"
workers = 7
captions = ["short"]
sft = false
image_root = "private-source"
prompt_dir = "custom"

[[pipeline.profiles]]
name = "korean"
language = "ko"
sft_length = {min_chars = 50, max_chars = 100}
term_map = {'처리량 (초당)' = 'Throughput', '너비 "가로"' = 'Width'}

[teacher]
model = "teacher"

[judge]
model = "judge"
effort = "high"
""",
        encoding="utf-8",
    )
    original = Config.load(config)
    ds = create(tmp_path / kind, kind=kind, config=config)
    assert Config.load(config) == original
    shutil.rmtree(custom)
    moved = Dataset(ds.root.rename(tmp_path / "새 위치"))
    assert moved.kind == kind
    copied = Config.load(moved.config_path)
    assert copied == moved.config()
    assert copied.teacher == original.teacher and copied.judge == original.judge
    assert copied.pipeline.profiles == original.pipeline.profiles
    assert copied.pipeline.sft == sft and copied.pipeline.captions == captions
    assert copied.pipeline.workers == 7
    assert copied.pipeline.image_root == moved.data
    assert copied.pipeline.prompt_dir == moved.prompts
    assert Prompts.from_settings(copied.pipeline).templates == prompts.templates
    assert (moved.prompts / "guidance.json").is_file()
    assert not (moved.prompts / "guidance.txt").exists()


def test_scope_sft_only_source_to_caption_and_pin_workspace_paths(tmp_path):
    source = create(tmp_path / "one", kind="sft")
    ds = create(tmp_path / "two", kind="caption", config=source.config_path)
    text = ds.config_path.read_text()
    assert Config.load(ds.config_path).pipeline.captions
    ds.config_path.write_text(
        text.replace('"data"', '"../one/data"').replace('"prompts/base"', '"../one/prompts/base"')
    )
    settings = ds.config().pipeline
    assert not settings.sft and settings.captions
    assert settings.image_root == ds.data and settings.prompt_dir == ds.prompts


def test_create_never_replaces_existing_workspace_and_validates_first(tmp_path):
    root = tmp_path / "test"
    with pytest.raises(ValueError, match="kind"):
        create(root, kind="other")
    with pytest.raises(FileNotFoundError):
        create(root, config=tmp_path / "missing.toml")
    assert not root.exists()
    ds = create(root)
    ds.config_path.write_text("keep")
    with pytest.raises(FileExistsError):
        create(root)
    assert ds.config_path.read_text() == "keep"
    with pytest.raises(ValueError, match="train"):
        ds.manifest("../secrets")
    (root / "dataset.toml").write_text('kind = "other"')
    with pytest.raises(ValueError, match="kind"):
        Dataset(root)


def test_missing_private_manifests_and_repeated_source_within_split(tmp_path):
    ds = create(tmp_path / "new")
    shutil.rmtree(ds.data)
    assert Dataset(ds.root).check_splits() == {"train": 0, "dev": 0, "holdout": 0}
    ds.data.mkdir()
    rows = [_sample(str(i), "https://example.org/reused.png", source_id="one") for i in range(500)]
    _write(ds.manifest("holdout"), *rows)
    assert ds.check_splits() == {"train": 0, "dev": 0, "holdout": 500}


@pytest.mark.parametrize("field", ["sample_id", "source_id", "image"])
def test_check_all_three_splits_even_when_row_split_labels_match(tmp_path, field):
    ds = create(tmp_path / "new")
    origin = "https://example.org/first.png"
    _write(ds.manifest("train"), _sample("t", "https://example.org/a.png"))
    _write(ds.manifest("dev"), _sample("d", origin, source_id="document", split="train"))
    holdout = _sample("h", "https://example.org/last.png", source_id="another", split="train")
    if field == "sample_id":
        holdout["sample_id"] = "d"
    elif field == "source_id":
        holdout["source_id"] = "document"
    else:
        holdout["images"].append(origin)
    _write(ds.manifest("holdout"), holdout)
    with pytest.raises(ValueError, match=rf"holdout.jsonl:2 .*{field}.*dev.*holdout"):
        ds.check_splits()


def test_reject_duplicate_ids_even_within_one_manifest(tmp_path):
    ds = create(tmp_path / "new")
    row = _sample("a", "https://example.org/abc.png")
    _write(ds.manifest("train"), row, row)
    with pytest.raises(ValueError, match=r"train.jsonl:3 .*sample_id"):
        ds.check_splits()


def test_duplicate_local_bytes_under_different_paths(tmp_path):
    ds = create(tmp_path / "new")
    Image.new("RGB", (10, 10), "blue").save(ds.data / "images/a.png")
    shutil.copyfile(ds.data / "images/a.png", ds.data / "images/copy.png")
    _write(ds.manifest("train"), _sample("t", "images/a.png"))
    _write(ds.manifest("dev"), _sample("d", "images/copy.png"))
    with pytest.raises(ValueError, match="image.*train.*dev"):
        ds.check_splits()


@pytest.mark.parametrize("image", ["../../outside.png", "images/link.png", "missing.png", ""])
def test_invalid_input_has_filename_and_row_number(tmp_path, image):
    ds = create(tmp_path / "new")
    outside = tmp_path / "outside.png"
    Image.new("RGB", (10, 10)).save(outside)
    (ds.data / "images/link.png").symlink_to(outside)
    _write(ds.manifest("dev"), _sample("d", image))
    with pytest.raises(ValueError, match="dev.jsonl:2"):
        ds.check_splits()


def test_workspace_symlinks_cannot_escape(tmp_path):
    ds = create(tmp_path / "new")
    train = ds.manifest("train")
    train.unlink()
    train.symlink_to(tmp_path / "outside.jsonl")
    with pytest.raises(ValueError, match="escapes"):
        ds.check_splits()
    solve = ds.prompts / "solve.txt"
    solve.unlink()
    solve.symlink_to(tmp_path / "outside.txt")
    with pytest.raises(ValueError, match="escapes"):
        ds.config()
    solve.unlink()
    (ds.prompts / "guidance.json").symlink_to(tmp_path / "outside.json")
    with pytest.raises(ValueError, match="escapes"):
        ds.config()
    ds.runs.rmdir()
    ds.runs.symlink_to(tmp_path)
    with pytest.raises(ValueError, match="escapes"):
        _ = ds.runs


def test_cannot_create_a_mixed_workspace_or_execute_ambiguous_caption_types(tmp_path):
    from vlm_curator.config import PipelineSettings

    with pytest.raises(ValueError, match="separate"):
        create(tmp_path / "mixed", kind="mixed")
    assert not (tmp_path / "mixed").exists()
    with pytest.raises(ValueError, match="separate"):
        PipelineSettings(sft=True, captions=["dense"])
    with pytest.raises(ValueError, match="short or dense"):
        PipelineSettings(sft=False, captions=["short", "dense", "comparative"])
