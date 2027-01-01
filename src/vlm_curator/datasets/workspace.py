"""Create and reopen self-contained dataset directories."""

import tomllib
from pathlib import Path

from ..config import Config
from ..recipe import Prompts
from . import scaffold, splits


def select_profile(config: Config, profile: str | None) -> None:
    if profile is None:
        return
    selected = [p for p in config.pipeline.profiles if p.name == profile]
    if not selected:
        raise ValueError(f"Unknown profile: {profile}")
    config.pipeline.profiles = selected


def _kind(value: str, *, existing: bool = False) -> str:
    if value == "mixed":
        # Keep historical runs and version lists accessible in the catalog.
        if existing:
            return value
        raise ValueError("Create separate datasets with kind sft or caption")
    if value not in ("sft", "caption"):
        raise ValueError("Dataset kind must be sft or caption")
    return value


def _inside(parent: Path, name: str) -> Path:
    path = (parent / name).resolve()
    if not path.is_relative_to(parent):
        raise ValueError(f"Path escapes dataset directory: {name}")
    return path


class Dataset:
    """All workspace paths are absolute and independent of the current directory."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        with _inside(self.root, "dataset.toml").open("rb") as stream:
            self.kind = _kind(tomllib.load(stream).get("kind"), existing=True)

    @property
    def config_path(self) -> Path:
        return _inside(self.root, "pipeline.toml")

    @property
    def optimizer_path(self) -> Path:
        return _inside(self.root, "optimizer.toml")

    @property
    def prompts(self) -> Path:
        return _inside(self.root, "prompts/base")

    @property
    def runs(self) -> Path:
        return _inside(self.root, "runs")

    @property
    def experiments(self) -> Path:
        return _inside(self.root, "experiments")

    @property
    def data(self) -> Path:
        return _inside(self.root, "data")

    def manifest(self, split: str) -> Path:
        if split not in splits.SPLITS:
            raise ValueError("Expected one of train, dev or holdout")
        manifest = _inside(self.data, f"{split}.jsonl")
        if split == "train":
            directory = _inside(self.data, "train")
            # Existing datasets may already store only images in data/train/.
            if directory.is_dir() and any(directory.glob("*.jsonl")):
                if manifest.exists() and manifest.stat().st_size:
                    raise ValueError("Choose data/train.jsonl or data/train/*.jsonl, not both")
                return directory
        return manifest

    def config(self) -> Config:
        if self.kind == "mixed":
            raise ValueError(
                "Legacy mixed dataset is read-only. Create separate SFT and caption datasets"
            )
        config = Config.load(self.config_path)
        scaffold.scope(config.pipeline, self.kind)
        config.pipeline.image_root = self.data
        directory = self.prompts
        config.pipeline.prompt_dir = directory
        _inside(directory, "guidance.json")
        for template in directory.glob("*.txt"):
            _inside(directory, template.name)
        return config

    def check_splits(self) -> dict[str, int]:
        return splits.check(self.data, {split: self.manifest(split) for split in splits.SPLITS})


def create(root: Path, *, kind: str = "sft", config: Path | None = None) -> Dataset:
    """Snapshot source prompts and configuration into a new directory, never overwrite."""
    kind = _kind(kind)
    source = Config.load(config) if config is not None else scaffold.default_config()
    scaffold.scope(source.pipeline, kind)
    settings = source.pipeline
    # Keep bundled language placeholders editable even before profiles are enabled.
    prompts = Prompts(
        settings.prompt_dir,
        conditioning=settings.conditioning,
        profiled=settings.prompt_dir is None or bool(settings.profiles),
    )
    files = {
        "dataset.toml": f'kind = "{kind}"\n',
        "pipeline.toml": scaffold.pipeline_toml(source),
        "optimizer.toml": scaffold.OPTIMIZER,
        "README.md": scaffold.README,
        ".gitignore": scaffold.IGNORE,
    }
    files.update({f"data/{split}.jsonl": "" for split in splits.SPLITS})
    root.mkdir(parents=True)
    prompts.save(root / "prompts/base")
    for name in ("data/images", "prompts/versions", "runs", "experiments"):
        (root / name).mkdir(parents=True)
    for name, contents in files.items():
        with (root / name).open("x", encoding="utf-8") as stream:
            stream.write(contents)
    return Dataset(root)
