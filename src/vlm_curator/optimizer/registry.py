"""Dataset-local, explicitly activated snapshots of complete prompt sets."""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from ..config import Config
from ..datasets import Dataset
from ..pipeline.manifest import digest
from ..recipe import Prompts


def named_path(parent: Path, name: str) -> Path:
    """Allow Unicode names but no traversal or symlink destinations."""
    if not re.fullmatch(r"[\w-][\w.-]{0,79}", name):
        raise ValueError("Use a single name of 1–80 letters, numbers, dots, hyphens or underscores")
    path = parent / name
    if path.is_symlink():
        raise ValueError(f"Symlink not allowed: {name}")
    return path


class Registry:
    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.root = named_path(dataset.root, "prompts")
        self.versions = named_path(self.root, "versions")
        self.pointer = named_path(self.root, "active.json")

    @property
    def active(self) -> str:
        if not self.pointer.exists():
            return "base"
        data = json.loads(self.pointer.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("version"), str):
            raise ValueError("Invalid prompts/active.json")
        return data["version"]

    def list(self) -> dict:
        names = sorted(p.parent.name for p in self.versions.glob("*/version.json"))
        return {"active": self.active, "versions": ["base", *names]}

    def load(self, name: str | None = None) -> tuple[Config, Prompts]:
        config = self.dataset.config()
        name = self.active if name is None else name
        if name == "base":
            return config, Prompts.from_settings(config.pipeline)
        path = named_path(self.versions, name)
        if any(p.is_symlink() for p in path.iterdir()):
            raise ValueError("Symlinks are not allowed inside a prompt snapshot")
        meta = json.loads((path / "version.json").read_text(encoding="utf-8"))
        config.pipeline.prompt_dir = path
        prompts = Prompts.from_settings(config.pipeline)
        if not isinstance(meta, dict) or digest(prompts.templates) != meta.get("prompt_sha256"):
            raise ValueError("Prompt snapshot changed or incompatible with pipeline settings")
        profiles = {"*", *(profile.name for profile in config.pipeline.profiles)}
        if any(set(scopes) - profiles for scopes in prompts.guidance.values()):
            raise ValueError("Prompt snapshot references a missing profile")
        return config, prompts

    def publish(self, name: str, prompts: Prompts, metadata: dict) -> None:
        if name == "base":
            raise ValueError("base is reserved")
        destination = named_path(self.versions, name)
        self.versions.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=self.versions) as temp:
            staged = Path(temp) / "snapshot"
            prompts.save(staged)
            manifest = {**metadata, "prompt_sha256": digest(prompts.templates)}
            (staged / "version.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            if destination.exists():
                raise FileExistsError(f"Version already exists: {name}")
            staged.rename(destination)

    def activate(self, name: str) -> dict:
        self.load(name)
        with TemporaryDirectory(dir=self.root) as temp:
            staged = Path(temp) / "active.json"
            staged.write_text(
                json.dumps({"version": name}, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            staged.replace(self.pointer)
        return self.list()
