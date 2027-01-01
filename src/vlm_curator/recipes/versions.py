"""Immutable, dataset-local versions of prompts, generation settings and workflow graphs."""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time

from ..config import Config
from ..datasets import Dataset
from ..pipeline.lease import exclusive
from ..pipeline.manifest import digest
from ..recipe import Prompts
from ..workflow import default_workflow
from .snapshots import (
    FORMAT,
    apply_settings,
    editable_settings,
    fingerprint,
    frozen_settings,
    restore,
    revision,
)

__all__ = [
    "Registry",
    "StaleActivation",
    "apply_settings",
    "editable_settings",
    "named_path",
    "revision",
]


class StaleActivation(ValueError):
    """Another editor has already changed the active version."""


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
        names = sorted(
            p.parent.name
            for p in self.versions.glob("*/version.json")
            if not p.is_symlink() and not p.parent.is_symlink() and p.parent.name != "base"
        )
        return {"active": self.active, "versions": ["base", *names]}

    def metadata(self, name: str) -> dict:
        if name == "base":
            return {"source": "base"}
        path = named_path(self.versions, name)
        manifest = named_path(path, "version.json")
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("Invalid prompt snapshot")
        return meta

    def load(self, name: str | None = None) -> tuple[Config, Prompts]:
        name = self.active if name is None else name
        if name == "base":
            config = self.dataset.config()
            return config, Prompts.from_settings(config.pipeline)
        path = named_path(self.versions, name)
        if any(p.is_symlink() for p in path.iterdir()):
            raise ValueError("Symlinks are not allowed inside a prompt snapshot")
        meta = self.metadata(name)
        if "snapshot_format" in meta:
            if meta["snapshot_format"] != FORMAT:
                raise ValueError("Unsupported recipe snapshot format")
            config = restore(self.dataset, meta.get("settings"))
            # Keep the historical compact checkpoint representation only if the
            # resolved default still exactly matches the explicitly stored graph.
            if meta.get("implicit_workflow") and config.pipeline.workflow == default_workflow(
                config.pipeline
            ):
                config.pipeline.workflow = None
        else:
            # V1 stored either prompt files alone or the editor's narrow field set.
            config = self.dataset.config()
            if "settings" in meta:
                config = apply_settings(config, meta["settings"])
        if "settings" in meta and not (path / "profile.txt").is_file():
            raise ValueError("Recipe snapshot missing profile template")
        config.pipeline.prompt_dir = path
        prompts = Prompts.from_settings(config.pipeline)
        if digest(prompts.templates) != meta.get("prompt_sha256"):
            raise ValueError("Prompt snapshot changed or incompatible with pipeline settings")
        if "settings" in meta or "recipe_sha256" in meta or meta.get("source") == "manual":
            # Compare the stored field set, not defaults added after publication.
            if "settings" not in meta or fingerprint(meta["settings"], prompts) != meta.get(
                "recipe_sha256"
            ):
                raise ValueError("Recipe snapshot changed or incompatible with pipeline settings")
        prompts.check_scopes(config.pipeline.profiles)
        return config, prompts

    def publish(
        self, name: str, prompts: Prompts, metadata: dict, *, config: Config | None = None
    ) -> None:
        if name.casefold() == "base":
            raise ValueError("base is reserved")
        destination = named_path(self.versions, name)
        config = config or self.dataset.config()
        prompts.check_scopes(config.pipeline.profiles)
        settings = frozen_settings(config)
        self.versions.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=self.versions) as temp:
            staged = Path(temp) / "snapshot"
            prompts.save(staged, source=True)
            manifest = {
                "source": "optimizer",
                **metadata,
                "created_at": time(),
                "snapshot_format": FORMAT,
                "implicit_workflow": config.pipeline.workflow is None,
                "settings": settings,
                "prompt_sha256": digest(prompts.templates),
                "recipe_sha256": fingerprint(settings, prompts),
            }
            (staged / "version.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            if destination.exists():
                raise FileExistsError(f"Version already exists: {name}")
            try:
                staged.rename(destination)
            except OSError as exc:
                # A concurrent writer can win the race between exists() and rename().
                if destination.exists():
                    raise FileExistsError(f"Version already exists: {name}") from exc
                raise

    def activate(self, name: str, *, expected_active: str | None = None) -> dict:
        self.load(name)
        self.dataset.runs.mkdir(exist_ok=True)
        lock = self.dataset.runs / ".activation.lock"
        with exclusive(lock), TemporaryDirectory(dir=self.root) as temp:
            if expected_active is not None and self.active != expected_active:
                raise StaleActivation("Active version has changed")
            staged = Path(temp) / "active.json"
            staged.write_text(
                json.dumps({"version": name}, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            staged.replace(self.pointer)
        return self.list()
