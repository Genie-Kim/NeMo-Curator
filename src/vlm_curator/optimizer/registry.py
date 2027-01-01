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

_ROLE = {"model", "effort", "temperature", "max_tokens"}
_PIPELINE = {"workers", "candidates", "tolerance", "profiles", "profile_mode", "node_models"}


class StaleActivation(ValueError):
    """Another editor has already changed the active version."""


def editable_settings(config: Config) -> dict:
    """Never export or pin connection details, credentials, paths or the backend."""
    result = config.model_dump(
        mode="json", include={"teacher": _ROLE, "judge": _ROLE, "pipeline": _PIPELINE}
    )
    if not config.pipeline.node_models:
        # Preserve the revision of recipes created before per-node model selection.
        result["pipeline"].pop("node_models")
    if config.pipeline.workflow is not None:
        result["pipeline"]["workflow"] = config.pipeline.workflow.model_dump(
            mode="json", exclude_none=True
        )
    if config.pipeline.rollouts:
        result["pipeline"]["rollouts"] = [
            r.model_dump(mode="json", exclude_none=True) for r in config.pipeline.rollouts
        ]
    return result


def apply_settings(config: Config, settings: dict) -> Config:
    """Apply the same narrow allowlist to HTTP drafts and persisted versions."""
    expected = editable_settings(config)
    if not isinstance(settings, dict) or settings.keys() != expected.keys():
        raise ValueError("Invalid recipe settings")
    values = config.model_dump(mode="json")
    for key, section in settings.items():
        if not isinstance(section, dict):
            raise ValueError("Invalid recipe settings")
        if key == "pipeline":
            # Omission in an older snapshot means no overrides, even if the current
            # pipeline.toml has acquired some in the meantime.
            optional = {"node_models": {}, "workflow": None, "rollouts": []}
            section = {**optional, **section}
            expected[key] = {**optional, **expected[key]}
        if section.keys() != expected[key].keys():
            raise ValueError("Recipe settings incompatible with current backend")
        values[key].update(section)
    if not values["pipeline"]["profiles"]:
        values["pipeline"]["profile_seed"] = 0
    # Strict JSON accepts serialized paths and tuples but never integers as booleans.
    return Config.model_validate_json(json.dumps(values), strict=True)


def revision(config: Config, prompts: Prompts) -> str:
    return digest({"settings": editable_settings(config), "templates": prompts.source_templates})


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
        config = self.dataset.config()
        name = self.active if name is None else name
        if name == "base":
            return config, Prompts.from_settings(config.pipeline)
        path = named_path(self.versions, name)
        if any(p.is_symlink() for p in path.iterdir()):
            raise ValueError("Symlinks are not allowed inside a prompt snapshot")
        meta = self.metadata(name)
        if "settings" in meta:
            config = apply_settings(config, meta["settings"])
            # Only older prompt-only snapshots may fall back to the bundled profile.
            if not (path / "profile.txt").is_file():
                raise ValueError("Recipe snapshot missing profile template")
        config.pipeline.prompt_dir = path
        prompts = Prompts.from_settings(config.pipeline)
        if digest(prompts.templates) != meta.get("prompt_sha256"):
            raise ValueError("Prompt snapshot changed or incompatible with pipeline settings")
        if "settings" in meta or "recipe_sha256" in meta or meta.get("source") == "manual":
            if "settings" not in meta or revision(config, prompts) != meta.get("recipe_sha256"):
                raise ValueError("Recipe snapshot changed or incompatible with pipeline settings")
        prompts.check_scopes(config.pipeline.profiles)
        return config, prompts

    def publish(
        self, name: str, prompts: Prompts, metadata: dict, *, config: Config | None = None
    ) -> None:
        if name.casefold() == "base":
            raise ValueError("base is reserved")
        destination = named_path(self.versions, name)
        self.versions.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=self.versions) as temp:
            staged = Path(temp) / "snapshot"
            prompts.save(staged, source=True)
            manifest = {
                "source": "optimizer",
                **metadata,
                "created_at": time(),
                "prompt_sha256": digest(prompts.templates),
            }
            if config is not None:
                manifest["settings"] = editable_settings(config)
                manifest["recipe_sha256"] = revision(config, prompts)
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
