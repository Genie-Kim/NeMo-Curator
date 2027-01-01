"""Separate editable fields, immutable generation settings and deployment details."""

import json
import tomllib

from ..config import Config
from ..datasets import Dataset
from ..pipeline.manifest import digest
from ..recipe import Prompts
from ..workflow import resolve_workflow

FORMAT = 2
_ROLE = {"model", "effort", "temperature", "max_tokens"}
_EDITABLE = {"workers", "candidates", "tolerance", "profiles", "profile_mode", "node_models"}
_TRANSPORT = {"base_url", "api_key_env", "timeout", "retries"}
_RUNTIME = {"image_root", "prompt_dir", "failure_limit"}


def editable_settings(config: Config) -> dict:
    """The web editor may only change a subset of the CLI's recipe fields."""
    result = config.model_dump(
        mode="json", include={"teacher": _ROLE, "judge": _ROLE, "pipeline": _EDITABLE}
    )
    if config.pipeline.curation is not None:
        result["pipeline"]["curation"] = config.pipeline.curation.model_dump(mode="json")
    if not config.pipeline.node_models:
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
    """Allowlist HTTP drafts and legacy editor snapshots independently of the file format."""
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
            optional = {"curation": None, "node_models": {}, "workflow": None, "rollouts": []}
            section = {**optional, **section}
            expected[key] = {**optional, **expected[key]}
        if section.keys() != expected[key].keys():
            raise ValueError("Recipe settings incompatible with current backend")
        values[key].update(section)
    if not values["pipeline"]["profiles"]:
        values["pipeline"]["profile_seed"] = 0
    # Strict JSON accepts serialized paths and tuples but never integers as booleans.
    return Config.model_validate_json(json.dumps(values), strict=True)


def frozen_settings(config: Config) -> dict:
    """Materialize defaults, including the graph, before hashing or publishing."""
    # Explicit allowlist on endpoints keeps credentials and addresses out of snapshots.
    role = _ROLE | {"response_format"}
    result = config.model_dump(mode="json", include={"teacher": role, "judge": role})
    result["pipeline"] = config.pipeline.model_dump(
        mode="json", exclude=_RUNTIME, exclude_none=True
    )
    result["pipeline"]["workflow"] = resolve_workflow(config.pipeline).model_dump(
        mode="json", exclude_none=True
    )
    return result


def fingerprint(settings: dict, prompts: Prompts) -> str:
    return digest({"settings": settings, "templates": prompts.source_templates})


def revision(config: Config, prompts: Prompts) -> str:
    """Detect CLI edits to effective generation settings even when the UI hides them."""
    return fingerprint(frozen_settings(config), prompts)


def restore(dataset: Dataset, settings: dict) -> Config:
    """Read only deployment data from TOML so unfinished edits cannot change a saved run."""
    if not isinstance(settings, dict) or settings.keys() != {"teacher", "judge", "pipeline"}:
        raise ValueError("Invalid recipe snapshot")
    with dataset.config_path.open("rb") as stream:
        runtime = tomllib.load(stream)
    if any(
        not isinstance(settings[key], dict) or not isinstance(runtime.get(key, {}), dict)
        for key in settings
    ):
        raise ValueError("Invalid recipe snapshot or deployment settings")
    pipeline = runtime.get("pipeline", {})
    saved = settings["pipeline"]
    if dataset.kind == "mixed" or saved.get("sft") is not (dataset.kind == "sft"):
        raise ValueError("Recipe snapshot does not match dataset kind")
    if saved.get("backend") != pipeline.get("backend", "openai"):
        raise ValueError("Recipe snapshot requires the original backend in pipeline.toml")
    if not saved.get("workflow") or _RUNTIME.intersection(saved):
        raise ValueError("Invalid pipeline in recipe snapshot")

    values = {"pipeline": {**saved, "image_root": str(dataset.data)}}
    if "failure_limit" in pipeline:
        values["pipeline"]["failure_limit"] = pipeline["failure_limit"]
    for role in ("teacher", "judge"):
        if _TRANSPORT.intersection(settings[role]):
            raise ValueError("Unexpected connection details in recipe snapshot")
        connection = {k: v for k, v in runtime.get(role, {}).items() if k in _TRANSPORT}
        values[role] = {**settings[role], **connection}
    config = Config.model_validate_json(json.dumps(values), strict=True)
    if frozen_settings(config) != settings:
        raise ValueError("Recipe snapshot changed or incomplete")
    return config
