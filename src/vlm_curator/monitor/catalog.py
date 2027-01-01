"""Join immutable recipes, controller state, and CLI-generated runs for the monitor."""

import sqlite3
from pathlib import Path

from ..datasets import Dataset
from ..optimizer.registry import Registry, named_path
from .controller import Controller, backend_issue, dataset_path
from .queries import BUSY, public_config, run_info


class Catalog:
    def __init__(self, controller: Controller):
        self.controller = controller
        self.root = controller.root

    def dataset(self, name: str):
        return Dataset(dataset_path(self.root, name))

    def run_path(self, dataset: str, name: str) -> Path:
        ds = self.dataset(dataset)
        return named_path(named_path(ds.root, "runs"), name)

    def run(self, ds, name, detail=False):
        path = self.run_path(ds.root.name, name)
        state = self.controller.state(ds.root.name, name)
        if not state and not path.is_dir():
            raise FileNotFoundError
        return run_info(path, state, self.controller.owns(ds.root.name, name), detail=detail)

    def runs(self, ds):
        folder = named_path(ds.root, "runs")
        names = {
            p.name
            for p in folder.glob("*")
            if not p.name.startswith(".")
            and not p.is_symlink()
            and p.is_dir()
            and ((p / "state.sqlite3").is_file() or (p / ".lock").is_file())
        }
        # Preparation errors may precede the creation of a checkpoint.
        if not (folder / ".monitor").is_symlink():
            names.update(p.stem for p in (folder / ".monitor").glob("*.json"))
        runs = []
        warnings = []
        for name in sorted(names):
            try:
                runs.append(self.run(ds, name))
            except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
                warnings.append(name)
        runs.sort(key=lambda r: (r["state"] in BUSY, r["updated_at"] or 0), reverse=True)
        return runs, warnings

    def describe(self, name, *, detail=False, run=None):
        ds = self.dataset(name)
        runs, warnings = self.runs(ds)
        result = {"name": name, "kind": ds.kind, "runs": runs, "unavailable": warnings}
        try:
            registry = Registry(ds)
            result.update(registry.list())
            # Archived datasets expose their recorded runs, never an executable config.
            if ds.kind != "mixed":
                config, prompts = registry.load()
                result["config"] = public_config(config.model_dump(mode="json"), detail=detail)
                result["backend_issue"] = backend_issue(config.pipeline.backend)
                if detail:
                    result["templates"] = prompts.templates
        except (ValueError, KeyError, OSError):
            result["error"] = "pipeline.toml과 프롬프트 버전을 확인하세요."
        if detail:
            run = run or (runs[0]["name"] if runs else None)
            result["run"] = self.run(ds, run, detail=True) if run else None
        return result

    def overview(self):
        datasets = []
        for path in sorted(self.root.glob("*/dataset.toml")):
            name = path.parent.name
            if name.startswith(".") or path.parent.is_symlink():
                continue
            try:
                datasets.append(self.describe(name))
            except (OSError, ValueError, TypeError, KeyError, sqlite3.Error):
                datasets.append(
                    {
                        "name": name,
                        "kind": "unknown",
                        "runs": [],
                        "error": "데이터셋 설정을 확인하세요.",
                    }
                )
        return datasets
