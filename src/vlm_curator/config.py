"""Typed TOML configuration. Only key *names* belong in config files."""

import tomllib
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import ConfigDict, Field, ValidationInfo, field_validator, model_validator
from pydantic_core import PydanticCustomError

from .curation.settings import Curation
from .model_settings import CodexModel, OpenAIModel, Settings, Temperature, TokenLimit
from .model_settings import ModelSettings as ModelSettings
from .profiles import Effort, Profile
from .rubrics.registry import RUBRICS
from .workflow import RecordedWorkflow, Workflow, steps_workflow
from .workflow.registry import FILTERS, MAX_RANGES, MODEL_NODES, NODES

Conditioning = Literal["blind", "reference"]
Node = str


class Endpoint(OpenAIModel):
    base_url: str
    api_key_env: str = Field(default="", pattern=r"^([A-Za-z_][A-Za-z0-9_]*)?$")
    temperature: Temperature = 0.0
    max_tokens: TokenLimit = 2048
    timeout: float = Field(default=120, gt=0)
    retries: int = Field(default=2, ge=0, le=10)
    response_format: Literal["json_schema", "json_object", "prompt"] = "json_schema"

    @field_validator("base_url")
    @classmethod
    def valid_url(cls, value: str) -> str:
        parts = urlsplit(value)
        if (
            parts.scheme not in ("http", "https")
            or not parts.hostname
            or parts.username is not None
            or parts.query
            or parts.fragment
        ):
            raise ValueError("base_url must be an HTTP(S) API root without credentials or query")
        return value.rstrip("/")


class CodexEndpoint(CodexModel):
    effort: Effort = "medium"
    timeout: float = Field(default=180, gt=0)


class Rubric(Settings):
    """A built-in check or a plain-text scoring instruction for the judge."""

    model_config = ConfigDict(strict=True)
    kind: str
    weight: int = Field(default=1, ge=1, le=100)
    prompt: str | None = Field(default=None, min_length=1, max_length=4000)
    min_chars: int | None = Field(default=None, ge=0)
    max_chars: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_options(self):
        if self.kind not in RUBRICS:
            raise ValueError("Unknown rubric")
        options = RUBRICS[self.kind].options
        if (options == "prompt") != (self.prompt is not None):
            raise ValueError("Only a judge rubric takes a prompt, which is required")
        bounded = self.min_chars is not None or self.max_chars is not None
        if (options == "bounds") != bounded:
            raise ValueError("Only a length rubric takes bounds and requires at least one")
        if self.max_chars is not None and (self.min_chars or 0) > self.max_chars:
            raise ValueError("min_chars must not exceed max_chars")
        return self


class RolloutSettings(Settings):
    """An inclusive range from one node's input to another node's output."""

    model_config = ConfigDict(strict=True)
    input: str = Field(min_length=1, max_length=32)
    output: str = Field(min_length=1, max_length=32)
    count: int = Field(ge=1, le=64)
    min_score: float = Field(default=0.0, ge=0, le=100)
    rubrics: list[Rubric] = Field(min_length=1, max_length=8)

    filters: list[str] | None = Field(default=None, max_length=len(FILTERS))

    @field_validator("filters")
    @classmethod
    def unique_filters(cls, filters):
        if filters and not set(filters) <= FILTERS.keys():
            raise ValueError("Unknown rollout filter")
        if filters and len(set(filters)) != len(filters):
            raise ValueError("Each rollout filter can only appear once")
        return filters

    def check_output(self, branch: str, operation: str) -> None:
        output = NODES[operation].output(branch)
        for rubric in self.rubrics:
            if output not in RUBRICS[rubric.kind].outputs:
                raise PydanticCustomError(
                    "rollout_" + rubric.kind,
                    f"{rubric.kind} rubric incompatible with {output} output",
                )


class PipelineSnapshot(Settings):
    """Validate stored run metadata for read-only views, including older recipes."""

    backend: Literal["openai", "designer", "curator", "codex"] = "openai"
    node_models: dict[Node, OpenAIModel | CodexModel] = Field(default_factory=dict)
    conditioning: Conditioning = "blind"
    curation: Curation | None = None
    quality_mode: Literal["production", "experiment"] = "production"
    blind_retry: bool = False
    profiles: list[Profile] = Field(default_factory=list)
    profile_mode: Literal["all", "sample"] = "sample"
    profile_seed: int = 0
    workers: int = Field(default=10, ge=1)
    failure_limit: int = Field(default=20, ge=1)
    candidates: int = Field(default=1, ge=1)
    tolerance: float = Field(default=0.0, ge=0)
    sft: bool = True
    captions: list[Literal["short", "dense", "comparative"]] = Field(
        default_factory=lambda data: [] if data.get("sft", True) else ["dense", "comparative"]
    )
    prompt_dir: Path | None = None
    image_root: Path | None = None
    workflow: RecordedWorkflow | None = None
    rollouts: list[RolloutSettings] = Field(default_factory=list, max_length=MAX_RANGES)

    @field_validator("node_models")
    @classmethod
    def check_node_models(cls, value: dict, info: ValidationInfo) -> dict:
        expected = CodexModel if info.data.get("backend") == "codex" else OpenAIModel
        if not value.keys() <= MODEL_NODES:
            raise ValueError("Unknown or non-model operation")
        if any(type(model) is not expected for model in value.values()):
            raise ValueError("Node generation settings must match the selected backend")
        return value


class PipelineSettings(PipelineSnapshot):
    """Executable settings cannot expand a sample or restart its generation path."""

    # Keep inert values readable in existing TOML files and immutable versions.
    blind_retry: Literal[False] = False
    candidates: int = Field(default=1, strict=True, ge=1, le=1)
    workflow: Workflow | None = None

    @field_validator("workflow")
    @classmethod
    def check_workflow(cls, value: Workflow | None, info: ValidationInfo) -> Workflow | None:
        if value is None:
            return None
        operations = {node.op for node in value.nodes}
        if "solve" in operations and not info.data.get("sft"):
            raise ValueError("SFT generation is disabled for this dataset")
        if "caption" in operations and not info.data.get("captions"):
            raise ValueError("Caption generation is disabled for this dataset")
        if info.data.get("conditioning") != "reference" and any(
            NODES[op].reference_only for op in operations
        ):
            raise ValueError("Condition review requires reference conditioning")
        expected = CodexModel if info.data.get("backend") == "codex" else OpenAIModel
        if any(node.model is not None and type(node.model) is not expected for node in value.nodes):
            raise ValueError("Workflow models must match the selected backend")
        return value

    @model_validator(mode="after")
    def select_tasks(self):
        if len({p.name for p in self.profiles}) != len(self.profiles):
            raise ValueError("Duplicate profile name")
        if not self.profiles and self.profile_seed:
            raise ValueError("Profile selection requires at least one profile")
        if self.profile_mode == "all" and len(self.profiles) > 1:
            raise ValueError("Use profile_mode='sample' to assign one profile per sample")
        if self.sft and self.captions:
            raise ValueError(
                "Use separate SFT and caption datasets. Choose sft=true with captions=[] or sft=false"
            )
        if not self.sft and not self.captions:
            raise ValueError("Enable SFT or at least one caption type")
        if len(self.captions) != len(set(self.captions)):
            raise ValueError("Duplicate caption types")
        if {"short", "dense"} <= set(self.captions):
            raise ValueError("Choose either short or dense. Use profiles for varying lengths")
        return self

    @model_validator(mode="after")
    def check_rollouts(self):
        if self.rollouts:
            from .workflow.compiler import compile_plan

            compile_plan(self)
        return self


class Config(Settings):
    teacher: Endpoint | CodexEndpoint
    judge: Endpoint | CodexEndpoint
    pipeline: PipelineSettings = Field(default_factory=PipelineSettings)

    @model_validator(mode="after")
    def validate_models(self):
        expected = CodexEndpoint if self.pipeline.backend == "codex" else Endpoint
        if not all(isinstance(role, expected) for role in (self.teacher, self.judge)):
            raise ValueError(f"Both roles must use {expected.__name__} for {self.pipeline.backend}")
        return self

    @classmethod
    def load(cls, path: Path) -> "Config":
        with path.open("rb") as stream:
            data = tomllib.load(stream)
        pipeline = data.get("pipeline", {})
        if isinstance(pipeline, dict) and "steps" in pipeline:
            if "workflow" in pipeline:
                raise ValueError("Choose either steps or workflow")
            pipeline["workflow"] = steps_workflow(pipeline.pop("steps"))
        config = cls.model_validate(data)
        for field in ("prompt_dir", "image_root"):
            value = getattr(config.pipeline, field)
            if value is not None:
                setattr(config.pipeline, field, (path.parent / value).resolve())
        return config
