"""Typed TOML configuration. Only key *names* belong in config files."""

import tomllib
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .profiles import Effort, Profile

Conditioning = Literal["blind", "reference"]


class Settings(BaseModel):
    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, allow_inf_nan=False, hide_input_in_errors=True
    )


class Endpoint(Settings):
    base_url: str
    model: str = Field(min_length=1)
    api_key_env: str = Field(default="", pattern=r"^([A-Za-z_][A-Za-z0-9_]*)?$")
    temperature: float = Field(default=0.0, ge=0, le=2)
    max_tokens: int = Field(default=2048, ge=1)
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


class CodexEndpoint(Settings):
    model: str = Field(min_length=1)
    effort: Effort = "medium"
    timeout: float = Field(default=180, gt=0)


class PipelineSettings(Settings):
    backend: Literal["openai", "designer", "curator", "codex"] = "openai"
    conditioning: Conditioning = "blind"
    blind_retry: bool = False
    profiles: list[Profile] = Field(default_factory=list)
    profile_mode: Literal["all", "sample"] = "all"
    profile_seed: int = 0
    workers: int = Field(default=10, ge=1)
    failure_limit: int = Field(default=20, ge=1)
    candidates: int = Field(default=3, ge=1)
    tolerance: float = Field(default=0.0, ge=0)
    sft: bool = True
    captions: list[Literal["short", "dense", "comparative"]] = Field(
        default_factory=lambda: ["short", "dense", "comparative"]
    )
    prompt_dir: Path | None = None
    image_root: Path | None = None

    @model_validator(mode="after")
    def select_tasks(self):
        if len({p.name for p in self.profiles}) != len(self.profiles):
            raise ValueError("Duplicate profile name")
        if not self.profiles and (self.profile_mode == "sample" or self.profile_seed):
            raise ValueError("Profile selection requires at least one profile")
        if self.blind_retry and (self.conditioning != "reference" or self.candidates < 2):
            raise ValueError("blind_retry requires reference conditioning and candidates >= 2")
        if not self.sft and not self.captions:
            raise ValueError("Enable SFT or at least one caption type")
        if len(self.captions) != len(set(self.captions)):
            raise ValueError("Duplicate caption types")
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
            config = cls.model_validate(tomllib.load(stream))
        for field in ("prompt_dir", "image_root"):
            value = getattr(config.pipeline, field)
            if value is not None:
                setattr(config.pipeline, field, (path.parent / value).resolve())
        return config
