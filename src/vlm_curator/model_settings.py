"""Shared model parameters available to both built-in and custom workflow nodes."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .profiles import Effort

Temperature = Annotated[float, Field(ge=0, le=2)]
TokenLimit = Annotated[int, Field(ge=1)]


class Settings(BaseModel):
    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, allow_inf_nan=False, hide_input_in_errors=True
    )


class ModelSettings(Settings):
    model: str = Field(min_length=1)

    @field_validator("model")
    @classmethod
    def valid_model(cls, value: str) -> str:
        if value.startswith("-") or not value.isprintable():
            raise ValueError("Invalid model name")
        return value


class OpenAIModel(ModelSettings):
    """A node may replace generation parameters, never its connection or credentials."""

    temperature: Temperature
    max_tokens: TokenLimit


class CodexModel(ModelSettings):
    effort: Effort
