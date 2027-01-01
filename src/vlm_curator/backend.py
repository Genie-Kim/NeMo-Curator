"""Shared generation interface and synchronous OpenAI-compatible VLM client."""

from __future__ import annotations

import json
import os
import random
import re
import time
from dataclasses import dataclass
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel

from .config import Endpoint
from .profiles import Effort


@dataclass(frozen=True)
class Request:
    role: Literal["teacher", "judge"]
    operation: Literal[
        "solve", "judge_solution", "caption", "judge_caption", "judge_conditions", "propose"
    ]
    prompt: str
    images: tuple[str, ...]
    schema: type[BaseModel]
    reasoning_effort: Effort | None = None


class BackendError(RuntimeError):
    """A generation failure safe to record in the audit log."""


class EndpointError(BackendError):
    """An endpoint-wide failure. Stop scheduling new jobs until configuration is fixed."""


class Backend(Protocol):
    def generate(self, request: Request) -> dict: ...


def _headers(endpoint: Endpoint) -> dict[str, str]:
    if not endpoint.api_key_env:
        return {}
    token = os.getenv(endpoint.api_key_env, "").strip()
    if not token:
        raise BackendError(f"Missing API key in {endpoint.api_key_env}.")
    if not token.isascii() or not token.isprintable():
        raise BackendError(f"Invalid API key in {endpoint.api_key_env}.")
    return {"Authorization": f"Bearer {token}"}


def _payload(request: Request, endpoint: Endpoint) -> dict:
    schema = request.schema.model_json_schema()
    payload: dict[str, object] = {
        "model": endpoint.model,
        "temperature": endpoint.temperature,
        "max_tokens": endpoint.max_tokens,
    }
    if request.reasoning_effort is not None:
        payload["reasoning_effort"] = request.reasoning_effort
    prompt = request.prompt + "\n\nReturn only one JSON object."
    if endpoint.response_format == "json_schema":
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": request.operation, "strict": True, "schema": schema},
        }
    else:
        prompt += "\nJSON schema: " + json.dumps(schema, ensure_ascii=False)
        if endpoint.response_format == "json_object":
            payload["response_format"] = {"type": "json_object"}

    blocks: list[dict[str, object]] = [
        {"type": "image_url", "image_url": {"url": url}} for url in request.images
    ]
    blocks.append({"type": "text", "text": prompt})
    payload["messages"] = [{"role": "user", "content": blocks}]
    return payload


def _parse(response: httpx.Response, request: Request) -> dict:
    choice = response.json()["choices"][0]
    message = choice["message"]
    if message.get("refusal") or choice.get("finish_reason") == "content_filter":
        raise BackendError(f"{request.operation}: model refused the request.")
    if choice.get("finish_reason") not in (None, "stop"):
        raise ValueError("Incomplete completion")
    content = message["content"].strip()
    # Prompt-only servers sometimes return one complete fenced JSON block.
    if match := re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content, re.DOTALL | re.IGNORECASE):
        content = match.group(1)
    return request.schema.model_validate_json(content, strict=True).model_dump(mode="json")


def _backoff(attempt: int, response: httpx.Response | None) -> float:
    if response is not None:
        seconds = response.headers.get("retry-after", "").strip()
        if seconds.isdecimal() and len(seconds) <= 4:
            return min(float(seconds), 120.0)
    # Jitter keeps a batch of workers from retrying at the same instant.
    return random.uniform(0.5, 1.0) * min(2**attempt, 30)


class OpenAIBackend:
    """Share the HTTP connection pool across workers without sharing request state."""

    def __init__(
        self, teacher: Endpoint, judge: Endpoint, *, transport: httpx.BaseTransport | None = None
    ):
        self._endpoints = {"teacher": teacher, "judge": judge}
        self._headers = {role: _headers(endpoint) for role, endpoint in self._endpoints.items()}
        self._client = httpx.Client(transport=transport)

    def close(self) -> None:
        self._client.close()

    def generate(self, request: Request) -> dict:
        endpoint = self._endpoints[request.role]
        url = str(endpoint.base_url).rstrip("/") + "/chat/completions"
        payload = _payload(request, endpoint)
        for attempt in range(endpoint.retries + 1):
            response = None
            try:
                response = self._client.post(
                    url, json=payload, headers=self._headers[request.role], timeout=endpoint.timeout
                )
            except httpx.InvalidURL:
                raise BackendError(f"{request.operation}: invalid endpoint URL.") from None
            except httpx.RequestError as exc:
                failure = type(exc).__name__
            else:
                if response.is_success:
                    try:
                        return _parse(response, request)
                    except (ValueError, LookupError, TypeError, AttributeError):
                        failure = "invalid structured response"
                else:
                    status = response.status_code
                    failure = f"HTTP {status}"
                    if status in (401, 403, 404):
                        raise EndpointError(
                            f"{request.role}: {failure}. Check base_url, model and API key."
                        )
                    if status not in (408, 409, 429) and status < 500:
                        break
            if attempt < endpoint.retries:
                time.sleep(_backoff(attempt, response))

        # Raw bodies and HTTP exceptions can include signed URLs, keys or image data.
        raise BackendError(f"{request.operation}: {failure} after {attempt + 1} attempt(s).")
