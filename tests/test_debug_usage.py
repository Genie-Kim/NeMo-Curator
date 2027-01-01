"""Node metrics never become part of a model response or another worker's trace."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import httpx
import pytest

from vlm_curator.backend import (
    BackendError,
    OpenAIBackend,
    Request,
    capture_usage,
    record_usage,
)
from vlm_curator.codex import CodexBackend
from vlm_curator.config import CodexEndpoint, Endpoint
from vlm_curator.recipe import Caption

REQUEST = Request("teacher", "caption", "Describe the figure.", (), Caption)


def test_usage_is_local_to_a_node_even_in_parallel_and_after_errors():
    barrier = Barrier(2)

    def run(total):
        with capture_usage() as node:
            barrier.wait(timeout=3)
            record_usage({"total_tokens": total})
            with pytest.raises(RuntimeError), capture_usage() as nested:
                record_usage({"total_tokens": 3})
                raise RuntimeError
            record_usage({"output_tokens": 2})
        record_usage({"total_tokens": 999})
        assert nested == {"total_tokens": 3}
        return node

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(run, (11, 22))) == [
            {"total_tokens": 11, "output_tokens": 2},
            {"total_tokens": 22, "output_tokens": 2},
        ]


def test_only_explicit_safe_numeric_fields_are_collected():
    with capture_usage() as usage:
        record_usage(None)
        record_usage("raw response")
        record_usage(dict(total_tokens=True, prompt_tokens=-8, completion_tokens="5"))
        for invalid in (True, float("nan"), float("inf"), -1, "1.00", 10**400):
            record_usage(dict(cost_usd=invalid, cost=99))
        assert not usage
        record_usage(dict(input_tokens=0, output_tokens=15, cost_usd=0))
    assert usage == {"input_tokens": 0, "output_tokens": 15, "cost_usd": 0}


def test_openai_usage_accumulates_reported_retries_without_changing_payload(monkeypatch):
    monkeypatch.setattr("vlm_curator.backend.time.sleep", lambda _: None)
    endpoint = Endpoint(base_url="https://example.org", model="example", retries=1)
    replies = iter(["broken", '{"text":"Figure."}'])

    def respond(_):
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": next(replies)}}],
                "usage": dict(
                    prompt_tokens=7,
                    completion_tokens=3,
                    total_tokens=10,
                    cost_usd=0.01,
                    metadata="private",
                ),
            },
        )

    client = OpenAIBackend(endpoint, endpoint, transport=httpx.MockTransport(respond))
    with closing(client), capture_usage() as usage:
        assert client.generate(REQUEST) == {"text": "Figure."}
    assert usage == dict(input_tokens=14, output_tokens=6, total_tokens=20, cost_usd=0.02)


@pytest.mark.parametrize(
    ("footer", "expected"),
    [
        ("tokens used\n1,207\n", {"total_tokens": 1207}),
        ("tokens used\n467", {"total_tokens": 467}),
        ("tokens used\n12,34", {}),
        ("", {}),
    ],
)
def test_codex_uses_only_the_final_numeric_counter(monkeypatch, footer, expected):
    monkeypatch.setattr("vlm_curator.codex.shutil.which", lambda _: "/bin/codex")
    endpoint = CodexEndpoint(model="test-luna")

    def invoke(command, **kwargs):
        output = Path(command[command.index("--output-last-message") + 1])
        output.write_text('{"text":"Figure."}')
        stderr = "model: test-luna\nuser\ntokens used\n5000\nprivate\ncodex\nFigure.\n" + footer
        return subprocess.CompletedProcess(command, 0, stderr=stderr)

    monkeypatch.setattr(subprocess, "run", invoke)
    client = CodexBackend(endpoint, endpoint)
    with capture_usage() as usage:
        assert client.generate(REQUEST) == {"text": "Figure."}
    assert usage == expected

    endpoint.model = "wrong-model"
    with pytest.raises(BackendError, match="different model"), capture_usage() as failed:
        client.generate(REQUEST)
    assert not failed
