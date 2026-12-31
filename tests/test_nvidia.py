"""Run the actual optional SDKs with in-memory HTTP responses and no model access."""

import json
import sys
from unittest.mock import Mock

import pytest

from vlm_curator.backend import BackendError, EndpointError, Request
from vlm_curator.config import Endpoint
from vlm_curator.nvidia import NvidiaBackend
from vlm_curator.recipe import ConditionReview, Review, Solution, StandaloneReview


def _endpoint(role: str) -> Endpoint:
    return Endpoint(
        model=f"test-{role}",
        base_url=f"http://127.0.0.1:9000/{role}/v1",
        api_key_env="TEST_VLM_API_KEY",
        max_tokens=64,
        temperature=0.1,
        timeout=10,
        retries=0,
    )


@pytest.mark.skipif(sys.platform == "linux", reason="Curator is supported on Linux")
def test_curator_explains_platform_requirement():
    with pytest.raises(BackendError, match="Linux"):
        NvidiaBackend(_endpoint("teacher"), _endpoint("judge"), curator=True)


def test_designer_detects_missing_key_before_initializing_the_sdk(monkeypatch):
    monkeypatch.delenv("TEST_VLM_API_KEY", raising=False)
    with pytest.raises(BackendError, match="TEST_VLM_API_KEY"):
        NvidiaBackend(_endpoint("teacher"), _endpoint("judge"))


def test_designer_does_not_silently_drop_effort(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DESIGNER_HOME", str(tmp_path))
    dd = pytest.importorskip("data_designer.config")
    from vlm_curator.nvidia import _recipe

    monkeypatch.setattr(dd, "ChatCompletionInferenceParams", Mock(model_fields={}))
    request = Request("teacher", "solve", "question", (), Solution, reasoning_effort="high")
    with pytest.raises(EndpointError, match="reasoning_effort"):
        _recipe(request, _endpoint("teacher"))


@pytest.mark.parametrize("curator", [False, True], ids=["designer", "curator"])
def test_native_sdk_request(monkeypatch, tmp_path, curator):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATA_DESIGNER_HOME", str(tmp_path))
    monkeypatch.setenv("TEST_VLM_API_KEY", "placeholder")
    pytest.importorskip("data_designer.interface")
    if curator:
        if sys.platform != "linux":
            pytest.skip("NeMo Curator requires Linux")
        pytest.importorskip("nemo_curator")
    import httpx
    from data_designer.engine.utils import token_counting

    # Preview statistics would otherwise download tiktoken's vocabulary on first use.
    tokenizer = Mock()
    tokenizer.encode.return_value = [1]
    monkeypatch.setattr(token_counting, "get_cl100k_base_tokenizer", lambda: tokenizer)
    posts = []
    solution = {
        "answerable": True,
        "answer": "5개",
        "explanation": "17개에서 12개를 빼면 5개다.",
        "evidence": [{"image_index": 1, "fact": "12개"}, {"image_index": 2, "fact": "17개"}],
    }
    review = {"visual": True, "logic": True, "coverage": True, "reason": "확인했다."}
    coverage = {
        "checks": [
            {
                "condition_id": 1,
                "visible": True,
                "covered": True,
                "position_matches": True,
                "quote": "왼쪽에 빨간 원",
            }
        ],
        "reason": "위치와 색이 일치한다.",
    }

    async def respond(self, request, **kwargs):
        posts.append(request)
        answer = f"```json\n{json.dumps(expected)}\n```"
        message = {"role": "assistant", "content": answer}
        return httpx.Response(
            200,
            request=request,
            json={
                "model": "test",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 10, "total_tokens": 22},
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", respond)
    backend = NvidiaBackend(_endpoint("teacher"), _endpoint("judge"), curator=curator)
    urls = ("data:image/png;base64,eA==", "https://example.org/images?id=42")
    for role, operation, images, schema, expected, effort in [
        ("teacher", "solve", urls, Solution, solution, "xhigh"),
        ("judge", "judge_caption", urls[:1], Review, review, None),
        (
            "judge",
            "judge_solution",
            urls,
            StandaloneReview,
            review | {"standalone": True, "source_mention": ""},
            "low",
        ),
        ("judge", "judge_conditions", urls, ConditionReview, coverage, None),
    ]:
        prompt = "그대로 전달 {{ untrusted }}."
        request = Request(
            role=role,
            operation=operation,
            prompt=prompt,
            images=images,
            schema=schema,
            reasoning_effort=effort,
        )
        assert backend.generate(request) == expected
        assert len(posts) == 1
        post = posts.pop()
        assert str(post.url) == f"http://127.0.0.1:9000/{role}/v1/chat/completions"
        assert post.headers["Authorization"] == "Bearer placeholder"
        payload = json.loads(post.content)
        assert payload["model"] == f"test-{role}"
        if effort is None:
            assert "reasoning_effort" not in payload
        else:
            assert payload["reasoning_effort"] == effort
        blocks = payload["messages"][-1]["content"]
        assert [block["image_url"]["url"] for block in blocks[:-1]] == list(images)
        assert prompt in blocks[-1]["text"]
        assert "response_schema" in blocks[-1]["text"]


def test_designer_handles_ten_concurrent_jobs(monkeypatch, tmp_path):
    """Ten outstanding HTTP requests on the SDK's shared asynchronous event loop."""
    import asyncio

    from vlm_curator.config import Config
    from vlm_curator.pipeline.runner import run

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATA_DESIGNER_HOME", str(tmp_path))
    pytest.importorskip("data_designer.interface")
    import httpx
    from data_designer.engine.utils import token_counting

    tokenizer = Mock()
    tokenizer.encode.return_value = [1]
    monkeypatch.setattr(token_counting, "get_cl100k_base_tokenizer", lambda: tokenizer)
    cfg = Config(teacher=_endpoint("teacher"), judge=_endpoint("judge"))
    cfg.teacher.api_key_env = cfg.judge.api_key_env = ""
    cfg.pipeline.backend = "designer"
    cfg.pipeline.sft = False
    cfg.pipeline.captions = ["short"]
    manifest = tmp_path / "input.jsonl"
    manifest.write_text(
        "".join(
            json.dumps({"sample_id": str(i), "images": [f"https://example.org/{i}.png"]}) + "\n"
            for i in range(10)
        )
    )
    roles = []
    ready = asyncio.Event()

    async def respond(self, request, **kwargs):
        role = json.loads(request.content)["model"]
        roles.append(role)
        if role == "test-teacher":
            if len(roles) == 10:
                ready.set()
            await asyncio.wait_for(ready.wait(), timeout=10)
            payload = {"text": "An example image."}
        else:
            payload = {"visual": True, "logic": True, "coverage": True, "reason": "OK"}
        message = {"role": "assistant", "content": f"```json\n{json.dumps(payload)}\n```"}
        return httpx.Response(
            200,
            request=request,
            json={
                "model": role,
                "choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 10, "total_tokens": 22},
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", respond)
    assert run(cfg, manifest, tmp_path / "out")["counts"] == {"accepted": 10}
    assert roles == ["test-teacher"] * 10 + ["test-judge"] * 10
