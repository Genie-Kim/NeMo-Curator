import json
from dataclasses import replace

import httpx
import pytest
from pydantic import BaseModel, ConfigDict

from vlm_curator.backend import BackendError, OpenAIBackend, Request
from vlm_curator.config import Endpoint


class Reply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str


IMAGES = ("data:image/png;base64,eA==", "https://example.org/b.png")
SOLVE = Request("teacher", "solve", "두 장을 비교하라.", IMAGES, Reply)


def endpoint(role, **overrides):
    return Endpoint(
        model=f"test-{role}",
        base_url=f"http://localhost:9000/{role}/v1",
        temperature=0.1,
        max_tokens=128,
        timeout=11,
        retries=2,
        **overrides,
    )


def completion(content='{"answer":"5개"}', finish="stop"):
    choice = {"message": {"content": content}, "finish_reason": finish}
    return httpx.Response(200, json={"choices": [choice]})


@pytest.fixture
def client(monkeypatch):
    sleeps = []
    monkeypatch.setattr("vlm_curator.backend.time.sleep", sleeps.append)
    clients = []

    def make(handler, **options):
        backend = OpenAIBackend(
            endpoint("teacher", **options),
            endpoint("judge"),
            transport=httpx.MockTransport(handler),
        )
        clients.append(backend)
        return backend

    yield make, sleeps
    for backend in clients:
        backend.close()


@pytest.mark.parametrize("mode", ["json_schema", "json_object", "prompt"])
def test_role_selection_and_image_order(client, monkeypatch, mode):
    make, _ = client
    monkeypatch.setenv("TEST_TEACHER_TOKEN", "teacher-token")
    posts = []

    def respond(post):
        posts.append(post)
        return completion('```json\n{"answer":"5개"}\n```')

    backend = make(respond, api_key_env="TEST_TEACHER_TOKEN", response_format=mode)
    assert backend.generate(SOLVE) == {"answer": "5개"}
    backend.generate(Request("judge", "judge_solution", "check", IMAGES, Reply))
    teacher, judge = posts
    assert teacher.url.path == "/teacher/v1/chat/completions"
    assert teacher.headers["Authorization"] == "Bearer teacher-token"
    assert teacher.extensions["timeout"]["read"] == 11
    assert judge.url.path == "/judge/v1/chat/completions"
    assert "Authorization" not in judge.headers
    assert json.loads(judge.content)["model"] == "test-judge"
    payload = json.loads(teacher.content)
    assert payload["model"] == "test-teacher"
    assert payload["temperature"] == 0.1
    assert payload["max_tokens"] == 128
    blocks = payload["messages"][0]["content"]
    assert tuple(block["image_url"]["url"] for block in blocks[:-1]) == IMAGES
    assert blocks[-1]["text"].startswith(SOLVE.prompt)
    if mode == "json_schema":
        fmt = payload["response_format"]
        assert fmt["type"] == "json_schema"
        assert fmt["json_schema"]["schema"] == Reply.model_json_schema()
    else:
        assert '"answer"' in blocks[-1]["text"]
        if mode == "prompt":
            assert "response_format" not in payload
        else:
            assert payload["response_format"] == {"type": "json_object"}


def test_missing_key_rejected_before_post(client, monkeypatch):
    make, _ = client
    monkeypatch.delenv("TEST_MISSING_KEY", raising=False)
    with pytest.raises(BackendError, match="TEST_MISSING_KEY"):
        make(lambda _: pytest.fail("unexpected request"), api_key_env="TEST_MISSING_KEY")


@pytest.mark.parametrize("role", ["teacher", "judge"])
def test_reasoning_effort_is_local_to_each_request(client, role):
    make, _ = client
    payloads = []

    def respond(post):
        payloads.append(json.loads(post.content))
        return completion()

    backend = make(respond)
    request = replace(
        SOLVE, role=role, operation="solve" if role == "teacher" else "judge_solution"
    )
    for effort in ("low", "medium", "high", "xhigh"):
        backend.generate(replace(request, reasoning_effort=effort))
        assert payloads[-1]["reasoning_effort"] == effort
    backend.generate(request)
    assert "reasoning_effort" not in payloads[-1]


def test_retries_transient_failures_and_honors_retry_after(client):
    make, sleeps = client
    attempts = iter([httpx.Response(429, headers={"Retry-After": "3"}), None, completion()])

    def respond(post):
        response = next(attempts)
        if response is None:
            raise httpx.ReadTimeout("private detail", request=post)
        return response

    assert make(respond).generate(SOLVE) == {"answer": "5개"}
    assert len(sleeps) == 2
    assert sleeps[0] == 3


@pytest.mark.parametrize(
    ("response", "retries"),
    [
        (httpx.Response(401, text="sensitive"), 0),
        (httpx.Response(503, text="sensitive"), 2),
        (httpx.Response(200, json={"choices": []}), 2),
        (completion("sensitive"), 2),
        (completion('{"wrong":"sensitive"}'), 2),
        (completion(finish="length"), 2),
        (completion(finish="content_filter"), 0),
    ],
)
def test_failure_retry_budget_and_redaction(client, response, retries):
    make, sleeps = client
    with pytest.raises(BackendError) as error:
        make(lambda _: response).generate(SOLVE)
    assert len(sleeps) == retries
    assert "sensitive" not in str(error.value)
    assert SOLVE.prompt not in str(error.value)
