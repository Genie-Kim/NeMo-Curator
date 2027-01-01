"""Exercise the CLI contract without consuming a Codex login or contacting a model."""

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from vlm_curator.backend import BackendError, EndpointError, Request
from vlm_curator.codex import CodexBackend
from vlm_curator.config import Config
from vlm_curator.pipeline.runner import validate
from vlm_curator.recipe import Caption

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs/codex-luna.toml"
REQUEST = Request(
    "teacher",
    "caption",
    "Describe both inputs.",
    ("data:image/png;base64,YQ==", "data:image/png;base64,Yg=="),
    Caption,
)


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setattr("vlm_curator.codex.shutil.which", lambda _: "/bin/codex")
    config = Config.load(CONFIG)
    return CodexBackend(config.teacher, config.judge)


def test_codex_isolation_and_attachment_order(backend, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "not-passed")
    paths = []

    def invoke(command, **kwargs):
        paths.append(Path(kwargs["cwd"]))
        assert command[command.index("--model") + 1] == "gpt-6-luna"
        assert command[command.index("--sandbox") + 1] == "read-only"
        assert "--ephemeral" in command and "--no-subagents" in command
        assert "OPENAI_API_KEY" not in kwargs["env"]
        assert kwargs["input"].endswith(REQUEST.prompt)
        refs = [Path(command[i + 1]) for i, key in enumerate(command) if key == "--image"]
        assert [img.read_bytes() for img in refs] == [b"a", b"b"]
        schema = Path(command[command.index("--output-schema") + 1])
        assert json.loads(schema.read_text()) == Caption.model_json_schema()
        Path(command[command.index("--output-last-message") + 1]).write_text('{"text":"검증"}')
        return subprocess.CompletedProcess(command, 0, stderr="model: gpt-6-luna")

    monkeypatch.setattr(subprocess, "run", invoke)
    for _ in range(2):
        assert backend.generate(REQUEST) == {"text": "검증"}
    assert paths[0] != paths[1] and all(not path.exists() for path in paths)


def test_codex_errors_protect_prompts(backend, monkeypatch):
    def fail(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, stderr="401 Unauthorized\nprivate-data")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(EndpointError, match="login") as exc:
        backend.generate(REQUEST)
    assert "private-data" not in str(exc.value)


def test_codex_request_effort_overrides_only_one_call(monkeypatch):
    monkeypatch.setattr("vlm_curator.codex.shutil.which", lambda _: "/bin/codex")
    config = Config.load(CONFIG)
    config.teacher.effort = "high"
    config.judge.effort = "low"
    backend = CodexBackend(config.teacher, config.judge)
    efforts = []

    def invoke(command, **kwargs):
        assert command.count("--effort") == 1
        efforts.append(command[command.index("--effort") + 1])
        Path(command[command.index("--output-last-message") + 1]).write_text('{"text":"OK"}')
        return subprocess.CompletedProcess(command, 0, stderr="")

    monkeypatch.setattr(subprocess, "run", invoke)
    judge = replace(REQUEST, role="judge", operation="judge_caption")
    backend.generate(replace(REQUEST, reasoning_effort="xhigh"))
    backend.generate(replace(judge, reasoning_effort="medium"))
    backend.generate(REQUEST)
    backend.generate(judge)
    assert efforts == ["xhigh", "medium", "high", "low"]


@pytest.mark.parametrize("error", ["wrong-model", "timeout", "invalid-json"])
def test_codex_does_not_fallback(backend, monkeypatch, error):
    def invoke(command, **kwargs):
        if error == "timeout":
            raise subprocess.TimeoutExpired("codex", 1)
        model = "test-other" if error == "wrong-model" else "gpt-6-luna"
        target = Path(command[command.index("--output-last-message") + 1])
        target.write_text("{}" if error == "invalid-json" else '{"text":"caption"}')
        return subprocess.CompletedProcess(command, 0, stderr=f"model: {model}")

    monkeypatch.setattr(subprocess, "run", invoke)
    with pytest.raises(BackendError):
        backend.generate(REQUEST)


def test_codex_manifest_plan(tmp_path):
    cfg = Config.load(CONFIG)
    plan = validate(cfg, ROOT / "examples/luna/samples.jsonl")
    assert plan["jobs"] == {"sft": 2}
    captions = Config.load(ROOT / "configs/codex-luna-captions.toml")
    assert validate(captions, ROOT / "examples/luna/samples.jsonl")["jobs"] == {
        "dense": 1,
        "comparative": 1,
    }
    cfg.pipeline.prompt_dir = ROOT / "examples/luna/prompts/v2"
    v2 = validate(cfg, ROOT / "examples/luna/samples.jsonl")
    assert plan["input_sha256"] == v2["input_sha256"]
    assert plan["prompt_sha256"] != v2["prompt_sha256"]
    manifest = tmp_path / "urls.jsonl"
    manifest.write_text('{"sample_id":"url","images":["https://example.org/a.png"]}')
    with pytest.raises(ValueError, match="local images"):
        validate(cfg, manifest)
