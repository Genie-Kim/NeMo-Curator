import json
from pathlib import Path
from threading import Barrier, Lock

import pytest

from vlm_curator.backend import BackendError
from vlm_curator.cli import main
from vlm_curator.compare import compare
from vlm_curator.config import Config, OpenAIModel
from vlm_curator.pipeline.runner import run, validate

ROOT = Path(__file__).parents[1]
PAIR = {
    "sample_id": "pair",
    "images": ["https://example.org/a.png", "https://example.org/b.png"],
    "question": "Compare the counts.",
    "gold_answer": "LABEL",
    "answer_aliases": ["5"],
    "requires_both": True,
}
EVIDENCE = [{"image_index": 1, "fact": "12"}, {"image_index": 2, "fact": "17"}]
SOLUTION = dict(answerable=True, evidence=EVIDENCE, explanation="17 - 12 = 5", answer="5")
REVIEW = dict(visual=True, logic=True, coverage=True, reason="verified")


def manifest(tmp_path, *rows):
    path = tmp_path / "in.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    return path


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


@pytest.fixture()
def cfg():
    config = Config.load(ROOT / "configs/local.toml")
    config.pipeline.captions = []
    return config


class Stub:
    def __init__(self):
        self.calls = []

    def generate(self, request):
        self.calls.append(request)
        if request.role == "judge":
            return REVIEW
        return SOLUTION if request.operation == "solve" else {"text": "A chart."}


def test_pair_pipeline_judge_and_gold_separation(cfg, tmp_path):
    class Scripted(Stub):
        def generate(self, request):
            super().generate(request)
            return next(self.results)

    backend = Scripted()
    backend.results = iter([SOLUTION, REVIEW])
    out = tmp_path / "out"
    summary = run(cfg, manifest(tmp_path, PAIR), out, backend=backend)
    assert summary["counts"] == {"accepted": 1}
    assert not summary["rejection_reasons"]
    assert [r.operation for r in backend.calls] == ["solve", "judge_solution"]
    for req in backend.calls:
        assert req.images == tuple(PAIR["images"])
        assert "LABEL" not in req.prompt
    assert "17 - 12" in backend.calls[-1].prompt
    (row,) = records(out / "sft.jsonl")
    assert "verified" not in str(row) and "LABEL" not in str(row)
    assert row["messages"][-1]["content"] == "17 - 12 = 5\n5"
    assert summary["by_kind"]["sft"]["visual_failures"] == 0


def test_ten_workers_in_parallel_and_ordered_export(cfg, tmp_path):
    class Meter(Stub):
        first_ten = Barrier(10, timeout=10)
        lock = Lock()
        busy = peak = started = 0

        def generate(self, request):
            with self.lock:
                self.busy += 1
                self.started += 1
                first = self.started <= 10
                self.peak = max(self.peak, self.busy)
            if first:
                self.first_ten.wait()
            with self.lock:
                self.busy -= 1
            return super().generate(request)

    backend = Meter()
    rows = [PAIR | {"sample_id": str(i), "question": f"Q{i}"} for i in range(37)]
    out = tmp_path / "out"
    result = run(cfg, manifest(tmp_path, *rows), out, backend=backend)
    assert result["counts"]["accepted"] == 37
    assert backend.peak == 10
    assert len(backend.calls) == 74
    assert [s["sample_id"] for s in records(out / "sft.jsonl")] == [str(i) for i in range(37)]


def test_caption_only_dedup_and_positions(tmp_path):
    cfg = Config.load(ROOT / "configs/local.toml")
    cfg.pipeline.sft = False
    cfg.pipeline.captions = ["dense", "comparative"]
    out = tmp_path / "out"
    backend = Stub()
    reverse = PAIR | {"sample_id": "rev", "images": PAIR["images"][::-1]}
    image_only = {"sample_id": "one", "images": PAIR["images"][:1]}
    path = manifest(tmp_path, PAIR, reverse, image_only, image_only | {"sample_id": "duplicate"})
    summary = run(cfg, path, out, backend=backend)
    assert summary["counts"] == {"accepted": 3}
    assert summary["duplicates"] == 1
    assert not records(out / "sft.jsonl")
    assert len(backend.calls) == 6
    captions = records(out / "pretrain.jsonl")
    assert [c["images"] for c in captions if c["kind"] == "comparative"] == [
        PAIR["images"],
        reverse["images"],
    ]
    for req in backend.calls:
        if "caption" in req.operation:
            assert "LABEL" not in req.prompt and PAIR["question"] not in req.prompt


@pytest.mark.parametrize("sft", [True, False])
def test_judge_veto_ends_the_sample_without_regeneration(cfg, tmp_path, sft):
    class Reject(Stub):
        def generate(self, request):
            if request.role == "judge":
                return REVIEW | {"logic": False}
            return super().generate(request)

    cfg.pipeline.sft = sft
    cfg.pipeline.captions = [] if sft else ["comparative"]
    out = tmp_path / "out"
    result = run(cfg, manifest(tmp_path, PAIR), out, backend=Reject())
    assert result["counts"] == {"rejected": 1}
    assert result["rejection_reasons"] == {"judge_rejected": 1}
    assert len(records(out / "audit.jsonl")[0]["attempts"]) == 1
    for name in ("sft", "pretrain", "failed"):
        assert not records(out / f"{name}.jsonl")


def test_resume_only_failed_preserves_other_results(cfg, tmp_path):
    class Flaky(Stub):
        def generate(self, request):
            if request.operation == "solve" and "Second?" in request.prompt:
                raise BackendError("temporary")
            return super().generate(request)

    out = tmp_path / "out"
    path = manifest(tmp_path, PAIR, PAIR | {"sample_id": "second", "question": "Second?"})
    result = run(cfg, path, out, backend=Flaky())
    assert result["counts"] == {"accepted": 1, "failed": 1}
    assert records(out / "failed.jsonl")[0]["error"] == "temporary"
    backend = Stub()
    with pytest.raises(ValueError, match="not empty"):
        run(cfg, path, out, backend=backend)
    cfg.pipeline.workers = 1
    result = run(cfg, path, out, resume=True, backend=backend)
    assert result["counts"] == {"accepted": 2}
    assert [r.operation for r in backend.calls] == ["solve", "judge_solution"]
    assert "Second?" in backend.calls[0].prompt
    run(cfg, path, out, resume=True, backend=backend)
    assert len(backend.calls) == 2 and not records(out / "failed.jsonl")
    assert len(records(out / "sft.jsonl")) == 2
    cfg.teacher.model = "another-model"
    with pytest.raises(ValueError, match="changed"):
        run(cfg, path, out, resume=True, backend=backend)


@pytest.mark.parametrize(
    ("node", "judge_changed"),
    [("solve", False), ("caption", False), ("judge_solution", True), ("judge_caption", True)],
)
def test_compare_distinguishes_teacher_and_judge_overrides(cfg, tmp_path, node, judge_changed):
    if "caption" in node:
        cfg.pipeline.sft = False
        cfg.pipeline.captions = ["comparative"]
    source = manifest(tmp_path, PAIR)
    a, b = tmp_path / "base", tmp_path / "variant"
    run(cfg, source, a, backend=Stub())
    cfg.pipeline.node_models[node] = OpenAIModel(model="alternate", temperature=0, max_tokens=500)
    run(cfg, source, b, backend=Stub())
    report = compare(a, b)
    assert report["config_changed"] and not report["changed_prompts"]
    assert report["judge_changed"] is judge_changed


def test_prompt_edits_require_new_run_and_are_comparable(cfg, tmp_path):
    class Sensitive(Stub):
        def generate(self, request):
            if request.operation == "solve" and "variant" not in request.prompt:
                return SOLUTION | {"evidence": EVIDENCE[:1]}
            return super().generate(request)

    a, b = tmp_path / "a", tmp_path / "b"
    path = manifest(tmp_path, PAIR)
    cfg.pipeline.prompt_dir = tmp_path / "prompts"
    assert main(["prompts", "--output", str(cfg.pipeline.prompt_dir)]) == 0
    result = run(cfg, path, a, backend=Sensitive())
    assert result["rejection_reasons"]["missing_evidence"] == 1
    (cfg.pipeline.prompt_dir / "solve.txt").write_text("variant: $question")
    with pytest.raises(ValueError, match="changed"):
        run(cfg, path, a, resume=True, backend=Sensitive())
    run(cfg, path, b, backend=Sensitive())
    report = compare(a, b, tmp_path / "changes.jsonl")
    assert report["changed_prompts"] == ["solve"]
    assert report["judge_changed"] is False
    assert report["by_kind"]["sft"]["gained"] == 1
    assert records(tmp_path / "changes.jsonl")[0]["baseline"]["status"] == "rejected"
    assert main(["compare", str(a), str(b)]) == 0


@pytest.mark.parametrize(
    "change",
    [
        {"sample_id": "pair"},
        {"images": []},
        {"images": ["x", "y", "z"]},
        {"images": PAIR["images"][:1]},
        {"gold_answer": "wrong"},
        {"split": "test"},
        {"images": ["file:///test.jpg"] * 2},
        {"images": ["missing.jpg"] * 2},
    ],
)
def test_invalid_manifest_fails_before_model_call(change, cfg, tmp_path):
    path = manifest(tmp_path, PAIR, PAIR | {"sample_id": "second"} | change)
    backend = Stub()
    with pytest.raises(ValueError, match="in.jsonl:2"):
        run(cfg, path, tmp_path / "out", backend=backend)
    assert not backend.calls
    assert validate(cfg, path, limit=1)["rows"] == 1


def test_revalidate_local_images_and_separate_source_splits(cfg, tmp_path):
    path = manifest(
        tmp_path,
        PAIR | {"source_id": "doc"},
        PAIR
        | {
            "sample_id": "2",
            "images": ["https://test/a", "https://test/b"],
            "split": "test",
            "source_id": "doc",
        },
    )
    with pytest.raises(ValueError, match="source"):
        validate(cfg, path)
    (tmp_path / "a.png").write_bytes((ROOT / "examples/images/a.png").read_bytes())
    path = manifest(tmp_path, PAIR | {"images": ["a.png", PAIR["images"][1]]})
    backend = Stub()
    run(cfg, path, tmp_path / "out", backend=backend)
    assert backend.calls[0].images[0].startswith("data:image/png;base64,")
    (tmp_path / "a.png").write_bytes((ROOT / "examples/images/b.png").read_bytes())
    with pytest.raises(ValueError, match="changed"):
        run(cfg, path, tmp_path / "out", resume=True, backend=backend)


def test_failure_limit_stops_and_resume_allows_timeout_changes(cfg, tmp_path):
    class Unavailable:
        def generate(self, request):
            raise BackendError("server down")

    cfg.pipeline.failure_limit = 2
    cfg.pipeline.workers = 1
    rows = [PAIR | {"sample_id": str(i), "question": f"Q{i}"} for i in range(6)]
    path = manifest(tmp_path, *rows)
    out = tmp_path / "out"
    with pytest.raises(BackendError, match="consecutive failures"):
        run(cfg, path, out, backend=Unavailable())
    assert len(records(out / "failed.jsonl")) == 2
    assert [r["status"] for r in records(out / "audit.jsonl")] == ["failed"] * 2 + ["pending"] * 4
    cfg.teacher.timeout = 300
    cfg.teacher.retries = 3
    assert run(cfg, path, out, backend=Stub(), resume=True)["counts"] == {"accepted": 6}


def test_interrupt_persists_finished_work(cfg, tmp_path):
    def stop(done, total):
        assert done == 1 and total == 2
        raise KeyboardInterrupt

    cfg.pipeline.workers = 1
    out = tmp_path / "out"
    path = manifest(tmp_path, PAIR, PAIR | {"sample_id": "b", "question": "Second?"})
    with pytest.raises(KeyboardInterrupt):
        run(cfg, path, out, backend=Stub(), progress=stop)
    assert [r["status"] for r in records(out / "audit.jsonl")] == ["accepted", "pending"]
    backend = Stub()
    run(cfg, path, out, backend=backend, resume=True)
    assert len(backend.calls) == 2
    assert "Second?" in backend.calls[0].prompt


def test_cli_auth_error_stops_entire_run(tmp_path, monkeypatch, capsys):
    import httpx

    def unauthorized(*args, **kwargs):
        return httpx.Response(401, text="private")

    monkeypatch.setattr(httpx.Client, "post", unauthorized)
    out = tmp_path / "out"
    args = [
        "--input",
        str(ROOT / "examples/samples.jsonl"),
        "--config",
        str(ROOT / "configs/local.toml"),
    ]
    assert main(["validate", *args]) == 0
    assert main(["run", *args, "--workers", "1", "--output", str(out)]) == 2
    assert "HTTP 401" in capsys.readouterr().err
    assert [r["status"] for r in records(out / "audit.jsonl")] == ["failed", "pending"]
    assert "private" not in (out / "failed.jsonl").read_text()


def test_truncated_comparison_is_not_published(cfg, tmp_path):
    out = tmp_path / "out"
    run(cfg, manifest(tmp_path, PAIR), out, backend=Stub())
    (out / "audit.jsonl").write_text("")
    dest = tmp_path / "diff.jsonl"
    with pytest.raises(ValueError, match="Incomplete"):
        compare(out, out, dest)
    assert not dest.exists()


def test_export_deduplicates_standalone_final_answer(cfg, tmp_path):
    class Repeated(Stub):
        def generate(self, request):
            if request.role == "teacher":
                return SOLUTION | {"explanation": "17 - 12 = 5\n5"}
            return REVIEW

    out = tmp_path / "repeat"
    run(cfg, manifest(tmp_path, PAIR), out, backend=Repeated())
    (row,) = records(out / "sft.jsonl")
    assert row["messages"][1]["content"] == "17 - 12 = 5\n5"


@pytest.mark.parametrize("sft", [True, False])
def test_one_scheduled_pipeline_per_sample_even_with_profiles_and_rollouts(
    cfg, sft, tmp_path, monkeypatch
):
    from collections import Counter

    from vlm_curator.config import PipelineSettings
    from vlm_curator.pipeline.inference import Generator

    op = "solve" if sft else "caption"
    judge = "judge_solution" if sft else "judge_caption"
    cfg.pipeline = PipelineSettings(
        sft=sft,
        workers=10,
        profiles=[{"name": name, "language": "en"} for name in ("a", "b", "c")],
        rollouts=[dict(input=op, output=op, count=3, rubrics=[dict(kind="length", min_chars=1)])],
    )
    rows = [
        PAIR | {"sample_id": str(i), "images": [f"https://example.org/{i}.png", PAIR["images"][1]]}
        for i in range(12)
    ]
    path = manifest(tmp_path, *rows)
    out = tmp_path / "count"
    scheduled = []
    original = Generator.run

    def track(self, job, *args, **kwargs):
        scheduled.append(job.sample.sample_id)
        assert job.profile and len(job.image_ids) == len(job.sample.images) == 2
        return original(self, job, *args, **kwargs)

    class English(Stub):
        def generate(self, request):
            data = super().generate(request)
            return (
                data | {"explanation": "The difference is five."}
                if request.operation == "solve"
                else data
            )

    monkeypatch.setattr(Generator, "run", track)
    backend = English()
    summary = run(cfg, path, out, backend=backend)
    run(cfg, path, out, backend=backend, resume=True)
    assert summary["counts"] == {"accepted": len(rows)}
    assert Counter(scheduled) == Counter(row["sample_id"] for row in rows)
    assert Counter(req.operation for req in backend.calls) == {op: 36, judge: 12}
    audit = records(out / "audit.jsonl")
    assert len(audit) == len(rows)
    assert all(
        len(row["attempts"]) == 1 and len(row["rollout_ranges"][0]["rollouts"]) == 3
        for row in audit
    )


@pytest.mark.parametrize("sft", [True, False])
def test_wrong_task_row_aborts_entire_plan_before_inference(cfg, sft, tmp_path):
    from vlm_curator.config import PipelineSettings

    cfg.pipeline = PipelineSettings(sft=sft, captions=[] if sft else ["comparative"])
    invalid = {"sample_id": "bad", "images": PAIR["images"][:1]}
    backend = Stub()
    with pytest.raises(ValueError, match="in.jsonl:2"):
        run(cfg, manifest(tmp_path, PAIR, invalid), tmp_path / "invalid", backend=backend)
    assert not backend.calls and not (tmp_path / "invalid/state.sqlite3").exists()
