"""Single-job previews use the real planner, reviews and exporter, with a scripted VLM."""

import json
from contextlib import nullcontext
from threading import Event

import pytest
from PIL import Image

from vlm_curator.datasets import create
from vlm_curator.monitor import trials
from vlm_curator.optimizer.registry import Registry
from vlm_curator.pipeline import runner
from vlm_curator.profiles import Profile
from vlm_curator.recipe import Prompts
from vlm_curator.workflow import default_workflow


class Script:
    def __init__(self):
        self.calls = []
        self.accept = True

    def generate(self, req):
        self.calls.append(req)
        if req.operation == "solve":
            text = "I count three dots." if "DRAFT" in req.prompt else "There are three dots."
            return dict(
                answerable=True,
                explanation=text,
                answer="3",
                evidence=[dict(image_index=1, fact="private-evidence")],
            )
        if req.operation == "caption":
            return {"text": "A red rectangle."}
        if req.operation == "judge_conditions":
            check = dict(
                visible=True, covered=True, position_matches=True, condition_id=1, quote="red"
            )
            return {"checks": [check], "reason": "private-review"}
        return dict(
            visual=True,
            logic=self.accept,
            coverage=True,
            reason="private-review",
            standalone=True,
            source_mention="",
        )


@pytest.fixture
def ds(tmp_path):
    ds = create(tmp_path / "데이터")
    images = ["images/left.png", "images/right.png"]
    for ref, color in zip(images, ["blue", "red"], strict=True):
        Image.new("RGB", (5, 6), color).save(ds.data / ref)
    samples = [
        dict(
            sample_id="Pair-A",
            images=images,
            compare=True,
            caption_conditions=[
                dict(image_index=i, fact=f"private-fact-{i}", bbox=[0.1, 0.2, 0.9, 0.8])
                for i in (1, 2)
            ],
        ),
        dict(
            sample_id="Remote-B",
            images=["https://example.com/x.png?token=private-url"],
            question="How many?",
            gold_answer="private-answer",
            answer_aliases=["3"],
            hints=["private-hint"],
        ),
    ]
    ds.manifest("train").write_text("".join(json.dumps(s) + "\n" for s in samples))
    return ds


@pytest.fixture
def script(monkeypatch):
    model = Script()
    monkeypatch.setattr(runner, "open_backend", lambda _: nullcontext(model))
    return model


def select(ds, run=None, **filters):
    job = trials.choices(ds, run, **filters)["items"][0]
    return dict(job_id=job["id"], sample_id=job["sample_id"], profile=job["profile"], run=run)


def test_preview_restores_a_branch_omitted_from_the_active_version(ds, script):
    registry = Registry(ds)
    config, prompts = registry.load()
    graph = default_workflow(config.pipeline)
    config.pipeline.workflow = graph.only("caption")
    registry.publish("captions", prompts, {"source": "manual"}, config=config)
    registry.activate("captions")
    choices = trials.choices(ds, None, kind="caption")
    assert choices["items"] and all(item["kind"] != "sft" for item in choices["items"])
    selected = select(ds, kind="sft")
    with pytest.raises(ValueError, match="disabled"):
        trials.compare(ds, config, prompts, **selected)
    assert not script.calls
    config.pipeline.workflow = graph
    result = trials.compare(ds, config, prompts, **selected)
    assert result["after"]["status"] == "accepted"


def test_exact_single_image_choice_and_checks(ds, script):
    page = trials.choices(ds, None, q="PAIR", kind="dense", limit=1)
    assert page["more"] and "private-" not in json.dumps(page)
    selected = select(ds, q="pair", kind="dense", offset=1)
    assert page["items"][0]["id"] != selected["job_id"]
    assert not trials.choices(ds, None, q="pair", kind="dense", offset=1)["more"]
    assert trials.test_image(ds, None, selected["job_id"], 0) == (
        (ds.data / "images/right.png").read_bytes(),
        "image/png",
    )
    with pytest.raises(FileNotFoundError):
        trials.test_image(ds, None, selected["job_id"], 1)
    result = trials.compare(ds, *Registry(ds).load(), **selected)
    assert result["before"] is None and result["source"] is None
    assert result["images"] == [True]
    assert result["after"]["status"] == "accepted"
    assert result["after"]["text"] == "A red rectangle."
    assert "private-" not in json.dumps(result) and "bbox" not in json.dumps(result)
    assert [r.operation for r in script.calls] == ["caption", "judge_caption", "judge_conditions"]
    assert len(script.calls[0].images) == 1
    assert (
        "private-fact-2" in script.calls[0].prompt
        and "private-fact-1" not in script.calls[0].prompt
    )
    assert "private-fact" not in script.calls[1].prompt
    assert list(ds.runs.iterdir()) == []


def test_opt_in_baseline_new_profile_and_private_annotations(ds, script):
    selected = select(ds, kind="sft")
    with pytest.raises(FileNotFoundError):
        trials.test_image(ds, None, selected["job_id"], 0)
    cfg = ds.config()
    cfg.pipeline.profiles = [
        Profile(name="other", language="ko"),
        Profile(name="new", language="en", reasoning_effort="high"),
    ]
    prompts = Prompts.from_settings(cfg.pipeline)
    prompts.templates["solve"] += "\nDRAFT"
    stages = []
    selected["profile"] = "new"
    result = trials.compare(
        ds,
        cfg,
        prompts,
        **selected,
        baseline=True,
        report=lambda stage, attempt: stages.append((stage, attempt)),
    )
    assert len(script.calls) == 4
    assert script.calls[0].images == script.calls[2].images
    assert script.calls[0].reasoning_effort is None
    assert script.calls[2].reasoning_effort == "high"
    assert "private-hint" in script.calls[2].prompt and "private-hint" not in script.calls[3].prompt
    assert result["source"] == "generated" and result["images"] == [False]
    assert result["before"]["text"] == "There are three dots.\n3"
    assert result["after"]["text"] == "I count three dots.\n3"
    assert result["after"]["profile"] == "new"
    assert ("baseline:solve", 1) in stages and ("judge_solution", 1) in stages
    assert "private-" not in json.dumps(result)
    assert not list(ds.runs.iterdir())


@pytest.mark.parametrize("accepted", [True, False])
def test_reuses_checkpoint_result_without_changing_it(ds, script, accepted):
    path = ds.runs / "finished"
    cfg, prompts = Registry(ds).load()
    cfg.pipeline.candidates = 1
    cfg.pipeline.captions = []
    cfg.teacher.model = "original-model"
    script.accept = accepted
    runner.run(cfg, ds.manifest("train"), path, backend=script, prompt_version="v-old")
    original = {p.name: p.read_bytes() for p in path.iterdir()}
    script.calls.clear()
    script.accept = True
    selected = select(ds, run="finished", q="remOte")
    assert selected["job_id"] == 1
    cfg.teacher.model = "test-model"
    prompts.templates["solve"] += "\nDRAFT"
    result = trials.compare(ds, cfg, prompts, baseline=True, **selected)
    assert len(script.calls) == 2
    assert result["before"]["version"] == "v-old" and result["before"]["model"] == "original-model"
    assert result["before"]["status"] == ("accepted" if accepted else "rejected")
    assert result["before"]["text"] == "There are three dots.\n3"
    assert result["source"] == "checkpoint" and result["after"]["model"] == "test-model"
    assert result["after"]["text"] == "I count three dots.\n3"
    assert "private-" not in json.dumps(result)
    assert {p.name: p.read_bytes() for p in path.iterdir()} == original


def test_stale_inputs_and_wrong_sample_refused_before_inference(ds, script):
    cfg, prompts = Registry(ds).load()
    stop = Event()
    stop.set()
    runner.run(cfg, ds.manifest("train"), ds.runs / "paused", stop=stop)
    train = select(ds, kind="comparative")
    saved = select(ds, run="paused", kind="comparative")
    with pytest.raises(ValueError):
        trials.compare(ds, cfg, prompts, **(saved | {"sample_id": "Remote-B"}))
    with pytest.raises(ValueError):
        trials.compare(ds, cfg, prompts, **(train | {"profile": "not-present"}))
    with pytest.raises(ValueError):
        trials.choices(ds, "../other")
    Image.new("RGB", (11, 10), "pink").save(ds.data / "images/right.png")
    for selection in (train, saved):
        with pytest.raises((FileNotFoundError, ValueError)):
            trials.compare(ds, cfg, prompts, **selection)
        with pytest.raises(FileNotFoundError):
            trials.test_image(ds, selection["run"], selection["job_id"], 1)
    assert not script.calls


def test_stop_during_baseline_skips_judge_and_draft(ds, script):
    stop = Event()

    def report(stage, attempt):
        if stage == "baseline:check":
            stop.set()

    result = trials.compare(
        ds, *Registry(ds).load(), **select(ds, kind="sft"), baseline=True, stop=stop, report=report
    )
    assert [r.operation for r in script.calls] == ["solve"]
    assert result["after"]["status"] == result["before"]["status"] == "pending"


def test_search_and_thumbnail_do_not_decode_unrelated_images(ds, script):
    source = ds.manifest("train")
    unrelated = json.dumps({"sample_id": "irrelevant", "images": ["absent.png"]})
    source.write_text(unrelated + "\n" + source.read_text())
    selected = select(ds, q="pair", kind="comparative")
    assert 0 < selected["job_id"] < 2**53
    assert (
        trials.test_image(ds, None, selected["job_id"], 1)[0]
        == (ds.data / "images/right.png").read_bytes()
    )
    source.write_text(source.read_text().replace("private-fact-1", "changed"))
    with pytest.raises(FileNotFoundError):
        trials.compare(ds, *Registry(ds).load(), **selected)
    assert not script.calls


def test_fatal_endpoint_error_is_not_reported_as_user_cancellation(ds, monkeypatch):
    from vlm_curator.backend import EndpointError

    class Offline:
        def generate(self, request):
            raise EndpointError("private-provider-message")

    monkeypatch.setattr(runner, "open_backend", lambda _: nullcontext(Offline()))
    with pytest.raises(EndpointError, match="Preview model unavailable"):
        trials.compare(ds, *Registry(ds).load(), **select(ds, kind="sft"))
