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
            if len(req.images) == 2:
                return {"text": "The first rectangle is blue and the second is red."}
            color = "blue" if "private-fact-1" in req.prompt else "red"
            return {"text": f"A {color} rectangle."}
        if req.operation == "judge_conditions":
            colors = (
                ["blue", "red"]
                if len(req.images) == 2
                else ["blue" if "private-fact-1" in req.prompt else "red"]
            )
            checks = [
                dict(visible=True, covered=True, position_matches=True, condition_id=i, quote=color)
                for i, color in enumerate(colors, start=1)
            ]
            return {"checks": checks, "reason": "private-review"}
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
    ds = create(tmp_path / "풀이", kind="sft")
    row = dict(
        sample_id="Remote-B",
        images=["https://example.com/x.png?token=private-url"],
        question="How many?",
        gold_answer="private-answer",
        answer_aliases=["3"],
        hints=["private-hint"],
    )
    ds.manifest("train").write_text(json.dumps(row) + "\n")
    return ds


@pytest.fixture
def caption_ds(tmp_path):
    ds = create(tmp_path / "캡션", kind="caption")
    images = ["images/left.png", "images/right.png"]
    for ref, color in zip(images, ["blue", "red"], strict=True):
        Image.new("RGB", (5, 6), color).save(ds.data / ref)
    facts = [
        dict(image_index=i, fact=f"private-fact-{i}", bbox=[0.1, 0.2, 0.9, 0.8]) for i in (1, 2)
    ]
    samples = [
        dict(sample_id="Pair-A", images=images, compare=True, caption_conditions=facts),
        dict(sample_id="Single-1", images=images[:1], caption_conditions=facts[:1]),
        dict(
            sample_id="Single-2",
            images=images[1:],
            caption_conditions=[facts[1] | {"image_index": 1}],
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


def activate_blind(ds):
    registry = Registry(ds)
    cfg = ds.config()
    cfg.pipeline.conditioning = "blind"
    if not cfg.pipeline.sft:
        cfg.pipeline.captions = ["short", "comparative"]
    registry.publish("blind", Prompts(conditioning="blind"), {}, config=cfg)
    registry.activate("blind")


def test_train_preview_uses_selected_version_for_caption_kind_and_conditions(caption_ds, script):
    ds = caption_ds
    activate_blind(ds)
    from vlm_curator.monitor.recipes import describe

    assert describe(ds)["task"]["conditioning"] == "blind"
    assert describe(ds, "base")["task"]["captions"] == ["dense", "comparative"]
    assert describe(ds, "base")["task"]["conditioning"] == "reference"
    assert trials.choices(ds, None, q="single-1")["items"][0]["kind"] == "short"
    selected = select(ds, q="single-1", kind="dense", version="base")
    result = trials.compare(ds, *Registry(ds).load("base"), **selected, baseline=True)
    assert result["kind"] == "dense"
    assert result["before"]["status"] == result["after"]["status"] == "accepted"
    assert all("private-fact-1" in r.prompt for r in script.calls if r.operation == "caption")
    assert "private-" not in json.dumps(result)


def test_blind_selection_detects_changes_to_hidden_references(ds, script):
    activate_blind(ds)
    selected = select(ds)
    source = ds.manifest("train")
    source.write_text(source.read_text().replace("private-hint", "changed"))
    with pytest.raises(FileNotFoundError):
        trials.compare(ds, *Registry(ds).load("base"), **selected)
    assert not script.calls


def test_preview_offers_only_the_datasets_task_and_keeps_image_pair_together(
    ds, caption_ds, script
):
    assert not trials.choices(ds, None, kind="caption")["items"]
    assert not trials.choices(caption_ds, None, kind="sft")["items"]
    (item,) = trials.choices(caption_ds, None, q="pair", kind="caption")["items"]
    assert item["kind"] == "comparative" and item["images"] == 2
    selected = select(caption_ds, q="pair")
    with pytest.raises(ValueError, match="disabled"):
        trials.compare(caption_ds, *Registry(ds).load(), **selected)
    assert not script.calls
    result = trials.compare(caption_ds, *Registry(caption_ds).load(), **selected)
    assert result["images"] == [True, True] and result["after"]["status"] == "accepted"
    assert [r.operation for r in script.calls] == ["caption", "judge_caption", "judge_conditions"]
    assert all(len(r.images) == 2 for r in script.calls)
    assert all(f"private-fact-{i}" in script.calls[0].prompt for i in (1, 2))
    assert "private-fact" not in script.calls[1].prompt
    assert "private-" not in json.dumps(result)


def test_exact_single_image_choice_and_checks(caption_ds, script):
    ds = caption_ds
    page = trials.choices(ds, None, q="SINGLE", kind="dense", limit=1)
    assert page["more"] and "private-" not in json.dumps(page)
    selected = select(ds, q="single", kind="dense", offset=1)
    assert page["items"][0]["id"] != selected["job_id"]
    assert not trials.choices(ds, None, q="single", kind="dense", offset=1)["more"]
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


def test_draft_auto_profile_matches_generation_without_duplicating_choices(ds, script):
    source = ds.manifest("train")
    template = json.loads(source.read_text())
    source.write_text(
        "".join(
            json.dumps(template | {"sample_id": f"row-{i}", "question": f"Count in row {i}?"})
            + "\n"
            for i in range(12)
        )
    )
    choices = trials.choices(ds, None)["items"]
    assert len(choices) == 12 and all(choice["profile"] is None for choice in choices)
    cfg = ds.config()
    cfg.pipeline.profiles = [
        Profile(name=effort, language="en", reasoning_effort=effort) for effort in ("low", "high")
    ]
    prompts = Prompts.from_settings(cfg.pipeline)
    runner.run(cfg, source, ds.runs / "configured", backend=script, prompts=prompts)
    saved = trials.choices(ds, "configured")["items"]
    assert len(saved) == 12 and {item["profile"] for item in saved} == {"low", "high"}
    script.calls.clear()
    for original, final in zip(choices, saved, strict=True):
        assert original["sample_id"] == final["sample_id"]
        result = trials.compare(
            ds,
            cfg,
            prompts,
            run=None,
            job_id=original["id"],
            sample_id=original["sample_id"],
            profile=None,
        )
        assert result["after"]["profile"] == final["profile"]
        assert script.calls[-2].reasoning_effort == final["profile"]
    assert len(script.calls) == 2 * len(choices)


@pytest.mark.parametrize("accepted", [True, False])
def test_reuses_checkpoint_result_without_changing_it(ds, script, accepted):
    path = ds.runs / "finished"
    cfg, prompts = Registry(ds).load()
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


def test_stale_inputs_and_wrong_sample_refused_before_inference(caption_ds, script):
    ds = caption_ds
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


def test_search_and_thumbnail_do_not_decode_unrelated_images(caption_ds, script):
    ds = caption_ds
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
