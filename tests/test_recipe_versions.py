"""Exercise the editor, CLI, and immutable per-dataset version store together."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from vlm_curator.cli import main
from vlm_curator.datasets import create
from vlm_curator.monitor.controller import ConflictError
from vlm_curator.monitor.recipes import Draft, activate, describe, publish, validated
from vlm_curator.optimizer.engine import Experiment, SearchSettings
from vlm_curator.optimizer.registry import Registry
from vlm_curator.optimizer.trials import Rubric
from vlm_curator.pipeline.manifest import digest


@pytest.fixture
def ds(tmp_path):
    return create(tmp_path / "수학")


def draft(ds, version=None):
    view = describe(ds, version)
    return Draft(**{key: view[key] for key in Draft.model_fields})


def test_save_preview_activate_and_rollback_are_dataset_local(ds, tmp_path, capsys):
    other = create(tmp_path / "사진", kind="caption")
    original = describe(ds)
    edit = draft(ds)
    edit.templates["solve"] += "\n근거로 사용한 식을 검산한다."
    edit.settings["pipeline"].update(workers=4, tolerance=0.5)
    edit.settings["teacher"].update(model="teacher-v2", temperature=0.2)
    edit.settings["judge"]["max_tokens"] = 1234
    config, prompts = validated(ds, edit)
    assert config.pipeline.workers == 4 and "검산한다" in prompts.templates["solve"]
    assert describe(ds) == original

    saved = publish(ds, edit, "검산.v1", "검산 추가")
    assert saved["revision"] != original["revision"]
    assert saved["active"] == "base" and saved["version"] == "검산.v1"
    entry = saved["versions"][-1]
    assert entry["parent"] == "base" and entry["source"] == "manual"
    assert entry["note"] == "검산 추가" and entry["created_at"] > 0
    assert other.config().pipeline.workers == 10 and len(describe(other)["versions"]) == 1

    active = activate(ds, "검산.v1", expected_active="base")
    assert active["version"] == active["active"] == "검산.v1"
    loaded, live = Registry(ds).load()
    assert loaded.pipeline.workers == 4 and loaded.pipeline.tolerance == 0.5
    assert loaded.teacher.model == "teacher-v2" and loaded.judge.max_tokens == 1234
    assert live.templates == prompts.templates
    assert main(["dataset", "activate", str(ds.root), "base"]) == 0
    assert json.loads(capsys.readouterr().out)["active"] == "base"
    assert describe(ds)["revision"] == original["revision"]


def test_settings_are_allowlisted_and_follow_current_connection_details(ds):
    edit = draft(ds)
    saved = publish(ds, edit, "v1")
    registry = Registry(ds)
    manifest = registry.metadata("v1")
    for key in ("api_key_env", "base_url", "backend", "image_root", "prompt_dir", "timeout"):
        assert key not in saved["settings"]["pipeline"]
        assert key not in manifest["settings"]["teacher"]
    path = ds.config_path
    path.write_text(
        path.read_text()
        .replace("teacher-vlm", "local-teacher")
        .replace("127.0.0.1:8000", "my-host:9999")
        .replace('api_key_env = ""', 'api_key_env = "PRIVATE_ENV"')
    )
    loaded, _ = registry.load("v1")
    assert loaded.teacher.model == "teacher-vlm"
    assert loaded.teacher.base_url == "http://my-host:9999/v1"
    assert loaded.teacher.api_key_env == "PRIVATE_ENV"
    assert "PRIVATE_ENV" not in json.dumps(describe(ds, "v1"))
    assert registry.load("base")[0].teacher.model == "local-teacher"


def test_first_profile_uses_preserved_language_variables_and_default_template(ds, capsys):
    (ds.prompts / "profile.txt").unlink()
    original = describe(ds)
    assert "profile" in original["fields"] and "profile" in original["templates"]
    assert "response_language" in original["fields"]["solve"]["optional"]
    publish(ds, draft(ds), "without-profile")
    edit = draft(ds, "without-profile")
    edit.settings["pipeline"]["profiles"] = [
        {"name": "en", "language": "en", "sft_length": {"min_chars": 10, "max_chars": 50}}
    ]
    edit.templates["profile"] += "\nUse plain language."
    saved = publish(ds, edit, "with-profile")
    loaded, prompts = Registry(ds).load(saved["version"])
    text = prompts.render(
        "solve",
        profile=loaded.pipeline.profiles[0],
        question="q",
        reference="a",
        image_count=1,
        requires_both=False,
        attempt=1,
    )
    assert "영어" in text and "질문과 같은 언어" not in text and "Use plain language." in text
    assert (
        main(["dataset", "check", str(ds.root), "--version", "with-profile", "--profile", "en"])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["version"] == "with-profile"


def test_codex_effort_single_pass_and_removing_seeded_profiles(tmp_path):
    source = tmp_path / "config.toml"
    source.write_text("""
[pipeline]
backend = "codex"
conditioning = "reference"
profile_mode = "sample"
profile_seed = 5
[[pipeline.profiles]]
name = "ko"
language = "ko"
[teacher]
model = "teacher"
[judge]
model = "judge"
""")
    ds = create(tmp_path / "test", config=source)
    edit = draft(ds)
    assert edit.settings["teacher"] == {"model": "teacher", "effort": "medium"}
    edit.settings["teacher"]["effort"] = "high"
    edit.settings["pipeline"]["profiles"] = []
    edit.templates["solve"] += "\n독립적으로 계산한다."
    publish(ds, edit, "no-profile")
    config, prompts = Registry(ds).load("no-profile")
    assert config.teacher.effort == "high"
    assert config.pipeline.profile_seed == 0 and not config.pipeline.profiles
    assert "계산한다" in prompts.templates["solve"]
    assert not any(name.startswith("retry_") for name in prompts.templates)
    edit.templates["judge_caption"] += "\n$conditions"
    with pytest.raises(ConflictError, match="judge_caption"):
        validated(ds, edit)


@pytest.mark.parametrize("name", ["base", "BASE", ".name", "../escape", "nested/dir", "a" * 81])
def test_reject_unsafe_version_names(ds, name):
    with pytest.raises(ConflictError):
        publish(ds, draft(ds), name)
    assert Registry(ds).list() == {"active": "base", "versions": ["base"]}


@pytest.mark.parametrize(
    "section, field, value",
    [
        ("teacher", "base_url", "http://PRIVATE"),
        ("judge", "api_key_env", "PRIVATE"),
        ("pipeline", "prompt_dir", "PRIVATE"),
        ("pipeline", "backend", "PRIVATE"),
        ("pipeline", "candidates", 2),
        ("pipeline", "blind_retry", True),
        ("pipeline", "sft", False),
        ("pipeline", "captions", ["dense"]),
        ("pipeline", "workers", 129),
        ("pipeline", "workers", True),
        ("pipeline", "tolerance", float("inf")),
        ("pipeline", "profiles", [{"name": "PRIVATE", "language": "xx"}]),
        ("teacher", "model", "--PRIVATE"),
        ("teacher", "temperature", 10),
    ],
)
def test_reject_unknown_and_invalid_settings_without_echo(ds, section, field, value):
    edit = draft(ds)
    edit.settings[section][field] = value
    with pytest.raises(ConflictError) as exc:
        publish(ds, edit, "bad")
    assert "PRIVATE" not in str(exc.value)
    assert not (Registry(ds).versions / "bad").exists()


def test_template_validation_and_blind_judge_barrier(ds):
    edit = draft(ds)
    edit.templates["judge_solution"] += "\n$reference $PRIVATE"
    with pytest.raises(ConflictError, match="judge_solution") as exc:
        validated(ds, edit)
    assert "PRIVATE" not in str(exc.value)
    edit = draft(ds)
    edit.templates["solve"] = "$question"
    with pytest.raises(ConflictError, match="reference"):
        validated(ds, edit)
    edit.templates["../../escaped"] = "unexpected"
    with pytest.raises(ConflictError):
        publish(ds, edit, "bad")
    assert not (ds.root / "escaped.txt").exists()


def test_stale_edits_name_collisions_and_concurrent_activation(ds):
    original = draft(ds)
    for name in ("v1", "v2"):
        publish(ds, original, name)
    with pytest.raises(ConflictError, match="존재"):
        publish(ds, original, "v1")
    with (ds.prompts / "solve.txt").open("a") as stream:
        stream.write("외부 수정")
    with pytest.raises(ConflictError, match="변경"):
        publish(ds, original, "v3")

    def race(name):
        try:
            return activate(ds, name, "base")["active"]
        except ConflictError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(race, ["v1", "v2"]))
    assert results.count(None) == 1 and Registry(ds).active in results
    with pytest.raises(ConflictError, match="활성 버전"):
        activate(ds, "base", expected_active="base")


@pytest.mark.parametrize("target", ["settings", "profile", "deleted_profile", "symlink"])
def test_reject_corrupted_snapshots_and_keep_active_pointer(ds, tmp_path, target):
    publish(ds, draft(ds), "v1")
    registry = Registry(ds)
    path = registry.versions / "v1"
    if target == "settings":
        meta = registry.metadata("v1")
        meta["settings"]["pipeline"]["workers"] = 2
        (path / "version.json").write_text(json.dumps(meta))
    elif target == "profile":
        (path / "profile.txt").write_text("changed inactive template")
    elif target == "deleted_profile":
        (path / "profile.txt").unlink()
    else:
        (path / "extra").symlink_to(tmp_path / "missing")
    with pytest.raises(ConflictError):
        activate(ds, "v1", "base")
    assert registry.active == "base"


def test_legacy_snapshot_preserves_optimizer_guidance(ds):
    registry = Registry(ds)
    _, prompts = registry.load()
    prompts.set_guidance({"solve": {"*": "Check positions."}})
    folder = registry.versions / "legacy"
    prompts.save(folder)
    (folder / "version.json").write_text(json.dumps({"prompt_sha256": digest(prompts.templates)}))
    edit = draft(ds, "legacy")
    edit.templates["solve"] += "\n추가 지시문"
    publish(ds, edit, "new")
    assert registry.load("new")[1].guidance == prompts.guidance
    edit.templates["guidance"] = '{"solve": {"missing-profile": "PRIVATE"}}'
    with pytest.raises(ConflictError, match="guidance"):
        validated(ds, edit)


def test_optimizer_preserves_complete_manual_recipe_outside_trial_scope(ds):
    for split in ("dev", "holdout"):
        row = {
            "sample_id": split,
            "images": [f"https://example.org/{split}.png"],
            "question": "원은 몇 개인가?",
            "gold_answer": "2",
        }
        ds.manifest(split).write_text(json.dumps(row) + "\n")
    edit = draft(ds)
    edit.settings["pipeline"].update(
        workers=3,
        rollouts=[dict(input="solve", output="solve", count=5, rubrics=[dict(kind="answer")])],
        profiles=[{"name": n, "language": "ko"} for n in ("one", "two")],
        node_models={"solve": {"model": "specialist", "temperature": 0.25, "max_tokens": 123}},
    )
    saved = publish(ds, edit, "manual")

    class Backend:
        def generate(self, req):
            if req.operation == "propose":
                return {"instruction": "Count circles."}
            if req.role == "teacher":
                text = "원 두 개가 보인다." if "Count circles." in req.prompt else "원 두 개다."
                return dict(
                    answerable=True,
                    evidence=[dict(image_index=1, fact=text)],
                    explanation=text,
                    answer="2",
                )
            return dict(
                visual=True,
                logic=True,
                coverage=True,
                standalone=True,
                source_mention="",
                reason="ok",
                rubric=dict.fromkeys(Rubric.model_fields, 4 if "보인다" in req.prompt else 2),
            )

    settings = SearchSettings(generations=1, population=1, max_calls=9)
    exp = Experiment(ds, "solve", settings, profile="one", version="manual")
    assert not exp.config.pipeline.rollouts
    result = exp.execute("tuned", backend=Backend())
    assert result["version"] == "tuned"
    tuned = describe(ds, "tuned")
    assert tuned["settings"] == saved["settings"]
    assert json.loads(tuned["templates"]["guidance"]) == {"solve": {"one": "Count circles."}}
