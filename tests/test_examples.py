"""Keep documented commands and wiki links working as the project evolves."""

import json
import re
import runpy
from pathlib import Path

import httpx

from vlm_curator.cli import main

ROOT = Path(__file__).parents[1]


def test_example_end_to_end_via_http_cli(monkeypatch, tmp_path, capsys):
    respond = runpy.run_path(str(ROOT / "examples/offline.py"))["respond"]

    def mock_send(self, request, **kwargs):
        assert request.url.host == "127.0.0.1"
        return respond(request)

    monkeypatch.setattr(httpx.Client, "send", mock_send)
    monkeypatch.chdir(ROOT)
    baseline = tmp_path / "v1"
    variant = tmp_path / "v2"
    prompts = tmp_path / "prompts"
    assert main(["prompts", "--output", str(prompts)]) == 0
    with (prompts / "solve.txt").open("a", encoding="utf-8") as f:
        f.write("각 원의 개수를 확인하라.")
    args = ["run", "--input", "examples/samples.jsonl", "--workers", "10"]
    assert main([*args, "--output", str(baseline)]) == 0
    assert main([*args, "--output", str(variant), "--prompt-dir", str(prompts)]) == 0
    assert main([*args, "--output", str(baseline), "--resume"]) == 0
    capsys.readouterr()
    assert main(["compare", str(baseline), str(variant)]) == 0
    assert json.loads(capsys.readouterr().out)["changed_prompts"] == ["solve"]
    rows = [json.loads(line) for line in (baseline / "sft.jsonl").read_text().splitlines()]
    assert [row["sample_id"] for row in rows] == ["pair-01", "single-01"]
    assert rows[1]["messages"][-1]["content"] == "3개"
    assert not (baseline / "pretrain.jsonl").read_bytes()


def test_wiki_links():
    pages = [
        ROOT / "README.md",
        ROOT / "AGENTS.md",
        ROOT / "datasets/README.md",
        *(ROOT / "docs").rglob("*.md"),
        *(ROOT / "examples").rglob("*.md"),
    ]
    for page in pages:
        for link in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
            if link.startswith(("http:", "https:")):
                continue
            path, _, fragment = link.partition("#")
            target = page.parent / path if path else page
            assert target.exists(), (page, link)
            if fragment and target.suffix == ".md":
                headings = re.findall(r"^#{1,6} (.+)$", target.read_text(encoding="utf-8"), re.M)
                anchors = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                assert fragment in anchors, (page, link)


def test_natural_luna_release_has_verified_provenance():
    from vlm_curator.leakage import measure

    base = ROOT / "examples/natural"

    def records(directory, name):
        return [json.loads(line) for line in (base / directory / name).read_text().splitlines()]

    sources = {}
    for directory in ("results", "quality-results"):
        path = base / directory
        stats = measure(path, path / "labels.jsonl")
        assert stats == json.loads((path / "leakage.json").read_text())
        assert stats["all"]["accepted"]["leaks"] == 0
        sources[directory] = {
            row["job_key"]: row
            for name in ("sft.jsonl", "pretrain.jsonl")
            for row in records(directory, name)
        }
    manifest = {s["sample_id"]: s for s in records(".", "samples.jsonl")}
    provenance = {p["job_key"]: p["source"] for p in records("training", "provenance.jsonl")}
    assert len(provenance) == 40
    seen = set()
    for name, n in (("sft.jsonl", 16), ("pretrain.jsonl", 24)):
        entries = records("training", name)
        assert len(entries) == n
        for row in entries:
            key = row["job_key"]
            assert key not in seen
            seen.add(key)
            assert row == sources[provenance[key]][key]
            assert all((base / image).is_file() for image in row["images"])
            if name == "sft.jsonl":
                src = manifest[row["sample_id"]]
                prompt, answer = row["messages"]
                assert prompt["content"][-1]["text"] == src["question"]
                assert answer["content"].splitlines()[-1] == src["gold_answer"]
    assert seen == provenance.keys()


def test_demo_workspaces_are_isolated_and_reproducible(tmp_path):
    from vlm_curator.datasets import Dataset
    from vlm_curator.optimizer import Experiment, SearchSettings

    module = runpy.run_path(str(ROOT / "datasets/create_examples.py"))
    build = module["build"]
    build(tmp_path)
    for name, task, cap in (
        ("diagram-sft", "solve", 9),
        ("image-caption", "caption", 13),
        ("document-sft", "solve", 9),
        ("document-caption", "caption", 13),
    ):
        ds = Dataset(tmp_path / name)
        assert ds.check_splits() == {"train": 1, "dev": 1, "holdout": 1}
        plan = Experiment(ds, task, SearchSettings()).execute(plan_only=True)
        assert plan["minimum_calls"] == cap
    marker = tmp_path / "diagram-sft/prompts/base/solve.txt"
    marker.write_text("local edit")
    build(tmp_path)
    assert marker.read_text() == "local edit"
    assert "local edit" not in (tmp_path / "document-sft/prompts/base/solve.txt").read_text()
