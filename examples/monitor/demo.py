"""Replay the public Luna fixtures locally through the real generation pipeline."""

import argparse
import base64
import json
import math
import shutil
import time
from contextlib import closing
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import httpx

from vlm_curator.backend import OpenAIBackend
from vlm_curator.datasets import Dataset, create, scaffold
from vlm_curator.pipeline.runner import run
from vlm_curator.recipe import Prompts

FIXTURES = Path(__file__).resolve().parents[1] / "natural"
WORKSPACES = {
    # Each subset reuses questions, annotations and local images from samples.jsonl.
    "멀티모달-QA": ("sft", ("",)),
    "수학23-SFT": ("sft", ("d-", "x-", "t-")),
    "이미지-캡션": ("caption", ("",)),
    "문서-OCR": ("sft", ("t-",)),
    "두-이미지-비교": ("caption", ("x-", "p-support")),
}


def replay_index() -> dict:
    records = {}
    for line in (FIXTURES / "results/audit.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        records[tuple(row["image_ids"]), row["kind"] == "sft"] = row
    return records


def completion(index: dict, payload: bytes, *, delay: float = 0, fail_label: bool = False):
    """Match candidates and reviews by content, independent of worker scheduling."""
    try:
        body = json.loads(payload)
        op = body["response_format"]["json_schema"]["name"]
        # A fresh retry receives the same public task, without a candidate.
        if op == "retry-solve":
            op = "solve"
        blocks = body["messages"][0]["content"]
        images = tuple(
            sha256(base64.b64decode(block["image_url"]["url"].split(",", 1)[1])).hexdigest()
            for block in blocks[:-1]
        )
        prompt = blocks[-1]["text"]
        if op == "score_rollout":
            # Fixed fixtures have no comparative ratings. Only exercise the score
            # transport and deterministic tie-breaking, never model quality.
            return 200, {"choices": [{"message": {"content": json.dumps({"score": 80})}}]}
        candidate = None
        if op not in {"solve", "caption"}:
            candidate = json.loads(prompt.rsplit("<candidate>", 1)[1].split("</candidate>", 1)[0])
        row = index[images, op == "solve" or (candidate is not None and "answer" in candidate)]
        if delay:
            time.sleep(delay * (0.7 + 0.8 * sha256(payload).digest()[0] / 255))
        if fail_label and op == "solve" and row["sample"]["sample_id"] == "t-label":
            return 503, {}
        # Replay only the original generation. Old fixtures may contain retries.
        record = row["attempts"][0]
        if op in ("solve", "caption"):
            reply = record["candidate"]
        else:
            if record["candidate"] != candidate:
                return 422, {"error": "No matching demo candidate"}
            # Offline replay cannot invent a rewrite or a missing review. Reuse the
            # candidate and reject conservatively if reordered checks lack a fixture.
            if op.startswith("rewrite-"):
                reply = record["candidate"]
            elif op == "judge_conditions":
                reply = record.get("condition_review") or dict(checks=[], reason="No demo review")
            else:
                reply = record.get("review") or dict(
                    visual=False,
                    logic=False,
                    coverage=False,
                    standalone=False,
                    source_mention="",
                    reason="No demo review",
                )
        return 200, {"choices": [{"message": {"content": json.dumps(reply)}}]}
    except (ValueError, LookupError, TypeError, AttributeError):
        return 422, {"error": "No matching demo fixture"}


def handler(index: dict, delay: float):
    class Replay(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if not 0 < length <= 4_000_000:
                self.send_error(413)
                return
            status, data = completion(index, self.rfile.read(length), delay=delay)
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    return Replay


def prepare(root: Path, port: int) -> None:
    """Refuse unrelated directories. Restarting the demo preserves all local runs."""
    root.mkdir(exist_ok=True, parents=True)
    marker = root / ".demo-port"
    if marker.is_file() and marker.read_text(encoding="utf-8") == str(port):
        return
    if any(root.iterdir()):
        raise ValueError("Choose an empty demo root or the original demo port")
    (root / ".gitignore").write_text("*\n", encoding="utf-8")
    config = scaffold.default_config()
    config.pipeline.workers = 3
    for role in ("teacher", "judge"):
        endpoint = getattr(config, role)
        endpoint.base_url = f"http://127.0.0.1:{port}/v1"
        endpoint.model = f"luna-replay-{role}"
        endpoint.retries = 0
    lines = (FIXTURES / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    with TemporaryDirectory(dir=root) as tmp:
        source = Path(tmp) / "source.toml"
        Prompts.from_settings(config.pipeline).save(source.parent / "prompts/base")
        source.write_text(scaffold.pipeline_toml(config), encoding="utf-8")
        for name, (kind, prefixes) in WORKSPACES.items():
            ds = create(root / name, kind=kind, config=source)
            with ds.manifest("train").open("w", encoding="utf-8") as stream:
                for line in lines:
                    sample = json.loads(line)
                    if sample["sample_id"].startswith(prefixes):
                        if kind == "sft":
                            sample.pop("caption_conditions", None)
                        else:
                            for key in (
                                "question",
                                "gold_answer",
                                "hints",
                                "answer_aliases",
                                "answer_only",
                            ):
                                sample.pop(key, None)
                        stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
                        for ref in sample["images"]:
                            shutil.copyfile(FIXTURES / ref, ds.data / ref)
    marker.write_text(str(port), encoding="utf-8")


def seed(root: Path, index: dict) -> None:
    for name in WORKSPACES:
        if name == "두-이미지-비교":
            continue  # Leave one workspace ready for its first run.
        ds = Dataset(root / name)
        output = ds.runs / "demo-01"
        if not output.exists():
            seed_run(ds, output, index, pause=name == "수학23-SFT", fail=name == "문서-OCR")


def seed_run(ds: Dataset, output: Path, index: dict, *, pause: bool, fail: bool) -> None:
    # Even if a config has been edited, this transport cannot contact a live model.
    def respond(request):
        status, data = completion(index, request.content, fail_label=fail)
        return httpx.Response(status, json=data)

    stop = Event()

    def progress(done, total):
        if pause and done >= total // 3:
            stop.set()

    config = ds.config()
    transport = httpx.MockTransport(respond)
    with closing(OpenAIBackend(config.teacher, config.judge, transport=transport)) as backend:
        result = run(
            config,
            ds.manifest("train"),
            output,
            backend=backend,
            stop=stop,
            progress=progress,
            prompt_version="base",
        )
        print(ds.root.name, result["counts"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".monitor-demo"))
    parser.add_argument("--port", type=int, default=8317)
    parser.add_argument("--seed", action="store_true", help="Precompute example runs offline")
    parser.add_argument("--delay", type=float, default=1, help="Latency multiplier (0 disables)")
    args = parser.parse_args()
    if not math.isfinite(args.delay) or args.delay < 0 or not 1 <= args.port <= 65535:
        parser.error("Use a nonnegative delay and port 1–65535")
    index = replay_index()
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(index, args.delay)) as server:
        prepare(args.root, args.port)
        if args.seed:
            seed(args.root, index)
        print(f"Local fixture replay on port {args.port} for {args.root}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
