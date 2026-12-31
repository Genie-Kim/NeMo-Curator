"""Exercise the full export path with fixed responses for examples/samples.jsonl only."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import httpx

from vlm_curator.backend import OpenAIBackend
from vlm_curator.config import Config, Endpoint
from vlm_curator.pipeline.runner import run

HERE = Path(__file__).parent


def respond(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    operation = body["response_format"]["json_schema"]["name"]
    images = body["messages"][0]["content"][:-1]
    pair = len(images) == 2
    if operation.startswith("judge"):
        reply = dict(visual=True, logic=True, coverage=True, reason="모의 검수 통과")
    elif operation == "solve":
        evidence = [{"image_index": 1, "fact": "중앙에 파란 원 3개가 있다."}]
        if pair:
            evidence.append({"image_index": 2, "fact": "중앙에 파란 원 5개가 있다."})
        reply = dict(
            answerable=True,
            evidence=evidence,
            explanation="첫 그림은 3개, 둘째는 5개다. 5 − 3 = 2이다."
            if pair
            else "파란 원이 3개다.",
            answer="2개" if pair else "3개",
        )
    elif pair:
        reply = {"text": "첫 그림은 파란 원이 3개, 두 번째 그림은 5개다."}
    else:
        import base64

        image = base64.b64decode(images[0]["image_url"]["url"].split(",")[1])
        n = 3 if image == (HERE / "images/a.png").read_bytes() else 5
        kind = body["messages"][0]["content"][-1]["text"]
        detail = (
            " 크기가 같은 원이 일정한 간격으로 한 줄에 놓여 있다." if "종류는 dense" in kind else ""
        )
        reply = {"text": f"흰 바탕에 파란 원이 {n}개 있다." + detail}
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/offline"))
    args = parser.parse_args()
    config = Config(
        teacher=Endpoint(model="demo-teacher", base_url="https://mock.invalid/v1"),
        judge=Endpoint(model="demo-judge", base_url="https://mock.invalid/v1"),
    )
    with closing(
        OpenAIBackend(config.teacher, config.judge, transport=httpx.MockTransport(respond))
    ) as backend:
        result = run(config, HERE / "samples.jsonl", args.output, backend=backend)
    print("Offline fixtures only. No VLM calls.")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
