"""Ask just the condition judge about a fixed caption with one displaced region."""

import json
from pathlib import Path

from vlm_curator.backend import Request
from vlm_curator.conditioning import caption_conditions, check_conditions
from vlm_curator.config import Config
from vlm_curator.models import Job, Sample
from vlm_curator.pipeline.media import identify, load_images
from vlm_curator.pipeline.runner import open_backend
from vlm_curator.recipe import Caption, ConditionReview, Prompts

ROOT = Path(__file__).resolve().parent


def check_region():
    config = Config.load(ROOT.parents[1] / "configs/conditioned-luna.toml")
    data = (ROOT / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    sample = Sample.model_validate_json(data[1])
    caption = Caption(
        text=json.loads((ROOT / "pretrain.jsonl").read_text(encoding="utf-8"))["text"]
    )
    circle, _, square = sample.caption_conditions
    circle.bbox = square.bbox
    job = Job(kind="dense", sample=sample, image_ids=[identify(ROOT, sample.images[0])[0]])
    prompt = Prompts(conditioning="reference").render(
        "judge_conditions",
        kind=job.kind,
        image_count=1,
        conditions=caption_conditions(sample),
        candidate=caption.model_dump_json(),
    )
    request = Request("judge", "judge_conditions", prompt, load_images(ROOT, job), ConditionReview)
    with open_backend(config) as backend:
        review = ConditionReview.model_validate(backend.generate(request))
    reason = check_conditions(review, caption.text, len(sample.caption_conditions))
    return {"rejection": reason, "condition_review": review.model_dump()}


if __name__ == "__main__":
    result = check_region()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    mismatches = {
        item["condition_id"]
        for item in result["condition_review"]["checks"]
        if not item["position_matches"]
    }
    if result["rejection"] != "condition_position_mismatch" or mismatches != {1}:
        raise SystemExit("Expected a position mismatch only for the red circle.")
