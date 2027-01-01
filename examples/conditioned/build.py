"""Generate a right-triangle exercise and an annotated three-shape scene."""

import json
from math import isqrt
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent


def triangle():
    ab, bc = 15, 20
    ac = isqrt(ab**2 + bc**2)
    assert ac**2 == ab**2 + bc**2 and ab * bc % ac == 0

    image = Image.new("RGB", (880, 640), "white")
    draw = ImageDraw.Draw(image)
    ink, teal = "#163255", "#00776B"
    a, b, c = (152, 95), (152, 545), (752, 545)
    d = (368, 257)  # Perpendicular foot of B on AC, with 30 pixels per length unit.
    draw.polygon([a, b, c], fill="#F1F7FF")
    draw.line([a, b, c, a], fill=ink, width=5, joint="curve")
    draw.line([b, d], fill=teal, width=5)
    draw.line([(152, 513), (184, 513), (184, 545)], fill=ink, width=4)
    draw.line([(392, 275), (374, 299), (350, 281)], fill=teal, width=4)
    for point, name, label in [
        (a, "A", (137, 54)),
        (b, "B", (118, 579)),
        (c, "C", (794, 552)),
        (d, "D", (395, 221)),
    ]:
        color = teal if point == d else ink
        draw.circle(point, 6, fill=color)
        draw.text(label, name, font=ImageFont.load_default(size=39), anchor="mm", fill=color)
    for label, length in [((98, 320), ab), ((452, 595), bc)]:
        draw.text(label, str(length), font=ImageFont.load_default(size=43), anchor="mm", fill=ink)
    image.save(ROOT / "triangle.png")
    return {
        "sample_id": "altitude",
        "images": ["triangle.png"],
        "question": "그림에서 선분 BD의 길이는 얼마인가? 풀이를 간단히 설명하고 마지막 줄에는 숫자만 적어라.",
        "gold_answer": str(ab * bc // ac),
        "hints": [
            "직각삼각형 ABC에서 피타고라스 정리로 빗변 AC의 길이를 구할 수 있다.",
            "삼각형 ABC의 넓이를 밑변이 BC인 경우와 AC인 경우로 각각 나타내면 같다.",
        ],
    }


def scene():
    width, height = 800, 500
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    conditions = []

    def annotate(box, fact):
        x1, y1, x2, y2 = box
        conditions.append(
            {
                "image_index": 1,
                "fact": fact,
                "bbox": [x1 / width, y1 / height, (x2 + 1) / width, (y2 + 1) / height],
            }
        )

    circle = (100, 150, 299, 349)
    draw.ellipse(circle, fill="#E33032")
    annotate(circle, "빨간 원이 그림 왼쪽에 있다.")
    top = (480, 50, 679, 209)
    draw.polygon([(580, top[1]), (top[0], top[3]), (top[2], top[3])], fill="#FFD21F")
    annotate(top, "오른쪽 위에는 꼭짓점이 위로 향한 노란 삼각형이 있다.")
    bottom = (480, 250, 679, 449)
    draw.rectangle(bottom, fill="#215DDD")
    annotate(bottom, "파란 정사각형이 노란 삼각형 바로 아래에 있다.")
    image.save(ROOT / "shapes.png")
    return {"sample_id": "three-shapes", "images": ["shapes.png"], "caption_conditions": conditions}


if __name__ == "__main__":
    problem, shapes = triangle(), scene()
    for task, sample in (("sft", problem), ("caption", shapes)):
        (ROOT / f"samples-{task}.jsonl").write_text(
            json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    # Retain the original combined file for historical run comparisons.
    with (ROOT / "samples.jsonl").open("w", encoding="utf-8") as out:
        for row in (problem, shapes):
            print(json.dumps(row, ensure_ascii=False), file=out)

    # Negative controls are kept separate from training inputs. BD is 12, and
    # the box around the blue square does not contain the red circle.
    with (ROOT / "contradictions.jsonl").open("w", encoding="utf-8") as out:
        wrong_answer = {**problem, "sample_id": "wrong-altitude", "gold_answer": "13"}
        wrong_region = {
            **shapes,
            "sample_id": "wrong-region",
            "caption_conditions": [
                {"fact": "빨간 원이 있다.", "bbox": shapes["caption_conditions"][2]["bbox"]}
            ],
        }
        for row in (wrong_answer, wrong_region):
            print(json.dumps(row, ensure_ascii=False), file=out)
