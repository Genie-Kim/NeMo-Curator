"""Rebuild the two visual QA fixtures with Pillow's embedded font."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
MARCH = {"Notebook": (124, 9), "Pen": (185, 7), "Folder": (93, 6), "Marker": (68, 3)}
APRIL = {"Pen": (203, 8), "Folder": (89, 4), "Notebook": (157, 13), "Marker": (72, 6)}


def draw_table(month: str, rows: dict[str, tuple[int, int]]) -> None:
    image = Image.new("RGB", (800, 494), "#f4f6fb")
    draw = ImageDraw.Draw(image)
    navy = "#122849"

    def label(x, y, text, size, color, anchor="lm"):
        font = ImageFont.load_default(size=size)
        draw.text((x, y), text, font=font, fill=color, anchor=anchor)

    label(40, 41, "Stationery sales", 34, navy)
    label(760, 41, month.upper() + " 2026", 25, "#006354", "rm")
    draw.rectangle((40, 84, 760, 145), fill=navy)
    for index, (item, pair) in enumerate(rows.items()):
        y = 146 + 68 * index
        draw.rectangle((40, y, 760, y + 67), fill="#ffffff" if index % 2 == 0 else "#e4ebf5")
        label(64, y + 34, item, 30, navy)
        for x, value in zip((501, 734), pair, strict=True):
            label(x, y + 34, str(value), 31, navy, "rm")
    label(64, 115, "Item", 25, "white")
    label(501, 115, "Sold", 25, "white", "rm")
    label(734, 115, "Returned", 25, "white", "rm")
    label(40, 455, "Units     /     Net sales = Sold - Returned", 22, "#334f6f")
    image.save(ROOT / f"{month}.png")


def net(month, item):
    sold, returned = month[item]
    return sold - returned


def main():
    draw_table("march", MARCH)
    draw_table("april", APRIL)
    instruction = " 근거와 계산을 간단히 설명하고 마지막 줄에 단위 없이 숫자만 적어라."
    rows = [
        {
            "sample_id": "sales-pair",
            "source_id": "stationery",
            "images": ["march.png", "april.png"],
            "question": "Notebook의 4월 순판매량은 3월보다 몇 개 늘었는가?" + instruction,
            "gold_answer": str(net(APRIL, "Notebook") - net(MARCH, "Notebook")),
            "requires_both": True,
            "compare": True,
        },
        {
            "sample_id": "sales-single",
            "source_id": "stationery",
            "images": ["april.png"],
            "question": "4월 Pen과 Folder의 순판매량을 합하면 몇 개인가?" + instruction,
            "gold_answer": str(net(APRIL, "Pen") + net(APRIL, "Folder")),
        },
    ]
    with (ROOT / "samples.jsonl").open("w", encoding="utf-8") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)


if __name__ == "__main__":
    main()
