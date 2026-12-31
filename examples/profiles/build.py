"""Create a fictional GPU table and one bilingual generation test case."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent

# GPU, memory (GB), power (W), first token (ms), throughput (tokens/s)
ROWS = [
    ("Aster", 16, 155, 82, 124),
    ("Birch", 24, 210, 64, 178),
    ("Clover", 32, 250, 46, 236),
    ("Dahlia", 48, 225, 56, 192),
    ("Elm", 64, 310, 39, 265),
]
MIN_MEMORY, MAX_POWER = 24, 250


def draw_table():
    image = Image.new("RGB", (1280, 820), "#F6F7F9")
    draw = ImageDraw.Draw(image)
    ink, muted, teal = "#182C45", "#40516C", "#006C65"

    def label(x, y, text, size=34, color=ink, anchor="mm"):
        font = ImageFont.load_default(size)
        draw.text((x, y), str(text), fill=color, font=font, anchor=anchor)

    label(58, 64, "GPU inference benchmark", 48, anchor="lm")
    label(60, 121, "Single GPU   /   Batch size 8   /   FP16", 28, muted, "lm")
    draw.rounded_rectangle((925, 39, 1226, 99), radius=14, fill="#DBEEE9")
    label(1075, 69, "FICTIONAL MODELS", 25, teal)

    draw.rectangle((50, 175, 1230, 274), fill=ink)
    label(80, 225, "GPU", color="white", anchor="lm")
    columns = [
        (352, "Memory", "GB"),
        (536, "Power", "W"),
        (737, "First token", "ms"),
        (1042, "Throughput", "tokens/s"),
    ]
    for x, title, unit in columns:
        label(x, 206, title, 30, "white")
        label(x, 248, unit, 25, "#CCDCE9")

    for index, (name, memory, power, latency, rate) in enumerate(ROWS):
        y = 320 + 90 * index
        draw.rectangle((50, y - 45, 1230, y + 44), fill="#EDF1F6" if index % 2 else "white")
        label(80, y, name, anchor="lm")
        for (x, _, _), value in zip(columns[:3], (memory, power, latency), strict=True):
            label(x, y, value)
        label(927, y, rate, 34, teal)
        draw.rounded_rectangle((993, y - 11, 1203, y + 11), radius=6, fill="#D6EBE6")
        draw.rounded_rectangle(
            (993, y - 11, 993 + round(210 * rate / 300), y + 11), radius=6, fill=teal
        )
    label(55, 771, "Illustrative data only", 25, muted, "lm")
    label(1225, 771, "Bar scale   0 to 300 tokens/s", 25, muted, "rm")
    image.save(ROOT / "accelerator.png")


def make_sample():
    rates = sorted(
        rate for _, memory, power, _, rate in ROWS if memory >= MIN_MEMORY and power <= MAX_POWER
    )
    return {
        "sample_id": "fictional-gpu-benchmark",
        "images": ["accelerator.png"],
        "question": (
            f"A deployment needs a GPU with at least {MIN_MEMORY} GB of memory and a power "
            f"draw of at most {MAX_POWER} W. Among the eligible models, how many more tokens "
            "per second does the GPU with the highest Throughput deliver than the runner-up? "
            "Explain which models qualify and show the calculation using the GPU and "
            "Throughput columns. Put only the number on the final line."
        ),
        "gold_answer": str(rates[-1] - rates[-2]),
        "hints": ["Apply both limits before ranking the models. Values at either limit qualify."],
        "caption_conditions": [
            {"fact": "The table compares five fictional GPU models."},
            {"fact": "Throughput is the rightmost column.", "bbox": [0.67, 0.21, 0.96, 0.34]},
            {"fact": "Throughput is measured in tokens/s."},
            {"fact": "Elm has the longest bar and a Throughput of 265 tokens/s."},
        ],
    }


if __name__ == "__main__":
    draw_table()
    row = json.dumps(make_sample(), ensure_ascii=False)
    (ROOT / "samples.jsonl").write_text(row + "\n", encoding="utf-8")
