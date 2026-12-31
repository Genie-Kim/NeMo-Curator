"""Draw five single-image exercises. All coordinates use a 900 by 600 canvas."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK, TEAL, BLUE, AMBER = "#18324A", "#00766E", "#2556A8", "#FFD537"
WIDTH, HEIGHT = 900, 600


def label(draw, x, y, text, color=INK, size=34):
    draw.text((x, y), str(text), anchor="mm", fill=color, font=ImageFont.load_default(size))


def fact(text, box=None):
    condition = {"fact": text, "image_index": 1}
    if box:
        x1, y1, x2, y2 = box
        condition["bbox"] = [x1 / WIDTH, y1 / HEIGHT, x2 / WIDTH, y2 / HEIGHT]
    return condition


def frame(draw):
    draw.rectangle((135, 90, 765, 510), fill=TEAL)
    draw.rectangle((240, 195, 660, 405), fill="white")
    label(draw, 450, 45, "18 cm")
    label(draw, 66, 300, "12 cm")
    label(draw, 450, 235, "12 cm")
    label(draw, 303, 300, "6 cm")
    return {
        "question": "그림에서 청록색으로 칠한 부분의 넓이는 몇 제곱센티미터인가요? 어떤 길이를 사용했는지 계산 과정과 함께 설명하고 마지막 줄에는 숫자만 적어 주세요.",
        "gold_answer": str(18 * 12 - 12 * 6),
        "caption_conditions": [
            fact("청록색 직사각형 테두리의 바깥 가로는 18 cm, 세로는 12 cm이다."),
            fact("안쪽 흰 직사각형에는 12 cm와 6 cm가 표시되어 있다.", (240, 195, 661, 406)),
        ],
    }


def stacks(draw):
    heights = [[1, 3, 2], [2, 1, 4], [1, 2, 1]]
    label(draw, 450, 55, "TOP VIEW", TEAL)
    for row, values in enumerate(heights):
        for col, height in enumerate(values):
            x, y = 240 + col * 140, 100 + row * 140
            fill = ["#E5F1FA", "#B9DAF2", "#88BEE3", "#609DCE"][height - 1]
            draw.rectangle((x, y, x + 140, y + 140), fill=fill, outline=INK, width=3)
            label(draw, x + 70, y + 70, height, size=52)
    label(draw, 450, 565, "FRONT", TEAL)
    return {
        "question": "같은 크기의 정육면체를 빈틈없이 쌓고 위에서 본 그림입니다. 숫자는 각 칸에 쌓은 개수입니다. FRONT 쪽에서 수평으로 바라보면 정사각형 앞면이 모두 몇 개 보이나요? 그림을 근거로 계산 과정을 설명하고 마지막 줄에는 숫자만 써 주세요.",
        "gold_answer": str(sum(map(max, zip(*heights, strict=True)))),
        "hints": ["앞뒤로 겹치는 칸에서는 같은 높이의 면이 하나만 보인다."],
        "caption_conditions": [
            fact("파란색 계열의 3행 3열 격자에 숫자가 하나씩 적혀 있다."),
            fact("가운데 행의 오른쪽 끝 칸에는 4가 적혀 있다.", (520, 240, 661, 381)),
            fact("격자 아래에는 FRONT가 표시되어 있다."),
        ],
    }


def lever(draw):
    for x, weight, color in [(150, "8 kg", TEAL), (650, "? kg", BLUE)]:
        draw.rounded_rectangle((x - 85, 142, x + 85, 264), 14, fill=color)
        label(draw, x, 203, weight, "white", 42)
    draw.rectangle((65, 265, 835, 295), fill=INK)
    draw.polygon([(450, 295), (360, 418), (540, 418)], fill=AMBER)
    for x, start in [(150, 300), (450, 428), (650, 300)]:
        draw.line((x, start, x, 490), fill=INK, width=3)
    draw.line((150, 470, 650, 470), fill=INK, width=3)
    label(draw, 300, 515, "3 m")
    label(draw, 550, 515, "2 m")
    return {
        "question": "무게를 무시할 수 있는 막대가 그림처럼 수평으로 평형을 이루고 있습니다. 두 물체의 무게중심은 각각 표시된 위치에 있습니다. 오른쪽 물체의 질량은 몇 kg인가요? 그림의 거리를 이용해 식을 세우고 마지막 줄에는 숫자만 적어 주세요.",
        "gold_answer": str(8 * 3 // 2),
        "hints": ["받침점을 중심으로 양쪽 무게가 만드는 돌림힘의 크기를 비교한다."],
        "caption_conditions": [
            fact("수평 막대 아래에 노란색 삼각형 받침이 있다.", (355, 265, 546, 420)),
            fact("막대 왼쪽 물체에는 8 kg, 오른쪽 물체에는 ? kg이라고 적혀 있다."),
            fact("받침을 기준으로 왼쪽 거리는 3 m, 오른쪽 거리는 2 m로 표시되어 있다."),
        ],
    }


def routes(draw):
    nodes = {"A": (120, 300), "B": (450, 90), "C": (450, 510), "D": (780, 300)}
    edges = [("A", "B", 4), ("A", "C", 9), ("B", "C", 2), ("B", "D", 8), ("C", "D", 3)]
    for a, b, cost in edges:
        draw.line((nodes[a], nodes[b]), fill=INK, width=6)
        x, y = ((u + v) // 2 for u, v in zip(nodes[a], nodes[b], strict=True))
        draw.circle((x, y), 34, fill="white")
        label(draw, x, y, cost, size=43)
    for name, (x, y) in nodes.items():
        draw.circle((x, y), 52, fill=TEAL if name in "AD" else BLUE)
        label(draw, x, y, name, "white", 44)
    return {
        "question": "지도에 그려진 길은 모두 양방향이고, 길에 적힌 수는 이동 시간(분)입니다. A에서 D까지 가장 빨리 가려면 몇 분이 걸릴까요? 가능한 경로의 시간을 비교해 설명한 뒤 마지막 줄에는 숫자만 적어 주세요.",
        "gold_answer": str(min(4 + 8, 9 + 3, 4 + 2 + 3, 9 + 2 + 8)),
        "caption_conditions": [
            fact("왼쪽 A와 오른쪽 D는 청록색 원으로 표시되어 있다."),
            fact("위쪽 B와 아래쪽 C를 잇는 세로선 가운데에 2가 있다.", (390, 30, 510, 570)),
        ],
    }


def speed(draw):
    # One second spans 80 px and one m/s spans 60 px.
    points = [(0, 0), (2, 6), (5, 6), (8, 0)]
    label(draw, 105, 53, "v (m/s)")
    label(draw, 823, 480, "t (s)")
    xy = [(110 + 80 * t, 480 - 60 * v) for t, v in points]
    draw.polygon(xy, fill="#D9F3ED")
    for t, v in points:
        x = 110 + 80 * t
        if v:
            for y in range(120, 480, 18):
                draw.line((x, y, x, y + 9), fill=TEAL, width=3)
        label(draw, x, 524, t)
    label(draw, 68, 120, 6)
    draw.line((110, 120, 270, 120), fill="#A6B8CC", width=3)
    draw.line([(110, 88), (110, 480), (766, 480)], fill=INK, width=4)
    draw.line(xy, fill=TEAL, width=7)
    for point in xy:
        draw.circle(point, 8, fill=TEAL)
    return {
        "question": "속력 v가 시간 t에 따라 그림처럼 변합니다. 처음 8초 동안 이동한 거리는 몇 m인가요? 그래프의 구간별 변화를 읽어 계산 과정을 설명하고, 마지막 줄에는 숫자만 써 주세요.",
        "gold_answer": str(2 * 6 // 2 + 3 * 6 + 3 * 6 // 2),
        "hints": ["속력과 시간의 그래프에서 선 아래의 넓이가 이동 거리다."],
        "caption_conditions": [
            fact("가로축은 시간 t(s), 세로축은 속력 v(m/s)이다."),
            fact("그래프는 2초부터 5초까지 6 m/s에서 수평이다."),
            fact("5초부터 8초까지는 직선으로 내려가 0에 닿는다."),
        ],
    }


def build(root: Path) -> list[dict]:
    (root / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for diagram in (frame, stacks, lever, routes, speed):
        name = diagram.__name__
        filename = f"images/d_{name}.png"
        image = Image.new("RGB", (WIDTH, HEIGHT), "white")
        row = diagram(ImageDraw.Draw(image))
        image.save(root / filename)
        rows.append({"sample_id": f"d-{name}", "images": [filename], **row})
    return rows


if __name__ == "__main__":
    build(Path(__file__).resolve().parent)
