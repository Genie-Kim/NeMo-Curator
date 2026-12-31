"""Build the natural-generation evaluation set. Keep the four original photos unchanged."""

import json
from math import cos, pi, sin
from pathlib import Path

import diagrams
import documents
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent.resolve()
INK = "#193357"
TEAL = "#008277"
AMBER = "#DF6229"


def fact(text, index=1, box=None):
    result = {"image_index": index, "fact": text}
    if box:
        result["bbox"] = box
    return result


def task(key, files, question, answer, facts, hints=()):
    return {
        "sample_id": key,
        "images": [f"images/{name}" for name in files],
        "question": question,
        "gold_answer": str(answer),
        "requires_both": len(files) == 2,
        "caption_conditions": facts,
        "hints": list(hints),
    }


def photos():
    yield task(
        "p-coffee",
        ["coffee.png"],
        "从画面看，勺子的圆头位于杯把的哪一侧？简述依据，最后一行只写左或右。",
        "右",
        [
            fact("나뭇결이 보이는 탁자 위에 붉은색 잔과 받침이 있다."),
            fact("잔의 오른쪽에 금속 숟가락이 놓여 있다.", 1, [0.53, 0.16, 0.72, 0.83]),
        ],
    )
    yield task(
        "p-cat",
        ["chelsea.png"],
        "고양이의 코를 기준으로 눈이 어느 방향에 있는가? 위치를 설명한 뒤 마지막 줄에 위 또는 아래만 적어라.",
        "위",
        [
            fact("줄무늬가 있는 고양이의 얼굴이 화면 대부분을 차지한다."),
            fact("양쪽 눈 아래쪽 중앙 부근에 붉은 갈색 코가 보인다."),
        ],
        ["코와 양쪽 눈의 세로 위치를 비교한다."],
    )
    yield task(
        "p-support",
        ["camera.png", "rocket.jpg"],
        "첫 사진의 삼각대 다리 수와 둘째 사진에서 로켓 양옆에 보이는 큰 격자식 탑 수를 더하면 몇 개인가? 양 끝에서 잘린 탑도 포함한다. 근거를 설명하고 마지막 줄은 숫자로만 적어라.",
        7,
        [
            fact("흑백 사진에서 한 사람이 삼각대 위 기기에 몸을 숙이고 있다."),
            fact("오른쪽 뒤로 건물들이 보인다."),
            fact("푸른 하늘 아래 로켓이 중앙에 서 있다.", 2, [0.45, 0.28, 0.56, 0.96]),
            fact("로켓 양옆에 격자 탑이 두 개씩 보인다.", 2),
        ],
        ["삼각대의 가로 보강대와 세 다리를 구별한다.", "로켓 몸체는 탑 수에서 제외한다."],
    )


def board(title):
    image = Image.new("RGB", (720, 500), "#F1F5FA")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 720, 82), fill=INK)
    draw.text((38, 42), title, font=ImageFont.load_default(size=34), fill="white", anchor="lm")
    return image, draw


def clocks():
    files = []
    for title, hour, minute in [("START", 8, 10), ("FINISH", 10, 40)]:
        image, draw = board(title)
        draw.circle((360, 288), 182, fill="white", outline=INK, width=6)

        def point(angle, radius):
            return 360 + sin(angle) * radius, 288 - cos(angle) * radius

        for h in range(1, 13):
            draw.text(
                point(pi * h / 6, 148),
                str(h),
                font=ImageFont.load_default(size=32),
                fill=INK,
                anchor="mm",
            )
        draw.line([(360, 288), point((hour + minute / 60) * pi / 6, 86)], fill=INK, width=14)
        draw.line([(360, 288), point(minute * pi / 30, 129)], fill=AMBER, width=8)
        draw.circle((360, 288), 10, fill=INK)
        files.append(f"clock_{title.lower()}.png")
        image.save(ROOT / "images" / files[-1])
    return task(
        "x-clocks",
        files,
        "두 시계는 같은 날 오전의 시작과 종료 시각을 나타낸다. 몇 분이 경과했는지 계산하고 마지막 줄에는 숫자만 써라.",
        150,
        [
            fact("START 아래 시계의 주황색 긴 바늘은 2를 가리킨다."),
            fact("짧은 바늘은 8을 조금 지났다."),
            fact("FINISH 아래 시계의 주황색 긴 바늘은 8을 가리킨다.", 2),
            fact("짧은 바늘은 10과 11 사이에 있다.", 2),
        ],
        ["시침과 분침의 길이를 비교한다.", "각 시각을 분 단위로 바꾸어 뺀다."],
    )


def seats():
    files = []
    states = [{1, 2, 4, 7, 10, 14, 16, 18}, {1, 4, 5, 7, 9, 10, 11, 14, 15, 20}]
    for j, state in enumerate(states, 1):
        image, draw = board(f"STUDIO   /   {j}")
        for i in range(1, 21):
            x = 82 + 116 * ((i - 1) % 5)
            y = 108 + 92 * ((i - 1) // 5)
            draw.rounded_rectangle(
                (x, y, x + 92, y + 70),
                radius=14,
                fill=TEAL if i in state else "white",
                outline=INK,
                width=2,
            )
            draw.text(
                (x + 46, y + 35),
                str(i),
                font=ImageFont.load_default(size=29),
                anchor="mm",
                fill="white" if i in state else INK,
            )
        files.append(f"seats_{j}.png")
        image.save(ROOT / "images" / files[-1])
    return task(
        "x-seats",
        files,
        "Which numbered tiles change from white in the first panel to teal in the second? List them and explain the comparison. Give only their count on the last line.",
        len(states[1] - states[0]),
        [
            fact("1부터 20까지 번호가 있는 칸이 4행 5열로 배열돼 있다."),
            fact("맨 윗줄의 1번, 2번, 4번이 청록색이다."),
            fact("맨 윗줄에는 청록색 칸이 1번, 4번, 5번이다.", 2),
            fact("맨 아래 행에서 20번만 청록색이다.", 2),
        ],
    )


def order():
    files = []
    for name, rows in [
        ("BAKERY   /   USD", [("Bagel", "$3"), ("Scone", "$5"), ("Roll", "$2")]),
        ("PICKUP   /   QTY", [("Roll", "3"), ("Bagel", "4"), ("Scone", "1")]),
    ]:
        image, draw = board(name)
        for i, (item, value) in enumerate(rows):
            top = 120 + 118 * i
            draw.rounded_rectangle((44, top, 676, top + 94), radius=18, fill="white")
            draw.text(
                (85, top + 46), item, font=ImageFont.load_default(size=40), fill=INK, anchor="lm"
            )
            draw.text(
                (624, top + 46), value, font=ImageFont.load_default(size=40), fill=TEAL, anchor="rm"
            )
        files.append(f"bakery_{name.split()[0].lower()}.png")
        image.save(ROOT / "images" / files[-1])
    return task(
        "x-bakery",
        files,
        "메뉴 가격과 주문 수량으로 결제액을 계산하라. 20달러 이상이면 2달러를 할인한다. 계산 과정을 설명한 뒤 마지막 줄에 달러 단위의 숫자만 적어라.",
        21,
        [
            fact("Bagel은 3달러, Scone은 5달러다."),
            fact("맨 아래 Roll의 가격은 2달러다."),
            fact("주문표에서 Roll은 3개이고 Bagel은 4개다.", 2),
            fact("마지막 항목은 Scone 한 개다.", 2),
        ],
        ["품목명이 일치하는 행끼리 단가와 수량을 곱한다."],
    )


if __name__ == "__main__":
    (ROOT / "images").mkdir(exist_ok=True)
    rows = [*photos(), clocks(), seats(), order(), *diagrams.build(ROOT), *documents.build(ROOT)]
    with (ROOT / "samples.jsonl").open("w", encoding="utf8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)
