"""Five original, standalone document-reading tasks. Requires only Pillow."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK, PAPER = "#142e40", "#fcfbf7"
GREEN, BLUE, ORANGE = "#016253", "#23489c", "#b4471b"
WIDTH, HEIGHT = 900, 600


class Page:
    def __init__(self, background=PAPER):
        self.image = Image.new("RGB", (WIDTH, HEIGHT), background)
        self.draw = ImageDraw.Draw(self.image)

    def text(self, x, y, value, size=30, color=INK, anchor="lm"):
        self.draw.text(
            (x, y), str(value), fill=color, anchor=anchor, font=ImageFont.load_default(size=size)
        )

    def row(self, y, cells, centers, size=29, color=INK):
        for text, x in zip(cells, centers, strict=True):
            self.text(x, y, text, size, color, "mm")


def fact(text, bounds=None):
    if not bounds:
        return {"fact": text}
    left, top, right, bottom = bounds
    return {"fact": text, "bbox": [left / WIDTH, top / HEIGHT, right / WIDTH, bottom / HEIGHT]}


def receipt():
    p = Page("#dfe8e6")
    p.draw.rectangle((111, 26, 801, 584), fill="#c4d3d1")
    p.draw.rectangle((100, 15, 790, 573), fill="white")
    p.text(445, 61, "Juniper   /   Coffee", 41, GREEN, "mm")
    p.text(445, 110, "ORDER   0417       .       12 MAY 2026       .       09:15", 21, INK, "mm")
    for y in (145, 395):
        for x in range(142, 740, 18):
            p.draw.line((x, y, x + 9, y), fill="#75928c", width=2)
    for i, row in enumerate(
        [
            ("Item", "Qty", "Unit price", "Amount"),
            ("Latte", 2, "$4.50", "$9.00"),
            ("Bagel", 3, "$3.00", "$9.00"),
            ("Tea", 1, "$3.50", "$3.50"),
        ]
    ):
        p.row(178 + i * 59, row, (202, 351, 509, 690), 27, GREEN if i == 0 else INK)
    p.text(150, 439, "Member discount", 29)
    p.text(745, 439, "-$2.00", 29, INK, "rm")
    p.draw.rectangle((135, 481, 754, 550), fill="#deefe6")
    p.text(152, 515, "Total paid", 33, GREEN)
    p.text(740, 515, "$19.50", 33, GREEN, "rm")
    return p, {
        "question": "이 영수증에서 라테와 베이글만 골라 할인 전 금액을 합하면 몇 달러인가? 수량과 단가로 계산을 설명하고 마지막 줄에는 숫자만 적어라.",
        "gold_answer": "18",
        "caption_conditions": [
            fact("상단에 Juniper Coffee라는 상호가 적혀 있다.", (230, 32, 665, 95)),
            fact("베이글은 3개이며 개당 3달러다."),
            fact("하단의 결제 총액은 19.50달러다.", (135, 481, 754, 550)),
        ],
    }


def departures():
    p = Page("#142035")
    p.text(45, 55, "Harbor shuttle", 44, "white")
    p.text(855, 58, "WEEKDAYS", 25, "#f8c963", "rm")
    p.text(45, 115, "Central Station   to   Pier 6", 29, "#b7cdf3")
    centers = (120, 336, 555, 776)
    p.draw.rectangle((40, 166, 860, 220), fill="#f8c963")
    p.row(193, ["Trip", "Departs", "Arrives", "Bay"], centers, 26)
    for i, row in enumerate(
        [
            ("H12", "08:10", "08:48", "A"),
            ("H14", "08:35", "09:05", "C"),
            ("H16", "08:55", "09:37", "B"),
            ("H18", "09:20", "09:53", "A"),
        ]
    ):
        y = 257 + i * 73
        if i % 2 == 0:
            p.draw.rectangle((40, y - 35, 860, y + 35), fill="#20304b")
        p.row(y, row, centers, 34, "white")
    p.text(45, 551, "All times local   /   24-hour clock", 23, "#b7cdf3")
    return p, {
        "question": "I reach Central Station at 08:40 on a weekday. How many minutes pass before I get to Pier 6 on the next shuttle, including the wait? Identify the trip and show the time calculation. Put only the number on the last line.",
        "gold_answer": "57",
        "hints": [
            "Find the first departure after reaching the station and read across to its arrival."
        ],
        "caption_conditions": [
            fact("The timetable covers weekday shuttles from Central Station to Pier 6."),
            fact("Trip H16 leaves at 08:55 from bay B and arrives at 09:37.", (40, 368, 860, 438)),
        ],
    }


def chart():
    p = Page()
    p.text(51, 60, "Bike rentals", 44)
    p.text(849, 58, "RIVER PARK    /    JUNE", 23, GREEN, "rm")
    p.text(51, 116, "Daily checkouts", 26, GREEN)
    for n in range(0, 101, 25):
        y = 500 - 3 * n
        p.draw.line((108, y, 840, y), fill="#bfcfcf", width=2)
        p.text(88, y, n, 22, INK, "rm")
    for i, (day, amount) in enumerate(
        zip(["Mon", "Tue", "Wed", "Thu", "Fri"], [48, 64, 52, 72, 84], strict=True)
    ):
        center, top = 181 + i * 145, 500 - 3 * amount
        p.draw.rectangle((center - 45, top, center + 45, 499), fill=GREEN if i < 4 else ORANGE)
        p.text(center, top - 26, amount, 28, INK, "mm")
        p.text(center, 538, day, 26, INK, "mm")
    return p, {
        "question": "리버 파크의 월요일부터 금요일까지 하루 평균 자전거 대여 건수는 얼마인가? 막대별 수치를 이용해 계산 과정을 설명하고 마지막 줄에는 숫자만 적어라.",
        "gold_answer": "64",
        "caption_conditions": [
            fact(
                "리버 파크의 6월 자전거 대여 건수를 월요일부터 금요일까지 나타낸 세로 막대그래프다."
            ),
            fact("오른쪽 끝의 주황색 금요일 막대가 84건으로 가장 높다.", (695, 196, 829, 566)),
        ],
    }


def label():
    p = Page("#eeeee3")
    p.draw.rounded_rectangle((36, 28, 864, 572), radius=27, fill="white", outline=INK, width=3)
    p.draw.rectangle((70, 66, 223, 114), fill=BLUE)
    p.text(146, 90, "LOT   L-26", 24, "white", "mm")
    p.text(829, 89, "PANTRY   /   BULK SUPPLY", 23, BLUE, "rm")
    p.text(70, 180, "Rolled oats", 54)
    p.text(71, 248, "NET WEIGHT PER CARTON", 22, BLUE)
    p.text(825, 247, "3 kg", 39, INK, "rm")
    p.draw.line((70, 295, 830, 295), fill=INK, width=3)
    for i, (desc, amount) in enumerate(
        [("Bags per carton", "12"), ("Net weight per bag", "250 g"), ("Serving size", "50 g")]
    ):
        y = 347 + i * 75
        p.text(72, y, desc, 31)
        p.text(825, y, amount, 31, INK, "rm")
        if i < 2:
            p.draw.line((70, y + 38, 830, y + 38), fill="#ced1df", width=2)
    return p, {
        "question": "A kitchen opens seven full bags of these oats. How many complete servings can it prepare? Show how the amounts on the label give your result, then write only the number on the last line.",
        "gold_answer": "35",
        "hints": ["Calculate the number of servings in one bag before scaling up."],
        "caption_conditions": [
            fact("The package label identifies the product as rolled oats."),
            fact("One carton contains 12 bags."),
            fact("The serving size is 50 g.", (64, 464, 834, 543)),
        ],
    }


def parking():
    p = Page("#174c43")
    p.draw.rounded_rectangle((43, 34, 139, 130), radius=10, fill="white")
    p.text(91, 82, "P", 72, GREEN, "mm")
    p.text(178, 65, "Oak Street Garage", 40, "white")
    p.text(178, 114, "VISITOR PARKING", 22, "#bce0c9")
    p.draw.rectangle((43, 170, 857, 531), fill=PAPER)
    for i, (desc, value) in enumerate(
        [("First hour", "$4"), ("Each additional 30 min", "$2"), ("Daily maximum", "$18")]
    ):
        y = 232 + i * 94
        p.text(76, y, desc, 33)
        p.text(820, y, value, 37, GREEN, "rm")
        if i < 2:
            p.draw.line((75, y + 46, 822, y + 46), fill="#bfd1cc", width=2)
    p.text(74, 493, "Partial 30-minute periods are rounded up.", 26, ORANGE)
    p.text(450, 560, "OPEN DAILY    /    PAY AT EXIT", 20, "white", "mm")
    return p, {
        "question": "이 주차장에 같은 날 오전 10시 10분부터 오후 12시 25분까지 주차하면 몇 달러를 내야 하는가? 요금표의 시간 계산 규칙을 적용해 설명하고 마지막 줄에는 숫자만 적어라.",
        "gold_answer": "10",
        "caption_conditions": [
            fact("Oak Street Garage의 방문객 주차 요금표다."),
            fact("첫 한 시간은 4달러이며 이후 30분마다 2달러가 추가된다."),
            fact("30분에 못 미치는 추가 시간도 올림해 계산한다.", (60, 467, 640, 522)),
        ],
    }


def build(root: Path) -> list[dict]:
    """Render PNGs and return one question and its caption requirements per page."""
    (root / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for render in (receipt, departures, chart, label, parking):
        page, fields = render()
        name = render.__name__
        path = f"images/t_{name}.png"
        page.image.save(root / path)
        rows.append({"sample_id": f"t-{name}", "images": [path], **fields})
    return rows
