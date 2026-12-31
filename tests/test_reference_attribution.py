"""Separate attribution to private references from ordinary conclusions and observations."""

import pytest

from vlm_curator.conditioning import leaks_reference
from vlm_curator.recipe import Caption, Evidence, Solution


@pytest.mark.parametrize(
    ("explanation", "leaks"),
    [
        ("정답을 3이라고 했으므로 x는 3이다.", True),
        ("정답이 3이라고 주어졌으므로 x는 3이다.", True),
        ("정답이 3이라는 점을 알려줬으니 식을 확인해 보자.", True),
        ("알려 준 값 3을 대입해 보자.", True),
        ("The answer was given as 3.", True),
        ("따라서 정답은 3이다.", False),
        ("조건에서 x=3이라고 했으므로 x의 값은 3이다.", False),
        ("정답은 3이라고 할 수 있다.", False),
    ],
)
def test_solution_reference_attribution(explanation: str, leaks: bool) -> None:
    candidate = Solution(
        answerable=True,
        evidence=[Evidence(image_index=1, fact="그림에 원이 세 개 있다.")],
        explanation=explanation,
        answer="3",
    )
    assert leaks_reference(candidate) is leaks


@pytest.mark.parametrize(
    ("text", "leaks"),
    [
        ("제공받은 설명에 따르면 빨간 원이 보인다.", True),
        ("주석에 따르면 빨간 원이 보인다.", True),
        ("According to the provided caption, there is a red circle.", True),
        ("이미지에 따르면 빨간 원이 보인다.", False),
        ("빨간 원이 파란 정사각형 왼쪽에 있다.", False),
    ],
)
def test_caption_reference_attribution(text: str, leaks: bool) -> None:
    assert leaks_reference(Caption(text=text)) is leaks
