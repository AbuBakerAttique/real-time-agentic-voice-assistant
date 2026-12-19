"""The check for lost abilities must pick fixed questions and judge answers correctly."""

import pytest
from ml.evaluation.retention import choose_gsm8k, choose_mmlu, difference, final_number, verdict

MMLU = [
    {"question": f"Q{n}", "choices": ["w", "x", "y", "z"], "answer": n % 4, "subject": f"s{n % 3}"}
    for n in range(90)
]


def test_the_same_questions_are_always_chosen():
    chosen = choose_mmlu(MMLU, per_subject=5)
    assert chosen == choose_mmlu(MMLU, per_subject=5)
    assert len({item["id"] for item in chosen}) == 15
    assert [sum(item["subject"] == f"s{n}" for item in chosen) for n in range(3)] == [5, 5, 5]


def test_the_right_letter_belongs_to_the_question():
    for item in choose_mmlu(MMLU, per_subject=30):
        assert item["right"] == "ABCD"[int(item["id"].split("-")[1]) % 4]
        assert "\nB. x\n" in item["text"]


def test_maths_results_are_read():
    rows = [{"question": "Q", "answer": "2 + 2 = <<2+2=4>>4\n#### 1,234"}]
    assert choose_gsm8k(rows, number=1)[0]["right"] == "1234"


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("3 + 4 = 7\nAnswer: 7", 7),
        ("Answer: $1,250.50 for 3 people", 1250.5),
        ("First Answer: 3. No.\nAnswer: -4", -4),
        ("So she has 12 apples and 5 pears.", 5),
        ("**Answer:** 18", 18),
        ("I don't know.", None),
    ],
)
def test_final_number(text, number):
    assert final_number(text) == number


def test_difference_and_verdict():
    same = [True, False] * 100
    assert difference(same, same) == (0.0, 0.0, 0.0)
    change, low, high = difference([True] * 200, [True] * 150 + [False] * 50)
    assert change == -25 and low < -25 < high < 0
    assert verdict(-1, 1, 3) == "kept"
    assert verdict(-5, 1, 3) == "not clear"
    assert verdict(-9, -4, 3) == "a real loss"
    assert verdict(-2, -0.5, 3) == "a real but small loss"
