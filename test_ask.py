from collections import Counter

from ask import EXAMPLE, WAYS, messages, practice, share_right, show
from walk import make_key, make_problem

ROW, KEY = make_problem(40, 0.5, 0, "practice")


def test_practice_rows_are_spread_evenly():
    rows = practice()
    assert len(set(rows)) == 50
    assert set(Counter((n, p) for n, p, _ in rows).values()) == {4, 5}


def test_every_way_shows_the_rules_the_example_and_the_row_once():
    for way in WAYS:
        text = "\n".join(message["content"] for message in messages(ROW, way))
        assert text.count(show(ROW)) == 1 and text.count(show(EXAMPLE)) == 1
        assert "\n".join(map(str, make_key(EXAMPLE))) in text and "picks it up" in text
        assert messages(ROW, way)[-1]["content"].endswith(show(ROW))


def test_the_example_shows_every_rule():
    assert {(line.ball, line.before > 0) for line in make_key(EXAMPLE)} == {(True, False), (True, True), (False, True), (False, False)}


def test_share_right():
    lines = list(map(str, KEY))
    assert share_right("\n".join(lines), KEY) == 1
    assert share_right("\n".join(lines[:10]), KEY) == 10 / 40
    assert share_right("I can't do that.", KEY) == 0
