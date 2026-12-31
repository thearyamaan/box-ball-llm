import numpy as np
import pytest

from inside import choose_lines, line_places, score_groups, score_warning
from walk import KINDS, make_key, make_problem, read_answer


def answer(n, p, seed, wrong=None):
    lines = [str(line) for line in make_problem(n, p, seed)[1]]
    if wrong is not None:
        lines[wrong] = lines[wrong].replace(f"box {wrong + 1}:", f"box {wrong + 3}:")
    return {"n": n, "p": p, "seed": seed, "answer": "Here is the walk.\n\n" + "\n".join(lines) + "\n"}


def test_places_are_the_lines_that_were_read():
    text = "Sure!\n\n- **box 1: ball | carrier 0 -> 1 | box now empty**\nand then\nbox 2: empty | carrier 1 -> 0 | box now ball  \n"
    places = line_places(text)
    assert len(places) == len(read_answer(text)) == 2
    assert text[slice(*places[0])].startswith("- **box 1") and text[slice(*places[1])].endswith("now ball")


def test_the_line_before_a_slip_is_right_and_the_other_one_is_followed_by_a_right_line():
    rows = [answer(20, 0.5, seed, wrong=7) for seed in range(30)] + [answer(20, 0.5, 99), answer(20, 0.5, 98, wrong=0)]
    chosen = choose_lines(rows)
    slips, others = ([case for case in chosen if case["slips"] is x] for x in (True, False))
    assert len(slips) == 30 and all(case["line"] == 6 and case["kind"] == "lost its place" for case in slips)
    assert len(others) == 31 and all(case["line"] < 6 for case in others if case["row"] < 30)
    for case in chosen:
        key = make_problem(20, 0.5, rows[case["row"]]["seed"])[1]
        assert case["load"] == key[case["line"] + 1].before and case["next_ball"] == key[case["line"] + 1].ball


def test_groups_find_the_kind_only_where_it_shows():
    rng = np.random.default_rng(0)
    kind = rng.integers(0, 5, 400)
    changes = rng.normal(size=(5, 80))[kind] * 4 + rng.normal(size=(400, 80))
    scores = score_groups([KINDS[k] for k in kind], changes, ["box 1", "box 2: ball"] * 200, rng.integers(1, 80, 400), rng.integers(0, 9, 400), times=100)
    assert scores["change inside"]["score"] > 0.9
    for rival in ("text of the line", "box number", "load"):
        assert abs(scores[rival]["score"]) < 0.05 and scores[rival]["range"][0] < 0 < scores[rival]["range"][1]


@pytest.mark.parametrize("inside_knows_more", [True, False])
def test_the_warning_beats_the_rivals_only_if_the_inside_knows_more(inside_knows_more):
    rng, n = np.random.default_rng(1), 1500
    box, load, hidden = rng.integers(1, 80, n), rng.integers(0, 20, n), rng.normal(size=n)
    push = (box - 40) / 25 + (2 * hidden if inside_knows_more else 0)
    slips = rng.random(n) < 1 / (1 + np.exp(-push))
    lines = np.c_[box / 25, load / 8, hidden, rng.normal(size=(n, 60))] @ rng.normal(size=(63, 200))
    scores = score_warning(slips, lines, box, load, np.full(n, 80), rng.integers(0, 2, n), np.arange(n), times=100)
    ahead, low, _ = scores["box number and load"]["inside is ahead by"]
    assert (low > 0.03) if inside_knows_more else (ahead < 0.02)


def test_make_key_agrees_with_the_loads():
    key = make_key([1, 1, 0, 0, 0])
    assert [line.after for line in key] == [1, 2, 1, 0, 0]
