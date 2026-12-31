import numpy as np
import pytest

import boxball
from walk import (BROKE_RULE, CONTRADICTED, KINDS, LOST_PLACE, MISCOUNTED, MISREAD, STOPPED, UNREADABLE, Line, first_slip,
                  make_key, make_problem, read_answer)

ROW = [1, 1, 0, 1, 0]
TEXT = """box 1: ball | carrier 0 -> 1 | box now empty
box 2: ball | carrier 1 -> 2 | box now empty
box 3: empty | carrier 2 -> 1 | box now ball
box 4: ball | carrier 1 -> 2 | box now empty
box 5: empty | carrier 2 -> 1 | box now ball"""


def test_the_key_matches_the_simulator_on_1000_random_rows():
    rng = np.random.default_rng(1)
    for _ in range(1000):
        row = (rng.random(rng.integers(1, 81)) < rng.random()).astype(int).tolist()
        key = make_key(row)
        assert [int(line.now) for line in key] + [1] * key[-1].after == boxball.step(row)
        assert max(line.after for line in key) == boxball.longest_soliton(row)


def test_the_key_is_written_like_the_example():
    assert "\n".join(map(str, make_key(ROW))) == TEXT


def test_the_same_seed_gives_the_same_row_and_practice_rows_are_never_test_rows():
    assert make_problem(40, 0.5, 7) == make_problem(40, 0.5, 7)
    practice = {tuple(make_problem(n, p, seed, "practice")[0]) for n in (40, 80) for p in (0.2, 0.5, 0.8) for seed in range(50)}
    test = {tuple(make_problem(n, p, seed)[0]) for n in (40, 80) for p in (0.2, 0.5, 0.8) for seed in range(200)}
    assert not practice & test and len(practice) == 300 and len(test) == 1200


def test_the_share_of_balls_is_right():
    for p in (0.2, 0.5, 0.8):
        balls = np.mean([np.mean(make_problem(80, p, seed)[0]) for seed in range(200)])
        assert abs(balls - p) < 0.015


@pytest.mark.parametrize("text", [
    TEXT, "Sure! Here is the walk:\n\n" + TEXT + "\n\nThe carrier holds 1 ball.", TEXT.replace(" | ", "|"),
    TEXT.replace("|", " |  ").replace("->", "  ->  "), TEXT.replace("box 1", "- **Box 1**").replace("empty\n", "empty.\n"),
    TEXT.replace("\n", "\n\n").replace("->", "→"),
])
def test_reads_answers_written_a_little_differently(text):
    assert read_answer(text) == make_key(ROW) and first_slip(read_answer(text), make_key(ROW)) is None


def test_says_unreadable_and_never_guesses():
    broken = TEXT.replace("carrier 2 -> 1 | box now ball\nbox 4", "carrier now holds one | box now ball\nbox 4")
    assert read_answer(broken)[2] is None
    assert first_slip(read_answer(broken), make_key(ROW)) == (3, UNREADABLE)


@pytest.mark.parametrize("old, new, slip", [
    ("box 3: empty | carrier 2 -> 1 | box now ball", "box 3: ball | carrier 2 -> 3 | box now empty", (3, MISREAD)),
    ("box 4: ball | carrier 1 -> 2", "box 4: ball | carrier 1 -> 3", (4, MISCOUNTED)),
    ("box 4: ball | carrier 1 -> 2", "box 4: ball | carrier 2 -> 3", (4, MISCOUNTED)),
    ("box 3: empty | carrier 2 -> 1 | box now ball", "box 3: empty | carrier 2 -> 2 | box now empty", (3, BROKE_RULE)),
    ("box 2: ball | carrier 1 -> 2 | box now empty", "box 2: ball | carrier 1 -> 1 | box now ball", (2, BROKE_RULE)),
    ("box 3: empty", "box 4: empty", (3, LOST_PLACE)),
    ("box 3: empty | carrier 2 -> 1 | box now ball\n", "", (3, LOST_PLACE)),
    ("box 3: empty | carrier 2 -> 1 | box now ball", "box 2: ball | carrier 1 -> 2 | box now empty", (3, LOST_PLACE)),
    ("box 3: empty | carrier 2 -> 1 | box now ball", "box 3: empty | carrier 2 -> 1 | box now empty", (3, CONTRADICTED)),
    ("\nbox 5: empty | carrier 2 -> 1 | box now ball", "", (5, STOPPED)),
])
def test_names_a_planted_slip(old, new, slip):
    assert TEXT.count(old) == 1
    assert first_slip(read_answer(TEXT.replace(old, new)), make_key(ROW)) == slip


def test_a_line_too_many():
    assert first_slip(read_answer(TEXT + "\nbox 6: empty | carrier 1 -> 0 | box now ball"), make_key(ROW)) == (6, LOST_PLACE)


def test_every_possible_wrong_line_gets_one_of_the_five_names():
    for ball in (True, False):
        for before in range(4):
            right = make_key([1] * before + [int(ball)])[-1]
            for wrong in (Line(b, c, x, y, z) for b in (3, right.box, 9) for c in (True, False) for x in range(-1, 6)
                          for y in range(-1, 6) for z in (True, False)):
                slip = first_slip(make_key([1] * before) + [wrong], make_key([1] * before + [int(ball)]))
                assert slip is None if wrong == right else slip[1] in KINDS
