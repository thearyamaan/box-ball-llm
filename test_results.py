"""Made-up models with a known weakness. The comparisons have to find that weakness and no other."""

import csv
from collections import Counter

import numpy as np
import pytest

from results import cases, check, compare, compare_with_range, match, still_right
from run import DATA, load
from walk import KINDS, MISCOUNTED, SHARES, SIZES, first_slip, make_problem, read_answer


def pretend(chance, each=200, seed=0):
    """Return checked rows from a model that slips at each box with the chance given by `chance(line, n)`."""
    rng, checked = np.random.default_rng(seed), []
    for n in SIZES:
        for p in SHARES:
            for number in range(each):
                key = make_problem(n, p, number)[1]
                slip = next((line.box for line in key if rng.random() < chance(line, n)), None)
                checked.append({"n": n, "p": p, "seed": number, "key": key, "slip": (slip, MISCOUNTED) if slip else None})
    return checked


@pytest.mark.parametrize("weakness, chance", [
    ("load", lambda line, n: 0.005 + 0.06 * (line.before >= 5)),
    ("walk", lambda line, n: 0.005 + 0.06 * (line.box > 10)),
    ("length", lambda line, n: 0.005 + 0.06 * (n >= 40)),
])
def test_only_the_real_weakness_is_found(weakness, chance):
    found = cases(pretend(chance))
    for name in ("load", "walk", "length"):
        result = compare_with_range(found, name, times=200)
        assert result["enough"]
        if name == weakness:
            assert result["difference"] == pytest.approx(0.06, abs=0.02) and result["range"][0] > 0
        else:
            assert abs(result["difference"]) < 0.02


def test_a_plain_comparison_would_have_blamed_the_load():
    # This model only slips late in the walk, but a full carrier comes late, so the load looks guilty.
    found = cases(pretend(lambda line, n: 0.005 + 0.06 * (line.box > 10)))
    full, few = ([case["slipped"] for case in found if test(case["load"])] for test in (lambda x: x >= 5, lambda x: 1 <= x <= 4))
    assert np.mean(full) - np.mean(few) > 0.02
    assert abs(compare(match(found, "load"))["difference"]) < 0.02


def test_cases_stop_at_the_first_slip():
    key = make_problem(10, 0.5, 0)[1]
    lines = list(map(str, key))
    lines[3] = "box 9: ball | carrier 0 -> 1 | box now empty"
    checked = check([{"n": 10, "p": 0.5, "seed": 0, "answer": "\n".join(lines)}, {"n": 10, "p": 0.5, "seed": 0, "answer": "\n".join(map(str, key))}])
    found = cases(checked)
    assert [case["slipped"] for case in found if case["row"] == 0] == [False, False, False, True]
    assert [case["slipped"] for case in found if case["row"] == 1] == [False] * 10


def test_still_right_goes_down_from_box_to_box():
    checked = pretend(lambda line, n: 0.05, each=100)
    curve = still_right(checked, 0.5)
    assert len(curve) == 80 and curve == sorted(curve, reverse=True)
    assert curve[0] == pytest.approx(0.95, abs=0.06)


def test_the_30_slips_read_by_hand_have_the_names_the_code_gives():
    answers = {model: {(r["n"], r["p"], r["seed"]): r["answer"] for r in load(DATA / f"test_Qwen2.5-{model}-Instruct.jsonl")} for model in ("3B", "1.5B")}
    rows = list(csv.DictReader(open(DATA / "read_30.csv", encoding="utf-8")))
    for row in rows:
        job = int(row["boxes"]), float(row["share"]), int(row["seed"])
        assert first_slip(read_answer(answers[row["model"]][job]), make_problem(*job)[1])[1] == row["program"]
    counts = Counter(row["program"] for row in rows)
    assert len(rows) == 30 and set(counts) == set(KINDS) and 4 <= min(counts.values()) and max(counts.values()) <= 7
