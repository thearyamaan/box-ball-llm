"""Everything on the page has to come from the saved files, word for word."""

import json
import re

import numpy as np
import pytest

from boxball import step
from make_page import DOCS, MODELS, collect, say
from run import DATA, load
from walk import KINDS, Line, first_slip, kind_of_slip, make_problem, read_answer

ON_PAGE = json.loads((DOCS / "runs.js").read_text(encoding="utf-8").split("const DATA = ", 1)[1].rstrip().rstrip(";"))
PAGE = (DOCS / "index.html").read_text(encoding="utf-8")
ANSWERS = {short: {(r["n"], r["p"], r["seed"]): r["answer"] for r in load(DATA / f"test_{model}.jsonl")} for short, model in MODELS.items()}


@pytest.fixture(scope="module")
def made():
    return collect()


def test_the_page_is_up_to_date_and_the_draw_repeats(made):
    out, found = made
    assert json.loads(json.dumps(out, default=float)) == ON_PAGE
    spans = re.findall(r'<span data-n="(\w+)">([^<]*)</span>', PAGE)
    assert {name for name, _ in spans} == set(found)
    assert all(text == found[name] for name, text in spans)


@pytest.mark.parametrize("model", MODELS)
def test_every_run_is_a_saved_answer_and_the_truth_matches_the_simulator(model):
    runs = ON_PAGE["runs"][model]
    assert sorted(run["p"] for run in runs) == [20] * 10 + [50] * 10 + [80] * 10
    assert len({(run["p"], run["seed"]) for run in runs}) == 30
    for run in runs:
        job = run["n"], run["p"] / 100, run["seed"]
        row, key = make_problem(*job)
        assert run["row"] == "".join(map(str, row)) and run["n"] == 20
        saved = [line for line in ANSWERS[model][job].splitlines() if line.startswith("box ")]
        assert run["lines"] == saved[:run.get("slip", run["n"])]
        slip = first_slip(read_answer(ANSWERS[model][job]), key)
        assert slip == ((run["slip"], run["kind"]) if "slip" in run else None)
        if slip:
            assert run["right"] == str(key[slip[0] - 1])
        # The page counts up at a ball and down at an empty box. The simulator has to leave the same row behind.
        held, after = 0, []
        for box in row:
            after.append(int(not box and held > 0))
            held = held + 1 if box else max(held - 1, 0)
        assert after == list(step(np.array(row)))[:20] and [line.now for line in key] == [bool(b) for b in after]


def test_the_sentence_names_the_wrong_part():
    def told(wrong, right):
        return say(wrong, right, kind_of_slip(wrong, right))
    drop = Line(6, False, 2, 1, True)
    assert told(Line(6, True, 2, 3, False), drop) == "At box 6 it wrote “ball”. The box is empty."
    assert told(Line(6, False, 3, 2, True), drop) == "At box 6 it wrote that it arrived holding 3 balls. It was holding 2."
    assert told(Line(6, False, 2, 2, True), drop) == "At box 6 it wrote that it was then holding 2 balls. It was holding 1."
    assert told(Line(6, False, 2, 2, False), drop) == "At box 6 it walked past an empty box with 2 balls in hand. It should have dropped one."
    assert told(Line(6, False, 2, 1, False), drop) == "At box 6 it counted right, but wrote that the box is empty. It had just dropped a ball there."
    assert told(Line(9, False, 2, 1, True), drop) == "After box 5 it wrote a line for box 9."


def test_examples_and_counts():
    for model in MODELS:
        results = json.loads((DATA / f"results_{MODELS[model]}.json").read_text())
        assert {kind: ON_PAGE["kinds"][model][kind]["count"] for kind in KINDS} == {kind: results["first slips"].get(kind, 0) for kind in KINDS}
        assert sum(ON_PAGE["guess"][model]) == 200
        for p, curve in ON_PAGE["right"][model].items():
            assert curve[0] == 200 and curve == sorted(curve, reverse=True) and curve[40] == results["right"][f"40 boxes, {p}% balls"]
        for example in ON_PAGE["summary"][model]["examples"]:
            assert example["said"] != example["true"]
