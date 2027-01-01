"""Put the saved runs and results into the website.

    python make_page.py

The page never runs a model. It plays back saved runs from docs/runs.js, which this script writes. The runs are
drawn at random with a fixed seed, and nobody picks them. Every number in the text of docs/index.html sits in a
<span data-n="...">, and this script fills those in from the files in data/.
"""

import json
import re
from pathlib import Path

import numpy as np

from facts import FACTS, read_facts, true_facts
from inside import line_places
from run import DATA, load
from walk import (BROKE_RULE, CONTRADICTED, KINDS, LOST_PLACE, MISCOUNTED, MISREAD, SHARES, first_slip, make_problem, read_answer)

DOCS = Path(__file__).parent / "docs"
MODELS = {"big": "Qwen2.5-3B-Instruct", "small": "Qwen2.5-1.5B-Instruct"}
SEED, BOXES, RUNS, EXAMPLES = 2027, 20, 10, 3  # runs for each model and share of balls, and examples for each kind of slip
GUESS = (40, 0.8)


def balls(n):
    return f"{n} ball" + "s" * (n != 1)


def say(line, right, kind):
    """Say in one or two plain sentences what is wrong in a line."""
    at = f"At box {right.box} it "
    if kind == LOST_PLACE:
        return f"After box {right.box - 1} it wrote a line for box {line.box}."
    if kind == MISREAD:
        return at + ("wrote “ball”. The box is empty." if line.ball else "wrote “empty”. The box holds a ball.")
    if kind == MISCOUNTED:
        if line.before != right.before:
            return at + f"wrote that it arrived holding {balls(line.before)}. It was holding {right.before}."
        return at + f"wrote that it was then holding {balls(line.after)}. It was holding {right.after}."
    if kind == CONTRADICTED:
        if right.ball:
            return at + "counted right, but wrote that the box still holds a ball. It had just picked that ball up."
        return at + "counted right, but wrote that the box " + ("is empty. It had just dropped a ball there." if right.now else "now holds a ball. It had no ball to drop.")
    assert kind == BROKE_RULE and not right.ball and right.before > 0
    if line.after == line.before:
        return at + f"walked past an empty box with {balls(line.before)} in hand. It should have dropped one."
    return at + f"went from {balls(line.before)} to {line.after} at an empty box. It should have dropped one."


def describe(row):
    """Return one saved answer with its slip, and the model's own lines up to there, word for word."""
    boxes, key = make_problem(row["n"], row["p"], row["seed"])
    answer = read_answer(row["answer"])
    slip = first_slip(answer, key)
    words = [row["answer"][start:end] for start, end in line_places(row["answer"])][:slip[0] if slip else len(key)]
    about = {"n": row["n"], "p": round(100 * row["p"]), "seed": row["seed"], "row": "".join(map(str, boxes)), "lines": words}
    if slip:
        box, kind = slip
        about.update(slip=box, kind=kind, holds=answer[box - 1].after, says=say(answer[box - 1], key[box - 1], kind), right=str(key[box - 1]))
    return about


def draw(rng, rows, count):
    return [rows[i] for i in rng.choice(len(rows), min(count, len(rows)), replace=False)]


def read(name):
    return json.loads((DATA / f"{name}.json").read_text())


def collect():
    rng, out = np.random.default_rng(SEED), {"runs": {}, "kinds": {}, "guess": {}, "right": {}, "summary": {}}
    for short, model in MODELS.items():
        rows = load(DATA / f"test_{model}.jsonl")
        runs = [row for p in SHARES for row in draw(rng, [r for r in rows if (r["n"], r["p"]) == (BOXES, p)], RUNS)]
        out["runs"][short] = [describe(runs[i]) for i in rng.permutation(len(runs))]
        slips = {kind: [] for kind in KINDS}
        reached = {(n, p): [] for n in (10, 20, 40, 80) for p in SHARES}
        perfect = []
        for row in rows:
            key = make_problem(row["n"], row["p"], row["seed"])[1]
            slip = first_slip(read_answer(row["answer"]), key)
            reached[row["n"], row["p"]].append(slip[0] - 1 if slip else row["n"])
            (slips[slip[1]] if slip else perfect).append(row)
        out["kinds"][short] = {kind: {"count": len(found), "examples": [
            {**{k: v for k, v in describe(row).items() if k in ("n", "p", "says", "right", "slip")}, "lines": describe(row)["lines"][-2:]}
            for row in draw(rng, found, EXAMPLES)]} for kind, found in slips.items()}
        out["guess"][short] = np.bincount(reached[GUESS], minlength=GUESS[0] + 1).tolist()
        out["right"][short] = {round(100 * p): [sum(r >= box for r in reached[GUESS[0], p]) for box in range(GUESS[0] + 1)] for p in SHARES}
        said = {(r["n"], r["p"], r["seed"]): read_facts(r["facts"]) for r in load(DATA / f"facts_{model}.jsonl")}
        wrong = []
        for row in perfect:
            boxes, given = make_problem(row["n"], row["p"], row["seed"])[0], said[row["n"], row["p"], row["seed"]]
            if given != true_facts(boxes):
                wrong.append({"n": row["n"], "row": "".join(map(str, boxes)), "said": [given[f] for f in FACTS], "true": [true_facts(boxes)[f] for f in FACTS]})
        out["summary"][short] = {"wrong": len(wrong), "examples": draw(rng, wrong, 5)}
    out["perfect"] = {short: {round(100 * p): read(f"results_{model}")["right"][f"{BOXES} boxes, {p:.0%} balls"] for p in SHARES} for short, model in MODELS.items()}
    out["guess row"] = "".join(map(str, make_problem(*GUESS, int(rng.integers(200)))[0]))

    extra = read("extra")
    out["jobs"] = {short: extra[model]["by job"] for short, model in MODELS.items()}
    out["inside"] = {short: {**{k: v["score"] for k, v in read(f"inside_{model}")["groups"].items()}, "simple": extra[model]["simple rivals"]["groups"]} for short, model in MODELS.items()}
    out["warning"] = {short: {**{k: v["score"] for k, v in read(f"inside_{model}")["warning"].items()}, "simple": extra[model]["simple rivals"]["warning"]["score"]} for short, model in MODELS.items()}
    out["facts"] = {short: {"walks": (f := read(f"facts_{model}"))["all three right"]["every line right"][1], "all": f["all three right"]["every line right"][0],
                            **{fact: f["facts"]["every line right"][fact][0] for fact in FACTS}} for short, model in MODELS.items()}
    out["compare"] = {short: {name: {"planned": [c[k] for c in [read(f"results_{model}")["comparisons"][name]] for k in ("difference", "range")],
                                     "later": [extra[model]["without box 1"][name][k] for k in ("difference", "range")]} for name in ("load", "walk", "length")} for short, model in MODELS.items()}
    return out, numbers(out, extra)


def numbers(out, extra):
    """Return every number the text uses, as it is written there."""
    def percent(pair):
        return f"{pair[0] / pair[1]:.0%}"

    def points(value):
        return f"{100 * value:.1f}"
    big = extra[MODELS["big"]]
    found = {"drop": percent(big["put down"]["put down a ball"]), "other": percent(big["put down"]["anything else"]),
             "last": percent(big["by job"]["Put down a ball, holding 1"]),
             "load": points(out["compare"]["big"]["load"]["planned"][0]), "length": points(out["compare"]["big"]["length"]["planned"][0]),
             "lengthLater": points(out["compare"]["big"]["length"]["later"][0]), "box1": str(big["box 1 of 80, a ball"][0]), "box1all": str(big["box 1 of 80, a ball"][1]),
             "meanSmall": f"{sum(i * c for i, c in enumerate(out['guess']['small'])) / sum(out['guess']['small']):.1f}"}
    for short, tail in (("big", ""), ("small", "Small")):
        found["walks" + tail], found["allThree" + tail] = str(out["facts"][short]["walks"]), str(out["facts"][short]["all"])
    return found


def main():
    out, found = collect()
    DOCS.mkdir(exist_ok=True)
    (DOCS / "runs.js").write_text("/* Written by make_page.py from the files in data/. */\nconst DATA = " + json.dumps(out, ensure_ascii=False, separators=(",", ":"), default=float) + ";\n", encoding="utf-8")
    page = DOCS / "index.html"
    if page.exists():
        text, used = page.read_text(encoding="utf-8"), set()

        def fill(match):
            used.add(match[1])
            return f'<span data-n="{match[1]}">{found[match[1]]}</span>'
        page.write_text(re.sub(r'<span data-n="(\w+)">[^<]*</span>', fill, text), encoding="utf-8")
        print("numbers filled in:", len(used), "| not used:", sorted(set(found) - used))
    return out, found


if __name__ == "__main__":
    main()
