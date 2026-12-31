"""Step 6: how far does the model get, and does it slip because the row is long or because the carrier is full?

    python results.py                            the small model
    python results.py Qwen/Qwen2.5-3B-Instruct   another model

A full carrier usually comes late in a row, so the two are tangled. Three comparisons pull them apart. Each one
changes one thing and holds the rest the same:

    load     the same box number, with few balls in hand or many
    walk     the same number of balls in hand, early in the walk or late
    length   the same box number and the same number of balls, in a short row or a long one

What the box holds is always the same on both sides, because an empty box and a ball need different rules.
Only boxes the model reached without a slip are counted. These limits were set before the test was run.
"""

import json
import sys
from collections import Counter

import numpy as np

from run import DATA, load
from walk import SHARES, SIZES, first_slip, make_problem, read_answer

COMPARISONS = {
    # name: (what is held the same, one side, the other side)
    "load": (("box", "ball"), lambda c: 1 <= c["load"] <= 4, lambda c: c["load"] >= 5),
    "walk": (("load", "ball"), lambda c: c["box"] <= 10, lambda c: c["box"] > 10),
    "length": (("box", "load", "ball"), lambda c: c["n"] <= 20, lambda c: c["n"] >= 40),
}
ENOUGH = 100  # cases needed on both sides


def check(rows, use="test"):
    """Return one record for each answer: which row, its first slip, and its answer key."""
    checked = []
    for row in rows:
        key = make_problem(row["n"], row["p"], row["seed"], use)[1]
        checked.append({"n": row["n"], "p": row["p"], "seed": row["seed"], "key": key, "slip": first_slip(read_answer(row["answer"]), key)})
    return checked


def cases(checked):
    """Return every box the model reached without a slip, and whether it slipped there."""
    found = []
    for number, row in enumerate(checked):
        box_of_slip = row["slip"][0] if row["slip"] else len(row["key"])
        for line in row["key"][:box_of_slip]:
            found.append({"row": number, "n": row["n"], "box": line.box, "ball": line.ball, "load": line.before,
                          "slipped": bool(row["slip"]) and line.box == box_of_slip})
    return found


def match(found, name):
    """Return the cases on either side of a comparison as arrays: which set, which side, which row, slipped or not."""
    same, one, other = COMPARISONS[name]
    sets, kept = {}, []
    for case in found:
        side = 0 if one(case) else 1 if other(case) else None
        if side is not None:
            which = sets.setdefault(tuple(case[part] for part in same), len(sets))
            kept.append((which, side, case["row"], case["slipped"]))
    return np.array(kept, dtype=int).reshape(-1, 4).T


def compare(matched, weights=None):
    """Return how much more often the model slips on the second side than on the first, with the rest held the same.

    Cases are matched in small sets, such as every empty box number 12. A set counts for more when it has
    many cases on both sides (Mantel-Haenszel weights). `weights` says how often each row was drawn.
    """
    which, side, row, slipped = matched
    drawn = np.ones(len(row)) if weights is None else weights[row]
    places = (which.max(initial=0) + 1) * 2
    count = np.bincount(which * 2 + side, drawn, places).reshape(-1, 2)
    slips = np.bincount(which * 2 + side, drawn * slipped, places).reshape(-1, 2)
    both = (count > 0).all(axis=1)  # a set needs cases on both sides
    if not both.any():
        return {"first": np.nan, "second": np.nan, "difference": np.nan, "cases": [0, 0]}
    count, slips = count[both], slips[both]
    weight = count[:, 0] * count[:, 1] / count.sum(axis=1)
    first, second = (slips / count * weight[:, None]).sum(axis=0) / weight.sum()
    return {"first": first, "second": second, "difference": second - first, "cases": count.sum(axis=0).astype(int).tolist()}


def compare_with_range(found, name, times=2000, seed=42):
    """Add the 95% range of the difference, from drawing whole rows again and again."""
    matched, rng = match(found, name), np.random.default_rng(seed)
    result = compare(matched)
    rows = max(case["row"] for case in found) + 1
    drawn = [compare(matched, np.bincount(rng.integers(0, rows, rows), minlength=rows))["difference"] for _ in range(times)]
    result["range"] = np.nanquantile(drawn, [0.025, 0.975]).tolist()
    result["enough"] = min(result["cases"]) >= ENOUGH
    return result


def still_right(checked, p, boxes=80):
    """Return the share of rows of 80 boxes that are still right after each box."""
    rows = [row for row in checked if row["n"] == boxes and row["p"] == p]
    return [sum(row["slip"] is None or row["slip"][0] > box for row in rows) / len(rows) for box in range(1, boxes + 1)]


def main(name=None):
    from ask import MODEL_NAME
    name = name or MODEL_NAME
    checked = check(load(DATA / f"test_{name.split('/')[1]}.jsonl"))
    found = cases(checked)
    right = Counter((row["n"], row["p"]) for row in checked if row["slip"] is None)
    print(f"{name}: {len(checked)} rows\n\nrows with every line right, of 200\nboxes  " + "  ".join(f"{p:.0%} balls" for p in SHARES))
    for n in SIZES:
        print(f"{n:5}  " + "  ".join(f"{right[n, p]:9}" for p in SHARES))
    kinds = Counter(row["slip"][1] for row in checked if row["slip"])
    print("\nfirst slips: " + ", ".join(f"{kind} {count}" for kind, count in kinds.most_common()))
    compared = {}
    for which in COMPARISONS:
        r = compared[which] = compare_with_range(found, which)
        low, high = r["range"]
        verdict = "too few cases" if not r["enough"] else "a real difference" if low > 0 or high < 0 else "no clear difference"
        print(f"{which:6}  slips at {r['first']:.1%} and {r['second']:.1%} of boxes, difference {r['difference']:+.1%} ({low:+.1%} to {high:+.1%}), cases {r['cases']}: {verdict}")
    out = {"model": name, "rows": len(checked), "right": {f"{n} boxes, {p:.0%} balls": right[n, p] for n in SIZES for p in SHARES},
           "first slips": dict(kinds.most_common()), "comparisons": compared,
           "still right": {f"{p:.0%} balls": still_right(checked, p) for p in SHARES}}
    (DATA / f"results_{name.split('/')[1]}.json").write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
