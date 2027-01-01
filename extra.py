"""Checks thought of after the test, and the figure. None of this was planned, and the README says so.

    python extra.py

1. How often each model slips, by what the box asks of it. Boxes after the first only.
2. The planned comparisons again without box 1, because the models get that box wrong in a way of its own.
3. Simple rivals for the look inside: groups and a classifier that know only whether the next box holds a ball
   and how many balls the carrier has. Both numbers can be worked out without looking inside any model.
"""

import json
from pathlib import Path

import numpy as np

from results import cases, check, compare_with_range
from run import DATA, load

MODELS = ("Qwen2.5-3B-Instruct", "Qwen2.5-1.5B-Instruct")
JOBS = {  # what the box asks for, from what it holds and the balls in hand
    "Pick up the first ball": lambda c: c["ball"] and c["load"] == 0,
    "Pick up another ball": lambda c: c["ball"] and c["load"] > 0,
    "Pass an empty box, holding none": lambda c: not c["ball"] and c["load"] == 0,
    "Put down a ball, holding 1": lambda c: not c["ball"] and c["load"] == 1,
    "Put down a ball, holding 2 to 4": lambda c: not c["ball"] and 2 <= c["load"] <= 4,
    "Put down a ball, holding 5 or more": lambda c: not c["ball"] and c["load"] >= 5,
}


def by_job(found):
    """Return (slips, boxes) for each job, leaving out box 1."""
    return {job: [sum(c["slipped"] for c in found if c["box"] > 1 and asks(c)), sum(c["box"] > 1 and asks(c) for c in found)] for job, asks in JOBS.items()}


def put_down(found):
    """Return (slips, boxes) where a ball must be put down, and everywhere else, leaving out box 1."""
    sides = [[c["slipped"] for c in found if c["box"] > 1 and (not c["ball"] and c["load"] > 0) == side] for side in (True, False)]
    return {name: [sum(side), len(side)] for name, side in zip(("put down a ball", "anything else"), sides)}


def simple_rivals(chosen, times=1000, seed=42):
    """Score groups and a classifier made only from the next box and the balls in hand, as inside.py scores its own."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import adjusted_rand_score, roc_auc_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    ball, held = np.array([c["next_ball"] for c in chosen]), np.array([c["load"] for c in chosen])
    slips, rows = np.array([c["slips"] for c in chosen], int), np.array([c["row"] for c in chosen])
    job = np.where(ball | (held == 0), 0, np.where(held == 1, 1, 2))  # putting down the last ball, another ball, or neither
    kinds = [c["kind"] for c in chosen if c["slips"]]
    place = np.array([[c["box"], held, c["n"]] for c, held in zip(chosen, held)], float)
    pairs = OneHotEncoder(sparse_output=False).fit_transform((np.minimum(held, 6) * 2 + ball).reshape(-1, 1))  # 6 stands for 6 or more
    said = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), np.c_[place, pairs], slips,
                             groups=rows, cv=GroupKFold(5), method="decision_function")
    rng, names = np.random.default_rng(seed), np.unique(rows)
    where, drawn = {row: np.flatnonzero(rows == row) for row in names}, []
    for _ in range(times):
        again = np.concatenate([where[row] for row in rng.choice(names, len(names))])
        drawn.append(roc_auc_score(slips[again], said[again]))
    return {"groups": adjusted_rand_score(kinds, job[slips == 1]),
            "warning": {"score": roc_auc_score(slips, said), "range": np.quantile(drawn, [0.025, 0.975]).tolist()}}


def draw(jobs, path):
    """Draw how often each model slips, for each job."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, colors, names = "#191919", "#666666", ("#257de0", "#f47230"), list(JOBS)
    figure, axes = plt.subplots(figsize=(8.2, 4.5), dpi=200)
    for which, (model, color) in enumerate(zip(MODELS, colors)):
        shares = [100 * slips / boxes for slips, boxes in jobs[model].values()]
        y = np.arange(len(names)) + (which - 0.5) * 0.36
        axes.barh(y, shares, 0.32, color=color, label=model.replace("-Instruct", ""))
        for place, share in zip(y, shares):
            axes.text(share + 1, place, f"{share:.0f}%", va="center", fontsize=9, color=ink)
    axes.set_yticks(range(len(names)), names, fontsize=10, color=ink)
    axes.invert_yaxis()
    axes.set_xlim(0, 106)
    axes.set_xticks(range(0, 101, 20), [f"{x}%" for x in range(0, 101, 20)], fontsize=9, color=soft)
    axes.set_xlabel("Share of boxes where the model makes its first slip", fontsize=10, color=soft)
    axes.xaxis.grid(True, color="#e4e4e2", linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(length=0)
    for side in ("top", "right", "bottom"):
        axes.spines[side].set_visible(False)
    axes.spines["left"].set_color("#b5b5b2")
    axes.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=False, fontsize=10, labelcolor=ink, handlelength=1, handleheight=1)
    figure.savefig(path, bbox_inches="tight", facecolor="white")


def main():
    from inside import choose_lines
    out = {}
    for model in MODELS:
        rows = load(DATA / f"test_{model}.jsonl")
        found = cases(check(rows))
        later = [case for case in found if case["box"] > 1]
        first = [case for case in found if case["box"] == 1 and case["n"] == 80 and case["ball"]]
        out[model] = {"by job": by_job(found), "put down": put_down(found), "without box 1": {name: compare_with_range(later, name) for name in ("load", "walk", "length")},
                      "box 1 of 80, a ball": [sum(case["slipped"] for case in first), len(first)], "simple rivals": simple_rivals(choose_lines(rows))}
        print(model, json.dumps(out[model], indent=1, default=float))
    (DATA / "extra.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    figures = Path(__file__).parent / "figures"
    figures.mkdir(exist_ok=True)
    draw({model: out[model]["by job"] for model in MODELS}, figures / "where_it_slips.png")


if __name__ == "__main__":
    main()
