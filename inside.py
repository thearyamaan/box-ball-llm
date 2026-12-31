"""Steps 7 and 8: look inside the model when it slips, and look for a warning one line earlier.

    python inside.py                            the small model, on its own answers from run.py
    python inside.py Qwen/Qwen2.5-3B-Instruct   another model

The model reads its own answer again, up to the slip. One vector stands for a line: the average hidden state
over its tokens, three quarters of the way up the model (layer 21 of 28).

Step 7. The change from the last right line to the first wrong one is sorted into 5 groups, because there are
5 kinds of slip. The rivals are groups made from the text of the wrong line, from the box number and from the load.
Step 8. A simple classifier sees one right line and says whether the next line will be wrong. It has to beat
one that sees only the box number and the load. A stronger rival also gets the length of the row and what
the next box holds.

These choices were made before the test was run.
"""

import json
import re
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from walk import KINDS, first_slip, make_problem, read_answer

SEED = 42
DEPTH = 0.75


def line_places(text):
    """Return (start, end) of every line about a box: the same lines that read_answer reads."""
    places, start = [], 0
    for raw in text.splitlines(keepends=True):
        line = re.sub(r"[*`]", "", raw).strip().lstrip("-• ").strip()
        if re.match(r"box\s*\d+\s*:", line, re.I):
            places.append((start, start + len(raw.rstrip())))
        start += len(raw)
    return places


def choose_lines(rows, use="test", seed=SEED):
    """Return the lines to look at: for each answer, the slip and one right line that is followed by a right line.

    `line` counts from 0. For a slip it is the last right line, and the wrong one comes straight after it.
    """
    rng, chosen = np.random.default_rng(seed), []
    for number, row in enumerate(rows):
        key = make_problem(row["n"], row["p"], row["seed"], use)[1]
        slip = first_slip(read_answer(row["answer"]), key)
        right = slip[0] - 1 if slip else len(key)  # how many lines are right
        about = {"row": number, "n": row["n"]}
        if slip and slip[1] in KINDS and 1 < slip[0] <= len(key):
            chosen.append({**about, "line": right - 1, "slips": True, "kind": slip[1]})
        if right >= 2:
            chosen.append({**about, "line": int(rng.integers(0, right - 1)), "slips": False, "kind": None})
    for case in chosen:
        row = rows[case["row"]]
        key = make_problem(row["n"], row["p"], row["seed"], use)[1]
        case.update(box=case["line"] + 1, load=key[case["line"]].after, next_ball=key[case["line"] + 1].ball)
    return chosen


def read_lines(model, tokenizer, rows, chosen, way, use="test"):
    """Return the vectors of each chosen line and of the line after it, as two arrays (cases, size)."""
    import torch
    from ask import messages
    layer = round(DEPTH * model.config.num_hidden_layers)
    by_row, vectors = {}, {}
    for number, case in enumerate(chosen):
        by_row.setdefault(case["row"], []).append((number, case["line"]))
    for which, wanted in by_row.items():
        row = rows[which]
        prompt = tokenizer.apply_chat_template(messages(make_problem(row["n"], row["p"], row["seed"], use)[0], way), tokenize=False, add_generation_prompt=True)
        places = line_places(row["answer"])
        text = prompt + row["answer"][:places[max(line for _, line in wanted) + 1][1]]
        read = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
        with torch.no_grad():
            states = model(torch.tensor([read["input_ids"]], device=model.device), output_hidden_states=True, use_cache=False,
                           logits_to_keep=1).hidden_states[layer][0].float()
        for number, line in wanted:
            pair = []
            for start, end in (places[line], places[line + 1]):
                tokens = [i for i, (a, b) in enumerate(read["offset_mapping"]) if a < len(prompt) + end and b > len(prompt) + start]
                pair.append(states[tokens].mean(dim=0).cpu().numpy())
            vectors[number] = pair
    pairs = np.stack([vectors[number] for number in range(len(chosen))])
    return pairs[:, 0], pairs[:, 1]


def shrink(vectors):
    return PCA(min(50, *vectors.shape), random_state=SEED).fit_transform(StandardScaler().fit_transform(vectors))


def score_groups(kinds, changes, texts, box, load, times=1000):
    """Step 7: return each grouping's adjusted Rand index against the kinds of slip, with a 95% range."""
    words = TfidfVectorizer(token_pattern=r"(?u)\w+|[^\w\s]", sublinear_tf=True).fit_transform(texts).toarray()
    ways = {"change inside": shrink(changes), "text of the line": PCA(min(50, *words.shape), random_state=SEED).fit_transform(words),
            "box number": np.reshape(box, (-1, 1)).astype(float), "load": np.reshape(load, (-1, 1)).astype(float)}
    kinds, rng, scores = np.asarray(kinds), np.random.default_rng(SEED), {}
    # Half of the cases each time, without repeats: copies of one case would always agree and push the score up.
    halves = [rng.permutation(len(kinds))[:len(kinds) // 2] for _ in range(times)]
    for name, vectors in ways.items():
        count = min(len(KINDS), len(np.unique(vectors, axis=0)))
        groups = KMeans(count, n_init=10, random_state=SEED).fit_predict(vectors)
        score = adjusted_rand_score(kinds, groups)
        # The spread between halves is as wide as the spread between whole samples of this size.
        spread = np.std([adjusted_rand_score(kinds[half], groups[half]) for half in halves])
        shuffled = [adjusted_rand_score(rng.permutation(kinds), groups) for _ in range(times)]
        scores[name] = {"score": score, "range": [score - 1.96 * spread, score + 1.96 * spread], "shuffled": np.quantile(shuffled, 0.95)}
    return scores


def score_warning(slips, lines, box, load, n, next_ball, rows, times=1000):
    """Step 8: how well can one right line tell that the next will be wrong? 0.5 is guessing, 1 is perfect (AUC)."""
    slips, rows = np.asarray(slips, int), np.asarray(rows)
    simple = np.c_[box, load].astype(float)
    ways = {"inside the model": (lines, 0.001), "box number and load": (simple, 1.0),
            "and row length and next box": (np.c_[simple, n, next_ball].astype(float), 1.0)}
    said = {name: cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=strength, max_iter=3000)), vectors, slips,
                                    groups=rows, cv=GroupKFold(5), method="decision_function") for name, (vectors, strength) in ways.items()}
    rng, names = np.random.default_rng(SEED), np.unique(rows)
    where = {row: np.flatnonzero(rows == row) for row in names}
    drawn = {name: [] for name in ways}
    for _ in range(times):
        cases = np.concatenate([where[row] for row in rng.choice(names, len(names))])
        for name in ways:
            drawn[name].append(roc_auc_score(slips[cases], said[name][cases]))
    scores = {name: {"score": roc_auc_score(slips, said[name]), "range": np.quantile(drawn[name], [0.025, 0.975]).tolist()} for name in ways}
    for rival in list(ways)[1:]:
        gap = np.subtract(drawn["inside the model"], drawn[rival])
        scores[rival]["inside is ahead by"] = [scores["inside the model"]["score"] - scores[rival]["score"], *np.quantile(gap, [0.025, 0.975])]
    return scores


def main(name=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import ask
    from run import DATA, load as load_answers
    name = name or ask.MODEL_NAME
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to(device).eval()
    rows = load_answers(DATA / f"test_{name.split('/')[1]}.jsonl")
    chosen = choose_lines(rows)
    lines, after = read_lines(model, tokenizer, rows, chosen, ask.CHOSEN)
    slips = [i for i, case in enumerate(chosen) if case["slips"]]
    texts = []
    for i in slips:
        start, end = line_places(rows[chosen[i]["row"]]["answer"])[chosen[i]["line"] + 1]
        texts.append(rows[chosen[i]["row"]]["answer"][start:end])

    def column(part, where=range(len(chosen))):
        return [chosen[i][part] for i in where]
    result = {"model": name, "slips": len(slips), "lines": len(chosen),
              "groups": score_groups(column("kind", slips), (after - lines)[slips], texts, column("box", slips), column("load", slips)),
              "warning": score_warning(column("slips"), lines, column("box"), column("load"), column("n"), column("next_ball"), column("row"))}
    (DATA / f"inside_{name.split('/')[1]}.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:])
