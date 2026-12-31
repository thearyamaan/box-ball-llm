"""Steps 4 and 5: put the rows to a model and save what it writes, word for word.

    python run.py practice                           the 50 practice rows, asked in three ways
    python run.py test                               the 2,400 test rows, asked in the chosen way
    python run.py test Qwen/Qwen2.5-3B-Instruct      the same with another model

Answers go to data/, one per line, as they are written. A run that stops carries on where it was.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import ask
from ask import MODEL_NAME, WAYS, answer_all, practice, share_right
from walk import ROWS_OF_EACH, SHARES, SIZES, first_slip, make_problem, read_answer

DATA = Path(__file__).parent / "data"
AT_ONCE = 4800  # boxes read together: 60 rows of 80, or 480 rows of 10. This fits on a free Colab T4


def test_rows():
    return [(n, p, seed) for n in SIZES for p in SHARES for seed in range(ROWS_OF_EACH)]


def load(path):
    """Return the saved answers, leaving out a last line that was cut off."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def run(model, tokenizer, jobs, way, use, path, at_once=AT_ONCE):
    """Ask for every answer that isn't in the file yet."""
    path.parent.mkdir(exist_ok=True)
    done = {(row["n"], row["p"], row["seed"]) for row in load(path) if row["way"] == way}
    with open(path, "a", encoding="utf-8") as file:
        def save(job, answer):
            n, p, seed = job
            file.write(json.dumps({"n": n, "p": p, "seed": seed, "way": way, "answer": answer}) + "\n")
            file.flush()
        answer_all(model, tokenizer, [job for job in jobs if job not in done], way, use, at_once, save)


def compare_ways(rows):
    """Return, for each way of asking, the average share of boxes right before the first slip, and how many
    rows went wrong before box 5."""
    shares, early = defaultdict(list), defaultdict(int)
    for row in rows:
        key = make_problem(row["n"], row["p"], row["seed"], "practice")[1]
        slip = first_slip(read_answer(row["answer"]), key)
        shares[row["way"]].append(share_right(row["answer"], key))
        early[row["way"]] += slip is not None and slip[0] < 5
    return {way: (sum(s) / len(s), early[way], len(s)) for way, s in shares.items()}


def main(use, name=MODEL_NAME):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to(device).eval()
    path = DATA / f"{use}_{name.split('/')[1]}.jsonl"
    if use == "practice":
        for way in WAYS:
            run(model, tokenizer, practice(), way, use, path)
        for way, (share, early, rows) in compare_ways(load(path)).items():
            print(f"{way}: {share:.1%} of boxes right before the first slip; {early} of {rows} rows went wrong before box 5")
    else:
        assert ask.CHOSEN in WAYS, "choose a way of asking on the practice rows first"
        run(model, tokenizer, test_rows(), ask.CHOSEN, use, path)
        print(len(load(path)), "answers saved in", path)


if __name__ == "__main__":
    main(*sys.argv[1:])
