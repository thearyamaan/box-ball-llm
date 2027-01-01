"""After the test: why does the small model get box 1 wrong in every row of 80 boxes that starts with a ball?

    python first_box.py

It asks some of the test's rows again, one at a time, to see that the saved answers come from the model and not
from running many rows at once. Then it measures the chance that the model calls box 1 a ball, in fresh rows of
other lengths that all start with a ball. It needs a GPU or an Apple laptop, and a few minutes.
"""

import json

from ask import CHOSEN, MODEL_NAME, messages
from run import DATA, load
from walk import SHARES, make_problem

LENGTHS = (10, 20, 40, 60, 70, 80)
ROWS = 12


def starts_with_a_ball(n, p, count, use="test"):
    """Return the first seeds whose row starts with a ball."""
    return [seed for seed in range(200) if make_problem(n, p, seed, use)[0][0] == 1][:count]


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16).to(device).eval()
    saved = {(row["n"], row["p"], row["seed"]): row["answer"] for row in load(DATA / f"test_{MODEL_NAME.split('/')[1]}.jsonl")}

    def read(row, more=""):
        text = tokenizer.apply_chat_template(messages(row, CHOSEN), tokenize=False, add_generation_prompt=True) + more
        return tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)

    again = {}
    for n in (40, 80):
        same = []
        for p in SHARES:
            for seed in starts_with_a_ball(n, p, ROWS // len(SHARES)):
                tokens = read(make_problem(n, p, seed)[0])
                with torch.inference_mode():
                    written = model.generate(**tokens, max_new_tokens=24, do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)
                line = tokenizer.decode(written[0, tokens["input_ids"].shape[1]:], skip_special_tokens=True).splitlines()[0]
                same.append(line == saved[n, p, seed].splitlines()[0])
        again[f"{n} boxes"] = [sum(same), len(same)]
        print(n, "boxes: the same first line as before in", sum(same), "of", len(same), flush=True)
    ball, empty = (tokenizer.encode(word)[0] for word in (" ball", " empty"))
    chance = {}
    for n in LENGTHS:
        found = []
        for seed in starts_with_a_ball(n, 0.5, ROWS, "look"):
            with torch.inference_mode():
                shares = model(**read(make_problem(n, 0.5, seed, "look")[0], "box 1:"), logits_to_keep=1).logits[0, -1].float().softmax(-1)
            found.append((shares[ball] / (shares[ball] + shares[empty])).item())
        chance[n] = {"average": sum(found) / len(found), "lowest": min(found), "highest": max(found), "rows": len(found)}
        print(n, "boxes: calls box 1 a ball with a chance of", round(chance[n]["average"], 3), flush=True)
    (DATA / "first_box.json").write_text(json.dumps({"model": MODEL_NAME, "same first line": again, "chance of ball": chance}, indent=1) + "\n")


if __name__ == "__main__":
    main()
