"""Step 9: when the walk is done, ask the model three facts about it, and check each one.

    python facts.py                            the small model, about its own answers from run.py
    python facts.py Qwen/Qwen2.5-3B-Instruct   another model

The facts are the longest soliton, the number of solitons, and whether any ball was lost. The question says how
to read each one off the walk, so a model that wrote every line right has all it needs. The interesting cases are
the rows where every line was right and the summary is still wrong.
"""

import json
import re
import sys

from walk import first_slip, make_problem, read_answer

QUESTION = """Now read three facts off your lines.
- The longest soliton is as long as the most balls the carrier ever held.
- The number of solitons is the number of balls that have an empty box straight after them. A ball in the last box counts too.
- A ball is lost if it is neither in a box nor with the carrier at the end.

Answer in exactly this form and write nothing else:
longest soliton: <number>
number of solitons: <number>
balls lost: <yes or no>"""

FACTS = ("longest soliton", "number of solitons", "balls lost")


def true_facts(row):
    """Return the right answers. No ball is ever lost, so the last one is always no."""
    load = most = 0
    for ball in row:
        load = load + 1 if ball else max(load - 1, 0)
        most = max(most, load)
    return {"longest soliton": most, "number of solitons": sum(a and not b for a, b in zip(row, row[1:] + [0])), "balls lost": "no"}


def read_facts(text):
    """Return the three facts the model gives. One that isn't there, or can't be read, is None."""
    found = {}
    for fact in FACTS:
        value = re.search(rf"{fact}\s*:\s*[*<]*(\d+|yes|no)\b", text.replace("*", ""), re.I)
        value = value[1].lower() if value else None
        wants_number = fact != "balls lost"
        found[fact] = None if value is None or value.isdigit() != wants_number else int(value) if wants_number else value
    return found


def ask_facts(model, tokenizer, rows, way, room, save, use="test"):
    """Show the model its own walk and ask for the three facts. Rows of one length go together."""
    import torch
    from ask import messages
    rows, start = sorted(rows, key=lambda row: -len(row["answer"])), 0
    while start < len(rows):
        size = max(1, room // (900 + len(rows[start]["answer"]) // 2))  # a token is at least two characters here
        batch = rows[start:start + size]
        prompts = [tokenizer.apply_chat_template(
            messages(make_problem(row["n"], row["p"], row["seed"], use)[0], way)
            + [{"role": "assistant", "content": row["answer"]}, {"role": "user", "content": QUESTION}],
            tokenize=False, add_generation_prompt=True) for row in batch]
        tokens = tokenizer(prompts, return_tensors="pt", padding=True, padding_side="left").to(model.device)
        try:
            with torch.inference_mode():
                written = model.generate(**tokens, max_new_tokens=60, do_sample=False, repetition_penalty=1.0, temperature=None,
                                         top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id)
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
            torch.cuda.empty_cache()
            room = room * 2 // 3
            print("fewer walks at once:", room, flush=True)
            continue
        for row, text in zip(batch, tokenizer.batch_decode(written[:, tokens["input_ids"].shape[1]:], skip_special_tokens=True)):
            save({"n": row["n"], "p": row["p"], "seed": row["seed"], "facts": text})
        start += len(batch)


def score(rows, said, use="test"):
    """Return how often each fact is right, for walks with every line right and for the others."""
    texts = {(row["n"], row["p"], row["seed"]): row["facts"] for row in said}
    counts = {walk: {fact: [0, 0, 0] for fact in FACTS} for walk in ("every line right", "a slip in the walk")}  # right, wrong, not given
    all_three = {walk: [0, 0] for walk in counts}
    for row in rows:
        boxes, key = make_problem(row["n"], row["p"], row["seed"], use)
        walk = "a slip in the walk" if first_slip(read_answer(row["answer"]), key) else "every line right"
        given, right = read_facts(texts[row["n"], row["p"], row["seed"]]), true_facts(boxes)
        for fact in FACTS:
            counts[walk][fact][2 if given[fact] is None else int(given[fact] != right[fact])] += 1
        all_three[walk][0] += given == right
        all_three[walk][1] += 1
    return {"facts": counts, "all three right": all_three}


def main(name=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import ask
    from run import DATA, ROOM, load
    name = name or ask.MODEL_NAME
    rows = load(DATA / f"test_{name.split('/')[1]}.jsonl")
    path = DATA / f"facts_{name.split('/')[1]}.jsonl"
    done = {(row["n"], row["p"], row["seed"]) for row in load(path)}
    left = [row for row in rows if (row["n"], row["p"], row["seed"]) not in done]
    if left:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to(device).eval()
        with open(path, "a", encoding="utf-8") as file:
            ask_facts(model, tokenizer, left, ask.CHOSEN, ROOM, lambda record: file.write(json.dumps(record) + "\n"))
    result = score(rows, load(path))
    for walk, facts in result["facts"].items():
        same, total = result["all three right"][walk]
        print(f"{walk}: {total} walks, all three facts right in {same}")
        for fact, (right, wrong, missing) in facts.items():
            print(f"  {fact}: right {right}, wrong {wrong}, not given {missing}")
    (DATA / f"facts_{name.split('/')[1]}.json").write_text(json.dumps({"model": name, **result}, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
