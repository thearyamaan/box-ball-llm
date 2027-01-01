"""Step 4: the instructions, and the code that puts a row to the model.

Three ways of asking are tried on 50 practice rows. The one with the highest share of boxes right before
the first slip, averaged over the rows, is kept and then never changed. CHOSEN names it.
"""

from walk import SHARES, SIZES, first_slip, make_key, make_problem, read_answer

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
PRACTICE_ROWS = 50
TOKENS_A_LINE = 24  # a line takes about 19, so this leaves room
CHOSEN = "one message"  # set once, after the practice rows and before the test

RULES = """A carrier walks along a row of boxes from left to right, visiting each box once. It starts with 0 balls.
- If the box holds a ball, the carrier picks it up. The box is now empty.
- If the box is empty and the carrier holds at least one ball, it drops one ball into the box. The box now holds a ball.
- If the box is empty and the carrier holds no balls, nothing changes."""

FORM = """Write one line for each box, in order, exactly like this:
box 1: ball | carrier 0 -> 1 | box now empty
Say what the box holds, how many balls the carrier has before and after, and what the box holds now. Write nothing else."""

STEPS = """For each box, first look up what it holds in the row. Then copy the number of balls the carrier has from the line before. Then apply the rule."""

EXAMPLE = [0, 1, 1, 0, 1, 0, 0, 0]


def show(row):
    return f"Row of {len(row)} boxes (1 is a ball, 0 is empty): " + " ".join(map(str, row))


def messages(row, way):
    """Return the chat that puts one row to the model, in one of the three ways."""
    solved = "\n".join(map(str, make_key(EXAMPLE)))
    if way == "one message":
        return [{"role": "user", "content": f"{RULES}\n\n{FORM}\n\nExample.\n{show(EXAMPLE)}\n{solved}\n\nNow do this one.\n{show(row)}"}]
    rules = f"{RULES}\n\n{FORM}" + (f"\n\n{STEPS}" if way == "example first, with steps" else "")
    return [{"role": "system", "content": rules}, {"role": "user", "content": show(EXAMPLE)},
            {"role": "assistant", "content": solved}, {"role": "user", "content": show(row)}]


WAYS = ("one message", "example first", "example first, with steps")


def practice():
    """Return 50 practice rows as (n, p, seed), spread evenly over the 12 kinds of row."""
    kinds = [(n, p) for n in SIZES for p in SHARES]
    return [(*kinds[i % len(kinds)], i // len(kinds)) for i in range(PRACTICE_ROWS)]


def share_right(text, key):
    """Return the share of boxes that are right before the first slip."""
    slip = first_slip(read_answer(text), key)
    return 1.0 if slip is None else min(slip[0] - 1, len(key)) / len(key)


def answer_all(model, tokenizer, jobs, way, use, room, save):
    """Put every (n, p, seed) to the model and give each answer to `save`. Rows of one length go together.

    `room` is how many tokens, questions and answers together, fit on the GPU at once.
    """
    import torch
    jobs = sorted(jobs, key=lambda job: -job[0])
    start = 0
    while start < len(jobs):
        n = jobs[start][0]
        new = n * TOKENS_A_LINE + 40
        size = max(1, room // (550 + new))  # the longest question takes 549 tokens
        batch = [job for job in jobs[start:start + size] if job[0] == n]
        prompts = [tokenizer.apply_chat_template(messages(make_problem(*job, use)[0], way), tokenize=False, add_generation_prompt=True) for job in batch]
        tokens = tokenizer(prompts, return_tensors="pt", padding=True, padding_side="left").to(model.device)
        with torch.inference_mode():
            # The most likely token every time, with no penalty for repeating: the form repeats itself on purpose.
            written = model.generate(**tokens, max_new_tokens=new, do_sample=False, repetition_penalty=1.0,
                                     temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id)
        for job, answer in zip(batch, tokenizer.batch_decode(written[:, tokens["input_ids"].shape[1]:], skip_special_tokens=True)):
            save(job, answer)
        start += len(batch)
