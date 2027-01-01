import numpy as np

from boxball import count_solitons, longest_soliton
from facts import read_facts, score, true_facts
from walk import make_problem


def test_true_facts_match_the_simulator():
    rng = np.random.default_rng(0)
    for _ in range(300):
        row = (rng.random(rng.integers(1, 80)) < rng.random()).astype(int).tolist()
        facts = true_facts(row)
        assert (facts["longest soliton"], facts["number of solitons"]) == (longest_soliton(row), count_solitons(row))


def test_facts_are_read_or_left_out():
    assert read_facts("Longest soliton: 4\nnumber of solitons: **7**\nballs lost: No.") == {
        "longest soliton": 4, "number of solitons": 7, "balls lost": "no"}
    assert read_facts("longest soliton: four\nballs lost: 0") == {"longest soliton": None, "number of solitons": None, "balls lost": None}


def test_a_wrong_summary_of_a_right_walk_is_counted():
    rows, said = [], []
    for seed in range(4):
        row, key = make_problem(10, 0.5, seed)
        lines, facts = [str(line) for line in key], true_facts(row)
        if seed == 0:
            lines[2] = "box 9: ball | carrier 0 -> 1 | box now empty"
        if seed == 1:
            facts["longest soliton"] += 1
        about = {"n": 10, "p": 0.5, "seed": seed}
        rows.append({**about, "answer": "\n".join(lines)})
        said.append({**about, "facts": "\n".join(f"{name}: {value}" for name, value in facts.items())})
    result = score(rows, said)
    assert result["all three right"] == {"every line right": [2, 3], "a slip in the walk": [1, 1]}
    assert result["facts"]["every line right"]["longest soliton"] == [2, 1, 0]


def test_running_out_of_memory_loses_no_row():
    """The model gets fewer walks at once until they fit, and every walk is still asked about exactly once."""
    import torch
    from facts import ask_facts

    class Tokens(dict):
        def to(self, device):
            return self

    class Tokenizer:
        pad_token_id = 0

        def apply_chat_template(self, messages, **options):
            return messages[-2]["content"]

        def __call__(self, prompts, **options):
            return Tokens(input_ids=torch.zeros(len(prompts), 1, dtype=torch.long))

        def batch_decode(self, written, **options):
            return ["balls lost: no"] * len(written)

    class Model:
        device = "cpu"

        def generate(self, input_ids, **options):
            if len(input_ids) > 3:
                raise torch.cuda.OutOfMemoryError
            return torch.zeros(len(input_ids), 2, dtype=torch.long)

    rows = [{"n": 10, "p": 0.5, "seed": seed, "answer": "box 1: empty"} for seed in range(20)]
    saved = []
    ask_facts(Model(), Tokenizer(), rows, "one message", 20_000, saved.append)
    assert sorted(row["seed"] for row in saved) == list(range(20))
