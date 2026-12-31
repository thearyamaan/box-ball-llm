import json

import ask
import run
from ask import practice
from run import compare_ways, load, test_rows as all_rows
from walk import make_problem


def answers(jobs, way, spoil=()):
    return [{"n": n, "p": p, "seed": seed, "way": way,
             "answer": "\n".join("box 1: oops" if (n, p, seed) in spoil and i == 0 else str(line)
                                 for i, line in enumerate(make_problem(n, p, seed, "practice")[1]))} for n, p, seed in jobs]


def test_there_are_2400_different_rows_to_test():
    assert len(set(all_rows())) == 2400


def test_the_ways_are_compared_by_boxes_right_before_the_first_slip():
    jobs = practice()
    result = compare_ways(answers(jobs, "one message") + answers(jobs, "example first", spoil=jobs[:10]))
    assert result == {"one message": (1.0, 0, 50), "example first": (0.8, 10, 50)}


def test_a_stopped_run_carries_on(tmp_path, monkeypatch):
    asked = []

    def pretend(model, tokenizer, jobs, way, use, at_once, save):
        for job in jobs:
            asked.append(job)
            save(job, "text")
    monkeypatch.setattr(run, "answer_all", pretend)
    path, jobs = tmp_path / "data" / "x.jsonl", practice()
    run.run(None, None, jobs[:20], "one message", "practice", path)
    path.write_text(path.read_text() + '{"n": 10, "p"')  # cut off halfway through a line
    path.write_text(path.read_text() + "\n")
    run.run(None, None, jobs, "one message", "practice", path)
    assert sorted(asked) == sorted(jobs) and len(load(path)) == 50


def test_practice_and_test_ways_exist():
    assert ask.CHOSEN is None or ask.CHOSEN in ask.WAYS
