# Where does a language model lose track of the balls?

A small, exact test of how a language model follows a rule for many steps. It is in progress: the test is built, and the results aren't in yet. My guess is in [GUESS.md](GUESS.md), written before any model saw a row.

## The test

A carrier walks along a row of boxes. It picks up every ball it meets, and drops one ball into each empty box while it is holding any. This is one step of the [box-ball system](https://github.com/thearyamaan/box-ball-solitons). The model has to write one line for each box:

```
box 1: ball | carrier 0 -> 1 | box now empty
box 2: empty | carrier 1 -> 0 | box now ball
```

There is only one correct line at each point, so plain code can find the exact box where the model first goes wrong, and say how:

| Slip | Meaning |
|---|---|
| Misread the box | It says a ball is there when it isn't, or the other way round |
| Miscounted | The number of balls the carrier holds is wrong |
| Broke the rule | It did something the rule doesn't allow, such as passing an empty box without dropping a ball |
| Lost its place | It skipped, repeated or added a box |
| Contradicted itself | The count is right, but the box it leaves behind doesn't match |

An answer that leaves the form is called unreadable, and one that ends early is called stopped. The code never guesses what the model meant.

## The rows

2,400 random rows: 10, 20, 40 or 80 boxes, each box holding a ball with a chance of 20%, 50% or 80%, and 200 rows of each kind.

**Choosing the instructions.** Three ways of asking are tried on 50 separate practice rows. The one with the highest share of boxes right before the first slip is kept, and nothing about it changes after that. No practice row is used in the test.

## Files

| File | What it does |
|---|---|
| `walk.py` | Makes a row and its answer key, reads an answer, finds the first slip |
| `ask.py` | The instructions, in three versions, and the practice rows |
| `run.py` | Puts the rows to a model and saves its answers word for word |
| `boxball.py` | The simulator from [box-ball-solitons](https://github.com/thearyamaan/box-ball-solitons), unchanged. The answer keys are checked against it on 1,000 random rows |

```bash
pip install -r requirements.txt
pytest
python run.py practice
```

The model is [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). It runs on a free Colab T4.
