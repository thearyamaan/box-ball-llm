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

Qwen2.5-1.5B-Instruct on the practice rows:

| Way of asking | Boxes right before the first slip | Rows wrong before box 5 |
|---|---|---|
| One message | **15.5%** | 33 of 50 |
| Example first | 11.4% | 35 of 50 |
| Example first, with steps | 11.3% | 35 of 50 |

It keeps to the form but goes wrong almost at once, so there is little of a walk to study. That's why a larger model, Qwen2.5-3B-Instruct, becomes the main one. The way of asking is chosen on the larger model's practice rows, and both models then get the same test. I wrote this paragraph before the larger model had answered anything.

**A long row or a full carrier?** The carrier fills up as it walks, so the two are tangled. Three comparisons pull them apart. Each changes one thing and holds the rest the same:

| Comparison | One side | The other | Held the same |
|---|---|---|---|
| Load | 1 to 4 balls in hand | 5 or more | Box number |
| Walk | Boxes 1 to 10 | Box 11 and later | Balls in hand |
| Length | Rows of 10 or 20 | Rows of 40 or 80 | Box number and balls in hand |

What the box holds is always the same on both sides. A comparison counts only with at least 100 cases on each side, and the 95% range comes from drawing whole rows again and again. These limits were set before the test. On made-up models that slip for one known reason, each comparison finds that reason and no other.

**Looking inside.** The model reads its own answer again, and one vector stands for each line.

- *Kinds of slip.* The change from the last right line to the first wrong one is sorted into five groups and compared with the five kinds of slip. The rivals are groups made from the text of the wrong line, the box number and the load. The kind of slip can be read from the text, so text is a strong rival.
- *A warning.* A simple classifier sees one right line and says whether the next one will be wrong. It has to beat one that sees only the box number and the load.

**Its own summary.** After the walk, the model is asked for three facts about it: the longest soliton, the number of solitons, and whether any ball was lost. The question says how to read each one off the lines. What counts most is how often the summary is wrong when every line of the walk was right.

## Files

| File | What it does |
|---|---|
| `walk.py` | Makes a row and its answer key, reads an answer, finds the first slip |
| `ask.py` | The instructions, in three versions, and the practice rows |
| `run.py` | Puts the rows to a model and saves its answers word for word |
| `results.py` | How far the model gets, its kinds of slip, and the three comparisons |
| `inside.py` | Groups the changes inside the model, and tests the warning |
| `facts.py` | Asks for the three facts and checks them |
| `boxball.py` | The simulator from [box-ball-solitons](https://github.com/thearyamaan/box-ball-solitons), unchanged. The answer keys are checked against it on 1,000 random rows |

```bash
pip install -r requirements.txt
pytest
python run.py practice
```

The models are [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) and [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). They run on a free Colab T4.
