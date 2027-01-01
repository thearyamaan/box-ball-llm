# Where does a language model lose track of the balls?

Mostly when it has to put one down. Walking along a row of boxes, Qwen2.5-3B makes its first slip at 59% of the boxes where a ball must be dropped, and at 2% of the others, with box 1 left out. When it holds just one ball, it gets 91% of those drops wrong. It never finished a row of 40 or 80 boxes without a slip.

**Watch it happen:** [real runs, box by box](https://thearyamaan.github.io/box-ball-llm/) in your browser.

<img src="figures/where_it_slips.png" width="700" alt="Share of boxes where each model makes its first slip, by what the box asks for. Dropping a ball is hard, and dropping the last one is wrong more than 90% of the time for both models">

The graph leaves out box 1, which has a problem of its own (below). This pattern was noticed after the test. My guess, written before any model saw a row, said something else.

## The test

A carrier walks along a row of boxes. It picks up every ball it meets, and drops one ball into each empty box while it is holding any. This is one step of the [box-ball system](https://github.com/thearyamaan/box-ball-solitons). The model writes one line for each box:

```
box 1: ball | carrier 0 -> 1 | box now empty
box 2: empty | carrier 1 -> 0 | box now ball
```

Only one line is right at each point, so plain code can find the first wrong one and say what kind of slip it is. Two models each did the same 2,400 random rows: 10, 20, 40 or 80 boxes, with 20%, 50% or 80% balls, 200 rows of each kind.

**Rows with every line right, of 200.** The 3B model, with the 1.5B model in brackets:

| Boxes | 20% balls | 50% balls | 80% balls |
|---|---|---|---|
| 10 | 29 (29) | 37 (4) | 68 (29) |
| 20 | 6 (2) | 1 (0) | 18 (5) |
| 40 | 0 (0) | 0 (0) | 0 (0) |
| 80 | 0 (0) | 0 (0) | 0 (0) |

**The first slip in the other rows:**

| Slip | Meaning | 3B | 1.5B |
|---|---|---|---|
| Miscounted | The number of balls the carrier holds is wrong | 939 | 281 |
| Broke the rule | It did something the rule doesn't allow, such as passing an empty box without dropping a ball | 558 | 0 |
| Misread the box | It says a ball is there when it isn't, or the other way round | 478 | 1,796 |
| Contradicted itself | The count is right, but the box it leaves behind doesn't match | 266 | 250 |
| Lost its place | It skipped, repeated or added a box | 0 | 4 |

No slip came from an answer that was cut short or couldn't be read.

To check the names, I read 30 slips myself, with 4 to 7 of each kind drawn at random. I followed the same written definitions and saw the program's answers only at the end. We agreed on [all 30](data/read_30.csv).

## A long row or a full carrier?

The carrier fills up as it walks, so the two are tangled. Three comparisons pull them apart. Each changes one thing and holds the rest the same. They were set before the test. The numbers say how many more slips, in percentage points, come on the second side, with a 95% range:

| | First side | Second side | Held the same | 3B | 1.5B |
|---|---|---|---|---|---|
| Load | 1 to 4 balls in hand | 5 or more | Box number | +5.8 (3.5 to 8.0) | +3.6 (−2.2 to 9.3) |
| Walk | Boxes 1 to 10 | Box 11 and later | Balls in hand | +3.7 (1.7 to 5.7) | +14.0 (11.6 to 17.1) |
| Length | Rows of 10 or 20 | Rows of 40 or 80 | Box number and balls in hand | +7.4 (6.6 to 8.2) | +8.9 (8.0 to 9.9) |

All three matter for the 3B model, but none of them comes close to the gap between dropping a ball and everything else.

Most of the length effect comes from a single box. When a row of 80 starts with a ball, both models get box 1 wrong every time, 305 times out of 305. Without box 1, the length effect is 1.7 points for the 3B model and 4.3 for the 1.5B. Underneath, the change is gradual: the 1.5B model's chance of calling that first box a ball falls from 92% in rows of 10 to 40% in rows of 80. It always writes the likelier word, so a slow slide becomes a sudden flip.

## Does the slip show inside the model?

**Kinds of slip.** The change inside the model, from the last right line to the first wrong one, was sorted into five groups and compared with the five kinds of slip (adjusted Rand index: 0 is chance, 1 is a perfect match).

| Groups made from | 3B | 1.5B |
|---|---|---|
| The change inside the model | 0.23 (0.21 to 0.26) | **0.30** (0.27 to 0.33) |
| The text of the wrong line | 0.22 (0.19 to 0.24) | 0.04 (0.03 to 0.05) |
| The box number | 0.12 | −0.03 |
| The balls in hand | 0.12 | −0.01 |
| *Added later:* dropping the last ball, another ball, or none | **0.27** | 0.09 |

Looking inside helps for the 1.5B model. For the 3B model it does no better than the text or a simple rule.

**A warning.** Can a simple classifier look at one right line and tell that the next will be wrong? (AUC: 0.5 is guessing, 1 is perfect.)

| What the classifier sees | 3B | 1.5B |
|---|---|---|
| Inside the model | 0.97 | 0.93 |
| Box number and balls in hand | 0.66 | 0.69 |
| The same, with row length and the next box | 0.84 | 0.70 |
| *Added later:* each load paired with what the next box holds | **0.98** | **0.96** |

The first three rows, which were planned, look like a hidden warning. The last one takes that back. Knowing the balls in hand and the next box is enough to tell, so this is no evidence that the model senses a slip coming.

## Would you trust its summary?

After each walk, the model was asked for three facts about it.

| After a walk with every line right | 3B, 159 walks | 1.5B, 69 walks |
|---|---|---|
| Longest soliton right | 80 | 64 |
| Number of solitons right | 33 | 30 |
| Said no ball was lost, which is always true | 159 | 10 |
| All three right | 28 | 0 |

So a perfect walk often ends in a wrong summary. The 3B model said "no ball lost" after all 2,400 walks, including the 2,241 with a slip, so that answer doesn't show that it checked.

## What I guessed

[The guess](GUESS.md) was written before the test. The 3B model is the main one.

| Question | Guess | Result |
|---|---|---|
| 10 boxes, 20% balls, fully right | 140 of 200 | 29 |
| 20 boxes, 80% balls, fully right | 85 of 200 | 18 |
| 80 boxes, 20% balls, fully right | 10 of 200 | 0 |
| 80 boxes, 80% balls, fully right | 3 of 200 | 0 |
| Most common slip | Misread the box | Miscounted. It is "misread the box" for the 1.5B model |
| What matters more | A long row | Not clear. Length had the largest effect, but most of it was box 1 |

I expected finding the box to be hard, and adding or subtracting 1 to be easy. For the 3B model it was the other way round.

## Limits

- Two small models from one family, one task and one way of asking. The models always wrote the likeliest word.
- Only the first slip in each row counts, and it comes early. Half of the 3B model's rows of 20 had gone wrong by box 6, so this says little about long walks.
- The dropping pattern and the rows marked "added later" were found in the same data they are tested on. They need new rows to confirm them.
- This shows where the models slip, not why. Another form for the answers might change it.

<details><summary>How the instructions were chosen</summary>

Three ways of asking were tried on 50 practice rows, which aren't in the test. The numbers are the share of boxes right before the first slip, and the rows that went wrong before box 5.

| Way of asking | 3B | 1.5B |
|---|---|---|
| One message | **27.3%**, 25 of 50 | **15.5%**, 33 of 50 |
| Example first | 23.7%, 29 of 50 | 11.4%, 35 of 50 |
| Example first, with steps | 21.5%, 28 of 50 | 11.3%, 35 of 50 |

The 1.5B model went first and slipped before box 5 on most rows, so the 3B model became the main one. It also chose the way of asking, and both models then got the same test.

</details>

## Closest earlier work

- [The Illusion of Thinking](https://arxiv.org/abs/2506.06941) tests reasoning models on puzzles that code can check, and finds that they collapse once a puzzle is complex enough. [A comment on it](https://arxiv.org/abs/2506.09250) argues that some of those failures came from the test, such as answers running out of room. Here every answer had room to finish.
- [The Illusion of Procedural Reasoning](https://arxiv.org/abs/2511.14777) gives models a small machine to run one step at a time. It is the closest in design.
- [When LLMs Stop Following Steps](https://arxiv.org/abs/2605.00817) finds that the share of steps done before the first error falls as a calculation gets longer.
- [Entity Tracking in Language Models](https://arxiv.org/abs/2305.02363) asks models for the state of things after a series of changes.
- [Can LLMs subtract numbers?](https://arxiv.org/abs/2511.02795) finds subtraction much weaker than addition in eight models. Dropping a ball is a subtraction, so this may be related.
- [Reasoning Models Know When They're Right](https://arxiv.org/abs/2504.05419) predicts from inside a model whether a coming answer will be right.
- [Learning Elementary Cellular Automata with Transformers](https://arxiv.org/abs/2412.01417) trains models on simple cellular automata. They do well on one step and much worse over several.

A search on 1 January 2027 found no earlier test of language models on the box-ball system. It was a short search, so there may be one.

## Files

| File | What it does |
|---|---|
| `walk.py` | Makes a row and its answer key, reads an answer, finds the first slip |
| `ask.py`, `run.py` | The instructions, and the code that puts the rows to a model and saves its answers word for word |
| `results.py` | Rows fully right, kinds of slip, and the three comparisons |
| `inside.py` | Groups the changes inside the model, and tests the warning |
| `facts.py` | Asks for the three facts and checks them |
| `extra.py`, `first_box.py` | Everything that was added after the test, and the graph |
| `make_page.py`, `docs/` | The website, built from the saved answers. The runs on it were drawn at random |
| `boxball.py` | The simulator from [box-ball-solitons](https://github.com/thearyamaan/box-ball-solitons), unchanged. The answer keys are checked against it on 1,000 random rows |
| `data/` | All 4,800 answers, the practice rows, the facts and every result |

```bash
pip install -r requirements.txt
pytest
python results.py Qwen/Qwen2.5-3B-Instruct
python extra.py
```

These use the saved answers and need no GPU. The models are [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) and [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), run on free GPUs from Kaggle and Colab.
