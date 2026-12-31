"""Steps 1 to 3: make a row of boxes with its answer key, read a model's answer, and find its first slip.

The model writes one line for each box, and the rules allow only one correct line:

    box 1: ball | carrier 0 -> 1 | box now empty
    box 2: empty | carrier 1 -> 0 | box now ball
"""

import re
import zlib
from typing import NamedTuple

import numpy as np

SIZES = (10, 20, 40, 80)       # boxes in a row
SHARES = (0.2, 0.5, 0.8)       # the chance that a box holds a ball
ROWS_OF_EACH = 200

MISREAD = "misread the box"
MISCOUNTED = "miscounted"
BROKE_RULE = "broke the rule"
LOST_PLACE = "lost its place"
CONTRADICTED = "contradicted itself"
KINDS = (MISREAD, MISCOUNTED, BROKE_RULE, LOST_PLACE, CONTRADICTED)
UNREADABLE, STOPPED = "unreadable", "stopped early"  # not slips: the answer breaks off or leaves the form


class Line(NamedTuple):
    box: int      # counted from 1
    ball: bool    # does the box hold a ball?
    before: int   # balls the carrier holds on arriving
    after: int    # and on leaving
    now: bool     # does the box hold a ball afterwards?

    def __str__(self):
        name = {True: "ball", False: "empty"}
        return f"box {self.box}: {name[self.ball]} | carrier {self.before} -> {self.after} | box now {name[self.now]}"


def make_key(row):
    """Return the only correct answer to a row, as one Line for each box."""
    key, load = [], 0
    for number, box in enumerate(row, 1):
        ball = bool(box)
        after = load + 1 if ball else max(load - 1, 0)
        key.append(Line(number, ball, load, after, not ball and load > 0))
        load = after
    return key


def make_problem(n, p, seed, use="test"):
    """Return a row of n boxes and its answer key. Practice rows and test rows never share a seed."""
    rng = np.random.default_rng(zlib.crc32(f"{use} {n} {p} {seed}".encode()))
    row = [int(ball) for ball in rng.random(n) < p]
    return row, make_key(row)


LINE = re.compile(r"box\s*(\d+)\s*:\s*(ball|empty)\s*\|\s*carrier\s*(-?\d+)\s*(?:->|→|to)\s*(-?\d+)\s*\|\s*box\s*(?:is\s*)?now\s*:?\s*(ball|empty)\s*\.?", re.I)


def read_answer(text):
    """Return one Line for each line about a box, or None where such a line can't be read. Never guesses.

    Spaces, blank lines, bullets, bold marks and any talk before or after the walk are ignored.
    """
    answer = []
    for raw in text.splitlines():
        line = re.sub(r"[*`]", "", raw).strip().lstrip("-• ").strip()
        if not re.match(r"box\s*\d+\s*:", line, re.I):
            continue
        found = LINE.fullmatch(line)
        answer.append(Line(int(found[1]), found[2].lower() == "ball", int(found[3]), int(found[4]),
                           found[5].lower() == "ball") if found else None)
    return answer


def kind_of_slip(line, right):
    """Name what is wrong in the first line that differs from the key, or return None if nothing is.

    The parts are checked in the order they are written, so the earliest wrong part gives the name.
    """
    if line.box != right.box:
        return LOST_PLACE
    if line.ball != right.ball:
        return MISREAD
    if line.before != right.before:
        return MISCOUNTED
    count_wrong, box_wrong = line.after != right.after, line.now != right.now
    if count_wrong and box_wrong:
        # It did something else than the rule says, such as walking past an empty box with balls in hand.
        return BROKE_RULE if abs(line.after - line.before) <= 1 else MISCOUNTED
    if count_wrong:
        return MISCOUNTED
    return CONTRADICTED if box_wrong else None


def first_slip(answer, key):
    """Return (box, kind) for the first line that isn't right, or None if every line is.

    `box` is where the walk had got to, whatever number the model wrote there.
    """
    for right, line in zip(key, answer):
        if line is None:
            return right.box, UNREADABLE
        kind = kind_of_slip(line, right)
        if kind:
            return right.box, kind
    if len(answer) < len(key):
        return len(answer) + 1, STOPPED
    if len(answer) > len(key):
        return len(key) + 1, LOST_PLACE  # it went on to a box that isn't there
    return None
