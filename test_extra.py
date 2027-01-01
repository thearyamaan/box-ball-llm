import numpy as np
import pytest

from extra import JOBS, by_job, put_down, simple_rivals
from results import cases
from test_results import pretend


def drops(line):
    return not line.ball and line.before > 0


def test_every_box_has_exactly_one_job():
    for ball in (True, False):
        for load in range(12):
            assert sum(bool(asks({"ball": ball, "load": load})) for asks in JOBS.values()) == 1


def test_it_finds_the_job_a_model_is_bad_at():
    found = cases(pretend(lambda line, n: 0.3 if not line.ball and line.before == 1 else 0.01))
    shares = {job: slips / boxes for job, (slips, boxes) in by_job(found).items()}
    assert shares.pop("Put down a ball, holding 1") == pytest.approx(0.3, abs=0.03)
    assert max(shares.values()) < 0.03
    sides, later = put_down(found), [case for case in found if case["box"] > 1]
    assert sum(boxes for _, boxes in sides.values()) == len(later) < len(found)
    assert sum(slips for slips, _ in sides.values()) == sum(case["slipped"] for case in later)


def test_the_simple_rival_sees_a_slip_that_depends_on_the_job_and_nothing_else():
    rng, chosen = np.random.default_rng(0), []
    for row in range(1500):
        ball, load, box = bool(rng.random() < 0.5), int(rng.integers(0, 9)), int(rng.integers(1, 40))
        for blind in (False, True):
            slips = bool(rng.random() < 0.5) if blind else not ball and load > 0
            chosen.append({"row": row, "n": 40, "box": box, "load": load, "next_ball": ball, "slips": slips, "blind": blind,
                           "kind": ("miscounted" if load == 1 else "misread the box") if slips else None})
    seen = simple_rivals([case for case in chosen if not case["blind"]], times=50)
    assert seen["warning"]["score"] > 0.99 and seen["groups"] > 0.99
    assert abs(simple_rivals([case for case in chosen if case["blind"]], times=50)["warning"]["score"] - 0.5) < 0.05
