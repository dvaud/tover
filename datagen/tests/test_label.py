import numpy as np
import pytest
from conftest import build, make_dict, run1

from sdg import dists
from sdg.ml import assign_stages
from sdg.session import _stage

STAGES = [("lo", 0.4), ("mid", 0.7), ("hi", 1.0)]


@pytest.fixture(scope="module")
def cs():
    d = make_dict(label={"node": "sev", "stages": [{"name": n, "max": m} for n, m in STAGES]})
    return build(d)


CASES = [
    (-5.0, "lo"),
    (0.0, "lo"),
    (0.39, "lo"),
    (0.4, "lo"),          # max is inclusive
    (0.4000001, "mid"),
    (0.7, "mid"),
    (0.70001, "hi"),
    (1.0, "hi"),
    (1.5, "hi"),          # above the last max -> last stage
]


@pytest.mark.parametrize(("value", "stage"), CASES)
def test_session_stage_boundaries(cs, value, stage):
    assert _stage(cs, value) == stage


def test_session_stage_nan_is_empty(cs):
    assert _stage(cs, float("nan")) == ""


def test_session_stage_above_last_max_counts_warning(cs):
    dists.WARNINGS.clear()
    _stage(cs, 5.0)
    assert dists.WARNINGS["label above last stage max (last stage used)"] == 1
    dists.WARNINGS.clear()


def test_assign_stages_boundaries():
    values = np.array([v for v, _ in CASES])
    out = assign_stages(values, STAGES)
    assert list(out) == [s for _, s in CASES]


def test_assign_stages_agrees_with_session_stage(cs):
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.uniform(-0.2, 1.3, 200), [0.4, 0.7, 1.0]])
    ml = assign_stages(values, STAGES)
    assert list(ml) == [_stage(cs, float(v)) for v in values]
    dists.WARNINGS.clear()


def test_assign_stages_single_stage():
    assert list(assign_stages(np.array([-1.0, 0.0, 3.0]), [("only", 0.0)])) == ["only"] * 3


def test_session_result_carries_label_and_stage():
    d = make_dict(label={"node": "sev", "stages": [{"name": n, "max": m} for n, m in STAGES]})
    res = run1(d)
    assert res.label == res.participant_values["sev"]
    assert res.stage == _stage(build(d), res.label)
    assert res.truth["label"] == res.label
