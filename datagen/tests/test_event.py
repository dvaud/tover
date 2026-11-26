import numpy as np
import pytest
from conftest import make_dict, run1

HZ = 10


def ev_node(rate="6", gap=0.0, fields=None, **kw):
    n = {"scope": "event", "type": "event", "observed": True, "rate_per_min": rate, "min_gap_s": gap, **kw}
    if fields:
        n["fields"] = fields
    return n


def events(minutes=200, **kw):
    res = run1(make_dict(nodes={"ev": ev_node(**kw)}, minutes=minutes, hz=HZ), seed=5)
    return res.clean_events["ev"], res


def test_rate_without_gap():
    ev, res = events(rate="6", gap=0)
    assert len(ev) / res.duration_min == pytest.approx(6.0, rel=0.1)
    assert np.all(np.diff(ev.frame) > 0)
    assert np.allclose(ev.t, ev.frame / HZ)


def test_min_gap_lowers_rate_and_is_enforced():
    ev, res = events(rate="6", gap=5)
    rate = len(ev) / res.duration_min
    # renewal process: 1 / (gap + 1/p) with p = 0.01 per frame -> 4 events/min
    assert rate == pytest.approx(4.0, rel=0.1)
    assert rate < 6.0
    assert np.diff(ev.frame).min() >= 5 * HZ


def test_time_varying_rate():
    ev, _ = events(rate="where(t > 6000, 12, 0)")
    assert ev.t.min() > 6000
    assert len(ev) > 0


def test_zero_rate_gives_no_events():
    ev, res = events(minutes=5, rate="0")
    assert len(ev) == 0
    assert res.features["ev__count"] == 0


def test_when_gives_nan_exactly_where_condition_false():
    fields = {"x": {"dist": "normal", "mean": 0, "sd": 1, "when": "t > 60"}}
    ev, _ = events(minutes=10, rate="30", fields=fields)
    x = ev.fields["x"]
    assert len(ev) > 100
    cond = ev.t > 60
    assert cond.any() and (~cond).any()
    assert np.array_equal(np.isnan(x), ~cond)


def test_when_can_reference_earlier_field():
    fields = {
        "responded": {"dist": "bernoulli", "p": 0.5},
        "rt": {"dist": "normal", "mean": 300, "sd": 10, "when": "responded"},
    }
    ev, _ = events(minutes=20, rate="30", fields=fields)
    resp = ev.fields["responded"]
    assert np.array_equal(np.isnan(ev.fields["rt"]), resp == 0)
    assert 0.4 < resp.mean() < 0.6


def test_field_clip_and_environment_sampling():
    fields = {"v": {"dist": "normal", "mean": "10 * sev", "sd": 5, "clip": [0, 3]}}
    ev, _ = events(minutes=10, rate="30", fields=fields)
    assert ev.fields["v"].min() >= 0 and ev.fields["v"].max() <= 3
