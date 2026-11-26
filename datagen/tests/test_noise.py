import numpy as np
import pytest
from conftest import make_dict, run1

HZ = 10
DROP = {"logger": {"starts_per_min": 1, "duration_s": {"dist": "constant", "value": 2}}}
EXPECTED_FRAC = 1 / 60 * 2  # starts/s * seconds


def smooth(noise, mean="5", **kw):
    return {"scope": "frame", "type": "smooth", "observed": True, "mean": mean, "reversion_s": 1, "sd": 0.1,
            "noise": noise, **kw}


def markov(noise):
    return {
        "scope": "frame", "type": "markov", "observed": True, "states": ["a", "b"], "initial": {"a": 1, "b": 1},
        "dwell_s": {"a": {"dist": "constant", "value": 3}, "b": {"dist": "constant", "value": 4}},
        "next": {"a": {"b": 1}, "b": {"a": 1}}, "noise": noise,
    }


SHARED = [{"type": "dropout", "shared": "logger"}]


def test_own_dropout_fraction():
    own = [{"type": "dropout", "starts_per_min": 1, "duration_s": {"dist": "constant", "value": 2}}]
    res = run1(make_dict(nodes={"x": smooth(own)}, minutes=200, hz=HZ))
    obs = res.obs_frames["x"]
    assert np.isnan(obs).mean() == pytest.approx(EXPECTED_FRAC, abs=0.01)
    assert not np.isnan(res.clean_frames["x"]).any()


def test_shared_dropout_fraction_and_identical_masks_across_channels():
    d = make_dict(
        nodes={"a": smooth(SHARED), "b": smooth(SHARED, mean="sev"), "m": markov(SHARED)},
        sensor_dropouts=DROP, minutes=200, hz=HZ,
    )
    res = run1(d)
    na, nb = np.isnan(res.obs_frames["a"]), np.isnan(res.obs_frames["b"])
    nm = res.obs_frames["m"] == -1
    assert na.any()
    assert np.array_equal(na, nb)
    assert np.array_equal(na, nm)
    assert na.mean() == pytest.approx(EXPECTED_FRAC, abs=0.01)
    # clean values are untouched
    assert not np.isnan(res.clean_frames["a"]).any()
    assert (res.clean_frames["m"] >= 0).all()
    assert res.obs_frames["m"].dtype == np.int8


def test_shared_mask_differs_between_dropout_names():
    drop = {
        "l1": {"starts_per_min": 1, "duration_s": {"dist": "constant", "value": 2}},
        "l2": {"starts_per_min": 1, "duration_s": {"dist": "constant", "value": 2}},
    }
    d = make_dict(
        nodes={"a": smooth([{"type": "dropout", "shared": "l1"}]), "b": smooth([{"type": "dropout", "shared": "l2"}])},
        sensor_dropouts=drop, minutes=100, hz=HZ,
    )
    res = run1(d)
    assert not np.array_equal(np.isnan(res.obs_frames["a"]), np.isnan(res.obs_frames["b"]))


def test_clean_values_unaffected_by_noise():
    noise = [{"type": "jitter", "sd": 5}, {"type": "outlier", "p": 0.1, "scale": 4}, {"type": "quantize", "step": 0.5}] + SHARED
    noisy = run1(make_dict(nodes={"x": smooth(noise)}, sensor_dropouts=DROP, minutes=20, hz=HZ))
    quiet = run1(make_dict(nodes={"x": smooth([])}, sensor_dropouts=DROP, minutes=20, hz=HZ))
    assert np.array_equal(noisy.clean_frames["x"], quiet.clean_frames["x"])
    assert np.array_equal(quiet.obs_frames["x"], quiet.clean_frames["x"])
    assert not np.allclose(np.nan_to_num(noisy.obs_frames["x"]), noisy.clean_frames["x"])
    assert (noisy.clean_frames["x"] != noisy.obs_frames["x"]).mean() > 0.5
    assert np.array_equal(noisy.clean_frames["sig"], quiet.clean_frames["sig"])


def test_connections_use_clean_values():
    a = smooth([{"type": "jitter", "sd": 5}])
    b = {"scope": "frame", "type": "formula", "observed": True, "expr": "a * 1"}
    res = run1(make_dict(nodes={"a": a, "b": b}, minutes=5, hz=HZ))
    assert np.allclose(res.clean_frames["b"], res.clean_frames["a"])
    assert not np.allclose(res.obs_frames["a"], res.clean_frames["a"])
    assert np.allclose(res.obs_frames["b"], res.clean_frames["a"])  # b has no noise of its own
    assert np.abs(res.obs_frames["a"] - res.clean_frames["a"]).std() > 1


def test_jitter_sd_and_outlier():
    res = run1(make_dict(nodes={"x": smooth([{"type": "jitter", "sd": 2}], mean="0")}, minutes=100, hz=HZ))
    diff = res.obs_frames["x"] - res.clean_frames["x"]
    assert diff.std() == pytest.approx(2, rel=0.05)
    res = run1(make_dict(nodes={"x": smooth([{"type": "outlier", "p": 0.2, "add": 100}], mean="0")}, minutes=100, hz=HZ))
    frac = ((res.obs_frames["x"] - res.clean_frames["x"]) > 50).mean()
    assert frac == pytest.approx(0.2, abs=0.02)


def test_quantize():
    res = run1(make_dict(nodes={"x": smooth([{"type": "quantize", "step": 0.5}])}, minutes=5, hz=HZ))
    obs = res.obs_frames["x"].astype(np.float64)
    assert np.allclose(obs / 0.5, np.round(obs / 0.5), atol=1e-4)


def test_flip_changes_some_categorical_codes():
    res = run1(make_dict(nodes={"m": markov([{"type": "flip", "p": 0.1}])}, minutes=100, hz=HZ))
    changed = (res.obs_frames["m"] != res.clean_frames["m"]).mean()
    assert changed == pytest.approx(0.1, abs=0.02)
    assert set(np.unique(res.obs_frames["m"])) <= {0, 1}


def test_event_noise_drop_and_time_jitter():
    ev = {"scope": "event", "type": "event", "observed": True, "rate_per_min": 30,
          "fields": {"x": {"dist": "constant", "value": 10}}, "noise": [{"type": "drop_event", "p": 1}]}
    res = run1(make_dict(nodes={"ev": ev}, minutes=10, hz=HZ))
    assert len(res.clean_events["ev"]) > 50 and len(res.obs_events["ev"]) == 0
    ev["noise"] = [{"type": "drop_event", "p": 0.5}, {"field": "x", "type": "jitter", "sd": 1}]
    res = run1(make_dict(nodes={"ev": ev}, minutes=10, hz=HZ))
    n_clean, n_obs = len(res.clean_events["ev"]), len(res.obs_events["ev"])
    assert 0.35 * n_clean < n_obs < 0.65 * n_clean
    assert (res.clean_events["ev"].fields["x"] == 10).all()
    assert res.obs_events["ev"].fields["x"].std() > 0.3
    raw = res.raw_events_table("ev")
    assert (raw["clean__x"] == 10).all() and len(raw) == n_obs
    ev["noise"] = [{"type": "time_jitter", "sd_ms": 200}]
    res = run1(make_dict(nodes={"ev": ev}, minutes=10, hz=HZ))
    assert np.all(np.diff(res.obs_events["ev"].t) >= 0)
    assert not np.array_equal(res.obs_events["ev"].frame, res.clean_events["ev"].frame)
