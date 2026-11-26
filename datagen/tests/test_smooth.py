import numpy as np
import pytest
from conftest import make_dict, run1

HZ = 10
TAU = 2.0


def smooth_run(mean="5", sd=1.5, tau=TAU, minutes=200, clip=None, seed=2):
    n = {"scope": "frame", "type": "smooth", "mean": mean, "reversion_s": tau, "sd": sd}
    if clip:
        n["clip"] = clip
    return run1(make_dict(nodes={"x": n}, minutes=minutes, hz=HZ), seed=seed).clean_frames["x"].astype(np.float64)


@pytest.fixture(scope="module")
def x():
    return smooth_run()


def test_mean_and_sd(x):
    assert x.mean() == pytest.approx(5.0, abs=0.15)
    assert x.std() == pytest.approx(1.5, abs=0.06)


def test_lag1_autocorrelation_matches_a(x):
    a = np.exp(-(1 / HZ) / TAU)
    xc = x - x.mean()
    r1 = np.dot(xc[1:], xc[:-1]) / np.dot(xc, xc)
    assert r1 == pytest.approx(a, abs=0.01)


def test_slower_reversion_is_smoother():
    fast = smooth_run(tau=0.2, minutes=20)
    slow = smooth_run(tau=20, minutes=20)
    assert np.abs(np.diff(slow)).mean() < np.abs(np.diff(fast)).mean()


def test_tracks_time_varying_mean():
    x = smooth_run(mean="where(t > 600, 10, 0)", sd=0.1, tau=1, minutes=20)
    assert x[: 500 * HZ].mean() == pytest.approx(0, abs=0.1)
    assert x[700 * HZ :].mean() == pytest.approx(10, abs=0.1)


def test_zero_sd_is_deterministic_mean():
    x = smooth_run(mean="3", sd=0, minutes=2)
    assert np.allclose(x, 3, atol=1e-5)


def test_clip_applies():
    x = smooth_run(mean="0", sd=2, minutes=5, clip=[-1, 1])
    assert x.min() >= -1 and x.max() <= 1
