import numpy as np
import pytest

from sdg import features as F
from sdg.noise import EventTable
from sdg.validate import FeatureItem

NAN = float("nan")
X = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
TM = np.array([0.0, 1.0, 2.0, 3.0, 4.0])


def cont(name, x, tm):
    return F.CONTINUOUS[name](np.asarray(x, dtype=np.float64), np.asarray(tm, dtype=np.float64))


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("mean", 3.0),
        ("sd", np.sqrt(2.5)),
        ("median", 3.0),
        ("p10", 1.4),
        ("p90", 4.6),
        ("cv", np.sqrt(2.5) / 3),
        ("slope_per_min", 1.0),
        ("missing_frac", 0.0),
    ],
)
def test_continuous_known_answers(name, expected):
    assert cont(name, X, TM) == pytest.approx(expected)


def test_slope_uses_time_axis():
    assert cont("slope_per_min", X, TM * 2) == pytest.approx(0.5)
    assert cont("slope_per_min", [4, 3, 2, 1], [0, 1, 2, 3]) == pytest.approx(-1.0)
    assert np.isnan(cont("slope_per_min", [1, 2, 3], [5, 5, 5]))


def test_continuous_nan_handling():
    x = [1.0, NAN, 3.0, 5.0, NAN]
    tm = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert cont("mean", x, tm) == pytest.approx(3.0)
    assert cont("sd", x, tm) == pytest.approx(2.0)
    assert cont("median", x, tm) == pytest.approx(3.0)
    assert cont("missing_frac", x, tm) == pytest.approx(0.4)
    slope = np.polyfit([0, 2, 3], [1, 3, 5], 1)[0]
    assert cont("slope_per_min", x, tm) == pytest.approx(slope)
    inf = [1.0, np.inf, 3.0]
    assert cont("mean", inf, [0, 1, 2]) == pytest.approx(2.0)
    assert cont("missing_frac", inf, [0, 1, 2]) == pytest.approx(1 / 3)


@pytest.mark.parametrize("name", [n for n in F.CONTINUOUS if n != "missing_frac"])
def test_fewer_than_two_valid_points_is_nan(name):
    assert np.isnan(cont(name, [NAN, 7.0, NAN], [0, 1, 2]))
    assert np.isnan(cont(name, [NAN, NAN], [0, 1]))
    assert np.isnan(cont(name, [], []))


def test_missing_frac_edge_cases():
    assert cont("missing_frac", [NAN, NAN, 7.0], [0, 1, 2]) == pytest.approx(2 / 3)
    assert np.isnan(cont("missing_frac", [], []))


def test_cv_with_zero_mean_is_nan():
    assert np.isnan(cont("cv", [-1.0, 1.0], [0, 1]))


# ---- categorical ----------------------------------------------------------------------------------------------
def cat(name, codes, k=3, hz=2.0, dur=0.5):
    fn, per_state = F.CATEGORICAL[name]
    out = fn(np.asarray(codes, dtype=np.int8), k, hz, dur)
    return out, per_state


CODES = [0, 0, 1, 1, 1, 2, 0, 0]  # runs: 0x2, 1x3, 2x1, 0x2


def test_occupancy():
    out, per_state = cat("occupancy", CODES)
    assert per_state
    assert out == pytest.approx([4 / 8, 3 / 8, 1 / 8])
    assert sum(out) == pytest.approx(1)


def test_mean_dwell():
    out, _ = cat("mean_dwell_s", CODES)
    assert out == pytest.approx([1.0, 1.5, 0.5])  # frames / hz: (2+2)/2/2, 3/2, 1/2


def test_entries_and_transitions_per_min():
    out, per_state = cat("entries_per_min", CODES)
    assert per_state
    assert out == pytest.approx([2.0, 2.0, 2.0])  # entries 0:1, 1:1, 2:1 over 0.5 min
    t, per_state = cat("transitions_per_min", CODES)
    assert not per_state
    assert t == pytest.approx([6.0])


def test_categorical_missing_frac():
    out, per_state = cat("missing_frac", [0, -1, -1, 1])
    assert not per_state and out == pytest.approx([0.5])
    assert cat("missing_frac", [])[0][0] != cat("missing_frac", [])[0][0]  # NaN for empty


def test_categorical_with_missing_codes():
    codes = [0, 0, -1, -1, 1, 1, 1, -1, 0]
    occ, _ = cat("occupancy", codes)
    assert occ == pytest.approx([0.5, 0.5, 0.0])  # 3 of 6 valid frames each
    dwell, _ = cat("mean_dwell_s", codes)
    assert dwell[0] == pytest.approx(1.5 / 2)  # runs of length 2 and 1 -> 1.5 frames at 2 Hz
    assert dwell[1] == pytest.approx(3 / 2)
    assert np.isnan(dwell[2])
    # dropouts break runs: no transition between valid frames, so none counted
    assert cat("transitions_per_min", codes)[0] == pytest.approx([0.0])
    assert cat("entries_per_min", codes)[0] == pytest.approx([0.0, 0.0, 0.0])
    assert cat("missing_frac", codes)[0] == pytest.approx([3 / 9])


def test_categorical_fewer_than_two_valid_is_nan():
    for name in ("occupancy", "mean_dwell_s", "entries_per_min"):
        out, _ = cat(name, [0, -1, -1])
        assert all(np.isnan(v) for v in out) and len(out) == 3
    out, _ = cat("transitions_per_min", [-1, -1, 1])
    assert np.isnan(out[0])
    assert cat("missing_frac", [0, -1, -1])[0] == pytest.approx([2 / 3])


# ---- events ---------------------------------------------------------------------------------------------------
def test_event_stats():
    assert F.EVENT["count"](3, 2.0) == 3.0
    assert F.EVENT["rate_per_min"](3, 2.0) == pytest.approx(1.5)
    assert np.isnan(F.EVENT["rate_per_min"](3, 0.0))
    assert F.EVENT["count"](0, 2.0) == 0.0


# ---- extract / names ------------------------------------------------------------------------------------------
def test_extract_and_expand_names():
    items = [
        FeatureItem("x", None, "continuous", ["mean", "missing_frac"]),
        FeatureItem("m", None, "categorical", ["occupancy", "transitions_per_min"]),
        FeatureItem("ev", None, "event", ["count", "rate_per_min"]),
        FeatureItem("ev", "rt", "field", ["mean", "sd"]),
    ]
    frames = {"x": np.array([1, 2, NAN, 5], dtype=np.float32), "m": np.array([0, 1, 1, 0], dtype=np.int8)}
    ev = EventTable(np.array([0, 4]), np.array([0.0, 2.0]), {"rt": np.array([100.0, 300.0])})
    row = F.extract(items, frames, {"ev": ev}, {"m": ["a", "b"]}, np.arange(4) / 60, 1.0, 2.0)
    assert row["x__mean"] == pytest.approx(8 / 3)
    assert row["x__missing_frac"] == pytest.approx(0.25)
    assert row["m__occupancy_a"] == pytest.approx(0.5)
    assert row["m__occupancy_b"] == pytest.approx(0.5)
    assert row["m__transitions_per_min"] == pytest.approx(2 / 2.0)
    assert row["ev__count"] == 2 and row["ev__rate_per_min"] == pytest.approx(1.0)
    assert row["ev__rt__mean"] == pytest.approx(200.0)
    assert row["ev__rt__sd"] == pytest.approx(np.std([100, 300], ddof=1))
    names = [n for it in items for n in F.expand_names(it, ["a", "b"] if it.kind == "categorical" else None)]
    assert list(row) == names


def test_extract_field_with_no_events_is_nan():
    items = [FeatureItem("ev", "rt", "field", ["mean", "missing_frac"])]
    ev = EventTable(np.array([], dtype=np.int64), np.array([]), {"rt": np.array([])})
    row = F.extract(items, {}, {"ev": ev}, {}, np.arange(3), 1.0, 1.0)
    assert np.isnan(row["ev__rt__mean"]) and np.isnan(row["ev__rt__missing_frac"])
