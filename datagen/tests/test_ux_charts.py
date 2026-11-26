"""Unit tests for the upgraded Altair chart builders in ``gui/charts.py``."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest

alt = pytest.importorskip("altair")

from gui.charts import (  # noqa: E402
    categorical_bands_chart,
    continuous_channel_chart,
    event_field_chart,
    event_timeline_chart,
    feature_by_stage_chart,
    hidden_continuous_chart,
)
from gui.state import MISSING_STATE_LABEL  # noqa: E402


def _has_scale_bound_selection(spec: dict[str, Any]) -> bool:
    """True if a Vega-Lite spec contains an interactive pan/zoom selection bound to scales."""
    if isinstance(spec, dict):
        params = spec.get("params")
        if isinstance(params, list):
            for p in params:
                if isinstance(p, dict) and p.get("bind") == "scales":
                    return True
        return any(_has_scale_bound_selection(v) for v in spec.values())
    if isinstance(spec, list):
        return any(_has_scale_bound_selection(v) for v in spec)
    return False


def _collect_datasets(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten all inline data rows embedded in a compiled Vega-Lite chart spec."""
    rows: list[dict[str, Any]] = []
    datasets = spec.get("datasets")
    if isinstance(datasets, dict):
        for vals in datasets.values():
            if isinstance(vals, list):
                rows.extend(r for r in vals if isinstance(r, dict))
    data = spec.get("data")
    if isinstance(data, dict) and isinstance(data.get("values"), list):
        rows.extend(r for r in data["values"] if isinstance(r, dict))
    for layer in spec.get("layer", []):
        if isinstance(layer, dict):
            rows.extend(_collect_datasets(layer))
    return rows


def _collect_marks(spec: dict[str, Any]) -> list[str]:
    """Return every mark type present in a chart spec (handling single and layered charts)."""
    marks: list[str] = []
    m = spec.get("mark")
    if isinstance(m, str):
        marks.append(m)
    elif isinstance(m, dict) and "type" in m:
        marks.append(str(m["type"]))
    for layer in spec.get("layer", []):
        if isinstance(layer, dict):
            marks.extend(_collect_marks(layer))
    return marks


def _collect_tooltips(spec: dict[str, Any]) -> list[dict[str, Any]]:
    tips: list[dict[str, Any]] = []
    enc = spec.get("encoding")
    if isinstance(enc, dict) and isinstance(enc.get("tooltip"), list):
        tips.extend(enc["tooltip"])
    for layer in spec.get("layer", []):
        if isinstance(layer, dict):
            tips.extend(_collect_tooltips(layer))
    return tips


# ---- continuous_channel_chart ---------------------------------------------------------------------------------
def _sample_continuous_df(with_dropout: bool = False) -> pd.DataFrame:
    t = np.linspace(0.0, 10.0, 101)
    clean = np.sin(t)
    obs = clean + 0.05 * np.cos(3.0 * t)
    if with_dropout:
        obs[20:30] = np.nan
        obs[70:75] = np.nan
    return pd.DataFrame({"t": t, "clean": clean, "observed": obs})


def test_continuous_channel_chart_backwards_compatible_and_no_interactive_zoom():
    df = _sample_continuous_df()
    events = pd.DataFrame({"t": [2.0, 6.5], "event": ["ev_a", "ev_a"]})
    chart = continuous_channel_chart(df, "speed", event_times=events, height=220, x_domain=(0.0, 10.0))
    spec = chart.to_dict()

    assert not _has_scale_bound_selection(spec)
    marks = _collect_marks(spec)
    assert "line" in marks
    assert "rule" in marks
    # Red event marker rules must be explained in a legend (not an unlabelled red line)
    spec_text = json.dumps(spec)
    assert "Event marker" in spec_text
    assert "Clean (no noise)" in spec_text
    assert "Recorded (with noise)" in spec_text
    # Hover tooltips preserved
    assert len(_collect_tooltips(spec)) >= 3


def test_continuous_channel_chart_noise_only_mode():
    df = _sample_continuous_df()
    chart = continuous_channel_chart(df, "speed", x_domain=(0.0, 10.0), noise_only=True)
    spec = chart.to_dict()

    assert not _has_scale_bound_selection(spec)
    marks = _collect_marks(spec)
    assert "line" in marks
    assert "rule" in marks  # horizontal zero reference line

    rows = _collect_datasets(spec)
    noise_rows = [r for r in rows if r.get("series") == "Noise (recorded − clean)"]
    assert len(noise_rows) == len(df)
    expected_first = float(df["observed"].iloc[0] - df["clean"].iloc[0])
    assert noise_rows[0]["value"] == pytest.approx(expected_first)
    # Zero reference rule present
    assert any(r.get("y") == 0.0 for r in rows)


def test_continuous_channel_chart_baseline_overlay_array_and_dataframe():
    df = _sample_continuous_df()
    baseline_arr = df["observed"].to_numpy() + 0.25

    chart_arr = continuous_channel_chart(df, "speed", x_domain=(0.0, 10.0), baseline=baseline_arr)
    spec_arr = chart_arr.to_dict()
    rows_arr = _collect_datasets(spec_arr)
    assert any(r.get("series") == "Baseline" for r in rows_arr)
    assert "Baseline" in json.dumps(spec_arr)

    baseline_df = pd.DataFrame({"t": df["t"], "clean": df["clean"], "observed": baseline_arr})
    chart_noise = continuous_channel_chart(
        df, "speed", x_domain=(0.0, 10.0), noise_only=True, baseline=baseline_df
    )
    spec_noise = chart_noise.to_dict()
    base_rows = [r for r in _collect_datasets(spec_noise) if r.get("series") == "Baseline"]
    assert len(base_rows) == len(df)
    assert base_rows[0]["value"] == pytest.approx(float(baseline_arr[0] - df["clean"].iloc[0]))


def test_continuous_channel_chart_dropout_shading():
    df = _sample_continuous_df(with_dropout=True)
    chart = continuous_channel_chart(df, "speed", x_domain=(0.0, 10.0), show_dropout_shading=True)
    spec = chart.to_dict()

    assert not _has_scale_bound_selection(spec)
    assert "rect" in _collect_marks(spec)
    gap_rows = [r for r in _collect_datasets(spec) if r.get("marker") == "Sensor gap"]
    assert len(gap_rows) == 2
    assert gap_rows[0]["t_start"] == pytest.approx(2.0)
    assert gap_rows[0]["t_end"] == pytest.approx(3.0)
    assert gap_rows[1]["t_start"] == pytest.approx(7.0)
    assert gap_rows[1]["t_end"] == pytest.approx(7.5)

    # Disabling dropout shading removes the rect layer
    chart_off = continuous_channel_chart(df, "speed", x_domain=(0.0, 10.0), show_dropout_shading=False)
    assert "rect" not in _collect_marks(chart_off.to_dict())

    # Explicit pre-computed dropout_intervals override NaN detection
    custom_gaps = pd.DataFrame({"t_start": [4.0], "t_end": [4.5]})
    chart_custom = continuous_channel_chart(
        _sample_continuous_df(with_dropout=False),
        "speed",
        x_domain=(0.0, 10.0),
        dropout_intervals=custom_gaps,
    )
    custom_rows = [r for r in _collect_datasets(chart_custom.to_dict()) if r.get("marker") == "Sensor gap"]
    assert len(custom_rows) == 1
    assert custom_rows[0]["duration_s"] == pytest.approx(0.5)


def test_continuous_channel_chart_empty_df():
    empty = pd.DataFrame({"t": [], "clean": [], "observed": []})
    spec = continuous_channel_chart(empty, "speed").to_dict()
    assert not _has_scale_bound_selection(spec)


# ---- hidden_continuous_chart ----------------------------------------------------------------------------------
def test_hidden_continuous_chart_no_interactive_zoom_and_has_tooltip():
    df = pd.DataFrame({"t": [0.0, 1.0, 2.0], "value": [0.1, 0.2, 0.3]})
    spec = hidden_continuous_chart(df, "fatigue", x_domain=(0.0, 2.0)).to_dict()
    assert not _has_scale_bound_selection(spec)
    assert len(_collect_tooltips(spec)) == 2


# ---- categorical_bands_chart ----------------------------------------------------------------------------------
def test_categorical_bands_chart_shows_differs_row_only_when_mismatches_exist():
    clean = pd.DataFrame(
        {
            "t_start": [0.0, 5.0],
            "t_end": [5.0, 10.0],
            "state": ["s0", "s1"],
            "duration_s": [5.0, 5.0],
        }
    )
    obs_diff = pd.DataFrame(
        {
            "t_start": [0.0, 2.0, 2.2, 5.0, 8.0, 9.0],
            "t_end": [2.0, 2.2, 5.0, 8.0, 9.0, 10.0],
            "state": ["s0", "s1", "s0", "s1", MISSING_STATE_LABEL, "s1"],
            "duration_s": [2.0, 0.2, 2.8, 3.0, 1.0, 1.0],
        }
    )
    chart = categorical_bands_chart(clean, obs_diff, ["s0", "s1"], x_domain=(0.0, 10.0))
    assert isinstance(chart.height, alt.Step)
    spec = chart.to_dict()
    assert not _has_scale_bound_selection(spec)
    assert spec["encoding"]["x"]["scale"]["domain"] == [0.0, 10.0]
    assert spec["encoding"]["y"]["sort"] == ["Clean", "Recorded", "Differs"]

    rows = _collect_datasets(spec)
    diff_rows = [r for r in rows if r.get("track") == "Differs"]
    assert len(diff_rows) == 2
    assert diff_rows[0]["t_start"] == pytest.approx(2.0)
    assert diff_rows[0]["t_end"] == pytest.approx(2.2)
    assert "s0 → s1" in diff_rows[0]["detail"]
    assert diff_rows[1]["t_start"] == pytest.approx(8.0)
    assert diff_rows[1]["t_end"] == pytest.approx(9.0)

    # Identical clean & recorded -> no Differs row
    chart_same = categorical_bands_chart(clean, clean, ["s0", "s1"], x_domain=(0.0, 10.0))
    assert isinstance(chart_same.height, alt.Step)
    assert chart_same.to_dict()["encoding"]["y"]["sort"] == ["Clean", "Recorded"]

    # show_diffs=False suppresses Differs row
    chart_off = categorical_bands_chart(clean, obs_diff, ["s0", "s1"], x_domain=(0.0, 10.0), show_diffs=False)
    assert chart_off.to_dict()["encoding"]["y"]["sort"] == ["Clean", "Recorded"]

    # Hidden single-track chart remains compatible
    chart_hidden = categorical_bands_chart(clean, None, ["s0", "s1"], x_domain=(0.0, 10.0))
    assert isinstance(chart_hidden.height, alt.Step)
    assert chart_hidden.to_dict()["encoding"]["y"]["sort"] == ["Hidden state"]


# ---- event_timeline_chart -------------------------------------------------------------------------------------
def test_event_timeline_chart_missed_row_matches_by_frame_not_jittered_t():
    clean_df = pd.DataFrame({"frame": [10, 20, 30, 40], "t": [1.0, 2.0, 3.0, 4.0]})
    # Frame 20 is dropped; surviving frames 10, 30, 40 have jittered timestamps
    obs_df = pd.DataFrame({"frame": [10, 30, 40], "t": [1.04, 2.97, 4.02]})

    chart = event_timeline_chart(clean_df, obs_df, "ev", x_domain=(0.0, 5.0))
    assert isinstance(chart.height, alt.Step)
    spec = chart.to_dict()
    assert not _has_scale_bound_selection(spec)
    assert spec["encoding"]["y"]["sort"] == ["Clean", "Recorded", "Missed"]

    missed_rows = [r for r in _collect_datasets(spec) if r.get("track") == "Missed"]
    assert len(missed_rows) == 1
    assert missed_rows[0]["t"] == pytest.approx(2.0)


def test_event_timeline_chart_explicit_missed_times_and_no_missed_case():
    clean_df = pd.DataFrame({"t": [1.0, 2.0, 3.0]})
    obs_df = pd.DataFrame({"t": [1.0, 2.0, 3.0]})

    # No missed events -> only Clean and Recorded rows
    chart_none = event_timeline_chart(clean_df, obs_df, "ev", x_domain=(0.0, 4.0))
    assert isinstance(chart_none.height, alt.Step)
    assert chart_none.to_dict()["encoding"]["y"]["sort"] == ["Clean", "Recorded"]

    # Explicit missed_times (e.g. derived from EventTable.src)
    chart_exp = event_timeline_chart(clean_df, obs_df, "ev", x_domain=(0.0, 4.0), missed_times=[1.5, 2.5, 9.0])
    spec_exp = chart_exp.to_dict()
    assert spec_exp["encoding"]["y"]["sort"] == ["Clean", "Recorded", "Missed"]
    missed_rows = [r for r in _collect_datasets(spec_exp) if r.get("track") == "Missed"]
    # 9.0 is outside x_domain=(0.0, 4.0) so filtered out
    assert [r["t"] for r in missed_rows] == pytest.approx([1.5, 2.5])


# ---- event_field_chart ----------------------------------------------------------------------------------------
def test_event_field_chart_highlights_outliers_and_no_interactive_zoom():
    rng = np.random.default_rng(7)
    n = 30
    frames = np.arange(n) * 10
    t = frames / 10.0
    clean_vals = np.full(n, 500.0)
    obs_vals = clean_vals + rng.normal(0.0, 10.0, size=n)
    obs_vals[5] = clean_vals[5] * 3.0   # obvious outlier (+1000)
    obs_vals[19] = clean_vals[19] * 3.2  # obvious outlier (+1100)

    clean_df = pd.DataFrame({"frame": frames, "t": t, "val": clean_vals})
    obs_df = pd.DataFrame({"frame": frames, "t": t, "val": obs_vals})

    chart = event_field_chart(clean_df, obs_df, "val", "ev", x_domain=(0.0, 30.0))
    spec = chart.to_dict()
    assert not _has_scale_bound_selection(spec)
    assert "Outlier" in json.dumps(spec)

    rows = _collect_datasets(spec)
    outlier_rows = [r for r in rows if r.get("series") == "Outlier"]
    assert len(outlier_rows) == 2
    assert sorted(r["t"] for r in outlier_rows) == pytest.approx([5.0, 19.0])

    # Works with raw_events containing clean__<field> even when timestamps are jittered
    raw_events = pd.DataFrame(
        {"t": t + 0.03, "val": obs_vals, "clean__val": clean_vals}
    )
    chart_raw = event_field_chart(clean_df, obs_df, "val", "ev", raw_events=raw_events)
    raw_outliers = [r for r in _collect_datasets(chart_raw.to_dict()) if r.get("series") == "Outlier"]
    assert len(raw_outliers) == 2

    # When highlight_outliers=False, no Outlier series appears
    chart_off = event_field_chart(clean_df, obs_df, "val", "ev", highlight_outliers=False)
    assert "Outlier" not in json.dumps(chart_off.to_dict())


def test_event_field_chart_sparse_outlier_only_no_jitter():
    n = 20
    t = np.arange(n, dtype=float)
    clean_vals = np.full(n, 100.0)
    obs_vals = clean_vals.copy()
    obs_vals[7] = 350.0  # single outlier, all other diffs == 0

    clean_df = pd.DataFrame({"t": t, "val": clean_vals})
    obs_df = pd.DataFrame({"t": t, "val": obs_vals})
    spec = event_field_chart(clean_df, obs_df, "val", "ev").to_dict()
    outliers = [r for r in _collect_datasets(spec) if r.get("series") == "Outlier"]
    assert len(outliers) == 1
    assert outliers[0]["t"] == pytest.approx(7.0)


# ---- feature_by_stage_chart -----------------------------------------------------------------------------------
def test_feature_by_stage_chart_basic_and_step_sizing():
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "participant_id": np.arange(60),
            "session_index": np.zeros(60, dtype=int),
            "stage": ["low"] * 20 + ["mid"] * 20 + ["high"] * 20,
            "feat_a": np.concatenate(
                [rng.normal(1.0, 0.2, 20), rng.normal(2.5, 0.3, 20), rng.normal(4.0, 0.4, 20)]
            ),
        }
    )
    # Inject some missing values to verify dropna handling
    df.loc[[0, 25, 50], "feat_a"] = np.nan

    chart = feature_by_stage_chart(df, "feat_a", stages=["low", "mid", "high"])
    assert isinstance(chart.height, alt.Step)
    spec = chart.to_dict()
    assert not _has_scale_bound_selection(spec)

    marks = _collect_marks(spec)
    assert "bar" in marks     # IQR box
    assert "rule" in marks    # whiskers
    assert "tick" in marks    # median
    assert "circle" in marks  # jittered strip points

    # All non-NaN rows accounted for in stage counts (20 - 1 = 19 each)
    summary_rows = [r for r in _collect_datasets(spec) if "median" in r]
    assert {r["stage"]: r["n"] for r in summary_rows} == {"low": 19, "mid": 19, "high": 19}


def test_feature_by_stage_chart_handles_empty_all_nan_and_constant_features():
    # Constant feature
    const_df = pd.DataFrame({"stage": ["a", "a", "b", "b"], "f": [3.0, 3.0, 3.0, 3.0]})
    c_const = feature_by_stage_chart(const_df, "f", stages=["a", "b"])
    assert isinstance(c_const.height, alt.Step)
    assert not _has_scale_bound_selection(c_const.to_dict())

    # All NaN feature
    nan_df = pd.DataFrame({"stage": ["a", "b"], "f": [np.nan, np.nan]})
    c_nan = feature_by_stage_chart(nan_df, "f")
    assert isinstance(c_nan.height, alt.Step)
    assert "No non-missing values" in json.dumps(c_nan.to_dict())

    # Missing column / empty dataframe
    c_empty = feature_by_stage_chart(pd.DataFrame(), "f")
    assert isinstance(c_empty.height, alt.Step)
    assert "No data available" in json.dumps(c_empty.to_dict())


def test_feature_by_stage_chart_handles_large_dataset_without_max_rows_error():
    rng = np.random.default_rng(123)
    n = 6000
    df = pd.DataFrame(
        {
            "stage": np.repeat(["s1", "s2", "s3"], n // 3),
            "metric": rng.normal(0.0, 1.0, size=n),
        }
    )
    chart = feature_by_stage_chart(df, "metric", stages=["s1", "s2", "s3"])
    assert isinstance(chart.height, alt.Step)
    spec = chart.to_dict()
    summary_rows = [r for r in _collect_datasets(spec) if "median" in r]
    assert {r["stage"]: r["n"] for r in summary_rows} == {"s1": 2000, "s2": 2000, "s3": 2000}


def test_categorical_bands_chart_explicit_diff_runs():
    clean = pd.DataFrame({"t_start": [0.0], "t_end": [10.0], "state": ["a"], "duration_s": [10.0]})
    diff_runs = pd.DataFrame({"t_start": [3.0], "t_end": [3.1], "detail": ["a → b"]})
    chart = categorical_bands_chart(clean, clean, ["a", "b"], x_domain=(0.0, 10.0), diff_runs=diff_runs)
    assert isinstance(chart.height, alt.Step)
    spec = chart.to_dict()
    assert spec["encoding"]["y"]["sort"] == ["Clean", "Recorded", "Differs"]
    diff_rows = [r for r in _collect_datasets(spec) if r.get("track") == "Differs"]
    assert len(diff_rows) == 1
    assert diff_rows[0]["duration_s"] == pytest.approx(0.1)


def test_event_field_chart_no_false_outliers_on_constant_bias():
    n = 25
    t = np.arange(n, dtype=float)
    clean_vals = np.linspace(10.0, 20.0, n)
    obs_vals = clean_vals + 1.5  # uniform constant offset, no outliers
    spec = event_field_chart(
        pd.DataFrame({"t": t, "v": clean_vals}),
        pd.DataFrame({"t": t, "v": obs_vals}),
        "v",
        "ev",
    ).to_dict()
    assert "Outlier" not in json.dumps(spec)
