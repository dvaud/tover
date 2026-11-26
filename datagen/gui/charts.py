"""Altair chart builders for the sdg Streamlit GUI."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from gui.state import MISSING_STATE_LABEL

# Clean, colour-blind-friendly categorical palette
STATE_PALETTE = [
    "#2a9d8f",
    "#e9c46a",
    "#e76f51",
    "#457b9d",
    "#8ab17d",
    "#b56576",
    "#6d597a",
    "#f4a261",
]
MISSING_COLOUR = "#d0d4da"
CLEAN_COLOUR = "#64748b"
OBS_COLOUR = "#1d4ed8"
BASELINE_COLOUR = "#d97706"
HIDDEN_COLOUR = "#0f766e"
EVENT_MARKER_COLOUR = "#dc2626"
DIFF_COLOUR = "#dc2626"
OUTLIER_COLOUR = "#dc2626"
DROPOUT_FILL_COLOUR = "#94a3b8"
DROPOUT_STROKE_COLOUR = "#64748b"
DIFF_STATE_LABEL = "Differs"
# Preview legends sit above the plot, so every chart in the time window has the same plot width and their
# time axes line up.
TOP_LEGEND = alt.Legend(orient="top", title=None, symbolStrokeWidth=2)


def _time_x(field: str, title: str, domain: tuple[float, float] | None) -> alt.X:
    """Time axis; with ``domain`` set, every preview chart shows exactly the chosen window so they line up."""
    scale = alt.Scale(domain=list(domain), nice=False, zero=False) if domain is not None else alt.Scale(zero=False)
    return alt.X(field, title=title, scale=scale)


def _state_colour_scale(
    states: list[str],
    include_missing: bool,
    include_diff: bool = False,
) -> alt.Scale:
    domain = list(states)
    colours = [STATE_PALETTE[i % len(STATE_PALETTE)] for i in range(len(domain))]
    if include_missing:
        domain.append(MISSING_STATE_LABEL)
        colours.append(MISSING_COLOUR)
    if include_diff:
        domain.append(DIFF_STATE_LABEL)
        colours.append(DIFF_COLOUR)
    return alt.Scale(domain=domain, range=colours)


def _nan_dropout_intervals(
    t: np.ndarray,
    obs: np.ndarray,
    x_domain: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Return ``[t_start, t_end, duration_s]`` intervals for contiguous non-finite runs in ``obs``."""
    empty = pd.DataFrame(columns=["t_start", "t_end", "duration_s"])
    n = len(t)
    if n == 0 or len(obs) != n:
        return empty
    is_nan = ~np.isfinite(obs)
    if not is_nan.any():
        return empty

    padded = np.concatenate(([False], is_nan, [False])).astype(np.int8)
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)

    if n > 1:
        diffs = np.diff(t)
        pos = diffs[diffs > 0]
        dt = float(np.median(pos)) if len(pos) else 0.1
    else:
        dt = 0.1

    t_start = t[starts].astype(float)
    t_end = np.where(ends < n, t[np.minimum(ends, n - 1)], t[-1] + dt).astype(float)
    if x_domain is not None:
        lo, hi = float(x_domain[0]), float(x_domain[1])
        t_start = np.clip(t_start, lo, hi)
        t_end = np.clip(t_end, lo, hi)
    dur = np.maximum(0.0, t_end - t_start)
    keep = dur > 0
    if not keep.any():
        return empty
    return pd.DataFrame({"t_start": t_start[keep], "t_end": t_end[keep], "duration_s": dur[keep]})


def _normalise_baseline_df(
    df: pd.DataFrame,
    baseline: pd.DataFrame | np.ndarray | pd.Series | None,
    noise_only: bool,
) -> pd.DataFrame | None:
    """Normalise an optional pinned baseline trace into ``[t, value]`` for plotting."""
    if baseline is None:
        return None
    if isinstance(baseline, pd.DataFrame):
        if baseline.empty:
            return None
        if "t" in baseline.columns:
            t_col = baseline["t"].to_numpy(dtype=float)
        elif len(baseline) == len(df):
            t_col = df["t"].to_numpy(dtype=float)
        else:
            return None
        if noise_only:
            if "observed" in baseline.columns and "clean" in baseline.columns:
                vals = baseline["observed"].to_numpy(dtype=float) - baseline["clean"].to_numpy(dtype=float)
            elif "value" in baseline.columns:
                vals = baseline["value"].to_numpy(dtype=float)
            elif "observed" in baseline.columns:
                vals = baseline["observed"].to_numpy(dtype=float)
            else:
                return None
        else:
            if "observed" in baseline.columns:
                vals = baseline["observed"].to_numpy(dtype=float)
            elif "value" in baseline.columns:
                vals = baseline["value"].to_numpy(dtype=float)
            else:
                return None
        return pd.DataFrame({"t": t_col, "value": vals})

    arr = np.asarray(baseline, dtype=float).ravel()
    if len(arr) == 0 or df.empty:
        return None
    n = min(len(arr), len(df))
    t_col = df["t"].to_numpy(dtype=float)[:n]
    vals = arr[:n]
    if noise_only and "clean" in df.columns:
        vals = vals - df["clean"].to_numpy(dtype=float)[:n]
    return pd.DataFrame({"t": t_col, "value": vals})


def continuous_channel_chart(
    df: pd.DataFrame,
    channel_name: str,
    event_times: pd.DataFrame | None = None,
    height: int = 220,
    x_domain: tuple[float, float] | None = None,
    noise_only: bool = False,
    baseline: pd.DataFrame | np.ndarray | pd.Series | None = None,
    show_dropout_shading: bool = True,
    dropout_intervals: pd.DataFrame | None = None,
) -> alt.Chart:
    """Overlay clean (noise-free) and observed continuous series with optional dropout shading, baseline and events."""
    if df.empty:
        return alt.Chart(pd.DataFrame({"t": [], "value": []})).mark_line().properties(height=height)

    parts: list[pd.DataFrame] = []
    series_domain: list[str] = []
    series_colours: list[str] = []
    series_dashes: list[list[int]] = []
    series_opacities: list[float] = []

    if noise_only:
        diff_vals = df["observed"].to_numpy(dtype=float) - df["clean"].to_numpy(dtype=float)
        parts.append(pd.DataFrame({"t": df["t"].to_numpy(dtype=float), "series": "Noise (recorded − clean)", "value": diff_vals}))
        series_domain.append("Noise (recorded − clean)")
        series_colours.append(OBS_COLOUR)
        series_dashes.append([1, 0])
        series_opacities.append(0.95)
        y_title = f"{channel_name} (recorded − clean)"
    else:
        long_df = df.melt(
            id_vars=["t"],
            value_vars=["clean", "observed"],
            var_name="series",
            value_name="value",
        )
        long_df["series"] = long_df["series"].map({"clean": "Clean (no noise)", "observed": "Recorded (with noise)"})
        parts.append(long_df)
        series_domain.extend(["Clean (no noise)", "Recorded (with noise)"])
        series_colours.extend([CLEAN_COLOUR, OBS_COLOUR])
        series_dashes.extend([[4, 3], [1, 0]])
        series_opacities.extend([0.75, 0.95])
        y_title = channel_name

    base_df = _normalise_baseline_df(df, baseline, noise_only=noise_only)
    if base_df is not None and not base_df.empty:
        b = base_df.copy()
        b["series"] = "Baseline"
        parts.append(b[["t", "series", "value"]])
        series_domain.append("Baseline")
        series_colours.append(BASELINE_COLOUR)
        series_dashes.append([2, 2])
        series_opacities.append(0.45)

    line_data = pd.concat(parts, ignore_index=True)

    base = (
        alt.Chart(line_data)
        .mark_line(strokeWidth=1.6)
        .encode(
            x=_time_x("t:Q", "Time (s)", x_domain),
            y=alt.Y("value:Q", title=y_title, scale=alt.Scale(zero=False)),
            color=alt.Color(
                "series:N",
                legend=TOP_LEGEND,
                scale=alt.Scale(domain=series_domain, range=series_colours),
            ),
            strokeDash=alt.StrokeDash(
                "series:N",
                legend=TOP_LEGEND,
                scale=alt.Scale(domain=series_domain, range=series_dashes),
            ),
            opacity=alt.Opacity(
                "series:N",
                legend=None,
                scale=alt.Scale(domain=series_domain, range=series_opacities),
            ),
            tooltip=[
                alt.Tooltip("t:Q", title="Time (s)", format=".2f"),
                alt.Tooltip("series:N", title="Series"),
                alt.Tooltip("value:Q", title="Value", format=".4g"),
            ],
        )
    )

    layers: list[alt.Chart] = []
    has_overlay_legend = False

    # Subtle grey shading for NaN dropout gaps behind the traces
    if show_dropout_shading:
        if dropout_intervals is not None:
            gaps = dropout_intervals.copy()
            if not gaps.empty and "duration_s" not in gaps.columns:
                gaps["duration_s"] = np.maximum(0.0, gaps["t_end"] - gaps["t_start"])
        else:
            gaps = _nan_dropout_intervals(
                df["t"].to_numpy(dtype=float),
                df["observed"].to_numpy(dtype=float),
                x_domain=x_domain,
            )
        if not gaps.empty:
            gaps["marker"] = "Sensor gap"
            dropout_layer = (
                alt.Chart(gaps)
                .mark_rect(opacity=0.32, stroke=DROPOUT_STROKE_COLOUR, strokeWidth=0.8, strokeOpacity=0.55)
                .encode(
                    x=_time_x("t_start:Q", "Time (s)", x_domain),
                    x2="t_end:Q",
                    color=alt.Color(
                        "marker:N",
                        legend=TOP_LEGEND,
                        scale=alt.Scale(domain=["Sensor gap"], range=[DROPOUT_FILL_COLOUR]),
                    ),
                    tooltip=[
                        alt.Tooltip("marker:N", title="Interval"),
                        alt.Tooltip("t_start:Q", title="Start (s)", format=".2f"),
                        alt.Tooltip("t_end:Q", title="End (s)", format=".2f"),
                        alt.Tooltip("duration_s:Q", title="Gap duration (s)", format=".2f"),
                    ],
                )
            )
            layers.append(dropout_layer)
            has_overlay_legend = True

    if event_times is not None and not event_times.empty:
        ev_df = event_times.copy()
        ev_df["marker"] = "Event marker"
        rules = (
            alt.Chart(ev_df)
            .mark_rule(opacity=0.35, strokeWidth=1.1)
            .encode(
                x=_time_x("t:Q", "Time (s)", x_domain),
                color=alt.Color(
                    "marker:N",
                    legend=TOP_LEGEND,
                    scale=alt.Scale(domain=["Event marker"], range=[EVENT_MARKER_COLOUR]),
                ),
                tooltip=[
                    alt.Tooltip("event:N", title="Event"),
                    alt.Tooltip("t:Q", title="Event time (s)", format=".2f"),
                ],
            )
        )
        layers.append(rules)
        has_overlay_legend = True

    if noise_only:
        zero_rule = (
            alt.Chart(pd.DataFrame({"y": [0.0]}))
            .mark_rule(color="#475569", strokeDash=[4, 4], strokeWidth=1.1, opacity=0.75)
            .encode(y="y:Q")
        )
        layers.append(zero_rule)

    layers.append(base)
    chart = alt.layer(*layers).properties(height=height)
    if has_overlay_legend:
        chart = chart.resolve_scale(color="independent")
    return chart


def hidden_continuous_chart(
    df: pd.DataFrame,
    block_name: str,
    height: int = 165,
    x_domain: tuple[float, float] | None = None,
) -> alt.Chart:
    """Line chart for a continuous frame-scope hidden building block."""
    return (
        alt.Chart(df)
        .mark_line(color=HIDDEN_COLOUR, strokeWidth=2.0)
        .encode(
            x=_time_x("t:Q", "Time (s)", x_domain),
            y=alt.Y("value:Q", title=block_name, scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("t:Q", title="Time (s)", format=".2f"),
                alt.Tooltip("value:Q", title=block_name, format=".4g"),
            ],
        )
        .properties(height=height)
    )


def _compute_categorical_diff_runs(
    clean_runs: pd.DataFrame,
    obs_runs: pd.DataFrame,
    x_domain: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Sweep clean and observed state intervals and return segments where recorded != clean."""
    empty = pd.DataFrame(columns=["t_start", "t_end", "state", "duration_s", "detail"])
    if clean_runs.empty or obs_runs.empty:
        return empty

    c = clean_runs.sort_values("t_start", kind="mergesort")
    o = obs_runs.sort_values("t_start", kind="mergesort")
    c_s = c["t_start"].to_numpy(dtype=float)
    c_e = c["t_end"].to_numpy(dtype=float)
    c_st = c["state"].astype(str).to_numpy()
    o_s = o["t_start"].to_numpy(dtype=float)
    o_e = o["t_end"].to_numpy(dtype=float)
    o_st = o["state"].astype(str).to_numpy()

    rows: list[dict[str, object]] = []
    i = 0
    j = 0
    n_c = len(c_s)
    n_o = len(o_s)
    win_lo = float(x_domain[0]) if x_domain is not None else -np.inf
    win_hi = float(x_domain[1]) if x_domain is not None else np.inf

    while i < n_c and j < n_o:
        lo = max(c_s[i], o_s[j], win_lo)
        hi = min(c_e[i], o_e[j], win_hi)
        if hi > lo + 1e-12 and c_st[i] != o_st[j]:
            detail = f"{c_st[i]} → {o_st[j]}"
            if rows and abs(float(rows[-1]["t_end"]) - lo) <= 1e-9 and rows[-1]["detail"] == detail:
                rows[-1]["t_end"] = hi
                rows[-1]["duration_s"] = hi - float(rows[-1]["t_start"])
            else:
                rows.append(
                    {
                        "t_start": lo,
                        "t_end": hi,
                        "state": DIFF_STATE_LABEL,
                        "duration_s": hi - lo,
                        "detail": detail,
                    }
                )
        if c_e[i] <= o_e[j]:
            i += 1
        else:
            j += 1

    return pd.DataFrame(rows) if rows else empty


def categorical_bands_chart(
    clean_runs: pd.DataFrame,
    obs_runs: pd.DataFrame | None,
    states: list[str],
    x_domain: tuple[float, float] | None = None,
    show_diffs: bool = True,
    diff_runs: pd.DataFrame | None = None,
) -> alt.Chart:
    """Coloured horizontal state bands comparing clean vs observed (or single hidden track).

    When both clean and observed runs are supplied and ``show_diffs=True``, any mismatches between clean and
    recorded states are highlighted on an additional ``"Differs"`` band row. Height is sized per track with
    ``alt.Step`` so tracks never collapse.
    """
    parts: list[pd.DataFrame] = []
    if not clean_runs.empty:
        c = clean_runs.copy()
        c["track"] = "Clean" if obs_runs is not None else "Hidden state"
        c["detail"] = c["state"].astype(str)
        parts.append(c)
    if obs_runs is not None and not obs_runs.empty:
        o = obs_runs.copy()
        o["track"] = "Recorded"
        o["detail"] = o["state"].astype(str)
        parts.append(o)

    has_diffs = False
    if show_diffs and obs_runs is not None:
        if diff_runs is not None:
            d = diff_runs.copy()
            if not d.empty:
                if x_domain is not None:
                    d["t_start"] = np.clip(d["t_start"].to_numpy(dtype=float), x_domain[0], x_domain[1])
                    d["t_end"] = np.clip(d["t_end"].to_numpy(dtype=float), x_domain[0], x_domain[1])
                    d = d[d["t_end"] > d["t_start"] + 1e-12].copy()
                if not d.empty:
                    d["state"] = DIFF_STATE_LABEL
                    if "duration_s" not in d.columns:
                        d["duration_s"] = np.maximum(0.0, d["t_end"] - d["t_start"])
                    if "detail" not in d.columns:
                        d["detail"] = "Recorded ≠ Clean"
                    d["track"] = "Differs"
                    parts.append(d)
                    has_diffs = True
        elif not clean_runs.empty and not obs_runs.empty:
            d = _compute_categorical_diff_runs(clean_runs, obs_runs, x_domain=x_domain)
            if not d.empty:
                d["track"] = "Differs"
                parts.append(d)
                has_diffs = True

    if not parts:
        return alt.Chart(pd.DataFrame({"t": []})).mark_point().properties(height=alt.Step(34))

    data = pd.concat(parts, ignore_index=True)
    has_missing = bool((data["state"] == MISSING_STATE_LABEL).any())
    if obs_runs is not None:
        track_order = ["Clean", "Recorded", "Differs"] if has_diffs else ["Clean", "Recorded"]
    else:
        track_order = ["Hidden state"]

    return (
        alt.Chart(data)
        .mark_rect()
        .encode(
            x=_time_x("t_start:Q", "Time (s)", x_domain),
            x2="t_end:Q",
            y=alt.Y("track:N", title="", sort=track_order),
            color=alt.Color(
                "state:N",
                legend=TOP_LEGEND,
                scale=_state_colour_scale(states, has_missing, include_diff=has_diffs),
            ),
            stroke=alt.condition(
                alt.datum.track == "Differs",
                alt.value(DIFF_COLOUR),
                alt.value(None),
            ),
            strokeWidth=alt.condition(
                alt.datum.track == "Differs",
                alt.value(1.5),
                alt.value(0),
            ),
            tooltip=[
                alt.Tooltip("track:N", title="Track"),
                alt.Tooltip("detail:N", title="State"),
                alt.Tooltip("t_start:Q", title="Start (s)", format=".2f"),
                alt.Tooltip("t_end:Q", title="End (s)", format=".2f"),
                alt.Tooltip("duration_s:Q", title="Duration (s)", format=".2f"),
            ],
        )
        .properties(height=alt.Step(34))
    )


def _detect_field_outliers(abs_diff: np.ndarray) -> np.ndarray:
    """Flag points with anomalously large ``|recorded - clean|`` differences."""
    n = len(abs_diff)
    mask = np.zeros(n, dtype=bool)
    finite = np.isfinite(abs_diff)
    if int(finite.sum()) < 4:
        return mask

    vals = abs_diff[finite]
    med = float(np.median(vals))
    if med <= 1e-12:
        nz = vals[vals > 1e-12]
        if len(nz) == 0:
            return mask
        # Sparse outlier-only noise (no background jitter): flag the minority non-zero spikes
        if len(nz) / len(vals) <= 0.25:
            mask[finite] = vals > 1e-9
            return mask
        if len(nz) < 4:
            return mask
        med_nz = float(np.median(nz))
        q25, q75 = np.percentile(nz, [25.0, 75.0])
        iqr = float(q75 - q25)
        thresh = max(3.0 * med_nz, float(q75) + 2.5 * iqr)
        mask[finite] = vals > thresh
        return mask

    q25, q75 = np.percentile(vals, [25.0, 75.0])
    iqr = float(q75 - q25)
    thresh = max(3.0 * med, float(q75) + 2.5 * iqr)
    mask[finite] = vals > thresh
    return mask


def _pair_observed_with_clean_field(
    clean_df: pd.DataFrame,
    obs_df: pd.DataFrame,
    field_name: str,
    raw_events: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return observed event rows with an aligned ``clean_value`` column where clean values can be matched."""
    clean_col = f"clean__{field_name}"
    if raw_events is not None and not raw_events.empty and field_name in raw_events.columns:
        src_df = raw_events
        cols = ["t", field_name] + ([clean_col] if clean_col in src_df.columns else [])
        out = src_df[cols].dropna(subset=[field_name]).copy()
        out = out.rename(columns={field_name: "value"})
        if clean_col in out.columns:
            out["clean_value"] = out.pop(clean_col).astype(float)
        else:
            out["clean_value"] = np.nan
        return out

    if obs_df.empty or field_name not in obs_df.columns:
        return pd.DataFrame(columns=["t", "value", "clean_value"])

    if clean_col in obs_df.columns:
        out = obs_df[["t", field_name, clean_col]].dropna(subset=[field_name]).copy()
        out = out.rename(columns={field_name: "value", clean_col: "clean_value"})
        return out

    obs_valid = obs_df.dropna(subset=[field_name]).copy()
    if obs_valid.empty:
        return pd.DataFrame(columns=["t", "value", "clean_value"])

    clean_vals = np.full(len(obs_valid), np.nan, dtype=float)
    if not clean_df.empty and field_name in clean_df.columns:
        if "frame" in obs_valid.columns and "frame" in clean_df.columns:
            buckets: dict[int, list[float]] = {}
            for fr, val in zip(
                clean_df["frame"].to_numpy(),
                clean_df[field_name].to_numpy(dtype=float),
                strict=True,
            ):
                buckets.setdefault(int(fr), []).append(float(val))
            for idx, fr in enumerate(obs_valid["frame"].to_numpy()):
                q = buckets.get(int(fr))
                if q:
                    clean_vals[idx] = q.pop(0)
        elif len(clean_df) == len(obs_df) and np.allclose(
            clean_df["t"].to_numpy(dtype=float), obs_df["t"].to_numpy(dtype=float), atol=1e-6
        ):
            clean_series = clean_df[field_name].to_numpy(dtype=float)
            obs_keep = obs_df[field_name].notna().to_numpy()
            clean_vals = clean_series[obs_keep]
        else:
            c_t = clean_df["t"].to_numpy(dtype=float)
            c_v = clean_df[field_name].to_numpy(dtype=float)
            o_t = obs_valid["t"].to_numpy(dtype=float)
            order = np.argsort(c_t)
            c_t_s = c_t[order]
            c_v_s = c_v[order]
            used = np.zeros(len(c_t_s), dtype=bool)
            for idx, tv in enumerate(o_t):
                pos = int(np.searchsorted(c_t_s, tv))
                best = -1
                best_d = 1e-6
                for cand in (pos - 1, pos):
                    if 0 <= cand < len(c_t_s) and not used[cand]:
                        d = abs(c_t_s[cand] - tv)
                        if d <= best_d:
                            best_d = d
                            best = cand
                if best >= 0:
                    used[best] = True
                    clean_vals[idx] = c_v_s[best]

    return pd.DataFrame(
        {
            "t": obs_valid["t"].to_numpy(dtype=float),
            "value": obs_valid[field_name].to_numpy(dtype=float),
            "clean_value": clean_vals,
        }
    )


def event_field_chart(
    clean_df: pd.DataFrame,
    obs_df: pd.DataFrame,
    field_name: str,
    event_name: str,
    height: int = 210,
    x_domain: tuple[float, float] | None = None,
    raw_events: pd.DataFrame | None = None,
    highlight_outliers: bool = True,
) -> alt.Chart:
    """Compare clean vs observed event field values over time, optionally highlighting large outliers."""
    parts: list[pd.DataFrame] = []
    if not clean_df.empty and field_name in clean_df.columns:
        c = clean_df[["t", field_name]].dropna().copy()
        c = c.rename(columns={field_name: "value"})
        c["series"] = "Clean (no noise)"
        c["clean_value"] = c["value"]
        c["abs_diff"] = 0.0
        parts.append(c)

    obs_paired = _pair_observed_with_clean_field(clean_df, obs_df, field_name, raw_events=raw_events)
    has_outliers = False
    if not obs_paired.empty:
        abs_diff = np.abs(obs_paired["value"].to_numpy(dtype=float) - obs_paired["clean_value"].to_numpy(dtype=float))
        is_outlier = _detect_field_outliers(abs_diff) if highlight_outliers else np.zeros(len(obs_paired), dtype=bool)
        has_outliers = bool(is_outlier.any())
        obs_paired["series"] = np.where(is_outlier, "Outlier", "Recorded (with noise)")
        obs_paired["abs_diff"] = abs_diff
        parts.append(obs_paired[["t", "value", "series", "clean_value", "abs_diff"]])

    if not parts:
        return alt.Chart(pd.DataFrame({"t": []})).mark_point().properties(height=80)

    data = pd.concat(parts, ignore_index=True)
    domain = ["Clean (no noise)", "Recorded (with noise)"]
    colours = [CLEAN_COLOUR, OBS_COLOUR]
    shapes = ["circle", "diamond"]
    sizes = [55, 55]
    opacities = [0.55, 0.95]
    if has_outliers:
        domain.append("Outlier")
        colours.append(OUTLIER_COLOUR)
        shapes.append("triangle-up")
        sizes.append(95)
        opacities.append(1.0)

    tooltips = [
        alt.Tooltip("t:Q", title="Time (s)", format=".2f"),
        alt.Tooltip("series:N", title="Series"),
        alt.Tooltip("value:Q", title=field_name, format=".4g"),
    ]
    if obs_paired["clean_value"].notna().any() if not obs_paired.empty else False:
        tooltips.append(alt.Tooltip("clean_value:Q", title="Clean value", format=".4g"))
        tooltips.append(alt.Tooltip("abs_diff:Q", title="|Recorded − Clean|", format=".4g"))

    return (
        alt.Chart(data)
        .mark_point(filled=True)
        .encode(
            x=_time_x("t:Q", "Time (s)", x_domain),
            y=alt.Y(
                "value:Q",
                title=f"{event_name}: {field_name}",
                scale=alt.Scale(zero=False),
                axis=alt.Axis(format="~g"),
            ),
            color=alt.Color(
                "series:N",
                legend=TOP_LEGEND,
                scale=alt.Scale(domain=domain, range=colours),
            ),
            shape=alt.Shape(
                "series:N",
                legend=TOP_LEGEND,
                scale=alt.Scale(domain=domain, range=shapes),
            ),
            size=alt.Size(
                "series:N",
                legend=None,
                scale=alt.Scale(domain=domain, range=sizes),
            ),
            opacity=alt.Opacity(
                "series:N",
                legend=None,
                scale=alt.Scale(domain=domain, range=opacities),
            ),
            tooltip=tooltips,
        )
        .properties(height=height)
    )


def _compute_missed_event_times(clean_df: pd.DataFrame, obs_df: pd.DataFrame) -> np.ndarray:
    """Identify clean events absent from ``obs_df``, matching by ``src`` or ``frame`` before falling back to ``t``."""
    if clean_df.empty:
        return np.array([], dtype=float)
    if obs_df.empty:
        return clean_df["t"].to_numpy(dtype=float)

    if "src" in obs_df.columns:
        kept = set(int(v) for v in obs_df["src"].dropna().to_numpy())
        c_idx = clean_df["src"].to_numpy() if "src" in clean_df.columns else np.arange(len(clean_df))
        missed_mask = np.array([int(idx) not in kept for idx in c_idx], dtype=bool)
        return clean_df["t"].to_numpy(dtype=float)[missed_mask]

    if "frame" in clean_df.columns and "frame" in obs_df.columns:
        counts: dict[int, int] = {}
        for fr in obs_df["frame"].to_numpy():
            k = int(fr)
            counts[k] = counts.get(k, 0) + 1
        missed: list[float] = []
        for fr, tv in zip(clean_df["frame"].to_numpy(), clean_df["t"].to_numpy(dtype=float), strict=True):
            k = int(fr)
            if counts.get(k, 0) > 0:
                counts[k] -= 1
            else:
                missed.append(float(tv))
        return np.asarray(missed, dtype=float)

    # Fallback when tables only carry 't' (e.g. minimal unit-test inputs)
    obs_t = np.sort(obs_df["t"].to_numpy(dtype=float))
    used = np.zeros(len(obs_t), dtype=bool)
    missed = []
    for tv in clean_df["t"].to_numpy(dtype=float):
        pos = int(np.searchsorted(obs_t, tv))
        matched = False
        for cand in (pos - 1, pos):
            if 0 <= cand < len(obs_t) and not used[cand] and abs(obs_t[cand] - tv) <= 1e-9:
                used[cand] = True
                matched = True
                break
        if not matched:
            missed.append(float(tv))
    return np.asarray(missed, dtype=float)


def event_timeline_chart(
    clean_df: pd.DataFrame,
    obs_df: pd.DataFrame,
    event_name: str,
    x_domain: tuple[float, float] | None = None,
    missed_times: pd.Series | np.ndarray | list[float] | None = None,
    show_missed: bool = True,
) -> alt.Chart:
    """Tick timeline comparing clean vs recorded event times, with a red ``Missed`` row for dropped events."""
    parts: list[pd.DataFrame] = []
    if not clean_df.empty:
        parts.append(pd.DataFrame({"t": clean_df["t"].to_numpy(dtype=float), "track": "Clean", "event": event_name}))
    if not obs_df.empty:
        parts.append(pd.DataFrame({"t": obs_df["t"].to_numpy(dtype=float), "track": "Recorded", "event": event_name}))

    missed_arr = np.array([], dtype=float)
    if show_missed:
        if missed_times is not None:
            raw_m = np.asarray(missed_times, dtype=float).ravel()
            missed_arr = raw_m[np.isfinite(raw_m)]
        else:
            missed_arr = _compute_missed_event_times(clean_df, obs_df)
        if x_domain is not None and len(missed_arr):
            missed_arr = missed_arr[(missed_arr >= x_domain[0]) & (missed_arr <= x_domain[1])]
        if len(missed_arr):
            parts.append(pd.DataFrame({"t": missed_arr, "track": "Missed", "event": event_name}))

    if not parts:
        return alt.Chart(pd.DataFrame({"t": []})).mark_tick().properties(height=alt.Step(32))

    data = pd.concat(parts, ignore_index=True)
    has_missed = len(missed_arr) > 0
    track_order = ["Clean", "Recorded", "Missed"] if has_missed else ["Clean", "Recorded"]
    track_colours = [CLEAN_COLOUR, OBS_COLOUR, EVENT_MARKER_COLOUR] if has_missed else [CLEAN_COLOUR, OBS_COLOUR]

    return (
        alt.Chart(data)
        .mark_tick(thickness=2.4, size=24)
        .encode(
            x=_time_x("t:Q", "Time (s)", x_domain),
            y=alt.Y("track:N", title="", sort=track_order),
            color=alt.Color(
                "track:N",
                legend=None,
                scale=alt.Scale(domain=track_order, range=track_colours),
            ),
            tooltip=[
                alt.Tooltip("event:N", title="Event"),
                alt.Tooltip("track:N", title="Track"),
                alt.Tooltip("t:Q", title="Time (s)", format=".2f"),
            ],
        )
        .properties(height=alt.Step(32))
    )


def label_histogram_chart(
    df: pd.DataFrame,
    stages: list[tuple[str, float]] | None,
    label_name: str,
    height: int = 240,
) -> alt.Chart:
    """Histogram of the simulated target with vertical dashed stage cut-off lines."""
    clean = df[["label"]].dropna()
    hist = (
        alt.Chart(clean)
        .mark_bar(color="#3b82f6", opacity=0.8)
        .encode(
            x=alt.X("label:Q", bin=alt.Bin(maxbins=30), title=f"Target ({label_name})"),
            y=alt.Y("count():Q", title="Sessions"),
            tooltip=[
                alt.Tooltip("label:Q", bin=alt.Bin(maxbins=30), title="Range"),
                alt.Tooltip("count():Q", title="Sessions"),
            ],
        )
    )
    layers: list[alt.Chart] = [hist]
    if stages:
        cut_df = pd.DataFrame(
            [{"cutoff": float(mx), "stage": f"≤ {mx:g} ({name})"} for name, mx in stages]
        )
        rules = (
            alt.Chart(cut_df)
            .mark_rule(color="#dc2626", strokeDash=[5, 4], strokeWidth=1.5)
            .encode(
                x="cutoff:Q",
                tooltip=[alt.Tooltip("stage:N", title="Stage cut-off")],
            )
        )
        labels = (
            alt.Chart(cut_df)
            .mark_text(align="right", dx=-4, dy=12, color="#b91c1c", fontSize=11)
            .encode(x="cutoff:Q", y=alt.value(4), text="stage:N")
        )
        layers.extend([rules, labels])
    return alt.layer(*layers).properties(height=height)


def stage_distribution_chart(
    df: pd.DataFrame,
    stage_names: list[str] | None,
    height: int = 240,
) -> alt.Chart:
    """Bar chart of session counts per stage."""
    counts = df["stage"].astype(str).value_counts()
    order = list(stage_names) if stage_names else sorted(counts.index.tolist())
    total = max(1, int(counts.sum()))
    rows = [
        {
            "stage": s,
            "count": int(counts.get(s, 0)),
            "pct": 100.0 * float(counts.get(s, 0)) / total,
        }
        for s in order
    ]
    data = pd.DataFrame(rows)
    return (
        alt.Chart(data)
        .mark_bar()
        .encode(
            x=alt.X("stage:N", title="Stage", sort=order, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("count:Q", title="Sessions"),
            color=alt.Color(
                "stage:N",
                legend=None,
                scale=_state_colour_scale(order, include_missing=False),
            ),
            tooltip=[
                alt.Tooltip("stage:N", title="Stage"),
                alt.Tooltip("count:Q", title="Sessions"),
                alt.Tooltip("pct:Q", title="Share (%)", format=".1f"),
            ],
        )
        .properties(height=height)
    )


def pred_vs_true_chart(
    pred_df: pd.DataFrame,
    model_name: str,
    stages: list[tuple[str, float]],
    label_name: str,
    height: int = 360,
) -> alt.Chart:
    """Out-of-fold predicted vs true label scatter coloured by true stage, with cut-off lines."""
    col = f"pred_{model_name}"
    plot_df = pred_df[["participant_id", "label", "stage", col]].dropna().copy()
    plot_df = plot_df.rename(columns={col: "predicted"})
    if "session_index" in pred_df.columns:
        plot_df["session_index"] = pred_df.loc[plot_df.index, "session_index"]

    if plot_df.empty:
        return alt.Chart(pd.DataFrame({"x": []})).mark_point().properties(height=height)

    # Cap scatter points gently if a huge dataset is loaded
    if len(plot_df) > 4000:
        plot_df = plot_df.sample(4000, random_state=0)

    stage_names = [s for s, _ in stages]
    cutoffs = [float(mx) for _, mx in stages]
    lo = float(min(plot_df["label"].min(), plot_df["predicted"].min()))
    hi = float(max(plot_df["label"].max(), plot_df["predicted"].max(), max(cutoffs) if cutoffs else 0.0))
    pad = max(0.05, 0.05 * (hi - lo))
    dom = [lo - pad, hi + pad]

    tooltip_fields = [
        alt.Tooltip("participant_id:N", title="Participant"),  # ids from real recordings can be text
        alt.Tooltip("stage:N", title="True stage"),
        alt.Tooltip("label:Q", title=f"True {label_name}", format=".3f"),
        alt.Tooltip("predicted:Q", title="Predicted", format=".3f"),
    ]
    if "session_index" in plot_df.columns:
        tooltip_fields.insert(1, alt.Tooltip("session_index:Q", title="Session"))

    pts = (
        alt.Chart(plot_df)
        .mark_circle(size=48, opacity=0.72)
        .encode(
            x=alt.X("label:Q", title=f"True {label_name}", scale=alt.Scale(domain=dom)),
            y=alt.Y("predicted:Q", title=f"Predicted {label_name}", scale=alt.Scale(domain=dom)),
            color=alt.Color(
                "stage:N",
                title="True stage",
                sort=stage_names,
                scale=_state_colour_scale(stage_names, include_missing=False),
            ),
            tooltip=tooltip_fields,
        )
    )

    diag = (
        alt.Chart(pd.DataFrame({"x": dom, "y": dom}))
        .mark_line(color="#475569", strokeDash=[4, 4], strokeWidth=1.2)
        .encode(x="x:Q", y="y:Q")
    )

    layers: list[alt.Chart] = [diag]
    # Stage cut-offs (internal boundaries + final max)
    internal_cuts = pd.DataFrame(
        [{"v": float(mx), "label": f"{name} ≤ {mx:g}"} for name, mx in stages[:-1]]
    )
    if not internal_cuts.empty:
        v_rules = (
            alt.Chart(internal_cuts)
            .mark_rule(color="#dc2626", strokeDash=[3, 3], opacity=0.55)
            .encode(x="v:Q", tooltip=[alt.Tooltip("label:N", title="Stage cut-off")])
        )
        h_rules = (
            alt.Chart(internal_cuts)
            .mark_rule(color="#dc2626", strokeDash=[3, 3], opacity=0.55)
            .encode(y="v:Q", tooltip=[alt.Tooltip("label:N", title="Stage cut-off")])
        )
        layers.extend([v_rules, h_rules])

    layers.append(pts)
    return alt.layer(*layers).properties(height=height)


def confusion_matrix_chart(
    matrix: list[list[int]],
    stages: list[str],
    height: int = 280,
) -> alt.Chart:
    """Annotated confusion matrix heatmap (rows = true stage, columns = predicted stage)."""
    rows = []
    arr = np.asarray(matrix, dtype=float)
    row_totals = arr.sum(axis=1)
    for i, true_s in enumerate(stages):
        tot = row_totals[i]
        for j, pred_s in enumerate(stages):
            cnt = int(arr[i, j])
            pct = (100.0 * cnt / tot) if tot > 0 else 0.0
            rows.append(
                {
                    "true_stage": true_s,
                    "pred_stage": pred_s,
                    "count": cnt,
                    "row_pct": pct,
                    "text": f"{cnt} ({pct:.0f}%)",
                }
            )
    data = pd.DataFrame(rows)
    base = alt.Chart(data).encode(
        x=alt.X("pred_stage:N", title="Predicted stage", sort=stages, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("true_stage:N", title="True stage", sort=stages),
    )
    heat = base.mark_rect(stroke="#ffffff", strokeWidth=2).encode(
        color=alt.Color(
            "row_pct:Q",
            title="Row %",
            scale=alt.Scale(scheme="blues", domain=[0, 100]),
        ),
        tooltip=[
            alt.Tooltip("true_stage:N", title="True stage"),
            alt.Tooltip("pred_stage:N", title="Predicted stage"),
            alt.Tooltip("count:Q", title="Count"),
            alt.Tooltip("row_pct:Q", title="Row share (%)", format=".1f"),
        ],
    )
    text = base.mark_text(fontSize=12, fontWeight="bold").encode(
        text="text:N",
        color=alt.condition(alt.datum.row_pct > 55, alt.value("#ffffff"), alt.value("#0f172a")),
    )
    return (heat + text).properties(height=height)


def coefficients_bar_chart(
    coefs: list[tuple[str, float]],
    model_label: str,
    height: int | None = None,
) -> alt.Chart:
    """Horizontal bar chart of top standardised regression coefficients."""
    if not coefs:
        return alt.Chart(pd.DataFrame({"x": []})).mark_bar().properties(height=120)

    data = pd.DataFrame(
        [
            {
                "feature": feat,
                "coef": float(val),
                "direction": "Positive (+)" if val >= 0 else "Negative (−)",
            }
            for feat, val in coefs
        ]
    )
    order = data["feature"].tolist()
    chart_height = height if height is not None else max(220, 24 * len(order) + 40)

    bars = (
        alt.Chart(data)
        .mark_bar()
        .encode(
            y=alt.Y("feature:N", title="", sort=order, axis=alt.Axis(labelLimit=360)),
            x=alt.X("coef:Q", title=f"Relative influence ({model_label})"),
            color=alt.Color(
                "direction:N",
                title="Direction",
                scale=alt.Scale(
                    domain=["Positive (+)", "Negative (−)"],
                    range=["#2563eb", "#dc2626"],
                ),
            ),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("coef:Q", title="Standardised weight", format="+.4f"),
            ],
        )
    )
    zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color="#475569", strokeWidth=1.2).encode(x="x:Q")
    return (bars + zero).properties(height=chart_height)


def feature_by_stage_chart(
    df: pd.DataFrame,
    feature: str,
    stage_col: str = "stage",
    stages: list[str] | None = None,
) -> alt.Chart:
    """Horizontal boxplot + translucent jittered strip points showing how ``feature`` varies across stages."""
    if df.empty or feature not in df.columns or stage_col not in df.columns:
        return (
            alt.Chart(pd.DataFrame({"placeholder": [""], "msg": [f"No data available for {feature}"]}))
            .mark_text(color="#64748b", fontSize=12)
            .encode(y=alt.Y("placeholder:N", title="", axis=None), text="msg:N")
            .properties(height=alt.Step(48))
        )

    keep_cols = [stage_col, feature]
    for extra in ("participant_id", "session_index"):
        if extra in df.columns and extra not in keep_cols:
            keep_cols.append(extra)

    sub = df[keep_cols].copy()
    sub["_val"] = pd.to_numeric(sub[feature], errors="coerce")
    sub = sub[sub["_val"].notna() & np.isfinite(sub["_val"]) & sub[stage_col].notna()].copy()
    if sub.empty:
        return (
            alt.Chart(pd.DataFrame({"placeholder": [""], "msg": [f"No non-missing values for {feature}"]}))
            .mark_text(color="#64748b", fontSize=12)
            .encode(y=alt.Y("placeholder:N", title="", axis=None), text="msg:N")
            .properties(height=alt.Step(48))
        )

    sub["stage"] = sub[stage_col].astype(str)
    if stages:
        order = list(stages)
        extra_stages = [s for s in sorted(sub["stage"].unique().tolist()) if s not in order]
        order.extend(extra_stages)
    else:
        order = sorted(sub["stage"].unique().tolist())

    # Exact per-stage boxplot summary computed in Python so large datasets never exceed Altair's row limit
    summary_rows: list[dict[str, object]] = []
    for st_name in order:
        vals = sub.loc[sub["stage"] == st_name, "_val"].to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        q1, med, q3 = np.percentile(vals, [25.0, 50.0, 75.0])
        iqr = q3 - q1
        lo_in = vals[vals >= q1 - 1.5 * iqr]
        hi_in = vals[vals <= q3 + 1.5 * iqr]
        w_lo = float(lo_in.min()) if len(lo_in) else float(vals.min())
        w_hi = float(hi_in.max()) if len(hi_in) else float(vals.max())
        summary_rows.append(
            {
                "stage": st_name,
                "n": int(len(vals)),
                "q1": float(q1),
                "median": float(med),
                "q3": float(q3),
                "w_lo": w_lo,
                "w_hi": w_hi,
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    # Cap strip points gently for readability and Vega-Lite speed while keeping the boxplot exact
    pts_df = sub if len(sub) <= 1500 else sub.sample(1500, random_state=0).copy()
    rng = np.random.default_rng(0)
    pts_df = pts_df.copy()
    pts_df["jitter"] = rng.uniform(-0.35, 0.35, size=len(pts_df))

    vmin = float(sub["_val"].min())
    vmax = float(sub["_val"].max())
    if np.isclose(vmin, vmax):
        pad = max(abs(vmin) * 0.1, 1.0)
        x_scale = alt.Scale(domain=[vmin - pad, vmax + pad], zero=False)
    else:
        x_scale = alt.Scale(zero=False)

    colour_scale = _state_colour_scale(order, include_missing=False)
    y_enc = alt.Y("stage:N", title="Stage", sort=order, scale=alt.Scale(domain=order))

    whiskers = (
        alt.Chart(summary_df)
        .mark_rule(strokeWidth=1.5, color="#475569")
        .encode(
            y=y_enc,
            x=alt.X("w_lo:Q", title=feature, scale=x_scale),
            x2="w_hi:Q",
            tooltip=[
                alt.Tooltip("stage:N", title="Stage"),
                alt.Tooltip("n:Q", title="Sessions"),
                alt.Tooltip("w_lo:Q", title="Lower whisker", format=".4g"),
                alt.Tooltip("q1:Q", title="Q1", format=".4g"),
                alt.Tooltip("median:Q", title="Median", format=".4g"),
                alt.Tooltip("q3:Q", title="Q3", format=".4g"),
                alt.Tooltip("w_hi:Q", title="Upper whisker", format=".4g"),
            ],
        )
    )

    boxes = (
        alt.Chart(summary_df)
        .mark_bar(size=22, opacity=0.35, strokeWidth=1.4)
        .encode(
            y=y_enc,
            x=alt.X("q1:Q", title=feature, scale=x_scale),
            x2="q3:Q",
            color=alt.Color("stage:N", legend=None, scale=colour_scale),
            stroke=alt.Stroke("stage:N", legend=None, scale=colour_scale),
            tooltip=[
                alt.Tooltip("stage:N", title="Stage"),
                alt.Tooltip("n:Q", title="Sessions"),
                alt.Tooltip("q1:Q", title="Q1", format=".4g"),
                alt.Tooltip("median:Q", title="Median", format=".4g"),
                alt.Tooltip("q3:Q", title="Q3", format=".4g"),
            ],
        )
    )

    medians = (
        alt.Chart(summary_df)
        .mark_tick(size=22, thickness=2.5, color="#0f172a")
        .encode(
            y=y_enc,
            x=alt.X("median:Q", title=feature, scale=x_scale),
            tooltip=[
                alt.Tooltip("stage:N", title="Stage"),
                alt.Tooltip("n:Q", title="Sessions"),
                alt.Tooltip("median:Q", title="Median", format=".4g"),
            ],
        )
    )

    pt_tooltips = [
        alt.Tooltip("stage:N", title="Stage"),
        alt.Tooltip("_val:Q", title=feature, format=".4g"),
    ]
    if "participant_id" in pts_df.columns:
        pt_tooltips.insert(0, alt.Tooltip("participant_id:N", title="Participant"))
    if "session_index" in pts_df.columns:
        pt_tooltips.insert(1, alt.Tooltip("session_index:Q", title="Session"))

    strip = (
        alt.Chart(pts_df)
        .mark_circle(size=30, opacity=0.45)
        .encode(
            y=y_enc,
            yOffset=alt.YOffset("jitter:Q", scale=alt.Scale(domain=[-1.0, 1.0])),
            x=alt.X("_val:Q", title=feature, scale=x_scale),
            color=alt.Color("stage:N", legend=None, scale=colour_scale),
            tooltip=pt_tooltips,
        )
    )

    return alt.layer(strip, whiskers, boxes, medians).properties(height=alt.Step(48))
