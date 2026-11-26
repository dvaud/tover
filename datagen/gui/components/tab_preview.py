"""Step 3: Single-session preview (measurements, noise, hidden factors, events, truth & features)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from gui.charts import (
    categorical_bands_chart,
    continuous_channel_chart,
    event_field_chart,
    event_timeline_chart,
    hidden_continuous_chart,
)
from gui.components.tab_parameters import render_knob_controls
from gui.state import (
    cached_simulate_session,
    categorical_runs,
    downsample_continuous,
    downsample_single_series,
    list_saved_datasets,
    live_dataset_mismatches,
    rel_label,
    show_error,
)
from sdg import Scenario, ScenarioError, SessionResult
from sdg import features as sdg_features
from sdg.describe import TYPE_TEXT, scope_text
from sdg.io import list_raw_sessions, load_raw_session
from sdg.noise import EventTable
from sdg.validate import CompiledScenario


def _cap(word: str) -> str:
    return word[0].upper() + word[1:] if word else ""


def _window_slice(t: np.ndarray, t0: float, t1: float) -> slice:
    lo = int(np.searchsorted(t, t0, side="left"))
    hi = int(np.searchsorted(t, t1, side="right"))
    return slice(lo, max(lo + 1, hi))


def _shift_window(lo: float, hi: float, max_t: float, direction: int) -> tuple[float, float]:
    """Shift ``[lo, hi]`` backward (``direction < 0``) or forward (``direction > 0``) by its own width."""
    limit = max(0.0, float(max_t))
    cur_lo = max(0.0, min(float(lo), limit))
    cur_hi = max(cur_lo, min(float(hi), limit))
    width = cur_hi - cur_lo
    if width <= 0.0 or width >= limit:
        return (0.0, limit)
    if direction < 0:
        new_lo = max(0.0, cur_lo - width)
        new_hi = min(limit, new_lo + width)
    else:
        new_hi = min(limit, cur_hi + width)
        new_lo = max(0.0, new_hi - width)
    return (round(new_lo, 4), round(new_hi, 4))


def _stage_display(stage_name: str, stages: list[tuple[str, float]]) -> str:
    """Format a stage label with its numeric band, e.g. ``moderate (0.33–0.66)``."""
    if not stage_name:
        return "—"
    for idx, (name, mx) in enumerate(stages):
        if name == stage_name:
            if idx == 0:
                return f"{name} (≤ {mx:g})"
            prev_mx = stages[idx - 1][1]
            return f"{name} ({prev_mx:g}–{mx:g})"
    return stage_name


def _continuous_noise_stats(clean_arr: np.ndarray, obs_arr: np.ndarray) -> tuple[float, float | None, float]:
    """Return ``(noise_rms, rms_pct_of_clean_sd, missing_pct)`` for a windowed continuous channel."""
    miss_pct = 100.0 * float(np.mean(~np.isfinite(obs_arr))) if len(obs_arr) else 0.0
    both_valid = np.isfinite(clean_arr) & np.isfinite(obs_arr)
    if not both_valid.any():
        return float("nan"), None, miss_pct
    diff = obs_arr[both_valid] - clean_arr[both_valid]
    rms = float(np.sqrt(np.mean(diff * diff)))
    clean_valid = clean_arr[both_valid]
    clean_sd = float(np.std(clean_valid, ddof=1)) if len(clean_valid) >= 2 else 0.0
    rms_pct = (100.0 * rms / clean_sd) if clean_sd > 1e-12 else None
    return rms, rms_pct, miss_pct


def _dropout_intervals(
    t: np.ndarray,
    obs: np.ndarray,
    dt: float,
    x_domain: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Return exact ``[t_start, t_end, duration_s]`` intervals for contiguous NaN gaps in ``obs``."""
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


def _missed_event_times(clean_ev: EventTable, obs_ev: EventTable) -> np.ndarray:
    """Return exact clean event times missed in ``obs_ev``, matching by original ``src`` index (or ``frame``)."""
    n_clean = len(clean_ev)
    if n_clean == 0:
        return np.array([], dtype=float)
    if len(obs_ev) == 0:
        return np.asarray(clean_ev.t, dtype=float)
    if obs_ev.src is not None:
        kept = np.zeros(n_clean, dtype=bool)
        valid_src = obs_ev.src[(obs_ev.src >= 0) & (obs_ev.src < n_clean)]
        kept[valid_src] = True
        return np.asarray(clean_ev.t[~kept], dtype=float)

    counts: dict[int, int] = {}
    for fr in obs_ev.frame:
        k = int(fr)
        counts[k] = counts.get(k, 0) + 1
    missed: list[float] = []
    for fr, tv in zip(clean_ev.frame, clean_ev.t, strict=True):
        k = int(fr)
        if counts.get(k, 0) > 0:
            counts[k] -= 1
        else:
            missed.append(float(tv))
    return np.asarray(missed, dtype=float)


def _extract_clean_features(res: SessionResult, cs: CompiledScenario) -> dict[str, float]:
    """Extract whole-session features from clean (noise-free) frames and events."""
    states = {n: cs.nodes[n].states for n in cs.channels if cs.nodes[n].categorical}
    return sdg_features.extract(
        cs.features,
        res.clean_frames,
        res.clean_events,
        states,
        res.t / 60.0,
        cs.clock_hz,
        res.duration_min,
    )


def _build_features_df(
    res: SessionResult,
    cs: CompiledScenario,
    *,
    baseline_res: SessionResult | None = None,
    feat_filter: str = "",
) -> pd.DataFrame:
    """Build the whole-session features comparison table (clean vs noisy, plus optional pinned baseline)."""
    clean_feats = _extract_clean_features(res, cs)
    base_feats = baseline_res.features if baseline_res is not None else None

    def _fmt(val: float) -> float:
        return round(float(val), 5) if np.isfinite(val) else np.nan

    rows: list[dict[str, object]] = []
    needle = feat_filter.lower().strip()
    for fname, obs_val in res.features.items():
        if needle and needle not in fname.lower():
            continue
        clean_val = float(clean_feats.get(fname, np.nan))
        obs_f = float(obs_val)
        noise_shift = (obs_f - clean_val) if (np.isfinite(obs_f) and np.isfinite(clean_val)) else np.nan
        row: dict[str, object] = {
            "Measurement": fname.split("__")[0],
            "Feature": fname,
            "Without noise": _fmt(clean_val),
        }
        if base_feats is not None:
            base_f = float(base_feats.get(fname, np.nan))
            delta_base = (obs_f - base_f) if (np.isfinite(obs_f) and np.isfinite(base_f)) else np.nan
            row["Baseline"] = _fmt(base_f)
            row["Now"] = _fmt(obs_f)
            row["Δ vs baseline"] = _fmt(delta_base)
            row["Noise shift"] = _fmt(noise_shift)
        else:
            row["With noise"] = _fmt(obs_f)
            row["Noise shift"] = _fmt(noise_shift)
        rows.append(row)

    if rows:
        return pd.DataFrame(rows)
    cols = (
        ["Measurement", "Feature", "Without noise", "Baseline", "Now", "Δ vs baseline", "Noise shift"]
        if base_feats is not None
        else ["Measurement", "Feature", "Without noise", "With noise", "Noise shift"]
    )
    return pd.DataFrame(columns=cols)


def _build_context_rows(
    res: SessionResult,
    cs: CompiledScenario,
    unit_lbl: str,
    sess_lbl: str,
) -> list[dict[str, str]]:
    """Build rows for the top 'About this <unit> & <session>' ground-truth panel."""
    rows: list[dict[str, str]] = []
    scoped_items: list[tuple[str, str, float]] = [
        (f"per {unit_lbl}", name, val) for name, val in res.participant_values.items()
    ] + [
        (f"per {sess_lbl}", name, val) for name, val in res.session_values.items()
    ]
    for scope_lbl, name, raw_val in scoped_items:
        node = cs.nodes.get(name)
        if node is not None and node.categorical and node.states:
            val_str = str(node.states[int(raw_val)])
        else:
            val_str = f"{float(raw_val):.4g}"
        name_disp = f"{name} (target)" if name == cs.label_node else name
        desc = (node.description or "").strip() if node is not None else ""
        rows.append(
            {
                "Factor": name_disp,
                "Scope": scope_lbl,
                "Value": val_str,
                "Description": desc or "—",
            }
        )
    return rows


def _pin_baseline(base_params: dict[str, float], scenario_name: str) -> None:
    cur_ov = st.session_state.get("param_overrides", {})
    eff = {k: float(cur_ov.get(k, v)) for k, v in base_params.items()}
    items = tuple(sorted(eff.items()))
    mods = [f"{k}={eff[k]:g}" for k, v in base_params.items() if abs(eff[k] - float(v)) > 1e-9]
    label = ", ".join(mods) if mods else "default knobs"
    st.session_state["preview_baseline"] = {
        "param_items": items,
        "label": label,
        "scenario_name": scenario_name,
    }


def _clear_baseline() -> None:
    st.session_state["preview_baseline"] = None


def _pick_random_session(n_p: int, n_s: int) -> None:
    rng = np.random.default_rng()
    cur_p = int(st.session_state.get("preview_participant", 0))
    cur_s = int(st.session_state.get("preview_session", 0))
    total = max(1, n_p) * max(1, n_s)
    new_p = int(rng.integers(0, max(1, n_p)))
    new_s = int(rng.integers(0, max(1, n_s)))
    if total > 1 and (new_p, new_s) == (cur_p, cur_s):
        idx = (new_p * n_s + new_s + int(rng.integers(1, total))) % total
        new_p, new_s = divmod(idx, max(1, n_s))
    st.session_state["preview_participant"] = new_p
    st.session_state["preview_session"] = new_s
    st.session_state["preview_participant_input"] = new_p
    st.session_state["preview_session_input"] = new_s


def _jump_to_stage(df: pd.DataFrame) -> None:
    chosen = st.session_state.get("preview_jump_stage_select")
    if not chosen:
        return
    matches = df[df["stage"].astype(str) == str(chosen)]
    if matches.empty:
        return
    pairs = [
        (int(p), int(s))
        for p, s in zip(matches["participant_id"].to_numpy(), matches["session_index"].to_numpy(), strict=True)
    ]
    cur = (
        int(st.session_state.get("preview_participant", 0)),
        int(st.session_state.get("preview_session", 0)),
    )
    if cur in pairs and len(pairs) > 1:
        next_p, next_s = pairs[(pairs.index(cur) + 1) % len(pairs)]
    else:
        next_p, next_s = pairs[0]
    st.session_state["preview_participant"] = next_p
    st.session_state["preview_session"] = next_s
    st.session_state["preview_participant_input"] = next_p
    st.session_state["preview_session_input"] = next_s


def render_preview_tab(
    sc: Scenario | None,
    cs: CompiledScenario | None,
    issues: list[tuple[str, str]],
) -> None:
    hdr_l, hdr_r = st.columns([3.6, 1.5], vertical_alignment="center")
    hdr_l.header("3. Preview one session")
    if sc is None or cs is None or issues:
        st.warning("Fix the scenario validation issues in **1. Scenario** first.")
        return

    hdr_r.button(
        "Continue to Generate dataset",
        key="preview_next_generate",
        icon=":material/arrow_forward:",
        width="stretch",
        on_click=lambda: st.session_state.__setitem__("active_step", "Generate dataset"),
    )

    pop = sc.spec.population
    unit_lbl = (pop.unit_label or "participant").strip() or "participant"
    sess_lbl = (pop.session_label or "session").strip() or "session"
    unit_cap = _cap(unit_lbl)
    sess_cap = _cap(sess_lbl)

    st.caption(
        f"Inspect how a single {sess_lbl} unfolds: hidden factors drive measurements, sensor noise is added "
        "afterwards, and noisy measurements are summarised into features."
    )

    # ---- Knobs popover + Baseline controls ----------------------------------
    raw_overrides: dict[str, float] = st.session_state.get("param_overrides", {})
    eff_overrides = {k: float(raw_overrides.get(k, v)) for k, v in sc.params.items()}
    changed_knobs = [
        (k, eff_overrides[k])
        for k, v in sc.params.items()
        if abs(eff_overrides[k] - float(v)) > 1e-9
    ]

    baseline = st.session_state.get("preview_baseline")
    if isinstance(baseline, dict) and baseline.get("scenario_name") and baseline["scenario_name"] != sc.name:
        baseline = None
        st.session_state["preview_baseline"] = None

    knob_label = f"Knobs ({len(changed_knobs)} changed)" if changed_knobs else "Knobs"
    bar_k, bar_pin, bar_clr, bar_info = st.columns([1.35, 1.5, 1.15, 2.5], vertical_alignment="center")
    with bar_k:
        with st.popover(knob_label, icon=":material/tune:", width="stretch", disabled=not bool(sc.params)):
            render_knob_controls(sc, key_prefix="preview_knob_", show_usage=False)
    with bar_pin:
        st.button(
            "Pin knobs as baseline",
            icon=":material/push_pin:",
            key="preview_pin_baseline",
            width="stretch",
            on_click=_pin_baseline,
            args=(dict(sc.params), sc.name),
            help="Save the current knob settings to overlay a baseline curve on continuous measurements and "
                 "add Baseline / Δ columns in Summary features.",
        )
    with bar_clr:
        st.button(
            "Clear baseline",
            icon=":material/close:",
            key="preview_clear_baseline",
            width="stretch",
            disabled=baseline is None,
            on_click=_clear_baseline,
        )

    # Re-read overrides after popover in case render_knob_controls initialised defaults
    overrides: dict[str, float] = st.session_state.get("param_overrides", {})
    param_items = tuple(sorted((k, float(overrides.get(k, v))) for k, v in sc.params.items()))
    active_mods = [
        f"**{k}** = {float(overrides.get(k, v)):g}"
        for k, v in sc.params.items()
        if abs(float(overrides.get(k, v)) - float(v)) > 1e-9
    ]
    with bar_info:
        if baseline is not None:
            if tuple(baseline.get("param_items", ())) == param_items:
                st.caption(
                    f"Knobs pinned ({baseline.get('label', 'saved')}) — turn a knob to compare on continuous charts & features."
                )
            else:
                st.caption(
                    f"Comparing against pinned knobs ({baseline.get('label', 'saved')}) on continuous charts & features."
                )
        elif active_mods:
            st.caption("Changed knobs: " + ", ".join(active_mods))
        else:
            st.caption("Default knobs · open **Knobs** to tune live.")

    # ---- Session selector (read-only seed, explicit widget keys) ------------
    seed = int(st.session_state.get("seed", 42))
    pop_p = max(1, int(st.session_state.get("pop_participants", pop.participants)))
    pop_s = max(1, int(st.session_state.get("pop_sessions", pop.sessions_per_participant)))
    max_p = max(pop_p - 1, 999)
    max_s = max(pop_s - 1, 99)

    cur_p = max(0, min(int(st.session_state.get("preview_participant", 0)), max_p))
    cur_s = max(0, min(int(st.session_state.get("preview_session", 0)), max_s))
    if st.session_state.get("preview_participant_input") != cur_p:
        st.session_state["preview_participant_input"] = cur_p
    if st.session_state.get("preview_session_input") != cur_s:
        st.session_state["preview_session_input"] = cur_s

    def _sync_preview_p() -> None:
        st.session_state["preview_participant"] = int(st.session_state["preview_participant_input"])

    def _sync_preview_s() -> None:
        st.session_state["preview_session"] = int(st.session_state["preview_session_input"])

    # Check if a compatible dataset is loaded for "Jump to stage"
    dataset = st.session_state.get("dataset")
    ds_df: pd.DataFrame | None = None
    jump_stages: list[str] = []
    jump_stale_diffs: list[str] = []
    if isinstance(dataset, dict):
        cand_df = dataset.get("df")
        ds_sc_name = dataset.get("scenario_name")
        if (
            isinstance(cand_df, pd.DataFrame)
            and not cand_df.empty
            and {"stage", "participant_id", "session_index"}.issubset(cand_df.columns)
            and (not ds_sc_name or str(ds_sc_name) == sc.name)
        ):
            present = set(cand_df["stage"].dropna().astype(str).unique())
            ordered = [name for name, _ in cs.stages if name in present]
            ordered.extend(sorted(s for s in present if s not in ordered))
            if ordered:
                ds_df = cand_df
                jump_stages = ordered
                jump_stale_diffs = live_dataset_mismatches(sc, dataset, ignore_population=True)

    if ds_df is not None:
        c1, c2, c_rand, c_jstage, c_jbtn, c_seed = st.columns(
            [1.0, 1.0, 1.35, 1.3, 0.85, 1.35],
            vertical_alignment="bottom",
        )
    else:
        c1, c2, c_rand, c_seed = st.columns([1.1, 1.1, 1.5, 2.3], vertical_alignment="bottom")
        c_jstage = None
        c_jbtn = None

    with c1:
        p_idx = int(
            st.number_input(
                f"{unit_cap} #",
                min_value=0,
                max_value=max_p,
                step=1,
                key="preview_participant_input",
                on_change=_sync_preview_p,
            )
        )
        st.session_state["preview_participant"] = p_idx
    with c2:
        s_idx = int(
            st.number_input(
                f"{sess_cap} #",
                min_value=0,
                max_value=max_s,
                step=1,
                key="preview_session_input",
                on_change=_sync_preview_s,
            )
        )
        st.session_state["preview_session"] = s_idx
    with c_rand:
        st.button(
            f"Random {sess_lbl}",
            icon=":material/casino:",
            key="preview_random_session",
            width="stretch",
            on_click=_pick_random_session,
            args=(pop_p, pop_s),
            help=f"Pick a random ({unit_lbl}, {sess_lbl}) inside the Step 2 population ({pop_p} × {pop_s}).",
        )
    if c_jstage is not None and c_jbtn is not None and ds_df is not None:
        with c_jstage:
            if st.session_state.get("preview_jump_stage_select") not in jump_stages:
                st.session_state["preview_jump_stage_select"] = jump_stages[0]
            st.selectbox(
                "Jump to stage",
                options=jump_stages,
                key="preview_jump_stage_select",
                disabled=bool(jump_stale_diffs),
            )
        with c_jbtn:
            st.button(
                "Jump",
                key="preview_jump_stage_btn",
                width="stretch",
                disabled=bool(jump_stale_diffs),
                on_click=_jump_to_stage,
                args=(ds_df,),
                help=(
                    f"Unavailable because current settings differ from the active dataset ({'; '.join(jump_stale_diffs)})."
                    if jump_stale_diffs
                    else "Jump to a matching session from the current dataset (click again for the next match)."
                ),
            )
    with c_seed:
        st.caption(f"Seed **{seed}** — change in Step 2")

    if jump_stale_diffs:
        st.caption(
            f":orange[Jump to stage is paused because current settings differ from the active dataset "
            f"({'; '.join(jump_stale_diffs[:2])}). Regenerate to use stage jump.]"
        )
    if p_idx >= pop_p:
        st.caption(
            f":orange[{unit_cap} #{p_idx} is outside the configured Step 2 population of {pop_p} (0–{pop_p - 1}).]"
        )
    if s_idx >= pop_s:
        st.caption(
            f":orange[{sess_cap} #{s_idx} is outside the configured Step 2 count of {pop_s} per {unit_lbl} "
            f"(0–{pop_s - 1}).]"
        )

    # ---- Simulate current session (and optional pinned baseline) ------------
    try:
        res = cached_simulate_session(
            st.session_state["validated_yaml"],
            st.session_state.get("validated_source"),
            param_items,
            seed,
            p_idx,
            s_idx,
        )
    except ScenarioError as exc:
        st.error("This session could not be simulated because of a scenario problem:")
        for path, msg in exc.issues:
            st.markdown(f"- **`{path}`**: {msg}" if path else f"- {msg}")
        return
    except Exception as exc:  # never show a raw traceback for a preview
        show_error("This session could not be simulated.", exc)
        return

    baseline_res: SessionResult | None = None
    if baseline is not None:
        base_items = tuple(baseline.get("param_items", ()))
        if base_items == param_items:
            baseline_res = res
        else:
            try:
                baseline_res = cached_simulate_session(
                    st.session_state["validated_yaml"],
                    st.session_state.get("validated_source"),
                    base_items,
                    seed,
                    p_idx,
                    s_idx,
                )
            except Exception:
                baseline_res = None

    # ---- Session KPIs --------------------------------------------------------
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Duration", f"{res.duration_min:.1f} min")
    k2.metric(
        "Readings",
        f"{res.n_frames:,}",
        help=f"Readings per continuous measurement, recorded {scope_text('frame', cs.clock_hz)}.",
    )
    k3.metric("Days since start", f"{res.days:g}", help=f"Days since this {unit_lbl}'s first {sess_lbl}.")
    k4.metric(
        "Target value",
        f"{res.label:.3g}",
        help=f"The true value of {cs.label_node}, the hidden target the model tries to predict.",
    )
    k5.metric(
        "Stage",
        _stage_display(res.stage, list(cs.stages)),
        help=f"The stage band {cs.label_node} falls into.",
    )

    # ---- Top participant / session ground-truth context (collapsed by default) --
    ctx_rows = _build_context_rows(res, cs, unit_lbl, sess_lbl)
    if ctx_rows:
        with st.expander(f"About this {unit_lbl} & {sess_lbl} ({len(ctx_rows)} hidden factors)", expanded=False):
            st.dataframe(
                pd.DataFrame(ctx_rows),
                hide_index=True,
                width="stretch",
                height=min(260, 38 + 35 * len(ctx_rows)),
            )
            st.caption(
                "Hidden ground-truth values (saved in generated datasets for checking and evaluation only — "
                "never passed to the model)."
            )

    # ---- Time window zoom & panning (shared across Measurements & Hidden factors tabs) ----
    t_all = res.t
    max_t = float(t_all[-1]) if len(t_all) else 1.0
    default_hi = min(60.0, max_t)
    win_state_key = f"win_{sc.name}_{seed}_{p_idx}_{s_idx}_{res.n_frames}"

    if st.session_state.get("preview_window_key") != win_state_key:
        st.session_state["preview_window_key"] = win_state_key
        st.session_state["preview_window_slider"] = (0.0, default_hi)

    cur_lo, cur_hi = st.session_state.get("preview_window_slider", (0.0, default_hi))
    cur_lo = max(0.0, min(float(cur_lo), max_t))
    cur_hi = max(cur_lo, min(float(cur_hi), max_t))
    st.session_state["preview_window_slider"] = (cur_lo, cur_hi)

    def _set_window(new_lo: float, new_hi: float) -> None:
        st.session_state["preview_window_slider"] = (float(new_lo), float(new_hi))

    def _pan_window(direction: int, limit: float) -> None:
        lo_now, hi_now = st.session_state.get("preview_window_slider", (0.0, min(60.0, limit)))
        st.session_state["preview_window_slider"] = _shift_window(lo_now, hi_now, limit, direction)

    def _matches_win(lo: float, hi: float) -> bool:
        return abs(cur_lo - lo) < 0.6 and abs(cur_hi - hi) < 0.6

    can_earlier = cur_lo > 1e-6
    can_later = cur_hi < max_t - 1e-6
    mid = max_t / 2.0
    win_60 = (0.0, min(60.0, max_t))
    win_3m = (0.0, min(180.0, max_t))
    win_mid = (max(0.0, mid - 30.0), min(max_t, mid + 30.0))
    win_full = (0.0, max_t)
    active_preset: str | None = None
    if _matches_win(*win_full):
        active_preset = "full"
    elif _matches_win(*win_60):
        active_preset = "60s"
    elif max_t > 180.0 and _matches_win(*win_3m):
        active_preset = "3m"
    elif _matches_win(*win_mid):
        active_preset = "mid"

    p_prev, b_col1, b_col2, b_col3, b_col4, p_next = st.columns(6, gap="small")
    p_prev.button(
        "◀ Earlier",
        key="preview_pan_earlier",
        width="stretch",
        disabled=not can_earlier,
        on_click=_pan_window,
        args=(-1, max_t),
    )
    b_col1.button(
        "First 60 s",
        key="preview_win_60s",
        type="primary" if active_preset == "60s" else "secondary",
        width="stretch",
        disabled=max_t <= 60.0,
        on_click=_set_window,
        args=win_60,
    )
    b_col2.button(
        "First 3 min",
        key="preview_win_3m",
        type="primary" if active_preset == "3m" else "secondary",
        width="stretch",
        disabled=max_t <= 180.0,
        on_click=_set_window,
        args=win_3m,
    )
    b_col3.button(
        "Middle 60 s",
        key="preview_win_mid",
        type="primary" if active_preset == "mid" else "secondary",
        width="stretch",
        disabled=max_t <= 60.0,
        on_click=_set_window,
        args=win_mid,
    )
    b_col4.button(
        "Full session",
        key="preview_win_full",
        type="primary" if active_preset == "full" else "secondary",
        width="stretch",
        on_click=_set_window,
        args=win_full,
    )
    p_next.button(
        "Later ▶",
        key="preview_pan_later",
        width="stretch",
        disabled=not can_later,
        on_click=_pan_window,
        args=(1, max_t),
    )

    event_channels = [n for n in cs.channels if cs.nodes[n].scope == "event"]
    hidden_frame_blocks = [n for n in cs.order["frame"] if not cs.nodes[n].observed]
    frame_channels = [n for n in cs.channels if cs.nodes[n].scope == "frame"]

    if max_t > 0:
        t0, t1 = st.slider(
            "Time window (seconds) — narrow the window to inspect sensor wobble, gaps, and state changes",
            min_value=0.0,
            max_value=max_t,
            step=max(0.5, round(max_t / 400.0, 1)),
            key="preview_window_slider",
        )
    else:
        t0, t1 = 0.0, max_t

    sl = _window_slice(t_all, t0, t1)
    xdom = (float(t0), float(t1)) if t1 > t0 else None  # every chart below shows exactly this window
    t_win = t_all[sl]
    dt = 1.0 / cs.clock_hz

    frames_obs = res.frames
    frames_clean = res.clean
    events_obs = res.events
    events_clean = res.clean_events_df

    # ---- Organise outputs into focused tabs ----------------------------------
    tab_meas, tab_hidden, tab_feats = st.tabs(
        [
            f"Measurements ({len(frame_channels) + len(event_channels)})",
            f"Hidden factors ({len(hidden_frame_blocks)})",
            f"Summary features ({len(res.features)})",
        ]
    )

    with tab_meas:
        has_continuous = any(not cs.nodes[ch].categorical for ch in frame_channels)
        opt_c1, opt_c2, _ = st.columns([1.8, 1.5, 2.2], vertical_alignment="center")
        noise_only = False
        if has_continuous:
            noise_only = opt_c1.toggle(
                "Show noise only (recorded − clean)",
                value=False,
                key="preview_noise_only",
                help="Plot the sensor error (recorded minus clean) around zero so jitter and outliers stand out.",
            )
        show_events_on_cont = opt_c2.checkbox(
            "Overlay event markers",
            value=bool(event_channels),
            disabled=not bool(event_channels),
            key="preview_overlay_events",
        )

        # Prepare optional event markers within window
        event_marker_df: pd.DataFrame | None = None
        if show_events_on_cont and event_channels:
            ev_parts = []
            for ev_name in event_channels:
                ev_df = events_obs.get(ev_name)
                if ev_df is not None and not ev_df.empty:
                    in_win = ev_df[(ev_df["t"] >= t0) & (ev_df["t"] <= t1)]
                    if not in_win.empty:
                        ev_parts.append(pd.DataFrame({"t": in_win["t"].to_numpy(), "event": ev_name}))
            if ev_parts:
                all_ev = pd.concat(ev_parts, ignore_index=True)
                if len(all_ev) > 400:
                    all_ev = all_ev.iloc[np.linspace(0, len(all_ev) - 1, 400, dtype=int)]
                event_marker_df = all_ev

        if frame_channels:
            base_frames_obs = baseline_res.frames if baseline_res is not None else None
            base_frames_clean = baseline_res.clean if baseline_res is not None else None
            base_t_all = baseline_res.t if baseline_res is not None else None
            base_sl = _window_slice(base_t_all, t0, t1) if base_t_all is not None else None

            for ch in frame_channels:
                node = cs.nodes[ch]
                kind_plain = TYPE_TEXT.get(node.type, node.type)
                desc = f" — {node.description}" if node.description else ""
                if node.categorical:
                    clean_s = frames_clean[ch].iloc[sl]
                    obs_s = frames_obs[ch].iloc[sl]
                    miss_pct = 100.0 * float(obs_s.isna().mean()) if len(obs_s) else 0.0
                    valid_mask = obs_s.notna() & clean_s.notna()
                    flip_pct = (
                        100.0 * float((obs_s[valid_mask].astype(str) != clean_s[valid_mask].astype(str)).mean())
                        if valid_mask.any()
                        else 0.0
                    )
                    st.markdown(f"**{ch}** ({kind_plain}){desc}")
                    st.caption(
                        f"Window {t0:.1f}–{t1:.1f} s ({len(t_win):,} readings) · "
                        f"Sensor gaps: {miss_pct:.1f}% · Misread states: {flip_pct:.2f}%"
                    )
                    c_runs, c_ds = categorical_runs(t_win, clean_s, dt)
                    o_runs, o_ds = categorical_runs(t_win, obs_s, dt)
                    st.altair_chart(
                        categorical_bands_chart(c_runs, o_runs, node.states or [], x_domain=xdom, show_diffs=True),
                        width="stretch",
                    )
                    if c_ds or o_ds:
                        st.caption("State bands were simplified for plotting; narrow the window to inspect every brief change.")
                else:
                    clean_arr = frames_clean[ch].to_numpy(dtype=float)[sl]
                    obs_arr = frames_obs[ch].to_numpy(dtype=float)[sl]
                    rms, rms_pct, miss_pct = _continuous_noise_stats(clean_arr, obs_arr)
                    if np.isfinite(rms):
                        rms_text = (
                            f"Noise RMS: {rms:.3g} ({rms_pct:.1f}% of clean SD)"
                            if rms_pct is not None
                            else f"Noise RMS: {rms:.3g}"
                        )
                    else:
                        rms_text = "Noise RMS: —"

                    st.markdown(f"**{ch}** ({kind_plain}){desc}")
                    plot_df, was_ds = downsample_continuous(t_win, clean_arr, obs_arr)
                    gap_df = _dropout_intervals(t_win, obs_arr, dt, x_domain=xdom)
                    baseline_plot_df: pd.DataFrame | None = None
                    if (
                        base_frames_obs is not None
                        and base_frames_clean is not None
                        and base_t_all is not None
                        and base_sl is not None
                        and ch in base_frames_obs.columns
                    ):
                        b_clean = base_frames_clean[ch].to_numpy(dtype=float)[base_sl]
                        b_obs = base_frames_obs[ch].to_numpy(dtype=float)[base_sl]
                        baseline_plot_df, _ = downsample_continuous(base_t_all[base_sl], b_clean, b_obs)

                    ds_note = (
                        f" · simplified to {len(plot_df):,} points (preserving spikes & sensor gaps)"
                        if was_ds
                        else " · full detail"
                    )
                    st.caption(
                        f"Window {t0:.1f}–{t1:.1f} s ({len(t_win):,} readings) · {rms_text} · "
                        f"Sensor gaps: {miss_pct:.1f}%{ds_note}"
                    )
                    st.altair_chart(
                        continuous_channel_chart(
                            plot_df,
                            ch,
                            event_times=event_marker_df,
                            x_domain=xdom,
                            noise_only=noise_only,
                            baseline=baseline_plot_df,
                            show_dropout_shading=True,
                            dropout_intervals=gap_df,
                        ),
                        width="stretch",
                    )

        if event_channels:
            if frame_channels:
                st.divider()
            st.subheader("Event measurements (clean vs with sensor noise)")
            for ev_name in event_channels:
                node = cs.nodes[ev_name]
                desc = f" — {node.description}" if node.description else ""
                st.markdown(f"**{ev_name}** ({TYPE_TEXT['event']}){desc}")
                c_ev = events_clean[ev_name]
                o_ev = events_obs[ev_name]
                n_clean = len(c_ev)
                n_obs = len(o_ev)
                n_drop = max(0, n_clean - n_obs)
                st.caption(
                    f"Whole {sess_lbl}: {n_clean} clean events → {n_obs} recorded events ({n_drop} missed due to noise)"
                )

                c_win = c_ev[(c_ev["t"] >= t0) & (c_ev["t"] <= t1)] if not c_ev.empty else c_ev
                o_win = o_ev[(o_ev["t"] >= t0) & (o_ev["t"] <= t1)] if not o_ev.empty else o_ev
                missed_all = _missed_event_times(res.clean_events[ev_name], res.obs_events[ev_name])
                missed_win = missed_all[(missed_all >= t0) & (missed_all <= t1)] if len(missed_all) else missed_all
                raw_ev = res.raw_events_table(ev_name)
                raw_win = raw_ev[(raw_ev["t"] >= t0) & (raw_ev["t"] <= t1)] if not raw_ev.empty else raw_ev

                if c_win.empty and o_win.empty:
                    st.info(f"No {ev_name} events occurred in this time window ({t0:.1f}–{t1:.1f} s).")
                else:
                    st.altair_chart(
                        event_timeline_chart(
                            c_win,
                            o_win,
                            ev_name,
                            x_domain=xdom,
                            missed_times=missed_win,
                            show_missed=True,
                        ),
                        width="stretch",
                    )
                    field_names = [f.name for f in node.fields]
                    if field_names:
                        chosen_field = st.selectbox(
                            f"Value to plot for {ev_name}",
                            options=field_names,
                            key=f"ev_field_{sc.name}_{ev_name}",
                        )
                        st.altair_chart(
                            event_field_chart(
                                c_win,
                                o_win,
                                chosen_field,
                                ev_name,
                                x_domain=xdom,
                                raw_events=raw_win,
                                highlight_outliers=True,
                            ),
                            width="stretch",
                        )

                with st.expander(f"Recorded {ev_name} table ({n_obs} rows)", expanded=False):
                    if n_obs == 0:
                        st.caption("No recorded events in this session.")
                    else:
                        st.dataframe(raw_ev, hide_index=True, width="stretch")

        if not frame_channels and not event_channels:
            st.info("This scenario has no measurements yet. Add one in **Step 1 → Build**.")

    with tab_hidden:
        if hidden_frame_blocks:
            st.caption(
                "These hidden states change during the session and drive the measurements, "
                "but are never seen by the model."
            )
            hidden_df = res.hidden
            for blk in hidden_frame_blocks:
                node = cs.nodes[blk]
                kind_plain = TYPE_TEXT.get(node.type, node.type)
                desc = f" — {node.description}" if node.description else ""
                st.markdown(f"**{blk}** ({kind_plain}){desc}")
                if node.categorical:
                    h_runs, h_ds = categorical_runs(t_win, hidden_df[blk].iloc[sl], dt)
                    st.altair_chart(
                        categorical_bands_chart(h_runs, None, node.states or [], x_domain=xdom, show_diffs=False),
                        width="stretch",
                    )
                    if h_ds:
                        st.caption("Simplified for display; narrow the time window for exact transitions.")
                else:
                    h_arr = hidden_df[blk].to_numpy(dtype=float)[sl]
                    h_plot, _ = downsample_single_series(t_win, h_arr)
                    st.altair_chart(hidden_continuous_chart(h_plot, blk, x_domain=xdom), width="stretch")
        else:
            st.info(
                f"No hidden factors change continuously in this scenario. Per-{unit_lbl} and per-{sess_lbl} "
                f"hidden values are listed under **About this {unit_lbl} & {sess_lbl}** above."
            )

    with tab_feats:
        st.caption(
            f"Computed over the whole {sess_lbl} ({res.n_frames:,} readings, {res.duration_min:.1f} min); "
            "the time window above does not change these values."
        )
        feat_filter = st.text_input(
            "Filter features by name",
            value="",
            placeholder="e.g. mean, sd, missing...",
            key="preview_feat_filter",
        )
        feat_df = _build_features_df(res, cs, baseline_res=baseline_res, feat_filter=feat_filter)
        st.dataframe(feat_df, hide_index=True, width="stretch", height=360)

        saved_datasets = list_saved_datasets()
        raw_dirs = [p.parent / "raw" for p in saved_datasets if (p.parent / "raw").exists()]
        raw_dirs = [d for d in raw_dirs if list_raw_sessions(d)]
        if raw_dirs:
            with st.expander("Browse saved session recordings on disk", expanded=False):
                chosen_raw_dir = st.selectbox(
                    "Saved recordings folder",
                    options=raw_dirs,
                    format_func=rel_label,
                )
                available = list_raw_sessions(chosen_raw_dir)
                chosen_pair = st.selectbox(
                    "Saved session",
                    options=available,
                    format_func=lambda ps: f"{unit_lbl} {ps[0]}, {sess_lbl} {ps[1]}",
                )
                if chosen_pair is not None:
                    raw_frames, raw_events = load_raw_session(chosen_raw_dir, chosen_pair[0], chosen_pair[1])
                    st.caption(f"Loaded {len(raw_frames):,} readings and {len(raw_events)} event table(s).")
                    st.dataframe(raw_frames.head(100), hide_index=True, width="stretch")
                    for ev_k, ev_tbl in raw_events.items():
                        st.caption(f"Event {ev_k} ({len(ev_tbl)} rows)")
                        st.dataframe(ev_tbl.head(50), hide_index=True, width="stretch")
