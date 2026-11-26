"""Unit and Streamlit AppTest checks for Step 2 (Parameters) and Step 3 (Preview session) UX improvements."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from gui.components.tab_parameters import _format_usage, _pluralise, _slider_bounds  # noqa: E402
from gui.components.tab_preview import (  # noqa: E402
    _build_context_rows,
    _build_features_df,
    _continuous_noise_stats,
    _extract_clean_features,
    _missed_event_times,
    _shift_window,
    _stage_display,
)
from gui.state import current_run_signature  # noqa: E402
from sdg import Scenario, simulate_session  # noqa: E402
from sdg.noise import EventTable  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "gui" / "app.py")
SCENARIOS_DIR = Path(__file__).resolve().parents[1] / "scenarios"


@pytest.fixture
def at():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception, app.exception
    return app


_STEP_INDEX = {
    "Scenario": 1,
    "Parameters": 2,
    "Preview session": 3,
    "Generate dataset": 4,
    "Train & evaluate": 5,
}


def _goto(app: AppTest, step: str) -> None:
    app.button(key=f"pipeline_step_{_STEP_INDEX[step]}").click().run()
    assert not app.exception, app.exception
    assert not app.error, [e.value for e in app.error]


def _load_custom_yaml(app: AppTest, yaml_text: str) -> None:
    sc = Scenario.from_string(yaml_text)
    app.session_state["validated_yaml"] = yaml_text
    app.session_state["yaml_draft"] = yaml_text
    app.session_state["param_overrides"] = {k: float(v) for k, v in sc.params.items()}
    app.session_state["applied_param_defaults"] = {k: float(v) for k, v in sc.params.items()}
    app.session_state["pop_participants"] = int(sc.spec.population.participants)
    app.session_state["pop_sessions"] = int(sc.spec.population.sessions_per_participant)
    app.session_state["applied_population"] = (
        int(sc.spec.population.participants),
        int(sc.spec.population.sessions_per_participant),
    )
    app.session_state["applied_name"] = sc.name
    app.session_state["preview_baseline"] = None
    app.run()
    assert not app.exception, app.exception
    assert not app.error, [e.value for e in app.error]


def _features_df(app: AppTest) -> pd.DataFrame:
    return next(d.value for d in app.dataframe if "Feature" in d.value.columns)


def _context_df(app: AppTest) -> pd.DataFrame:
    return next(d.value for d in app.dataframe if "Factor" in d.value.columns)


# ---- Step 2 pure-Python unit tests ---------------------------------------------------------------------------
def test_slider_bounds_default_zero_allows_negative():
    lo, hi, step = _slider_bounds(0.0)
    assert lo < 0.0 < hi
    assert lo == pytest.approx(-hi)
    assert step > 0.0

    # Expands cleanly if current_val is outside base bounds
    lo2, hi2, _ = _slider_bounds(0.0, -8.5)
    assert lo2 == pytest.approx(-8.5)
    assert hi2 >= 5.0

    # Positive default stays >= 0 unless current_val is negative
    lo3, hi3, _ = _slider_bounds(1.0, 1.0)
    assert lo3 == pytest.approx(0.0)
    assert hi3 == pytest.approx(3.0)

    lo4, hi4, _ = _slider_bounds(-2.0, -2.0)
    assert lo4 == pytest.approx(-6.0)
    assert hi4 == pytest.approx(6.0)


def test_format_usage_empty_short_and_truncated():
    assert "Not used anywhere" in _format_usage([])
    assert _format_usage(["hand_speed noise (jitter sd)"]) == "Affects: hand_speed noise (jitter sd)"
    many = [f"node_{i} noise (jitter sd)" for i in range(8)]
    out = _format_usage(many, max_items=3, max_chars=80)
    assert out.startswith("Affects: ")
    assert "(+" in out and "more)" in out


def test_pluralise_common_nouns():
    assert _pluralise("participant") == "participants"
    assert _pluralise("machine") == "machines"
    assert _pluralise("run") == "runs"
    assert _pluralise("batch") == "batches"
    assert _pluralise("entity") == "entities"
    assert _pluralise("day") == "days"


# ---- Step 3 pure-Python unit tests ---------------------------------------------------------------------------
def test_shift_window_panning_and_clamping():
    assert _shift_window(0.0, 60.0, 600.0, +1) == (60.0, 120.0)
    assert _shift_window(60.0, 120.0, 600.0, -1) == (0.0, 60.0)
    # Clamps while preserving window width
    assert _shift_window(20.0, 80.0, 600.0, -1) == (0.0, 60.0)
    assert _shift_window(550.0, 590.0, 600.0, +1) == (560.0, 600.0)
    # Full session stays full session
    assert _shift_window(0.0, 600.0, 600.0, +1) == (0.0, 600.0)


def test_stage_display_formats_numeric_ranges():
    stages = [("mild", 0.33), ("moderate", 0.66), ("severe", 1.0)]
    assert _stage_display("mild", stages) == "mild (≤ 0.33)"
    assert _stage_display("moderate", stages) == "moderate (0.33–0.66)"
    assert _stage_display("severe", stages) == "severe (0.66–1)"
    assert _stage_display("", stages) == "—"
    assert _stage_display("custom", stages) == "custom"


def test_continuous_noise_stats_rms_and_sd_pct():
    clean = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    obs = np.array([1.1, 1.9, np.nan, 4.1, 4.9])
    rms, pct, miss = _continuous_noise_stats(clean, obs)
    assert rms == pytest.approx(0.1)
    assert miss == pytest.approx(20.0)
    assert pct is not None and pct > 0.0

    # Constant clean signal -> rms_pct is None
    rms_c, pct_c, miss_c = _continuous_noise_stats(np.ones(5), np.ones(5) + 0.2)
    assert rms_c == pytest.approx(0.2)
    assert pct_c is None
    assert miss_c == pytest.approx(0.0)


def test_missed_event_times_uses_src_not_jittered_t():
    clean_ev = EventTable(
        frame=np.array([10, 20, 30, 40], dtype=np.int64),
        t=np.array([1.0, 2.0, 3.0, 4.0], dtype=float),
        fields={"v": np.array([1.0, 2.0, 3.0, 4.0])},
    )
    # Event index 1 (t=2.0) was dropped, AND surviving events had time_jitter applied to both t and frame!
    obs_ev = EventTable(
        frame=np.array([12, 28, 43], dtype=np.int64),
        t=np.array([1.2, 2.8, 4.3], dtype=float),
        fields={"v": np.array([1.0, 3.0, 4.0])},
        src=np.array([0, 2, 3], dtype=np.int64),
    )
    missed = _missed_event_times(clean_ev, obs_ev)
    assert missed.tolist() == pytest.approx([2.0])


def test_clean_vs_noisy_and_baseline_features_df():
    sc = Scenario.from_yaml(SCENARIOS_DIR / "tovertafel_demo.yaml")
    res_base = simulate_session(sc, seed=42, participant=0, session=0)
    res_noisy = simulate_session(sc.with_params(noise=3.0), seed=42, participant=0, session=0)

    clean_feats = _extract_clean_features(res_noisy, sc.compiled)
    assert set(clean_feats) == set(res_noisy.features)
    assert clean_feats["hand_speed__missing_frac"] == pytest.approx(0.0)

    df_plain = _build_features_df(res_noisy, sc.compiled)
    assert list(df_plain.columns) == ["Measurement", "Feature", "Without noise", "With noise", "Noise shift"]
    row = df_plain.loc[df_plain["Feature"] == "hand_speed__sd"].iloc[0]
    assert row["Noise shift"] == pytest.approx(row["With noise"] - row["Without noise"], abs=1e-4)

    df_pinned = _build_features_df(res_noisy, sc.compiled, baseline_res=res_base)
    assert list(df_pinned.columns) == [
        "Measurement",
        "Feature",
        "Without noise",
        "Baseline",
        "Now",
        "Δ vs baseline",
        "Noise shift",
    ]
    row_p = df_pinned.loc[df_pinned["Feature"] == "hand_speed__sd"].iloc[0]
    assert row_p["Δ vs baseline"] == pytest.approx(row_p["Now"] - row_p["Baseline"], abs=1e-4)

    # Filter narrows rows
    df_filt = _build_features_df(res_noisy, sc.compiled, feat_filter="missing")
    assert len(df_filt) > 0
    assert all("missing" in f for f in df_filt["Feature"])


def test_context_rows_respect_unit_and_session_labels():
    sc = Scenario.from_yaml(SCENARIOS_DIR / "machine_wear.yaml")
    res = simulate_session(sc, seed=7, participant=0, session=0)
    rows = _build_context_rows(res, sc.compiled, "machine", "run")
    assert rows
    assert all("Updated" not in r for r in rows)
    scopes = {r["Scope"] for r in rows}
    assert "per machine" in scopes
    assert "per run" in scopes
    assert any("(target)" in r["Factor"] for r in rows)


# ---- Step 2 AppTest checks -----------------------------------------------------------------------------------
def test_step2_knob_usage_unused_warning_and_per_knob_reset(at):
    # Inject a scenario with an unused default-0 knob alongside a used knob
    yaml_text = at.session_state["validated_yaml"]
    yaml_with_unused = yaml_text.replace(
        "  individual: 1.0   # scales between-person and between-day variability",
        "  individual: 1.0   # scales between-person and between-day variability\n"
        "  spare_offset: 0.0 # an unused zero-centred knob",
    )
    _load_custom_yaml(at, yaml_with_unused)
    _goto(at, "Parameters")

    # Usage captions shown for used knobs, orange warning for unused knob
    captions = [c.value for c in at.caption]
    assert any(c.startswith("Affects:") for c in captions)
    assert any("Not used anywhere in this scenario" in c for c in captions)

    # Default-0 knob allows negative values
    spare_key = next(w.key for w in at.slider if (w.key or "").endswith("_spare_offset"))
    at.slider(key=spare_key).set_value(-2.5).run()
    assert not at.exception
    assert at.session_state["param_overrides"]["spare_offset"] == pytest.approx(-2.5)

    # Change 'noise' as well; check changed marker & per-knob reset resets ONLY noise
    noise_key = next(w.key for w in at.slider if (w.key or "").endswith("_noise"))
    noise_reset = next(b.key for b in at.button if (b.key or "").endswith("_reset_tovertafel_demo_noise"))
    assert at.button(key=noise_reset).disabled is True

    at.slider(key=noise_key).set_value(2.5).run()
    assert "(changed)" in at.slider(key=noise_key).label
    assert at.button(key=noise_reset).disabled is False

    at.button(key=noise_reset).click().run()
    assert not at.exception
    assert at.session_state["param_overrides"]["noise"] == pytest.approx(1.0)
    assert at.session_state["param_overrides"]["spare_offset"] == pytest.approx(-2.5)
    assert at.button(key=noise_reset).disabled is True


def test_step2_custom_labels_and_dataset_mismatch_warning(at):
    yaml_text = (SCENARIOS_DIR / "machine_wear.yaml").read_text(encoding="utf-8")
    yaml_custom = yaml_text.replace(
        "  days_between_sessions: 30",
        "  days_between_sessions: 30\n  unit_label: machine\n  session_label: run",
    )
    _load_custom_yaml(at, yaml_custom)
    _goto(at, "Parameters")

    assert at.number_input(key="pop_participants_input").label == "Machines"
    assert at.number_input(key="pop_sessions_input").label == "Runs per machine"
    assert any("not automatically updated" in m.value for m in at.markdown)

    # Attach a dataset provenance matching the defaults, then change noise to trigger mismatch warning
    sc = Scenario.from_string(at.session_state["validated_yaml"])
    prov = current_run_signature(
        at.session_state["validated_yaml"],
        sc,
        int(at.session_state["seed"]),
        participants=int(at.session_state["pop_participants"]),
        sessions=int(at.session_state["pop_sessions"]),
    )
    at.session_state["dataset"] = {
        "df": pd.DataFrame({"participant_id": [0], "session_index": [0], "label": [0.5], "stage": ["service"]}),
        "scenario_name": sc.name,
        "provenance": prov,
    }
    noise_key = next(w.key for w in at.slider if (w.key or "").endswith("_noise"))
    at.slider(key=noise_key).set_value(2.0).run()
    assert not at.exception
    assert any("out of date" in w.value and "noise:" in w.value for w in at.warning)

    # Clicking jump button navigates to Generate dataset
    at.button(key="param_goto_generate").click().run()
    assert not at.exception
    assert at.session_state["active_step"] == "Generate dataset"

    # Returning to Step 2 after leaving Step 1 in Build mode: Quick demo button MUST land on Overview!
    _goto(at, "Scenario")
    at.segmented_control(key="scenario_mode").set_value("Build").run()
    assert at.session_state["scenario_mode"] == "Build"
    _goto(at, "Parameters")
    at.button(key="param_goto_quick_demo").click().run()
    assert not at.exception
    assert at.session_state["active_step"] == "Scenario"
    assert at.session_state["scenario_mode"] == "Overview"
    assert any(b.label == "Run quick demo" for b in at.button)


# ---- Step 3 AppTest checks -----------------------------------------------------------------------------------
def test_step3_knobs_popover_syncs_with_step2_and_baseline_pinning(at):
    _goto(at, "Preview session")

    # Initially no baseline pinned; Clear baseline disabled
    assert at.session_state["preview_baseline"] is None
    assert at.button(key="preview_clear_baseline").disabled is True

    # Pin baseline at default knobs (noise=1.0)
    at.button(key="preview_pin_baseline").click().run()
    assert not at.exception
    assert at.session_state["preview_baseline"] is not None
    assert at.button(key="preview_clear_baseline").disabled is False

    # Tune noise inside Preview's Knobs popover
    pk_noise = next(w.key for w in at.slider if (w.key or "").startswith("preview_knob_slider_") and w.key.endswith("_noise"))
    at.slider(key=pk_noise).set_value(2.5).run()
    assert not at.exception
    assert at.session_state["param_overrides"]["noise"] == pytest.approx(2.5)

    # Features dataframe now shows Baseline, Now, Δ vs baseline, Without noise, Noise shift
    feat_df = _features_df(at)
    for col in ("Without noise", "Baseline", "Now", "Δ vs baseline", "Noise shift"):
        assert col in feat_df.columns
    assert (feat_df["Δ vs baseline"].dropna().abs() > 0).any()

    # Switching to Step 2 shows the same updated value (2.5) in sync
    _goto(at, "Parameters")
    p2_noise = next(w.key for w in at.slider if (w.key or "").startswith("param_slider_") and w.key.endswith("_noise"))
    assert at.slider(key=p2_noise).value == pytest.approx(2.5)

    # Change on Step 2 to 1.75 -> Preview popover syncs cleanly
    at.slider(key=p2_noise).set_value(1.75).run()
    _goto(at, "Preview session")
    assert at.slider(key=pk_noise).value == pytest.approx(1.75)

    # Clear baseline removes Baseline / Δ vs baseline columns
    at.button(key="preview_clear_baseline").click().run()
    assert not at.exception
    assert at.session_state["preview_baseline"] is None
    feat_df_after = _features_df(at)
    assert "Baseline" not in feat_df_after.columns
    assert "Without noise" in feat_df_after.columns and "Noise shift" in feat_df_after.columns


def test_step3_noise_only_toggle_panning_and_whole_session_features(at):
    _goto(at, "Preview session")

    # Continuous measurement captions show Noise RMS and % of clean SD
    assert any("Noise RMS:" in c.value and "Sensor gaps:" in c.value for c in at.caption)

    # Whole-session features caption explicitly clarifies time window independence
    assert any(
        "Computed over the whole session" in c.value and "time window above does not change" in c.value
        for c in at.caption
    )
    feats_before = _features_df(at).copy()

    # Toggle "Show noise only (recorded − clean)"
    at.toggle(key="preview_noise_only").set_value(True).run()
    assert not at.exception and not at.error

    # Panning: starts at (0, 60) -> Earlier disabled, Later enabled
    assert at.session_state["preview_window_slider"] == (0.0, 60.0)
    assert at.button(key="preview_pan_earlier").disabled is True
    assert at.button(key="preview_pan_later").disabled is False

    at.button(key="preview_pan_later").click().run()
    assert not at.exception
    lo, hi = at.session_state["preview_window_slider"]
    assert lo == pytest.approx(60.0)
    assert hi == pytest.approx(120.0)
    assert at.button(key="preview_pan_earlier").disabled is False

    # Features table values are unchanged by panning the time window
    feats_after = _features_df(at)
    pd.testing.assert_frame_equal(feats_before, feats_after)

    at.button(key="preview_pan_earlier").click().run()
    assert at.session_state["preview_window_slider"] == (0.0, 60.0)


def test_step3_readonly_seed_random_session_top_context_and_jump_to_stage(at):
    at.session_state["seed"] = 123
    at.session_state["pop_participants"] = 10
    at.session_state["pop_sessions"] = 3
    _goto(at, "Preview session")

    # Seed is read-only: no seed number_input, caption displays seed and Step 2 hint
    assert not any("seed" in (w.label or "").lower() for w in at.number_input)
    assert any("Seed **123**" in c.value and "Step 2" in c.value for c in at.caption)
    assert at.session_state["seed"] == 123

    # Stage metric includes numeric range
    stage_metric = next(m for m in at.metric if m.label == "Stage")
    assert "(" in stage_metric.value and ")" in stage_metric.value

    # Top context table has Factor/Scope/Value/Description (no Updated jargon) and sits above features table
    ctx_df = _context_df(at)
    assert list(ctx_df.columns) == ["Factor", "Scope", "Value", "Description"]
    assert "per participant" in set(ctx_df["Scope"])
    assert "per session" in set(ctx_df["Scope"])
    ctx_idx = next(i for i, d in enumerate(at.dataframe) if "Factor" in d.value.columns)
    feat_idx = next(i for i, d in enumerate(at.dataframe) if "Feature" in d.value.columns)
    assert ctx_idx < feat_idx

    # Random session picks within (pop_participants, pop_sessions) and does NOT mutate seed
    at.button(key="preview_random_session").click().run()
    assert not at.exception
    assert 0 <= at.session_state["preview_participant"] < 10
    assert 0 <= at.session_state["preview_session"] < 3
    assert at.session_state["seed"] == 123

    # Out-of-population participant shows subtle orange warning caption
    at.number_input(key="preview_participant_input").set_value(25).run()
    assert not at.exception
    assert any("outside the configured Step 2 population" in c.value for c in at.caption)

    # Provide a dataset with known stage assignments -> Jump to stage moves directly to matching (p, s)
    sc = Scenario.from_string(at.session_state["validated_yaml"])
    at.session_state["dataset"] = {
        "df": pd.DataFrame(
            {
                "participant_id": [1, 4, 7],
                "session_index": [0, 2, 1],
                "label": [0.15, 0.50, 0.85],
                "stage": ["mild", "moderate", "severe"],
            }
        ),
        "scenario_name": sc.name,
    }
    at.run()
    assert not at.exception
    at.selectbox(key="preview_jump_stage_select").set_value("severe").run()
    at.button(key="preview_jump_stage_btn").click().run()
    assert not at.exception
    assert at.session_state["preview_participant"] == 7
    assert at.session_state["preview_session"] == 1
    assert at.session_state["seed"] == 123

    # When dataset provenance has a different seed, Jump to stage is disabled so it never jumps to the wrong stage
    at.session_state["dataset"]["provenance"] = current_run_signature(
        at.session_state["validated_yaml"], sc, seed=999, participants=10, sessions=3
    )
    at.run()
    assert at.button(key="preview_jump_stage_btn").disabled is True
    assert any("Jump to stage is paused" in c.value for c in at.caption)


def test_step3_respects_custom_unit_and_session_labels(at):
    yaml_text = (SCENARIOS_DIR / "machine_wear.yaml").read_text(encoding="utf-8")
    yaml_custom = yaml_text.replace(
        "  days_between_sessions: 30",
        "  days_between_sessions: 30\n  unit_label: machine\n  session_label: run",
    )
    _load_custom_yaml(at, yaml_custom)
    _goto(at, "Preview session")

    assert at.number_input(key="preview_participant_input").label == "Machine #"
    assert at.number_input(key="preview_session_input").label == "Run #"
    assert at.button(key="preview_random_session").label == "Random run"
    assert any("Computed over the whole run" in c.value for c in at.caption)
    ctx_df = _context_df(at)
    assert "per machine" in set(ctx_df["Scope"])
    assert "per run" in set(ctx_df["Scope"])
