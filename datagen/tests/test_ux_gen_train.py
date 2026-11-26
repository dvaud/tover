"""UX tests for Step 4 (Generate dataset) and Step 5 (Train & evaluate)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import gui.components.tab_train as tab_train  # noqa: E402
import gui.state as gs  # noqa: E402
from gui.components.tab_generate import (  # noqa: E402
    build_feature_check_table,
    estimate_run_resources,
    existing_dataset_warning,
    format_progress_text,
    resolve_output_dir,
)
from gui.components.tab_train import (  # noqa: E402
    baseline_error_reduction,
    build_run_history_entry,
    format_saved_dataset_option,
    results_headline,
    results_headline_details,
    suggested_next_steps,
)
from sdg import Scenario, simulate  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "gui" / "app.py")
SCENARIOS_DIR = Path(__file__).resolve().parents[1] / "scenarios"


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


# ---------------------------------------------------------------------------
# Step 4 unit tests: provenance, overwrite warning, keep previous, ETA, Feature check
# ---------------------------------------------------------------------------


def test_resolve_output_dir_keep_previous(tmp_path):
    base = tmp_path / "run"
    assert resolve_output_dir(str(base), keep_previous=False) == base
    sub = resolve_output_dir(str(base), keep_previous=True, timestamp="20261126-120000")
    assert sub == base / "20261126-120000"


def test_existing_dataset_warning_quotes_manifest_metadata(tmp_path):
    assert existing_dataset_warning(tmp_path) is None

    (tmp_path / "features.parquet").write_bytes(b"placeholder")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "scenario": "machine_wear",
                "participants": 40,
                "sessions_per_participant": 3,
                "rows": 120,
                "seed": 7,
                "params": {"noise": 1.5, "effect": 0.8},
            }
        ),
        encoding="utf-8",
    )
    msg = existing_dataset_warning(tmp_path)
    assert msg is not None
    assert "machine_wear" in msg
    assert "40×3" in msg
    assert "seed 7" in msg
    assert "noise=1.5" in msg
    assert "Keep previous run" in msg


def test_estimate_run_resources_and_large_run_threshold():
    sc = Scenario.from_yaml(SCENARIOS_DIR / "machine_wear.yaml")
    cs = sc.compiled
    est_small = estimate_run_resources(sc, cs, 20, 2, jobs=1)
    assert est_small["total_sessions"] == 40
    assert est_small["large_run"] is False
    assert est_small["est_seconds"] > 0
    assert est_small["est_mb"] > 0

    est_big = estimate_run_resources(sc, cs, 50_000, 3, jobs=1)
    assert est_big["total_sessions"] == 150_000
    assert est_big["large_run"] is True

    # Calibrated from a previous dataset timing
    prev_ds = {
        "df": pd.DataFrame({"participant_id": range(10)}),
        "scenario_name": sc.name,
        "timings_s": {"simulate": 2.0, "total": 2.5},
    }
    est_cal = estimate_run_resources(sc, cs, 50, 2, jobs=1, current_dataset=prev_ds)
    assert est_cal["calibrated"] is True
    assert est_cal["est_seconds"] == pytest.approx(20.0)


def test_format_progress_text_includes_eta():
    assert "0 of 300 participants" in format_progress_text(0, 300, 0.0)
    mid = format_progress_text(100, 300, 5.0)
    assert "100 of 300 participants" in mid
    assert "10 s left" in mid
    done = format_progress_text(300, 300, 15.0)
    assert "300 of 300 participants" in done


def test_build_feature_check_table_spearman_constant_and_nans():
    df = pd.DataFrame(
        {
            "participant_id": [0, 0, 1, 1, 2, 2],
            "session_index": [0, 1, 0, 1, 0, 1],
            "days": [0, 7, 0, 7, 0, 7],
            "duration_min": [20.0] * 6,
            "label": [0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
            "stage": ["a", "a", "b", "b", "c", "c"],
            "truth__hidden": [0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
            "f_monotonic": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "f_inverse_nan": [10.0, np.nan, 6.0, 4.0, 2.0, 0.0],
            "f_constant": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            "f_all_nan": [np.nan] * 6,
        }
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tbl = build_feature_check_table(df)

    # Zero ConstantInputWarning / RuntimeWarning
    assert not caught, [str(w.message) for w in caught]

    # Leakage guard: metadata and truth__* must never appear
    feats = set(tbl["Feature"])
    assert feats == {"f_monotonic", "f_inverse_nan", "f_constant", "f_all_nan"}
    assert "truth__hidden" not in feats
    assert "label" not in feats

    by_feat = tbl.set_index("Feature")
    assert by_feat.loc["f_monotonic", "Spearman ρ with target"] == pytest.approx(1.0)
    assert bool(by_feat.loc["f_monotonic", "Constant?"]) is False
    assert by_feat.loc["f_inverse_nan", "Spearman ρ with target"] == pytest.approx(-1.0)
    assert by_feat.loc["f_inverse_nan", "Missing %"] == pytest.approx(16.7, abs=0.1)
    assert bool(by_feat.loc["f_constant", "Constant?"]) is True
    assert np.isnan(by_feat.loc["f_constant", "Spearman ρ with target"])
    assert bool(by_feat.loc["f_all_nan", "Constant?"]) is True
    assert by_feat.loc["f_all_nan", "Missing %"] == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# Step 4 AppTest integration: provenance, staleness, overwrite warning, Keep previous, Feature check
# ---------------------------------------------------------------------------


def test_step4_provenance_overwrite_warning_keep_previous_and_staleness(tmp_path):
    app = AppTest.from_file(APP, default_timeout=60).run()
    sel = app.selectbox(key="sidebar_scenario_select")
    sel.set_value(next(o for o in sel.options if o.endswith("machine_wear.yaml"))).run()

    _goto(app, "Generate dataset")
    out_dir = tmp_path / "gen_test"
    next(t for t in app.text_input if "out" in (t.value or "")).set_value(str(out_dir))
    app.number_input(key="gen_participants_input").set_value(8)
    app.number_input(key="gen_sessions_input").set_value(2)
    next(b for b in app.button if b.label == "Generate dataset").click().run()

    assert not app.exception and not app.error
    ds = app.session_state["dataset"]
    assert ds is not None
    assert "provenance" in ds and ds["provenance"]["scenario_name"] == "machine_wear"
    assert ds["provenance"]["participants"] == 8 and ds["provenance"]["sessions"] == 2
    assert any("Produced by:" in c.value for c in app.caption)

    # Even when target_dir == current["out_dir"], an explicit st.warning must warn about overwriting!
    assert any("will be overwritten" in w.value and "machine_wear" in w.value for w in app.warning)

    # Feature check section rendered with selectbox
    assert any("Feature check" in s.value for s in app.subheader)
    assert app.selectbox(key="gen_feature_check_select").options

    # Change seed -> staleness warning appears
    app.number_input(key="gen_seed_input").set_value(99).run()
    assert any("Settings changed since this dataset was generated" in w.value and "seed" in w.value for w in app.warning)

    # Enable "Keep previous run" -> overwrite warning disappears and a timestamped subfolder is created
    app.toggle(key="gen_keep_previous").set_value(True).run()
    assert not any("will be overwritten" in w.value for w in app.warning)
    next(b for b in app.button if b.label == "Generate dataset").click().run()
    assert not app.exception and not app.error
    new_out = Path(app.session_state["dataset"]["out_dir"])
    assert new_out.parent == out_dir
    assert (new_out / "features.parquet").exists()
    assert (out_dir / "features.parquet").exists()


# ---------------------------------------------------------------------------
# Step 5 unit tests: headline, notes, chance accuracy, baseline error, next steps, picker
# ---------------------------------------------------------------------------


def test_results_headline_uses_score_band_and_preserves_both_small_n_and_high_r2():
    # Boundary 0.85 must be "very_high" (matching sdg.ml.score_band's < 0.85 threshold)
    res_boundary = {
        "level": "session",
        "n_participants": 12,
        "stages": ["low", "mid", "high"],
        "metrics": {
            "ridge": {"r2_mean": 0.85, "mae_mean": 0.05, "balanced_accuracy": 0.90},
            "baseline_mean": {"r2_mean": -0.01, "mae_mean": 0.20, "balanced_accuracy": 0.33},
        },
    }
    headline, notes = results_headline_details(res_boundary, "wear", model_name="ridge", is_real_data=False)
    assert "very high" in headline
    assert "75% lower error" in headline
    # BOTH small-N warning AND high-R² caveat must be preserved!
    assert len(notes) == 2
    assert any("Only 12 participants" in n for n in notes)
    assert any("Very high scores on synthetic data" in n for n in notes)

    # Backwards-compatible results_headline keeps both notes joined
    _, combined_note = results_headline(res_boundary, "wear")
    assert combined_note is not None
    assert "Only 12 participants" in combined_note
    assert "Very high scores on synthetic data" in combined_note


def test_results_headline_populated_stage_chance_accuracy_and_baseline_model():
    pred_df = pd.DataFrame(
        {
            "participant_id": [0, 1, 2, 3],
            "label": [0.1, 0.2, 0.4, 0.45],
            "stage": ["low", "low", "mid", "mid"],  # only 2 of 4 stages present!
        }
    )
    res = {
        "level": "session",
        "n_participants": 40,
        "stages": ["low", "mid", "high", "severe"],
        "predictions": pred_df,
        "metrics": {
            "ridge": {"r2_mean": 0.55, "mae_mean": 0.12, "balanced_accuracy": 0.72},
            "baseline_mean": {"r2_mean": -0.02, "mae_mean": 0.20, "balanced_accuracy": 0.50},
        },
    }
    headline, notes = results_headline_details(res, "wear", model_name="ridge")
    assert "guessing would give 50%" in headline  # 1/2, NOT 1/4 = 25%
    assert "40% lower error" in headline
    assert any("Only 2 of 4 defined stages" in n for n in notes)

    # Baseline selected: headline reflects baseline directly
    base_h, _ = results_headline_details(res, "wear", model_name="baseline_mean")
    assert "Average-only baseline" in base_h
    assert "guessing would give 50%" in base_h


def test_baseline_error_reduction_formats():
    frac, txt = baseline_error_reduction(0.116, 0.200)
    assert frac == pytest.approx(0.42)
    assert txt == "42% lower error"

    _, txt_worse = baseline_error_reduction(0.25, 0.20)
    assert "worse than average" in txt_worse

    _, txt_same = baseline_error_reduction(0.20, 0.20)
    assert txt_same == "same as average"


def test_suggested_next_steps_disconnected_target_and_linear_overfit():
    # Minimal scenario where target is disconnected from measurement
    raw = {
        "name": "disconnected_test",
        "clock_hz": 1,
        "population": {
            "participants": 20,
            "sessions_per_participant": 2,
            "session_minutes": {"dist": "constant", "value": 1},
        },
        "nodes": {
            "target_x": {"scope": "participant", "type": "random", "dist": {"dist": "uniform", "low": 0, "high": 1}},
            "sensor_y": {
                "scope": "frame",
                "type": "smooth",
                "observed": True,
                "mean": 0.0,
                "reversion_s": 5.0,
                "sd": 1.0,
            },
        },
        "label": {"node": "target_x", "stages": [{"name": "low", "max": 0.5}, {"name": "high", "max": 1.0}]},
    }
    cs = Scenario.from_dict(raw).compiled

    res = {
        "n_participants": 25,
        "n_rows": 50,
        "n_features": 20,
        "metrics": {
            "ridge": {"r2_mean": -0.05},
            "linear": {"r2_mean": -0.60},
        },
    }
    steps = suggested_next_steps(res, is_real_data=False, cs=cs, matches_scenario=True)
    assert any("not connected to any measurement" in s for s in steps)
    assert any("overfitting" in s for s in steps)
    assert any("Only 25 participants" in s for s in steps)


def test_format_saved_dataset_option_with_manifest(tmp_path):
    syn = tmp_path / "syn_run"
    syn.mkdir()
    fp = syn / "features.parquet"
    fp.write_bytes(b"x")
    (syn / "manifest.json").write_text(
        json.dumps({"scenario": "machine_wear", "participants": 50, "sessions_per_participant": 3, "seed": 42}),
        encoding="utf-8",
    )
    lbl = format_saved_dataset_option(fp)
    assert "machine_wear" in lbl and "50×3" in lbl and "seed 42" in lbl

    real = tmp_path / "real_unlabelled"
    real.mkdir()
    rfp = real / "features.parquet"
    rfp.write_bytes(b"x")
    (real / "manifest.json").write_text(
        json.dumps({"source": "real recordings", "scenario": "machine_wear", "participants": 12, "rows": 24, "has_label": False}),
        encoding="utf-8",
    )
    rlbl = format_saved_dataset_option(rfp)
    assert "real recordings" in rlbl and "has target: no" in rlbl


def test_build_run_history_entry_fields():
    ds = {
        "scenario_name": "machine_wear",
        "provenance": {
            "scenario_name": "machine_wear",
            "params": {"noise": 2.0, "effect": 1.0},
            "default_params": {"noise": 1.0, "effect": 1.0},
            "seed": 42,
        },
    }
    res = {
        "level": "session",
        "n_participants": 30,
        "n_rows": 60,
        "metrics": {
            "ridge": {"r2_mean": 0.654, "mae_mean": 0.10, "balanced_accuracy": 0.78},
            "baseline_mean": {"r2_mean": -0.01, "mae_mean": 0.25, "balanced_accuracy": 0.33},
        },
    }
    row = build_run_history_entry(ds, res)
    assert row["Source"] == "machine_wear"
    assert row["Model"] == "Ridge regression"
    assert row["Knobs"] == "noise=2"
    assert row["Seed"] == "42"
    assert row["R²"] == pytest.approx(0.654)
    assert row["Error vs baseline"] == "60% lower error"
    assert row["Balanced acc."] == "78.0%"


# ---------------------------------------------------------------------------
# Step 5 AppTest integration: real data, borrowed stages, missing label, instant top_k, Pin/Compare, Use this dataset
# ---------------------------------------------------------------------------


def test_step5_real_data_caveat_and_use_this_dataset(tmp_path, monkeypatch):
    sc = Scenario.from_yaml(SCENARIOS_DIR / "machine_wear.yaml")
    out = tmp_path / "out" / "real_recordings"
    simulate(sc, participants=12, sessions=2, seed=1, jobs=1, out=out)
    # Mark manifest as real recordings
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "source": "real recordings",
                "scenario": "machine_wear",
                "participants": 12,
                "rows": 24,
                "has_label": True,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(gs, "OUT_DIR", tmp_path / "out")

    app = AppTest.from_file(APP, default_timeout=60).run()
    _goto(app, "Train & evaluate")
    assert not app.error, [e.value for e in app.error]

    # Real-data caveat shown, synthetic-rules disclaimer NOT shown
    all_captions = "\n".join(c.value for c in app.caption)
    assert "Real recordings:" in all_captions
    assert "learns back the rules written in the scenario" not in all_captions
    assert "Produced by: Real recordings" in all_captions

    # Click "Use this dataset" -> syncs into session_state["dataset"], stays on disk view, and replaces button
    app.button(key="btn_use_saved_dataset").click().run()
    assert not app.exception
    assert app.session_state["dataset"] is not None
    assert Path(app.session_state["dataset"]["out_dir"]) == out
    assert any("Dataset:" in c.value for c in app.sidebar.caption)
    assert app.session_state["train_source_mode"] == "disk"
    assert not any(b.key == "btn_use_saved_dataset" for b in app.button)


def test_step5_borrowed_stages_warning_and_missing_label_message(tmp_path, monkeypatch):
    sc = Scenario.from_yaml(SCENARIOS_DIR / "machine_wear.yaml")

    # 1) Saved dataset WITHOUT scenario.resolved.yaml -> borrowed-stages warning
    out_borrowed = tmp_path / "out" / "borrowed"
    simulate(sc, participants=10, sessions=2, seed=2, jobs=1, out=out_borrowed)
    (out_borrowed / "scenario.resolved.yaml").unlink()

    # 2) Unlabelled dataset WITHOUT label column -> dedicated actionable message
    out_unlabelled = tmp_path / "out" / "unlabelled"
    out_unlabelled.mkdir(parents=True)
    df_no_label = pd.read_parquet(out_borrowed / "features.parquet").drop(columns=["label", "stage"])
    df_no_label.to_parquet(out_unlabelled / "features.parquet")

    monkeypatch.setattr(gs, "OUT_DIR", tmp_path / "out")

    app = AppTest.from_file(APP, default_timeout=60).run()
    _goto(app, "Train & evaluate")
    app.text_input(key="train_custom_path").set_value(str(out_borrowed)).run()
    assert not app.error, [e.value for e in app.error]
    assert any("borrowed from the currently open scenario" in w.value for w in app.warning)
    # Dropdown is disabled while custom path is active
    assert app.selectbox(key="train_saved_select").disabled is True

    # Now point custom path to the unlabelled dataset
    app.text_input(key="train_custom_path").set_value(str(out_unlabelled)).run()
    assert any("optional for `sdg features`" in e.value and "sessions.csv" in e.value for e in app.error)
    assert not any("not an sdg feature table" in e.value for e in app.error)


def test_step5_instant_top_k_slicing_and_pin_compare_runs_and_staleness_jump(tmp_path, monkeypatch):
    sc = Scenario.from_yaml(SCENARIOS_DIR / "machine_wear.yaml")
    out = tmp_path / "out" / "syn"
    simulate(sc, participants=12, sessions=2, seed=5, jobs=1, out=out)
    monkeypatch.setattr(gs, "OUT_DIR", tmp_path / "out")

    # Count actual underlying train_evaluate calls when top_k changes
    gs.cached_train_evaluate.clear()
    call_count = {"n": 0}
    orig_train_eval = gs.train_evaluate

    def _counting_train_eval(*args, **kwargs):
        call_count["n"] += 1
        return orig_train_eval(*args, **kwargs)

    monkeypatch.setattr(gs, "train_evaluate", _counting_train_eval)

    # Also spy on cached_train_evaluate to ensure tab_train does NOT pass top_k
    seen_kwargs: list[dict] = []
    orig_cached = tab_train.cached_train_evaluate

    def _spy_cached(*args, **kwargs):
        seen_kwargs.append(dict(kwargs))
        return orig_cached(*args, **kwargs)

    monkeypatch.setattr(tab_train, "cached_train_evaluate", _spy_cached)

    app = AppTest.from_file(APP, default_timeout=60).run()
    _goto(app, "Train & evaluate")
    assert not app.error, [e.value for e in app.error]
    assert call_count["n"] == 1
    assert "top_k" not in seen_kwargs[-1]

    # Changing Top features must NOT trigger retraining!
    app.number_input(key="train_top_k").set_value(8).run()
    assert not app.exception
    assert call_count["n"] == 1

    # Pin result -> Compare runs table appears, duplicate pin ignored; Clear history clears it
    app.button(key="btn_pin_result").click().run()
    assert len(app.session_state["run_history"]) == 1
    assert app.session_state["run_history"][0]["Model"] == "Ridge regression"
    assert any("Compare runs" in s.value for s in app.subheader)
    app.button(key="btn_pin_result").click().run()
    assert len(app.session_state["run_history"]) == 1  # deduplicated

    # Switching Model to inspect -> updates feature weights section and Pin result records Linear regression
    app.selectbox(key="train_inspect_model_input").set_value("linear").run()
    assert any("plain linear regression weights" in c.value.lower() for c in app.caption)
    app.button(key="btn_pin_result").click().run()
    assert len(app.session_state["run_history"]) == 2
    assert app.session_state["run_history"][1]["Model"] == "Linear regression"

    # Switching to Average-only baseline -> explains baseline has no feature weights
    app.selectbox(key="train_inspect_model_input").set_value("baseline_mean").run()
    assert any("uses no feature weights" in i.value for i in app.info)

    app.button(key="btn_clear_run_history").click().run()
    assert app.session_state["run_history"] == []

    # Because default open scenario is tovertafel_demo while dataset is machine_wear, staleness warning + jump button appear
    assert any("does not match your current scenario" in w.value for w in app.warning)
    app.button(key="btn_regen_step4").click().run()
    assert app.session_state["active_step"] == "Generate dataset"
