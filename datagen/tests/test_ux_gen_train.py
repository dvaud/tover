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

from gui.components.tab_generate import (  # noqa: E402
    build_feature_check_table,
    estimate_run_resources,
    existing_dataset_warning,
    format_progress_text,
    resolve_output_dir,
)
from sdg import Scenario  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "gui" / "app.py")
SCENARIOS_DIR = Path(__file__).resolve().parents[1] / "scenarios"


_STEP_INDEX = {
    "Scenario": 1,
    "Parameters": 2,
    "Preview session": 3,
    "Generate dataset": 4,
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


# ---------------------------------------------------------------------------
# Step 5 AppTest integration: real data, borrowed stages, missing label, instant top_k, Pin/Compare, Use this dataset
# ---------------------------------------------------------------------------


