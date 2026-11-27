"""Unit tests for the shared GUI/UX foundation across sdg.spec, sdg.describe, sdg.ml, and gui.state."""

from __future__ import annotations

import json
import math

import pandas as pd
import pytest
from conftest import SCENARIOS, make_dict

from sdg import Scenario, simulate
from sdg.describe import dist_text, node_sentence, node_summary, param_usage, scope_text
from sdg.ml import headline, score_band, train_evaluate

DEMO_PATH = SCENARIOS / "tovertafel_demo.yaml"
MACHINE_PATH = SCENARIOS / "machine_wear.yaml"


# ---------------------------------------------------------------------------------------------------------------
# 1. Optional domain-agnostic unit labels & describe helpers
# ---------------------------------------------------------------------------------------------------------------
def test_population_unit_and_session_labels_defaults_and_custom():
    d_default = make_dict()
    sc_default = Scenario.from_dict(d_default)
    assert sc_default.spec.population.unit_label == "participant"
    assert sc_default.spec.population.session_label == "session"

    d_custom = make_dict()
    d_custom["population"]["unit_label"] = "machine"
    d_custom["population"]["session_label"] = "run"
    sc_custom = Scenario.from_dict(d_custom)
    sc_custom.validate()
    assert sc_custom.spec.population.unit_label == "machine"
    assert sc_custom.spec.population.session_label == "run"

    # Existing shipped scenarios keep validating unchanged with default labels
    for path in (DEMO_PATH, MACHINE_PATH):
        sc = Scenario.from_yaml(path)
        sc.validate()
        assert sc.spec.population.unit_label == "participant"
        assert sc.spec.population.session_label == "session"


def test_scope_text_backwards_compat_and_custom_labels():
    # 1-arg calls
    assert scope_text("participant") == "once per participant"
    assert scope_text("session") == "once per session"
    assert scope_text("frame") == "continuously"
    assert scope_text("event") == "at irregular moments"

    # Existing 2-arg calls (scope, clock_hz)
    assert scope_text("participant", 30.0) == "once per participant"
    assert scope_text("session", 10.0) == "once per session"
    assert scope_text("frame", 30.0) == "continuously, 30 times a second"
    assert scope_text("event", 30.0) == "at irregular moments"

    # Custom labels with and without clock_hz
    assert scope_text("participant", unit_label="machine") == "once per machine"
    assert scope_text("session", session_label="run") == "once per run"
    assert scope_text("participant", 10.0, unit_label="machine", session_label="run") == "once per machine"
    assert scope_text("session", 10.0, unit_label="machine", session_label="run") == "once per run"
    assert scope_text("frame", 10.0, unit_label="machine", session_label="run") == "continuously, 10 times a second"


def test_node_summary_random_dist_labels_and_em_dash():
    d = make_dict(
        nodes={
            "sev": {
                "scope": "participant",
                "type": "random",
                "dist": {"dist": "beta", "a": 2.0, "b": 2.0},
            },
            "load": {
                "scope": "session",
                "type": "random",
                "dist": {"dist": "uniform", "low": 0.2, "high": 0.8},
            },
            "sig": {
                "scope": "frame",
                "type": "smooth",
                "observed": True,
                "mean": "sev + load",
                "reversion_s": 1.0,
                "sd": 0.1,
            },
        },
    )
    d["population"]["unit_label"] = "machine"
    d["population"]["session_label"] = "run"
    cs = Scenario.from_dict(d).compiled

    sev_info = node_summary(cs, "sev")
    assert "—" in sev_info["role"] and " - " not in sev_info["role"]
    assert sev_info["measured_or_drawn"] == "once per machine"
    assert sev_info["how"] == dist_text(cs.spec.nodes["sev"].dist)
    assert "between 0 and 1" in sev_info["how"]
    assert dist_text(cs.nodes["sev"].dist) == sev_info["how"]

    load_info = node_summary(cs, "load")
    assert load_info["measured_or_drawn"] == "once per run"
    assert "between 0.2 and 0.8" in load_info["how"]

    sentence = node_sentence(cs, "sev")
    assert "once per machine" in sentence
    assert "between 0 and 1" in sentence


def test_param_usage_tracks_nodes_noise_dropouts_events_and_unused():
    sc = Scenario.from_yaml(DEMO_PATH)
    usage = param_usage(sc)
    assert set(usage) == set(sc.params)

    assert "tracker dropouts (starts per min)" in usage["noise"]
    assert "hand_speed noise (jitter sd)" in usage["noise"]
    assert "stimulus.rt_ms noise (jitter sd)" in usage["noise"]
    assert "stimulus noise (drop_event p)" in usage["noise"]

    assert "attention dwell time" in usage["effect"]
    assert "attention transitions" in usage["effect"]
    assert "hand_speed mean" in usage["effect"]
    assert "stimulus.rt_ms" in usage["effect"]

    assert "baseline_rt_ms distribution" in usage["individual"]
    assert "day_form distribution" in usage["individual"]

    # Deduplicated
    for locs in usage.values():
        assert len(locs) == len(set(locs))

    # Unused param appears with []
    d = make_dict(params={"used": 1.0, "unused": 2.0})
    d["nodes"]["sig"]["sd"] = "0.1 * used"
    sc2 = Scenario.from_dict(d)
    u2 = param_usage(sc2)
    assert u2 == {"used": ["sig sd"], "unused": []}
    # Works on CompiledScenario and ScenarioSpec as well
    assert param_usage(sc2.compiled) == u2
    assert param_usage(sc2.spec) == u2


# ---------------------------------------------------------------------------------------------------------------
# 2. Shared ML helpers (score_band, headline, train_evaluate top_k=None / all_features)
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("r2", "expected_phrase", "expected_band"),
    [
        (-0.5, "no better than guessing the average", "poor"),
        (-1e-6, "no better than guessing the average", "poor"),
        (float("nan"), "no better than guessing the average", "poor"),
        (0.0, "weakly", "weak"),
        (0.29, "weakly", "weak"),
        (0.30, "moderately well", "moderate"),
        (0.59, "moderately well", "moderate"),
        (0.60, "well", "good"),
        (0.849, "well", "good"),
        (0.85, "very well", "very_high"),
        (0.95, "very well", "very_high"),
    ],
)
def test_score_band_thresholds(r2, expected_phrase, expected_band):
    phrase, band = score_band(r2)
    assert phrase == expected_phrase
    assert band == expected_band


def test_headline_uses_score_band_consistently():
    def _res(r2: float, n: int = 50):
        return {
            "level": "session",
            "n_participants": n,
            "stages": ["lo", "mid", "hi"],
            "metrics": {"ridge": {"r2_mean": r2, "balanced_accuracy": 0.75}},
        }

    assert "no better than guessing the average" in headline(_res(-0.1))
    assert "weakly" in headline(_res(0.2))
    assert "moderately well" in headline(_res(0.5))
    assert "well:" in headline(_res(0.84))
    h_85 = headline(_res(0.85))
    assert "very well" in h_85 and "synthetic data" in h_85
    assert headline(_res(0.5, n=5)).startswith("Too little data to judge")
    assert "Only 15 participants" in headline(_res(0.5, n=15))


def test_train_evaluate_top_k_none_and_all_features():
    sc = Scenario.from_yaml(MACHINE_PATH)
    df = simulate(sc, participants=15, sessions=2, seed=1, jobs=1)
    stages = sc.compiled.stages

    res_default = train_evaluate(df, stages, level="session", n_splits=3, seed=0)
    res_k5 = train_evaluate(df, stages, level="session", n_splits=3, seed=0, top_k=5)
    res_all = train_evaluate(df, stages, level="session", n_splits=3, seed=0, top_k=None)

    n_feats = res_all["n_features"]
    assert n_feats > 5
    assert len(res_k5["coefficients"]["ridge"]) == 5
    assert len(res_all["coefficients"]["ridge"]) == n_feats
    assert len(res_all["coefficients"]["linear"]) == n_feats
    assert len(res_default["coefficients"]["ridge"]) == min(15, n_feats)

    # all_features is always populated and sorted descending by abs(coef)
    for res in (res_default, res_k5, res_all):
        assert "all_features" in res
        for model in ("ridge", "linear"):
            full = res["all_features"][model]
            assert len(full) == n_feats
            mags = [abs(v) for _, v in full]
            assert mags == sorted(mags, reverse=True)
            assert res["coefficients"][model] == full[: len(res["coefficients"][model])]


# ---------------------------------------------------------------------------------------------------------------
# 3 & 4. GUI state helpers (skipped cleanly if streamlit/gui extra is absent)
# ---------------------------------------------------------------------------------------------------------------
def _import_gui_state():
    pytest.importorskip("streamlit")
    import gui.state as gs

    return gs


def test_provenance_signature_mismatch_and_caption():
    gs = _import_gui_state()
    demo_yaml = DEMO_PATH.read_text(encoding="utf-8")
    machine_yaml = MACHINE_PATH.read_text(encoding="utf-8")
    sc_demo = Scenario.from_string(demo_yaml)
    sc_machine = Scenario.from_string(machine_yaml)

    sig = gs.current_run_signature(demo_yaml, sc_demo, seed=42, participants=100, sessions=3)
    # JSON-serialisable
    roundtripped = json.loads(json.dumps(sig))
    assert roundtripped["scenario_name"] == "tovertafel_demo"
    assert roundtripped["seed"] == 42
    assert roundtripped["participants"] == 100
    assert roundtripped["sessions"] == 3
    assert roundtripped["params"] == {"noise": 1.0, "effect": 1.0, "individual": 1.0}
    assert roundtripped["default_params"] == {"noise": 1.0, "effect": 1.0, "individual": 1.0}
    assert roundtripped["yaml_hash"] and roundtripped["spec_hash"]

    ds = {
        "scenario_name": "tovertafel_demo",
        "is_quick_demo": True,
        "provenance": sig,
        "manifest": None,
    }
    # Identical settings -> no mismatch
    assert gs.dataset_mismatch(ds, demo_yaml, sc_demo, seed=42, participants=100, sessions=3) == []

    # Different knobs, seed, and population
    sc_noisy = sc_demo.with_params(noise=2.0)
    diffs = gs.dataset_mismatch(ds, demo_yaml, sc_noisy, seed=7, participants=300, sessions=4)
    assert "noise: 1.0 → 2.0" in diffs
    assert "seed: 42 → 7" in diffs
    assert "population: 100×3 → 300×4" in diffs
    assert "scenario rules edited" not in diffs

    # Edited scenario rule
    edited_yaml = demo_yaml.replace("reversion_s: 0.3", "reversion_s: 0.6", 1)
    sc_edited = Scenario.from_string(edited_yaml)
    diffs_rule = gs.dataset_mismatch(ds, edited_yaml, sc_edited, seed=42, participants=100, sessions=3)
    assert diffs_rule == ["scenario rules edited"]

    # Different scenario
    diffs_other = gs.dataset_mismatch(ds, machine_yaml, sc_machine, seed=42, participants=100, sessions=3)
    assert "different scenario (tovertafel_demo → machine_wear)" in diffs_other
    assert "scenario rules edited" not in diffs_other

    # Real recordings are never out of date
    real_ds = {
        "scenario_name": "tovertafel_demo",
        "manifest": {"source": "real recordings", "scenario": "tovertafel_demo", "participants": 20, "rows": 40},
        "df": pd.DataFrame({"participant_id": list(range(20)) * 2}),
    }
    assert gs.dataset_mismatch(real_ds, machine_yaml, sc_machine, seed=99, participants=500, sessions=5) == []

    # Legacy dataset without provenance does not crash
    legacy_ds = {"scenario_name": "tovertafel_demo", "df": pd.DataFrame()}
    assert isinstance(gs.dataset_mismatch(legacy_ds, demo_yaml, sc_demo, seed=42), list)
    assert gs.dataset_mismatch(None, demo_yaml, sc_demo, seed=42) == []

    # Captions
    assert gs.dataset_provenance_caption(None) == ""
    cap_demo = gs.dataset_provenance_caption(ds)
    assert "tovertafel_demo (quick demo)" in cap_demo
    assert "100×3" in cap_demo and "seed 42" in cap_demo and "default knobs" in cap_demo

    sig_noisy = gs.current_run_signature(demo_yaml, sc_noisy, seed=7, participants=300, sessions=4)
    cap_noisy = gs.dataset_provenance_caption({"scenario_name": "tovertafel_demo", "provenance": sig_noisy})
    assert "300×4" in cap_noisy and "seed 7" in cap_noisy and "noise=2.0" in cap_noisy
    assert "default knobs" not in cap_noisy

    cap_real = gs.dataset_provenance_caption(real_ds)
    assert "Real recordings" in cap_real and "tovertafel_demo" in cap_real and "20 participants" in cap_real


def test_load_dataset_bundle_populates_provenance(tmp_path):
    gs = _import_gui_state()
    sc = Scenario.from_yaml(MACHINE_PATH).with_params(noise=1.5)
    out = tmp_path / "run"
    simulate(sc, participants=6, sessions=2, seed=11, jobs=1, out=out)

    bundle = gs.load_dataset_bundle(out / "features.parquet")
    assert bundle["provenance"] is not None
    assert bundle["provenance"]["seed"] == 11
    assert bundle["provenance"]["participants"] == 6
    assert bundle["provenance"]["sessions"] == 2
    assert math.isclose(bundle["provenance"]["params"]["noise"], 1.5)

    machine_yaml = MACHINE_PATH.read_text(encoding="utf-8")
    assert gs.dataset_mismatch(bundle, machine_yaml, sc, seed=11, participants=6, sessions=2) == []
    diffs = gs.dataset_mismatch(bundle, machine_yaml, Scenario.from_string(machine_yaml), seed=11, participants=6, sessions=2)
    assert "noise: 1.5 → 1.0" in diffs


def test_set_active_dataset_and_init_session_state(monkeypatch):
    gs = _import_gui_state()
    fake_state: dict = {}
    monkeypatch.setattr(gs.st, "session_state", fake_state)

    gs.init_session_state()
    assert "run_history" not in fake_state
    assert fake_state["preview_baseline"] is None

    bundle = {"scenario_name": "disk_ds", "df": pd.DataFrame()}
    gs.set_active_dataset(bundle)
    assert fake_state["dataset"] is bundle


def test_yaml_error_line_lookup():
    gs = _import_gui_state()
    demo_yaml = DEMO_PATH.read_text(encoding="utf-8")
    lines = demo_yaml.splitlines()

    # Nested mapping path
    ln_mean = gs.yaml_error_line(demo_yaml, "nodes.hand_speed.mean")
    assert ln_mean is not None and lines[ln_mean - 1].lstrip().startswith("mean:")

    # Bracketed list index into flow mapping
    ln_sd = gs.yaml_error_line(demo_yaml, "nodes.hand_speed.noise[0].sd")
    assert ln_sd is not None and "jitter" in lines[ln_sd - 1] and "sd:" in lines[ln_sd - 1]

    # Dotted numeric list index (pydantic style)
    ln_stage = gs.yaml_error_line(demo_yaml, "label.stages.1.max")
    assert ln_stage is not None and "moderate" in lines[ln_stage - 1]

    # Bracketed index directly on a non-node path
    sample = "noise:\n  hand_speed:\n    - type: jitter\n      sd: 0.1\n"
    assert gs.yaml_error_line(sample, "noise.hand_speed[0].sd") == 4

    # Missing paths, empty path, invalid YAML return None safely
    assert gs.yaml_error_line(demo_yaml, "nodes.nonexistent.mean") is None
    assert gs.yaml_error_line(demo_yaml, "nodes.hand_speed.noise[99].sd") is None
    assert gs.yaml_error_line(demo_yaml, "") is None
    assert gs.yaml_error_line(":::not: [valid: yaml", "nodes.hand_speed.mean") is None


def test_save_scenario_as_protects_shipped_and_other_user_files(tmp_path, monkeypatch):
    gs = _import_gui_state()
    demo_text = DEMO_PATH.read_text(encoding="utf-8")
    shipped_copy = tmp_path / "tovertafel_demo.yaml"
    shipped_copy.write_text(demo_text, encoding="utf-8")

    fake_state: dict = {
        "selected_scenario_path": str(shipped_copy),
        "validated_yaml": demo_text,
        "validated_source": str(shipped_copy),
    }
    monkeypatch.setattr(gs, "SCENARIOS_DIR", tmp_path)
    monkeypatch.setattr(gs.st, "session_state", fake_state)

    assert gs.is_shipped_scenario("tovertafel_demo")
    assert gs.is_shipped_scenario("tovertafel_demo.yaml")
    assert gs.is_shipped_scenario(shipped_copy)
    assert not gs.is_shipped_scenario("my_custom.yaml")

    # Even when a shipped scenario IS currently loaded, overwrite=False MUST refuse
    with pytest.raises(FileExistsError):
        gs.save_scenario_as("tovertafel_demo", overwrite=False)

    # Explicit overwrite=True is allowed for shipped scenario
    saved_shipped = gs.save_scenario_as("tovertafel_demo", overwrite=True)
    assert saved_shipped == shipped_copy

    # Saving to a brand new user file works with overwrite=False
    first_user = gs.save_scenario_as("user_one", overwrite=False)
    assert first_user == tmp_path / "user_one.yaml" and first_user.exists()

    # Re-saving over the currently loaded user file works with overwrite=False
    again_user = gs.save_scenario_as("user_one", overwrite=False)
    assert again_user == first_user

    # Create a second user file and switch back to user_one
    second_user = gs.save_scenario_as("user_two", overwrite=False)
    assert second_user == tmp_path / "user_two.yaml"
    fake_state["selected_scenario_path"] = str(first_user)

    # Targeting another existing user file NOT currently loaded requires overwrite=True
    with pytest.raises(FileExistsError):
        gs.save_scenario_as("user_two", overwrite=False)
    assert gs.save_scenario_as("user_two", overwrite=True) == second_user


def test_open_scenario_is_remembered_in_the_url_and_reopened(tmp_path, monkeypatch):
    """A browser reload starts a fresh session: it must reopen the scenario named in ``?scenario=…``."""
    gs = _import_gui_state()
    demo_text = DEMO_PATH.read_text(encoding="utf-8")
    (tmp_path / "tovertafel_demo.yaml").write_text(demo_text, encoding="utf-8")
    fake_state: dict = {
        "selected_scenario_path": str(tmp_path / "tovertafel_demo.yaml"),
        "validated_yaml": demo_text,
        "validated_source": str(tmp_path / "tovertafel_demo.yaml"),
    }
    fake_query: dict = {}
    monkeypatch.setattr(gs, "SCENARIOS_DIR", tmp_path)
    monkeypatch.setattr(gs.st, "session_state", fake_state)
    monkeypatch.setattr(gs.st, "query_params", fake_query)

    saved = gs.save_scenario_as("my_work", overwrite=False)
    assert fake_query["scenario"] == "my_work.yaml"

    # Reload the page: new session, same address
    fresh_state: dict = {}
    monkeypatch.setattr(gs.st, "session_state", fresh_state)
    gs.init_session_state()
    assert fresh_state["selected_scenario_path"] == str(saved)
    assert "name: my_work" in fresh_state["validated_yaml"]

    # An unknown name in the address falls back to the demo
    fake_query["scenario"] = "gone.yaml"
    fresh_state.clear()
    gs.init_session_state()
    assert fresh_state["selected_scenario_path"] == str(tmp_path / "tovertafel_demo.yaml")
