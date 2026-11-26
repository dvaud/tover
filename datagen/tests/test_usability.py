"""New user-facing commands: explain, new, schema, validate --json, train, export -> features (real-data path)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from conftest import SCENARIOS, make_dict, run1
from typer.testing import CliRunner

from sdg import Scenario, simulate_session
from sdg.cli import app
from sdg.realdata import RealDataError, export_example, features_from_recordings

cli = CliRunner()
DEMO = SCENARIOS / "tovertafel_demo.yaml"


def test_explain_is_plain_english():
    r = cli.invoke(app, ["explain", str(DEMO)])
    assert r.exit_code == 0, r.output
    assert "Hidden factors:" in r.output and "Measurements:" in r.output
    assert "scales all measurement noise" in r.output  # param description from the YAML comment


def test_new_writes_a_valid_commented_scenario(tmp_path):
    path = tmp_path / "mine.yaml"
    r = cli.invoke(app, ["new", str(path)])
    assert r.exit_code == 0, r.output
    sc = Scenario.from_yaml(path)
    assert sc.name == "mine" and sc.compiled.label_node == "impairment"
    assert cli.invoke(app, ["new", str(path)]).exit_code == 1  # no silent overwrite


def test_schema_and_validate_json(tmp_path):
    r = cli.invoke(app, ["schema"])
    assert r.exit_code == 0 and "properties" in json.loads(r.output)
    ok = json.loads(cli.invoke(app, ["validate", str(DEMO), "--json"]).output)
    assert ok["valid"] and ok["target"] == "severity_now" and ok["measurements"]
    bad = tmp_path / "bad.yaml"
    bad.write_text(DEMO.read_text().replace("brief_pause: \"0.8\"", "brief_paws: \"0.8\""))
    r = cli.invoke(app, ["validate", str(bad), "--json"])
    out = json.loads(r.output)
    assert r.exit_code == 1 and not out["valid"]
    assert any("brief_paws" in i["path"] for i in out["issues"])


def test_train_command_on_run_folder(tmp_path):
    out = tmp_path / "run"
    assert cli.invoke(app, ["run", str(SCENARIOS / "machine_wear.yaml"), "--out", str(out),
                            "--participants", "30", "--sessions", "2", "--jobs", "1"]).exit_code == 0
    r = cli.invoke(app, ["train", str(out), "--no-plot"])
    assert r.exit_code == 0, r.output
    assert "predicts the target" in r.output and "ridge" in r.output
    assert json.loads((out / "metrics.json").read_text())["headline"].startswith("The main model")


def test_export_then_features_reproduces_simulated_features(tmp_path):
    sc = Scenario.from_yaml(DEMO)
    table = export_example(sc, tmp_path, participants=2, sessions=1, seed=3)
    df = features_from_recordings(sc, table, out=tmp_path / "f")
    assert (tmp_path / "f" / "features.parquet").exists() and (tmp_path / "f" / "scenario.resolved.yaml").exists()
    for p in range(2):
        want = simulate_session(sc, seed=3, participant=p, session=0).features
        got = df.iloc[p]
        for k, v in want.items():
            if np.isnan(v):
                assert np.isnan(got[k]), k
            else:
                assert got[k] == pytest.approx(v, rel=2e-3, abs=1e-6), k


def test_real_data_problems_are_listed_clearly(tmp_path):
    sc = Scenario.from_yaml(DEMO)
    table = export_example(sc, tmp_path, participants=1, sessions=1)
    frames = tmp_path / "sessions" / "P001_s0_frames.csv"
    f = pd.read_csv(frames)
    f.loc[0, "hesitation"] = "paused"
    f.drop(columns=["engagement"]).to_csv(frames, index=False)
    with pytest.raises(RealDataError) as e:
        features_from_recordings(sc, table)
    assert "engagement" in str(e.value)
    f.to_csv(frames, index=False)
    with pytest.raises(RealDataError) as e:
        features_from_recordings(sc, table)
    assert "unknown state(s) paused" in str(e.value)


def test_features_without_label_cannot_train(tmp_path):
    sc = Scenario.from_yaml(DEMO)
    table = export_example(sc, tmp_path, participants=2, sessions=1)
    pd.read_csv(table).drop(columns=["label"]).to_csv(table, index=False)
    r = cli.invoke(app, ["features", str(table), "--scenario", str(DEMO), "--out", str(tmp_path / "f")])
    assert r.exit_code == 0 and "add a 'label' column" in r.output
    r = cli.invoke(app, ["train", str(tmp_path / "f"), "--no-plot"])
    assert r.exit_code == 1 and "no target values" in r.output


def test_chained_when_on_gated_field_stays_missing():
    d = make_dict(nodes={"ev": {
        "scope": "event", "type": "event", "observed": True, "rate_per_min": 30,
        "fields": {
            "go": {"dist": "bernoulli", "p": 0.5},
            "mid": {"dist": "bernoulli", "p": 1.0, "when": "go"},
            "final": {"dist": "normal", "mean": 1, "sd": 0.1, "when": "mid"},
        },
    }})
    ev = run1(d).clean_events["ev"]
    assert np.array_equal(np.isnan(ev.fields["final"]), ev.fields["go"] == 0)


def test_cli_rejects_negative_seed(tmp_path):
    r = cli.invoke(app, ["run", str(DEMO), "--out", str(tmp_path / "o"), "--seed", "-1"])
    assert r.exit_code != 0 and "Traceback" not in r.output


def test_unused_hidden_node_warns_but_validates():
    d = make_dict(nodes={"grip": {"scope": "frame", "type": "smooth", "mean": "sev", "reversion_s": 1, "sd": 0.1}})
    cs = Scenario.from_dict(d).compiled  # still valid
    assert any("nodes.grip" == p and "observed: true" in m for p, m in cs.warnings)
    for name in ("tovertafel_demo.yaml", "machine_wear.yaml"):
        assert Scenario.from_yaml(SCENARIOS / name).compiled.warnings == []


def test_warning_shown_by_validate(tmp_path):
    bad = tmp_path / "s.yaml"
    d = make_dict(nodes={"grip": {"scope": "frame", "type": "smooth", "mean": "sev", "reversion_s": 1, "sd": 0.1}})
    import yaml

    bad.write_text(yaml.safe_dump(d))
    r = cli.invoke(app, ["validate", str(bad)])
    assert r.exit_code == 0 and "observed: true" in r.output
    out = json.loads(cli.invoke(app, ["validate", str(bad), "--json"]).output)
    assert out["valid"] and out["warnings"]


def test_tiny_dataset_headline_and_empty_stage_rows():
    from sdg.ml import format_report, train_evaluate

    sc = Scenario.from_yaml(DEMO)
    rows = [simulate_session(sc, seed=1, participant=p, session=0) for p in range(6)]
    df = pd.DataFrame([{"participant_id": r.participant_id, "session_index": 0, "days": 0.0,
                        "duration_min": r.duration_min, "label": 0.2 + 0.02 * i, "stage": "mild", **r.features}
                       for i, r in enumerate(rows)])
    text = format_report(train_evaluate(df, sc.compiled.stages))
    assert text.startswith("Too little data to judge")
    assert "(no sessions in this stage)" in text


def test_real_data_errors_show_path_relative_to_sessions_table(tmp_path):
    sc = Scenario.from_yaml(DEMO)
    table = export_example(sc, tmp_path, participants=1, sessions=1)
    ev = tmp_path / "sessions" / "P001_s0_events_stimulus.csv"
    pd.read_csv(ev).drop(columns=["rt_ms"]).to_csv(ev, index=False)
    with pytest.raises(RealDataError) as e:
        features_from_recordings(sc, table)
    assert "sessions/P001_s0_events_stimulus.csv: missing column(s) rt_ms" in str(e.value)


def test_run_prints_next_step(tmp_path):
    r = cli.invoke(app, ["run", str(SCENARIOS / "machine_wear.yaml"), "--out", str(tmp_path / "o"),
                         "--participants", "3", "--sessions", "1", "--jobs", "1"])
    assert r.exit_code == 0 and f"Next: sdg train {tmp_path / 'o'}" in r.output
