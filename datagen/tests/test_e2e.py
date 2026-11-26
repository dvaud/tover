import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import ROOT, SCENARIOS
from typer.testing import CliRunner

from sdg import Scenario, simulate
from sdg.cli import app

NAMES = ["machine_wear", "tovertafel_demo"]
MINUTES = {"machine_wear": 20, "tovertafel_demo": 3}
cli = CliRunner()


def short_dict(name):
    raw = yaml.safe_load((SCENARIOS / f"{name}.yaml").read_text())
    raw["population"]["session_minutes"] = {"dist": "constant", "value": MINUTES[name]}
    return raw


@pytest.fixture(scope="module", params=NAMES)
def sim(request, tmp_path_factory):
    name = request.param
    sc = Scenario.from_dict(short_dict(name))
    out = tmp_path_factory.mktemp(name)
    df = simulate(sc, participants=5, sessions=2, seed=3, jobs=1, out=out)
    return name, sc, df, out


def short_yaml(name, tmp_path):
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump(short_dict(name), sort_keys=False))
    return p


def test_scenarios_run_end_to_end(sim):
    name, sc, df, out = sim
    cs = sc.compiled
    assert len(df) == 10
    feats = cs.feature_names()
    assert list(df.columns[-len(feats):]) == feats
    all_nan = [c for c in feats if df[c].isna().all()]
    assert not all_nan, all_nan
    assert df["label"].between(0, 1).all()
    assert set(df["stage"].astype(str)) <= {s for s, _ in cs.stages}
    assert np.isfinite(df["duration_min"]).all()
    assert json.loads((out / "manifest.json").read_text())["rows"] == 10


def test_train_evaluate_runs(sim):
    pytest.importorskip("sklearn")
    from sdg.ml import feature_columns, format_report, train_evaluate

    name, sc, df, _ = sim
    cols = feature_columns(df)
    assert cols and not any(c.startswith("truth__") for c in cols)
    assert "label" not in cols
    for level in ("session", "participant"):
        res = train_evaluate(df, sc.compiled.stages, level=level, n_splits=3)
        assert res["n_features"] > 0
        assert set(res["metrics"]) == {"linear", "ridge", "baseline_mean"}
        assert len(res["predictions"]) == (10 if level == "session" else 5)
        assert "ridge" in format_report(res)


@pytest.mark.parametrize("name", NAMES)
def test_cli_validate_and_graph(name):
    path = str(SCENARIOS / f"{name}.yaml")
    r = cli.invoke(app, ["validate", path])
    assert r.exit_code == 0, r.output
    assert "is valid" in r.output
    r = cli.invoke(app, ["graph", path])
    assert r.exit_code == 0 and r.output.startswith("flowchart TD")
    r = cli.invoke(app, ["graph", path, "--format", "dot"])
    assert r.exit_code == 0 and r.output.startswith("digraph")


def test_cli_validate_errors(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\n")
    assert cli.invoke(app, ["validate", str(bad)]).exit_code == 1
    assert cli.invoke(app, ["validate", str(tmp_path / "missing.yaml")]).exit_code == 1


@pytest.mark.parametrize("name", NAMES)
def test_cli_run_and_bench(name, tmp_path):
    path = short_yaml(name, tmp_path)
    out = tmp_path / "out"
    r = cli.invoke(app, ["run", str(path), "--out", str(out), "--participants", "3", "--sessions", "2",
                         "--jobs", "1", "--save-raw", "1", "--seed", "5"])
    assert r.exit_code == 0, r.output
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["scenario"] == name and manifest["rows"] == 6 and manifest["save_raw"] == 1
    assert manifest["seed"] == 5
    assert (out / "features.parquet").exists() and (out / "participants.parquet").exists()
    raw = sorted(p.name for p in (out / "raw").iterdir())
    assert "p0000_s00_frames.parquet" in raw
    assert any("_events_" in n for n in raw)
    assert not any(n.startswith("p0000_s01") for n in raw)
    frames = pd.read_parquet(out / "raw" / "p0000_s00_frames.parquet")
    assert any(c.startswith("clean__") for c in frames.columns)
    assert len(pd.read_parquet(out / "features.parquet")) == 6

    r = cli.invoke(app, ["bench", str(path), "--sessions", "2", "--jobs", "1"])
    assert r.exit_code == 0, r.output
    assert "frames/s" in r.output or "M frames/s" in r.output


def test_cli_param_override(tmp_path):
    path = short_yaml("machine_wear", tmp_path)
    r = cli.invoke(app, ["run", str(path), "-o", str(tmp_path / "o"), "--participants", "2", "--sessions", "1",
                         "--jobs", "1", "-p", "effect=0", "-p", "noise=2"])
    assert r.exit_code == 0, r.output
    params = json.loads((tmp_path / "o" / "manifest.json").read_text())["params"]
    assert params["effect"] == 0 and params["noise"] == 2
    r = cli.invoke(app, ["run", str(path), "-o", str(tmp_path / "o2"), "-p", "bogus=1"])
    assert r.exit_code == 1


def test_example_train_regression(sim, tmp_path):
    script = ROOT / "examples" / "train_regression.py"
    if not script.exists():
        pytest.skip("examples/train_regression.py not present")
    pytest.importorskip("sklearn")
    name, sc, df, out = sim
    yml = short_yaml(name, tmp_path)
    env = {**os.environ, "PYTHONPATH": str(ROOT), "MPLBACKEND": "Agg"}
    r = subprocess.run(
        [sys.executable, str(script), "--features", str(out / "features.parquet"), "--scenario", str(yml)],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=180,
    )
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
