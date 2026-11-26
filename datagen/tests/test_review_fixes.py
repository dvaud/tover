"""Regression tests for issues found in review: CLI bounds, clip validation, invalid smooth params, ML guards."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import SCENARIOS, errors, issue_text, make_dict, run1
from typer.testing import CliRunner

from sdg import dists
from sdg.cli import app
from sdg.ml import train_evaluate

cli = CliRunner()


@pytest.mark.parametrize("flag", ["--participants", "--sessions"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_cli_rejects_non_positive_population(flag, value, tmp_path):
    r = cli.invoke(app, ["run", str(SCENARIOS / "machine_wear.yaml"), "--out", str(tmp_path / "o"), flag, value])
    assert r.exit_code != 0
    assert not (tmp_path / "o").exists()  # nothing was simulated
    assert "Traceback" not in r.output


def test_event_field_clip_min_above_max_rejected():
    d = make_dict(nodes={"ev": {
        "scope": "event", "type": "event", "observed": True, "rate_per_min": 5,
        "fields": {"x": {"dist": "normal", "mean": 0, "sd": 1, "clip": [2, 1]}},
    }})
    assert "nodes.ev.fields.x.clip" in issue_text(errors(d))


def test_smooth_nan_params_are_guarded_and_counted():
    d = make_dict(params={"bad": float("nan")}, nodes={
        "sig": {"scope": "frame", "type": "smooth", "observed": True, "mean": "sev", "reversion_s": "bad", "sd": "bad"},
    })
    dists.WARNINGS.clear()
    res = run1(d)
    assert np.isfinite(res.clean_frames["sig"]).all()
    assert any("reversion_s" in k for k in dists.WARNINGS) and any("smooth.sd" in k for k in dists.WARNINGS)


def test_when_gated_field_does_not_warn_on_inactive_rows():
    # `b` depends on `a`, which is NaN wherever `a` was not drawn; b's sampler must never see those rows
    d = make_dict(nodes={"ev": {
        "scope": "event", "type": "event", "observed": True, "rate_per_min": 30,
        "fields": {
            "go": {"dist": "bernoulli", "p": 0.5},
            "a": {"dist": "normal", "mean": 1, "sd": 0.1, "when": "go"},
            "b": {"dist": "normal", "mean": "a", "sd": "a", "when": "go"},
        },
    }})
    dists.WARNINGS.clear()
    res = run1(d)
    ev = res.clean_events["ev"]
    assert len(ev) > 5
    assert np.array_equal(np.isnan(ev.fields["b"]), ev.fields["go"] == 0)
    assert not dists.WARNINGS


def test_train_evaluate_without_usable_features_raises_clearly():
    df = pd.DataFrame({
        "participant_id": [0, 0, 1, 1, 2, 2], "session_index": [0, 1] * 3, "days": 0.0, "duration_min": 1.0,
        "label": [0.1, 0.2, 0.5, 0.6, 0.8, 0.9], "stage": "x", "f__const": 1.0, "f__empty": np.nan,
    })
    with pytest.raises(ValueError, match="no usable feature columns"):
        train_evaluate(df, [("lo", 0.5), ("hi", 1.0)])


def test_shared_only_allowed_on_dropout():
    d = make_dict(
        sensor_dropouts={"x": {"starts_per_min": 1, "duration_s": {"dist": "constant", "value": 1}}},
        nodes={"sig": {"scope": "frame", "type": "smooth", "observed": True, "mean": "sev", "reversion_s": 1,
                       "sd": 0.1, "noise": [{"type": "jitter", "sd": 0.1, "shared": "x"}]}},
    )
    assert "nodes.sig.noise[0].shared" in issue_text(errors(d))


def test_event_field_named_events_rejected():
    d = make_dict(nodes={"ev": {"scope": "event", "type": "event", "observed": True, "rate_per_min": 5,
                                "fields": {"events": {"dist": "normal", "mean": 0, "sd": 1}}}})
    assert "reserved" in issue_text(errors(d))


def test_unobserved_event_node_rejected():
    d = make_dict(nodes={"ev": {"scope": "event", "type": "event", "rate_per_min": 5}})
    assert "nodes.ev.observed" in issue_text(errors(d))


def test_rerun_into_same_out_dir_drops_stale_raw_files(tmp_path):
    from conftest import scenario

    from sdg import simulate

    sc = scenario(make_dict())
    simulate(sc, participants=3, sessions=2, seed=1, jobs=1, out=tmp_path, save_raw=4)
    assert len(list((tmp_path / "raw").glob("*_frames.parquet"))) == 4
    simulate(sc, participants=3, sessions=2, seed=1, jobs=1, out=tmp_path, save_raw=1)
    assert len(list((tmp_path / "raw").glob("*_frames.parquet"))) == 1
    simulate(sc, participants=3, sessions=2, seed=1, jobs=1, out=tmp_path, save_raw=0)
    assert not (tmp_path / "raw").exists()


def test_cli_unwritable_out_is_a_clean_error(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    r = cli.invoke(app, ["run", str(SCENARIOS / "machine_wear.yaml"), "--out", str(blocker / "sub"),
                         "--participants", "2", "--sessions", "1", "--jobs", "1"])
    assert r.exit_code == 1
    assert "could not write outputs" in r.output


@pytest.mark.parametrize("name", ["participant_id", "label", "stage", "days"])
def test_node_name_may_not_shadow_metadata_column(name):
    d = make_dict(nodes={name: {"scope": "participant", "type": "random", "dist": {"dist": "constant", "value": 1}}})
    assert f"nodes.{name}" in issue_text(errors(d))
