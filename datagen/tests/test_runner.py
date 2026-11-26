import numpy as np
import pandas as pd
import pytest
from conftest import rich_dict, scenario

from sdg import simulate, simulate_session
from sdg.runner import resolve_jobs


@pytest.fixture(scope="module")
def sc():
    return scenario(rich_dict(minutes=1, hz=5))


def test_same_seed_byte_identical_across_jobs(sc, tmp_path):
    a, b = tmp_path / "j1", tmp_path / "j4"
    simulate(sc, participants=6, sessions=2, seed=7, jobs=1, out=a)
    simulate(sc, participants=6, sessions=2, seed=7, jobs=4, out=b)
    assert (a / "features.parquet").read_bytes() == (b / "features.parquet").read_bytes()
    assert (a / "participants.parquet").read_bytes() == (b / "participants.parquet").read_bytes()


def test_different_seed_different_output(sc):
    a = simulate(sc, 4, 2, seed=1, jobs=1)
    b = simulate(sc, 4, 2, seed=2, jobs=1)
    assert a.shape == b.shape
    assert not a.equals(b)
    assert not np.allclose(a["label"], b["label"])
    c = simulate(sc, 4, 2, seed=1, jobs=1)
    pd.testing.assert_frame_equal(a, c)


def test_output_shape_and_files(sc, tmp_path):
    df = simulate(sc, 3, 2, seed=1, jobs=1, out=tmp_path, save_raw=2)
    assert len(df) == 6
    assert list(df["participant_id"]) == [0, 0, 1, 1, 2, 2]
    assert list(df["session_index"]) == [0, 1] * 3
    for f in ("features.parquet", "participants.parquet", "manifest.json", "scenario.resolved.yaml"):
        assert (tmp_path / f).exists()
    assert (tmp_path / "raw" / "p0000_s00_frames.parquet").exists()
    assert (tmp_path / "raw" / "p0000_s01_frames.parquet").exists()
    assert not (tmp_path / "raw" / "p0001_s00_frames.parquet").exists()
    back = pd.read_parquet(tmp_path / "features.parquet")
    assert list(back.columns) == list(df.columns)
    assert [c for c in back.columns if c.startswith("truth__")] == ["truth__sev"]


def test_simulate_session_reproduces_row(sc):
    df = simulate(sc, 4, 2, seed=11, jobs=1)
    for p, s in [(0, 0), (2, 1), (3, 0)]:
        res = simulate_session(sc, seed=11, participant=p, session=s)
        row = df[(df.participant_id == p) & (df.session_index == s)].iloc[0]
        assert res.label == row["label"]
        assert res.stage == row["stage"]
        assert res.duration_min == row["duration_min"]
        for name, v in res.features.items():
            if np.isnan(v):
                assert np.isnan(row[name]), name
            else:
                assert row[name] == pytest.approx(v), name
        assert res.truth["sev"] == row["truth__sev"]


def test_participant_traits_shared_across_sessions(sc):
    a = simulate_session(sc, seed=3, participant=1, session=0)
    b = simulate_session(sc, seed=3, participant=1, session=1)
    assert a.participant_values == b.participant_values
    assert not np.array_equal(a.clean_frames["sig"], b.clean_frames["sig"])


def test_resolve_jobs():
    assert resolve_jobs(0) == 1
    assert resolve_jobs(3) == 3
    assert resolve_jobs(-1) >= 1


def test_progress_callback(sc):
    calls = []
    simulate(sc, 4, 1, jobs=1, progress=lambda d, t: calls.append((d, t)))
    assert calls[0] == (0, 4) and calls[-1] == (4, 4)
