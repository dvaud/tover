import numpy as np
import pytest
from conftest import errors, issue_text, make_dict, run1

STATES = ["a", "b", "c"]
SCALES = {"a": 1.0, "b": 2.0, "c": 3.0}  # gamma(shape=4) -> mean dwell 4, 8, 12 s
SHAPE = 4
W = {"a": {"b": 1.0, "c": 2.0}, "b": {"a": 1.0, "c": 1.0}, "c": {"a": 3.0, "b": 1.0}}


def markov_node(dwell=None, nxt=None):
    return {
        "scope": "frame", "type": "markov", "states": STATES, "initial": {"a": 1, "b": 1, "c": 1},
        "dwell_s": dwell or {s: {"dist": "gamma", "shape": SHAPE, "scale": SCALES[s]} for s in STATES},
        "next": nxt or {s: dict(W[s]) for s in STATES},
    }


def runs(codes):
    change = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    starts = np.concatenate(([0], change))
    return codes[starts], np.diff(np.concatenate((starts, [len(codes)])))


@pytest.fixture(scope="module")
def long_run():
    d = make_dict(nodes={"m": markov_node()}, minutes=1000, hz=10)
    return run1(d, seed=3).clean_frames["m"]


def embedded_matrix():
    P = np.zeros((3, 3))
    for i, s in enumerate(STATES):
        for t, w in W[s].items():
            P[i, STATES.index(t)] = w
    return P / P.sum(axis=1, keepdims=True)


def test_occupancy_matches_theory(long_run):
    P = embedded_matrix()
    vals, vecs = np.linalg.eig(P.T)
    w = np.real(vecs[:, np.argmin(abs(vals - 1))])
    w = w / w.sum()
    mean_dwell = np.array([SHAPE * SCALES[s] for s in STATES])
    expected = w * mean_dwell / (w * mean_dwell).sum()
    emp = np.bincount(long_run, minlength=3) / len(long_run)
    assert np.allclose(emp, expected, atol=0.03), (emp, expected)


def test_no_self_transitions_and_transition_matrix(long_run):
    vals, _ = runs(long_run)
    assert np.all(vals[1:] != vals[:-1])
    counts = np.zeros((3, 3))
    for a, b in zip(vals[:-1], vals[1:], strict=True):
        counts[a, b] += 1
    assert np.all(np.diag(counts) == 0)
    emp = counts / counts.sum(axis=1, keepdims=True)
    assert np.allclose(emp, embedded_matrix(), atol=0.05)


def test_mean_dwell_matches(long_run):
    vals, lens = runs(long_run)
    for i, s in enumerate(STATES):
        # the last (cut) run is excluded implicitly: it is one of thousands
        assert lens[vals == i].mean() / 10 == pytest.approx(SHAPE * SCALES[s], rel=0.08)


def test_array_length_and_dtype():
    res = run1(make_dict(nodes={"m": markov_node()}, minutes=2, hz=10))
    m = res.clean_frames["m"]
    assert len(m) == res.n_frames == 1200
    assert m.dtype == np.int8
    assert set(np.unique(m)) <= {0, 1, 2}


def test_last_visit_is_cut_at_session_end():
    huge = {s: {"dist": "constant", "value": 1e9} for s in STATES}
    res = run1(make_dict(nodes={"m": markov_node(dwell=huge)}, minutes=2, hz=10))
    m = res.clean_frames["m"]
    assert len(m) == res.n_frames == 1200
    assert len(np.unique(m)) == 1


def test_constant_dwell_gives_exact_run_lengths():
    dw = {s: {"dist": "constant", "value": 5} for s in STATES}
    m = run1(make_dict(nodes={"m": markov_node(dwell=dw)}, minutes=2, hz=10)).clean_frames["m"]
    _, lens = runs(m)
    assert np.all(lens[:-1] == 50)
    assert 0 < lens[-1] <= 50
    assert len(m) == 1200


def test_self_transition_rejected_by_validation():
    nxt = {"a": {"a": 1, "b": 1}, "b": {"a": 1}, "c": {"a": 1}}
    assert "self transitions" in issue_text(errors(make_dict(nodes={"m": markov_node(nxt=nxt)})))


def test_initial_state_follows_initial_weights():
    node = markov_node()
    node["initial"] = {"b": 1}
    firsts = {int(run1(make_dict(nodes={"m": node}, minutes=1), seed=s).clean_frames["m"][0]) for s in range(5)}
    assert firsts == {1}
