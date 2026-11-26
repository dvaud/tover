import numpy as np
import pytest
from conftest import errors, issue_text, make_dict

from sdg.expr import ExprError, compile_expr

CATS = {"mode": ["a", "b", "c"]}


def ev(src, env=None, categories=None):
    return compile_expr(src, None, categories)(env or {})


def test_arithmetic_and_broadcasting():
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([[1.0], [2.0]])
    assert np.allclose(ev("x * 2 + 1", {"x": x}), [3, 5, 7])
    assert np.allclose(ev("x ** 2 - x / 2 + 7 % 4", {"x": x}), x**2 - x / 2 + 3)
    assert np.allclose(ev("-x + +x", {"x": x}), 0)
    assert ev("x + y", {"x": x, "y": y}).shape == (2, 3)
    assert ev("2 + 3 * 4") == 14


def test_constant_detection():
    assert compile_expr(3).constant == 3.0
    assert compile_expr("-2.5").constant == -2.5
    assert compile_expr("x + 1").constant is None
    assert compile_expr("x + 1").names == {"x"}


def test_categorical_comparison_uses_codes():
    mode = np.array([0, 1, 2, 1], dtype=np.int8)
    assert list(ev("mode == 'b'", {"mode": mode}, CATS)) == [False, True, False, True]
    assert list(ev("'c' == mode", {"mode": mode}, CATS)) == [False, False, True, False]
    assert list(ev("mode != 'a'", {"mode": mode}, CATS)) == [False, True, True, True]


def test_chained_comparison():
    x = np.array([0.0, 2.0, 5.0])
    assert list(ev("1 < x < 4", {"x": x})) == [False, True, False]


def test_bool_ops_on_arrays():
    x = np.array([0.0, 2.0, 5.0])
    assert list(ev("(x > 1) and (x < 4)", {"x": x})) == [False, True, False]
    assert list(ev("(x < 1) or (x > 4)", {"x": x})) == [True, False, True]
    assert list(ev("not (x > 1)", {"x": x})) == [True, False, False]
    assert list(ev("(x > 0) and (x < 9) and not (x > 3)", {"x": x})) == [False, True, False]


def test_booleans_act_as_numbers():
    x = np.array([0.0, 2.0, 5.0])
    assert np.allclose(ev("(x > 1) + (x > 3)", {"x": x}), [0, 1, 2])
    assert np.allclose(ev("(x > 1) * 10", {"x": x}), [0, 10, 10])
    mode = np.array([0, 1, 1])
    assert np.allclose(ev("(mode == 'b') + 1", {"mode": mode}, CATS), [1, 2, 2])
    assert np.allclose(ev("2 * (1 < 2)"), 2)


def test_functions():
    x = np.array([-2.0, 0.0, 2.0])
    assert np.allclose(ev("abs(x)", {"x": x}), [2, 0, 2])
    assert np.allclose(ev("exp(0) + log(1) + log1p(0) + sqrt(4)", {}), 3)
    assert np.allclose(ev("sigmoid(x)", {"x": x}), 1 / (1 + np.exp(-x)))
    assert np.allclose(ev("sigmoid(x > 0)", {"x": x}), [0.5, 0.5, 1 / (1 + np.exp(-1))])
    assert np.allclose(ev("where(x > 0, 1, -1)", {"x": x}), [-1, -1, 1])
    assert np.allclose(ev("where(x > 0, x, 0) + where(x < 0, 1, 0)", {"x": x}), [1, 0, 2])
    assert np.allclose(ev("clip(x, -1, 1)", {"x": x}), [-1, 0, 1])
    assert np.allclose(ev("minimum(x, 0) + maximum(x, 0)", {"x": x}), x)


def test_isin():
    mode = np.array([0, 1, 2, 1])
    assert list(ev("isin(mode, 'a', 'c')", {"mode": mode}, CATS)) == [True, False, True, False]
    assert list(ev("where(isin(mode, 'b'), 1, 0)", {"mode": mode}, CATS)) == [0, 1, 0, 1]


@pytest.mark.parametrize(
    "src",
    [
        "__import__('os')",
        "x.y",
        "x[0]",
        "(lambda: 1)()",
        "lambda: 1",
        "[a for a in x]",
        "{a: 1 for a in x}",
        "foo(x)",
        "exp(x=1)",
        "exp(*x)",
        "x if x else 1",
        "x // 2",
        "x & 1",
        "'abc'",
        "x in x",
        "x is x",
        "exp",
        "exp(",
        "where(x, 1)",
        "isin(x, 'a')",
        "isin(mode)",
        "isin(mode, 'zzz')",
        "mode == 'zzz'",
        "x == 'a'",
        "None",
    ],
)
def test_rejected_expressions(src):
    with pytest.raises(ExprError):
        compile_expr(src, None, CATS)


def test_unknown_name_with_known_set():
    with pytest.raises(ExprError, match="unknown name 'zz'"):
        compile_expr("x + zz", {"x"})


def test_scenario_unknown_name_has_yaml_path():
    d = make_dict(nodes={"sig": {"scope": "frame", "type": "formula", "observed": True, "expr": "sev + sevv"}})
    err = errors(d)
    paths = [p for p, _ in err.issues]
    assert "nodes.sig.expr" in paths
    assert "sevv" in issue_text(err)
    assert "did you mean 'sev'" in issue_text(err)


def _markov(**over):
    n = {
        "scope": "frame", "type": "markov", "states": ["moving", "pause"],
        "initial": {"moving": 1},
        "dwell_s": {"moving": {"dist": "constant", "value": 1}, "pause": {"dist": "constant", "value": 1}},
        "next": {"moving": {"pause": 1}, "pause": {"moving": 1}},
    }
    n.update(over)
    return n


def test_scenario_unknown_state_in_next_lists_valid_states():
    d = make_dict(nodes={"hesitation": _markov(next={"moving": {"nope": 1}, "pause": {"moving": 1}})})
    err = errors(d)
    assert any(p == "nodes.hesitation.next.moving.nope" and "moving, pause" in m for p, m in err.issues)


def test_scenario_unknown_state_in_comparison_lists_valid_states():
    d = make_dict(nodes={
        "hesitation": _markov(),
        "sig": {"scope": "frame", "type": "formula", "observed": True, "expr": "where(hesitation == 'zzz', 1, 0)"},
    })
    err = errors(d)
    assert any(p == "nodes.sig.expr" and "zzz" in m and "moving, pause" in m for p, m in err.issues)


def test_scenario_unknown_state_in_markov_expression_path():
    d = make_dict(nodes={
        "hesitation": _markov(),
        "other": _markov(next={"moving": {"pause": "1 + (hesitation == 'bad')"}, "pause": {"moving": 1}}),
    })
    err = errors(d)
    assert any(p == "nodes.other.next.moving.pause" and "moving, pause" in m for p, m in err.issues)
