import pytest
from conftest import SCENARIOS, build, errors, issue_text, make_dict, scenario

from sdg import Scenario, ScenarioError
from sdg.graph import find_cycle, to_dot, to_mermaid, toposort


def fnode(expr, scope="frame", **kw):
    return {"scope": scope, "type": "formula", "expr": expr, **kw}


@pytest.mark.parametrize("name", ["machine_wear", "tovertafel_demo"])
def test_shipped_scenarios_validate(name):
    cs = Scenario.from_yaml(SCENARIOS / f"{name}.yaml").validate()
    assert cs.channels and cs.feature_names()
    assert cs.summary().startswith(f"Scenario '{name}' is valid")


def test_minimal_scenario_is_valid():
    cs = build(make_dict())
    assert cs.channels == ["sig"]
    assert cs.label_node == "sev"


# ---- cycles ---------------------------------------------------------------------------------------------------
def test_cycle_message_names_cycle():
    err = errors(make_dict(nodes={"a": fnode("b + 1"), "b": fnode("a + 1")}))
    assert "a -> b -> a" in issue_text(err)


def test_longer_cycle_and_self_reference():
    err = errors(make_dict(nodes={"a": fnode("c"), "b": fnode("a"), "c": fnode("b")}))
    assert "a -> c -> b -> a" in issue_text(err) or "->" in issue_text(err)
    err = errors(make_dict(nodes={"a": fnode("a + 1")}))
    assert "references itself" in issue_text(err)


def test_find_cycle_helpers():
    assert find_cycle(["a", "b"], {"a": {"b"}, "b": set()}) is None
    cyc = find_cycle(["a", "b"], {"a": {"b"}, "b": {"a"}})
    assert cyc[0] == cyc[-1] and set(cyc) == {"a", "b"}
    with pytest.raises(ValueError, match="cycle"):
        toposort(["a", "b"], {"a": {"b"}, "b": {"a"}})


# ---- scopes ---------------------------------------------------------------------------------------------------
def test_participant_cannot_reference_session_node():
    err = errors(make_dict(nodes={
        "s1": {"scope": "session", "type": "random", "dist": {"dist": "constant", "value": 1}},
        "p2": fnode("s1 + 1", scope="participant"),
    }))
    assert any(p == "nodes.p2.expr" and "s1" in m and "participant" in m for p, m in err.issues)


def test_participant_cannot_reference_frame_node_or_builtin():
    err = errors(make_dict(nodes={"p2": fnode("sig + t", scope="participant")}))
    txt = issue_text(err)
    assert "sig" in txt and "builtin 't'" in txt


def test_session_cannot_reference_frame_node():
    err = errors(make_dict(nodes={"s2": fnode("sig", scope="session")}))
    assert "can only reference" in issue_text(err)


def test_frame_node_cannot_reference_event_node():
    ev = {"scope": "event", "type": "event", "observed": True, "rate_per_min": 5}
    err = errors(make_dict(nodes={"ev": ev, "f": fnode("ev + 1")}))
    assert "cannot reference events" in issue_text(err)


def test_event_cannot_reference_other_event():
    ev = {"scope": "event", "type": "event", "observed": True, "rate_per_min": 5}
    ev2 = {"scope": "event", "type": "event", "observed": True, "rate_per_min": 5,
           "fields": {"x": {"dist": "constant", "value": "ev"}}}
    err = errors(make_dict(nodes={"ev": ev, "ev2": ev2}))
    assert "cannot reference other events" in issue_text(err)


def test_valid_coarser_references_allowed():
    cs = build(make_dict(nodes={
        "s1": fnode("sev * 2 + days + session_index", scope="session"),
        "f": fnode("s1 + t_min + sev"),
    }))
    assert ("s1", "f") in cs.edges and ("sev", "s1") in cs.edges


# ---- order ----------------------------------------------------------------------------------------------------
def test_topological_order_respects_parents():
    cs = build(make_dict(nodes={
        "c": fnode("b * 2"),
        "b": fnode("a + 1"),
        "a": {"scope": "frame", "type": "random", "dist": {"dist": "normal", "mean": "sev", "sd": 1}},
    }))
    pos = {n: i for i, n in enumerate(cs.topo)}
    assert cs.edges
    for parent, child in cs.edges:
        assert pos[parent] < pos[child]
    assert pos["a"] < pos["b"] < pos["c"]
    assert cs.order["frame"].index("a") < cs.order["frame"].index("c")
    assert set(cs.topo) == set(cs.nodes)


# ---- names ----------------------------------------------------------------------------------------------------
def test_name_collisions():
    err = errors(make_dict(nodes={"t": fnode("1")}))
    assert "collides with builtin" in issue_text(err)
    err = errors(make_dict(params={"gain": 1.0}, nodes={"gain": fnode("1")}))
    assert "collides with param" in issue_text(err)
    err = errors(make_dict(params={"days": 1.0}))
    assert any(p == "params.days" for p, _ in err.issues)
    err = errors(make_dict(nodes={"a__b": fnode("1")}))
    assert "__" in issue_text(err)
    err = errors(make_dict(nodes={"my-node": fnode("1")}))
    assert "identifier" in issue_text(err)
    err = errors(make_dict(nodes={"class": fnode("1")}))
    assert "identifier" in issue_text(err)


def test_event_field_name_collision():
    ev = {"scope": "event", "type": "event", "observed": True, "rate_per_min": 5,
          "fields": {"sev": {"dist": "constant", "value": 1}}}
    assert "collides" in issue_text(errors(make_dict(nodes={"ev": ev})))


# ---- type/scope -----------------------------------------------------------------------------------------------
def test_event_type_scope_equivalence():
    ev_wrong_scope = {"scope": "frame", "type": "event", "rate_per_min": 5}
    assert "requires scope 'event'" in issue_text(errors(make_dict(nodes={"ev": ev_wrong_scope})))
    formula_event_scope = fnode("1", scope="event")
    assert "requires scope 'event'" in issue_text(errors(make_dict(nodes={"ev": formula_event_scope})))


def test_markov_and_smooth_need_frame_scope():
    err = errors(make_dict(nodes={"s": {"scope": "session", "type": "smooth", "mean": 1, "reversion_s": 1, "sd": 1}}))
    assert "smooth nodes must have scope 'frame'" in issue_text(err)


def test_fields_belong_to_type():
    err = errors(make_dict(nodes={"f": {**fnode("1"), "mean": 3}}))
    assert any(p == "nodes.f.mean" and "belongs to type" in m for p, m in err.issues)
    err = errors(make_dict(nodes={"f": {"scope": "frame", "type": "formula"}}))
    assert any(p == "nodes.f.expr" for p, _ in err.issues)


def test_unknown_yaml_field_is_reported():
    d = make_dict()
    d["nodes"]["sig"]["bogus"] = 1
    err = errors(d)
    assert any(p == "nodes.sig.bogus" and m.startswith("unknown field") for p, m in err.issues)


def test_missing_required_field_is_plain_english():
    d = make_dict()
    del d["label"]
    err = errors(d)
    assert ("label", "required but missing") in err.issues


def test_markov_validation():
    def mk(**over):
        n = {
            "scope": "frame", "type": "markov", "states": ["a", "b"], "initial": {"a": 1},
            "dwell_s": {"a": {"dist": "constant", "value": 1}, "b": {"dist": "constant", "value": 1}},
            "next": {"a": {"b": 1}, "b": {"a": 1}},
        }
        n.update(over)
        return make_dict(nodes={"m": n})

    assert "self transitions" in issue_text(errors(mk(next={"a": {"a": 1, "b": 1}, "b": {"a": 1}})))
    assert "missing next-state weights" in issue_text(errors(mk(next={"a": {"b": 1}})))
    assert "unique" in issue_text(errors(mk(states=["a", "a"])))
    assert "missing dwell" in issue_text(errors(mk(dwell_s={"a": {"dist": "constant", "value": 1}})))
    assert "at least 2" in issue_text(errors(mk(states=["a"])))


# ---- noise ----------------------------------------------------------------------------------------------------
def test_noise_on_unobserved_node_rejected():
    d = make_dict(nodes={"h": fnode("1", noise=[{"type": "jitter", "sd": 1}])})
    err = errors(d)
    assert any(p == "nodes.h.noise" and "only allowed on channels" in m for p, m in err.issues)


def test_unknown_noise_type_rejected():
    d = make_dict()
    d["nodes"]["sig"]["noise"] = [{"type": "gaussian", "sd": 1}]
    err = errors(d)
    assert any(p == "nodes.sig.noise[0].type" and "unknown noise type" in m and "jitter" in m for p, m in err.issues)


def test_noise_kind_mismatch_rejected():
    d = make_dict()
    d["nodes"]["sig"]["noise"] = [{"type": "flip", "p": 0.1}]
    assert "does not apply to continuous" in issue_text(errors(d))
    m = {
        "scope": "frame", "type": "markov", "observed": True, "states": ["a", "b"], "initial": {"a": 1},
        "dwell_s": {"a": {"dist": "constant", "value": 1}, "b": {"dist": "constant", "value": 1}},
        "next": {"a": {"b": 1}, "b": {"a": 1}}, "noise": [{"type": "jitter", "sd": 1}],
    }
    assert "does not apply to categorical" in issue_text(errors(make_dict(nodes={"m": m})))
    ev = {"scope": "event", "type": "event", "observed": True, "rate_per_min": 5,
          "fields": {"x": {"dist": "constant", "value": 1}}, "noise": [{"type": "jitter", "sd": 1}]}
    assert "field: <name>" in issue_text(errors(make_dict(nodes={"ev": ev})))


def test_noise_param_validation():
    d = make_dict()
    d["nodes"]["sig"]["noise"] = [{"type": "jitter"}]
    assert "missing parameter" in issue_text(errors(d))
    d["nodes"]["sig"]["noise"] = [{"type": "jitter", "sd": 1, "foo": 2}]
    assert "unknown parameter" in issue_text(errors(d))
    d["nodes"]["sig"]["noise"] = [{"type": "outlier", "p": 0.1}]
    assert "exactly one of" in issue_text(errors(d))
    d["nodes"]["sig"]["noise"] = [{"type": "dropout", "shared": "nope"}]
    assert "unknown shared dropout" in issue_text(errors(d))


def test_feature_stat_must_fit_channel_kind():
    err = errors(make_dict(features={"sig": ["occupancy"]}))
    assert any(p == "features.sig" and "does not fit" in m for p, m in err.issues)
    err = errors(make_dict(features={"nope": ["mean"]}))
    assert "unknown channel" in issue_text(err)
    cs = build(make_dict(features={"sig": ["mean", "sd"]}))
    assert cs.feature_names() == ["sig__mean", "sig__sd"]


# ---- label ----------------------------------------------------------------------------------------------------
def test_label_scope_rules():
    d = make_dict(label={"node": "sig", "stages": [{"name": "x", "max": 1}]})
    assert any(p == "label.node" and "participant- or session-scope" in m for p, m in errors(d).issues)
    d = make_dict(label={"node": "nope", "stages": [{"name": "x", "max": 1}]})
    assert "unknown node" in issue_text(errors(d))
    d = make_dict(nodes={"s1": fnode("sev", scope="session")},
                  label={"node": "s1", "stages": [{"name": "x", "max": 1}]})
    build(d)  # session scope is allowed


def test_label_stage_rules():
    d = make_dict(label={"node": "sev", "stages": [{"name": "a", "max": 0.5}, {"name": "b", "max": 0.5}]})
    assert "strictly increasing" in issue_text(errors(d))
    d = make_dict(label={"node": "sev", "stages": [{"name": "a", "max": 0.7}, {"name": "b", "max": 0.5}]})
    assert "strictly increasing" in issue_text(errors(d))
    d = make_dict(label={"node": "sev", "stages": [{"name": "a", "max": 0.5}, {"name": "a", "max": 1}]})
    assert "unique" in issue_text(errors(d))
    d = make_dict(label={"node": "sev", "stages": []})
    with pytest.raises(ScenarioError):
        Scenario.from_dict(d)


def test_distribution_param_errors():
    d = make_dict(nodes={"x": {"scope": "participant", "type": "random", "dist": {"dist": "normal", "mean": 0}}})
    assert "missing parameter" in issue_text(errors(d))
    d = make_dict(nodes={"x": {"scope": "participant", "type": "random", "dist": {"dist": "weird"}}})
    assert "unknown distribution" in issue_text(errors(d))


def test_with_params_and_population():
    sc = scenario(make_dict(params={"g": 1.0}))
    assert sc.with_params(g=2).params["g"] == 2.0
    with pytest.raises(ScenarioError):
        sc.with_params(nope=1)
    assert sc.with_population(7, 3).spec.population.participants == 7


def test_from_string_and_yaml_errors():
    with pytest.raises(ScenarioError):
        Scenario.from_string("a: [")
    with pytest.raises(ScenarioError):
        Scenario.from_string("- 1\n- 2")


# ---- graph export ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["machine_wear", "tovertafel_demo"])
def test_mermaid_and_dot_contain_every_node(name):
    cs = Scenario.from_yaml(SCENARIOS / f"{name}.yaml").validate()
    m = to_mermaid(cs)
    assert m.startswith("flowchart TD")
    for n in cs.nodes:
        assert f"n_{n}" in m
    dot = to_dot(cs)
    assert dot.startswith("digraph")
    for n in cs.nodes:
        assert f'"{n}"' in dot
