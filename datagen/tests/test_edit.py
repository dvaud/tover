"""The scenario editor (sdg.edit): every change keeps comments, validates, and can be undone by its inverse."""

from __future__ import annotations

from pathlib import Path

import pytest

from sdg import Scenario, simulate_session
from sdg import edit as E

ROOT = Path(__file__).resolve().parents[1]
DEMO = (ROOT / "scenarios" / "tovertafel_demo.yaml").read_text(encoding="utf-8")
MACHINE = (ROOT / "scenarios" / "machine_wear.yaml").read_text(encoding="utf-8")


def node(text: str, name: str):
    return E.compiled(text).spec.nodes[name]


# ---- round trip -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text", [DEMO, MACHINE])
def test_round_trip_keeps_comments_and_meaning(text):
    out = E.dump(E.load(text))
    assert "# scales all measurement noise" in out or "#" in out
    assert Scenario.from_string(out).spec == Scenario.from_string(text).spec


def test_param_comments_survive_an_edit():
    from sdg.describe import param_descriptions

    t = E.add_node(DEMO, "mood", E.body_random("participant", "around", typical=0, spread=1))
    assert param_descriptions(t) == param_descriptions(DEMO)


# ---- adding nodes -------------------------------------------------------------------------------------------------
def test_add_measurement_with_connections_simulates():
    noise = E.noise_layers("continuous", scale_knob="noise", wobble=0.02, gaps_shared="tracker")
    t = E.add_node(DEMO, "grip", E.body_smooth(level=1.0, wobble=0.05, observed=True, clip=(0, None), noise=noise,
                                              description="grip pressure"))
    t = E.add_connection(t, "severity_now", "grip", "level", -0.3, knob="effect")
    t = E.add_connection(t, "(attention == 'absent')", "grip", "level", -0.1)
    n = node(t, "grip")
    assert n.mean == "1 - 0.3*effect*severity_now - 0.1*(attention == 'absent')"
    assert [z.type for z in n.noise] == ["jitter", "dropout"]
    cs = E.compiled(t)
    assert "grip" in cs.channels and ("severity_now", "grip") in cs.edges
    assert "grip__mean" in cs.feature_names()
    r = simulate_session(Scenario.from_string(t), seed=1, participant=0, session=0)
    assert "grip" in r.obs_frames


def test_hidden_factors_go_before_measurements():
    t = E.add_node(DEMO, "mood", E.body_random("session", "around", typical=0, spread=1))
    names = list(E.load(t)["nodes"])
    assert names.index("mood") < names.index("hesitation")
    assert E.compiled(t).warnings  # nothing uses it yet: warned, not refused


@pytest.mark.parametrize("shape,kw", [
    ("around", {"typical": 1, "spread": 0.2}),
    ("positive", {"typical": 600, "spread": 0.2}),
    ("between01", {"typical": 0.3}),
    ("range", {"low": 1, "high": 3}),
    ("yesno", {"p": 0.2}),
    ("category", {"labels": {"a": 1, "b": 2}}),
])
def test_every_random_shape_is_valid(shape, kw):
    E.add_node(DEMO, "x_new", E.body_random("participant", shape, **kw))


def test_states_and_events_bodies_are_valid():
    t = E.add_node(DEMO, "posture", E.body_states(["sitting", "standing"], {"sitting": 30, "standing": 10},
                                                 observed=True, noise=E.noise_layers("states", misread=0.01)))
    fields = [E.FieldDef("answered", "yesno", p=0.9), E.FieldDef("delay_ms", "positive", typical=500, spread=0.2,
                                                                 only_if="answered")]
    t = E.add_node(t, "call", E.body_event(rate_per_min=2, fields=fields, noise=E.noise_layers(
        "event", missed=0.01, field_wobble={"delay_ms": 10})))
    cs = E.compiled(t)
    assert cs.nodes["posture"].states == ["sitting", "standing"]
    assert [f.name for f in cs.nodes["call"].fields] == ["answered", "delay_ms"]


@pytest.mark.parametrize("bad,msg", [
    ("severity", "already exists"), ("2fast", "letters"), ("t_min", "built-in"), ("label", "output column"),
    ("noise", "knob"), ("a__b", "double underscore"), ("", "name"),
])
def test_bad_names_are_explained(bad, msg):
    assert msg in E.name_problem(DEMO, bad)


def test_invalid_body_is_refused_and_nothing_changes():
    with pytest.raises(E.EditError):
        E.body_states(["only_one"], {"only_one": 1})
    with pytest.raises(E.EditError):
        E.body_random("participant", "range", low=2, high=1)


# ---- connections --------------------------------------------------------------------------------------------------
def test_aspects_and_sources_respect_time_scales():
    cs = E.compiled(DEMO)
    asp = next(a for a in E.aspects(cs, "baseline_speed") if a.key == "value")
    srcs = {s.name for s in E.sources(cs, "baseline_speed", asp)}
    assert "severity" in srcs                       # participant -> participant is fine
    assert "fatigue" not in srcs and "t_min" not in srcs  # frame values can't change a per-person value
    assert "hand_speed" not in srcs and "baseline_speed" not in srcs


def test_sources_never_create_a_loop():
    cs = E.compiled(DEMO)
    asp = next(a for a in E.aspects(cs, "severity_now"))
    assert "fatigue_rate" not in {s.name for s in E.sources(cs, "severity_now", asp)}  # fatigue_rate uses it


def test_loop_is_refused():
    with pytest.raises(E.EditError, match="loop"):
        E.add_connection(DEMO, "fatigue_rate", "severity_now", "value", 0.1)


@pytest.mark.parametrize("target,aspect,amount,check", [
    ("stimulus", "rate", -20, lambda n: n.rate_per_min == "8 * exp(-0.2231*severity)"),
    ("stimulus", "field:correct", -10, lambda n: n.fields["correct"].params["p"].startswith("clip(0.95")),
    ("hesitation", "dwell:moving", 50, lambda n: "+ 0.4055*severity" in n.dwell_s["moving"].params["mean_log"]),
    ("baseline_rt_ms", "value", 30, lambda n: n.dist.params["mean"] == "650 + 30*severity"),
])
def test_add_connection_writes_readable_terms(target, aspect, amount, check):
    assert check(node(E.add_connection(DEMO, "severity", target, aspect, amount), target))


def test_connections_are_described_in_words():
    effects = {c.effect for c in E.connections_into(E.compiled(DEMO), "hesitation")}
    assert "each +1 in severity_now: time spent in 'moving' each visit 55% shorter × knob 'effect'" in effects
    assert "while attention is 'absent': time spent in 'full_stop' each visit 123% longer" in effects


def test_add_then_remove_is_identity():
    t = E.add_connection(DEMO, "severity", "engagement", "level", -0.2)
    assert node(E.remove_connection(t, "severity", "engagement"), "engagement").mean == node(DEMO, "engagement").mean


def test_multiply_connection_on_additive_value_round_trips():
    base = node(DEMO, "engagement").mean
    # "Multiplies it": ×1.5 per +1 severity
    t = E.add_connection(DEMO, "severity", "engagement", "level", 50, kind="mul")
    assert node(t, "engagement").mean == f"({base}) * exp(0.4055*severity)"
    conns = {c.source: c for c in E.connections_into(E.compiled(t), "engagement")}
    sev = conns["severity"]
    assert sev.simple and sev.kind == "mul" and sev.coef == pytest.approx(0.4055)
    assert "level ×1.5 (+50%)" in sev.effect
    assert conns["fatigue"].simple and conns["fatigue"].kind == "add"  # the base's inputs stay editable

    # change it (×0.75 with a knob) without doubling the brackets, then switch it to an additive effect
    t2 = E.set_connection(t, "severity", "engagement", "level", -25, "effect", kind="mul")
    assert node(t2, "engagement").mean == f"({base}) * exp(-0.2877*effect*severity)"
    t3 = E.set_connection(t2, "severity", "engagement", "level", 0.1, kind="add")
    assert node(t3, "engagement").mean == f"({base}) + 0.1*severity"

    # an additive input added later goes inside the base the multiplier scales
    t4 = E.add_connection(t, "day_form", "engagement", "level", 0.05)
    assert node(t4, "engagement").mean == f"({base} + 0.05*day_form) * exp(0.4055*severity)"
    conns = {c.source: c for c in E.connections_into(E.compiled(t4), "engagement")}
    assert all(conns[s].simple for s in ("severity", "fatigue", "day_form"))

    # removing the multiplier leaves no stray factor such as exp(0.4055)
    assert node(E.remove_connection(t, "severity", "engagement"), "engagement").mean == base
    assert node(E.remove_connection(t4, "severity", "engagement"), "engagement").mean == f"{base} + 0.05*day_form"


def test_multiply_refused_where_not_supported():
    with pytest.raises(E.EditError, match="not supported"):
        E.add_connection(DEMO, "severity", "hesitation", "dwell:moving", 20, kind="mul")


def test_remove_multiplier_from_rate_drops_the_whole_factor():
    t = E.add_connection(DEMO, "severity", "stimulus", "rate", 50)
    assert node(E.remove_connection(t, "severity", "stimulus"), "stimulus").rate_per_min == "8"


@pytest.mark.parametrize("src,tgt,expected", [
    ("severity_now", "hand_speed", "where(hesitation == 'moving', baseline_speed * (1 - 0.3*fatigue), "
                                   "where(hesitation == 'brief_pause', 0.04, 0.0))"),
    ("decline_per_month", "severity_now", "clip(severity, 0, 1)"),
])
def test_remove_connection_from_hand_written_formulas(src, tgt, expected):
    t = E.remove_connection(DEMO, src, tgt)
    n = node(t, tgt)
    assert (n.mean if n.type == "smooth" else n.expr) == expected
    assert (src, tgt) not in E.compiled(t).edges


def test_remove_refuses_when_source_picks_a_branch():
    with pytest.raises(E.EditError, match="can't be removed automatically"):
        E.remove_connection(DEMO, "hesitation", "hand_speed")


@pytest.mark.parametrize("text", [DEMO, MACHINE])
def test_every_connection_is_removed_cleanly_or_refused(text):
    cs = E.compiled(text)
    for p, c in cs.edges:
        try:
            t = E.remove_connection(text, p, c)
        except E.EditError:
            continue
        assert (p, c) not in E.compiled(t).edges


# ---- rename / delete / target -------------------------------------------------------------------------------------
def test_rename_updates_every_reference_and_leaves_state_names():
    t = E.rename_node(DEMO, "attention", "focus")
    assert "attention" not in t.split("nodes:")[1].replace("attention span", "")
    assert "focus == 'absent'" in t and "'focused'" in t  # the state name 'focused' is untouched
    t = E.rename_node(DEMO, "severity_now", "severity_today")
    assert E.compiled(t).label_node == "severity_today"


def test_delete_removes_its_connections():
    t = E.delete_node(DEMO, "alertness")
    assert "alertness" not in E.compiled(t).nodes
    assert "alertness" not in node(t, "stimulus").fields["correct"].params["p"]


def test_delete_refused_for_target_and_tangled_use():
    with pytest.raises(E.EditError, match="target"):
        E.delete_node(DEMO, "severity_now")
    with pytest.raises(E.EditError, match="engagement"):
        E.delete_node(DEMO, "attention")


def test_set_target_and_stages():
    t = E.set_target(DEMO, "severity", [("low", 0.5), ("high", 1.0)])
    cs = E.compiled(t)
    assert cs.label_node == "severity" and cs.stages == [("low", 0.5), ("high", 1.0)]


def test_set_fields_is_all_or_nothing():
    with pytest.raises(E.EditError):
        E.set_fields(DEMO, [(["nodes", "hand_speed", "description"], "ok"),
                            (["nodes", "hand_speed", "mean"], "unknown_name * 2")])


def test_typical_ranges_are_plausible():
    r = E.typical_ranges(DEMO)
    assert 0 <= r["severity_now"].low < r["severity_now"].high <= 1
    assert r["hand_speed"].low >= 0


def test_connections_into_lists_inputs_in_a_stable_order():
    """Rough edge: inputs came from a set, so the Build view listed them in a different order on each run."""
    cs = E.compiled(DEMO)
    srcs = [c.source for c in E.connections_into(cs, "severity_now")]
    nodes = [s for s in srcs if s in cs.nodes]
    assert nodes == sorted(nodes, key=cs.topo.index)
    assert srcs[-1] == "days"  # built-ins come last


# ---- make_calculated ----------------------------------------------------------------------------------------------
def test_make_calculated_unblocks_beta_and_preserves_downstream():
    t = E.make_calculated(DEMO, "severity")
    cs = E.compiled(t)
    assert "severity_base" in cs.nodes and cs.nodes["severity_base"].type == "random"
    assert cs.nodes["severity"].type == "formula"
    assert node(t, "severity").expr == "severity_base"
    assert cs.nodes["severity"].scope == "participant"
    assert "impaired" in cs.nodes["severity"].description
    assert ("severity", "severity_now") in cs.edges
    assert [a.key for a in E.aspects(cs, "severity")] == ["value"]
    t2 = E.add_connection(t, "alertness", "severity", "value", -0.1)
    assert ("alertness", "severity") in E.compiled(t2).edges
    r = simulate_session(Scenario.from_string(t2), seed=1, participant=0, session=0)
    assert "severity" in r.participant_values


def test_make_calculated_preserves_clip_and_target_and_avoids_name_collision():
    t = E.make_calculated(DEMO, "decline_per_month")
    assert node(t, "decline_per_month").clip == (0.0, 0.05)
    assert node(t, "decline_per_month_base").clip is None

    # Target node (wear in machine_wear) stays the target
    tw = E.make_calculated(MACHINE, "wear")
    assert E.compiled(tw).label_node == "wear"
    assert ("wear_base", "wear") in E.compiled(tw).edges

    # Collision with existing _base -> uses _base2
    t_col = E.add_node(DEMO, "severity_base", E.body_random("participant", "around", typical=0, spread=1))
    t_col2 = E.make_calculated(t_col, "severity")
    assert "severity_base2" in E.compiled(t_col2).nodes
    assert node(t_col2, "severity").expr == "severity_base2"

    with pytest.raises(E.EditError):
        E.make_calculated(DEMO, "severity_now")


# ---- default_stages_for_node & resolve_stages ---------------------------------------------------------------------
def test_default_stages_for_clipped_and_unclipped_nodes():
    stages, vrange = E.default_stages_for_node(DEMO, "baseline_rt_ms")
    assert len(stages) == 3
    assert stages[-1]["max"] >= 1000.0
    assert vrange is not None and vrange[0] < vrange[1]
    t = E.set_target(DEMO, "baseline_rt_ms", stages)
    cs = E.compiled(t)
    assert cs.label_node == "baseline_rt_ms"
    assert len(cs.stages) == 3 and cs.stages[-1][1] >= 1000.0

    stages_m, vrange_m = E.default_stages_for_node(MACHINE, "ambient_temp")
    assert len(stages_m) == 3 and vrange_m is not None
    tm = E.set_target(MACHINE, "ambient_temp", stages_m)
    assert E.compiled(tm).label_node == "ambient_temp"


def test_resolve_stages_handles_blank_last_stage():
    resolved = E.resolve_stages([("low", 3.3), ("medium", 6.7), ("high", None)], clip=(0.0, 10.0))
    assert resolved == [("low", 3.3), ("medium", 6.7), ("high", 10.0)]
    resolved2 = E.resolve_stages([("a", 0.3), ("b", None)], clip=(0.0, 1.0))
    assert resolved2 == [("a", 0.3), ("b", 1.0)]
    with pytest.raises(E.EditError, match="cut-off"):
        E.resolve_stages([("a", None), ("b", 1.0)])


# ---- set_connection & duplicate guard -----------------------------------------------------------------------------
def test_add_connection_blocks_duplicates_and_allows_distinct_states():
    with pytest.raises(E.EditError, match="Change"):
        E.add_connection(DEMO, "fatigue", "engagement", "level", -0.1)
    with pytest.raises(E.EditError, match="Change"):
        E.add_connection(DEMO, "severity_now", "hesitation", "dwell:moving", -10)
    with pytest.raises(E.EditError, match="Change"):
        E.add_connection(DEMO, "(attention == 'absent')", "hesitation", "dwell:full_stop", 20)
    # Different state on the same categorical source is allowed
    t = E.add_connection(DEMO, "(attention == 'drifting')", "hesitation", "dwell:full_stop", 20)
    assert "attention == 'drifting'" in node(t, "hesitation").dwell_s["full_stop"].params["mean_log"]


def test_set_connection_updates_simple_and_refuses_tangled():
    # add
    t = E.set_connection(DEMO, "fatigue", "engagement", "level", -0.4)
    assert node(t, "engagement").mean.endswith("- 0.4*fatigue")
    assert "where(attention == 'focused'" in node(t, "engagement").mean

    # log with knob
    t2 = E.set_connection(DEMO, "severity_now", "hesitation", "dwell:moving", -20, knob="effect")
    ml = node(t2, "hesitation").dwell_s["moving"].params["mean_log"]
    assert "- 0.2231*effect*severity_now" in ml
    assert "motor_pace" in ml and "day_form" in ml and "attention != 'focused'" in ml

    # prob inside clip
    t3 = E.set_connection(DEMO, "severity_now", "stimulus", "field:correct", -15, knob="effect")
    p_expr = node(t3, "stimulus").fields["correct"].params["p"]
    assert "- 0.15*effect*severity_now" in p_expr and "alertness" in p_expr and p_expr.startswith("clip(")

    # mul
    t4 = E.add_connection(DEMO, "severity", "stimulus", "rate", -20)
    t4 = E.set_connection(t4, "severity", "stimulus", "rate", 50)
    assert node(t4, "stimulus").rate_per_min == "8 * exp(0.4055*severity)"

    # tangled formula is refused clearly
    with pytest.raises(E.EditError, match="Formulas"):
        E.set_connection(DEMO, "severity_now", "hand_speed", "level", -0.2)


def test_connections_into_carries_structured_metadata():
    cs = E.compiled(DEMO)
    conns = E.connections_into(cs, "hesitation")
    sev_mov = next(c for c in conns if c.source == "severity_now" and c.aspect_key == "dwell:moving")
    assert sev_mov.simple and sev_mov.source_term == "severity_now"
    assert sev_mov.coef == pytest.approx(-0.8) and sev_mov.knob == "effect" and sev_mov.kind == "log"


# ---- friendly_settings & update_friendly_settings -----------------------------------------------------------------
def test_friendly_settings_inspect_and_update_across_node_types():
    # normal: mean editable, sd formula -> None
    fs_rt = {f.key: f for f in E.friendly_settings(DEMO, "baseline_rt_ms")}
    assert fs_rt["mean"].value == pytest.approx(650.0)
    assert fs_rt["sd"].value is None and "individual" in (fs_rt["sd"].raw_expr or "")
    t = E.update_friendly_settings(DEMO, "baseline_rt_ms", {"mean": 700.0})
    assert node(t, "baseline_rt_ms").dist.params["mean"] == 700.0

    # beta: typical & concentration
    fs_sev = {f.key: f for f in E.friendly_settings(DEMO, "severity")}
    assert fs_sev["beta_typical"].value == pytest.approx(2.0 / 4.5, rel=1e-3)
    assert fs_sev["beta_conc"].value == pytest.approx(4.5)
    t = E.update_friendly_settings(DEMO, "severity", {"beta_typical": 0.6, "beta_conc": 10.0})
    assert node(t, "severity").dist.params["a"] == pytest.approx(6.0)
    assert node(t, "severity").dist.params["b"] == pytest.approx(4.0)

    # lognormal with connection term preserved
    t_ln = E.add_node(DEMO, "size", E.body_random("participant", "positive", typical=10.0, spread=0.25))
    t_ln = E.add_connection(t_ln, "severity", "size", "value", 50)
    fs_ln = {f.key: f for f in E.friendly_settings(t_ln, "size")}
    assert fs_ln["typical"].value == pytest.approx(10.0)
    assert fs_ln["sd_pct"].value == pytest.approx(25.0)
    t_ln2 = E.update_friendly_settings(t_ln, "size", {"typical": 20.0, "sd_pct": 40.0})
    assert node(t_ln2, "size").dist.params["mean_log"].startswith("log(20) + ")
    assert "severity" in node(t_ln2, "size").dist.params["mean_log"]
    assert node(t_ln2, "size").dist.params["sd_log"] == pytest.approx(0.4)

    # markov dwell times keep connections
    fs_att = {f.key: f for f in E.friendly_settings(DEMO, "attention")}
    assert fs_att["dwell:focused"].value == pytest.approx(40.0)
    t_att = E.update_friendly_settings(DEMO, "attention", {"dwell:focused": 55.0})
    ml = node(t_att, "attention").dwell_s["focused"].params["mean_log"]
    assert ml.startswith("log(55)") and "severity_now" in ml and "alertness" in ml

    # smooth: simple level editable, where(...) formula -> None
    assert {f.key: f for f in E.friendly_settings(DEMO, "hand_speed")}["level"].value is None
    t_sm = E.add_node(DEMO, "grip", E.body_smooth(level=1.5, follow_s=2.0, wobble=0.1, observed=True))
    t_sm = E.add_connection(t_sm, "severity_now", "grip", "level", -0.3)
    t_sm2 = E.update_friendly_settings(t_sm, "grip", {"level": 2.5, "reversion_s": 3.0})
    assert node(t_sm2, "grip").mean == "2.5 - 0.3*severity_now"
    assert node(t_sm2, "grip").reversion_s == pytest.approx(3.0)

    # event: rate, bernoulli p inside clip, formula field -> None
    fs_st = {f.key: f for f in E.friendly_settings(DEMO, "stimulus")}
    assert fs_st["rate_per_min"].value == pytest.approx(8.0)
    assert fs_st["field:correct:p_pct"].value == pytest.approx(95.0)
    assert fs_st["field:responded:p_pct"].value is None
    assert fs_st["field:rt_ms:typical"].value is None
    t_st = E.update_friendly_settings(DEMO, "stimulus", {"rate_per_min": 12.0, "field:correct:p_pct": 85.0})
    assert node(t_st, "stimulus").rate_per_min == "12"
    cp = node(t_st, "stimulus").fields["correct"].params["p"]
    assert cp.startswith("clip(0.85") and "severity_now" in cp and "alertness" in cp

    # uniform formula bounds in machine_wear -> read-only
    fs_ld = {f.key: f for f in E.friendly_settings(MACHINE, "load")}
    assert fs_ld["low"].value is None and fs_ld["high"].value is None


# ---- remove_state_source ------------------------------------------------------------------------------------------
STARTER = (ROOT / "sdg" / "templates" / "starter.yaml").read_text(encoding="utf-8")


@pytest.mark.parametrize("text,source,state", [
    (DEMO, "attention", "focused"),
    (DEMO, "attention", "drifting"),
    (DEMO, "attention", "absent"),
    (DEMO, "hesitation", "moving"),
    (DEMO, "hesitation", "brief_pause"),
    (DEMO, "hesitation", "full_stop"),
    (MACHINE, "mode", "running"),
    (MACHINE, "mode", "idle"),
    (MACHINE, "mode", "overload"),
    (STARTER, "attention", "focused"),
    (STARTER, "attention", "distracted"),
])
def test_remove_state_source_allows_deleting_and_simulating(text, source, state):
    simplified = E.remove_state_source(text, source, state)
    assert E.users_of(E.compiled(simplified), source) == []
    deleted = E.delete_node(simplified, source)
    assert source not in E.compiled(deleted).nodes
    simulate_session(Scenario.from_string(deleted), seed=0, participant=0, session=0)


def test_remove_state_source_single_target_and_isin_simplification():
    t = E.remove_state_source(DEMO, "attention", "focused", target="engagement")
    assert ("attention", "engagement") not in E.compiled(t).edges
    assert ("attention", "hesitation") in E.compiled(t).edges  # untouched
    assert "0.85" in node(t, "engagement").mean and "fatigue" in node(t, "engagement").mean

    # Direct AST simplification with isin / not / bool ops
    assert E.simplify_state_in_expr("where(isin(attention, 'drifting', 'absent'), 0.2, 0.9)", "attention", "focused") == "0.9"
    assert E.simplify_state_in_expr("where(isin(attention, 'drifting', 'absent'), 0.2, 0.9)", "attention", "absent") == "0.2"
    assert E.simplify_state_in_expr("where(not (attention == 'focused'), 1, 2)", "attention", "focused") == "2"

    with pytest.raises(E.EditError):
        E.remove_state_source(DEMO, "attention", "nonexistent")
    with pytest.raises(E.EditError):
        E.remove_state_source(DEMO, "severity", "low")


# ---- excluded_sources ---------------------------------------------------------------------------------------------
def test_excluded_sources_explains_every_reason():
    cs = E.compiled(DEMO)
    ex_sev = dict(E.excluded_sources(cs, "severity_now", "value"))
    assert "event" in ex_sev["stimulus"]
    assert "loop" in ex_sev["fatigue_rate"]
    assert "already affects" in ex_sev["severity"]
    assert "already affects" in ex_sev["decline_per_month"]

    ex_bs = dict(E.excluded_sources(cs, "baseline_speed", "value"))
    assert "changes more often" in ex_bs["fatigue"]
    assert "changes more often" in ex_bs["day_form"]
    assert "loop" in ex_bs["hand_speed"]
    assert "event" in ex_bs["stimulus"]

    ex_hes = dict(E.excluded_sources(cs, "hesitation", "dwell:moving"))
    assert "event" in ex_hes["stimulus"]
    assert "loop" in ex_hes["hand_speed"]
    assert "already affects" in ex_hes["severity_now"]
    assert "alertness" not in ex_hes  # eligible!
