"""Comprehensive tests for blank / draft scenarios across spec, validate, edit, diagram, and GUI."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import pytest
import yaml

from sdg import Scenario, ScenarioError, simulate
from sdg import edit as E
from sdg.ml import train_evaluate
from sdg.validate import compile_draft, compile_draft_text

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "gui" / "app.py")
SCENARIOS_DIR = ROOT / "scenarios"
BLANK_YAML = files("sdg").joinpath("templates/blank.yaml").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------
# 1. Template & strict validation
# ---------------------------------------------------------------------------------------------------------------
def test_blank_template_is_completely_empty_and_strict_validation_stays_strict():
    raw = yaml.safe_load(BLANK_YAML)
    assert raw["nodes"] == {}
    assert raw["params"] == {}
    assert "label" not in raw

    # Strict validation MUST remain 100% strict (does not weaken `sdg validate`)
    with pytest.raises(ScenarioError) as exc_info:
        Scenario.from_string(BLANK_YAML).validate()
    paths = {p for p, _ in exc_info.value.issues}
    assert "nodes" in paths
    assert "label" in paths


# ---------------------------------------------------------------------------------------------------------------
# 2. Draft compilation (compile_draft / compile_draft_text)
# ---------------------------------------------------------------------------------------------------------------
def test_compile_draft_accepts_blank_and_reports_missing_pieces():
    spec, cs, missing = compile_draft_text(BLANK_YAML)
    assert spec.name == "new_scenario"
    assert cs.nodes == {}
    assert cs.params == {}
    assert cs.label_node == ""
    assert cs.stages == []
    assert cs.is_draft is True
    assert cs.draft_missing == missing
    assert len(missing) == 2
    assert any("hidden factor or measurement" in m for m in missing)
    assert any("target" in m and "participant" in m and "session" in m for m in missing)

    # Custom unit_label / session_label are honoured in missing message
    raw = yaml.safe_load(BLANK_YAML)
    raw["population"]["unit_label"] = "machine"
    raw["population"]["session_label"] = "run"
    _, cs_custom, missing_custom = compile_draft(raw)
    assert cs_custom.is_draft is True
    assert any("machine" in m and "run" in m for m in missing_custom)

    # Once a node is added (still no label), only the target is reported missing
    raw["nodes"] = {"wear": {"scope": "participant", "type": "random", "dist": {"dist": "beta", "a": 2, "b": 2}}}
    _, cs_one, missing_one = compile_draft(raw)
    assert cs_one.is_draft is True
    assert len(missing_one) == 1
    assert "target" in missing_one[0]


def test_compile_draft_still_rejects_genuine_errors():
    # Syntax error
    with pytest.raises(ScenarioError, match="YAML syntax error"):
        compile_draft_text("name: broken\nnodes: [")

    # Missing required population
    with pytest.raises(ScenarioError):
        compile_draft({"name": "no_pop", "nodes": {}})

    # Cycle between nodes (even without a label)
    raw = yaml.safe_load(BLANK_YAML)
    raw["nodes"] = {
        "a": {"scope": "frame", "type": "formula", "expr": "b + 1"},
        "b": {"scope": "frame", "type": "formula", "expr": "a + 1"},
    }
    with pytest.raises(ScenarioError, match="cycle"):
        compile_draft(raw)

    # Invalid distribution parameter
    raw2 = yaml.safe_load(BLANK_YAML)
    raw2["nodes"] = {
        "x": {"scope": "participant", "type": "random", "dist": {"dist": "normal", "mean": 0}},
    }
    with pytest.raises(ScenarioError, match="missing parameter"):
        compile_draft(raw2)

    # Invalid scope for smooth
    raw3 = yaml.safe_load(BLANK_YAML)
    raw3["nodes"] = {
        "s": {"scope": "session", "type": "smooth", "mean": 1, "reversion_s": 1, "sd": 0.1},
    }
    with pytest.raises(ScenarioError, match="smooth nodes must have scope 'frame'"):
        compile_draft(raw3)

    # Label present but pointing to unknown node
    raw4 = yaml.safe_load(BLANK_YAML)
    raw4["label"] = {"node": "missing_node", "stages": [{"name": "low", "max": 1.0}]}
    with pytest.raises(ScenarioError, match="unknown node"):
        compile_draft(raw4)


# ---------------------------------------------------------------------------------------------------------------
# 3. Full zero-to-runnable journey via sdg.edit
# ---------------------------------------------------------------------------------------------------------------
def test_zero_to_runnable_journey_through_edit_simulates_and_trains():
    t = BLANK_YAML
    cs0 = E.compiled(t)
    assert cs0.is_draft and cs0.nodes == {} and cs0.params == {}
    assert E.typical_ranges(t) == {}

    # Add a node, then delete it cleanly back to empty nodes: {}
    t_tmp = E.add_node(t, "scratch", E.body_random("participant", "around", typical=0, spread=1))
    assert "scratch" in E.compiled(t_tmp).nodes
    t_back = E.delete_node(t_tmp, "scratch")
    assert E.compiled(t_back).nodes == {}

    # 1. Add a hidden factor (between 0 and 1)
    t = E.add_node(
        t,
        "load_level",
        E.body_random("participant", "between01", typical=0.5, concentration="spread out", description="hidden load"),
    )
    assert "load_level" in E.compiled(t).nodes
    assert E.compiled(t).is_draft  # still needs target

    # 2. Set it as the target (label: didn't exist yet in blank YAML; auto-generates default stages!)
    t = E.set_target(t, "load_level")
    cs_tgt = E.compiled(t)
    assert cs_tgt.label_node == "load_level"
    assert len(cs_tgt.stages) == 3
    assert not cs_tgt.is_draft

    # 3. Add a measurement with plain numeric noise (params is empty -> no undefined 'noise' knob!)
    noise = E.noise_layers("continuous", scale_knob=None, wobble=0.05)
    t = E.add_node(
        t,
        "sensor_a",
        E.body_smooth(level=1.0, follow_s=1.0, wobble=0.1, observed=True, clip=(0, None), noise=noise),
    )
    assert "* noise" not in t
    assert E.compiled(t).spec.nodes["sensor_a"].noise[0].params["sd"] == pytest.approx(0.05)
    assert "sensor_a" in E.compiled(t).channels

    # 4. Add knobs (params), connect with knob, and test delete_param guards
    t = E.add_param(t, "effect", 1.0)
    t = E.add_param(t, "spare_knob", 2.5)
    assert E.compiled(t).params == {"effect": 1.0, "spare_knob": 2.5}

    with pytest.raises(E.EditError):
        E.add_param(t, "effect", 2.0)  # duplicate
    with pytest.raises(E.EditError):
        E.add_param(t, "load_level", 1.0)  # collides with node

    t = E.add_connection(t, "load_level", "sensor_a", "level", 2.0, knob="effect")
    assert ("load_level", "sensor_a") in E.compiled(t).edges

    # Refuses deleting a knob that is in use; allows deleting unused knob
    with pytest.raises(E.EditError, match="still used"):
        E.delete_param(t, "effect")
    t = E.delete_param(t, "spare_knob")
    assert "spare_knob" not in E.compiled(t).params

    # 5. Now strictly valid, simulates, and trains a model!
    sc = Scenario.from_string(t)
    cs = sc.validate()
    assert cs.label_node == "load_level"
    assert cs.channels == ["sensor_a"]

    df = simulate(sc, participants=15, sessions=2, seed=7, jobs=1)
    assert len(df) == 30
    res = train_evaluate(df, cs.stages, level="session", n_splits=3, seed=0)
    assert res["metrics"]["ridge"]["r2_mean"] > 0.5


# ---------------------------------------------------------------------------------------------------------------
# 4. Diagram renders cleanly on empty and partial drafts
# ---------------------------------------------------------------------------------------------------------------
def test_overview_svg_handles_blank_and_partial_drafts():
    from gui.diagram import build_overview_svg, svg_for_image

    _, cs_blank, _ = compile_draft_text(BLANK_YAML)
    svg_html = build_overview_svg(cs_blank)
    assert "No hidden factors yet" in svg_html
    assert "No measurements yet" in svg_html
    assert "Predicted target" in svg_html
    standalone = svg_for_image(svg_html)
    assert standalone.startswith("<svg") and standalone.endswith("</svg>")

    t_partial = E.add_node(BLANK_YAML, "severity", E.body_random("participant", "between01", typical=0.5))
    _, cs_partial, _ = compile_draft_text(t_partial)
    svg_partial = build_overview_svg(cs_partial, focus="severity")
    assert "severity" in svg_partial
    assert "No measurements yet" in svg_partial


# ---------------------------------------------------------------------------------------------------------------
# 5. GUI AppTest flows for Blank scenario
# ---------------------------------------------------------------------------------------------------------------
def _setup_tmp_scenarios(tmp_path: Path, monkeypatch) -> None:
    import gui.state as gs

    (tmp_path / "tovertafel_demo.yaml").write_text(
        (SCENARIOS_DIR / "tovertafel_demo.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    monkeypatch.setattr(gs, "SCENARIOS_DIR", tmp_path)


def test_gui_new_blank_scenario_build_save_and_draft_steps(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    import gui.state as gs

    _setup_tmp_scenarios(tmp_path, monkeypatch)

    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception, app.exception

    # Open New scenario dialog from sidebar: defaults to Blank scenario
    app.sidebar.button(key="sidebar_new_scenario").click().run()
    assert not app.exception, app.exception
    assert app.radio(key="new_scenario_kind").value == "Blank scenario"
    app.text_input(key="new_scenario_name").set_value("fresh_blank").run()
    app.button(key="new_scenario_go").click().run()
    assert not app.exception, app.exception

    created = tmp_path / "fresh_blank.yaml"
    assert created.exists()
    raw = yaml.safe_load(created.read_text(encoding="utf-8"))
    assert raw["name"] == "fresh_blank"
    assert raw["nodes"] == {}
    assert raw["params"] == {}
    assert "label" not in raw

    # Opened directly in Step 1 -> Build with zero errors, empty state, and sidebar draft notice
    assert app.session_state["active_step"] == "Scenario"
    assert app.session_state["scenario_mode"] == "Build"
    assert not app.error
    assert not app.sidebar.error
    assert any("Draft — finish setup in Step 1 → Build" in i.value for i in app.sidebar.info)
    assert any("Blank scenario — no variables yet" in m.value for m in app.markdown)
    assert app.button(key="btn_add_connection").disabled is True

    # Overview mode on blank draft shows readiness checklist + "Open Build to add variables →" (no Quick demo)
    app.segmented_control(key="scenario_mode").set_value("Overview").run()
    assert not app.exception and not app.error
    assert not any(b.label == "Run quick demo" for b in app.button)
    assert any(b.key == "overview_open_build" for b in app.button)

    # Steps 2-5 show friendly draft st.info + jump button (no red errors)
    for step_idx in (2, 3, 4, 5):
        app.button(key=f"pipeline_step_{step_idx}").click().run()
        assert not app.exception, (step_idx, app.exception)
        assert not app.error, (step_idx, [e.value for e in app.error])
        assert any("still a draft" in i.value for i in app.info)
        assert any(b.key == "draft_goto_build" for b in app.button)

    # Click "Open Step 1 → Build" to jump straight back to Build
    app.button(key="draft_goto_build").click().run()
    assert not app.exception
    assert app.session_state["active_step"] == "Scenario"
    assert app.session_state["scenario_mode"] == "Build"

    # Add a hidden factor (hf_target is pre-ticked because no target exists yet)
    app.button(key="btn_add_hidden").click().run()
    assert not app.exception
    assert app.checkbox(key="hf_target").value is True
    app.text_input(key="hf_name").set_value("severity").run()
    app.button(key="hf_go").click().run()
    assert not app.exception and not app.error
    assert "severity:" in app.session_state["validated_yaml"]

    # Save the in-progress scenario directly to disk
    app.button(key="btn_quick_save").click().run()
    assert not app.exception and not app.error
    assert "severity:" in created.read_text(encoding="utf-8")

    # Add a measurement (with params: {} — no 'noise' knob)
    app.button(key="btn_add_measured").click().run()
    assert not app.exception
    app.text_input(key="ms_name").set_value("grip").run()
    app.button(key="ms_go").click().run()
    assert not app.exception and not app.error

    # Add a knob via Build's Knobs section
    app.text_input(key="build_param_name").set_value("effect").run()
    app.button(key="btn_add_param").click().run()
    assert not app.exception and not app.error
    assert "effect" in Scenario.from_string(app.session_state["validated_yaml"]).params

    # Connection button is now enabled!
    assert app.button(key="btn_add_connection").disabled is False

    # Also test helper new_blank_scenario directly
    fake_state: dict = {}
    monkeypatch.setattr(gs.st, "session_state", fake_state)
    p2 = gs.new_blank_scenario("second_blank")
    assert p2 == tmp_path / "second_blank.yaml"
    assert yaml.safe_load(p2.read_text(encoding="utf-8"))["nodes"] == {}
    assert fake_state["gen_out_dir"] == "out/gui_second_blank"
    assert fake_state["param_overrides"] == {}


def test_gui_new_scenario_dialog_can_still_create_starter_template(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    _setup_tmp_scenarios(tmp_path, monkeypatch)

    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    app.sidebar.button(key="sidebar_new_scenario").click().run()
    app.radio(key="new_scenario_kind").set_value("Starter template").run()
    app.text_input(key="new_scenario_name").set_value("from_starter").run()
    app.button(key="new_scenario_go").click().run()
    assert not app.exception and not app.error

    created = tmp_path / "from_starter.yaml"
    assert created.exists()
    sc = Scenario.from_yaml(created)
    assert sc.name == "from_starter"
    assert "impairment" in sc.compiled.nodes
