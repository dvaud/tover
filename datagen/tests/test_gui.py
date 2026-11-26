"""Headless GUI checks with Streamlit's AppTest (skipped when the `gui` extra is not installed)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from gui.components.tab_train import results_headline  # noqa: E402
from gui.diagram import build_overview_svg  # noqa: E402
from sdg import Scenario  # noqa: E402
from sdg.describe import node_sentence  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "gui" / "app.py")
SCENARIOS_DIR = Path(__file__).resolve().parents[1] / "scenarios"


@pytest.fixture
def at():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    return app


_STEP_INDEX = {
    "Scenario": 1,
    "Parameters": 2,
    "Preview session": 3,
    "Generate dataset": 4,
    "Train & evaluate": 5,
}


def _goto(app, step):
    app.button(key=f"pipeline_step_{_STEP_INDEX[step]}").click().run()
    assert not app.exception, app.exception
    _assert_no_unexpected_error(app)


def _assert_no_unexpected_error(app):
    """The app turns unexpected exceptions into a friendly message; in tests that still counts as a failure."""
    from gui.app import UNEXPECTED_ERROR

    assert not any(UNEXPECTED_ERROR.split(".")[0] in e.value for e in app.error), [e.value for e in app.error]


def _yaml_mode(app):
    app.segmented_control(key="scenario_mode").select("YAML").run()
    assert not app.exception, app.exception
    _assert_no_unexpected_error(app)
    return app


def test_yaml_editor_survives_leaving_step_1(at):
    original = at.session_state["validated_yaml"]
    _yaml_mode(at)
    at.text_area(key="yaml_editor").set_value(original + "\n# my edit\n").run()
    _goto(at, "Parameters")
    assert at.session_state["yaml_draft"].endswith("# my edit\n")
    _goto(at, "Scenario")
    _yaml_mode(at)
    assert at.text_area(key="yaml_editor").value.endswith("# my edit\n")


def test_no_false_dirty_warning_after_navigation(at):
    _goto(at, "Parameters")
    assert not any("Unapplied YAML edits" in c.value for c in at.sidebar.caption)


def test_reload_resets_parameter_widgets(at):
    _goto(at, "Parameters")
    name = next(iter(at.session_state["param_overrides"]))
    default = at.session_state["param_overrides"][name]
    slider_key = next(w.key for w in at.slider if (w.key or "").startswith("param_slider_") and w.key.endswith(f"_{name}"))
    at.slider(key=slider_key).set_value(default + 1.0).run()
    assert at.session_state["param_overrides"][name] == pytest.approx(default + 1.0)
    at.sidebar.button(key="sidebar_reload_scenario").click().run()
    assert at.session_state["param_overrides"][name] == pytest.approx(default)
    assert at.slider(key=slider_key).value == pytest.approx(default)


def test_invalid_yaml_shows_issues_not_a_traceback(at):
    original = at.session_state["validated_yaml"]
    _yaml_mode(at)
    at.text_area(key="yaml_editor").set_value("name: broken\nnodes: {}\n").run()
    at.button(key="yaml_validate_apply").click().run()
    assert not at.exception
    _assert_no_unexpected_error(at)
    assert any("Your draft has" in e.value and "last valid version is still active" in e.value for e in at.error)
    assert at.session_state["yaml_draft_issues"]
    assert any(m.value.startswith("- **") for m in at.markdown)
    assert at.session_state["validated_yaml"] == original
    _goto(at, "Parameters")
    assert not at.error


@pytest.mark.parametrize("scenario_file", ["tovertafel_demo.yaml", "machine_wear.yaml"])
def test_all_five_steps_generate_and_train(at, scenario_file, tmp_path):
    sel = at.selectbox(key="sidebar_scenario_select")
    sel.set_value(next(o for o in sel.options if o.endswith(scenario_file))).run()
    for step in ["Scenario", "Parameters", "Preview session", "Generate dataset"]:
        _goto(at, step)
        assert not at.error, [e.value for e in at.error]
    next(t for t in at.text_input if "out" in (t.value or "")).set_value(str(tmp_path / "run"))
    for n in at.number_input:
        if "articipant" in n.label:
            n.set_value(6)
        elif n.label.lower().startswith("sessions"):
            n.set_value(2)
    next(b for b in at.button if b.label == "Generate dataset").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert (tmp_path / "run" / "features.parquet").exists()
    assert any("Dataset:" in c.value for c in at.sidebar.caption)  # the checklist sees the new dataset at once
    assert not any("already holds a dataset" in c.value for c in at.caption)  # no false overwrite warning
    _goto(at, "Train & evaluate")
    assert not at.error, [e.value for e in at.error]
    assert at.dataframe  # metrics table rendered
    assert any("R² =" in m.value for m in at.markdown)


def test_reapplying_unchanged_yaml_keeps_population_settings(at):
    at.session_state["pop_participants"] = 77
    at.session_state["gen_out_dir"] = "out/custom"
    _yaml_mode(at)
    at.text_area(key="yaml_editor").set_value(at.session_state["validated_yaml"] + "\n# comment only\n").run()
    at.button(key="yaml_validate_apply").click().run()
    assert not at.exception and not at.error
    assert at.session_state["pop_participants"] == 77
    assert at.session_state["gen_out_dir"] == "out/custom"


@pytest.mark.parametrize("scenario_file", ["tovertafel_demo.yaml", "machine_wear.yaml"])
def test_quick_demo_runs_and_shows_results(at, scenario_file):
    sel = at.selectbox(key="sidebar_scenario_select")
    sel.set_value(next(o for o in sel.options if o.endswith(scenario_file))).run()
    assert not at.exception
    next(b for b in at.button if b.label == "Run quick demo").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert at.session_state["active_step"] == "Train & evaluate"
    ds = at.session_state["dataset"]
    assert ds is not None and ds.get("is_quick_demo") is True
    assert len(ds["df"]) == 100 * 3
    assert at.dataframe
    assert any("R² =" in m.value and "right stage" in m.value for m in at.markdown)


def test_reset_population_and_reload_reset_population_widgets(at):
    """Regression test for bug 8a: Reset population & Reload from disk must reset Step 2 inputs."""
    _goto(at, "Parameters")
    default_p = at.session_state["pop_participants"]
    default_s = at.session_state["pop_sessions"]

    at.number_input(key="pop_participants_input").set_value(42).run()
    at.number_input(key="pop_sessions_input").set_value(7).run()
    assert at.session_state["pop_participants"] == 42
    assert at.session_state["pop_sessions"] == 7

    next(b for b in at.button if b.label == "Reset population to scenario defaults").click().run()
    assert not at.exception
    assert at.session_state["pop_participants"] == default_p
    assert at.session_state["pop_sessions"] == default_s
    assert at.number_input(key="pop_participants_input").value == default_p
    assert at.number_input(key="pop_sessions_input").value == default_s

    # Edit again and reload from disk while still on Step 2
    at.number_input(key="pop_participants_input").set_value(55).run()
    at.number_input(key="pop_sessions_input").set_value(9).run()
    at.sidebar.button(key="sidebar_reload_scenario").click().run()
    assert not at.exception
    assert at.session_state["pop_participants"] == default_p
    assert at.session_state["pop_sessions"] == default_s
    assert at.number_input(key="pop_participants_input").value == default_p
    assert at.number_input(key="pop_sessions_input").value == default_s


def test_yaml_param_default_change_updates_unchanged_override_only(at):
    """Regression test for bug 8b: editing YAML param default takes effect unless user overrode it."""
    # Override 'effect' on Step 2, leave 'noise' at its default (1.0)
    _goto(at, "Parameters")
    effect_slider = next(
        w.key for w in at.slider if (w.key or "").startswith("param_slider_") and w.key.endswith("_effect")
    )
    at.slider(key=effect_slider).set_value(2.25).run()
    assert at.session_state["param_overrides"]["effect"] == pytest.approx(2.25)

    # Go to Step 1 → YAML and change the YAML default for 'noise' from 1.0 to 2.5
    _goto(at, "Scenario")
    _yaml_mode(at)
    yaml_text = at.session_state["validated_yaml"]
    updated_yaml = re.sub(r"(\bnoise:\s*)1\.0\b", r"\g<1>2.5", yaml_text, count=1)
    assert updated_yaml != yaml_text
    at.text_area(key="yaml_editor").set_value(updated_yaml).run()
    at.button(key="yaml_validate_apply").click().run()
    assert not at.exception and not at.error

    # 'noise' was not overridden by the user, so it takes the new YAML default (2.5)
    assert at.session_state["param_overrides"]["noise"] == pytest.approx(2.5)
    # 'effect' WAS overridden by the user, so it stays at 2.25
    assert at.session_state["param_overrides"]["effect"] == pytest.approx(2.25)


def test_preview_opens_on_first_60_seconds(at):
    _goto(at, "Preview session")
    assert not at.exception
    lo, hi = at.session_state["preview_window_slider"]
    assert lo == pytest.approx(0.0)
    assert hi == pytest.approx(60.0)


def test_parameters_show_descriptions_and_plain_session_length(at):
    _goto(at, "Parameters")
    assert not at.exception
    # each knob's description sits in its own slider label, so it can't be mistaken for the next knob's
    noise_slider = next(w for w in at.slider if (w.key or "").endswith("_noise"))
    assert "scales all measurement noise" in noise_slider.label
    assert not any("benchmark" in b.label.lower() for b in at.button)
    assert any("random between 10 and 30 minutes" in m.value for m in at.markdown)


def test_diagram_focus_highlights_and_explains_node(at):
    sc = Scenario.from_string(at.session_state["validated_yaml"])
    expected_hidden = node_sentence(sc.compiled, "severity_now")
    at.pills(key="diagram_focus_hidden").select("severity_now").run()
    assert not at.exception
    _assert_no_unexpected_error(at)
    assert at.session_state["diagram_focus_node"] == "severity_now"
    assert any(expected_hidden in m.value for m in at.markdown)

    expected_measured = node_sentence(sc.compiled, "hesitation")
    at.pills(key="diagram_focus_measured").select("hesitation").run()
    assert not at.exception
    _assert_no_unexpected_error(at)
    assert at.session_state["diagram_focus_node"] == "hesitation"
    assert at.session_state["diagram_focus_hidden"] is None
    assert any(expected_measured in m.value for m in at.markdown)


@pytest.mark.parametrize("scenario_file", ["tovertafel_demo.yaml", "machine_wear.yaml"])
def test_overview_svg_renders_for_both_scenarios(scenario_file):
    sc = Scenario.from_yaml(SCENARIOS_DIR / scenario_file)
    cs = sc.compiled
    svg_all = build_overview_svg(cs, focus=None)
    assert "<svg" in svg_all and cs.label_node in svg_all and cs.channels[0] in svg_all
    svg_focus = build_overview_svg(cs, focus=cs.label_node)
    assert 'opacity="0.18"' in svg_focus or 'opacity="0.16"' in svg_focus


def test_results_headline_bands():
    def _res(r2: float, bal: float, level: str = "session"):
        return {
            "level": level,
            "metrics": {"ridge": {"r2_mean": r2, "balanced_accuracy": bal}},
        }

    h1, n1 = results_headline(_res(0.18, 0.42), "wear")
    assert "weakly" in h1 and "42%" in h1 and n1 is None

    h2, n2 = results_headline(_res(0.45, 0.61), "wear")
    assert "moderately well" in h2 and n2 is None

    h3, n3 = results_headline(_res(0.83, 0.78), "severity_now")
    assert "well" in h3 and "0.83" in h3 and "78%" in h3 and "sessions" in h3 and n3 is None

    h4, n4 = results_headline(_res(0.92, 0.89, level="participant"), "severity_now")
    assert "very high" in h4 and "participants" in h4 and n4 is not None and "synthetic data" in n4


def test_results_headline_matches_cli_for_negative_r2_and_small_data():
    """Bug: a negative R² was called 'weakly', and the small-data warning `sdg train` gives was missing."""
    res = {"level": "session", "n_participants": 12, "stages": [("a", 1), ("b", 2), ("c", 3)],
           "metrics": {"ridge": {"r2_mean": -0.4, "balanced_accuracy": 0.4}}}
    h, note = results_headline(res, "wear")
    assert "no better than guessing the average" in h and "weakly" not in h
    assert "guessing would give 33%" in h
    assert note is not None and "Only 12 participants" in note
    res["n_participants"] = 5
    assert "Too little data" in results_headline(res, "wear")[1]


def test_sidebar_status_lines_are_separate_lines(at):
    """Active dataset status uses markdown line breaks (not collapsed onto one line) without duplicating scenario validity."""
    assert not any("Scenario valid" in c.value for c in at.sidebar.caption)
    assert any("No dataset yet" in c.value for c in at.sidebar.caption)
    next(b for b in at.button if b.label == "Run quick demo").click().run()
    status = next(c.value for c in at.sidebar.caption if "Quick demo:" in c.value)
    assert "  \n" in status


def test_pipeline_ribbon_highlights_something_on_every_step(at):
    from gui.state import MENTAL_MODEL_STAGES, PIPELINE_STEPS

    for step, _ in PIPELINE_STEPS:
        assert any(step in owners for _, owners in MENTAL_MODEL_STAGES), step


def test_state_bands_size_per_track_so_a_single_track_is_visible():
    """Bug: a single hidden-state track had a fixed 75 px height, which Streamlit's autosize squeezed to nothing."""
    import altair as alt
    import pandas as pd

    from gui.charts import categorical_bands_chart, event_timeline_chart

    runs = pd.DataFrame({"t_start": [0.0, 5.0], "t_end": [5.0, 9.0], "state": ["a", "b"], "duration_s": [5.0, 4.0]})
    for chart in (categorical_bands_chart(runs, None, ["a", "b"], x_domain=(0.0, 9.0)),
                  categorical_bands_chart(runs, runs, ["a", "b"]),
                  event_timeline_chart(pd.DataFrame({"t": [1.0]}), pd.DataFrame({"t": [1.0]}), "ev")):
        assert isinstance(chart.height, alt.Step)
    spec = categorical_bands_chart(runs, None, ["a", "b"], x_domain=(0.0, 9.0)).to_dict()
    assert spec["encoding"]["x"]["scale"]["domain"] == [0.0, 9.0]


def test_train_step_drops_sessions_without_a_target(tmp_path, monkeypatch):
    """Bug: a real-data feature table with some empty labels crashed training ('Input y contains NaN')."""
    import gui.state as gs
    from sdg import simulate

    sc = Scenario.from_yaml(SCENARIOS_DIR / "machine_wear.yaml")
    out = tmp_path / "out" / "real"
    df = simulate(sc, participants=12, sessions=2, seed=1, jobs=1, out=out)
    df.loc[df.index[:5], "label"] = float("nan")
    df.to_parquet(out / "features.parquet")
    monkeypatch.setattr(gs, "OUT_DIR", tmp_path / "out")
    app = AppTest.from_file(APP, default_timeout=60).run()
    _goto(app, "Train & evaluate")
    assert not app.error, [e.value for e in app.error]
    assert any("5 session(s) without a target value are left out" in c.value for c in app.caption)
    assert any("R² =" in m.value for m in app.markdown)


def test_diagram_is_a_standalone_svg_for_st_image():
    # st.html / markdown strip inline <svg> and data-URI images, so the diagram must be handed to st.image as SVG
    from gui.diagram import build_overview_svg, svg_for_image
    from sdg import Scenario

    cs = Scenario.from_yaml(Path(APP).parents[1] / "scenarios" / "machine_wear.yaml").compiled
    svg = svg_for_image(build_overview_svg(cs))
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert 'fill="#f8fafc"' in svg.split(">", 2)[1]  # light background painted inside the SVG
    assert all(name in svg for name in cs.channels)
    src = (Path(APP).parent / "components" / "tab_scenario.py").read_text()
    assert re.search(r"st\.image\(\s*svg_for_image\(", src)


# ---- Step 1 → Build -------------------------------------------------------------------------------------------
def _build(app):
    app.session_state["scenario_mode"] = "Build"
    app.run()
    assert not app.exception, app.exception
    return app


@pytest.mark.parametrize("scenario_file", ["tovertafel_demo.yaml", "machine_wear.yaml"])
def test_build_view_shows_every_item(at, scenario_file):
    if scenario_file != "tovertafel_demo.yaml":
        sel = at.sidebar.selectbox(key="sidebar_scenario_select")
        sel.set_value(next(o for o in sel.options if o.endswith(scenario_file))).run()
    _build(at)
    sc = Scenario.from_string(at.session_state["validated_yaml"])
    for name in sc.compiled.nodes:
        at.button(key=f"build_item_{name}").click().run()
        assert not at.exception, (name, at.exception)


def test_build_add_hidden_factor_connect_undo_redo(at):
    _build(at)
    at.button(key="btn_add_hidden").click().run()
    at.text_input(key="hf_name").set_value("motivation").run()
    assert any("motivation" in s.value for s in at.success)  # the preview sentence
    at.button(key="hf_go").click().run()
    assert not at.exception
    assert at.session_state["build_selected"] == "motivation"
    assert "motivation:" in at.session_state["validated_yaml"]

    at.button(key="btn_add_connection").click().run()
    at.selectbox(key="cn_tgt").set_value("engagement").run()
    src = next(s for s in at.selectbox if (s.key or "").startswith("cn_src_"))
    src.set_value(next(o for o in src.options if o.startswith("motivation"))).run()
    assert any("goes **up by 0.1**" in i.value for i in at.info)
    at.button(key="cn_go").click().run()
    assert not at.exception
    sc = Scenario.from_string(at.session_state["validated_yaml"])
    assert ("motivation", "engagement") in sc.compiled.edges
    assert not sc.compiled.warnings  # it is used now, so no "unused hidden factor" warning

    at.button(key="btn_undo").click().run()
    assert ("motivation", "engagement") not in Scenario.from_string(at.session_state["validated_yaml"]).compiled.edges
    at.button(key="btn_redo").click().run()
    assert ("motivation", "engagement") in Scenario.from_string(at.session_state["validated_yaml"]).compiled.edges


def test_build_remove_connection_shows_change_first(at):
    _build(at)
    at.button(key="build_item_hesitation").click().run()
    at.button(key="rm_severity_now_hesitation").click().run()
    assert any(c.value.startswith("before:") for c in at.code)
    assert ("severity_now", "hesitation") in Scenario.from_string(at.session_state["validated_yaml"]).compiled.edges
    at.button(key="rmc_go").click().run()
    assert not at.exception
    assert ("severity_now", "hesitation") not in Scenario.from_string(
        at.session_state["validated_yaml"]).compiled.edges


def test_build_refused_removal_explains_instead_of_failing(at):
    _build(at)
    at.button(key="build_item_hand_speed").click().run()
    at.button(key="rm_hesitation_hand_speed").click().run()
    assert not at.exception
    assert any("can't be removed automatically" in w.value for w in at.warning)


def test_build_settings_rename_and_delete(at):
    _build(at)
    at.button(key="build_item_alertness").click().run()
    at.text_input(key="set_alertness_name").set_value("vigilance")
    at.button(key="FormSubmitter:set_alertness_form-Apply").click().run()
    assert not at.exception
    sc = Scenario.from_string(at.session_state["validated_yaml"])
    assert "vigilance" in sc.compiled.nodes and "alertness" not in sc.compiled.nodes
    at.button(key="set_vigilance_delete").click().run()
    assert "vigilance" not in Scenario.from_string(at.session_state["validated_yaml"]).compiled.nodes


def test_build_add_measurement_then_save_as_new_file(tmp_path, monkeypatch):
    import gui.state as gs

    (tmp_path / "tovertafel_demo.yaml").write_text((SCENARIOS_DIR / "tovertafel_demo.yaml").read_text())
    monkeypatch.setattr(gs, "SCENARIOS_DIR", tmp_path)
    app = AppTest.from_file(APP, default_timeout=60).run()
    _build(app)
    app.button(key="btn_add_measured").click().run()
    app.text_input(key="ms_name").set_value("grip").run()
    app.button(key="ms_go").click().run()
    assert not app.exception
    assert "grip__mean" in Scenario.from_string(app.session_state["validated_yaml"]).compiled.feature_names()
    app.text_input(key="save_file_name").set_value("my_demo")
    app.button(key="btn_save").click().run()
    assert not app.exception
    saved = tmp_path / "my_demo.yaml"
    assert saved.exists() and "grip:" in saved.read_text()
    assert Scenario.from_yaml(saved).name == "my_demo"
    assert (tmp_path / "tovertafel_demo.yaml").read_text() == (SCENARIOS_DIR / "tovertafel_demo.yaml").read_text()
    assert app.session_state["selected_scenario_path"] == str(saved)


def test_unexpected_error_is_friendly_not_a_traceback(monkeypatch):
    import gui.components.tab_parameters as tp
    from gui.app import UNEXPECTED_ERROR

    def boom(*_args):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(tp, "render_parameters_tab", boom)
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.button(key="pipeline_step_2").click().run()
    assert not app.exception
    assert any(e.value.startswith(UNEXPECTED_ERROR) and "kaboom" in e.value for e in app.error)
    app.button(key="pipeline_step_1").click().run()  # the rest of the app still works
    assert not app.exception and not app.error
