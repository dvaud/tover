"""End-to-end regression tests for UI layout, logical flow, and click-to-expectation fixes."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "gui" / "app.py")
SCENARIOS_DIR = Path(__file__).resolve().parents[1] / "scenarios"


@pytest.fixture
def at():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception, app.exception
    return app


def test_quick_demo_has_no_false_stale_warning_across_all_steps(at):
    next(b for b in at.button if b.label == "Run quick demo").click().run()
    assert not at.exception and not at.error
    assert at.session_state["active_step"] == "Train & evaluate"

    # Step 5: no false mismatch warning right after quick demo
    assert not any("does not match your current scenario" in w.value for w in at.warning)

    # Step 4: shows friendly info about quick demo, NOT an alarming stale-settings warning
    at.button(key="pipeline_step_4").click().run()
    assert not any("Settings changed since this dataset was generated" in w.value for w in at.warning)
    assert any("quick demo" in i.value.lower() for i in at.info)

    # Step 2: no false mismatch warning
    at.button(key="pipeline_step_2").click().run()
    assert not any("out of date" in w.value.lower() for w in at.warning)


def test_step4_and_step5_settings_persist_across_step_switches(at):
    # Run quick demo so Step 5 has a dataset
    next(b for b in at.button if b.label == "Run quick demo").click().run()
    assert at.session_state["active_step"] == "Train & evaluate"

    # Change Step 5 settings
    at.selectbox(key="train_inspect_model_input").set_value("linear").run()
    at.radio(key="train_level_input").set_value("participant").run()
    at.number_input(key="train_n_splits_input").set_value(3).run()

    # Visit Step 4 and change export/worker preferences
    at.button(key="pipeline_step_4").click().run()
    at.checkbox(key="gen_write_csv_input").set_value(True).run()
    at.number_input(key="gen_save_raw_input").set_value(7).run()
    at.number_input(key="gen_jobs_input").set_value(1).run()

    # Visit Step 2 and change population/seed
    at.button(key="pipeline_step_2").click().run()
    at.number_input(key="pop_participants_input").set_value(80).run()
    at.number_input(key="pop_seed_input").set_value(77).run()

    # Return to Step 4: export/worker settings persisted AND Step 2 population/seed synced
    at.button(key="pipeline_step_4").click().run()
    assert at.checkbox(key="gen_write_csv_input").value is True
    assert at.number_input(key="gen_save_raw_input").value == 7
    assert at.number_input(key="gen_jobs_input").value == 1
    assert at.number_input(key="gen_participants_input").value == 80
    assert at.number_input(key="gen_seed_input").value == 77

    # Return to Step 5: evaluation settings persisted
    at.button(key="pipeline_step_5").click().run()
    assert at.selectbox(key="train_inspect_model_input").value == "linear"
    assert at.radio(key="train_level_input").value == "participant"
    assert at.number_input(key="train_n_splits_input").value == 3


def test_build_remove_button_disables_for_non_simplifiable_and_labels_simplify_for_states(at):
    at.segmented_control(key="scenario_mode").set_value("Build").run()
    at.button(key="build_item_hand_speed").click().run()
    assert not at.exception

    # hesitation is a categorical state source in where(...) -> labelled "Simplify…" and enabled
    btn_hes = at.button(key="rm_hesitation_hand_speed")
    assert btn_hes.label == "Simplify…"
    assert btn_hes.disabled is False

    # Inject a non-simplifiable numeric formula (where on numeric) -> Remove is disabled instead of a dead-end modal
    yaml_text = at.session_state["validated_yaml"].replace(
        'expr: "clip(severity + decline_per_month * days / 30, 0, 1)"',
        'expr: "where(severity > 0.5, 0.8, 0.2)"',
        1,
    )
    at.session_state["validated_yaml"] = yaml_text
    at.session_state["yaml_draft"] = yaml_text
    at.run()
    at.button(key="build_item_severity_now").click().run()
    btn_sev = at.button(key="rm_severity_severity_now")
    assert btn_sev.label == "Remove"
    assert btn_sev.disabled is True


def test_step2_empty_knobs_links_to_build(at):
    # Strip params from the active scenario
    import yaml

    raw = yaml.safe_load(at.session_state["validated_yaml"])
    raw["params"] = {}
    # Replace param usages so the scenario compiles cleanly without params
    txt = at.session_state["validated_yaml"]
    for p in ("noise", "effect", "individual"):
        txt = txt.replace(f"* {p}", "* 1").replace(f"*{p}", "*1")
    lines = []
    skip = False
    for line in txt.splitlines():
        if line.startswith("params:"):
            lines.append("params: {}")
            skip = True
            continue
        if skip and (line.startswith("  ") or not line.strip()):
            continue
        skip = False
        lines.append(line)
    no_params_yaml = "\n".join(lines) + "\n"

    at.session_state["validated_yaml"] = no_params_yaml
    at.session_state["yaml_draft"] = no_params_yaml
    at.session_state["param_overrides"] = {}
    at.session_state["applied_param_defaults"] = {}
    at.button(key="pipeline_step_2").click().run()
    assert not at.exception and not at.error

    assert any("Step 1 → Build" in i.value for i in at.info)
    at.button(key="param_goto_build_knobs").click().run()
    assert not at.exception
    assert at.session_state["active_step"] == "Scenario"
    assert at.session_state["scenario_mode"] == "Build"


def test_forward_flow_buttons_advance_step_by_step(at):
    assert at.session_state["active_step"] == "Scenario"

    at.button(key="overview_next_parameters").click().run()
    assert at.session_state["active_step"] == "Parameters"

    at.button(key="param_next_preview").click().run()
    assert at.session_state["active_step"] == "Preview session"

    at.button(key="preview_next_generate").click().run()
    assert at.session_state["active_step"] == "Generate dataset"
