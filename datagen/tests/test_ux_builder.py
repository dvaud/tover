"""UX tests for the No-Code Scenario Builder (Step 1 -> Build) using Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from sdg import Scenario  # noqa: E402
from sdg import edit as E  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "gui" / "app.py")
SCENARIOS_DIR = Path(__file__).resolve().parents[1] / "scenarios"


@pytest.fixture
def build_app():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception, app.exception
    app.session_state["scenario_mode"] = "Build"
    app.run()
    assert not app.exception, app.exception
    return app


def test_unblock_beta_factor_with_make_calculated_button(build_app):
    build_app.button(key="build_item_severity").click().run()
    assert not build_app.exception
    btn = build_app.button(key="make_calc_severity")
    assert btn.label == "Let other things change it"
    btn.click().run()
    assert not build_app.exception
    cs = Scenario.from_string(build_app.session_state["validated_yaml"]).compiled
    assert cs.nodes["severity"].type == "formula"
    assert "severity_base" in cs.nodes
    assert build_app.button(key="add_in_severity") is not None

    # Undo restores original random beta node
    build_app.button(key="btn_undo").click().run()
    cs_after = Scenario.from_string(build_app.session_state["validated_yaml"]).compiled
    assert cs_after.nodes["severity"].type == "random"
    assert "severity_base" not in cs_after.nodes


def test_atomic_target_dialog_switches_to_clipped_node_without_deadlock(build_app):
    # baseline_rt_ms has clip [400, 1000] while current stages end at 1.0
    build_app.button(key="build_item_baseline_rt_ms").click().run()
    build_app.button(key="set_baseline_rt_ms_target").click().run()
    assert not build_app.exception
    assert any("Typically" in i.value for i in build_app.info)
    build_app.button(key="tgt_go").click().run()
    assert not build_app.exception and not build_app.error
    cs = Scenario.from_string(build_app.session_state["validated_yaml"]).compiled
    assert cs.label_node == "baseline_rt_ms"
    assert cs.stages[-1][1] >= 1000.0


def test_add_hidden_factor_as_target_with_wide_clip_succeeds(build_app):
    build_app.button(key="btn_add_hidden").click().run()
    build_app.text_input(key="hf_name").set_value("stress_score").run()
    build_app.checkbox(key="hf_lo_on").set_value(True).run()
    build_app.checkbox(key="hf_hi_on").set_value(True).run()
    build_app.number_input(key="hf_hi").set_value(10.0).run()
    build_app.checkbox(key="hf_target").set_value(True).run()
    assert not build_app.exception
    build_app.button(key="hf_go").click().run()
    assert not build_app.exception and not build_app.error
    cs = Scenario.from_string(build_app.session_state["validated_yaml"]).compiled
    assert cs.label_node == "stress_score"
    assert cs.stages[-1][1] >= 10.0


def test_edit_existing_connection_replaces_effect_without_duplicating(build_app):
    build_app.button(key="build_item_engagement").click().run()
    chg = next(b for b in build_app.button if (b.key or "").startswith("chg_fatigue_engagement_"))
    assert chg.label == "Change"
    chg.click().run()
    assert not build_app.exception
    assert build_app.button(key="ecn_go").label == "Replace effect"
    amt = next(n for n in build_app.number_input if (n.key or "").startswith("ecn_engagement_level_fatigue_amt_"))
    assert amt.value == pytest.approx(0.2)
    amt.set_value(0.45).run()
    build_app.button(key="ecn_go").click().run()
    assert not build_app.exception
    sc = Scenario.from_string(build_app.session_state["validated_yaml"])
    mean_expr = sc.spec.nodes["engagement"].mean
    assert "- 0.45*fatigue" in mean_expr
    assert mean_expr.count("fatigue") == 1


def test_add_connection_dialog_explains_excluded_sources(build_app):
    build_app.button(key="btn_add_connection").click().run()
    build_app.selectbox(key="cn_tgt").set_value("severity_now").run()
    assert not build_app.exception
    exp = next((e for e in build_app.expander if "Not available (why?)" in e.label), None)
    assert exp is not None
    assert any("fatigue_rate" in m.value and "loop" in m.value for m in build_app.markdown)


def test_friendly_settings_and_apply_button_labels(build_app):
    # Check consistent Apply labels
    build_app.button(key="build_item_baseline_rt_ms").click().run()
    assert any(b.label == "Apply" for b in build_app.button)
    assert not any(b.label == "Save changes" for b in build_app.button)
    assert build_app.number_input(key="set_baseline_rt_ms_fs_mean").value == pytest.approx(650.0)
    assert build_app.text_input(key="set_baseline_rt_ms_fs_ro_sd").disabled is True
    assert any("Set by a formula — edit under Formulas" in c.value for c in build_app.caption)

    build_app.number_input(key="set_baseline_rt_ms_fs_mean").set_value(720.0)
    build_app.button(key="FormSubmitter:set_baseline_rt_ms_form-Apply").click().run()
    assert not build_app.exception
    sc = Scenario.from_string(build_app.session_state["validated_yaml"])
    assert sc.spec.nodes["baseline_rt_ms"].dist.params["mean"] == pytest.approx(720.0)

    # Target stages button is Apply stages; Noise tab button is Apply noise
    build_app.button(key="build_item_severity_now").click().run()
    assert build_app.button(key="set_severity_now_save_stages").label == "Apply stages"
    build_app.button(key="build_item_hand_speed").click().run()
    assert build_app.button(key="nz_hand_speed_save").label == "Apply noise"


def test_prechecked_delete_jump_to_formulas_and_state_simplification(build_app):
    # attention is used in where(...) in engagement & stimulus -> pre-checked before clicking!
    build_app.button(key="build_item_attention").click().run()
    assert not build_app.exception
    assert any("can't be deleted automatically" in w.value for w in build_app.warning)
    jump = build_app.button(key="set_attention_goto_fx_engagement")
    assert jump.label == "Go to engagement → Formulas"
    jump.click().run()
    assert not build_app.exception
    assert build_app.session_state["build_selected"] == "engagement"
    assert build_app.session_state.get("build_tabs_engagement") == "Formulas"

    # Go back to attention and delete by assuming 'focused'
    build_app.button(key="build_item_attention").click().run()
    build_app.button(key="set_attention_del_state").click().run()
    assert not build_app.exception
    cs = Scenario.from_string(build_app.session_state["validated_yaml"]).compiled
    assert "attention" not in cs.nodes


def test_inputs_shows_formula_excerpt_and_remove_dialog_simplifies_state(build_app):
    build_app.button(key="build_item_hand_speed").click().run()
    assert any("where(hesitation == 'moving'" in m.value for m in build_app.markdown)
    assert not any("used in the formula for level" in m.value for m in build_app.markdown)
    assert build_app.button(key="goto_fx_in_hesitation_hand_speed").label == "Go to hand_speed → Formulas"

    # Open Remove dialog for hesitation -> hand_speed and simplify assuming 'moving'
    build_app.button(key="rm_hesitation_hand_speed").click().run()
    assert not build_app.exception
    assert any("can't be removed automatically" in w.value for w in build_app.warning)
    build_app.button(key="rmc_simplify_go").click().run()
    assert not build_app.exception
    cs = Scenario.from_string(build_app.session_state["validated_yaml"]).compiled
    assert ("hesitation", "hand_speed") not in cs.edges


def test_save_toolbar_split_and_overwrite_guard(tmp_path, monkeypatch):
    import gui.state as gs

    (tmp_path / "tovertafel_demo.yaml").write_text((SCENARIOS_DIR / "tovertafel_demo.yaml").read_text())
    monkeypatch.setattr(gs, "SCENARIOS_DIR", tmp_path)
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.session_state["scenario_mode"] = "Build"
    app.run()

    # Shipped scenario: quick Save is hidden (replaced by Save copy…); Save copy… targeting shipped file requires overwrite checkbox
    assert not any(b.key == "btn_quick_save" for b in app.button)
    app.text_input(key="save_file_name").set_value("tovertafel_demo").run()
    assert app.checkbox(key="save_overwrite").value is False
    app.button(key="btn_save").click().run()
    assert any("already exists" in e.value for e in app.error)

    # Save as new user file -> then edit -> one-click Save is enabled and writes directly
    app.text_input(key="save_file_name").set_value("user_copy").run()
    app.button(key="btn_save").click().run()
    assert not app.exception and not app.error
    saved = tmp_path / "user_copy.yaml"
    assert saved.exists()
    assert app.button(key="btn_quick_save").disabled is True  # no unsaved changes yet

    # Make an edit -> quick Save becomes enabled
    new_text = E.add_node(app.session_state["validated_yaml"], "extra_fac", E.body_random("participant", "around"))
    app.session_state["validated_yaml"] = new_text
    app.session_state["yaml_draft"] = new_text
    app.run()
    assert app.button(key="btn_quick_save").disabled is False
    app.button(key="btn_quick_save").click().run()
    assert not app.exception and not app.error
    assert "extra_fac:" in saved.read_text()


def test_yaml_draft_banner_apply_and_discard(build_app):
    orig = build_app.session_state["validated_yaml"]
    draft = orig + "\n# user yaml edit\n"
    build_app.session_state["yaml_draft"] = draft
    build_app.session_state["yaml_draft_issues"] = [("nodes.x", "old stale error")]
    build_app.run()
    # Single unified Step 1 banner in main view (no duplicated second banner in Build)
    assert len([b for b in build_app.main.button if b.label == "Discard draft"]) == 1
    assert build_app.button(key="step1_apply_yaml_draft").label == "Apply YAML draft"
    assert build_app.button(key="step1_discard_draft").label == "Discard draft"
    assert build_app.button(key="step1_open_yaml").label == "Open YAML"

    # Discard draft clears both yaml_draft and stale yaml_draft_issues
    build_app.button(key="step1_discard_draft").click().run()
    assert build_app.session_state["yaml_draft"] == orig
    assert not build_app.session_state.get("yaml_draft_issues")

    # Apply valid YAML draft
    build_app.session_state["yaml_draft"] = draft
    build_app.run()
    build_app.button(key="step1_apply_yaml_draft").click().run()
    assert not build_app.exception
    assert build_app.session_state["validated_yaml"] == draft
    assert build_app.session_state["yaml_draft"] == draft


def test_add_connection_can_multiply_and_change_reopens_as_multiply(build_app):
    build_app.button(key="btn_add_connection").click().run()
    build_app.selectbox(key="cn_tgt").set_value("engagement").run()
    src_box = build_app.selectbox(key="cn_src_engagement_level")
    src_box.select_index(list(src_box.options).index("severity  (hidden factor)")).run()
    assert not build_app.exception
    effect = build_app.segmented_control(key="cn_dir_m")
    assert list(effect.options) == ["Increases it", "Decreases it", "Multiplies it"]
    effect.set_value("Multiplies it").run()
    build_app.number_input(key="cn_mul_factor").set_value(1.5).run()
    assert any("multiplied by 1.5×" in i.value for i in build_app.info)
    build_app.button(key="cn_go").click().run()
    assert not build_app.exception
    mean_expr = Scenario.from_string(build_app.session_state["validated_yaml"]).spec.nodes["engagement"].mean
    assert mean_expr.endswith("* exp(0.4055*severity)")

    # its Change button reopens the form on "Multiplies it" with the same factor
    build_app.button(key="build_item_engagement").click().run()
    next(b for b in build_app.button if (b.key or "").startswith("chg_severity_engagement_")).click().run()
    assert not build_app.exception
    p = "ecn_engagement_level_severity_"
    assert build_app.segmented_control(key=f"{p}dir_m").value == "Multiplies it"
    assert build_app.number_input(key=f"{p}mul_factor").value == pytest.approx(1.5, abs=1e-3)
