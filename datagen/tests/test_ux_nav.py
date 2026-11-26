"""Tests for Wave 2 UX improvements: navigation, unsaved-changes guard, safe YAML, provenance, overview, diagram."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import gui.state as gs  # noqa: E402
from gui.app import UNEXPECTED_ERROR  # noqa: E402
from gui.diagram import build_overview_svg, svg_for_image  # noqa: E402
from sdg import Scenario  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "gui" / "app.py")
SCENARIOS_DIR = Path(__file__).resolve().parents[1] / "scenarios"


@pytest.fixture
def at():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception, app.exception
    return app


def _make_unsaved_edit(app: AppTest) -> str:
    """Apply a clean, valid edit via YAML mode so has_unsaved_changes() is True and undo_stack is non-empty."""
    app.segmented_control(key="scenario_mode").set_value("YAML").run()
    assert not app.exception, app.exception
    original = app.session_state["validated_yaml"]
    edited = original + "\n# user comment edit\n"
    app.text_area(key="yaml_editor").set_value(edited).run()
    app.button(key="yaml_validate_apply").click().run()
    assert not app.exception, app.exception
    assert app.session_state["validated_yaml"] == edited
    return edited


def _all_text(app: AppTest) -> str:
    parts = (
        [m.value for m in app.markdown]
        + [c.value for c in app.caption]
        + [e.value for e in app.error]
        + [w.value for w in app.warning]
        + [i.value for i in app.info]
        + [s.value for s in app.success]
    )
    return "\n".join(parts)


# ---------------------------------------------------------------------------------------------------------------
# 1. Guard against silently losing unsaved work & sidebar badge
# ---------------------------------------------------------------------------------------------------------------
def test_unexpected_error_does_not_suggest_reload():
    assert "Reload file from disk" not in UNEXPECTED_ERROR
    assert "Undo" in UNEXPECTED_ERROR


def test_unsaved_guard_on_switch_cancel_and_discard(at):
    edited = _make_unsaved_edit(at)
    orig_path = at.session_state["selected_scenario_path"]
    assert len(at.session_state["undo_stack"]) == 1
    assert any(":orange-badge[" in s.value and "Unsaved" in s.value for s in at.sidebar.success)

    sel = at.sidebar.selectbox(key="sidebar_scenario_select")
    other_path = str(next(p for p in sorted(SCENARIOS_DIR.glob("*.yaml")) if str(p) != orig_path))
    sel.set_value(other_path).run()
    assert not at.exception, at.exception

    # Guard paused the switch: working YAML, undo stack, and selector stayed on original scenario
    assert at.session_state["selected_scenario_path"] == orig_path
    assert at.session_state["validated_yaml"] == edited
    assert len(at.session_state["undo_stack"]) == 1
    assert at.sidebar.selectbox(key="sidebar_scenario_select").value == orig_path
    assert at.session_state["_pending_nav_action"] == ("switch", other_path)

    # Cancel keeps everything intact and clears the pending action
    at.button(key="unsaved_cancel").click().run()
    assert not at.exception
    assert "_pending_nav_action" not in at.session_state
    assert at.session_state["selected_scenario_path"] == orig_path
    assert at.session_state["validated_yaml"] == edited
    assert len(at.session_state["undo_stack"]) == 1

    # Try switching again, then click Discard changes & continue
    at.sidebar.selectbox(key="sidebar_scenario_select").set_value(other_path).run()
    at.button(key="unsaved_discard_continue").click().run()
    assert not at.exception
    assert at.session_state["selected_scenario_path"] == other_path
    assert at.sidebar.selectbox(key="sidebar_scenario_select").value == other_path
    assert at.session_state["undo_stack"] == []


def test_unsaved_guard_save_and_continue_shipped_and_user_file(tmp_path, monkeypatch):
    for name in ("tovertafel_demo.yaml", "machine_wear.yaml"):
        (tmp_path / name).write_text((SCENARIOS_DIR / name).read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(gs, "SCENARIOS_DIR", tmp_path)

    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    shipped_before = (tmp_path / "tovertafel_demo.yaml").read_text(encoding="utf-8")

    # Edit shipped scenario, then switch -> Save & continue to a new user filename
    _make_unsaved_edit(app)
    other = str(tmp_path / "machine_wear.yaml")
    app.sidebar.selectbox(key="sidebar_scenario_select").set_value(other).run()
    assert not app.exception
    app.text_input(key="unsaved_save_name").set_value("saved_copy").run()
    app.button(key="unsaved_save_continue").click().run()
    assert not app.exception

    saved_path = tmp_path / "saved_copy.yaml"
    assert saved_path.exists()
    assert "# user comment edit" in saved_path.read_text(encoding="utf-8")
    assert (tmp_path / "tovertafel_demo.yaml").read_text(encoding="utf-8") == shipped_before
    assert app.session_state["selected_scenario_path"] == other

    # Now switch to the non-shipped user file, edit it, and Save & continue directly without a filename prompt
    app.sidebar.selectbox(key="sidebar_scenario_select").set_value(str(saved_path)).run()
    assert not app.exception
    _make_unsaved_edit(app)
    app.sidebar.selectbox(key="sidebar_scenario_select").set_value(other).run()
    assert not app.exception
    assert not any(t.key == "unsaved_save_name" for t in app.text_input)
    app.button(key="unsaved_save_continue").click().run()
    assert not app.exception
    assert saved_path.read_text(encoding="utf-8").count("# user comment edit") == 2
    assert app.session_state["selected_scenario_path"] == other


def test_unsaved_guard_on_reload_and_new_scenario(at):
    edited = _make_unsaved_edit(at)

    # Reload button triggers guard instead of immediately discarding
    at.sidebar.button(key="sidebar_reload_scenario").click().run()
    assert not at.exception
    assert at.session_state["validated_yaml"] == edited
    assert at.session_state["_pending_nav_action"][0] == "reload"
    at.button(key="unsaved_cancel").click().run()
    assert at.session_state["validated_yaml"] == edited

    # New scenario button triggers guard; discarding opens the New scenario dialog
    at.sidebar.button(key="sidebar_new_scenario").click().run()
    assert not at.exception
    assert at.session_state["_pending_nav_action"] == ("new", "")
    at.button(key="unsaved_discard_continue").click().run()
    assert not at.exception
    assert any(t.key == "new_scenario_name" for t in at.text_input)

    # Reload + discard restores original disk contents
    at.sidebar.button(key="sidebar_reload_scenario").click().run()
    at.button(key="unsaved_discard_continue").click().run()
    assert not at.exception
    assert at.session_state["validated_yaml"] != edited
    assert at.session_state["undo_stack"] == []


# ---------------------------------------------------------------------------------------------------------------
# 2. Safe YAML editing & 3-way Step 1 mode
# ---------------------------------------------------------------------------------------------------------------
def test_step1_three_way_mode_and_safe_invalid_yaml_draft(at):
    # Overview mode does not render the YAML editor directly
    mode_opts = list(at.segmented_control(key="scenario_mode").options)
    assert len(mode_opts) == 3
    assert mode_opts[0] == "Overview" and "Build" in mode_opts[1] and mode_opts[2] == "YAML"
    assert not any(w.key == "yaml_editor" for w in at.text_area)

    # First make one valid edit so we can verify Discard draft preserves Undo history
    valid_after_first_edit = _make_unsaved_edit(at)
    assert len(at.session_state["undo_stack"]) == 1

    # Introduce an invalid YAML change (unknown reference in an expression so yaml_error_line finds a line)
    broken = re.sub(
        r"(expr:\s*\"[^\"]+)\"",
        r'\g<1> + nonexistent_symbol"',
        valid_after_first_edit,
        count=1,
    )
    assert broken != valid_after_first_edit
    at.text_area(key="yaml_editor").set_value(broken).run()
    at.button(key="yaml_validate_apply").click().run()
    assert not at.exception

    # validated_yaml stays intact on last valid version!
    assert at.session_state["validated_yaml"] == valid_after_first_edit
    assert at.session_state["yaml_draft"] == broken
    assert any("Your last valid version is still active in Steps 2–5" in e.value for e in at.error)
    assert any(re.search(r"line \d+", m.value) for m in at.markdown)

    # Steps 2–5 keep working with the last valid version!
    at.button(key="pipeline_step_2").click().run()
    assert not at.exception and not at.error
    assert at.session_state["active_step"] == "Parameters"

    # Sidebar shows consistent unapplied draft notice with Open YAML & Discard draft
    assert any(b.key == "sidebar_open_yaml" for b in at.sidebar.button)
    assert any(b.key == "sidebar_discard_draft" for b in at.sidebar.button)

    # Switch back to Step 1 Overview: consistent unapplied draft notice appears with Open YAML
    at.button(key="pipeline_step_1").click().run()
    at.segmented_control(key="scenario_mode").set_value("Overview").run()
    assert any(b.key == "step1_open_yaml" for b in at.button)
    assert any(b.key == "step1_discard_draft" for b in at.button)

    # Clicking Open YAML jumps back to YAML mode
    at.button(key="step1_open_yaml").click().run()
    assert at.session_state["scenario_mode"] == "YAML"

    # Clicking Discard draft restores yaml_draft = validated_yaml and preserves Undo stack
    at.button(key="yaml_discard_draft").click().run()
    assert not at.exception
    assert at.session_state["yaml_draft"] == valid_after_first_edit
    assert not at.session_state.get("yaml_draft_issues")
    assert len(at.session_state["undo_stack"]) == 1


def test_valid_yaml_edit_joins_undo_stack(at):
    original = at.session_state["validated_yaml"]
    edited = _make_unsaved_edit(at)
    assert at.session_state["validated_yaml"] == edited
    assert len(at.session_state["undo_stack"]) == 1
    assert at.session_state["undo_stack"][-1][1] == "Edited the YAML"

    # Undo in Build reverts the YAML edit cleanly
    at.segmented_control(key="scenario_mode").set_value("Build").run()
    at.button(key="btn_undo").click().run()
    assert not at.exception
    assert at.session_state["validated_yaml"] == original


# ---------------------------------------------------------------------------------------------------------------
# 3. Dataset provenance & staleness in Sidebar & Step 1
# ---------------------------------------------------------------------------------------------------------------
def test_quick_demo_provenance_and_staleness_on_knob_change(at):
    next(b for b in at.button if b.label == "Run quick demo").click().run()
    assert not at.exception and not at.error

    ds = at.session_state["dataset"]
    assert ds is not None and ds.get("is_quick_demo") is True
    prov = ds.get("provenance")
    assert isinstance(prov, dict)
    assert prov["scenario_name"] == "tovertafel_demo"
    assert prov["participants"] == 100
    assert prov["sessions"] == 3
    assert prov["seed"] == 42

    # Immediately after quick demo, neither sidebar nor Step 5 shows a false stale warning
    assert not any("Out of date" in c.value for c in at.sidebar.caption)
    assert not any("does not match your current scenario" in w.value for w in at.warning)

    # Step 2 also shows NO false stale warning right after quick demo
    at.button(key="pipeline_step_2").click().run()
    assert not any("out of date" in w.value.lower() for w in at.warning)

    # Back on Step 1: button reads "View latest results →"
    at.button(key="pipeline_step_1").click().run()
    assert any(b.label == "View latest results →" for b in at.button)

    # Now change a knob on Step 2 -> sidebar shows changed knobs AND marks dataset out of date
    at.button(key="pipeline_step_2").click().run()
    noise_slider = next(w.key for w in at.slider if (w.key or "").endswith("_noise"))
    at.slider(key=noise_slider).set_value(2.0).run()
    assert not at.exception

    assert any("Changed knobs:" in c.value and "noise=2" in c.value for c in at.sidebar.caption)
    assert any("Out of date" in c.value for c in at.sidebar.caption)

    # Step 1 updates button label and displays Step 2 settings on the Quick demo card
    at.button(key="pipeline_step_1").click().run()
    assert any(b.label == "View earlier results →" for b in at.button)
    assert any("out of date" in c.value.lower() for c in at.caption)
    assert any("noise=2" in c.value for c in at.caption)


def test_quick_demo_card_respects_custom_unit_and_session_labels(tmp_path, monkeypatch):
    yaml_text = (SCENARIOS_DIR / "machine_wear.yaml").read_text(encoding="utf-8")
    yaml_text = yaml_text.replace(
        "  days_between_sessions: 30",
        "  days_between_sessions: 30\n  unit_label: machine\n  session_label: run",
    )
    (tmp_path / "machine_custom.yaml").write_text(yaml_text, encoding="utf-8")
    monkeypatch.setattr(gs, "SCENARIOS_DIR", tmp_path)

    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert any("100 machines × 3 runs" in m.value for m in app.markdown)


# ---------------------------------------------------------------------------------------------------------------
# 4. Richer Overview detail card & friendlier wording
# ---------------------------------------------------------------------------------------------------------------
def test_overview_wording_and_richer_detail_card(at):
    # Opening paragraph has no internal "(technical name: ...)" jargon
    intro = at.markdown[0].value
    assert "technical name:" not in intro

    # Two st.pills rows in cs.blocks and cs.channels order
    cs = Scenario.from_string(at.session_state["validated_yaml"]).compiled
    hidden_opts = [o.removeprefix("★ ") for o in at.pills(key="diagram_focus_hidden").options]
    assert hidden_opts == list(cs.blocks)
    assert list(at.pills(key="diagram_focus_measured").options) == list(cs.channels)

    # Pick random node 'severity' -> dist_text and outgoing Affects shown
    at.pills(key="diagram_focus_hidden").set_value("severity").run()
    assert not at.exception
    text = _all_text(at)
    assert "random between 0 and 1" in text
    assert "**Inputs**" in text and "**Affects**" in text
    assert "severity_now" in text

    # Switch to another hidden factor ('severity_now') -> both Inputs and Affects shown
    at.pills(key="diagram_focus_hidden").set_value("severity_now").run()
    assert not at.exception
    text = _all_text(at)
    assert "each +1 in severity" in text
    assert "attention" in text and "hesitation" in text

    # Pick measurement 'hesitation' -> clears hidden-factor pill (mutual exclusion) and shows plain-English effects
    at.pills(key="diagram_focus_measured").set_value("hesitation").run()
    assert not at.exception
    assert at.session_state["diagram_focus_hidden"] is None
    assert at.session_state["diagram_focus_measured"] == "hesitation"
    text = _all_text(at)
    assert "while attention is 'absent'" in text
    assert "123% longer" in text
    assert "hand_speed" in text


# ---------------------------------------------------------------------------------------------------------------
# 5. Clearer Diagram (whole_chain + legend) & Clickable 5-step Progress Strip
# ---------------------------------------------------------------------------------------------------------------
def test_diagram_whole_chain_and_legend():
    cs = Scenario.from_yaml(SCENARIOS_DIR / "tovertafel_demo.yaml").compiled

    svg_direct = build_overview_svg(cs, focus="severity", whole_chain=False)
    svg_chain = build_overview_svg(cs, focus="severity", whole_chain=True)

    # Legend present in both modes
    for svg in (svg_direct, svg_chain):
        assert 'class="sdg-legend"' in svg
        assert "Hidden factor" in svg
        assert "Measurement" in svg
        assert "Direct link" in svg
        assert "Indirect chain" in svg
        assert "Compare with true target" in svg

    # Helper to find the <g opacity="..."> wrapping a node's text
    def _node_opacity(svg: str, name: str) -> str:
        m = re.search(rf'<g opacity="([^"]+)">(?:(?!</g>).)*?>{re.escape(name)}</text>', svg, re.S)
        assert m, f"node {name!r} not found in SVG"
        return m.group(1)

    # severity -> severity_now -> attention/hesitation -> hand_speed (indirect descendant)
    assert _node_opacity(svg_direct, "severity") == "1.0"
    assert _node_opacity(svg_direct, "severity_now") == "1.0"
    assert _node_opacity(svg_direct, "hand_speed") == "0.18"

    # Under whole_chain=True, indirect descendants are highlighted and indirect dashed edges appear
    assert _node_opacity(svg_chain, "severity") == "1.0"
    assert _node_opacity(svg_chain, "severity_now") == "1.0"
    assert float(_node_opacity(svg_chain, "hand_speed")) >= 0.8
    assert float(_node_opacity(svg_chain, "attention")) >= 0.8
    assert 'stroke-dasharray="5,3"' in svg_chain

    # Still a valid standalone SVG for st.image
    standalone = svg_for_image(svg_chain)
    assert standalone.startswith("<svg") and standalone.endswith("</svg>")


def test_diagram_trace_mode_toggle_in_overview(at):
    # Disabled until an item is selected (no silent no-op clicks)
    assert at.segmented_control(key="diagram_trace_mode").disabled is True

    at.pills(key="diagram_focus_hidden").set_value("severity").run()
    assert at.segmented_control(key="diagram_trace_mode").disabled is False
    assert at.segmented_control(key="diagram_trace_mode").value == "Whole chain"
    assert any("dashed arrows follow the rest of the chain" in c.value for c in at.caption)

    at.segmented_control(key="diagram_trace_mode").set_value("Direct links").run()
    assert not at.exception
    assert any("Switch to **Whole chain**" in c.value for c in at.caption)


def test_clickable_five_step_progress_strip(at):
    step_keys = [f"pipeline_step_{i}" for i in range(1, 6)]
    for k in step_keys:
        assert any(b.key == k for b in at.button), f"missing {k}"

    # No duplicate step radio in the sidebar
    assert not any(r.key == "active_step" for r in at.sidebar.radio)

    # Clicking step 2 switches active_step cleanly
    at.button(key="pipeline_step_2").click().run()
    assert not at.exception
    assert at.session_state["active_step"] == "Parameters"

    # Clicking step 4 switches directly to Generate dataset
    at.button(key="pipeline_step_4").click().run()
    assert not at.exception
    assert at.session_state["active_step"] == "Generate dataset"

    # Clicking step 1 returns to Scenario
    at.button(key="pipeline_step_1").click().run()
    assert not at.exception
    assert at.session_state["active_step"] == "Scenario"


def test_render_pipeline_banner_backwards_compatible():
    """Calling render_pipeline_banner(active_step) with 1 arg still works."""
    app = AppTest.from_string(
        "from gui.components.sidebar import render_pipeline_banner\n"
        "from gui.state import init_session_state\n"
        "init_session_state()\n"
        "render_pipeline_banner('Parameters')\n"
    ).run()
    assert not app.exception, app.exception
    assert len([b for b in app.button if (b.key or "").startswith("pipeline_step_")]) == 5
