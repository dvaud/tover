"""Streamlit entry point for the sdg synthetic time-series data generator.

Launch from the project root:
    uv run streamlit run gui/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is importable when Streamlit executes `gui/app.py` directly.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st  # noqa: E402

from gui.components.sidebar import render_pipeline_banner, render_sidebar  # noqa: E402
from gui.components.tab_generate import render_generate_tab  # noqa: E402
from gui.components.tab_parameters import render_parameters_tab  # noqa: E402
from gui.components.tab_preview import render_preview_tab  # noqa: E402
from gui.components.tab_scenario import render_scenario_tab  # noqa: E402
from gui.components.tab_train import render_train_tab  # noqa: E402
from gui.state import compile_draft_yaml, compile_yaml_text, init_session_state, show_error  # noqa: E402

UNEXPECTED_ERROR = (
    "Something went wrong on this step. Your scenario and settings are kept; "
    "try **Undo** in Step 1 → Build or switch to another step."
)

_DRAFT_STEP_HEADERS = {
    "Parameters": "2. Parameters & population",
    "Preview session": "3. Preview session",
    "Generate dataset": "4. Generate dataset",
    "Train & evaluate": "5. Train & evaluate",
}


def _render_draft_step_notice(active_step: str, scenario_name: str, draft_missing: list[str]) -> None:
    st.header(_DRAFT_STEP_HEADERS.get(active_step, active_step))
    bullets = "\n".join(f"- {item}" for item in draft_missing)
    body = (
        f"**{scenario_name}** is still a draft — finish setting it up in **Step 1 → Build** "
        "before simulating or training."
    )
    if bullets:
        body += f"\n\nStill needed:\n{bullets}"
    st.info(body, icon=":material/construction:")
    if st.button("Open Step 1 → Build", type="primary", icon=":material/construction:", key="draft_goto_build"):
        st.session_state["_next_step"] = "Scenario"
        st.session_state["_pending_scenario_mode"] = "Build"
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="sdg — synthetic data generator",
        page_icon=":material/stacked_line_chart:",
        layout="wide",
        initial_sidebar_state="auto",  # open on wide screens; on narrow ones it would cover the page
    )

    init_session_state()

    if "_pending_scenario_select" in st.session_state:  # set by Save / New scenario before the sidebar renders
        st.session_state["sidebar_scenario_select"] = st.session_state.pop("_pending_scenario_select")
    if "_next_step" in st.session_state:
        st.session_state["active_step"] = st.session_state.pop("_next_step")
    if "_pending_scenario_mode" in st.session_state:
        st.session_state["scenario_mode"] = st.session_state.pop("_pending_scenario_mode")

    validated_yaml = st.session_state.get("validated_yaml", "")
    validated_source = st.session_state.get("validated_source")
    sc, cs, issues = compile_yaml_text(validated_yaml, validated_source)
    draft_cs = None
    draft_missing: list[str] = []
    if sc is None or cs is None:
        draft_cs, draft_missing = compile_draft_yaml(validated_yaml, validated_source)

    active_step = render_sidebar(sc, cs, issues, draft_cs=draft_cs, draft_missing=draft_missing)
    render_pipeline_banner(active_step, sc=sc, cs=cs, issues=issues, draft_cs=draft_cs)

    render = {
        "Scenario": render_scenario_tab,
        "Parameters": render_parameters_tab,
        "Preview session": render_preview_tab,
        "Generate dataset": render_generate_tab,
        "Train & evaluate": render_train_tab,
    }[active_step]
    try:
        if active_step == "Scenario":
            render_scenario_tab(sc, cs, issues, draft_cs=draft_cs, draft_missing=draft_missing)
        elif sc is None and draft_cs is not None:
            _render_draft_step_notice(active_step, draft_cs.spec.name, draft_missing)
        else:
            render(sc, cs, issues)
    except Exception as exc:  # last resort: a friendly message instead of a raw traceback (st.rerun/st.stop pass)
        show_error(UNEXPECTED_ERROR, exc)


if __name__ == "__main__":
    main()
