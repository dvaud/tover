"""Sidebar navigation, scenario picker, unsaved-changes guard, and clickable 5-step progress strip."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from gui import updater
from gui.state import (
    PIPELINE_STEPS,
    SCENARIOS_DIR,
    dataset_provenance_caption,
    effective_scenario,
    has_unsaved_changes,
    is_shipped_scenario,
    list_scenario_files,
    live_dataset_mismatches,
    load_scenario_into_state,
    new_scenario_from_template,
    save_scenario_as,
)
from sdg import Scenario
from sdg.validate import CompiledScenario


# ---- shared UI state helpers ---------------------------------------------------------------------------------
def has_unapplied_yaml_draft() -> bool:
    """True when the YAML editor draft differs from ``validated_yaml``."""
    if "yaml_editor" in st.session_state:
        draft = st.session_state["yaml_editor"]
    elif "yaml_draft" in st.session_state:
        draft = st.session_state["yaml_draft"]
    else:
        return False
    return draft != st.session_state.get("validated_yaml", "")


def discard_yaml_draft() -> None:
    """Reset the YAML draft to the last validated YAML without touching Undo history."""
    validated = st.session_state.get("validated_yaml", "")
    st.session_state["yaml_draft"] = validated
    st.session_state.pop("yaml_editor", None)
    st.session_state.pop("yaml_draft_issues", None)


def open_yaml_mode() -> None:
    """Jump straight to Step 1 → YAML."""
    st.session_state["active_step"] = "Scenario"
    st.session_state["_pending_scenario_mode"] = "YAML"


def changed_knobs(
    sc: Scenario | None,
    overrides: dict[str, float] | None = None,
) -> list[tuple[str, float]]:
    """Return ``[(name, value)]`` for Step 2 parameter overrides that differ from scenario defaults."""
    if sc is None:
        return []
    ov = st.session_state.get("param_overrides", {}) if overrides is None else overrides
    out: list[tuple[str, float]] = []
    for k, raw_def in sc.params.items():
        if k in ov:
            val = float(ov[k])
            if abs(val - float(raw_def)) > 1e-9:
                out.append((str(k), val))
    return out


# Re-exported from gui.state for backwards compatibility.
__all__ = [
    "changed_knobs",
    "discard_yaml_draft",
    "effective_scenario",
    "has_unapplied_yaml_draft",
    "live_dataset_mismatches",
    "open_yaml_mode",
    "render_pipeline_banner",
    "render_sidebar",
    "request_nav_action",
]


# ---- unsaved-changes guard & dialogs -------------------------------------------------------------------------
def _clear_pending_nav_action() -> None:
    st.session_state.pop("_pending_nav_action", None)


def _clear_new_dialog() -> None:
    st.session_state.pop("_open_new_scenario_dialog", None)


def _execute_nav_action(kind: str, target: str) -> None:
    st.session_state.pop("_pending_nav_action", None)
    st.session_state.pop("_open_new_scenario_dialog", None)
    st.session_state.pop("yaml_draft_issues", None)
    if kind == "switch":
        load_scenario_into_state(Path(target))
        st.session_state["_pending_scenario_select"] = str(target)
    elif kind == "reload":
        load_scenario_into_state(Path(target))
    elif kind == "new":
        st.session_state["_open_new_scenario_dialog"] = True


def request_nav_action(kind: str, target: str = "") -> None:
    """Perform a switch/reload/new action, or pause for confirmation if there are unsaved changes."""
    st.session_state.pop("_open_new_scenario_dialog", None)
    if has_unsaved_changes() or has_unapplied_yaml_draft():
        st.session_state["_pending_nav_action"] = (kind, target)
    else:
        _execute_nav_action(kind, target)


@st.dialog("New scenario", on_dismiss=_clear_new_dialog)
def _new_scenario_dialog() -> None:
    kind = st.radio(
        "Start from",
        options=["Blank scenario", "Starter template"],
        captions=[
            "Completely empty: no default hidden factors, measurements, knobs, or target. Build everything from scratch.",
            "A small, complete example you can run immediately or adapt.",
        ],
        index=0,
        key="new_scenario_kind",
    )
    name = st.text_input("File name", value="my_scenario", key="new_scenario_name")
    st.caption("Saved in the `scenarios/` folder and opened directly in **Step 1 → Build**.")
    if st.button("Create", type="primary", key="new_scenario_go"):
        try:
            path = new_scenario_from_template(name, blank=(kind == "Blank scenario"))
        except (FileExistsError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.session_state.pop("_open_new_scenario_dialog", None)
            st.session_state["_next_step"] = "Scenario"
            st.session_state["_pending_scenario_mode"] = "Build"
            st.session_state["_build_toast"] = f"Created scenarios/{path.name}"
            st.rerun()


@st.dialog("Unsaved changes", on_dismiss=_clear_pending_nav_action)
def _unsaved_changes_dialog(sc: Scenario | None) -> None:
    pending = st.session_state.get("_pending_nav_action")
    if not pending:
        return
    kind, target = pending
    action_desc = {
        "switch": f"switch to **{Path(target).name}**",
        "reload": f"reload **{Path(target).name}** from disk",
        "new": "start a **new scenario**",
    }.get(kind, "continue")

    unsaved = has_unsaved_changes()
    dirty_draft = has_unapplied_yaml_draft()
    current_path = st.session_state.get("selected_scenario_path", "")
    file_name = Path(current_path).name if current_path else ""
    shipped = is_shipped_scenario(file_name) if file_name else True

    if unsaved:
        st.markdown(
            f"You have unsaved changes to **{file_name or 'your scenario'}**. "
            f"What would you like to do before you {action_desc}?"
        )
        if dirty_draft:
            st.caption("Note: you also have unapplied YAML edits in Step 1 → YAML that will not be saved.")
    else:
        st.markdown(
            f"You have unapplied YAML edits in **Step 1 → YAML**. "
            f"Continuing will discard them before you {action_desc}."
        )

    save_name = file_name.removesuffix(".yaml") if file_name else (f"my_{sc.name}" if sc else "my_scenario")
    overwrite = False
    if unsaved:
        if shipped:
            default_name = f"my_{sc.name}" if sc is not None else "my_scenario"
            save_name = st.text_input(
                "Save as file name (in the scenarios folder)",
                value=default_name,
                key="unsaved_save_name",
                help="Saved as scenarios/<name>.yaml. Keeps the shipped example intact.",
            )
            stem = save_name.strip().removesuffix(".yaml").removesuffix(".yml")
            target_file = f"{stem}.yaml" if stem else ""
            if target_file and (is_shipped_scenario(target_file) or (SCENARIOS_DIR / target_file).exists()):
                if is_shipped_scenario(target_file):
                    st.caption(
                        f"`scenarios/{target_file}` is a shipped example scenario. "
                        "Pick another name, or tick overwrite to replace it."
                    )
                overwrite = st.checkbox(f"Overwrite scenarios/{target_file}", key="unsaved_save_overwrite")
        else:
            st.caption(f"**Save & continue** updates `scenarios/{file_name}`.")

    c_save, c_discard, c_cancel = st.columns([1.3, 1.5, 0.9])
    if unsaved:
        if c_save.button("Save & continue", type="primary", width="stretch", key="unsaved_save_continue"):
            try:
                save_scenario_as(save_name, overwrite=overwrite)
            except (FileExistsError, ValueError) as exc:
                st.error(str(exc))
            else:
                _execute_nav_action(kind, target)
                st.rerun()
    else:
        if c_save.button("Open YAML", type="primary", width="stretch", key="unsaved_open_yaml"):
            _clear_pending_nav_action()
            open_yaml_mode()
            st.rerun()

    if c_discard.button("Discard changes & continue", width="stretch", key="unsaved_discard_continue"):
        _execute_nav_action(kind, target)
        st.rerun()

    if c_cancel.button("Cancel", width="stretch", key="unsaved_cancel"):
        _clear_pending_nav_action()
        st.rerun()


# ---- sidebar & clickable 5-step progress strip ---------------------------------------------------------------
def render_sidebar(
    sc: Scenario | None,
    cs: CompiledScenario | None,
    issues: list[tuple[str, str]],
    *,
    draft_cs: CompiledScenario | None = None,
    draft_missing: list[str] | None = None,
) -> str:
    """Render the left sidebar and return the active step name."""
    is_draft = (sc is None or cs is None) and draft_cs is not None
    missing_items = list(draft_missing or (draft_cs.draft_missing if draft_cs is not None else []))
    with st.sidebar:
        st.title("sdg")
        st.caption("Synthetic time-series data generator")

        # ---- Scenario picker -------------------------------------------------
        st.subheader("Scenario")
        files = list_scenario_files()
        if files:
            path_strs = [str(p) for p in files]
            current = st.session_state.get("selected_scenario_path", path_strs[0])
            if current not in path_strs:
                current = path_strs[0]
            if st.session_state.get("sidebar_scenario_select") not in path_strs:
                st.session_state["sidebar_scenario_select"] = current

            def _on_scenario_change() -> None:
                chosen = st.session_state["sidebar_scenario_select"]
                cur = st.session_state.get("selected_scenario_path", "")
                if chosen != cur:
                    if has_unsaved_changes() or has_unapplied_yaml_draft():
                        st.session_state["_pending_nav_action"] = ("switch", chosen)
                        if cur:
                            st.session_state["sidebar_scenario_select"] = cur
                    else:
                        st.session_state.pop("yaml_draft_issues", None)
                        load_scenario_into_state(Path(chosen))

            chosen_str = st.selectbox(
                "Scenario file",
                options=path_strs,
                key="sidebar_scenario_select",
                on_change=_on_scenario_change,
                format_func=lambda s: Path(s).name,
                label_visibility="collapsed",
            )

            c_new, c_rel = st.columns(2, gap="small")
            c_new.button(
                "New",
                key="sidebar_new_scenario",
                width="stretch",
                icon=":material/add:",
                on_click=request_nav_action,
                args=("new", ""),
                help="Create a blank scenario from scratch or start from the starter template.",
            )
            c_rel.button(
                "Reload",
                key="sidebar_reload_scenario",
                width="stretch",
                icon=":material/refresh:",
                on_click=request_nav_action,
                args=("reload", chosen_str),
                help="Reload the selected scenario file from disk.",
            )
        else:
            st.warning("No scenario files found in `scenarios/`.")

        # Validation badge + prominent unsaved status
        dirty = has_unapplied_yaml_draft()
        unsaved = has_unsaved_changes()
        unsaved_badge = " :orange-badge[:material/edit: Unsaved]" if unsaved else ""
        if cs is not None and sc is not None:
            st.success(
                f"**{sc.name}** is valid{unsaved_badge}  \n"
                f"{len(cs.blocks)} hidden factors · {len(cs.channels)} measurements · "
                f"{len(cs.feature_names())} features",
                icon=":material/check_circle:",
            )
        elif is_draft and draft_cs is not None:
            missing_lines = "  \n".join(f"• {m}" for m in missing_items)
            msg = f"**{draft_cs.spec.name}** (draft){unsaved_badge}  \n:orange[Draft — finish setup in Step 1 → Build]"
            if missing_lines:
                msg += f"  \n{missing_lines}"
            st.info(msg, icon=":material/construction:")
        else:
            n = len(issues)
            st.error(f"The scenario has {n} problem{'s' if n != 1 else ''}. See Step 1.", icon=":material/error:")

        if dirty and (cs is not None or is_draft):
            draft_issues = st.session_state.get("yaml_draft_issues") or []
            if draft_issues:
                n_err = len(draft_issues)
                st.warning(
                    f"Unapplied YAML draft ({n_err} problem{'s' if n_err != 1 else ''}); "
                    "your last valid version is still active.",
                    icon=":material/warning:",
                )
            else:
                st.info("Unapplied YAML edits in Step 1 → YAML.", icon=":material/code:")
            c_open, c_disc = st.columns(2, gap="small")
            c_open.button("Open YAML", key="sidebar_open_yaml", width="stretch", on_click=open_yaml_mode)
            c_disc.button("Discard draft", key="sidebar_discard_draft", width="stretch", on_click=discard_yaml_draft)

        changed = changed_knobs(sc)
        if changed:
            knob_text = ", ".join(f"`{k}={v:g}`" for k, v in changed)
            st.caption(f":material/tune: Changed knobs: {knob_text}")

        st.divider()

        # ---- Active dataset summary (navigation lives in the top 5-step bar) -
        st.subheader("Active dataset")
        step_names = [name for name, _ in PIPELINE_STEPS]
        if st.session_state.get("active_step") not in step_names:
            st.session_state["active_step"] = step_names[0]
        chosen_step = str(st.session_state["active_step"])

        dataset = st.session_state.get("dataset")
        ds_mismatches = live_dataset_mismatches(sc, dataset)
        if dataset is None:
            st.caption(":material/radio_button_unchecked: No dataset yet — run a quick demo in Step 1 or generate one in Step 4.")
        else:
            kind = "Quick demo" if dataset.get("is_quick_demo") else "Dataset"
            status_lines = [f":material/check: {kind}: {len(dataset['df']):,} sessions"]
            if ds_mismatches:
                shown = "; ".join(ds_mismatches[:2])
                if len(ds_mismatches) > 2:
                    shown += f" (+{len(ds_mismatches) - 2} more)"
                status_lines.append(f":orange[:material/warning: Out of date ({shown})]")
            else:
                prov_caption = dataset_provenance_caption(dataset)
                if prov_caption:
                    status_lines.append(prov_caption)
            st.caption("  \n".join(status_lines))

        st.divider()

        _render_update_section()

        with st.expander("How it works & caveats", expanded=False):
            st.markdown(
                "- **Hidden factors** *(technical name: building blocks)*: underlying traits or states that "
                "are not measured directly.\n"
                "- **Measurements** *(technical name: channels)*: signals recorded by sensors. Only "
                "measurements get sensor noise and summary features.\n"
                "- **Connections**: how hidden factors influence one another and drive the measurements.\n"
                "- **Noise**: sensor wobble, gaps, and errors added afterwards (never feeds back).\n"
                "- **Features → Model → Predicted target**: each session is summarised into numbers, and a "
                "model tries to predict the hidden **target** and assign a **stage**.\n"
                "- **Caveat**: a model trained on synthetic data learns back the rules written in the "
                "scenario (illustrative, not real-world evidence). Hidden values are never model inputs."
            )

    # Render at most one modal dialog at top level
    if st.session_state.get("_pending_nav_action"):
        _unsaved_changes_dialog(sc)
    elif st.session_state.get("_open_new_scenario_dialog"):
        _new_scenario_dialog()

    return chosen_step


def _render_update_section() -> None:
    """Show the installed version and a one-click update from GitHub."""
    version = updater.current_version()
    st.caption(f":material/info: Version {version}" if version else ":material/info: Version unknown")
    note = st.session_state.pop("_update_note", None)
    if note:
        kind, text = note
        getattr(st, kind)(text)
    if st.button(
        "Update to latest version",
        key="sidebar_update_app",
        width="stretch",
        icon=":material/system_update_alt:",
        help="Download the newest version from GitHub and restart the app. Your scenarios and datasets stay.",
    ):
        with st.spinner("Checking GitHub for a newer version…"):
            status = updater.check()
        if status.state == "up_to_date":
            st.session_state["_update_note"] = ("success", status.message)
            st.rerun()
        elif status.state != "behind":
            hint = (
                " Download it again with `gh repo clone dvaud/tover` or GitHub Desktop to get one-click updates."
                if status.state == "no_git"
                else ""
            )
            st.session_state["_update_note"] = ("warning", status.message + hint)
            st.rerun()
        else:
            with st.spinner(f"Installing {status.message.lower()}"):
                ok, message = updater.apply()
            if ok and message.endswith("Restarting…"):
                st.success(message + " This page reconnects by itself in a few seconds.")
                updater.restart_soon()
            else:
                st.session_state["_update_note"] = ("success" if ok else "error", message)
                st.rerun()


def _go_to_step(step_name: str) -> None:
    st.session_state["active_step"] = step_name


def render_pipeline_banner(
    active_step: str,
    sc: Scenario | None = None,
    cs: CompiledScenario | None = None,
    issues: list[tuple[str, str]] | None = None,
    *,
    draft_cs: CompiledScenario | None = None,
) -> None:
    """Display a clickable 5-step progress strip synchronised with ``active_step``."""
    dataset = st.session_state.get("dataset")
    ds_mismatches = live_dataset_mismatches(sc, dataset) if sc is not None else []
    changed = changed_knobs(sc) if sc is not None else []
    unsaved = has_unsaved_changes()
    dirty = has_unapplied_yaml_draft()
    is_draft = (sc is None or cs is None) and draft_cs is not None
    has_problems = (bool(issues) or (sc is not None and cs is None)) and not is_draft

    cols = st.columns(len(PIPELINE_STEPS), gap="small")
    for idx, ((step_name, subtitle), col) in enumerate(zip(PIPELINE_STEPS, cols, strict=True), start=1):
        is_active = step_name == active_step
        icon: str | None = None
        cue = ""
        if step_name == "Scenario":
            if has_problems:
                icon = ":material/error:"
                cue = " · issues"
            elif is_draft:
                icon = ":material/construction:"
                cue = " · draft"
            elif unsaved or dirty:
                icon = ":material/edit:"
                cue = " · unsaved"
            else:
                icon = ":material/check_circle:"
        elif step_name == "Parameters":
            icon = ":material/tune:"
            if changed:
                cue = f" · {len(changed)}"
        elif step_name == "Preview session":
            icon = ":material/visibility:"
        elif step_name == "Generate dataset":
            if dataset is not None and ds_mismatches:
                icon = ":material/warning:"
                cue = " · out of date"
            elif dataset is not None:
                icon = ":material/check_circle:"
            else:
                icon = ":material/dataset:"
        elif step_name == "Train & evaluate":
            if dataset is not None and ds_mismatches:
                icon = ":material/warning:"
            elif dataset is not None:
                icon = ":material/check_circle:"
            else:
                icon = ":material/monitoring:"

        help_text = subtitle
        if step_name in ("Generate dataset", "Train & evaluate") and ds_mismatches:
            help_text = f"{subtitle} — Dataset is out of date ({'; '.join(ds_mismatches)})."
        elif step_name == "Scenario" and (unsaved or dirty):
            help_text = f"{subtitle} — You have unsaved changes."

        col.button(
            f"{idx}. {step_name}{cue}",
            key=f"pipeline_step_{idx}",
            type="primary" if is_active else "secondary",
            icon=icon,
            help=help_text,
            width="stretch",
            on_click=_go_to_step,
            args=(step_name,),
        )
