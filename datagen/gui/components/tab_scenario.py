"""Step 1: Scenario overview, one-click quick demo, readable diagram, Build view, and safe YAML editor."""

from __future__ import annotations

import time
from collections import OrderedDict

import pandas as pd
import streamlit as st

from gui.components.sidebar import (
    changed_knobs,
    discard_yaml_draft,
    has_unapplied_yaml_draft,
    open_yaml_mode,
    request_nav_action,
)
from gui.components.tab_build import render_build_view
from gui.diagram import build_overview_svg, svg_for_image
from gui.state import (
    apply_edit,
    apply_scenario_overrides,
    cached_train_evaluate,
    compile_draft_yaml,
    compile_yaml_text,
    current_run_signature,
    dataset_provenance_caption,
    describe_noise_layers,
    live_dataset_mismatches,
    node_yaml_snippet,
    pluralise,
    show_error,
    yaml_error_line,
)
from sdg import Scenario, simulate
from sdg import edit as E
from sdg.describe import node_sentence, node_summary, scope_text
from sdg.graph import to_dot, to_mermaid
from sdg.validate import CompiledScenario


def _format_issue_line(yaml_text: str, path: str, msg: str) -> str:
    line = yaml_error_line(yaml_text, path) if path else None
    if line is not None and path:
        return f"- **line {line} · `{path}`**: {msg}"
    if line is not None:
        return f"- **line {line}**: {msg}"
    if path:
        return f"- **`{path}`**: {msg}"
    return f"- {msg}"


def _run_quick_demo(sc: Scenario, cs: CompiledScenario, demo_p: int, demo_s: int) -> None:
    """Generate a compact demo dataset and evaluate a model in one click."""
    overrides: dict[str, float] = st.session_state.get("param_overrides", {})
    seed = int(st.session_state.get("seed", 42))
    eff_sc, eff_cs, err = apply_scenario_overrides(
        sc, overrides, participants=demo_p, sessions=demo_s
    )
    if err or eff_sc is None or eff_cs is None:
        st.error("The scenario could not be prepared: " + "; ".join(m for _, m in err))
        return

    unit_pl = pluralise(eff_sc.spec.population.unit_label, demo_p)
    progress_bar = st.progress(0.0, text=f"Simulating 0 of {demo_p} {unit_pl}…")

    def _on_progress(done: int, total: int) -> None:
        frac = min(0.85, 0.85 * done / max(1, total))
        progress_bar.progress(frac, text=f"Simulated {done} of {total} {unit_pl}…")

    t0 = time.perf_counter()
    try:
        df = simulate(
            eff_sc,
            participants=demo_p,
            sessions=demo_s,
            seed=seed,
            jobs=-1,
            out=None,
            progress=_on_progress,
        )
    except Exception as exc:
        progress_bar.empty()
        show_error("The quick demo could not simulate the data.", exc)
        return
    sim_s = time.perf_counter() - t0

    progress_bar.progress(0.9, text="Training and evaluating the model…")
    stages = list(eff_cs.stages)
    n_splits = min(5, max(2, int(df["participant_id"].nunique())))
    try:
        cached_train_evaluate(
            df,
            tuple((str(n), float(m)) for n, m in stages),
            level="session",
            n_splits=n_splits,
            seed=0,
            top_k=15,
        )
    except Exception as exc:
        progress_bar.empty()
        show_error("The quick demo could not train the model.", exc)
        return

    total_s = time.perf_counter() - t0
    progress_bar.progress(1.0, text="Done. Opening the results…")

    validated_yaml = st.session_state.get("validated_yaml", "")
    provenance = current_run_signature(
        validated_yaml,
        eff_sc,
        seed,
        participants=demo_p,
        sessions=demo_s,
    )

    st.session_state["dataset"] = {
        "df": df,
        "features_path": None,
        "out_dir": None,
        "manifest": None,
        "provenance": provenance,
        "stages": stages,
        "stages_source": "quick demo",
        "label_node": eff_cs.label_node,
        "scenario_name": eff_sc.name,
        "warnings": df.attrs.get("warnings") or {},
        "raw_dir": None,
        "raw_sessions": [],
        "is_quick_demo": True,
        "demo_participants": demo_p,
        "demo_sessions": demo_s,
        "timings_s": {"simulate": round(sim_s, 3), "total": round(total_s, 3)},
    }
    st.session_state["_next_step"] = "Train & evaluate"
    st.rerun()


def _apply_yaml_text(yaml_text: str, *, message: str = "Edited the YAML") -> bool:
    """Validate ``yaml_text`` (full or draft) and apply it to ``validated_yaml``. Returns True if applied."""
    source = st.session_state.get("validated_source")
    new_sc, new_cs, new_issues = compile_yaml_text(yaml_text, source)
    if new_issues or new_sc is None or new_cs is None:
        new_draft_cs, _ = compile_draft_yaml(yaml_text, source)
        if new_draft_cs is not None:
            st.session_state.pop("yaml_draft_issues", None)
            if yaml_text != st.session_state.get("validated_yaml", ""):
                apply_edit(yaml_text, message)
            return True
        st.session_state["yaml_draft_issues"] = list(new_issues) or [("", "Scenario validation failed.")]
        return False
    st.session_state.pop("yaml_draft_issues", None)
    if yaml_text != st.session_state.get("validated_yaml", ""):
        apply_edit(yaml_text, message)
    return True


def _render_unapplied_draft_notice() -> None:
    """Single consistent notice (shared by Overview and Build) for unapplied YAML edits."""
    draft_text = st.session_state.get("yaml_draft", "")
    draft_issues = st.session_state.get("yaml_draft_issues") or []
    with st.container(border=True):
        c_msg, c_apply, c_open, c_disc = st.columns([3.2, 1.15, 0.95, 1.05], vertical_alignment="center")
        if draft_issues:
            n = len(draft_issues)
            first_path, first_msg = draft_issues[0]
            first_line = _format_issue_line(draft_text, first_path, first_msg).lstrip("- ")
            extra = f" (+{n - 1} more — open **YAML** to fix)" if n > 1 else ""
            c_msg.markdown(
                f":orange[:material/warning:] **Unapplied YAML draft ({n} problem{'s' if n != 1 else ''}).** "
                f"{first_line}{extra}  \n"
                "Your last valid version is still active in Steps 2–5."
            )
        else:
            c_msg.markdown(
                ":material/code: **Unapplied YAML edits.** "
                "Apply them now, review them in **YAML**, or discard the draft."
            )
        if c_apply.button(
            "Apply YAML draft",
            type="primary" if not draft_issues else "secondary",
            icon=":material/check:",
            key="step1_apply_yaml_draft",
            disabled=bool(draft_issues),
            help="Fix validation problems in YAML first." if draft_issues else "Validate and apply your YAML edits.",
            width="stretch",
        ):
            _apply_yaml_text(draft_text, message="Applied YAML draft")
            st.rerun()
        c_open.button("Open YAML", key="step1_open_yaml", width="stretch", on_click=open_yaml_mode)
        c_disc.button("Discard draft", key="step1_discard_draft", width="stretch", on_click=discard_yaml_draft)


def _render_effects_list(
    connections: list[E.Connection],
    *,
    peer_attr: str,
    empty_caption: str,
) -> None:
    if not connections:
        st.caption(empty_caption)
        return
    grouped: OrderedDict[str, list[str]] = OrderedDict()
    for conn in connections:
        peer = getattr(conn, peer_attr)
        bucket = grouped.setdefault(peer, [])
        if conn.effect not in bucket:
            bucket.append(conn.effect)
    lines: list[str] = []
    for peer, effects in grouped.items():
        if len(effects) == 1:
            lines.append(f"- **{peer}** — {effects[0]}")
        else:
            lines.append(f"- **{peer}**")
            for eff in effects:
                lines.append(f"  - {eff}")
    st.markdown("\n".join(lines))


def _on_pick_hidden() -> None:
    val = st.session_state.get("diagram_focus_hidden")
    if val is not None:
        st.session_state["diagram_focus_measured"] = None
    st.session_state["diagram_focus_node"] = val


def _on_pick_measured() -> None:
    val = st.session_state.get("diagram_focus_measured")
    if val is not None:
        st.session_state["diagram_focus_hidden"] = None
    st.session_state["diagram_focus_node"] = val


def render_scenario_tab(
    sc: Scenario | None,
    cs: CompiledScenario | None,
    issues: list[tuple[str, str]],
    *,
    draft_cs: CompiledScenario | None = None,
    draft_missing: list[str] | None = None,
) -> None:
    st.header("1. Scenario")
    st.markdown(
        "A scenario defines the **hidden factors** that drive a set of **measurements**, the sensor noise added "
        "to those measurements, and the **target** the model tries to predict."
    )

    is_draft = (sc is None or cs is None) and draft_cs is not None
    active_cs = cs if cs is not None else draft_cs
    missing_items = list(draft_missing or (draft_cs.draft_missing if draft_cs is not None else []))

    # ---- Validation errors on the loaded scenario itself (e.g. broken file on disk) ----
    if not is_draft and (issues or sc is None or cs is None):
        draft_text = st.session_state.get("yaml_draft", st.session_state.get("validated_yaml", ""))
        n = len(issues)
        st.error(
            f"Scenario validation failed with {n} problem{'s' if n != 1 else ''}. Fix "
            f"{'it' if n == 1 else 'them'} in the YAML below and click **Validate & apply**, or "
            "**Reset to file**:"
        )
        for path, msg in issues:
            st.markdown(_format_issue_line(draft_text, path, msg))
        _render_yaml_editor(sc)
        return

    assert active_cs is not None

    for _path, _msg in active_cs.warnings:
        st.warning(_msg)

    mode = st.segmented_control(
        "View",
        ["Overview", "Build", "YAML"],
        default="Overview",
        key="scenario_mode",
        label_visibility="collapsed",
        format_func=lambda m: {
            "Overview": ":material/dashboard: Overview",
            "Build": ":material/construction: Build: add, connect, change",
            "YAML": ":material/code: YAML",
        }[m],
    ) or "Overview"

    if mode != "YAML" and has_unapplied_yaml_draft():
        _render_unapplied_draft_notice()

    if mode == "Build":
        render_build_view(sc, active_cs)
        return

    st.session_state.pop("_build_dialog", None)  # a dialog left open in Build doesn't follow you elsewhere

    if mode == "YAML":
        _render_yaml_editor(sc, draft_cs=draft_cs)
        return

    # ---- Overview mode -------------------------------------------------------
    spec = active_cs.spec
    pop = spec.population
    if is_draft or sc is None or cs is None:
        with st.container(border=True):
            d_left, d_right = st.columns([3.0, 1.5], vertical_alignment="center")
            with d_left:
                st.markdown(f"### Finish building {spec.name}")
                if spec.description:
                    st.caption(spec.description.strip())
                checks = [
                    (bool(active_cs.blocks), "At least one hidden factor"),
                    (bool(active_cs.label_node), "Target chosen"),
                    (bool(active_cs.channels), "At least one measurement (needed for training)"),
                ]
                lines = [
                    f"- {':material/check_circle:' if ok else ':material/radio_button_unchecked:'} {lbl}"
                    for ok, lbl in checks
                ]
                st.markdown("\n".join(lines))
                if missing_items:
                    st.caption("Still needed before simulating: " + "; ".join(missing_items) + ".")
            with d_right:
                if st.button(
                    "Open Build to add variables →",
                    type="primary",
                    width="stretch",
                    icon=":material/construction:",
                    key="overview_open_build",
                ):
                    st.session_state["_pending_scenario_mode"] = "Build"
                    st.rerun()
    else:
        demo_p = min(100, max(2, int(pop.participants)))
        demo_s = min(3, max(1, int(pop.sessions_per_participant)))
        unit_pl = pluralise(pop.unit_label, demo_p)
        sess_pl = pluralise(pop.session_label, demo_s)

        seed = int(st.session_state.get("seed", 42))
        changed = changed_knobs(sc)
        knob_note = ", ".join(f"`{k}={v:g}`" for k, v in changed) if changed else "default knobs"
        dataset = st.session_state.get("dataset")
        ds_mismatches = live_dataset_mismatches(sc, dataset)

        with st.container(border=True):
            q_left, q_right = st.columns([3.0, 1.5], vertical_alignment="center")
            with q_left:
                if spec.description:
                    st.markdown(spec.description.strip())
                if dataset is None:
                    st.markdown(
                        f"**Try a quick demo:** simulate **{demo_p} {unit_pl} × {demo_s} {sess_pl}** with "
                        f"**{sc.name}** and evaluate how well a model predicts **{cs.label_node}** — in one click."
                    )
                    st.caption(f"Uses Step 2 settings: seed **{seed}**, {knob_note}.")
                else:
                    if ds_mismatches:
                        st.caption(
                            f":orange[:material/warning: Active dataset is out of date ({'; '.join(ds_mismatches[:2])}).] "
                            f"Next quick demo ({demo_p} {unit_pl} × {demo_s} {sess_pl}) uses seed **{seed}**, {knob_note}."
                        )
                    else:
                        prov_cap = dataset_provenance_caption(dataset)
                        st.caption(
                            f"Active dataset: {prov_cap} · Quick demo ({demo_p} {unit_pl} × {demo_s} {sess_pl}) uses seed **{seed}**, {knob_note}."
                            if prov_cap
                            else f"Quick demo ({demo_p} {unit_pl} × {demo_s} {sess_pl}) uses seed **{seed}**, {knob_note}."
                        )
            with q_right:
                if dataset is None:
                    run_demo = st.button("Run quick demo", type="primary", width="stretch", icon=":material/play_arrow:")
                else:
                    results_label = "View earlier results →" if ds_mismatches else "View latest results →"
                    st.button(
                        results_label,
                        type="primary" if not ds_mismatches else "secondary",
                        width="stretch",
                        on_click=lambda: st.session_state.__setitem__("active_step", "Train & evaluate"),
                    )
                    run_demo = st.button(
                        "Run quick demo",
                        type="primary" if ds_mismatches else "secondary",
                        width="stretch",
                        icon=":material/play_arrow:",
                        help="Runs a fresh quick demo in memory and replaces the active dataset in this session (saved files on disk are untouched).",
                    )
            if run_demo:
                _run_quick_demo(sc, cs, demo_p, demo_s)

    # ---- Compact scenario summary --------------------------------------------
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Hidden factors",
        str(len(active_cs.blocks)),
        help="Underlying traits and states that are not measured directly (technical name: building blocks).",
    )
    m2.metric(
        "Measurements",
        str(len(active_cs.channels)),
        help="Recorded sensor signals and events (technical name: channels).",
    )
    m3.metric(
        "Connections",
        str(len(active_cs.edges)),
        help="Direct links from hidden factors to other hidden factors and measurements.",
    )
    m4.metric(
        "Summary features",
        str(len(active_cs.feature_names())),
        help="Summary numbers calculated per session from the noisy measurements.",
    )
    if active_cs.label_node:
        stage_text = ", ".join(f"**{name}** (up to {mx:g})" for name, mx in active_cs.stages)
        target_line = f":material/flag: **Target:** {active_cs.label_node} ({stage_text})"
    else:
        target_line = ":material/flag: **Target:** not chosen yet"
    st.caption(
        f"{target_line} · :material/speed: Recorded "
        f"{scope_text('frame', active_cs.clock_hz, unit_label=pop.unit_label, session_label=pop.session_label)}."
    )

    st.divider()

    # ---- Readable 3-column diagram & plain-English item explanation ----------
    hdr_l, hdr_r = st.columns([2.4, 1.3], vertical_alignment="center")
    hdr_l.subheader("How it fits together")

    if not active_cs.nodes:
        st.image(svg_for_image(build_overview_svg(active_cs)), width="stretch")
        st.caption("Open **Build** to add hidden factors, measurements and connections.")
        return

    # Keep pill selections valid across scenario changes
    if st.session_state.get("diagram_focus_hidden") not in active_cs.blocks:
        st.session_state["diagram_focus_hidden"] = None
    if st.session_state.get("diagram_focus_measured") not in active_cs.channels:
        st.session_state["diagram_focus_measured"] = None

    p_hid, p_meas = st.columns([2.1, 1.2], gap="medium")
    with p_hid:
        picked_hidden = (
            st.pills(
                "Hidden factors (pick one to inspect)",
                options=list(active_cs.blocks),
                selection_mode="single",
                key="diagram_focus_hidden",
                on_change=_on_pick_hidden,
                format_func=lambda n: f"★ {n}" if n == active_cs.label_node else n,
            )
            if active_cs.blocks
            else None
        )
    with p_meas:
        picked_measured = (
            st.pills(
                "Measurements",
                options=list(active_cs.channels),
                selection_mode="single",
                key="diagram_focus_measured",
                on_change=_on_pick_measured,
            )
            if active_cs.channels
            else None
        )

    focused: str | None = picked_hidden or picked_measured
    st.session_state["diagram_focus_node"] = focused

    with hdr_r:
        trace_mode = st.segmented_control(
            "Trace depth",
            options=["Whole chain", "Direct links"],
            default="Whole chain",
            key="diagram_trace_mode",
            disabled=(focused is None),
            label_visibility="collapsed",
            help=(
                "Pick an item below first to trace its direct links or full upstream/downstream chain."
                if focused is None
                else "Direct links highlights immediate inputs and outputs. Whole chain follows every upstream and downstream link."
            ),
        ) or "Whole chain"
    whole_chain = trace_mode == "Whole chain"

    if focused is None:
        st.image(
            svg_for_image(build_overview_svg(active_cs, focus=None, whole_chain=whole_chain)),
            width="stretch",
        )
        st.caption(
            "Read left to right: hidden factors drive measurements, sensor noise is added, and the model uses "
            "summary features to predict the target. Pick any pill above to trace its connections."
        )
    else:
        diag_col, insp_col = st.columns([1.65, 1.05], gap="medium")
        with diag_col:
            st.image(
                svg_for_image(build_overview_svg(active_cs, focus=focused, whole_chain=whole_chain)),
                width="stretch",
            )
            if whole_chain:
                st.caption(
                    "Solid arrows show direct links (teal = input, blue = affects); dashed arrows follow the rest of the "
                    "chain. Click the selected pill again to show everything."
                )
            else:
                st.caption(
                    "Teal arrows show direct inputs; blue arrows show what this item affects. "
                    "Switch to **Whole chain** to follow further links."
                )

        with insp_col:
            info = node_summary(active_cs, focused)
            incoming = E.connections_into(active_cs, focused)
            direct_children = list(dict.fromkeys(c for p, c in active_cs.edges if p == focused))
            outgoing: list[E.Connection] = []
            for child in direct_children:
                for conn in E.connections_into(active_cs, child):
                    if conn.source == focused:
                        outgoing.append(conn)

            with st.container(border=True):
                st.markdown(f"#### {focused}")
                sentence = node_sentence(active_cs, focused)
                st.markdown(sentence)
                if info["description"] and info["description"] not in sentence:
                    st.caption(f"Scenario note: {info['description']}")

                st.caption(
                    f"**Role:** {info['role']} · **Updated:** {info['measured_or_drawn']} · **How:** {info['how']}"
                )

                if info["states"]:
                    st.markdown("**Possible states:** " + ", ".join(info["states"]))
                if info["noise"]:
                    st.markdown("**Sensor noise added:** " + ", ".join(info["noise"]))

                st.markdown("**Inputs**")
                _render_effects_list(
                    incoming,
                    peer_attr="source",
                    empty_caption="No inputs from other items.",
                )
                st.markdown("**Affects**")
                empty_out = (
                    "Feeds into the summary features used by the model."
                    if active_cs.nodes[focused].observed
                    else "Does not affect any other item yet."
                )
                _render_effects_list(
                    outgoing,
                    peer_attr="target",
                    empty_caption=empty_out,
                )

                with st.expander("Technical details & YAML", expanded=False):
                    node = active_cs.nodes[focused]
                    st.markdown(f"**Technical scope:** `{node.scope}` · **Type:** `{node.type}`")
                    if node.observed and node.noise and sc is not None:
                        noise_rows = describe_noise_layers(sc, active_cs, focused)
                        st.dataframe(pd.DataFrame(noise_rows), hide_index=True, width="stretch")
                    elif node.observed and node.noise:
                        st.caption("Sensor noise: " + ", ".join(info["noise"]))
                    elif node.observed:
                        st.caption("No noise layers configured on this measurement.")
                    else:
                        st.caption("Hidden factors never receive measurement noise.")
                    if sc is not None:
                        snippet = node_yaml_snippet(sc, focused)
                    else:
                        raw_nodes = (E.load(st.session_state.get("validated_yaml", "")) or {}).get("nodes") or {}
                        snippet = E.dump({focused: raw_nodes[focused]}) if focused in raw_nodes else ""
                    st.code(snippet, language="yaml")

    if not is_draft:
        with st.expander("Show technical graph", expanded=False):
            st.caption(
                f"Full technical dependency graph grouped by time scale "
                f"({pop.unit_label} → {pop.session_label} → continuous → event)."
            )
            dot_src = to_dot(active_cs, include_pipeline=True)
            st.graphviz_chart(dot_src, width="stretch")
            g_col1, g_col2 = st.columns(2)
            with g_col1:
                st.caption("Graphviz DOT source")
                st.code(dot_src, language="dot")
            with g_col2:
                st.caption("Mermaid source")
                st.code(to_mermaid(active_cs), language="mermaid")

        st.divider()
        _, nxt_col = st.columns([3.8, 1.5])
        nxt_col.button(
            "Next: Parameters →",
            key="overview_next_parameters",
            icon=":material/arrow_forward:",
            width="stretch",
            on_click=lambda: st.session_state.__setitem__("active_step", "Parameters"),
        )


def _render_yaml_editor(sc: Scenario | None, *, draft_cs: CompiledScenario | None = None) -> None:
    """Dedicated safe YAML editing view: validates drafts before updating ``validated_yaml``."""
    st.caption(
        "Edit the scenario YAML directly. Changes only apply to Steps 2–5 after you click **Validate & apply**, "
        "and every applied edit can be undone in **Build**."
    )

    # Streamlit drops a widget's state when the widget is not rendered (e.g. on another step or mode),
    # so the text lives in the non-widget key `yaml_draft` and the editor re-seeds from it.
    if "yaml_editor" not in st.session_state:
        st.session_state["yaml_editor"] = st.session_state.get(
            "yaml_draft", st.session_state.get("validated_yaml", "")
        )
    yaml_text = st.text_area(
        "Edit YAML directly and click Validate & apply",
        key="yaml_editor",
        height=420,
        label_visibility="collapsed",
    )
    st.session_state["yaml_draft"] = yaml_text

    draft_issues: list[tuple[str, str]] = st.session_state.get("yaml_draft_issues") or []
    is_dirty = yaml_text != st.session_state.get("validated_yaml", "")

    if draft_issues:
        n = len(draft_issues)
        st.error(
            f"Your draft has {n} problem{'s' if n != 1 else ''}. "
            "Your last valid version is still active in Steps 2–5.",
            icon=":material/error:",
        )
        for path, msg in draft_issues:
            st.markdown(_format_issue_line(yaml_text, path, msg))
    elif is_dirty:
        st.info(
            "You have unapplied YAML edits. Click **Validate & apply** to use them in Steps 2–5, "
            "or **Discard draft** to revert.",
            icon=":material/code:",
        )

    col_val, col_disc, col_reset, col_dl, _ = st.columns([1.4, 1.2, 1.2, 1.2, 1.6])
    if col_val.button("Validate & apply", type="primary", width="stretch", key="yaml_validate_apply"):
        _apply_yaml_text(yaml_text, message="Edited the YAML")
        st.rerun()

    col_disc.button(
        "Discard draft",
        disabled=not (is_dirty or bool(draft_issues)),
        width="stretch",
        key="yaml_discard_draft",
        on_click=discard_yaml_draft,
    )

    selected_path = st.session_state.get("selected_scenario_path", "")
    col_reset.button(
        "Reset to file",
        disabled=not bool(selected_path),
        width="stretch",
        key="yaml_reset_to_file",
        on_click=(request_nav_action if selected_path else None),
        args=(("reload", selected_path) if selected_path else ()),
    )

    dl_name = sc.name if sc is not None else (draft_cs.spec.name if draft_cs is not None else "scenario")
    file_name = f"{dl_name}.yaml"
    col_dl.download_button(
        "Download YAML",
        data=yaml_text,
        file_name=file_name,
        mime="text/yaml",
        width="stretch",
    )
