"""Step 1, "Build" view: add, connect, change and remove hidden factors and measurements without writing YAML.

Every change goes through :mod:`sdg.edit` (which keeps the file's comments and validates the result) and is
applied to the working scenario with Undo/Redo. Nothing is written to disk until the user clicks Save.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from gui import state as _state
from gui.components import build_dialogs as D
from gui.diagram import build_overview_svg, svg_for_image
from gui.state import (
    SHIPPED_SCENARIOS,
    apply_edit,
    has_unsaved_changes,
    redo_edit,
    save_scenario_as,
    undo_edit,
)
from sdg import Scenario
from sdg import edit as E
from sdg.describe import node_sentence
from sdg.validate import CompiledScenario

ICON_HIDDEN = ":material/visibility_off:"
ICON_MEASURED = ":material/sensors:"
ICON_TARGET = ":material/flag:"


def role_icon(cs: CompiledScenario, name: str) -> str:
    if name == cs.label_node:
        return ICON_TARGET
    return ICON_MEASURED if cs.nodes[name].observed else ICON_HIDDEN


def kind_text(cs: CompiledScenario, name: str) -> str:
    node = cs.nodes[name]
    if node.type == "event":
        return "events"
    if node.type == "markov":
        return "states: " + ", ".join(node.states or [])
    if node.type == "smooth":
        return "continuous signal"
    if node.type == "random":
        return "category" if node.categorical else f"random, once per {node.scope}"
    if node.type == "formula":
        return "calculated" + ("" if node.scope == "frame" else f", once per {node.scope}")
    return node.type


def _short_formula(formula: str, limit: int = 92) -> str:
    one = E._oneline(formula)
    return one if len(one) <= limit else one[: limit - 1].rstrip() + "…"


def _blocking_nodes(exc: E.EditError) -> list[str]:
    out: list[str] = []
    for where, _ in exc.issues:
        parts = where.split(".")
        if len(parts) >= 2 and parts[0] == "nodes" and parts[1] not in out:
            out.append(parts[1])
    return out


# ---------------------------------------------------------------------------------------------------------------
def _draft_checklist_banner(cs: CompiledScenario) -> None:
    """Show a welcoming checklist while the scenario is missing nodes, a target, or measurements."""
    needs_setup = not cs.nodes or not cs.label_node
    if not needs_setup and cs.channels:
        return
    if needs_setup:
        checks = [
            (bool(cs.blocks), "Add at least one **hidden factor** (or measurement)"),
            (bool(cs.label_node), "Choose a **target** (a numeric hidden factor, once per person or session)"),
            (bool(cs.channels), "Add at least one **measurement** so a model has sensor data to learn from"),
        ]
        lines = [
            f"- {':material/check_circle:' if ok else ':material/radio_button_unchecked:'} {lbl}"
            for ok, lbl in checks
        ]
        st.info(
            "**Draft checklist** — complete these items to simulate and train:\n\n" + "\n".join(lines),
            icon=":material/construction:",
        )
    elif not cs.channels:
        st.info(
            "You have a target, so this scenario can simulate — add at least one **measurement** above so a model "
            "has sensor features to learn from.",
            icon=":material/sensors:",
        )


def _has_connectable_pair(cs: CompiledScenario) -> bool:
    for n in cs.topo:
        for asp in E.aspects(cs, n):
            if E.sources(cs, n, asp):
                return True
    return False


def _knobs_section(cs: CompiledScenario, text: str) -> None:
    """Compact expander to add or remove named knobs (params) without touching YAML."""
    from sdg.describe import param_usage

    count = len(cs.params)
    label = f"Knobs (params) — {count}" if count else "Knobs (params) — none yet"
    with st.expander(label, icon=":material/tune:"):
        st.caption(
            "Named sliders you can use in connections, formulas or noise (for example `effect` or `noise`), "
            "then adjust in Step 2."
        )
        if cs.params:
            usage = param_usage(cs)
            for pname, pval in cs.params.items():
                used_in = usage.get(pname) or []
                c_name, c_use, c_rm = st.columns([1.4, 2.8, 0.9], vertical_alignment="center")
                c_name.markdown(f"**`{pname}`** = `{pval:g}`")
                if used_in:
                    shown = ", ".join(used_in[:3]) + (f" (+{len(used_in) - 3} more)" if len(used_in) > 3 else "")
                    c_use.caption(f"Used in: {shown}")
                else:
                    c_use.caption("Unused")
                if c_rm.button(
                    "Remove",
                    key=f"rm_param_{pname}",
                    icon=":material/delete:",
                    disabled=bool(used_in),
                    help=(
                        "Remove references to this knob first."
                        if used_in
                        else f"Delete knob '{pname}'."
                    ),
                    width="stretch",
                ):
                    try:
                        new = E.delete_param(text, pname)
                    except ValueError as exc:
                        st.error(_issue_text(exc))
                    else:
                        apply_edit(new, f"Removed knob '{pname}'")
                        st.rerun()
        else:
            st.caption("No knobs defined yet.")

        st.markdown("**Add a knob**")
        if st.session_state.pop("_clear_build_param_name", False):
            st.session_state["build_param_name"] = ""
        c_n, c_v, c_btn = st.columns([2.0, 1.2, 1.0], vertical_alignment="bottom")
        new_pname = c_n.text_input("Knob name", placeholder="e.g. effect or noise", key="build_param_name")
        new_pval = c_v.number_input("Default value", value=1.0, format="%g", key="build_param_default")
        if c_btn.button("Add knob", icon=":material/add:", width="stretch", key="btn_add_param"):
            try:
                new = E.add_param(text, new_pname, float(new_pval))
            except ValueError as exc:
                st.error(_issue_text(exc))
            else:
                st.session_state["_clear_build_param_name"] = True
                apply_edit(new, f"Added knob '{new_pname.strip()}'")
                st.rerun()


def render_build_view(sc: Scenario | None, cs: CompiledScenario) -> None:
    text = st.session_state["validated_yaml"]
    toast = st.session_state.pop("_build_toast", None)
    if toast:
        st.toast(toast, icon=":material/check_circle:")

    _toolbar(sc, cs)
    _draft_checklist_banner(cs)

    names = list(cs.topo)
    can_connect = _has_connectable_pair(cs)

    # ---- Add actions: full explanatory cards when empty, compact bar once populated ----
    if not names:
        c1, c2, c3 = st.columns(3)
        with c1.container(border=True, height="stretch"):
            st.markdown(f"**{ICON_HIDDEN} Hidden factor**")
            st.button("Add hidden factor", icon=":material/add:", width="stretch", key="btn_add_hidden",
                      on_click=D.open_dialog, args=("hidden",))
            st.caption("Something that isn't measured but shapes behaviour, e.g. how impaired someone is, or fatigue.")
        with c2.container(border=True, height="stretch"):
            st.markdown(f"**{ICON_MEASURED} Measurement**")
            st.button("Add measurement", icon=":material/add:", width="stretch", key="btn_add_measured",
                      on_click=D.open_dialog, args=("measurement",))
            st.caption("What a sensor records: a continuous signal, a state that switches, or events with values.")
        with c3.container(border=True, height="stretch"):
            st.markdown("**:material/trending_flat: Connection**")
            st.button(
                "Add connection",
                icon=":material/add:",
                width="stretch",
                key="btn_add_connection",
                disabled=not can_connect,
                help=(
                    None
                    if can_connect
                    else "Add at least one item that can take inputs (and something that can drive it) first."
                ),
                on_click=D.open_dialog,
                args=("connection",),
            )
            st.caption("Say that one thing affects another, in which direction, and by how much.")

        with st.container(border=True):
            st.markdown(
                "### Blank scenario — no variables yet\n"
                "Start by adding a **hidden factor** (for example, the target the model should predict) or a "
                "**measurement** above."
            )
        _knobs_section(cs, text)
        D.render_open_dialog(text)
        return

    a1, a2, a3, _ = st.columns([1.25, 1.25, 1.2, 2.3], gap="small")
    a1.button(
        "Add hidden factor",
        icon=":material/add:",
        width="stretch",
        key="btn_add_hidden",
        help="Add something unmeasured that shapes behaviour (e.g. impairment or fatigue).",
        on_click=D.open_dialog,
        args=("hidden",),
    )
    a2.button(
        "Add measurement",
        icon=":material/add:",
        width="stretch",
        key="btn_add_measured",
        help="Add what a sensor records: continuous signal, switching state, or events.",
        on_click=D.open_dialog,
        args=("measurement",),
    )
    a3.button(
        "Add connection",
        icon=":material/add:",
        width="stretch",
        key="btn_add_connection",
        disabled=not can_connect,
        help=(
            "Connect one item so it changes another."
            if can_connect
            else "Add at least one item that can take inputs (and something that can drive it) first."
        ),
        on_click=D.open_dialog,
        args=("connection",),
    )

    selected = st.session_state.get("build_selected")
    if selected not in cs.nodes:
        selected = cs.label_node if cs.label_node in cs.nodes else names[0]
        st.session_state["build_selected"] = selected

    left, right = st.columns([1.0, 2.3], gap="large")
    with left:
        _items_list(cs, names, selected)
    with right:
        _item_editor(sc, cs, selected, text)

    _knobs_section(cs, text)

    with st.expander("All connections in one table"):
        rows = []
        for n in names:
            for c in E.connections_into(cs, n):
                rows.append({"From": c.source, "To": n, "What changes": c.where, "Effect": c.effect})
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.caption("No connections yet.")

    st.divider()
    st.subheader("How it fits together now")
    st.caption(f"Highlighting **{selected}** and its direct connections. Pick another item on the left to move the "
               "highlight.")
    st.image(svg_for_image(build_overview_svg(cs, focus=selected)), width="stretch")

    D.render_open_dialog(text)


def _toolbar(sc: Scenario | None, cs: CompiledScenario) -> None:
    undo = st.session_state.get("undo_stack") or []
    redo = st.session_state.get("redo_stack") or []
    path = st.session_state.get("selected_scenario_path", "")
    file_name = path.rsplit("/", 1)[-1] if path else "(no file)"
    unsaved = has_unsaved_changes()
    is_shipped = file_name in SHIPPED_SCENARIOS
    can_quick_save = bool(path) and not is_shipped

    with st.container(border=True):
        if can_quick_save:
            b1, b2, b3, b4, info = st.columns([0.9, 0.9, 0.9, 1.2, 3.8], vertical_alignment="center")
        else:
            b1, b2, b4, info = st.columns([0.9, 0.9, 1.4, 4.5], vertical_alignment="center")
            b3 = None

        b1.button("Undo", icon=":material/undo:", width="stretch", disabled=not undo, on_click=undo_edit,
                  help=f"Undo: {undo[-1][1]}" if undo else "Nothing to undo", key="btn_undo")
        b2.button("Redo", icon=":material/redo:", width="stretch", disabled=not redo, on_click=redo_edit,
                  help=f"Redo: {redo[-1][1]}" if redo else "Nothing to redo", key="btn_redo")
        if b3 is not None:
            if b3.button(
                "Save",
                icon=":material/save:",
                width="stretch",
                type="primary" if unsaved else "secondary",
                disabled=not unsaved,
                help=f"Save changes directly to scenarios/{file_name}",
                key="btn_quick_save",
            ):
                try:
                    p = save_scenario_as(file_name, overwrite=True)
                except (FileExistsError, ValueError) as exc:
                    st.error(str(exc))
                else:
                    st.session_state["_build_toast"] = f"Saved to scenarios/{p.name}"
                    st.rerun()
        pop_label = "Save as…" if can_quick_save else "Save copy…"
        with b4.popover(
            pop_label,
            icon=":material/save_as:",
            width="stretch",
            type="primary" if (not can_quick_save and unsaved) else "secondary",
        ):
            _save_form(sc, cs, file_name)
        if unsaved:
            action = "**Save** or **Save as…**" if can_quick_save else "**Save copy…**"
            info.markdown(f":orange-badge[:material/edit: Unsaved changes] &nbsp; working on **{file_name}**. "
                          f"Changes apply to every step right away; {action} writes them to a file.")
        else:
            info.markdown(f":green-badge[:material/check: Saved] &nbsp; **{file_name}**")


def _save_form(sc: Scenario | None, cs: CompiledScenario, file_name: str) -> None:
    shipped = file_name in SHIPPED_SCENARIOS
    scenario_name = sc.name if sc is not None else cs.spec.name
    default = f"my_{scenario_name}" if shipped else file_name.removesuffix(".yaml")
    st.markdown("**Save scenario as**")
    name = st.text_input("File name (in the scenarios folder)", value=default, key="save_file_name",
                         help="Saved as scenarios/<name>.yaml. The scenario takes this name too.")
    stem = name.strip().removesuffix(".yaml").removesuffix(".yml")
    target = f"{stem}.yaml" if stem else ""
    is_shipped_target = target in SHIPPED_SCENARIOS
    target_exists = bool(target) and (_state.SCENARIOS_DIR / target).exists()
    overwrite = False
    if is_shipped_target:
        st.caption(f"{target} is one of the example scenarios. Saving under a new name keeps the example intact.")
        overwrite = st.checkbox(f"Overwrite {target} anyway", key="save_overwrite")
    elif target_exists:
        st.caption(f"scenarios/{target} already exists.")
        overwrite = st.checkbox(f"Overwrite {target}", key="save_overwrite")
    if st.button("Save", type="primary", width="stretch", key="btn_save"):
        if (is_shipped_target or target_exists) and not overwrite:
            st.error(f"scenarios/{target} already exists. Pick another name, or tick overwrite.")
            return
        try:
            p = save_scenario_as(name, overwrite=overwrite)
        except (FileExistsError, ValueError) as exc:
            st.error(str(exc))
            if isinstance(exc, FileExistsError):
                st.caption("Pick another name, or tick overwrite.")
        else:
            st.session_state["_build_toast"] = f"Saved to scenarios/{p.name}"
            st.rerun()


def _items_list(cs: CompiledScenario, names: list[str], selected: str) -> None:
    hidden = [n for n in names if not cs.nodes[n].observed]
    measured = [n for n in names if cs.nodes[n].observed]

    def item(n: str) -> None:
        st.button(
            n,
            key=f"build_item_{n}",
            icon=role_icon(cs, n),
            type="primary" if n == selected else "secondary",
            width="stretch",
            help=f"{kind_text(cs, n)}. {cs.nodes[n].description}".strip(),
            on_click=lambda: st.session_state.__setitem__("build_selected", n),
        )

    st.markdown("**Hidden factors**")
    if hidden:
        for n in hidden:
            item(n)
    else:
        st.caption("None yet.")
    st.markdown("**Measurements**")
    if measured:
        for n in measured:
            item(n)
    else:
        st.caption("None yet.")
    if cs.label_node:
        st.caption(f"{ICON_TARGET} = the target the model predicts")
    else:
        st.caption("No target chosen yet.")


# ---------------------------------------------------------------------------------------------------------------
def _item_editor(sc: Scenario | None, cs: CompiledScenario, name: str, text: str) -> None:
    node = cs.nodes[name]
    role = "Target" if name == cs.label_node else "Measurement" if node.observed else "Hidden factor"
    color = {"Target": "orange", "Measurement": "blue", "Hidden factor": "gray"}[role]
    with st.container(border=True):
        h1, h2 = st.columns([3, 1.2], vertical_alignment="center")
        h1.markdown(f"### {name}")
        h2.badge(role, icon=role_icon(cs, name), color=color)
        st.markdown(node_sentence(cs, name))

        tab_names = ["Inputs", "Settings"] + (["Noise"] if node.observed else []) + ["Formulas"]
        tab_key = f"build_tabs_{name}"
        wanted_tab = st.session_state.pop("_build_tab_target", None)
        if wanted_tab in tab_names:
            st.session_state[tab_key] = wanted_tab
        tabs = st.tabs(tab_names, key=tab_key)
        with tabs[0]:
            _inputs_tab(cs, name, text)
        with tabs[1]:
            _settings_tab(cs, name, text)
        if node.observed:
            with tabs[2]:
                D.noise_editor(cs, name, text)
        with tabs[-1]:
            _formulas_tab(cs, name, text)


def _format_connection_line(c: E.Connection) -> str:
    if c.simple:
        return f"- {c.effect}"
    excerpt = f"`{_short_formula(c.formula)}`"
    if c.effect.startswith("used in the formula"):
        return f"- {c.where}: {excerpt}"
    return f"- {c.effect} — {excerpt}"


def _inputs_tab(cs: CompiledScenario, name: str, text: str) -> None:
    node = cs.nodes[name]
    conns = E.connections_into(cs, name)
    asp_by_key = {a.key: a for a in E.aspects(cs, name)}
    can_have_inputs = bool(asp_by_key)
    st.markdown(f"**What affects {name}**")
    if not conns:
        if can_have_inputs:
            st.caption("Nothing yet: it is drawn the same way for everyone. Add an input to make something else "
                       "change it.")
        elif node.type == "random" and not node.categorical:
            dist_name = cs.spec.nodes[name].dist.dist if cs.spec.nodes[name].dist else "random"
            if dist_name == "beta":
                st.caption("A random 0–1 (beta) value can't take inputs directly. Convert it to a calculated factor "
                           "to let other things change it while keeping its random base.")
            else:
                st.caption(f"This random factor ({dist_name}) can't take inputs directly. Convert it to a calculated "
                           "factor to let other things change it while keeping its random base.")
            if st.button("Let other things change it", icon=":material/auto_fix_high:", key=f"make_calc_{name}"):
                try:
                    new = E.make_calculated(text, name)
                except ValueError as exc:
                    st.error(_issue_text(exc))
                else:
                    apply_edit(new, f"{name} can now take inputs", select=name)
                    st.rerun()
        else:
            st.caption("This kind of item doesn't expose a direct input target here; edit its rules under Formulas.")

    by_source: dict[str, list[E.Connection]] = {}
    for c in conns:
        by_source.setdefault(c.source, []).append(c)

    for src, cl in by_source.items():
        # Pre-check removal upfront so blocking formulas are visible before clicking Remove.
        block_err: E.EditError | None = None
        try:
            E.preview_remove_connection(text, src, name)
        except E.EditError as exc:
            block_err = exc

        with st.container(border=True):
            src_role = "built-in" if src not in cs.nodes else ("measurement" if cs.nodes[src].observed
                                                                else "hidden factor")
            snode = cs.nodes.get(src)
            is_state_src = snode is not None and snode.categorical and bool(snode.states)
            can_remove_or_simplify = block_err is None or is_state_src
            rm_label = "Simplify…" if (block_err is not None and is_state_src) else "Remove"
            rm_help = (
                f"{src} is used in a complex formula and can't be removed automatically — edit under Formulas."
                if not can_remove_or_simplify
                else (
                    f"{src} picks a branch in a formula — simplify by assuming a state."
                    if block_err is not None
                    else f"Stop {src} affecting {name}. You'll see the formula change before it happens."
                )
            )

            def _is_editable(c: E.Connection) -> bool:
                if not (c.simple and c.aspect_key and c.coef is not None and c.source_term):
                    return False
                asp = asp_by_key.get(c.aspect_key)
                return asp is not None and c.kind in E.allowed_connection_kinds(asp)

            if len(cl) == 1 and _is_editable(cl[0]):
                c0 = cl[0]
                a, b_chg, b_rm = st.columns([4.2, 1.1, 1.2], vertical_alignment="center")
                a.markdown(f"**{src}** <span style='opacity:.6'>({src_role})</span>", unsafe_allow_html=True)
                a.markdown(_format_connection_line(c0))
                b_chg.button(
                    "Change",
                    key=f"chg_{src}_{name}_{c0.aspect_key}_0",
                    icon=":material/tune:",
                    width="stretch",
                    help=f"Change how much {src} affects {name}.",
                    on_click=D.open_dialog,
                    args=("edit_connection",),
                    kwargs={
                        "target": name,
                        "aspect": c0.aspect_key,
                        "source_term": c0.source_term,
                        "coef": c0.coef,
                        "knob": c0.knob,
                        "conn_kind": c0.kind,
                    },
                )
                b_rm.button(
                    rm_label,
                    key=f"rm_{src}_{name}",
                    icon=":material/link_off:",
                    width="stretch",
                    disabled=not can_remove_or_simplify,
                    help=rm_help,
                    on_click=D.open_dialog,
                    args=("remove",),
                    kwargs={"source": src, "target": name},
                )
            else:
                a, b_rm = st.columns([5, 1.2], vertical_alignment="center")
                a.markdown(f"**{src}** <span style='opacity:.6'>({src_role})</span>", unsafe_allow_html=True)
                b_rm.button(
                    rm_label,
                    key=f"rm_{src}_{name}",
                    icon=":material/link_off:",
                    width="stretch",
                    disabled=not can_remove_or_simplify,
                    help=rm_help,
                    on_click=D.open_dialog,
                    args=("remove",),
                    kwargs={"source": src, "target": name},
                )
                for idx, c in enumerate(cl):
                    if _is_editable(c):
                        ca, cb = st.columns([5, 1.2], vertical_alignment="center")
                        ca.markdown(_format_connection_line(c))
                        cb.button(
                            "Change",
                            key=f"chg_{src}_{name}_{c.aspect_key}_{idx}",
                            icon=":material/tune:",
                            width="stretch",
                            help=f"Change how much {src} affects {name}'s {c.where}.",
                            on_click=D.open_dialog,
                            args=("edit_connection",),
                            kwargs={
                                "target": name,
                                "aspect": c.aspect_key,
                                "source_term": c.source_term,
                                "coef": c.coef,
                                "knob": c.knob,
                                "conn_kind": c.kind,
                            },
                        )
                    else:
                        st.markdown(_format_connection_line(c))

            if block_err is not None:
                hint = (
                    f"**{src}** picks a branch in a formula — click **Simplify…** to assume a state, "
                    "or edit under Formulas."
                    if is_state_src
                    else f"**{src}** is used in a complex formula and can't be removed automatically."
                )
                st.caption(hint)
                st.button(
                    f"Go to {name} → Formulas",
                    key=f"goto_fx_in_{src}_{name}",
                    icon=":material/functions:",
                    on_click=D.jump_to_formulas,
                    args=(name,),
                )

    if can_have_inputs:
        st.button(f"Add an input to {name}", icon=":material/add_link:", key=f"add_in_{name}",
                  on_click=D.open_dialog, args=("connection",), kwargs={"target": name})

    kids = E.users_of(cs, name)
    st.markdown(f"**What {name} affects**")
    if kids:
        cols = st.columns(min(4, len(kids)))
        for i, k in enumerate(kids):
            cols[i % len(cols)].button(k, key=f"goto_{name}_{k}", icon=":material/arrow_forward:", width="stretch",
                                       on_click=lambda k=k: st.session_state.__setitem__("build_selected", k))
    elif cs.nodes[name].observed:
        st.caption("Measurements feed the model through their features; they don't need to affect anything.")
    elif name == cs.label_node:
        st.caption("Nothing yet. The target should affect something measurable, or the model can't predict it.")
    else:
        st.caption("Nothing yet, so it has no effect. Use 'Add connection' to make it affect something.")


def _num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _settings_tab(cs: CompiledScenario, name: str, text: str) -> None:
    node = cs.nodes[name]
    raw = E.load(text)["nodes"][name]
    key = f"set_{name}"
    fsettings = E.friendly_settings(text, name)
    with st.form(key=f"{key}_form", border=False):
        new_name = st.text_input("Name", value=name, key=f"{key}_name",
                                 help="Renaming updates every formula that uses it. For real data, use the column "
                                      "name in your files.")
        desc = st.text_input("Description (plain words; units help)", value=node.description, key=f"{key}_desc")
        fs_values: dict[str, tuple[float, float]] = {}
        for fs in fsettings:
            if fs.value is None:
                st.text_input(
                    fs.label,
                    value=str(fs.raw_expr or ""),
                    disabled=True,
                    key=f"{key}_fs_ro_{fs.key}",
                    help="Set by a formula — edit under Formulas.",
                )
                st.caption("Set by a formula — edit under Formulas.")
            else:
                val = st.number_input(
                    fs.label,
                    value=float(fs.value),
                    min_value=fs.min_value,
                    max_value=fs.max_value,
                    help=fs.help or None,
                    key=f"{key}_fs_{fs.key}",
                    format="%g",
                )
                fs_values[fs.key] = (float(fs.value), float(val))
        lo = hi = None
        numeric = not node.categorical and node.type != "event"
        if numeric:
            c1, c2 = st.columns(2)
            clip = raw.get("clip") or [None, None]
            lo = c1.text_input("Never below (blank = no limit)", value="" if clip[0] is None else f"{clip[0]:g}",
                               key=f"{key}_lo")
            hi = c2.text_input("Never above (blank = no limit)", value="" if clip[1] is None else f"{clip[1]:g}",
                               key=f"{key}_hi")
        submitted = st.form_submit_button("Apply", type="primary")
    if submitted:
        try:
            changes: list = []
            if desc != node.description:
                changes.append((["nodes", name, "description"], desc or None))
            if numeric:
                def parse(s):
                    s = (s or "").strip()
                    return None if s == "" else float(s)
                lim = [parse(lo), parse(hi)]
                if lim[0] is not None and lim[1] is not None and lim[0] >= lim[1]:
                    raise E.EditError("'Never below' must be smaller than 'Never above'.")
                if lim != list(raw.get("clip") or [None, None]):
                    changes.append((["nodes", name, "clip"], None if lim == [None, None] else lim))
            fs_updates = {k: new_v for k, (old_v, new_v) in fs_values.items() if abs(new_v - old_v) > 1e-12}
            new = E.set_fields(text, changes) if changes else text
            if fs_updates:
                new = E.update_friendly_settings(new, name, fs_updates)
            target_name = name
            if new_name.strip() != name:
                new = E.rename_node(new, name, new_name.strip())
                target_name = new_name.strip()
        except ValueError as exc:  # EditError is a ValueError; float() too
            st.error(_issue_text(exc))
        else:
            if new != text:
                apply_edit(new, f"Changed {target_name}", select=target_name)
                st.rerun()
            else:
                st.info("Nothing changed.")

    # ---- target ----------------------------------------------------------------------------------------------
    can_be_target = node.scope in ("participant", "session") and not node.categorical and not node.observed
    if name == cs.label_node:
        st.markdown("**Target stages**")
        _, val_range = D.default_stages_cached(text, name)
        hint = D.format_range_hint(name, val_range, node.clip)
        if hint:
            st.caption(hint)
        st.caption("The model's prediction is sorted into these groups. Each stage covers values up to its 'up to' "
                   "cut-off (inclusive); leave the last stage blank for 'everything above' (its upper bound is set "
                   "automatically).")
        edited = st.data_editor(
            D.stages_to_df(cs.stages),
            num_rows="dynamic",
            key=f"{key}_stages",
            hide_index=True,
            width="stretch",
            column_config={
                "stage": st.column_config.TextColumn(required=True),
                "up to": st.column_config.NumberColumn(required=False, format="%g"),
            },
        )
        if st.button("Apply stages", key=f"{key}_save_stages"):
            try:
                stages = D.stages_from_df(edited, clip=node.clip, value_range=val_range)
                new = E.set_target(text, name, stages)
            except ValueError as exc:
                st.error(_issue_text(exc))
            else:
                apply_edit(new, "Changed target stages")
                st.rerun()
    elif can_be_target:
        st.button(
            "Make this the target",
            icon=ICON_TARGET,
            key=f"{key}_target",
            help="The model will try to predict this value from the measurements (lets you set stages at the same time).",
            on_click=D.open_dialog,
            args=("target",),
            kwargs={"name": name},
        )

    # ---- delete ----------------------------------------------------------------------------------------------
    st.markdown("")
    with st.expander("Delete this item", icon=":material/delete:"):
        users = E.users_of(cs, name)
        if name == cs.label_node:
            st.caption("This is the target. Make another hidden factor the target first.")
        else:
            del_err: E.EditError | None = None
            try:
                E.delete_node(text, name)
            except E.EditError as exc:
                del_err = exc

            if del_err is None:
                st.caption(
                    f"Its connections into {', '.join(users)} are removed too." if users else "Nothing uses it."
                )
                if st.button(f"Delete {name}", type="primary", key=f"{key}_delete", icon=":material/delete_forever:"):
                    try:
                        new = E.delete_node(text, name)
                    except ValueError as exc:
                        st.error(_issue_text(exc))
                    else:
                        st.session_state.pop("build_selected", None)
                        apply_edit(new, f"Deleted {name}")
                        st.rerun()
            else:
                st.warning(
                    f"**{name}** can't be deleted automatically because it is used in complex formulas:\n\n"
                    + _issue_text(del_err)
                )
                blockers = _blocking_nodes(del_err)
                if blockers:
                    cols = st.columns(min(3, len(blockers)))
                    for i, bname in enumerate(blockers):
                        cols[i % len(cols)].button(
                            f"Go to {bname} → Formulas",
                            key=f"{key}_goto_fx_{bname}",
                            icon=":material/functions:",
                            width="stretch",
                            on_click=D.jump_to_formulas,
                            args=(bname,),
                        )
                if node.categorical and node.states:
                    st.divider()
                    st.markdown("**Or simplify formulas by assuming a state, then delete**")
                    assume = st.selectbox(
                        f"Assume {name} is always",
                        node.states,
                        key=f"{key}_del_assume",
                    )
                    try:
                        srows = E.preview_remove_state_source(text, name, assume)
                        simplified = E.remove_state_source(text, name, assume)
                        after_delete = E.delete_node(simplified, name)
                    except E.EditError as sexc:
                        st.warning(_issue_text(sexc))
                    else:
                        with st.expander(f"Preview formula changes ({len(srows)})"):
                            for where, before, after in srows:
                                st.markdown(f"`{where}`")
                                st.code(f"before: {before}\nafter:  {after}", language="text")
                        if st.button(
                            f"Delete {name} (assuming '{assume}')",
                            type="primary",
                            key=f"{key}_del_state",
                            icon=":material/delete_forever:",
                        ):
                            st.session_state.pop("build_selected", None)
                            apply_edit(after_delete, f"Deleted {name} (assuming '{assume}')")
                            st.rerun()


def _issue_text(exc: Exception) -> str:
    if isinstance(exc, E.EditError):
        return "  \n".join(f"**{p}**: {m}" if p else m for p, m in exc.issues)
    return str(exc)


def _scalar_paths(obj, path: list) -> list[tuple[list, object]]:
    """Every editable scalar inside a node, with its path (skipping names and kinds)."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("scope", "type", "observed", "description", "states", "dist", "shared", "field", "when",
                     "clip", "noise"):
                if not isinstance(v, dict) or k in ("noise",):
                    continue
            out += _scalar_paths(v, [*path, k])
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += _scalar_paths(v, [*path, i])
    elif isinstance(obj, str | int | float) and not isinstance(obj, bool):
        out.append((path, obj))
    return out


def _formulas_tab(cs: CompiledScenario, name: str, text: str) -> None:
    st.caption(
        "The exact rules behind this item. You rarely need this: inputs, settings and noise cover most changes. "
        "Formulas can use other items' names, knobs (params), `t_min` (minutes into the session), `days`, "
        "+ − × / and the functions `where(condition, a, b)`, `clip(x, low, high)`, `exp`, `log`, `sqrt`, `abs`, "
        "`minimum`, `maximum`, `sigmoid`. A state is tested like `attention == 'focused'`."
    )
    raw = E.load(text)["nodes"][name]
    entries = _scalar_paths(raw, [])
    if not entries:
        st.caption("No formulas.")
        return
    key = f"fx_{name}"
    with st.form(key=f"{key}_form", border=False):
        inputs = []
        for path, value in entries:
            label = E._path_label(cs, name, path)[0]
            inputs.append((path, value, st.text_input(f"{label}  ·  `{'.'.join(map(str, path))}`", value=str(value),
                                                      key=f"{key}_{'_'.join(map(str, path))}")))
        go = st.form_submit_button("Apply formula changes", type="primary")
    if go:
        changes = []
        for path, old, val in inputs:
            v = val.strip()
            if v != str(old):
                num = _num(v)
                changes.append((["nodes", name, *path], num if num is not None and not isinstance(old, str) else v))
        try:
            new = E.set_fields(text, changes) if changes else text
        except ValueError as exc:
            st.error(_issue_text(exc))
        else:
            if new != text:
                apply_edit(new, f"Changed formulas of {name}")
                st.rerun()
            else:
                st.info("Nothing changed.")


__all__ = ["render_build_view"]
