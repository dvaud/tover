"""Step 2: Scenario parameters, population overrides, and random seed."""

from __future__ import annotations

import streamlit as st

from gui.state import live_dataset_mismatches, pluralise
from sdg import Scenario
from sdg.describe import dist_text, param_descriptions, param_usage
from sdg.validate import CompiledScenario

# Backwards-compatible alias for unit tests importing _pluralise.
_pluralise = pluralise


def _cap(word: str) -> str:
    return word[0].upper() + word[1:] if word else ""


def _slider_bounds(default_val: float, current_val: float | None = None) -> tuple[float, float, float]:
    """Compute sensible slider bounds and step for an arbitrary numeric parameter."""
    d = float(default_val)
    cur = d if current_val is None else float(current_val)
    if d == 0.0:
        lo_base, hi_base = -5.0, 5.0
    elif d > 0.0:
        hi_base = max(3.0 * abs(d), 3.0)
        lo_base = 0.0
    else:
        hi_base = max(3.0 * abs(d), 3.0)
        lo_base = -hi_base
    lo = min(lo_base, cur)
    hi = max(hi_base, cur)
    span = hi - lo
    step = 0.05 if span <= 10 else (0.1 if span <= 50 else 1.0)
    return float(lo), float(hi), float(step)


def _format_usage(places: list[str], *, max_items: int = 4, max_chars: int = 120) -> str:
    """Format where a scenario parameter is used, or warn when it is unused."""
    if not places:
        return ":orange[Not used anywhere in this scenario]"
    shown: list[str] = []
    total_len = 0
    for item in places:
        if len(shown) >= max_items:
            break
        add_len = len(item) + (2 if shown else 0)
        if shown and total_len + add_len > max_chars:
            break
        shown.append(item)
        total_len += add_len
    remaining = len(places) - len(shown)
    body = ", ".join(shown)
    if remaining > 0:
        body += f" (+{remaining} more)"
    return f"Affects: {body}"


def _sync_from_slider(param_name: str, s_key: str, n_key: str) -> None:
    val = float(st.session_state[s_key])
    st.session_state[n_key] = val
    st.session_state["param_overrides"][param_name] = val


def _sync_from_num(param_name: str, s_key: str, n_key: str) -> None:
    val = float(st.session_state[n_key])
    st.session_state[s_key] = val
    st.session_state["param_overrides"][param_name] = val


def _reset_one_param(param_name: str, default_val: float, s_key: str, n_key: str) -> None:
    val = float(default_val)
    st.session_state["param_overrides"][param_name] = val
    st.session_state[s_key] = val
    st.session_state[n_key] = val


def _reset_all_params(prefix: str, scenario_name: str, base_defaults: dict[str, float]) -> None:
    st.session_state["param_overrides"] = {k: float(v) for k, v in base_defaults.items()}
    for pname, pval in base_defaults.items():
        st.session_state[f"{prefix}slider_{scenario_name}_{pname}"] = float(pval)
        st.session_state[f"{prefix}num_{scenario_name}_{pname}"] = float(pval)


def render_knob_controls(
    sc: Scenario,
    *,
    key_prefix: str = "param_",
    show_usage: bool = True,
) -> None:
    """Render synced slider + numeric + reset controls for ``sc.params`` backed by ``param_overrides``."""
    defaults = sc.params
    if not defaults:
        st.info(
            "This scenario has no knobs yet. Add named sliders in **Step 1 → Build** (under **Knobs (params)**) "
            "or under `params:` in YAML, then use their names in connections or formulas."
        )
        if show_usage:
            if st.button(
                "Add knobs in Step 1 → Build",
                icon=":material/construction:",
                key=f"{key_prefix}goto_build_knobs",
            ):
                st.session_state["_next_step"] = "Scenario"
                st.session_state["_pending_scenario_mode"] = "Build"
                st.rerun()
        return

    descriptions = param_descriptions(st.session_state.get("validated_yaml", ""))
    usage_map = param_usage(sc) if show_usage else {}

    overrides: dict[str, float] = dict(st.session_state.get("param_overrides", {}))
    overrides = {k: float(overrides.get(k, v)) for k, v in defaults.items()}
    st.session_state["param_overrides"] = overrides

    for name, raw_default in defaults.items():
        default_val = float(raw_default)
        cur_val = float(st.session_state["param_overrides"][name])
        s_key = f"{key_prefix}slider_{sc.name}_{name}"
        n_key = f"{key_prefix}num_{sc.name}_{name}"
        r_key = f"{key_prefix}reset_{sc.name}_{name}"

        # Keep widget keys aligned with param_overrides (e.g. after edits on another tab or reload).
        if s_key not in st.session_state or abs(float(st.session_state[s_key]) - cur_val) > 1e-9:
            st.session_state[s_key] = cur_val
        if n_key not in st.session_state or abs(float(st.session_state[n_key]) - cur_val) > 1e-9:
            st.session_state[n_key] = cur_val

        active_val = float(st.session_state[n_key])
        delta = active_val - default_val
        is_changed = abs(delta) > 1e-9
        lo, hi, step = _slider_bounds(default_val, active_val)

        desc = descriptions.get(name)
        changed_tag = " :orange[● (changed)]" if is_changed else ""
        slider_label = f"**{name}**" + (f" · {desc}" if desc else "") + changed_tag

        if show_usage:
            c_slider, c_num, c_def, c_rst = st.columns([3.1, 1.15, 1.0, 0.45], vertical_alignment="center")
        else:
            c_slider, c_num, c_rst = st.columns([2.9, 1.2, 0.5], vertical_alignment="center")
            c_def = None

        with c_slider:
            st.slider(
                slider_label,
                min_value=lo,
                max_value=hi,
                step=step,
                key=s_key,
                on_change=_sync_from_slider,
                args=(name, s_key, n_key),
            )
            if show_usage:
                st.caption(_format_usage(usage_map.get(name, [])))
        with c_num:
            st.number_input(
                f"Exact {name}",
                step=step,
                format="%.3f",
                key=n_key,
                on_change=_sync_from_num,
                args=(name, s_key, n_key),
                label_visibility="collapsed",
            )
        if c_def is not None:
            with c_def:
                if not is_changed:
                    st.caption(f"default: {default_val:g}")
                else:
                    st.caption(f"default: {default_val:g} ({delta:+g})")
        with c_rst:
            st.button(
                "",
                icon=":material/restart_alt:",
                key=r_key,
                disabled=not is_changed,
                help=f"Reset {name} to default ({default_val:g})",
                on_click=_reset_one_param,
                args=(name, default_val, s_key, n_key),
            )

    overrides = dict(st.session_state["param_overrides"])
    changed = {k: (float(defaults[k]), v) for k, v in overrides.items() if abs(v - float(defaults[k])) > 1e-9}

    col_rst, col_info = st.columns([1.8, 3.8])
    col_rst.button(
        "Reset knobs to defaults",
        icon=":material/restart_alt:",
        key=f"{key_prefix}reset_all_{sc.name}",
        width="stretch",
        disabled=not bool(changed),
        on_click=_reset_all_params,
        args=(key_prefix, sc.name, dict(defaults)),
    )
    if changed:
        summary = ", ".join(f"**{k}**: {d:g} → **{v:g}**" for k, (d, v) in changed.items())
        col_info.info(f"Changed: {summary}")
    else:
        col_info.caption("All knobs are at their scenario defaults.")


def render_parameters_tab(
    sc: Scenario | None,
    cs: CompiledScenario | None,
    issues: list[tuple[str, str]],
) -> None:
    st.header("2. Parameters & population")
    if sc is None or cs is None or issues:
        st.warning("Fix the scenario validation issues in **1. Scenario** before adjusting parameters.")
        return

    pop = sc.spec.population
    unit_lbl = (pop.unit_label or "participant").strip() or "participant"
    sess_lbl = (pop.session_label or "session").strip() or "session"
    units_pl = _pluralise(unit_lbl)
    sessions_pl = _pluralise(sess_lbl)

    st.markdown(
        f"Turn the scenario's knobs (such as sensor noise or effect strength), choose how many {units_pl} and "
        f"{sessions_pl} to simulate, and set the random seed. Changes apply immediately in **Preview session** "
        "and to the **next** dataset you generate; any dataset already generated is not automatically updated, "
        "and the scenario file itself is not changed."
    )

    # ---- Stale dataset notice -----------------------------------------------
    dataset = st.session_state.get("dataset")
    if dataset is not None:
        diffs = live_dataset_mismatches(sc, dataset)
        if diffs:
            def _goto_quick_demo() -> None:
                st.session_state["_next_step"] = "Scenario"
                st.session_state["_pending_scenario_mode"] = "Overview"

            st.warning(
                "**Your current dataset is out of date** with these settings "
                f"({'; '.join(diffs)}). Existing datasets do not update automatically — regenerate to apply "
                "your changes.",
                icon=":material/warning:",
            )
            w1, w2, _ = st.columns([1.7, 1.7, 2.6])
            w1.button(
                "Go to Step 4: Generate dataset",
                icon=":material/arrow_forward:",
                key="param_goto_generate",
                width="stretch",
                on_click=lambda: st.session_state.__setitem__("_next_step", "Generate dataset"),
            )
            w2.button(
                "Go to Step 1: Quick demo",
                icon=":material/bolt:",
                key="param_goto_quick_demo",
                width="stretch",
                on_click=_goto_quick_demo,
            )

    # ---- Named scenario params ----------------------------------------------
    st.subheader("Knobs (scenario parameters)")
    render_knob_controls(sc, key_prefix="param_", show_usage=True)

    st.divider()

    # ---- Population & seed --------------------------------------------------
    st.subheader("Population & random seed")

    cur_pop_p = int(st.session_state.get("pop_participants", pop.participants))
    cur_pop_s = int(st.session_state.get("pop_sessions", pop.sessions_per_participant))
    cur_pop_seed = int(st.session_state.get("seed", 42))

    if st.session_state.get("pop_participants_input") != cur_pop_p:
        st.session_state["pop_participants_input"] = cur_pop_p
    if st.session_state.get("pop_sessions_input") != cur_pop_s:
        st.session_state["pop_sessions_input"] = cur_pop_s
    if st.session_state.get("pop_seed_input") != cur_pop_seed:
        st.session_state["pop_seed_input"] = cur_pop_seed

    def _sync_pop_participants() -> None:
        st.session_state["pop_participants"] = int(st.session_state["pop_participants_input"])

    def _sync_pop_sessions() -> None:
        st.session_state["pop_sessions"] = int(st.session_state["pop_sessions_input"])

    def _sync_pop_seed() -> None:
        st.session_state["seed"] = int(st.session_state["pop_seed_input"])

    p_col1, p_col2, p_col3 = st.columns(3)
    with p_col1:
        participants = int(
            st.number_input(
                _cap(units_pl),
                min_value=2,
                max_value=50000,
                step=10,
                key="pop_participants_input",
                on_change=_sync_pop_participants,
                help=f"Scenario default: {pop.participants}",
            )
        )
        st.session_state["pop_participants"] = participants
    with p_col2:
        sessions = int(
            st.number_input(
                f"{_cap(sessions_pl)} per {unit_lbl}",
                min_value=1,
                max_value=100,
                step=1,
                key="pop_sessions_input",
                on_change=_sync_pop_sessions,
                help=f"Scenario default: {pop.sessions_per_participant}",
            )
        )
        st.session_state["pop_sessions"] = sessions
    with p_col3:
        seed = int(
            st.number_input(
                "Random seed",
                min_value=0,
                max_value=2_147_483_647,
                step=1,
                key="pop_seed_input",
                on_change=_sync_pop_seed,
                help="The same seed and settings always reproduce exactly the same synthetic dataset.",
            )
        )
        st.session_state["seed"] = seed

    session_len_text = f"{dist_text(pop.session_minutes)} minutes"
    st.markdown(
        f"**{participants * sessions:,} {sessions_pl}** in total · {pop.days_between_sessions:g} days between "
        f"{sessions_pl} · {sess_lbl} length: {session_len_text}."
    )
    st.caption(
        f"Scenario defaults: {pop.participants} {units_pl} × {pop.sessions_per_participant} {sessions_pl}. "
        f"{_cap(sess_lbl)} length and spacing are set in the scenario file."
    )

    def _reset_population(default_p: int, default_s: int) -> None:
        st.session_state["pop_participants"] = default_p
        st.session_state["pop_sessions"] = default_s
        st.session_state["pop_participants_input"] = default_p
        st.session_state["pop_sessions_input"] = default_s
        st.session_state.pop("gen_participants_input", None)
        st.session_state.pop("gen_sessions_input", None)

    c_rst, _, c_next = st.columns([2.2, 2.0, 1.8], vertical_alignment="center")
    c_rst.button(
        "Reset population to scenario defaults",
        icon=":material/restart_alt:",
        on_click=_reset_population,
        args=(int(pop.participants), int(pop.sessions_per_participant)),
    )
    c_next.button(
        "Next: Preview session →",
        key="param_next_preview",
        icon=":material/arrow_forward:",
        width="stretch",
        on_click=lambda: st.session_state.__setitem__("active_step", "Preview session"),
    )
