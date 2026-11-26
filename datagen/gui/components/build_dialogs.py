"""Guided forms (pop-up dialogs) for the Build view: add a hidden factor, a measurement or a connection; change or
remove a connection; switch target with stages; change a measurement's noise. Each form asks plain questions, shows
what will be added in words (and the YAML it writes), and only enables its button when the result is valid."""

from __future__ import annotations

import math
import re

import pandas as pd
import streamlit as st

from gui.state import apply_edit
from sdg import edit as E
from sdg.describe import node_sentence
from sdg.validate import CompiledScenario

# ---- which dialog is open lives in session state, so it survives full reruns and can be closed explicitly ------
DIALOG_KEY = "_build_dialog"


def open_dialog(kind: str, **kwargs) -> None:
    st.session_state[DIALOG_KEY] = (kind, kwargs)


def close_dialog() -> None:
    st.session_state.pop(DIALOG_KEY, None)


def jump_to_formulas(target_name: str) -> None:
    """Select ``target_name`` in Build view and open its Formulas tab."""
    st.session_state["build_selected"] = target_name
    st.session_state["_build_tab_target"] = "Formulas"
    close_dialog()


def render_open_dialog(text: str) -> None:
    """Show the dialog that is open, if any (call once per run, from the Build view)."""
    entry = st.session_state.get(DIALOG_KEY)
    if not entry:
        return
    kind, kwargs = entry
    fn = {
        "hidden": add_hidden_dialog,
        "measurement": add_measurement_dialog,
        "connection": add_connection_dialog,
        "edit_connection": edit_connection_dialog,
        "remove": remove_connection_dialog,
        "target": target_dialog,
    }.get(kind)
    if fn is None:
        close_dialog()
        return
    fn(text, **kwargs)


@st.cache_data(max_entries=8, show_spinner=False)
def typical_ranges(text: str) -> dict[str, tuple[float, float, float]]:
    try:
        return {k: (r.low, r.high, r.median) for k, r in E.typical_ranges(text).items()}
    except Exception:  # a range hint is a nicety; never block a form on it
        return {}


@st.cache_data(max_entries=16, show_spinner=False)
def default_stages_cached(text: str, name: str) -> tuple[list[dict], tuple[float, float] | None]:
    return E.default_stages_for_node(text, name)


def stages_to_df(stages: list[tuple[str, float]] | list[dict]) -> pd.DataFrame:
    """Build a DataFrame for the stages editor with the last stage's 'up to' blank ('everything above')."""
    rows = []
    n = len(stages)
    for i, item in enumerate(stages):
        sname, mx = (item["name"], item["max"]) if isinstance(item, dict) else item
        rows.append({"stage": str(sname), "up to": None if i == n - 1 else float(mx)})
    return pd.DataFrame(rows)


def stages_from_df(
    df: pd.DataFrame,
    *,
    clip: tuple[float | None, float | None] | None = None,
    value_range: tuple[float, float] | None = None,
) -> list[tuple[str, float]]:
    raw_rows: list[tuple[str, float | None]] = []
    for _, r in df.iterrows():
        sname = "" if pd.isna(r.get("stage")) else str(r["stage"]).strip()
        if not sname:
            continue
        up = r.get("up to")
        val = None if pd.isna(up) else float(up)
        raw_rows.append((sname, val))
    return E.resolve_stages(raw_rows, clip=clip, value_range=value_range)


def format_range_hint(
    name: str,
    val_range: tuple[float, float] | None,
    clip: tuple[float | None, float | None] | None = None,
) -> str:
    parts: list[str] = []
    if val_range is not None:
        parts.append(f"Typically **{_g(val_range[0])}–{_g(val_range[1])}**")
    if clip and any(c is not None for c in clip):
        lo = "−∞" if clip[0] is None else f"{clip[0]:g}"
        hi = "+∞" if clip[1] is None else f"{clip[1]:g}"
        parts.append(f"clipped to **{lo}–{hi}**")
    return f"**{name}**: " + "; ".join(parts) + "." if parts else ""


def _clear(prefix: str) -> None:
    for k in list(st.session_state):
        if str(k).startswith(prefix):
            del st.session_state[k]


def _issues(exc: Exception) -> str:
    if isinstance(exc, E.EditError):
        return "  \n".join(f"**{p}**: {m}" if p else m for p, m in exc.issues)
    return str(exc)


def _g(x: float) -> str:
    return f"{x:.3g}"


def _preview(candidate: str | None, error: str | None, name: str) -> None:
    """Show the result of a form in words (or what's wrong)."""
    if not name and error in (None, E.NAME_MISSING):  # nothing typed yet: a hint, not a warning
        st.caption(":material/edit: Give it a name to see what will be added.")
        return
    if error:
        st.warning(error, icon=":material/info:")
        return
    if candidate is None:
        return
    cs2 = E.compiled(candidate)
    st.success(node_sentence(cs2, name), icon=":material/visibility:")
    with st.expander("Show the YAML this writes"):
        body = E.load(candidate)["nodes"][name]
        st.code(E.dump({name: body}), language="yaml")


def _limits(prefix: str, *, default_floor: bool = False) -> tuple[float | None, float | None]:
    with st.expander("Limits (optional)", expanded=default_floor):
        c1, c2 = st.columns(2)
        lo_on = c1.checkbox("Never below", value=default_floor, key=f"{prefix}lo_on")
        lo = c1.number_input("Lowest value", value=0.0, key=f"{prefix}lo", disabled=not lo_on, format="%g",
                             label_visibility="collapsed")
        hi_on = c2.checkbox("Never above", value=False, key=f"{prefix}hi_on")
        hi = c2.number_input("Highest value", value=1.0, key=f"{prefix}hi", disabled=not hi_on, format="%g",
                             label_visibility="collapsed")
    return (lo if lo_on else None, hi if hi_on else None)


# ---------------------------------------------------------------------------------------------------------------
# switch target + stages atomically
# ---------------------------------------------------------------------------------------------------------------
@st.dialog("Make this the target", width="medium", on_dismiss=close_dialog)
def target_dialog(text: str, name: str) -> None:
    cs = E.compiled(text)
    if name not in cs.nodes:
        close_dialog()
        return
    node = cs.nodes[name]
    st.caption("The model will try to predict this hidden factor from the measurements, sorted into these stages.")
    def_stages, val_range = default_stages_cached(text, name)
    hint = format_range_hint(name, val_range, node.clip)
    if hint:
        st.info(hint, icon=":material/straighten:")
    st.caption("Each stage covers values up to its 'up to' cut-off (inclusive). Leave the last stage blank for "
               "'everything above' — its upper bound is set automatically to cover the range.")
    edited = st.data_editor(
        stages_to_df(def_stages),
        num_rows="dynamic",
        key=f"tgt_stages_{name}",
        hide_index=True,
        width="stretch",
        column_config={
            "stage": st.column_config.TextColumn(required=True),
            "up to": st.column_config.NumberColumn(required=False, format="%g"),
        },
    )
    candidate, error = None, None
    try:
        stages = stages_from_df(edited, clip=node.clip, value_range=val_range)
        candidate = E.set_target(text, name, stages)
    except ValueError as exc:
        error = _issues(exc)
    if error:
        st.warning(error)
    c1, c2 = st.columns(2)
    if c1.button("Set as target", type="primary", disabled=candidate is None, icon=":material/flag:",
                 width="stretch", key="tgt_go"):
        apply_edit(candidate, f"{name} is now the target", select=name)
        close_dialog()
        st.rerun()
    if c2.button("Cancel", width="stretch", key="tgt_cancel"):
        close_dialog()
        st.rerun()


# ---------------------------------------------------------------------------------------------------------------
# add a hidden factor
# ---------------------------------------------------------------------------------------------------------------
WHEN = {"Once per person": "participant", "Once per session": "session", "Continuously": "frame"}
SLOW_KINDS = {
    "A random amount": "Each person (or session) gets their own value, drawn at random.",
    "Calculated from other things": "Starts at a fixed value; inputs you connect move it up or down.",
    "Yes / no": "True for some people (or sessions), false for others.",
    "One of several categories": "e.g. a type of device, or a group someone belongs to.",
}
FAST_KINDS = {
    "Drifts smoothly": "A level that moves gradually during the session, e.g. arousal or temperature.",
    "Switches between states": "Spends a while in one state, then switches, e.g. focused / distracted.",
    "Calculated from other things": "Worked out at every moment from other values, e.g. fatigue from time.",
}
SHAPES = {
    "Around a typical value": "e.g. a mood score; can go below zero",
    "Positive, sometimes much larger": "e.g. a reaction time or a size; never below zero",
    "Between 0 and 1": "e.g. a severity score or a proportion",
    "Anywhere in a range": "every value between a minimum and a maximum is equally likely",
}


@st.dialog("Add a hidden factor", width="large", on_dismiss=close_dialog)
def add_hidden_dialog(text: str) -> None:
    p = "hf_"
    cs = E.compiled(text)
    st.caption("A hidden factor is never measured. It matters because it changes other things, which you connect "
               "after adding it.")
    c1, c2 = st.columns([1, 2])
    name = c1.text_input("Name", key=f"{p}name", placeholder="e.g. motivation")
    desc = c2.text_input("What is it? (plain words; units help)", key=f"{p}desc",
                         placeholder="e.g. how motivated the person is, 0 = not at all")
    when_label = st.segmented_control("How often does it change?", list(WHEN), default="Once per person",
                                      key=f"{p}when") or "Once per person"
    scope = WHEN[when_label]
    kinds = FAST_KINDS if scope == "frame" else SLOW_KINDS
    kind = st.radio("What kind of value is it?", list(kinds), captions=list(kinds.values()), key=f"{p}kind_{scope}",
                    horizontal=False)

    body = None
    error = None
    can_be_target = False
    try:
        if kind == "A random amount":
            shape = st.radio("Which shape?", list(SHAPES), captions=list(SHAPES.values()), key=f"{p}shape",
                             horizontal=True)
            c1, c2 = st.columns(2)
            if shape == "Around a typical value":
                typical = c1.number_input("Typical value", value=0.0, key=f"{p}typ_n", format="%g")
                spread = c2.number_input("Give or take (spread)", value=1.0, min_value=0.0, key=f"{p}spr_n",
                                         format="%g", help="About two in three values fall within ± this amount.")
                clip = _limits(p)
                body = E.body_random(scope, "around", typical=typical, spread=spread, description=desc, clip=clip)
            elif shape == "Positive, sometimes much larger":
                typical = c1.number_input("Typical value", value=1.0, min_value=0.0, key=f"{p}typ_p", format="%g")
                pct = c2.slider("Spread (± %)", 5, 100, 30, key=f"{p}spr_p",
                                help="How much values vary from person to person, roughly ± this percentage.")
                body = E.body_random(scope, "positive", typical=typical, spread=pct / 100, description=desc)
            elif shape == "Between 0 and 1":
                typical = c1.slider("Typical value", 0.01, 0.99, 0.5, key=f"{p}typ_b")
                conc = c2.select_slider("How alike are people?", list(E.CONCENTRATION), value="moderate",
                                        key=f"{p}conc")
                body = E.body_random(scope, "between01", typical=typical, concentration=conc, description=desc)
                st.caption("Tip: after adding it, you can click 'Let other things change it' if you later want "
                           "inputs to shift it.")
            else:
                low = c1.number_input("Minimum", value=0.0, key=f"{p}low", format="%g")
                high = c2.number_input("Maximum", value=1.0, key=f"{p}high", format="%g")
                body = E.body_random(scope, "range", low=low, high=high, description=desc)
            can_be_target = True
        elif kind == "Yes / no":
            chance = st.slider("Chance of yes (%)", 0, 100, 50, key=f"{p}chance")
            body = E.body_random(scope, "yesno", p=chance / 100, description=desc)
        elif kind == "One of several categories":
            labels_txt = st.text_input("Categories, separated by commas", value="a, b", key=f"{p}cats")
            labels = [s.strip() for s in labels_txt.split(",") if s.strip()]
            cols = st.columns(max(1, min(4, len(labels))))
            weights = {lab: cols[i % len(cols)].number_input(f"Share of '{lab}' (%)", value=round(100 / max(1, len(labels))),
                                                             min_value=0, key=f"{p}w_{lab}") for i, lab in enumerate(labels)}
            body = E.body_random(scope, "category", labels={k: float(v) for k, v in weights.items()}, description=desc)
        elif kind == "Calculated from other things":
            start = st.number_input("Start value", value=0.0, key=f"{p}start", format="%g",
                                    help="The value before any input changes it. Inputs add to (or subtract from) it.")
            clip = _limits(p)
            body = E.body_formula(scope, start=start, description=desc, clip=clip)
            can_be_target = scope != "frame"
            st.caption("After adding it, connect inputs to it: e.g. 'each minute of the session adds 0.01' "
                       "(use t_min) or 'each +1 in severity adds 0.3'.")
        elif kind == "Drifts smoothly":
            c1, c2, c3 = st.columns(3)
            level = c1.number_input("Typical level", value=0.0, key=f"{p}level", format="%g")
            follow = c2.number_input("Follows changes within (s)", value=5.0, min_value=0.01, key=f"{p}follow",
                                     format="%g", help="Small = quick and jumpy; large = slow and smooth.")
            wobble = c3.number_input("Wobbles by", value=0.1, min_value=0.0, key=f"{p}wobble", format="%g")
            clip = _limits(p)
            body = E.body_smooth(level=level, follow_s=follow, wobble=wobble, description=desc, clip=clip)
        elif kind == "Switches between states":
            body = _states_inputs(p, desc, observed=False)
    except E.EditError as exc:
        error = _issues(exc)

    make_target = False
    if can_be_target and scope != "frame":
        no_target_yet = not cs.label_node
        target_help = (
            "No target is set yet — keep this ticked to make it the target and set its stage cut-offs."
            if no_target_yet
            else f"Replaces the current target ({cs.label_node}) and sets its stage cut-offs."
        )
        make_target = st.checkbox(
            "Make this the target the model predicts",
            value=no_target_yet,
            key=f"{p}target",
            help=target_help,
        )

    candidate = None
    clean_name = name.strip()
    if body is not None and error is None:
        problem = E.name_problem(cs, name)
        if problem:
            error = problem
        else:
            try:
                node_candidate = E.add_node(text, clean_name, body)
                if make_target:
                    def_stages, val_range = default_stages_cached(node_candidate, clean_name)
                    new_clip = E.compiled(node_candidate).nodes[clean_name].clip
                    with st.container(border=True):
                        st.markdown("**Target stages**")
                        hint = format_range_hint(clean_name, val_range, new_clip)
                        if hint:
                            st.caption(hint)
                        st.caption("Leave the last stage blank for 'everything above'.")
                        sig = "_".join(f"{s['max']:g}" for s in def_stages)
                        edited = st.data_editor(
                            stages_to_df(def_stages),
                            num_rows="dynamic",
                            hide_index=True,
                            width="stretch",
                            key=f"{p}stages_{sig}",
                            column_config={
                                "stage": st.column_config.TextColumn(required=True),
                                "up to": st.column_config.NumberColumn(required=False, format="%g"),
                            },
                        )
                    stages = stages_from_df(edited, clip=new_clip, value_range=val_range)
                    candidate = E.set_target(node_candidate, clean_name, stages)
                else:
                    candidate = node_candidate
            except ValueError as exc:
                error = _issues(exc)
    _preview(candidate, error, clean_name)
    if st.button("Add hidden factor", type="primary", disabled=candidate is None, icon=":material/add:",
                 key=f"{p}go"):
        apply_edit(candidate, f"Added {clean_name}. Next: connect it to what it affects.", select=clean_name)
        _clear(p)
        close_dialog()
        st.rerun()


def _states_inputs(p: str, desc: str, observed: bool) -> dict:
    states_txt = st.text_input("States, separated by commas", value="focused, distracted" if not observed else
                               "moving, paused", key=f"{p}states")
    states = [s.strip() for s in states_txt.split(",") if s.strip()]
    st.markdown("Typical time per visit to each state (seconds):")
    cols = st.columns(max(1, min(4, len(states))))
    typical = {s: cols[i % len(cols)].number_input(s, value=5.0, min_value=0.01, key=f"{p}dwell_{s}", format="%g")
               for i, s in enumerate(states)}
    st.caption("After each visit it switches to one of the other states at random. Inputs can later make a state "
               "last longer or become more likely.")
    return E.body_states(states, typical, description=desc, observed=observed)


# ---------------------------------------------------------------------------------------------------------------
# noise (shared by "add measurement" and the Noise tab)
# ---------------------------------------------------------------------------------------------------------------
def _scaled(v, knob: str = "noise") -> tuple[float, bool] | None:
    """``0.02`` → (0.02, False); ``"0.02 * noise"`` → (0.02, True); anything else → None."""
    if isinstance(v, int | float) and not isinstance(v, bool):
        return float(v), False
    m = re.fullmatch(rf"\s*([0-9.eE+-]+)\s*\*\s*{knob}\s*", str(v))
    if m:
        return float(m.group(1)), True
    try:
        return float(str(v)), False
    except ValueError:
        return None


def parse_noise(layers: list) -> tuple[dict, bool, bool]:
    """Existing noise layers → form defaults, whether all were understood, whether they scale with 'noise'."""
    d: dict = {}
    ok, scaled_any = True, False
    for z in layers or []:
        z = dict(z)
        t, f = z.get("type"), z.get("field")

        def val(key, z=z):
            nonlocal ok, scaled_any
            r = _scaled(z.get(key))
            if r is None:
                ok = False
                return 0.0
            scaled_any |= r[1]
            return r[0]

        if t == "jitter" and f:
            d.setdefault("field_wobble", {})[f] = val("sd")
        elif t == "outlier" and f:
            d.setdefault("field_outliers", {})[f] = (val("p"), float(z.get("scale", 3) or 3))
        elif t == "jitter":
            d["wobble"] = val("sd")
        elif t == "outlier":
            if "add" in z:
                ok = False
            d["outliers"] = (val("p"), float(z.get("scale", 3) or 3))
        elif t == "quantize":
            d["step"] = val("step")
        elif t == "flip":
            d["misread"] = val("p")
        elif t == "dropout" and "shared" in z:
            d["gaps_shared"] = z["shared"]
        elif t == "dropout":
            dur = dict(z.get("duration_s") or {})
            if dur.get("dist") != "uniform":
                ok = False
            d["gaps_own"] = (val("starts_per_min"), float(dur.get("low", 0.2)), float(dur.get("high", 2.0)))
        elif t == "drop_event":
            d["missed"] = val("p")
        elif t == "time_jitter":
            d["timing_ms"] = val("sd_ms")
        else:
            ok = False
    return d, ok, scaled_any


def noise_inputs(p: str, cs: CompiledScenario, kind: str, number_fields: list[str] | None = None,
                 defaults: dict | None = None, scaled_default: bool = True) -> list:
    """Plain noise options → noise layers. ``kind``: continuous | states | event."""
    d = defaults or {}
    has_knob = "noise" in cs.params
    knob = None
    if has_knob:
        if st.checkbox("Scale with the 'noise' knob", value=scaled_default, key=f"{p}nz_knob",
                       help="Then the 'noise' slider in Parameters makes all of these stronger or weaker together."):
            knob = "noise"
    kw: dict = {}
    if kind == "continuous":
        c1, c2 = st.columns([1, 1.4])
        if c1.toggle("Random wobble", value=bool(d.get("wobble")), key=f"{p}nz_wob_on",
                     help="Small random errors on every reading."):
            kw["wobble"] = c2.number_input("Wobble size (± in its units)", value=float(d.get("wobble") or 0.05),
                                           min_value=0.0, key=f"{p}nz_wob", format="%g")
        c1, c2, c3 = st.columns([1, 0.7, 0.7])
        if c1.toggle("Occasional wild readings", value=bool(d.get("outliers")), key=f"{p}nz_out_on"):
            op, osc = d.get("outliers") or (0.002, 3.0)
            kw["outliers"] = (c2.number_input("Chance per reading (%)", value=float(op) * 100, min_value=0.0,
                                              key=f"{p}nz_out_p", format="%g") / 100,
                              c3.number_input("Times too big", value=float(osc), key=f"{p}nz_out_s", format="%g"))
        c1, c2 = st.columns([1, 1.4])
        if c1.toggle("Rounded to sensor steps", value=bool(d.get("step")), key=f"{p}nz_step_on"):
            kw["step"] = c2.number_input("Step size", value=float(d.get("step") or 0.01), min_value=0.0,
                                         key=f"{p}nz_step", format="%g")
    elif kind == "states":
        c1, c2 = st.columns([1, 1.4])
        if c1.toggle("Sometimes read as the wrong state", value=bool(d.get("misread")), key=f"{p}nz_flip_on"):
            kw["misread"] = c2.number_input("Chance per reading (%)", value=float(d.get("misread") or 0.01) * 100,
                                            min_value=0.0, max_value=100.0, key=f"{p}nz_flip", format="%g") / 100
    if kind in ("continuous", "states"):
        sensors = list(cs.dropouts)
        opts = ["No gaps"] + [f"Same gaps as the '{s}' sensor" for s in sensors] + ["Its own gaps"]
        cur = "No gaps"
        if d.get("gaps_shared") in sensors:
            cur = f"Same gaps as the '{d['gaps_shared']}' sensor"
        elif d.get("gaps_own"):
            cur = "Its own gaps"
        gap = st.radio("Sensor gaps (moments with no reading)", opts, index=opts.index(cur), key=f"{p}nz_gap",
                       horizontal=True,
                       help="Sharing a sensor's gaps means this measurement drops out at the same moments as the "
                            "other measurements from that sensor.")
        if gap.startswith("Same gaps"):
            kw["gaps_shared"] = sensors[opts.index(gap) - 1]
        elif gap == "Its own gaps":
            per, lo, hi = d.get("gaps_own") or (0.5, 0.2, 2.0)
            c1, c2, c3 = st.columns(3)
            kw["gaps_own"] = (c1.number_input("Gaps per minute", value=float(per), min_value=0.0, key=f"{p}nz_gpm",
                                              format="%g"),
                              c2.number_input("Shortest gap (s)", value=float(lo), min_value=0.0, key=f"{p}nz_glo",
                                              format="%g"),
                              c3.number_input("Longest gap (s)", value=float(hi), min_value=0.0, key=f"{p}nz_ghi",
                                              format="%g"))
    if kind == "event":
        c1, c2 = st.columns([1, 1.4])
        if c1.toggle("Some events are not recorded", value=bool(d.get("missed")), key=f"{p}nz_miss_on"):
            kw["missed"] = c2.number_input("Chance per event (%)", value=float(d.get("missed") or 0.01) * 100,
                                           min_value=0.0, max_value=100.0, key=f"{p}nz_miss", format="%g") / 100
        c1, c2 = st.columns([1, 1.4])
        if c1.toggle("Timing error", value=bool(d.get("timing_ms")), key=f"{p}nz_tj_on"):
            kw["timing_ms"] = c2.number_input("Timing error (± ms)", value=float(d.get("timing_ms") or 20),
                                              min_value=0.0, key=f"{p}nz_tj", format="%g")
        fw = {}
        for f in number_fields or []:
            c1, c2 = st.columns([1, 1.4])
            dflt = (d.get("field_wobble") or {}).get(f)
            if c1.toggle(f"Random wobble on {f}", value=bool(dflt), key=f"{p}nz_fw_on_{f}"):
                fw[f] = c2.number_input(f"Wobble on {f} (± in its units)", value=float(dflt or 1.0), min_value=0.0,
                                        key=f"{p}nz_fw_{f}", format="%g")
        kw["field_wobble"] = fw
        kw["field_outliers"] = {f: v for f, v in (d.get("field_outliers") or {}).items() if f in (number_fields or [])}
    return E.noise_layers(kind, scale_knob=knob, **kw)


def noise_editor(cs: CompiledScenario, name: str, text: str) -> None:
    """The Noise tab of a measurement."""
    node = cs.nodes[name]
    raw = E.load(text)["nodes"][name]
    layers = list(raw.get("noise") or [])
    defaults, ok, scaled = parse_noise(layers)
    kind = "event" if node.type == "event" else "states" if node.categorical else "continuous"
    st.caption("Noise is what the sensor gets wrong. It is added after everything else and is what the model "
               "sees; the clean values are kept for comparison in step 3 (Preview).")
    if not ok:
        st.info("Some of this measurement's noise uses formulas this form can't show. Change it under Formulas.")
        return
    nf = []
    if kind == "event":
        nf = [f.name for f in node.fields if f.dist.dist.name not in ("bernoulli",)]
    new_layers = noise_inputs(f"nz_{name}_", cs, kind, nf, defaults, scaled_default=scaled or not layers)
    if st.button("Apply noise", type="primary", key=f"nz_{name}_save", icon=":material/check:"):
        try:
            new = E.set_noise(text, name, new_layers)
        except ValueError as exc:
            st.error(_issues(exc))
        else:
            if new == text:
                st.info("Nothing changed.")
            else:
                apply_edit(new, f"Changed the noise on {name}")
                st.rerun()


# ---------------------------------------------------------------------------------------------------------------
# add a measurement
# ---------------------------------------------------------------------------------------------------------------
MEASURE_KINDS = {
    "A continuous signal": "Recorded every sample, e.g. hand speed, pressure, temperature.",
    "A state that switches": "Recorded every sample as a named state, e.g. moving / paused / stopped.",
    "Events at irregular moments": "Each event records a few values, e.g. a prompt: responded?, reaction time.",
}
FIELD_KINDS = {"yes/no": "yesno", "positive number": "positive", "number": "number"}


@st.dialog("Add a measurement", width="large", on_dismiss=close_dialog)
def add_measurement_dialog(text: str) -> None:
    p = "ms_"
    cs = E.compiled(text)
    st.caption(f"A measurement is what a sensor records ({cs.clock_hz:g} samples a second for signals). It gets "
               "sensor noise, and the model learns from summaries of it.")
    c1, c2 = st.columns([1, 2])
    name = c1.text_input("Name", key=f"{p}name", placeholder="e.g. grip_force",
                         help="For real data: the column name in your recordings.")
    desc = c2.text_input("What is it? (plain words; units help)", key=f"{p}desc",
                         placeholder="e.g. grip force in newtons")
    kind = st.radio("What kind of measurement?", list(MEASURE_KINDS), captions=list(MEASURE_KINDS.values()),
                    key=f"{p}kind")
    body, error = None, None
    try:
        if kind == "A continuous signal":
            c1, c2, c3 = st.columns(3)
            level = c1.number_input("Typical level", value=1.0, key=f"{p}level", format="%g",
                                    help="Its value before any input changes it.")
            follow = c2.number_input("Follows changes within (s)", value=1.0, min_value=0.01, key=f"{p}follow",
                                     format="%g", help="Small = quick and jumpy; large = slow and smooth.")
            wobble = c3.number_input("Wobbles on its own by", value=0.05, min_value=0.0, key=f"{p}wobble",
                                     format="%g", help="Natural variation that isn't sensor error.")
            clip = _limits(p, default_floor=True)
            with st.container(border=True):
                st.markdown("**Sensor noise**")
                noise = noise_inputs(p, cs, "continuous")
            body = E.body_smooth(level=level, follow_s=follow, wobble=wobble, description=desc, observed=True,
                                 clip=clip, noise=noise)
        elif kind == "A state that switches":
            st_body = _states_inputs(p, desc, observed=True)
            with st.container(border=True):
                st.markdown("**Sensor noise**")
                noise = noise_inputs(p, cs, "states")
            if noise:
                st_body["noise"] = noise
            body = st_body
        else:
            c1, c2 = st.columns(2)
            rate = c1.number_input("Events per minute (typical)", value=6.0, min_value=0.01, key=f"{p}rate",
                                   format="%g")
            gap = c2.number_input("At least this many seconds apart", value=0.0, min_value=0.0, key=f"{p}gap",
                                  format="%g")
            st.markdown("**Values recorded with each event**")
            default = pd.DataFrame([
                {"name": "responded", "kind": "yes/no", "chance or typical value": 0.9, "spread": 0.0,
                 "only recorded if": ""},
                {"name": "rt_ms", "kind": "positive number", "chance or typical value": 600.0, "spread": 0.2,
                 "only recorded if": "responded"},
            ])
            df = st.data_editor(
                default, num_rows="dynamic", hide_index=True, key=f"{p}fields", width="stretch",
                column_config={
                    "name": st.column_config.TextColumn(required=True),
                    "kind": st.column_config.SelectboxColumn(options=list(FIELD_KINDS), required=True),
                    "chance or typical value": st.column_config.NumberColumn(
                        help="yes/no: chance of yes (0-1). Numbers: the typical value.", format="%g"),
                    "spread": st.column_config.NumberColumn(
                        help="positive number: ± fraction (0.2 = ±20 %). number: ± in its units. yes/no: unused.",
                        format="%g"),
                    "only recorded if": st.column_config.TextColumn(
                        help="Name of an earlier yes/no value; this one is only recorded when that is yes."),
                },
            )
            fields = []
            for _, r in df.dropna(subset=["name"]).iterrows():
                fk = FIELD_KINDS.get(r["kind"], "number")
                v = float(r["chance or typical value"]) if pd.notna(r["chance or typical value"]) else 0.0
                sp = float(r["spread"]) if pd.notna(r["spread"]) else 0.0
                fields.append(E.FieldDef(str(r["name"]).strip(), fk, p=v, typical=v, spread=sp,
                                         only_if=(str(r["only recorded if"]).strip() or None)
                                         if pd.notna(r["only recorded if"]) else None))
            with st.container(border=True):
                st.markdown("**Sensor noise**")
                noise = noise_inputs(p, cs, "event", [f.name for f in fields if f.kind != "yesno"])
            body = E.body_event(rate_per_min=rate, min_gap_s=gap, fields=fields, description=desc, noise=noise)
    except E.EditError as exc:
        error = _issues(exc)

    candidate = None
    if body is not None and error is None:
        problem = E.name_problem(cs, name)
        if problem:
            error = problem
        else:
            try:
                candidate = E.add_node(text, name.strip(), body)
            except E.EditError as exc:
                error = _issues(exc)
    _preview(candidate, error, name.strip())
    if candidate is not None:
        st.caption("Features (summaries per session, e.g. its mean and spread) are added automatically.")
    if st.button("Add measurement", type="primary", disabled=candidate is None, icon=":material/add:", key=f"{p}go"):
        apply_edit(candidate, f"Added {name.strip()}. Next: add inputs that change it.", select=name.strip())
        _clear(p)
        close_dialog()
        st.rerun()


# ---------------------------------------------------------------------------------------------------------------
# connections (add and edit)
# ---------------------------------------------------------------------------------------------------------------
UNIT = {"add": "", "log": "%", "mul": "%", "prob": " percentage points"}


def _render_excluded_expander(cs: CompiledScenario, tgt: str, aspect_key: str) -> None:
    excluded = E.excluded_sources(cs, tgt, aspect_key)
    if not excluded:
        return
    with st.expander(f"Not available (why?) — {len(excluded)}"):
        for ename, reason in excluded:
            st.markdown(f"- **{ename}**: {reason}")


def _source_from_term(cs: CompiledScenario, source_term: str) -> E.Source:
    src_name, state, negated = E._parse_source_term(source_term)
    if state is not None:
        per = f"when {src_name} is {'not ' if negated else ''}'{state}'"
        label = f"{src_name} is {'not ' if negated else ''}'{state}'"
    else:
        per = f"each +1 in {src_name}"
        label = src_name
    return E.Source(source_term, src_name, label, per)


def _connection_form(
    text: str,
    *,
    target: str | None = None,
    edit: bool = False,
    aspect: str | None = None,
    source_term: str | None = None,
    coef: float | None = None,
    knob: str | None = None,
    kind: str | None = None,
) -> None:
    cs = E.compiled(text)
    if edit:
        if not target or target not in cs.nodes or not aspect or not source_term:
            close_dialog()
            return
        tgt = target
        asp = next((a for a in E.aspects(cs, tgt) if a.key == aspect), None)
        if asp is None:
            st.warning(f"'{tgt}' no longer has that editable aspect.")
            return
        src = _source_from_term(cs, source_term)
        p = f"ecn_{tgt}_{asp.key}_{re.sub(r'[^a-zA-Z0-9_]', '_', source_term)}_"
        st.markdown(f"Change how **{src.label}** affects **{tgt}** ({asp.label}).")
        cur_kind = kind if kind in E.allowed_connection_kinds(asp) else asp.kind
        can_multiply = "mul" in E.allowed_connection_kinds(asp) and asp.kind == "add"
        if can_multiply and cur_kind == "mul":
            default_dir = "Multiplies it"
            default_factor = round(math.exp(float(coef or 0.0)), 4)
            default_amount = 0.1
        else:
            raw_amt = E.amount_from_coefficient(asp.kind, float(coef or 0.0))
            default_dir = "Increases it" if raw_amt >= 0 else "Decreases it"
            default_amount = round(abs(raw_amt), 4) if abs(raw_amt) > 0 else {"add": 0.1, "log": 20.0, "mul": 20.0, "prob": 10.0}[asp.kind]
            default_factor = 1.2
        knobs = ["(none)"] + list(cs.params)
        default_knob_idx = knobs.index(knob) if knob in knobs else 0
    else:
        p = "cn_"
        st.caption("A connection says: when one thing is higher (or in a certain state), another thing changes.")
        targets = [n for n in cs.topo if E.aspects(cs, n)]
        if not targets:
            st.info("Nothing in this scenario can take inputs yet.")
            return
        idx = targets.index(target) if target in targets else 0

        def tlabel(n: str) -> str:
            node = cs.nodes[n]
            return f"{n}  ({'measurement' if node.observed else 'target' if n == cs.label_node else 'hidden factor'})"

        tgt = st.selectbox("1. Which item is affected?", targets, index=idx, format_func=tlabel, key=f"{p}tgt")
        asps = E.aspects(cs, tgt)
        asp = st.selectbox(f"2. What about {tgt} changes?", asps, format_func=lambda a: a.label, key=f"{p}asp_{tgt}")
        already = E.connected_source_terms(cs, tgt, asp.key)
        all_srcs = E.sources(cs, tgt, asp)
        srcs = [s for s in all_srcs if s.term not in already]
        if not srcs:
            if all_srcs:
                st.info(f"Everything eligible already affects {tgt}'s {asp.label}. Use **Change** on an existing "
                        "input to adjust it.")
            else:
                st.info(f"Nothing can affect this yet: it is decided once per {cs.nodes[tgt].scope}, before "
                        "anything that changes more often. Add a hidden factor with the same time scale first.")
            _render_excluded_expander(cs, tgt, asp.key)
            return
        src = st.selectbox("3. What affects it?", srcs, format_func=lambda s: s.label, key=f"{p}src_{tgt}_{asp.key}",
                           help="Only things that can't create a loop, don't already affect this, and don't change "
                                f"more often than {tgt}'s {asp.label}, are listed.")
        _render_excluded_expander(cs, tgt, asp.key)
        can_multiply = "mul" in E.allowed_connection_kinds(asp) and asp.kind == "add"
        default_dir = "Increases it"
        default_amount = {"add": 0.1, "log": 20.0, "mul": 20.0, "prob": 10.0}[asp.kind]
        default_factor = 1.2
        knobs = ["(none)"] + list(cs.params)
        default_knob_idx = 0

    dir_options = ["Increases it", "Decreases it", "Multiplies it"] if can_multiply else ["Increases it", "Decreases it"]
    col_widths = [1.85, 1.0, 1.15] if can_multiply else [1.2, 1.0, 1.2]
    c1, c2, c3 = st.columns(col_widths)
    step_label = ("Effect" if can_multiply else "Direction") if edit else ("4. Effect" if can_multiply else "4. Direction")
    dir_key = f"{p}dir_{'m' if can_multiply else 'd'}"
    direction = c1.segmented_control(step_label, dir_options, default=default_dir, key=dir_key) or default_dir
    is_multiply = can_multiply and direction == "Multiplies it"
    eff_kind = "mul" if is_multiply else asp.kind
    unit = UNIT[eff_kind]

    if is_multiply:
        factor = c2.number_input(
            "Multiply by (×)",
            value=float(default_factor),
            min_value=0.01,
            step=0.1,
            key=f"{p}mul_factor",
            format="%g",
            help="Factor to multiply by (e.g. 1.5 = +50 %, 0.5 = half, 1 = no change).",
        )
        signed = (factor - 1.0) * 100.0
        amount = abs(signed)
    else:
        factor = 1.0
        amount = c2.number_input(f"By how much{(' (' + unit.strip() + ')') if unit else ''}", value=float(default_amount),
                                 min_value=0.0, key=f"{p}amt_{asp.kind}", format="%g",
                                 help={"add": f"In {tgt}'s own units", "log": "Percent", "mul": "Percent",
                                       "prob": "Percentage points: 10 turns a 50 % chance into 60 %"}[asp.kind])
        signed = amount if direction == "Increases it" else -amount

    chosen_knob = c3.selectbox("Scale with a knob (optional)", knobs, index=default_knob_idx, key=f"{p}knob",
                               help="Multiplies the effect by a knob from Parameters, so you can weaken or strengthen "
                                    "it later without editing (e.g. 'effect').")
    if eff_kind in ("log", "mul") and signed <= -100:
        st.warning("A decrease can be at most 99 %.")
        return

    # ---- the effect in words, with typical ranges ------------------------------------------------------------
    lead = src.per[0].upper() + src.per[1:]
    if is_multiply:
        pct_str = f"+{abs(signed):.3g}%" if signed >= 0 else f"−{abs(signed):.3g}%"
        sentence = f"{lead}, {tgt}'s {asp.label} is **multiplied by {factor:g}×** ({pct_str})"
        if chosen_knob != "(none)":
            sentence += f" (scaled by knob '{chosen_knob}', now {cs.params[chosen_knob]:g})"
    else:
        verb = "up" if signed > 0 else "down"
        shown = f"{abs(signed):g}{unit}"
        sentence = f"{lead}, {tgt}'s {asp.label} goes **{verb} by {shown}**"
        if chosen_knob != "(none)":
            sentence += f" (times the knob '{chosen_knob}', now {cs.params[chosen_knob]:g})"
    st.info(sentence + ".", icon=":material/trending_flat:")

    if is_multiply:
        raw_tgt = E.load(text)["nodes"][tgt]
        if any(E._is_number(E._get(raw_tgt, path)) == 0 for path in asp.paths):
            st.warning(
                f"{tgt}'s {asp.label} is currently 0, so multiplying it stays 0. "
                "Raise its starting value in Settings first, or use Increases it / Decreases it."
            )

    ranges = typical_ranges(text)
    hints = []
    if src.term == src.name and src.name in ranges and abs(signed) > 1e-12:
        lo, hi, _ = ranges[src.name]
        if is_multiply:
            tot_factor = math.exp(E.coefficient("mul", signed) * (hi - lo))
            tot_pct = (tot_factor - 1.0) * 100.0
            hints.append(
                f"{src.name} is typically {_g(lo)} to {_g(hi)}, so across that range the total multiplier is "
                f"about {tot_factor:.3g}× ({'+' if tot_pct >= 0 else '−'}{abs(tot_pct):.3g}%)."
            )
        else:
            total = E.amount_from_coefficient(eff_kind, E.coefficient(eff_kind, signed) * (hi - lo))
            hints.append(f"{src.name} is typically {_g(lo)} to {_g(hi)}, so across that range the total change is "
                         f"about {total:+.3g}{unit}.")
    if asp.kind == "add" and tgt in ranges:
        lo, hi, _ = ranges[tgt]
        hints.append(f"For comparison, {tgt} is typically {_g(lo)} to {_g(hi)}.")
    for h in hints:
        st.caption(h)

    candidate, error = None, None
    knob_arg = None if chosen_knob == "(none)" else chosen_knob
    if is_multiply and abs(factor - 1.0) < 1e-9:
        error = "A multiplier of 1 does nothing; enter a value above or below 1."
    elif not is_multiply and amount == 0:
        error = "Enter an amount above 0."
    else:
        try:
            if edit:
                candidate = E.set_connection(text, src.term, tgt, asp.key, signed, knob_arg, kind=eff_kind)
            else:
                candidate = E.add_connection(text, src.term, tgt, asp.key, signed, knob_arg, kind=eff_kind)
        except E.EditError as exc:
            error = _issues(exc)
    if error:
        st.warning(error)
    else:
        with st.expander("Show the formula change"):
            before = E.load(text)["nodes"][tgt]
            after = E.load(candidate)["nodes"][tgt]
            for path in asp.paths:
                st.markdown(f"`{'.'.join(map(str, [tgt, *path]))}`")
                st.code(f"before: {E._get(before, path)}\nafter:  {E._get(after, path)}", language="text")
    btn_label = "Replace effect" if edit else "Add connection"
    btn_key = "ecn_go" if edit else f"{p}go"
    if st.button(btn_label, type="primary", disabled=candidate is None,
                 icon=":material/check:" if edit else ":material/add_link:", key=btn_key):
        msg = f"Updated how {src.name} affects {tgt}" if edit else f"{src.name} now affects {tgt}"
        apply_edit(candidate, msg, select=tgt)
        _clear(p)
        close_dialog()
        st.rerun()


@st.dialog("Add a connection", width="large", on_dismiss=close_dialog)
def add_connection_dialog(text: str, target: str | None = None) -> None:
    _connection_form(text, target=target, edit=False)


@st.dialog("Change a connection", width="large", on_dismiss=close_dialog)
def edit_connection_dialog(
    text: str,
    target: str,
    aspect: str,
    source_term: str,
    coef: float,
    knob: str | None = None,
    conn_kind: str | None = None,
) -> None:
    # ``conn_kind`` (add/mul/...), not ``kind``: open_dialog's first argument is already the dialog's kind
    _connection_form(
        text, target=target, edit=True, aspect=aspect, source_term=source_term, coef=coef, knob=knob, kind=conn_kind
    )


@st.dialog("Remove a connection", on_dismiss=close_dialog)
def remove_connection_dialog(text: str, source: str, target: str) -> None:
    cs = E.compiled(text)
    st.markdown(f"Stop **{source}** affecting **{target}**.")
    try:
        rows = E.preview_remove_connection(text, source, target)
    except E.EditError as exc:
        st.warning("This connection can't be removed automatically, because it is part of a more complex rule. "
                   "Edit it by hand under **Formulas**:\n\n" + _issues(exc))
        st.button(f"Go to {target} → Formulas", key="rmc_goto_fx", icon=":material/functions:",
                  on_click=jump_to_formulas, args=(target,))
        snode = cs.nodes.get(source)
        if snode is not None and snode.categorical and snode.states:
            st.divider()
            st.markdown("**Or simplify by assuming a state**")
            st.caption(f"Replace every check on **{source}** in **{target}** by assuming it is always in one state.")
            assume = st.selectbox(f"Assume {source} is always", snode.states, key=f"rmc_assume_{source}_{target}")
            try:
                srows = E.preview_remove_state_source(text, source, assume, target=target)
                simplified = E.remove_state_source(text, source, assume, target=target)
            except E.EditError as sexc:
                st.warning(_issues(sexc))
            else:
                for where, before, after in srows:
                    st.markdown(f"`{where}`")
                    st.code(f"before: {before}\nafter:  {after}", language="text")
                c1, c2 = st.columns(2)
                if c1.button(f"Simplify & remove (assuming '{assume}')", type="primary", width="stretch",
                             key="rmc_simplify_go", icon=":material/link_off:"):
                    apply_edit(simplified, f"{source} removed from {target} (assuming '{assume}')", select=target)
                    close_dialog()
                    st.rerun()
                if c2.button("Cancel", width="stretch", key="rmc_close"):
                    close_dialog()
                    st.rerun()
                return
        if st.button("Close", key="rmc_close"):
            close_dialog()
            st.rerun()
        return
    st.caption("These formulas change:")
    for where, before, after in rows:
        st.markdown(f"`{where}`")
        st.code(f"before: {before}\nafter:  {after}", language="text")
    c1, c2 = st.columns(2)
    if c1.button("Remove", type="primary", width="stretch", key="rmc_go", icon=":material/link_off:"):
        apply_edit(E.remove_connection(text, source, target), f"{source} no longer affects {target}",
                   select=target)
        close_dialog()
        st.rerun()
    if c2.button("Cancel", width="stretch", key="rmc_cancel"):
        close_dialog()
        st.rerun()
