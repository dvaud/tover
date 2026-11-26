"""Plain-English descriptions of a scenario, for people who don't know the engine's vocabulary.

Used by the GUI and ``sdg explain``. Nothing here affects simulation.
"""

from __future__ import annotations

import math
import re
from typing import Any

from .expr import ExprError, referenced_names
from .validate import CompiledScenario

SCOPE_TEXT = {
    "participant": "once per participant",
    "session": "once per session",
    "frame": "continuously, {hz:g} times a second",
    "event": "at irregular moments",
}
TYPE_TEXT = {
    "random": "a random draw",
    "formula": "calculated from other values",
    "markov": "switches between states",
    "smooth": "a smoothly varying signal",
    "event": "events that carry values",
}


def scope_text(
    scope: str,
    clock_hz: float | None = None,
    unit_label: str = "participant",
    session_label: str = "session",
) -> str:
    """Describe a node's scope in plain English, honouring optional unit/session labels."""
    unit = (unit_label or "participant").strip() or "participant"
    sess = (session_label or "session").strip() or "session"
    if scope == "participant":
        return f"once per {unit}"
    if scope == "session":
        return f"once per {sess}"
    if scope == "frame":
        return f"continuously, {clock_hz:g} times a second" if clock_hz is not None else "continuously"
    if scope == "event":
        return "at irregular moments"
    return SCOPE_TEXT[scope].format(hz=clock_hz)


def _num(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def dist_text(spec: Any) -> str:
    """Describe a distribution spec (a ``DistSpec``, ``CDist``, or plain dict) in words."""
    if hasattr(spec, "eval_params") and hasattr(spec, "name"):
        d: dict[str, Any] = {"dist": spec.name}
        if spec.weights is not None and spec.labels is not None:
            d["weights"] = {
                lbl: (w.constant if w.is_constant else w.source)
                for lbl, w in zip(spec.labels, spec.weights, strict=True)
            }
        else:
            for k, e in spec.params.items():
                d[k] = e.constant if e.is_constant else e.source
    elif hasattr(spec, "params"):
        d = dict(spec.params, dist=spec.dist)
    else:
        d = dict(spec)
    name = d.get("dist")
    p = {k: v for k, v in d.items() if k not in ("dist", "when", "clip")}
    nums = {k: _num(v) for k, v in p.items()}
    if any(v is None for v in nums.values()) and name != "choice":
        args = ", ".join(f"{k} = {v}" for k, v in p.items())
        return f"random ({name}: {args})"
    if name == "constant":
        return f"always {nums['value']:g}"
    if name == "uniform":
        return f"random between {nums['low']:g} and {nums['high']:g}"
    if name == "normal":
        return f"random around {nums['mean']:g} (give or take {nums['sd']:g})"
    if name == "lognormal":
        return f"random, typically about {math.exp(nums['mean_log']):.3g} (skewed, always positive)"
    if name == "beta":
        mean = nums["a"] / (nums["a"] + nums["b"])
        return f"random between 0 and 1, on average {mean:.2f}"
    if name == "gamma":
        return f"random and positive, on average {nums['shape'] * nums['scale']:.3g}"
    if name == "bernoulli":
        return f"yes/no, yes with probability {nums['p']:g}"
    if name == "poisson":
        return f"a whole number, on average {nums['lam']:g}"
    if name == "choice":
        return "one of: " + ", ".join(str(k) for k in (p.get("weights") or {}))
    return f"random ({name})"


def param_descriptions(yaml_text: str) -> dict[str, str]:
    """Read the ``# comment`` written after each entry under top-level ``params:`` in the YAML text."""
    out: dict[str, str] = {}
    inside = False
    for line in yaml_text.splitlines():
        if re.match(r"^params\s*:", line):
            inside = True
            continue
        if inside:
            if line.strip() == "" or line.lstrip().startswith("#"):
                continue
            if not line.startswith((" ", "\t")):
                break
            m = re.match(r"^\s+([A-Za-z_]\w*)\s*:\s*[^#]*#\s*(.+?)\s*$", line)
            if m:
                out[m.group(1)] = m.group(2)
    return out


def param_usage(sc: Any) -> dict[str, list[str]]:
    """Return deduplicated, plain-English locations where each parameter in ``sc.params`` is referenced.

    Accepts a :class:`~sdg.spec.Scenario`, :class:`~sdg.spec.ScenarioSpec`, or
    :class:`~sdg.validate.CompiledScenario`. Every key in ``params`` is present in the returned dict
    (with an empty list if unused).
    """
    spec = sc.spec if hasattr(sc, "spec") else sc
    usage: dict[str, list[str]] = {str(p): [] for p in spec.params}
    if not usage:
        return usage

    def _record(expr_val: Any, label: str) -> None:
        if not isinstance(expr_val, str):
            return
        try:
            names = referenced_names(expr_val)
        except ExprError:
            return
        for p in names:
            if p in usage and label not in usage[p]:
                usage[p].append(label)

    def _record_dist(dist_spec: Any, label: str) -> None:
        if dist_spec is None:
            return
        dparams = dist_spec.params if hasattr(dist_spec, "params") else {
            k: v for k, v in dist_spec.items() if k not in ("dist", "when", "clip")
        }
        for k, v in dparams.items():
            if k == "weights" and isinstance(v, dict):
                for wv in v.values():
                    _record(wv, label)
            else:
                _record(v, label)

    _record_dist(spec.population.session_minutes, f"{spec.population.session_label} duration")

    for drop_name, ds in spec.sensor_dropouts.items():
        _record(ds.starts_per_min, f"{drop_name} dropouts (starts per min)")
        _record_dist(ds.duration_s, f"{drop_name} dropouts (duration)")

    for name, ns in spec.nodes.items():
        if ns.type == "random":
            _record_dist(ns.dist, f"{name} distribution")
        elif ns.type == "formula":
            _record(ns.expr, f"{name} formula")
        elif ns.type == "smooth":
            _record(ns.mean, f"{name} mean")
            _record(ns.reversion_s, f"{name} reversion time")
            _record(ns.sd, f"{name} sd")
        elif ns.type == "markov":
            for v in (ns.initial or {}).values():
                _record(v, f"{name} initial state")
            for ds in (ns.dwell_s or {}).values():
                _record_dist(ds, f"{name} dwell time")
            for row in (ns.next or {}).values():
                for w in (row or {}).values():
                    _record(w, f"{name} transitions")
        elif ns.type == "event":
            _record(ns.rate_per_min, f"{name} rate")
            for fname, fs in (ns.fields or {}).items():
                _record_dist(fs, f"{name}.{fname}")
                if fs.when is not None:
                    _record(fs.when, f"{name}.{fname} condition")

        for z in ns.noise:
            target = f"{name}.{z.field}" if z.field else name
            for k, v in z.params.items():
                if k == "shared":
                    continue
                label = f"{target} noise ({z.type} {k.replace('_', ' ')})"
                if isinstance(v, dict):
                    _record_dist(v, label)
                else:
                    _record(v, label)

    return usage


def node_summary(cs: CompiledScenario, name: str) -> dict[str, Any]:
    """Everything a newcomer needs to know about one node, in words."""
    node = cs.nodes[name]
    children = [c for p, c in cs.edges if p == name]
    if name == cs.label_node:
        role = "hidden factor — the target the model tries to predict"
    elif node.observed:
        role = "measurement (what the sensors record)"
    else:
        role = "hidden factor (not measured)"
    noise = []
    for z in node.noise:
        what = {
            "jitter": "random wobble", "outlier": "occasional outliers", "quantize": "rounding to sensor resolution",
            "flip": "occasional misread states", "dropout": "sensor gaps", "drop_event": "missed events",
            "time_jitter": "timing errors",
        }.get(z.type.name, z.type.name)
        if z.shared:
            what += f" (shared with other '{z.shared}' measurements)"
        if z.field:
            what += f" on {z.field}"
        noise.append(what)
    pop = cs.spec.population
    how = TYPE_TEXT[node.type]
    if node.type == "random":
        dist_spec = cs.spec.nodes[name].dist if name in cs.spec.nodes else node.dist
        if dist_spec is not None:
            how = dist_text(dist_spec)
    return {
        "name": name,
        "role": role,
        "measured_or_drawn": scope_text(
            node.scope,
            cs.clock_hz,
            unit_label=pop.unit_label,
            session_label=pop.session_label,
        ),
        "how": how,
        "states": list(node.states or []),
        "depends_on": sorted(node.parents, key=cs.topo.index),
        "feeds_into": children,
        "noise": noise,
        "description": node.description,
    }


def node_sentence(cs: CompiledScenario, name: str) -> str:
    """e.g. "vibration: RMS vibration in mm/s. Measured continuously, 10 times a second (a smoothly varying
    signal). Depends on: wear, load. Noise: random wobble, sensor gaps." """
    s = node_summary(cs, name)
    node = cs.nodes[name]
    desc = (s["description"] or "").strip().rstrip(".")
    head = f"{name}: {desc}." if desc else f"{name}."
    if name == cs.label_node:
        head += " This is the target the model predicts."
    verb = "Measured" if node.observed else "Changes" if node.scope == "frame" else "Set"
    parts = [head, f"{verb} {s['measured_or_drawn']} ({s['how']})."]
    if s["states"]:
        parts.append("States: " + ", ".join(s["states"]) + ".")
    if s["depends_on"]:
        parts.append("Depends on: " + ", ".join(s["depends_on"]) + ".")
    if s["feeds_into"]:
        parts.append("Affects: " + ", ".join(s["feeds_into"]) + ".")
    if s["noise"]:
        parts.append("Noise: " + ", ".join(s["noise"]) + ".")
    return " ".join(parts)
