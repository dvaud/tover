"""Change a scenario without writing YAML by hand.

Every function here takes the scenario's YAML text and returns new YAML text. The file's comments and layout are
kept (round-trip YAML), and every result is validated before it is returned: if a change would break the
scenario, :class:`EditError` is raised and nothing changes. The GUI's "Build" view is a thin layer over this
module, so the same operations can be scripted or tested.

Vocabulary (the GUI uses the plain words):

* **hidden factor** = building block = node with ``observed: false``
* **measurement** = channel = node with ``observed: true``
* **connection / input** = a name used in another node's formula. Adding one appends a term such as
  ``- 0.3*severity`` to the right formula; removing one takes that term out again.

Where a connection lands is an **aspect** of the target, e.g. "level" (``mean`` of a smooth signal), "time
spent in 'moving'" (``dwell_s.moving.mean_log`` of a state signal) or "how often it happens" (``rate_per_min``
of an event). :func:`aspects` lists them per node; :func:`sources` lists what may be connected to a node.
"""

from __future__ import annotations

import ast
import copy
import io
import math
import re
import tokenize
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.scalarstring import DoubleQuotedScalarString

from .expr import ExprError, referenced_names
from .graph import SCOPE_RANK
from .io import META_COLUMNS
from .spec import Scenario, ScenarioError
from .validate import BUILTINS, CompiledScenario, compile_draft_text


class EditError(ValueError):
    """A change was refused. ``issues`` is a list of ``(where, message)``; nothing was changed."""

    def __init__(self, issues: list[tuple[str, str]] | str):
        self.issues = [("", issues)] if isinstance(issues, str) else list(issues)
        super().__init__("; ".join(f"{p}: {m}" if p else m for p, m in self.issues))


# ---------------------------------------------------------------------------------------------------------------
# YAML round trip
# ---------------------------------------------------------------------------------------------------------------
def _yaml() -> YAML:
    y = YAML()
    y.preserve_quotes = True
    y.width = 4096
    y.indent(mapping=2, sequence=4, offset=2)
    return y


def load(text: str) -> CommentedMap:
    doc = _yaml().load(text)
    if not isinstance(doc, dict):
        raise EditError("the scenario must be a YAML mapping")
    return doc


def dump(doc: Any) -> str:
    buf = io.StringIO()
    _yaml().dump(doc, buf)
    return buf.getvalue()


def _flow(d: dict) -> CommentedMap:
    """A mapping written on one line: {dist: normal, mean: 0, sd: 1}."""
    m = CommentedMap(d)
    m.fa.set_flow_style()
    return m


def _q(s: Any) -> Any:
    """Expressions are written in double quotes, numbers stay numbers."""
    return DoubleQuotedScalarString(s) if isinstance(s, str) else s


def _validate(text: str) -> CompiledScenario:
    try:
        _, cs, _ = compile_draft_text(text)
        return cs
    except ScenarioError as e:
        raise EditError(e.issues) from None


def _finish(doc: CommentedMap) -> str:
    text = dump(doc)
    _validate(text)
    return text


def compiled(text: str) -> CompiledScenario:
    """Validate ``text`` and return the compiled scenario (raises :class:`EditError`)."""
    return _validate(text)


# ---------------------------------------------------------------------------------------------------------------
# numbers and names
# ---------------------------------------------------------------------------------------------------------------
def fmt(x: float) -> str:
    """A short, exact-enough number for a formula: 0.3, 12, 0.0123, 1.5e-05."""
    if x == 0:
        return "0"
    s = f"{x:.4g}"
    return s


RESERVED_WORDS = {"and", "or", "not", "in", "is", "if", "else", "for", "lambda", "True", "False", "None"}


NAME_MISSING = "Give it a name."


def name_problem(text_or_cs: str | CompiledScenario, name: str, *, allow: str | None = None) -> str | None:
    """Why ``name`` can't be used for a new item (None if it can)."""
    cs = text_or_cs if isinstance(text_or_cs, CompiledScenario) else compiled(text_or_cs)
    name = name.strip()
    if not name:
        return NAME_MISSING
    if not name.isidentifier() or name in RESERVED_WORDS:
        return "Use letters, digits and underscores only, starting with a letter (e.g. grip_force)."
    if "__" in name:
        return "Don't use a double underscore '__' (it separates names in feature columns)."
    if name == allow:
        return None
    if name in cs.nodes:
        return f"'{name}' already exists."
    if name in BUILTINS:
        return f"'{name}' is a built-in value ({', '.join(BUILTINS)}); pick another name."
    if name in META_COLUMNS:
        return f"'{name}' is used for an output column; pick another name."
    if name in cs.params:
        return f"'{name}' is already a knob (param); pick another name."
    if name.startswith("truth"):
        return "Names starting with 'truth' are reserved."
    return None


# ---------------------------------------------------------------------------------------------------------------
# new node bodies (what the "Add" forms produce)
# ---------------------------------------------------------------------------------------------------------------
CONCENTRATION = {"spread out": 4.0, "moderate": 10.0, "tight": 30.0}


def body_random(
    scope: str,
    shape: str,
    *,
    description: str = "",
    typical: float = 0.0,
    spread: float = 1.0,
    low: float = 0.0,
    high: float = 1.0,
    concentration: str = "moderate",
    p: float = 0.5,
    labels: dict[str, float] | None = None,
    clip: tuple[float | None, float | None] | None = None,
) -> dict:
    """A value drawn at random once per participant or session.

    ``shape``: ``around`` (normal: typical ± spread), ``positive`` (lognormal: typically ``typical``, spread is a
    fraction, 0.3 ≈ ±30 %), ``between01`` (beta with mean ``typical``), ``range`` (uniform low..high), ``yesno``
    (bernoulli with chance ``p``), ``category`` (choice, ``labels`` = {label: weight}).
    """
    if shape == "around":
        dist = {"dist": "normal", "mean": typical, "sd": spread}
    elif shape == "positive":
        if typical <= 0:
            raise EditError("A positive value needs a typical value above 0.")
        dist = {"dist": "lognormal", "mean_log": _q(f"log({fmt(typical)})"), "sd_log": spread}
    elif shape == "between01":
        if not 0 < typical < 1:
            raise EditError("The typical value must be between 0 and 1.")
        k = CONCENTRATION[concentration]
        dist = {"dist": "beta", "a": float(fmt(typical * k)), "b": float(fmt((1 - typical) * k))}
    elif shape == "range":
        if high <= low:
            raise EditError("The maximum must be larger than the minimum.")
        dist = {"dist": "uniform", "low": low, "high": high}
    elif shape == "yesno":
        dist = {"dist": "bernoulli", "p": p}
    elif shape == "category":
        if not labels or len(labels) < 2:
            raise EditError("A category needs at least two options.")
        dist = {"dist": "choice", "weights": _flow(dict(labels))}
    else:
        raise EditError(f"unknown shape {shape!r}")
    body: dict[str, Any] = {"scope": scope, "type": "random"}
    if description:
        body["description"] = description
    body["dist"] = _flow(dist)
    if clip and any(c is not None for c in clip):
        body["clip"] = list(clip)
    return body


def body_formula(scope: str, *, start: float = 0.0, description: str = "", clip=None) -> dict:
    """A value calculated from other values. It starts as a constant; connections add terms to it."""
    body: dict[str, Any] = {"scope": scope, "type": "formula"}
    if description:
        body["description"] = description
    body["expr"] = _q(fmt(start))
    if clip and any(c is not None for c in clip):
        body["clip"] = list(clip)
    return body


def body_smooth(
    *, level: float, follow_s: float = 1.0, wobble: float = 0.0, description: str = "", observed: bool = False,
    clip=None, noise: list | None = None,
) -> dict:
    """A smoothly varying signal recorded every sample, pulled towards ``level``."""
    if follow_s <= 0:
        raise EditError("'Follows changes within' must be more than 0 seconds.")
    body: dict[str, Any] = {"scope": "frame", "type": "smooth"}
    if observed:
        body["observed"] = True
    if description:
        body["description"] = description
    body["mean"] = _q(fmt(level))
    body["reversion_s"] = follow_s
    body["sd"] = wobble
    if clip and any(c is not None for c in clip):
        body["clip"] = list(clip)
    if noise:
        body["noise"] = noise
    return body


def body_states(
    states: list[str], typical_s: dict[str, float], *, description: str = "", observed: bool = False,
    noise: list | None = None,
) -> dict:
    """A signal that switches between named states; each visit lasts about ``typical_s[state]`` seconds."""
    states = [s.strip() for s in states if s.strip()]
    if len(states) < 2:
        raise EditError("A state signal needs at least two states.")
    if len(set(states)) != len(states):
        raise EditError("State names must be different from each other.")
    for s in states:
        if not s.isidentifier():
            raise EditError(f"State '{s}': use letters, digits and underscores only (e.g. brief_pause).")
    for s in states:
        if typical_s.get(s, 0) <= 0:
            raise EditError(f"State '{s}': the typical time must be more than 0 seconds.")
    body: dict[str, Any] = {"scope": "frame", "type": "markov"}
    if observed:
        body["observed"] = True
    if description:
        body["description"] = description
    body["states"] = CommentedSeq(states)
    body["states"].fa.set_flow_style()
    body["initial"] = _flow({s: 1 for s in states})  # equal chance to start in each state
    body["dwell_s"] = CommentedMap(
        (s, _flow({"dist": "lognormal", "mean_log": _q(f"log({fmt(typical_s[s])})"), "sd_log": 0.5})) for s in states
    )
    body["next"] = CommentedMap((s, _flow({o: _q("1") for o in states if o != s})) for s in states)
    if noise:
        body["noise"] = noise
    return body


@dataclass
class FieldDef:
    """One value recorded with each event. ``kind``: ``yesno`` | ``positive`` | ``number``."""

    name: str
    kind: str
    p: float = 0.5               # yesno
    typical: float = 1.0         # positive: typical value; number: mean
    spread: float = 0.2          # positive: fraction (0.2 ≈ ±20 %); number: sd
    only_if: str | None = None   # only recorded when this earlier yes/no field is yes


def body_event(
    *, rate_per_min: float, fields: list[FieldDef], min_gap_s: float = 0.0, description: str = "",
    noise: list | None = None,
) -> dict:
    """Events at irregular moments (a prompt, a fault, a click), each carrying the values in ``fields``."""
    if rate_per_min <= 0:
        raise EditError("Events per minute must be more than 0.")
    body: dict[str, Any] = {"scope": "event", "type": "event", "observed": True}
    if description:
        body["description"] = description
    body["rate_per_min"] = _q(fmt(rate_per_min))
    if min_gap_s:
        body["min_gap_s"] = min_gap_s
    fm = CommentedMap()
    seen: list[str] = []
    for f in fields:
        n = f.name.strip()
        if not n.isidentifier() or "__" in n or n == "events":
            raise EditError(f"Field '{n}': use letters, digits and underscores only (and not 'events').")
        if n in seen:
            raise EditError(f"Field '{n}' appears twice.")
        if f.kind == "yesno":
            d: dict[str, Any] = {"dist": "bernoulli", "p": f.p}
        elif f.kind == "positive":
            if f.typical <= 0:
                raise EditError(f"Field '{n}': the typical value must be above 0.")
            d = {"dist": "lognormal", "mean_log": _q(f"log({fmt(f.typical)})"), "sd_log": f.spread}
        elif f.kind == "number":
            d = {"dist": "normal", "mean": f.typical, "sd": f.spread}
        else:
            raise EditError(f"unknown field kind {f.kind!r}")
        if f.only_if:
            if f.only_if not in seen:
                raise EditError(f"Field '{n}': 'only recorded if' must name an earlier field.")
            d["when"] = f.only_if
        fm[n] = _flow(d)
        seen.append(n)
    if not seen:
        raise EditError("An event needs at least one recorded value (field).")
    body["fields"] = fm
    if noise:
        body["noise"] = noise
    return body


def _knob(text_or_doc, knob: str = "noise") -> bool:
    doc = load(text_or_doc) if isinstance(text_or_doc, str) else text_or_doc
    return knob in (doc.get("params") or {})


def noise_layers(
    kind: str,
    *,
    scale_knob: str | None = None,
    wobble: float | None = None,
    outliers: tuple[float, float] | None = None,
    step: float | None = None,
    misread: float | None = None,
    gaps_shared: str | None = None,
    gaps_own: tuple[float, float, float] | None = None,
    missed: float | None = None,
    timing_ms: float | None = None,
    field_wobble: dict[str, float] | None = None,
    field_outliers: dict[str, tuple[float, float]] | None = None,
) -> list:
    """Noise for a new measurement, in plain options.

    ``kind``: ``continuous`` | ``states`` | ``event``. ``wobble``: random jitter (sd); ``outliers``: (chance,
    times-bigger); ``step``: rounding; ``misread``: chance a state is read wrong; ``gaps_shared``: use the gaps of an
    existing sensor (``sensor_dropouts`` entry); ``gaps_own``: (gaps per minute, shortest s, longest s);
    ``missed``: chance an event is not recorded; ``timing_ms``: timing error; ``field_*``: per event field.
    ``scale_knob`` multiplies chances and sizes by a knob (e.g. ``noise``) so one slider scales all noise.
    """

    def k(x: float) -> Any:
        return _q(f"{fmt(x)} * {scale_knob}") if scale_knob else x

    out = []
    if kind in ("continuous", "states"):
        if kind == "continuous":
            if wobble:
                out.append(_flow({"type": "jitter", "sd": k(wobble)}))
            if outliers and outliers[0]:
                out.append(_flow({"type": "outlier", "p": k(outliers[0]), "scale": outliers[1]}))
            if step:
                out.append(_flow({"type": "quantize", "step": step}))
        elif misread:
            out.append(_flow({"type": "flip", "p": k(misread)}))
        if gaps_shared:
            out.append(_flow({"type": "dropout", "shared": gaps_shared}))
        elif gaps_own and gaps_own[0]:
            per_min, lo, hi = gaps_own
            out.append(_flow({
                "type": "dropout", "starts_per_min": k(per_min),
                "duration_s": _flow({"dist": "uniform", "low": lo, "high": hi}),
            }))
    elif kind == "event":
        for f, sd in (field_wobble or {}).items():
            if sd:
                out.append(_flow({"field": f, "type": "jitter", "sd": k(sd)}))
        for f, (p, scale) in (field_outliers or {}).items():
            if p:
                out.append(_flow({"field": f, "type": "outlier", "p": k(p), "scale": scale}))
        if missed:
            out.append(_flow({"type": "drop_event", "p": k(missed)}))
        if timing_ms:
            out.append(_flow({"type": "time_jitter", "sd_ms": k(timing_ms)}))
    return out


# ---------------------------------------------------------------------------------------------------------------
# add / change / rename / delete nodes
# ---------------------------------------------------------------------------------------------------------------
def _to_commented(x: Any) -> Any:
    if isinstance(x, CommentedMap | CommentedSeq):
        return x
    if isinstance(x, dict):
        return CommentedMap((k, _to_commented(v)) for k, v in x.items())
    if isinstance(x, list):
        s = CommentedSeq(_to_commented(v) for v in x)
        if all(not isinstance(v, dict | list) for v in x):
            s.fa.set_flow_style()
        return s
    return x


def add_node(text: str, name: str, body: dict) -> str:
    """Add a node. Hidden factors go after the last hidden factor, measurements at the end."""
    cs = compiled(text)
    problem = name_problem(cs, name)
    if problem:
        raise EditError([(f"nodes.{name}", problem)])
    doc = load(text)
    nodes = doc.get("nodes")
    if not isinstance(nodes, CommentedMap) or len(nodes) == 0:
        nodes = CommentedMap()
        doc["nodes"] = nodes
    body = _to_commented(body)
    if body.get("observed"):
        pos = len(nodes)
    else:
        keys = list(nodes)
        hidden = [i for i, n in enumerate(keys) if not (nodes[n] or {}).get("observed")]
        pos = (hidden[-1] + 1) if hidden else 0
    nodes.insert(pos, name, body)
    return _finish(doc)


def add_param(text: str, name: str, default: float = 1.0) -> str:
    """Add a named knob (param) to ``params`` with its default numeric value."""
    cs = compiled(text)
    clean = name.strip()
    problem = name_problem(cs, clean)
    if problem:
        raise EditError([(f"params.{clean}", problem)])
    try:
        val = float(default)
    except (TypeError, ValueError):
        raise EditError([(f"params.{clean}", "Default value must be a number.")]) from None
    if not math.isfinite(val):
        raise EditError([(f"params.{clean}", "Default value must be a finite number.")])
    doc = load(text)
    params = doc.get("params")
    if not isinstance(params, CommentedMap) or len(params) == 0:
        params = CommentedMap()
        if "params" in doc:
            doc["params"] = params
        else:
            keys = list(doc)
            insert_at = next((i for i, k in enumerate(keys) if k in ("population", "nodes")), len(keys))
            doc.insert(insert_at, "params", params)
    params[clean] = val
    return _finish(doc)


def delete_param(text: str, name: str) -> str:
    """Remove a named knob (param) from ``params``. Refused if any formula or noise still uses it."""
    from .describe import param_usage

    cs = compiled(text)
    if name not in cs.params:
        raise EditError(f"Knob '{name}' does not exist.")
    used_in = param_usage(cs).get(name) or []
    if used_in:
        where = ", ".join(used_in[:4]) + (f" (+{len(used_in) - 4} more)" if len(used_in) > 4 else "")
        raise EditError([(f"params.{name}", f"'{name}' is still used in {where}. Remove those references first.")])
    doc = load(text)
    params = doc.get("params")
    if isinstance(params, dict) and name in params:
        del params[name]
        if len(params) == 0:
            doc["params"] = _flow({})
    return _finish(doc)


def set_field(text: str, path: list[str | int], value: Any) -> str:
    """Set one value, e.g. ``["nodes", "grip", "description"]``. ``None`` removes the key."""
    return set_fields(text, [(path, value)])


def set_fields(text: str, changes: list[tuple[list[str | int], Any]]) -> str:
    """Several :func:`set_field` changes at once, validated together (all or nothing)."""
    doc = load(text)
    for path, value in changes:
        cur = doc
        for p in path[:-1]:
            cur = cur[p]
        if value is None:
            if path[-1] in cur:
                del cur[path[-1]]
        elif isinstance(value, list):
            cur[path[-1]] = _to_commented(value)
        else:
            cur[path[-1]] = (_q(value) if isinstance(value, str) and path[-1] not in ("description", "scope", "type",
                                                                                       "name") else value)
    return _finish(doc)


def set_noise(text: str, name: str, layers: list) -> str:
    """Replace a measurement's noise layers (``[]`` removes all noise)."""
    doc = load(text)
    node = doc["nodes"][name]
    if layers:
        node["noise"] = _to_commented(layers)
    elif "noise" in node:
        del node["noise"]
    return _finish(doc)


def _rename_in_expr(src: str, old: str, new: str) -> str:
    """Replace the name ``old`` by ``new`` in an expression, leaving strings ('focused') and spacing alone."""
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return src
    hits = [t for t in toks if t.type == tokenize.NAME and t.string == old]
    if not hits:
        return src
    starts = [0]
    for line in src.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    out = src
    for t in reversed(hits):
        a = starts[t.start[0] - 1] + t.start[1]
        b = starts[t.end[0] - 1] + t.end[1]
        out = out[:a] + new + out[b:]
    return out


_NOT_EXPR_KEYS = {"description", "scope", "type", "dist", "shared", "field", "when", "states", "name"}


def _walk_exprs(obj: Any, path: list, fn) -> None:
    """Call ``fn(container, key, path)`` for every scalar that may be an expression."""
    if isinstance(obj, dict):
        for k in list(obj):
            v = obj[k]
            if k in _NOT_EXPR_KEYS and not isinstance(v, dict):
                continue
            if isinstance(v, dict | list):
                _walk_exprs(v, [*path, k], fn)
            elif isinstance(v, str):
                fn(obj, k, [*path, k])
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, dict | list):
                _walk_exprs(v, [*path, i], fn)
            elif isinstance(v, str):
                fn(obj, i, [*path, i])


def rename_node(text: str, old: str, new: str) -> str:
    """Rename a node and every reference to it (formulas, the target, feature lists)."""
    cs = compiled(text)
    if old not in cs.nodes:
        raise EditError(f"'{old}' does not exist.")
    if new == old:
        return text
    problem = name_problem(cs, new)
    if problem:
        raise EditError([(f"nodes.{old}", problem)])
    doc = load(text)
    nodes = doc["nodes"]
    pos = list(nodes).index(old)
    body = nodes.pop(old)
    nodes.insert(pos, new, body)

    def ren(container, key, _path):
        v = container[key]
        nv = _rename_in_expr(v, old, new)
        if nv != v:
            container[key] = _q(nv)

    for section in ("nodes", "population", "sensor_dropouts"):
        if section in doc:
            _walk_exprs(doc[section], [section], ren)
    if (doc.get("label") or {}).get("node") == old:
        doc["label"]["node"] = new
    feats = doc.get("features")
    if isinstance(feats, dict) and old in feats:
        fpos = list(feats).index(old)
        feats.insert(fpos, new, feats.pop(old))
    return _finish(doc)


def users_of(cs: CompiledScenario, name: str) -> list[str]:
    """Nodes whose formulas use ``name``."""
    return [c for p, c in cs.edges if p == name]


def delete_node(text: str, name: str) -> str:
    """Delete a node. Its connections into other nodes are removed too; refused if one can't be removed cleanly."""
    cs = compiled(text)
    if name not in cs.nodes:
        raise EditError(f"'{name}' does not exist.")
    if cs.label_node and name == cs.label_node:
        raise EditError(f"'{name}' is the target. Make another hidden factor the target first.")
    for user in users_of(cs, name):
        text = remove_connection(text, name, user, _validate_result=False)
    doc = load(text)
    del doc["nodes"][name]
    if len(doc["nodes"]) == 0:
        doc["nodes"] = _flow({})
    feats = doc.get("features")
    if isinstance(feats, dict) and name in feats:
        del feats[name]
    return _finish(doc)


def make_calculated(text: str, name: str) -> str:
    """Convert a numeric ``random`` node into a ``formula`` node backed by a ``<name>_base`` random node.

    Keeps ``clip``, ``scope``, ``description`` (and ``observed``/``noise`` if present) on ``<name>``, and leaves all
    downstream formulas, ``label``, and ``features`` pointing at ``<name>`` so other items can now be connected to it.
    """
    cs = compiled(text)
    if name not in cs.nodes:
        raise EditError(f"'{name}' does not exist.")
    node = cs.nodes[name]
    if node.type != "random":
        raise EditError(f"'{name}' is not a random factor, so it does not need to be converted.")
    if node.categorical:
        raise EditError(f"'{name}' is a category, not a number, so it can't be converted to a calculated value.")
    base_name = f"{name}_base"
    suffix = 2
    while name_problem(cs, base_name) is not None:
        base_name = f"{name}_base{suffix}"
        suffix += 1
    doc = load(text)
    nodes = doc["nodes"]
    pos = list(nodes).index(name)
    orig = nodes.pop(name)

    base_body = CommentedMap()
    base_body["scope"] = orig["scope"]
    base_body["type"] = "random"
    base_body["description"] = f"Base random draw for {name}"
    base_body["dist"] = orig["dist"]

    calc_body = CommentedMap()
    calc_body["scope"] = orig["scope"]
    calc_body["type"] = "formula"
    if orig.get("observed"):
        calc_body["observed"] = orig["observed"]
    if orig.get("description"):
        calc_body["description"] = orig["description"]
    calc_body["expr"] = _q(base_name)
    if orig.get("clip") is not None:
        calc_body["clip"] = orig["clip"]
    if orig.get("noise"):
        calc_body["noise"] = orig["noise"]

    nodes.insert(pos, base_name, base_body)
    nodes.insert(pos + 1, name, calc_body)
    return _finish(doc)


def set_target(
    text: str, name: str, stages: list[tuple[str, float] | dict[str, Any]] | None = None
) -> str:
    """Make ``name`` the target the model predicts, optionally with new stage cut-offs."""
    cs = compiled(text)
    if name not in cs.nodes:
        raise EditError(f"'{name}' does not exist.")
    doc = load(text)
    if not isinstance(doc.get("label"), dict):
        doc["label"] = CommentedMap()
    doc["label"]["node"] = name
    if stages is not None:
        norm = [(s["name"], float(s["max"])) if isinstance(s, dict) else (s[0], float(s[1])) for s in stages]
        seq = CommentedSeq(_flow({"name": n, "max": m}) for n, m in norm)
        doc["label"]["stages"] = seq
    elif "stages" not in doc["label"] or not doc["label"]["stages"]:
        def_stages, _ = default_stages_for_node(text, name)
        seq = CommentedSeq(_flow({"name": s["name"], "max": float(s["max"])}) for s in def_stages)
        doc["label"]["stages"] = seq
    return _finish(doc)


def default_stages_for_node(
    text: str, name: str
) -> tuple[list[dict[str, Any]], tuple[float, float] | None]:
    """Compute 3 equal-width stage bands for ``name`` from its ``clip`` or simulated :func:`typical_ranges`.

    Returns ``(stages, value_range)`` where ``stages`` is ``[{"name": ..., "max": ...}, ...]`` and ``value_range``
    is ``(low, high)`` from ``typical_ranges`` (or ``clip`` if simulation is unavailable, else ``None``).
    """
    cs = compiled(text)
    if name not in cs.nodes:
        raise EditError(f"'{name}' does not exist.")
    node = cs.nodes[name]
    clip = node.clip
    try:
        ranges = typical_ranges(text)
    except Exception:
        ranges = {}
    rng = ranges.get(name)
    value_range: tuple[float, float] | None = (rng.low, rng.high) if rng is not None else None
    if value_range is None and clip is not None and clip[0] is not None and clip[1] is not None:
        value_range = (float(clip[0]), float(clip[1]))

    if clip is not None and clip[0] is not None and clip[1] is not None and clip[1] > clip[0]:
        lo, hi = float(clip[0]), float(clip[1])
    elif rng is not None:
        lo, hi = float(rng.low), float(rng.high)
        if clip is not None and clip[1] is not None:
            hi = max(hi, float(clip[1]))
        if clip is not None and clip[0] is not None:
            lo = min(lo, float(clip[0])) if hi > float(clip[0]) else float(clip[0])
        if hi <= lo:
            step = max(abs(lo) * 0.25, 1.0)
            lo = lo - step if (clip is None or clip[0] is None) else max(float(clip[0]), lo - step)
            hi = max(lo + step, hi + step)
            if clip is not None and clip[1] is not None:
                hi = max(hi, float(clip[1]))
    elif clip is not None and clip[1] is not None:
        hi = float(clip[1])
        lo = hi - max(abs(hi), 1.0)
    elif clip is not None and clip[0] is not None:
        lo = float(clip[0])
        hi = lo + max(abs(lo), 1.0)
    else:
        lo, hi = 0.0, 1.0

    width = (hi - lo) / 3.0
    c1 = float(fmt(lo + width))
    c2 = float(fmt(lo + 2.0 * width))
    c3 = float(fmt(hi))
    if clip is not None and clip[1] is not None and c3 < float(clip[1]):
        c3 = float(clip[1])
    if not (c1 < c2 < c3):
        c1 = lo + width
        c2 = lo + 2.0 * width
        c3 = max(hi, float(clip[1])) if (clip is not None and clip[1] is not None) else hi
        if not (c1 < c2 < c3):
            c1, c2, c3 = lo + 0.5, lo + 1.0, lo + 1.5
    stages = [
        {"name": "low", "max": c1},
        {"name": "medium", "max": c2},
        {"name": "high", "max": c3},
    ]
    return stages, value_range


def resolve_stages(
    stages: list[tuple[str, float | None]],
    *,
    clip: tuple[float | None, float | None] | None = None,
    value_range: tuple[float, float] | None = None,
) -> list[tuple[str, float]]:
    """Normalise edited stage rows, treating a blank last 'up to' as 'everything above'."""
    cleaned = [(str(n).strip(), m) for n, m in stages if str(n).strip()]
    if not cleaned:
        raise EditError("Add at least one stage.")
    out: list[tuple[str, float]] = []
    for i, (sname, raw_m) in enumerate(cleaned):
        is_last = i == len(cleaned) - 1
        m = None if raw_m is None or (isinstance(raw_m, float) and math.isnan(raw_m)) else float(raw_m)
        if not is_last:
            if m is None:
                raise EditError(f"Stage '{sname}' needs an 'up to' cut-off.")
            out.append((sname, m))
            continue
        prev = out[-1][1] if out else None
        if len(out) >= 2:
            step = max(out[-1][1] - out[-2][1], 1e-6)
        elif prev is not None:
            step = max(abs(prev) * 0.5, 1.0)
        else:
            step = 1.0
        clip_hi = float(clip[1]) if (clip is not None and clip[1] is not None) else None
        range_hi = float(value_range[1]) if value_range is not None else None
        if m is not None and (prev is None or m > prev) and (clip_hi is None or m >= clip_hi):
            out.append((sname, m))
        else:
            known_hi = [c for c in (clip_hi, range_hi) if c is not None and (prev is None or c > prev)]
            if known_hi:
                hi = max(known_hi)
            else:
                hi = (prev + step) if prev is not None else 1.0
            val = float(fmt(hi))
            if clip_hi is not None and val < clip_hi:
                val = clip_hi
            if prev is not None and val <= prev:
                val = prev + step
            out.append((sname, val))
    return out


# ---------------------------------------------------------------------------------------------------------------
# connections: where they can land (aspects) and what can be connected (sources)
# ---------------------------------------------------------------------------------------------------------------
# distribution -> (parameter(s) that move its typical value, how)
#   add: amount in the target's units; log: % change, written as + ln(1+%)*S on a log parameter;
#   mul: % change, written as * exp(ln(1+%)*S); prob: percentage points, kept inside clip(…, 0, 1)
MAIN_PARAM: dict[str, tuple[tuple[str, ...], str]] = {
    "normal": (("mean",), "add"),
    "lognormal": (("mean_log",), "log"),
    "uniform": (("low", "high"), "add"),
    "gamma": (("scale",), "mul"),
    "bernoulli": (("p",), "prob"),
    "poisson": (("lam",), "mul"),
    "constant": (("value",), "add"),
}

KIND_UNIT = {
    "add": "in its own units",
    "log": "percent",
    "mul": "percent",
    "prob": "percentage points",
}


@dataclass
class Aspect:
    key: str                         # stable id, e.g. "mean" or "dwell:moving"
    label: str                       # plain words: "level", "time spent in 'moving'"
    kind: str                        # add | log | mul | prob
    paths: list[list[str | int]]     # where the term goes (relative to the node)
    scope: str                       # the scope the expression is evaluated at (limits possible sources)


def allowed_connection_kinds(aspect: Aspect) -> tuple[str, ...]:
    """Connection kinds supported on ``aspect`` (additive aspects also allow multiplicative scaling)."""
    return ("add", "mul") if aspect.kind == "add" else (aspect.kind,)


def aspects(cs: CompiledScenario, name: str) -> list[Aspect]:
    """What about node ``name`` another value can change."""
    node = cs.nodes[name]
    ns = cs.spec.nodes[name]
    out: list[Aspect] = []

    def dist_aspect(key, label, dist_spec, base_path, scope):
        if dist_spec is None or dist_spec.dist not in MAIN_PARAM:
            return
        params, kind = MAIN_PARAM[dist_spec.dist]
        out.append(Aspect(key, label, kind, [[*base_path, p] for p in params], scope))

    if ns.type == "random":
        if ns.dist is not None and ns.dist.dist == "choice":
            for lab in (ns.dist.params.get("weights") or {}):
                out.append(Aspect(f"weight:{lab}", f"chance of being '{lab}'", "mul", [["dist", "weights", lab]],
                                  node.scope))
        else:
            dist_aspect("value", "typical value", ns.dist, ["dist"], node.scope)
    elif ns.type == "formula":
        out.append(Aspect("value", "value", "add", [["expr"]], node.scope))
    elif ns.type == "smooth":
        out.append(Aspect("level", "level", "add", [["mean"]], "frame"))
    elif ns.type == "markov":
        for s in ns.states or []:
            dist_aspect(f"dwell:{s}", f"time spent in '{s}' each visit", (ns.dwell_s or {}).get(s),
                        ["dwell_s", s], "frame")
        nxt = ns.next or {}
        for s in ns.states or []:
            paths = [["next", src, s] for src, row in nxt.items() if s in row and len(row) >= 2]
            if paths:
                out.append(Aspect(f"switch:{s}", f"chance of switching to '{s}'", "mul", paths, "frame"))
    elif ns.type == "event":
        out.append(Aspect("rate", "how often it happens", "mul", [["rate_per_min"]], "frame"))
        for fname, fs in (ns.fields or {}).items():
            params, kind = MAIN_PARAM.get(fs.dist, ((), ""))
            if not params:
                continue
            what = "chance of yes" if kind == "prob" else "typical value"
            out.append(Aspect(f"field:{fname}", f"{fname} ({what})", kind, [["fields", fname, p] for p in params],
                              "event"))
    return out


BUILTIN_TEXT = {
    "t_min": "time since the session started (minutes)",
    "days": "days since the participant's first session",
    "session_index": "session number (0, 1, 2, …)",
    "duration_min": "length of the session (minutes)",
}


@dataclass
class Source:
    term: str        # what goes into the formula: "severity", "(attention == 'absent')", "t_min"
    name: str        # the node or built-in it refers to
    label: str       # plain words for a picker
    per: str         # "each +1 in severity" / "when attention is 'absent'"


def descendants(cs: CompiledScenario, name: str) -> set[str]:
    kids: dict[str, set[str]] = {}
    for p, c in cs.edges:
        kids.setdefault(p, set()).add(c)
    out, stack = set(), [name]
    while stack:
        for c in kids.get(stack.pop(), ()):
            if c not in out:
                out.add(c)
                stack.append(c)
    return out


def sources(cs: CompiledScenario, target: str, aspect: Aspect) -> list[Source]:
    """Everything that may be connected to ``aspect`` of ``target`` (respects time scales; never makes a loop)."""
    rank = SCOPE_RANK[aspect.scope]
    banned = descendants(cs, target) | {target}
    out: list[Source] = []
    for n in cs.topo:
        node = cs.nodes[n]
        if n in banned or node.scope == "event" or SCOPE_RANK[node.scope] > rank:
            continue
        role = "measurement" if node.observed else "hidden factor"
        if node.categorical:
            for s in node.states or []:
                out.append(Source(f"({n} == '{s}')", n, f"{n} is '{s}'  ({role})", f"when {n} is '{s}'"))
        else:
            out.append(Source(n, n, f"{n}  ({role})", f"each +1 in {n}"))
    for b, txt in BUILTIN_TEXT.items():
        if SCOPE_RANK[BUILTINS[b]] <= rank:
            out.append(Source(b, b, f"{b}  ({txt})", f"each +1 in {b}"))
    return out


_SCOPE_PHRASE = {
    "participant": "once per person",
    "session": "once per session",
    "frame": "continuously",
    "event": "per event",
}


def _parse_source_term(source_term: str) -> tuple[str, str | None, bool]:
    """Parse ``'severity'`` → ``('severity', None, False)`` or ``"(attention == 'absent')"`` → ``('attention', 'absent', False)``."""
    try:
        node = ast.parse(source_term.strip(), mode="eval").body
    except SyntaxError:
        raise EditError(f"Invalid source {source_term!r}.") from None
    if isinstance(node, ast.Name):
        return node.id, None, False
    if (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.Eq | ast.NotEq)
    ):
        left, right = node.left, node.comparators[0]
        if isinstance(left, ast.Name) and isinstance(right, ast.Constant) and isinstance(right.value, str):
            return left.id, right.value, isinstance(node.ops[0], ast.NotEq)
        if isinstance(right, ast.Name) and isinstance(left, ast.Constant) and isinstance(left.value, str):
            return right.id, left.value, isinstance(node.ops[0], ast.NotEq)
    raise EditError(f"Unsupported source term {source_term!r}.")


def _aspect_connected_terms(cs: CompiledScenario, target: str, asp: Aspect) -> tuple[set[str], set[tuple[str, str | None, bool]]]:
    """Return ``(referenced_node_names, matched_terms)`` currently present on ``asp.paths`` of ``target``."""
    raw = cs.spec.nodes[target].model_dump(exclude_none=True)
    params = set(cs.params)
    ref_names: set[str] = set()
    terms_found: set[tuple[str, str | None, bool]] = set()
    for path in asp.paths:
        try:
            v = _get(raw, path)
        except (KeyError, IndexError, TypeError):
            continue
        try:
            names = referenced_names(v)
        except ExprError:
            continue
        ref_names |= set(names)
        try:
            tree = ast.parse(str(v), mode="eval").body
        except SyntaxError:
            continue
        inner, exps = _unwrap(tree)
        if exps:
            terms = [(sg, t) for e in exps if len(e.args) == 1 for sg, t in _flatten(e.args[0], ast.Add | ast.Sub)]
            non_exps = [f for f in _factors(inner) if f not in exps]
            if len(non_exps) == 1:
                terms.extend(_flatten(non_exps[0], ast.Add | ast.Sub))
        else:
            terms = list(_flatten(inner, ast.Add | ast.Sub))
        for sign, t in terms:
            for nm in _names(t):
                if nm in cs.nodes or nm in BUILTIN_TEXT:
                    info = _term_info(t, sign, nm, params)
                    if info is not None:
                        terms_found.add((info.source, info.state, info.negated))
    return ref_names, terms_found


def connected_source_terms(cs: CompiledScenario, target: str, aspect_key: str) -> set[str]:
    """Return source terms (matching :attr:`Source.term`) that already affect ``(target, aspect_key)``."""
    asp = next((a for a in aspects(cs, target) if a.key == aspect_key), None)
    if asp is None:
        return set()
    ref_names, terms_found = _aspect_connected_terms(cs, target, asp)
    out: set[str] = set()
    for s in sources(cs, target, asp):
        src_name, state, negated = _parse_source_term(s.term)
        if state is None:
            if src_name in ref_names:
                out.add(s.term)
        elif (src_name, state, negated) in terms_found:
            out.add(s.term)
    return out


def excluded_sources(
    cs: CompiledScenario, target_name: str, aspect_key: str | None = None
) -> list[tuple[str, str]]:
    """Return ``[(node_name, reason)]`` for every node that cannot be connected to ``target_name`` (and ``aspect_key``)."""
    if target_name not in cs.nodes:
        raise EditError(f"'{target_name}' does not exist.")
    asps = aspects(cs, target_name)
    asp = next((a for a in asps if a.key == aspect_key), None) if aspect_key is not None else None
    if asp is not None:
        asp_scope = asp.scope
        asp_label = asp.label
    elif asps:
        asp_scope = max((a.scope for a in asps), key=lambda s: SCOPE_RANK[s])
        asp_label = target_name
    else:
        asp_scope = cs.nodes[target_name].scope
        asp_label = target_name
    rank = SCOPE_RANK[asp_scope]
    desc = descendants(cs, target_name)
    ref_names, terms_found = _aspect_connected_terms(cs, target_name, asp) if asp is not None else (set(), set())

    out: list[tuple[str, str]] = []
    for n in cs.topo:
        if n == target_name:
            continue
        node = cs.nodes[n]
        if node.scope == "event":
            out.append((n, "event node — events can't drive other items (only features summarise them)"))
        elif n in desc:
            out.append((n, f"already depends on {target_name} — connecting it would create a loop"))
        elif SCOPE_RANK[node.scope] > rank:
            out.append((
                n,
                f"changes more often ({_SCOPE_PHRASE.get(node.scope, node.scope)}) than "
                f"{target_name}'s {asp_label} ({_SCOPE_PHRASE.get(asp_scope, asp_scope)})",
            ))
        elif asp is not None:
            if node.categorical:
                states = node.states or []
                if states and all((n, st, False) in terms_found for st in states):
                    out.append((n, f"all states already affect {target_name}'s {asp_label} — use Change to update"))
            elif n in ref_names:
                out.append((n, f"already affects {target_name}'s {asp_label} — use Change to update it"))
    return out


# ---------------------------------------------------------------------------------------------------------------
# add / describe / remove connections
# ---------------------------------------------------------------------------------------------------------------
def coefficient(kind: str, amount: float) -> float:
    """The number written into the formula for a user-facing ``amount`` (units, % or percentage points)."""
    if kind in ("log", "mul"):
        if amount <= -100:
            raise EditError("A decrease can be at most -99 %.")
        return math.log1p(amount / 100.0)
    if kind == "prob":
        return amount / 100.0
    return amount


def amount_from_coefficient(kind: str, c: float) -> float:
    if kind in ("log", "mul"):
        return (math.exp(c) - 1.0) * 100.0
    if kind == "prob":
        return c * 100.0
    return c


def _segment(src: str, node: ast.AST) -> str:
    return ast.get_source_segment(src, node) or ast.unparse(node)


def _seg_factor(src: str, node: ast.AST) -> str:
    """Source text of ``node`` as a factor of a product (ast segments drop the brackets around a sum)."""
    s = _segment(src, node)
    return f"({s})" if _needs_parens_for_product(s) else s


def _needs_parens_for_sum(src: str) -> bool:
    try:
        t = ast.parse(src, mode="eval").body
    except SyntaxError:
        return True
    return isinstance(t, ast.Compare | ast.BoolOp | ast.IfExp | ast.Lambda)


def _needs_parens_for_product(src: str) -> bool:
    try:
        t = ast.parse(src, mode="eval").body
    except SyntaxError:
        return True
    return isinstance(t, ast.BinOp) and isinstance(t.op, ast.Add | ast.Sub) or isinstance(
        t, ast.Compare | ast.BoolOp | ast.UnaryOp | ast.IfExp
    )


def _is_number(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _append_term(old: Any, coef: float, term: str) -> str:
    """``old + coef*term`` written readably (``old - 0.3*severity``)."""
    piece = f"{fmt(abs(coef))}*{term}"
    num = _is_number(old)
    if num == 0:
        return f"-{piece}" if coef < 0 else piece
    s = str(old).strip()
    if _needs_parens_for_sum(s):
        s = f"({s})"
    return f"{s} {'-' if coef < 0 else '+'} {piece}"


def _oneline(s: str) -> str:
    """Formulas written over several lines (YAML ``>-``) become one line once the builder edits them."""
    return re.sub(r"\s*\n\s*", " ", s).strip() if "\n" in s else s


def _is_one_group(s: str) -> bool:
    """True when ``s`` is wholly wrapped in one pair of brackets, e.g. ``(a + b)`` but not ``(a) + (b)``."""
    if not (s.startswith("(") and s.endswith(")")):
        return False
    depth = 0
    for i, ch in enumerate(s):
        depth += ch == "("
        depth -= ch == ")"
        if depth == 0 and i < len(s) - 1:
            return False
    return True


def _append_to_scaled_base(old: str, coef: float, term: str) -> str | None:
    """``base * exp(...)`` + term → ``(base + term) * exp(...)``, so an added effect stays inside the base that the
    multipliers scale (the shape :func:`connections_into` reads back). None when ``old`` isn't of that shape."""
    try:
        tree = ast.parse(old, mode="eval").body
    except SyntaxError:
        return None
    if not (isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Mult)):
        tree_exps = [tree] if isinstance(tree, ast.Call) and isinstance(tree.func, ast.Name) and tree.func.id == "exp" \
            else []
        if not tree_exps:
            return None
        bases: list[ast.AST] = []
        exps = tree_exps
    else:
        _, exps = _unwrap(tree)
        if not exps:
            return None
        bases = [f for f in _factors(tree) if f not in exps]
    if len(bases) > 1:
        return None
    base = _append_term(_segment(old, bases[0]) if bases else "1", coef, term)
    base = f"({base})" if _needs_parens_for_product(base) else base
    return " * ".join([base, *(_seg_factor(old, e) for e in exps)])


def _apply(kind: str, old: Any, coef: float, term: str) -> str:
    old = _oneline(old) if isinstance(old, str) else old
    if kind == "add" and isinstance(old, str):
        scaled = _append_to_scaled_base(old.strip(), coef, term)
        if scaled is not None:
            return scaled
    if kind in ("add", "log"):
        return _append_term(old, coef, term)
    if kind == "mul":
        factor = f"exp({'-' if coef < 0 else ''}{fmt(abs(coef))}*{term})"
        num = _is_number(old)
        if num == 1:
            return factor
        s = str(old).strip()
        if _needs_parens_for_product(s) and not _is_one_group(s):
            s = f"({s})"
        return f"{s} * {factor}"
    if kind == "prob":
        s = str(old).strip()
        try:
            t = ast.parse(s, mode="eval").body
        except SyntaxError:
            t = None
        if (isinstance(t, ast.Call) and isinstance(t.func, ast.Name) and t.func.id == "clip" and len(t.args) == 3):
            inner = _segment(s, t.args[0])
            return f"clip({_append_term(inner, coef, term)}, {_segment(s, t.args[1])}, {_segment(s, t.args[2])})"
        return f"clip({_append_term(s, coef, term)}, 0, 1)"
    raise EditError(f"unknown kind {kind!r}")


def _get(obj, path):
    for p in path:
        obj = obj[p]
    return obj


def _set(obj, path, value):
    for p in path[:-1]:
        obj = obj[p]
    obj[path[-1]] = value


def add_connection(
    text: str,
    source_term: str,
    target: str,
    aspect_key: str,
    amount: float,
    knob: str | None = None,
    *,
    kind: str | None = None,
) -> str:
    """Make ``source_term`` change ``aspect_key`` of ``target`` by ``amount`` per +1 (or while true).

    ``amount`` is in the aspect's unit (:data:`KIND_UNIT`): own units, percent, or percentage points. ``knob``
    (e.g. ``effect``) multiplies the effect, so a slider can weaken or strengthen it later. Pass ``kind="mul"``
    on an additive aspect to multiply it by ``exp(ln(1 + amount/100) * term)`` instead of adding.
    """
    cs = compiled(text)
    if target not in cs.nodes:
        raise EditError(f"'{target}' does not exist.")
    asp = next((a for a in aspects(cs, target) if a.key == aspect_key), None)
    if asp is None:
        raise EditError(f"'{target}' has nothing called {aspect_key!r} that can be connected to.")
    eff_kind = kind or asp.kind
    if eff_kind not in allowed_connection_kinds(asp):
        raise EditError(f"'{eff_kind}' connections are not supported on {target}'s {asp.label}.")
    allowed = {s.term for s in sources(cs, target, asp)}
    if source_term not in allowed:
        raise EditError(f"'{source_term}' can't be connected to {target} ({asp.label}): it would create a loop, or "
                        "it changes more often than what it would affect.")
    src_name, state, negated = _parse_source_term(source_term)
    ref_names, terms_found = _aspect_connected_terms(cs, target, asp)
    already = (src_name in ref_names) if state is None else ((src_name, state, negated) in terms_found)
    if already:
        raise EditError(
            f"'{source_term}' already affects {target}'s {asp.label}. Use Change to update its effect instead."
        )
    if amount == 0:
        raise EditError("An effect of 0 does nothing; enter a positive or negative amount.")
    if knob and knob not in cs.params:
        raise EditError(f"unknown knob {knob!r}")
    coef = coefficient(eff_kind, amount)
    term = f"{knob}*{source_term}" if knob else source_term
    doc = load(text)
    node = doc["nodes"][target]
    for path in asp.paths:
        _set(node, path, _q(_apply(eff_kind, _get(node, path), coef, term)))
    return _finish(doc)


def _strip_specific_sum_terms(
    src: str, tree: ast.AST, source_name: str, state: str | None, negated: bool, params: set[str]
) -> tuple[str | None, int]:
    """Remove simple additive terms matching ``(source_name, state, negated)``.

    Returns ``(remaining_expr_or_None, removed_count)``; raises :class:`_CannotRemove` if ``source_name`` appears
    in a non-simple way (for numeric sources) or if matched terms are tangled.
    """
    kept: list[tuple[int, str]] = []
    removed = 0
    for sign, t in _flatten(tree, ast.Add | ast.Sub):
        if source_name in _names(t):
            info = _term_info(t, sign, source_name, params)
            if info is None:
                if state is None:
                    raise _CannotRemove
                kept.append((sign, _segment(src, t)))
                continue
            if state is None or (info.state == state and info.negated == negated):
                removed += 1
                continue
        kept.append((sign, _segment(src, t)))
    if not kept:
        return None, removed
    parts: list[str] = []
    for i, (sign, s) in enumerate(kept):
        if _needs_parens_for_sum(s) or (sign < 0 and _needs_parens_for_product(s)):
            s = f"({s})"
        if i == 0:
            parts.append(f"-{s}" if sign < 0 else s)
        else:
            parts.append(f" {'-' if sign < 0 else '+'} {s}")
    return "".join(parts), removed


def _replace_connection_in_expr(
    old: Any,
    kind: str,
    source_name: str,
    state: str | None,
    negated: bool,
    coef: float,
    term: str,
    params: set[str],
    identity: str,
) -> tuple[str, int]:
    """Replace an existing simple connection term on one expression; returns ``(new_expr, replaced_count)``."""
    src = _oneline(str(old))
    try:
        tree = ast.parse(src, mode="eval").body
    except SyntaxError:
        raise _CannotRemove from None

    if kind == "prob":
        if (
            isinstance(tree, ast.Call)
            and isinstance(tree.func, ast.Name)
            and tree.func.id == "clip"
            and len(tree.args) == 3
        ):
            if source_name in (_names(tree.args[1]) | _names(tree.args[2])):
                raise _CannotRemove
            rem, count = _strip_specific_sum_terms(src, tree.args[0], source_name, state, negated, params)
            if count == 0:
                return src, 0
            base = f"clip({rem if rem is not None else identity}, {_segment(src, tree.args[1])}, {_segment(src, tree.args[2])})"
            return _apply("prob", base, coef, term), count
        rem, count = _strip_specific_sum_terms(src, tree, source_name, state, negated, params)
        if count == 0:
            return src, 0
        return _apply("prob", rem if rem is not None else identity, coef, term), count

    if kind in ("add", "log", "mul"):
        inner, exps = _unwrap(tree)
        if exps:
            non_exps = [f for f in _factors(inner) if f not in exps]
            in_exp = any(source_name in _names(e) for e in exps)
            in_non_exp = any(source_name in _names(f) for f in non_exps)
            if in_exp and in_non_exp:
                raise _CannotRemove
            if in_exp:
                kept_f: list[str] = []
                total_removed = 0
                for f in _factors(inner):
                    if f in exps and len(f.args) == 1:
                        rem, count = _strip_specific_sum_terms(src, f.args[0], source_name, state, negated, params)
                        total_removed += count
                        if rem is not None:
                            kept_f.append(f"exp({rem})")
                    else:
                        kept_f.append(_seg_factor(src, f))
                if total_removed == 0:
                    return src, 0
                base = " * ".join(kept_f) if kept_f else ("1" if kind == "mul" else identity)
                return _apply(kind, base, coef, term), total_removed
            if in_non_exp and len(non_exps) == 1:
                base_node = non_exps[0]
                rem, count = _strip_specific_sum_terms(src, base_node, source_name, state, negated, params)
                if count == 0:
                    return src, 0
                exp_strs = [_seg_factor(src, e) for e in exps]
                if kind == "add":
                    new_base = _apply("add", rem if rem is not None else identity, coef, term)
                    new_base = f"({new_base})" if _needs_parens_for_product(new_base) else new_base
                    return " * ".join([new_base, *exp_strs]), count
                stripped_base = rem if rem is not None else "1"
                stripped_base = f"({stripped_base})" if _needs_parens_for_product(stripped_base) else stripped_base
                return _apply(kind, " * ".join([stripped_base, *exp_strs]), coef, term), count
            if in_non_exp:
                raise _CannotRemove
            return src, 0

        rem, count = _strip_specific_sum_terms(src, inner, source_name, state, negated, params)
        if count == 0:
            return src, 0
        return _apply(kind, rem if rem is not None else identity, coef, term), count

    raise _CannotRemove


def set_connection(
    text: str,
    source: str,
    target: str,
    aspect_key: str,
    amount: float,
    knob: str | None = None,
    *,
    kind: str | None = None,
) -> str:
    """Replace an existing simple connection from ``source`` on ``(target, aspect_key)`` with a new ``amount``/``knob``.

    Raises :class:`EditError` if the connection does not exist on that aspect or is part of a tangled formula.
    """
    cs = compiled(text)
    if target not in cs.nodes:
        raise EditError(f"'{target}' does not exist.")
    asp = next((a for a in aspects(cs, target) if a.key == aspect_key), None)
    if asp is None:
        raise EditError(f"'{target}' has nothing called {aspect_key!r} that can be connected to.")
    eff_kind = kind or asp.kind
    if eff_kind not in allowed_connection_kinds(asp):
        raise EditError(f"'{eff_kind}' connections are not supported on {target}'s {asp.label}.")
    if amount == 0:
        raise EditError("An effect of 0 does nothing; enter a positive or negative amount.")
    if knob and knob not in cs.params:
        raise EditError(f"unknown knob {knob!r}")
    src_name, state, negated = _parse_source_term(source)
    if src_name not in cs.nodes and src_name not in BUILTIN_TEXT:
        raise EditError(f"'{src_name}' does not exist.")
    coef = coefficient(eff_kind, amount)
    term = f"{knob}*{source}" if knob else source
    params = set(cs.params)
    doc = load(text)
    node = doc["nodes"][target]
    replaced_any = 0
    for path in asp.paths:
        old = _get(node, path)
        try:
            new_expr, count = _replace_connection_in_expr(
                old, eff_kind, src_name, state, negated, coef, term, params, _identity(path)
            )
        except _CannotRemove:
            where = "nodes." + ".".join(map(str, [target, *path]))
            raise EditError([(
                where,
                f"'{source}' is part of a complex formula on {target}'s {asp.label} and can't be replaced "
                "automatically. Edit it under Formulas.",
            )]) from None
        if count:
            replaced_any += count
            _set(node, path, _q(new_expr))
    if not replaced_any:
        raise EditError(f"'{source}' does not currently have an editable effect on {target}'s {asp.label}.")
    return _finish(doc)


# ---- reading connections back -----------------------------------------------------------------------------------
_MUL_KEYS = {"rate_per_min", "scale", "lam"}


def _identity(path: list) -> str:
    """What a formula becomes when its only term is removed: 1 for rates/weights, else 0."""
    if path and (path[-1] in _MUL_KEYS or "next" in path or "initial" in path or "weights" in path):
        return "1"
    return "0"


def _flatten(node: ast.AST, op_types, sign: int = 1) -> list[tuple[int, ast.AST]]:
    """Terms of a sum (op_types = Add/Sub) with their signs."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, op_types):
        left = _flatten(node.left, op_types, sign)
        rsign = -sign if isinstance(node.op, ast.Sub) else sign
        return left + _flatten(node.right, op_types, rsign)
    return [(sign, node)]


def _factors(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _factors(node.left) + _factors(node.right)
    return [node]


def _names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} - {
        n.func.id for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }


def _const(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        c = _const(node.operand)
        return -c if c is not None else None
    return None


@dataclass
class TermInfo:
    coef: float | None      # numeric coefficient if the term is c * [knobs] * S
    knobs: list[str]
    source: str             # the referenced node / built-in
    state: str | None       # categorical comparison state, if any
    negated: bool           # (S != 'x')


def _term_info(term: ast.AST, sign: int, source: str, params: set[str]) -> TermInfo | None:
    """Recognise ``c * knob * S`` / ``c * (S == 'x')`` (the shapes the builder writes), also ``… / c``."""
    if isinstance(term, ast.BinOp) and isinstance(term.op, ast.Div) and _const(term.right):
        sub = _term_info(term.left, sign, source, params)
        if sub is None:
            return None
        return TermInfo((sub.coef or 0) / _const(term.right), sub.knobs, source, sub.state, sub.negated)
    coef, knobs, src_found, state, negated = float(sign), [], False, None, False
    for f in _factors(term):
        c = _const(f)
        if c is not None:
            coef *= c
        elif isinstance(f, ast.Name) and f.id in params:
            knobs.append(f.id)
        elif isinstance(f, ast.Name) and f.id == source and not src_found:
            src_found = True
        elif (isinstance(f, ast.Compare) and len(f.ops) == 1 and isinstance(f.left, ast.Name) and f.left.id == source
              and isinstance(f.ops[0], ast.Eq | ast.NotEq) and isinstance(f.comparators[0], ast.Constant)
              and not src_found):
            src_found, state, negated = True, str(f.comparators[0].value), isinstance(f.ops[0], ast.NotEq)
        elif isinstance(f, ast.UnaryOp) and isinstance(f.op, ast.USub):
            sub = _term_info(f.operand, -1, source, params)
            if sub is None:
                return None
            return TermInfo(coef * (sub.coef or 0), knobs + sub.knobs, source, sub.state, sub.negated)
        else:
            return None
    if not src_found:
        return None
    return TermInfo(coef, knobs, source, state, negated)


def _unwrap(tree: ast.AST) -> tuple[ast.AST, list[ast.AST]]:
    """Strip clip(x, lo, hi) and return (x, [exp(...) factors]) for reading connection terms."""
    if isinstance(tree, ast.Call) and isinstance(tree.func, ast.Name) and tree.func.id == "clip" and len(tree.args) == 3:
        tree = tree.args[0]
    exps: list[ast.AST] = []
    if isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Mult):
        fs = _factors(tree)
        exps = [f for f in fs if isinstance(f, ast.Call) and isinstance(f.func, ast.Name) and f.func.id == "exp"]
    return tree, exps


@dataclass
class Connection:
    source: str
    target: str
    where: str                 # aspect label ("level") or the YAML path
    path: str                  # nodes.<target>.<…>
    effect: str                # plain sentence of the effect
    simple: bool               # True when recognised as a plain term the builder can remove exactly
    formula: str               # the formula it is part of
    aspect_key: str | None = None
    source_term: str | None = None
    coef: float | None = None
    kind: str | None = None
    knob: str | None = None


PARAM_WORD = {
    "mean": "typical value", "mean_log": "typical value", "sd": "spread", "sd_log": "spread", "p": "chance of yes",
    "low": "minimum", "high": "maximum", "a": "shape a", "b": "shape b", "shape": "shape", "scale": "size",
    "lam": "average count", "value": "value",
}


def _path_aspect(cs: CompiledScenario, target: str, path: list) -> Aspect | None:
    for a in aspects(cs, target):
        if path in a.paths:
            return a
    return None


def _path_label(cs: CompiledScenario, target: str, path: list) -> tuple[str, str]:
    """(plain label, kind) for an expression path inside a node."""
    a = _path_aspect(cs, target, path)
    if a is not None:
        return a.label, a.kind
    p = [str(x) for x in path]
    labels = {
        "reversion_s": "how quickly it follows changes", "sd": "how much it wobbles", "clip": "limits",
    }
    if p[0] in labels:
        return labels[p[0]], "add"
    if p[0] == "initial":
        return f"chance of starting in '{p[1]}'", "mul"
    if p[0] == "next" and len(p) >= 3:
        return f"chance of switching from '{p[1]}' to '{p[2]}'", "mul"
    if p[0] == "dwell_s" and len(p) >= 3:
        return f"time spent in '{p[1]}' ({PARAM_WORD.get(p[2], p[2])})", "add"
    if p[0] == "fields" and len(p) >= 3:
        return f"{p[1]} ({PARAM_WORD.get(p[2], p[2])})", "add"
    if p[0] == "dist" and len(p) >= 2:
        return PARAM_WORD.get(p[1], p[1]), "add"
    if p[0] == "noise":
        return "noise", "add"
    return ".".join(p), "add"


def _effect_text(info: TermInfo, kind: str, target_label: str, as_factor: bool = False) -> str:
    """``as_factor`` words a multiplier on an additive value as ``×1.5`` (the builder's 'Multiplies it')."""
    knobs = "".join(f" × knob '{k}'" for k in info.knobs)
    if info.state is not None:
        who = f"while {info.source} is {'not ' if info.negated else ''}'{info.state}'"
    else:
        who = f"each +1 in {info.source}"
    c = info.coef or 0.0
    amt = amount_from_coefficient(kind, c)
    if as_factor:
        what = f"×{math.exp(c):.3g} ({'+' if amt >= 0 else '−'}{abs(amt):.3g}%)"
    elif kind in ("log", "mul"):
        word = "higher" if amt > 0 else "lower"
        if "time spent" in target_label:
            word = "longer" if amt > 0 else "shorter"
        what = f"{abs(amt):.0f}% {word}" if abs(amt) >= 1 else f"{abs(amt):.2g}% {word}"
    elif kind == "prob":
        what = f"{'+' if amt > 0 else '−'}{abs(amt):.3g} percentage points"
    else:
        what = f"{'+' if amt > 0 else '−'}{fmt(abs(amt))}"
    return f"{who}: {target_label} {what}{knobs}"


def connections_into(cs: CompiledScenario, target: str) -> list[Connection]:
    """Every input of ``target``, in words. Unrecognised uses are reported as 'used in the formula'."""
    raw = cs.spec.nodes[target].model_dump(exclude_none=True)
    params = set(cs.params)
    found: list[Connection] = []

    def visit(container, key, path):
        v = container[key]
        try:
            names = referenced_names(v)
        except ExprError:
            return
        # names come back as a set; sort so the GUI lists inputs in the same order every time (built-ins last)
        srcs = sorted((n for n in names if (n in cs.nodes or n in BUILTIN_TEXT) and n != target),
                      key=lambda n: (n not in cs.nodes, cs.topo.index(n) if n in cs.nodes else 0, n))
        if not srcs:
            return
        try:
            tree = ast.parse(str(v), mode="eval").body
        except SyntaxError:
            return
        asp = _path_aspect(cs, target, path)
        label, kind = _path_label(cs, target, path)
        inner, exps = _unwrap(tree)
        non_exps = [f for f in _factors(inner) if f not in exps] if exps else []
        if exps:  # base * exp(c*S): terms inside exp() are multiplicative % changes; single non-exp base may hold additive terms
            terms = [(sg, t, "mul") for e in exps if len(e.args) == 1 for sg, t in _flatten(e.args[0], ast.Add | ast.Sub)]
            if len(non_exps) == 1:
                base_kind = "add" if kind == "mul" else kind
                terms.extend((sg, t, base_kind) for sg, t in _flatten(non_exps[0], ast.Add | ast.Sub))
        else:  # a plain sum; on a rate or weight a plain term adds to it rather than multiplying it
            terms = [(sg, t, "add" if kind == "mul" else kind) for sg, t in _flatten(inner, ast.Add | ast.Sub)]
        for s in srcs:
            texts, simple = [], True
            matched_infos: list[tuple[TermInfo, str]] = []
            for sign, t, tkind in terms:
                if s in _names(t):
                    info = _term_info(t, sign, s, params)
                    if info is None:
                        simple = False
                    else:
                        matched_infos.append((info, tkind))
                        texts.append(_effect_text(info, tkind, label, as_factor=tkind == "mul" and kind == "add"))
            if not texts:
                simple = False
            if exps and len(non_exps) != 1 and any(s in _names(f) for f in non_exps):
                simple = False
            if exps and len(non_exps) == 1 and any(s in _names(e) for e in exps) and s in _names(non_exps[0]):
                simple = False
            effect = "; ".join(texts) if texts else f"used in the formula for {label}"
            if texts and not simple:
                effect += " (and elsewhere in the formula)"
            source_term = coef = eff_kind = knob = None
            if simple and len(matched_infos) == 1:
                info, tkind = matched_infos[0]
                if len(info.knobs) <= 1:
                    if info.state is not None:
                        op = "!=" if info.negated else "=="
                        source_term = f"({info.source} {op} '{info.state}')"
                    else:
                        source_term = info.source
                    coef = info.coef
                    eff_kind = tkind
                    knob = info.knobs[0] if len(info.knobs) == 1 else None
            found.append(Connection(
                s, target, label, "nodes." + ".".join(map(str, [target, *path])), effect, simple, str(v),
                aspect_key=asp.key if asp is not None else None,
                source_term=source_term,
                coef=coef,
                kind=eff_kind,
                knob=knob,
            ))

    _walk_exprs(raw, [], visit)
    return found


# ---- removing a connection ----------------------------------------------------------------------------------------
class _CannotRemove(Exception):
    pass


_SIMPLE_FUNCS = {"log", "log1p", "exp", "sqrt", "abs", "sigmoid"}


def _pure(t: ast.AST, name: str, removable: set[str]) -> bool:
    """True if ``t`` is nothing but the connection itself: ``c * knob * name``, ``c * (name == 'x')``,
    ``log(name)`` … Such a piece is deleted outright; anything else is opened up and edited inside."""
    if _term_info(t, 1, name, removable) is not None:
        return True
    if isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.USub):
        return _pure(t.operand, name, removable)
    if (isinstance(t, ast.Call) and isinstance(t.func, ast.Name) and t.func.id in _SIMPLE_FUNCS
            and len(t.args) == 1):
        return _pure(t.args[0], name, removable)
    return False


def _strip(src: str, node: ast.AST, name: str, removable: set[str]) -> str | None:
    """Source text of ``node`` without the connection to ``name``; None means 'drop this whole piece'."""
    if name not in _names(node):
        return _segment(src, node)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add | ast.Sub):
        kept: list[tuple[int, str]] = []
        for sign, t in _flatten(node, ast.Add | ast.Sub):
            if name in _names(t):
                if _pure(t, name, removable):
                    continue  # a pure connection term: c * knob * name
                r = _strip(src, t, name, removable)
                if r is None:
                    continue
                kept.append((sign, r))
            else:
                kept.append((sign, _segment(src, t)))
        if not kept:
            return None
        parts = []
        for i, (sign, s) in enumerate(kept):
            if _needs_parens_for_sum(s) or (sign < 0 and _needs_parens_for_product(s)):
                s = f"({s})"
            if i == 0:
                parts.append(f"-{s}" if sign < 0 else s)
            else:
                parts.append(f" {'-' if sign < 0 else '+'} {s}")
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        kept_f: list[str] = []
        for f in _factors(node):
            if name not in _names(f):
                kept_f.append(_seg_factor(src, f))
                continue
            if isinstance(f, ast.Name):
                continue  # drop the factor (replace by 1)
            if isinstance(f, ast.Call) and isinstance(f.func, ast.Name) and f.func.id == "exp":
                if len(f.args) != 1:
                    raise _CannotRemove
                # inside exp() the neutral value is 0: a pure term like exp(0.4*name) goes away entirely
                r = None if _pure(f.args[0], name, removable) else _strip(src, f.args[0], name, removable)
                if r is not None:
                    kept_f.append(f"exp({r})")
                continue
            r = _strip(src, f, name, removable)
            if r is None:
                if _pure(f, name, removable):
                    continue
                raise _CannotRemove
            if r.strip() in ("1", "1.0"):
                continue
            kept_f.append(f"({r})" if _needs_parens_for_product(r) else r)
        if not kept_f:
            return None
        return " * ".join(kept_f)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        if name in _names(node.right):
            raise _CannotRemove
        r = _strip(src, node.left, name, removable)
        left = r if r is not None else "1"
        left = f"({left})" if _needs_parens_for_product(left) else left
        right = _segment(src, node.right)
        right = f"({right})" if _needs_parens_for_product(right) or isinstance(node.right, ast.BinOp) else right
        return f"{left} / {right}"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id
        if fn == "clip" and len(node.args) == 3 and name not in _names(node.args[1]) | _names(node.args[2]):
            r = _strip(src, node.args[0], name, removable)
            return f"clip({r if r is not None else '0'}, {_segment(src, node.args[1])}, {_segment(src, node.args[2])})"
        if fn == "where" and len(node.args) == 3 and name not in _names(node.args[0]):
            a = _strip(src, node.args[1], name, removable)
            b = _strip(src, node.args[2], name, removable)
            return f"where({_segment(src, node.args[0])}, {a if a is not None else '0'}, {b if b is not None else '0'})"
        if _pure(node, name, removable):
            return None
        raise _CannotRemove
    if isinstance(node, ast.UnaryOp):
        r = _strip(src, node.operand, name, removable)
        if r is None:
            return None
        return f"-({r})" if isinstance(node.op, ast.USub) and _needs_parens_for_product(r) else (
            f"-{r}" if isinstance(node.op, ast.USub) else f"not {r}")
    if _pure(node, name, removable):
        return None
    raise _CannotRemove


def remove_from_expr(expr: Any, name: str, removable: set[str], identity: str = "0") -> str | None:
    """``expr`` without its connection to ``name``, or None if ``name`` is used in a way that can't be cut out."""
    src = str(expr)
    try:
        tree = ast.parse(src, mode="eval").body
    except SyntaxError:
        return None
    try:
        r = _strip(src, tree, name, removable)
    except _CannotRemove:
        return None
    r = identity if r is None else _oneline(r)
    if _is_one_group(r):  # (a + b) * exp(c*name) minus the multiplier leaves the brackets behind
        r = r[1:-1].strip()
    try:
        if name in referenced_names(r):
            return None
    except ExprError:
        return None
    return r


def remove_connection(text: str, source: str, target: str, _validate_result: bool = True) -> str:
    """Remove every use of ``source`` in ``target``'s formulas. Refused (nothing changes) if a use can't be cut
    out cleanly, e.g. when ``source`` decides between two branches of a ``where(...)``."""
    cs = compiled(text)
    if target not in cs.nodes:
        raise EditError(f"'{target}' does not exist.")
    removable = set(cs.params) | set(BUILTINS) - {source}
    doc = load(text)
    node = doc["nodes"][target]
    problems: list[tuple[str, str]] = []
    changes: list[tuple[Any, Any, str]] = []

    def visit(container, key, path):
        v = container[key]
        try:
            if source not in referenced_names(v):
                return
        except ExprError:
            return
        new = remove_from_expr(v, source, removable, _identity(path))
        where = "nodes." + ".".join(map(str, [target, *path]))
        if new is None:
            problems.append((where, f"'{source}' is used in a way that can't be removed automatically: {v}. "
                                    "Edit this formula by hand."))
        else:
            changes.append((container, key, new))

    _walk_exprs(node, [], visit)
    if problems:
        raise EditError(problems)
    for container, key, new in changes:
        container[key] = _q(new)
    if not _validate_result:
        return dump(doc)
    return _finish(doc)


def preview_remove_connection(text: str, source: str, target: str) -> list[tuple[str, str, str]]:
    """``[(where, before, after)]`` for showing a removal before doing it (raises EditError like the real one)."""
    new = remove_connection(text, source, target)
    before = compiled(text).spec.nodes[target].model_dump(exclude_none=True)
    after = compiled(new).spec.nodes[target].model_dump(exclude_none=True)
    out: list[tuple[str, str, str]] = []

    def visit(container, key, path):
        b = container[key]
        a = _get(after, path)
        if str(a) != str(b):
            out.append(("nodes." + ".".join(map(str, [target, *path])), str(b), str(a)))

    _walk_exprs(before, [], visit)
    return out


# ---- simplifying state sources via safe AST rewriting -----------------------------------------------------------
def _is_bool_const(node: ast.AST) -> bool | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return node.value
    return None


def _is_num_const(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        c = _is_num_const(node.operand)
        return -c if c is not None else None
    return None


def _as_numeric(node: ast.AST) -> ast.AST:
    b = _is_bool_const(node)
    if b is not None:
        return ast.Constant(value=1 if b else 0)
    return node


class _StateSimplifier(ast.NodeTransformer):
    """Replace ``source == '<state>'`` / ``source != '<state>'`` / ``isin(source, ...)`` with bools and simplify."""

    def __init__(self, source: str, assume_state: str):
        self.source = source
        self.assume_state = assume_state

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        node = self.generic_visit(node)  # type: ignore[assignment]
        if len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq | ast.NotEq):
            left, right = node.left, node.comparators[0]
            state_val: str | None = None
            if isinstance(left, ast.Name) and left.id == self.source and isinstance(right, ast.Constant) and isinstance(right.value, str):
                state_val = right.value
            elif isinstance(right, ast.Name) and right.id == self.source and isinstance(left, ast.Constant) and isinstance(left.value, str):
                state_val = left.value
            if state_val is not None:
                eq = state_val == self.assume_state
                return ast.Constant(value=(not eq) if isinstance(node.ops[0], ast.NotEq) else eq)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        node = self.generic_visit(node)  # type: ignore[assignment]
        if not isinstance(node.func, ast.Name):
            return node
        fname = node.func.id
        if fname == "isin" and len(node.args) >= 2:
            first = node.args[0]
            if isinstance(first, ast.Name) and first.id == self.source:
                vals = [a.value for a in node.args[1:] if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                if len(vals) == len(node.args) - 1:
                    return ast.Constant(value=(self.assume_state in vals))
        if fname == "where" and len(node.args) == 3:
            b = _is_bool_const(node.args[0])
            if b is not None:
                return node.args[1] if b else node.args[2]
        if fname == "exp" and len(node.args) == 1:
            arg = _as_numeric(node.args[0])
            node.args[0] = arg
            c = _is_num_const(arg)
            if c == 0.0:
                return ast.Constant(value=1)
        return node

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        node = self.generic_visit(node)  # type: ignore[assignment]
        if isinstance(node.op, ast.Not):
            b = _is_bool_const(node.operand)
            if b is not None:
                return ast.Constant(value=not b)
        if isinstance(node.op, ast.USub):
            op = _as_numeric(node.operand)
            node.operand = op
            c = _is_num_const(op)
            if c == 0.0:
                return ast.Constant(value=0)
        return node

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        node = self.generic_visit(node)  # type: ignore[assignment]
        kept: list[ast.AST] = []
        is_and = isinstance(node.op, ast.And)
        for v in node.values:
            b = _is_bool_const(v)
            if b is None:
                kept.append(v)
            elif is_and and not b:
                return ast.Constant(value=False)
            elif not is_and and b:
                return ast.Constant(value=True)
        if not kept:
            return ast.Constant(value=is_and)
        if len(kept) == 1:
            return kept[0]
        node.values = kept
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        node = self.generic_visit(node)  # type: ignore[assignment]
        left = _as_numeric(node.left)
        right = _as_numeric(node.right)
        node.left, node.right = left, right
        lc, rc = _is_num_const(left), _is_num_const(right)
        if isinstance(node.op, ast.Mult):
            if lc == 0.0 or rc == 0.0:
                return ast.Constant(value=0)
            if lc == 1.0:
                return right
            if rc == 1.0:
                return left
        elif isinstance(node.op, ast.Add):
            if lc == 0.0:
                return right
            if rc == 0.0:
                return left
        elif isinstance(node.op, ast.Sub):
            if rc == 0.0:
                return left
            if lc == 0.0:
                return ast.UnaryOp(op=ast.USub(), operand=right)
        elif isinstance(node.op, ast.Div):
            if lc == 0.0:
                return ast.Constant(value=0)
            if rc == 1.0:
                return left
        return node


def simplify_state_in_expr(expr: Any, source: str, assume_state: str) -> str | None:
    """Substitute ``source`` with ``assume_state`` via safe AST rewriting; returns None if ``source`` still appears."""
    src = _oneline(str(expr))
    try:
        tree = ast.parse(src, mode="eval").body
    except SyntaxError:
        return None
    simplified = _StateSimplifier(source, assume_state).visit(tree)
    simplified = _as_numeric(simplified)
    ast.fix_missing_locations(simplified)
    out = ast.unparse(simplified)
    try:
        if source in referenced_names(out):
            return None
    except ExprError:
        return None
    return out


def remove_state_source(
    text: str, source: str, assume_state: str, target: str | None = None
) -> str:
    """Remove references to categorical node ``source`` by assuming it is always in ``assume_state``.

    Replaces ``(source == '<state>')`` / ``(source != '<state>')`` / ``isin(source, ...)`` with ``True``/``False``
    and simplifies ``where(True, a, b) -> a``, ``where(False, a, b) -> b`` and trivial arithmetic via safe AST
    rewriting. When ``target`` is ``None``, simplifies every node that uses ``source``.
    """
    cs = compiled(text)
    if source not in cs.nodes:
        raise EditError(f"'{source}' does not exist.")
    snode = cs.nodes[source]
    if not snode.categorical or not snode.states:
        raise EditError(f"'{source}' is not a state or category item.")
    if assume_state not in snode.states:
        raise EditError(
            f"'{assume_state}' is not a state of '{source}' (valid: {', '.join(snode.states)})."
        )
    if target is not None:
        if target not in cs.nodes:
            raise EditError(f"'{target}' does not exist.")
        targets = [target]
    else:
        targets = users_of(cs, source)

    doc = load(text)
    problems: list[tuple[str, str]] = []
    changes: list[tuple[Any, Any, str]] = []

    for tgt in targets:
        node = doc["nodes"][tgt]

        def visit(container, key, path, tgt=tgt):
            v = container[key]
            try:
                if source not in referenced_names(v):
                    return
            except ExprError:
                return
            new = simplify_state_in_expr(v, source, assume_state)
            where = "nodes." + ".".join(map(str, [tgt, *path]))
            if new is None:
                problems.append((where, f"'{source}' could not be simplified automatically in: {v}. "
                                        "Edit this formula under Formulas."))
            else:
                changes.append((container, key, new))

        _walk_exprs(node, [], visit)

    if problems:
        raise EditError(problems)
    for container, key, new in changes:
        container[key] = _q(new)
    return _finish(doc)


def preview_remove_state_source(
    text: str, source: str, assume_state: str, target: str | None = None
) -> list[tuple[str, str, str]]:
    """``[(where, before, after)]`` for showing a state-source simplification before applying it."""
    cs = compiled(text)
    targets = [target] if target is not None else users_of(cs, source)
    new = remove_state_source(text, source, assume_state, target=target)
    before_spec = cs.spec.nodes
    after_spec = compiled(new).spec.nodes
    out: list[tuple[str, str, str]] = []
    for tgt in targets:
        if tgt not in before_spec or tgt not in after_spec:
            continue
        before = before_spec[tgt].model_dump(exclude_none=True)
        after = after_spec[tgt].model_dump(exclude_none=True)

        def visit(container, key, path, tgt=tgt, after=after):
            b = container[key]
            a = _get(after, path)
            if str(a) != str(b):
                out.append(("nodes." + ".".join(map(str, [tgt, *path])), str(b), str(a)))

        _walk_exprs(before, [], visit)
    return out


# ---------------------------------------------------------------------------------------------------------------
# friendly settings (reversing body_* encodings for the Settings tab)
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class FriendlySetting:
    """One plain-English editable setting on a node (``value is None`` when driven by a formula)."""

    key: str
    label: str
    value: float | None
    raw_expr: str | None = None
    help: str = ""
    min_value: float | None = None
    max_value: float | None = None


def _const_expr(v: Any) -> float | None:
    if isinstance(v, int | float) and not isinstance(v, bool):
        return float(v)
    try:
        tree = ast.parse(str(v).strip(), mode="eval").body
    except SyntaxError:
        return None
    return _const(tree)


def _rebuild_sum(first: str, rest: list[tuple[int, str]]) -> str:
    parts = [first]
    for sign, seg in rest:
        if _needs_parens_for_sum(seg) or (sign < 0 and _needs_parens_for_product(seg)):
            seg = f"({seg})"
        parts.append(f" {'-' if sign < 0 else '+'} {seg}")
    return "".join(parts)


def _extract_add_base(v: Any) -> float | None:
    c = _const_expr(v)
    if c is not None:
        return c
    src = _oneline(str(v))
    try:
        tree = ast.parse(src, mode="eval").body
    except SyntaxError:
        return None
    if isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Mult):
        fs = _factors(tree)
        if len(fs) >= 2 and all(
            isinstance(f, ast.Call) and isinstance(f.func, ast.Name) and f.func.id == "exp" for f in fs[1:]
        ):
            return _extract_add_base(_segment(src, fs[0]))
    if isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Add | ast.Sub):
        terms = _flatten(tree, ast.Add | ast.Sub)
        c0 = _const(terms[0][1])
        if c0 is not None:
            return terms[0][0] * c0
    return None


def _replace_add_base(old: Any, new_val: float) -> Any:
    if _extract_add_base(old) is None:
        raise EditError("This value is driven by a formula; edit it under Formulas.")
    if _const_expr(old) is not None:
        return _q(fmt(new_val)) if isinstance(old, str) else float(new_val)
    src = _oneline(str(old))
    tree = ast.parse(src, mode="eval").body
    if isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Mult):
        fs = _factors(tree)
        new_head = str(_replace_add_base(_segment(src, fs[0]), new_val))
        if _needs_parens_for_product(new_head):
            new_head = f"({new_head})"
        rest = [_seg_factor(src, f) for f in fs[1:]]
        return _q(" * ".join([new_head, *rest]))
    terms = _flatten(tree, ast.Add | ast.Sub)
    rest = [(sg, _segment(src, t)) for sg, t in terms[1:]]
    return _q(_rebuild_sum(fmt(new_val), rest))


def _extract_log_base(v: Any) -> float | None:
    c = _const_expr(v)
    if c is not None:
        return math.exp(c)
    src = _oneline(str(v))
    try:
        tree = ast.parse(src, mode="eval").body
    except SyntaxError:
        return None
    terms = _flatten(tree, ast.Add | ast.Sub) if (isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Add | ast.Sub)) else [(1, tree)]
    sign0, t0 = terms[0]
    if sign0 == 1 and isinstance(t0, ast.Call) and isinstance(t0.func, ast.Name) and t0.func.id == "log" and len(t0.args) == 1:
        arg = _const(t0.args[0])
        if arg is not None and arg > 0:
            return arg
    c0 = _const(t0)
    if c0 is not None:
        return math.exp(sign0 * c0)
    return None


def _replace_log_base(old: Any, new_typical: float) -> Any:
    if _extract_log_base(old) is None:
        raise EditError("This value is driven by a formula; edit it under Formulas.")
    if new_typical <= 0:
        raise EditError("A positive value needs a typical value above 0.")
    head = f"log({fmt(new_typical)})"
    if _const_expr(old) is not None:
        return _q(head)
    src = _oneline(str(old))
    tree = ast.parse(src, mode="eval").body
    if isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Add | ast.Sub):
        terms = _flatten(tree, ast.Add | ast.Sub)
        rest = [(sg, _segment(src, t)) for sg, t in terms[1:]]
        return _q(_rebuild_sum(head, rest))
    return _q(head)


def _extract_prob_base(v: Any) -> float | None:
    c = _const_expr(v)
    if c is not None:
        return c
    src = _oneline(str(v))
    try:
        tree = ast.parse(src, mode="eval").body
    except SyntaxError:
        return None
    if (
        isinstance(tree, ast.Call)
        and isinstance(tree.func, ast.Name)
        and tree.func.id == "clip"
        and len(tree.args) == 3
    ):
        return _extract_add_base(_segment(src, tree.args[0]))
    return _extract_add_base(src)


def _replace_prob_base(old: Any, new_p: float) -> Any:
    if _extract_prob_base(old) is None:
        raise EditError("This chance is driven by a formula; edit it under Formulas.")
    if not 0.0 <= new_p <= 1.0:
        raise EditError("A chance must be between 0 % and 100 %.")
    if _const_expr(old) is not None:
        return _q(fmt(new_p)) if isinstance(old, str) else float(new_p)
    src = _oneline(str(old))
    tree = ast.parse(src, mode="eval").body
    if (
        isinstance(tree, ast.Call)
        and isinstance(tree.func, ast.Name)
        and tree.func.id == "clip"
        and len(tree.args) == 3
    ):
        inner_new = _replace_add_base(_segment(src, tree.args[0]), new_p)
        return _q(f"clip({inner_new}, {_segment(src, tree.args[1])}, {_segment(src, tree.args[2])})")
    return _replace_add_base(old, new_p)


def _extract_mul_base(v: Any) -> float | None:
    c = _const_expr(v)
    if c is not None:
        return c
    src = _oneline(str(v))
    try:
        tree = ast.parse(src, mode="eval").body
    except SyntaxError:
        return None
    if isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Mult):
        fs = _factors(tree)
        c0 = _const(fs[0])
        if c0 is not None and all(
            isinstance(f, ast.Call) and isinstance(f.func, ast.Name) and f.func.id == "exp" for f in fs[1:]
        ):
            return c0
    return None


def _replace_mul_base(old: Any, new_val: float) -> Any:
    if _extract_mul_base(old) is None:
        raise EditError("This value is driven by a formula; edit it under Formulas.")
    if new_val <= 0:
        raise EditError("Value must be more than 0.")
    if _const_expr(old) is not None:
        return _q(fmt(new_val)) if isinstance(old, str) else float(new_val)
    src = _oneline(str(old))
    tree = ast.parse(src, mode="eval").body
    fs = _factors(tree)
    rest = [_seg_factor(src, f) for f in fs[1:]]
    return _q(" * ".join([fmt(new_val), *rest]))


def _dist_friendly_settings(
    dist_map: dict[str, Any], key_prefix: str = "", label_prefix: str = ""
) -> list[FriendlySetting]:
    dname = dist_map.get("dist")
    out: list[FriendlySetting] = []

    def lbl(text: str) -> str:
        return f"{label_prefix}{text}" if label_prefix else text

    def k(suffix: str) -> str:
        return f"{key_prefix}{suffix}"

    if dname == "normal":
        mv = _extract_add_base(dist_map.get("mean"))
        out.append(FriendlySetting(
            k("mean"), lbl("Typical value"), mv, None if mv is not None else str(dist_map.get("mean")),
            help="Baseline typical value before inputs.",
        ))
        sv = _const_expr(dist_map.get("sd"))
        out.append(FriendlySetting(
            k("sd"), lbl("Give or take (spread)"), sv, None if sv is not None else str(dist_map.get("sd")),
            help="About two in three values fall within ± this amount.", min_value=0.0,
        ))
    elif dname == "lognormal":
        tv = _extract_log_base(dist_map.get("mean_log"))
        out.append(FriendlySetting(
            k("typical"), lbl("Typical value"), round(tv, 6) if tv is not None else None,
            None if tv is not None else str(dist_map.get("mean_log")),
            help="Typical baseline value (any connected effects are kept).", min_value=1e-6,
        ))
        sv = _const_expr(dist_map.get("sd_log"))
        out.append(FriendlySetting(
            k("sd_pct"), lbl("Spread (± %)"), round(sv * 100.0, 4) if sv is not None else None,
            None if sv is not None else str(dist_map.get("sd_log")),
            help="How much values vary around the typical value, roughly ± this percentage.", min_value=0.0,
        ))
    elif dname == "uniform":
        lv = _const_expr(dist_map.get("low"))
        hv = _const_expr(dist_map.get("high"))
        out.append(FriendlySetting(k("low"), lbl("Minimum"), lv, None if lv is not None else str(dist_map.get("low"))))
        out.append(FriendlySetting(k("high"), lbl("Maximum"), hv, None if hv is not None else str(dist_map.get("high"))))
    elif dname == "bernoulli":
        pv = _extract_prob_base(dist_map.get("p"))
        out.append(FriendlySetting(
            k("p_pct"), lbl("Chance of yes (%)"), round(pv * 100.0, 4) if pv is not None else None,
            None if pv is not None else str(dist_map.get("p")),
            help="Baseline chance of yes (0–100 %).", min_value=0.0, max_value=100.0,
        ))
    elif dname == "beta":
        av = _const_expr(dist_map.get("a"))
        bv = _const_expr(dist_map.get("b"))
        if av is not None and bv is not None and av > 0 and bv > 0:
            total = av + bv
            out.append(FriendlySetting(
                k("beta_typical"), lbl("Typical value (0–1)"), round(av / total, 4), None,
                help="Average value between 0 and 1.", min_value=0.01, max_value=0.99,
            ))
            out.append(FriendlySetting(
                k("beta_conc"), lbl("Concentration (higher = tighter)"), round(total, 4), None,
                help="How alike people are: 4 = spread out, 10 = moderate, 30 = tight.", min_value=0.2,
            ))
        else:
            raw_ab = f"a={dist_map.get('a')}, b={dist_map.get('b')}"
            out.append(FriendlySetting(k("beta_typical"), lbl("Typical value (0–1)"), None, raw_ab))
    elif dname == "poisson":
        lv = _extract_add_base(dist_map.get("lam"))
        out.append(FriendlySetting(
            k("lam"), lbl("Average count"), lv, None if lv is not None else str(dist_map.get("lam")),
            min_value=0.0,
        ))
    return out


def friendly_settings(text_or_cs: str | CompiledScenario, name: str) -> list[FriendlySetting]:
    """Inspect a node's parameters in plain terms (matching the Add forms)."""
    if isinstance(text_or_cs, CompiledScenario):
        if name not in text_or_cs.nodes:
            raise EditError(f"'{name}' does not exist.")
        raw = text_or_cs.spec.nodes[name].model_dump(exclude_none=True)
        ntype = text_or_cs.nodes[name].type
    else:
        cs = compiled(text_or_cs)
        if name not in cs.nodes:
            raise EditError(f"'{name}' does not exist.")
        raw = load(text_or_cs)["nodes"][name]
        ntype = cs.nodes[name].type

    out: list[FriendlySetting] = []
    if ntype == "random":
        dist_map = dict(raw.get("dist") or {})
        out.extend(_dist_friendly_settings(dist_map))
    elif ntype == "formula":
        sv = _extract_add_base(raw.get("expr"))
        out.append(FriendlySetting(
            "start", "Start value", sv, None if sv is not None else str(raw.get("expr")),
            help="Baseline value before connected inputs change it.",
        ))
    elif ntype == "smooth":
        lv = _extract_add_base(raw.get("mean"))
        out.append(FriendlySetting(
            "level", "Typical level", lv, None if lv is not None else str(raw.get("mean")),
            help="Baseline level before connected inputs change it.",
        ))
        rv = _const_expr(raw.get("reversion_s"))
        out.append(FriendlySetting(
            "reversion_s", "Follows changes within (seconds)", rv,
            None if rv is not None else str(raw.get("reversion_s")),
            help="How quickly the signal moves to a new level: small = fast and jumpy, large = slow.",
            min_value=0.001,
        ))
        sv = _const_expr(raw.get("sd"))
        out.append(FriendlySetting(
            "sd", "Wobbles on its own by", sv, None if sv is not None else str(raw.get("sd")),
            help="Natural variation around its level, in its own units.", min_value=0.0,
        ))
    elif ntype == "markov":
        dwell = raw.get("dwell_s") or {}
        for st_name in raw.get("states") or []:
            dmap = dict(dwell.get(st_name) or {})
            if dmap.get("dist") == "lognormal":
                tv = _extract_log_base(dmap.get("mean_log"))
                out.append(FriendlySetting(
                    f"dwell:{st_name}",
                    f"Typical time in '{st_name}' (seconds)",
                    round(tv, 6) if tv is not None else None,
                    None if tv is not None else str(dmap.get("mean_log")),
                    help="Typical visit length (any connected effects are kept).",
                    min_value=0.001,
                ))
            else:
                out.append(FriendlySetting(
                    f"dwell:{st_name}",
                    f"Typical time in '{st_name}' (seconds)",
                    None,
                    str(dmap),
                    help="Uses a custom distribution.",
                ))
    elif ntype == "event":
        rv = _extract_mul_base(raw.get("rate_per_min"))
        out.append(FriendlySetting(
            "rate_per_min", "Events per minute (typical)", rv,
            None if rv is not None else str(raw.get("rate_per_min")),
            help="How many events happen per minute on average.", min_value=0.001,
        ))
        gv = _const_expr(raw.get("min_gap_s", 0.0))
        out.append(FriendlySetting(
            "min_gap_s", "At least this many seconds between events", gv,
            None if gv is not None else str(raw.get("min_gap_s")),
            help="0 = events can follow each other closely.", min_value=0.0,
        ))
        for fname, fmap in (raw.get("fields") or {}).items():
            out.extend(_dist_friendly_settings(dict(fmap), key_prefix=f"field:{fname}:", label_prefix=f"{fname} — "))
    return out


def _apply_dist_updates(dist_map: dict[str, Any], updates: dict[str, float]) -> None:
    dname = dist_map.get("dist")
    if dname == "normal":
        if "mean" in updates:
            dist_map["mean"] = _replace_add_base(dist_map["mean"], float(updates["mean"]))
        if "sd" in updates:
            val = float(updates["sd"])
            if val < 0:
                raise EditError("Spread must be 0 or more.")
            dist_map["sd"] = val
    elif dname == "lognormal":
        if "typical" in updates:
            dist_map["mean_log"] = _replace_log_base(dist_map["mean_log"], float(updates["typical"]))
        if "sd_pct" in updates:
            val = float(updates["sd_pct"])
            if val < 0:
                raise EditError("Spread must be 0 % or more.")
            dist_map["sd_log"] = float(fmt(val / 100.0))
    elif dname == "uniform":
        lo = float(updates["low"]) if "low" in updates else _const_expr(dist_map.get("low"))
        hi = float(updates["high"]) if "high" in updates else _const_expr(dist_map.get("high"))
        if lo is not None and hi is not None and hi <= lo:
            raise EditError("The maximum must be larger than the minimum.")
        if "low" in updates:
            dist_map["low"] = float(updates["low"])
        if "high" in updates:
            dist_map["high"] = float(updates["high"])
    elif dname == "bernoulli":
        if "p_pct" in updates:
            dist_map["p"] = _replace_prob_base(dist_map["p"], float(updates["p_pct"]) / 100.0)
    elif dname == "beta":
        if "beta_typical" in updates or "beta_conc" in updates:
            av = _const_expr(dist_map.get("a"))
            bv = _const_expr(dist_map.get("b"))
            if av is None or bv is None or av <= 0 or bv <= 0:
                raise EditError("Beta parameters are driven by a formula; edit them under Formulas.")
            cur_total = av + bv
            typical = float(updates.get("beta_typical", av / cur_total))
            conc = float(updates.get("beta_conc", cur_total))
            if not 0.0 < typical < 1.0:
                raise EditError("The typical value must be between 0 and 1.")
            if conc <= 0:
                raise EditError("Concentration must be more than 0.")
            dist_map["a"] = float(fmt(typical * conc))
            dist_map["b"] = float(fmt((1.0 - typical) * conc))
    elif dname == "poisson":
        if "lam" in updates:
            val = float(updates["lam"])
            if val < 0:
                raise EditError("Average count must be 0 or more.")
            dist_map["lam"] = _replace_add_base(dist_map["lam"], val)


def update_friendly_settings(text: str, name: str, updates: dict[str, float]) -> str:
    """Update one or more plain-English settings from :func:`friendly_settings`, keeping connections intact."""
    if not updates:
        return text
    cs = compiled(text)
    if name not in cs.nodes:
        raise EditError(f"'{name}' does not exist.")
    doc = load(text)
    node = doc["nodes"][name]
    ntype = cs.nodes[name].type

    if ntype == "random":
        _apply_dist_updates(node["dist"], updates)
    elif ntype == "formula":
        if "start" in updates:
            if _extract_add_base(node["expr"]) is None:
                raise EditError("Start value is driven by a formula; edit it under Formulas.")
            node["expr"] = _replace_add_base(node["expr"], float(updates["start"]))
    elif ntype == "smooth":
        if "level" in updates:
            if _extract_add_base(node["mean"]) is None:
                raise EditError("Typical level is driven by a formula; edit it under Formulas.")
            node["mean"] = _replace_add_base(node["mean"], float(updates["level"]))
        if "reversion_s" in updates:
            val = float(updates["reversion_s"])
            if val <= 0:
                raise EditError("'Follows changes within' must be more than 0 seconds.")
            node["reversion_s"] = val
        if "sd" in updates:
            val = float(updates["sd"])
            if val < 0:
                raise EditError("Wobble must be 0 or more.")
            node["sd"] = val
    elif ntype == "markov":
        dwell = node["dwell_s"]
        for k, val in updates.items():
            if not k.startswith("dwell:"):
                raise EditError(f"Unknown setting {k!r} for state node '{name}'.")
            st_name = k.split(":", 1)[1]
            if st_name not in dwell or dwell[st_name].get("dist") != "lognormal":
                raise EditError(f"State '{st_name}' dwell time can't be updated here; edit it under Formulas.")
            if _extract_log_base(dwell[st_name].get("mean_log")) is None:
                raise EditError(f"State '{st_name}' dwell time is driven by a formula; edit it under Formulas.")
            dwell[st_name]["mean_log"] = _replace_log_base(dwell[st_name]["mean_log"], float(val))
    elif ntype == "event":
        if "rate_per_min" in updates:
            if _extract_mul_base(node["rate_per_min"]) is None:
                raise EditError("Events per minute is driven by a formula; edit it under Formulas.")
            node["rate_per_min"] = _replace_mul_base(node["rate_per_min"], float(updates["rate_per_min"]))
        if "min_gap_s" in updates:
            val = float(updates["min_gap_s"])
            if val < 0:
                raise EditError("Minimum gap must be 0 or more.")
            if val == 0 and "min_gap_s" in node:
                node["min_gap_s"] = 0
            elif val > 0 or "min_gap_s" in node:
                node["min_gap_s"] = val
        by_field: dict[str, dict[str, float]] = {}
        for k, val in updates.items():
            if k.startswith("field:"):
                _, fname, sub = k.split(":", 2)
                by_field.setdefault(fname, {})[sub] = float(val)
        fields = node.get("fields") or {}
        for fname, f_upd in by_field.items():
            if fname not in fields:
                raise EditError(f"Unknown event field {fname!r}.")
            _apply_dist_updates(fields[fname], f_upd)
    return _finish(doc)


# ---------------------------------------------------------------------------------------------------------------
# helpers for the forms
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class Range:
    low: float
    high: float
    median: float


def typical_ranges(text: str, sessions: int = 6, minutes: float = 8.0, seed: int = 0) -> dict[str, Range]:
    """Rough 10th-90th percentile of every numeric node, from a few short simulated sessions.

    Used to show "severity is typically 0.2 - 0.7" next to an amount, so a per-unit effect can be judged.
    Works on drafts without a target too (returns ``{}`` if no nodes exist yet).
    """
    import yaml

    from .runner import simulate_session

    _, cs0, _ = compile_draft_text(text)
    if not cs0.nodes:
        return {}
    raw = copy.deepcopy(yaml.safe_load(text))
    raw["population"]["session_minutes"] = {"dist": "constant", "value": minutes}
    tmp_name: str | None = None
    if not raw.get("label"):
        elig = next(
            (n for n, nd in cs0.nodes.items() if nd.scope in ("participant", "session") and not nd.categorical),
            None,
        )
        if elig is None:
            idx = 0
            while True:
                cand = f"_sdg_tmp_label_{idx}"
                if cand not in cs0.nodes and cand not in cs0.params:
                    tmp_name = cand
                    break
                idx += 1
            raw.setdefault("nodes", {})[tmp_name] = {
                "scope": "participant",
                "type": "random",
                "dist": {"dist": "constant", "value": 0.0},
            }
            elig = tmp_name
            max_stage = 1.0
        else:
            clip = cs0.nodes[elig].clip
            max_stage = max(1e18, float(clip[1]) + 1.0) if (clip and clip[1] is not None) else 1e18
        raw["label"] = {"node": elig, "stages": [{"name": "all", "max": max_stage}]}
    sc = Scenario(raw)
    cs = sc.compiled
    vals: dict[str, list[np.ndarray]] = {}
    for p in range(sessions):
        r = simulate_session(sc, seed=seed, participant=p, session=0)
        for k, v in {**r.participant_values, **r.session_values}.items():
            if k == tmp_name:
                continue
            vals.setdefault(k, []).append(np.atleast_1d(np.asarray(v, dtype=np.float64)))
        for k, v in r.clean_frames.items():
            if k == tmp_name:
                continue
            if not cs.nodes[k].categorical:
                vals.setdefault(k, []).append(np.asarray(v, dtype=np.float64)[:: max(1, int(cs.clock_hz))])
    t_end = minutes
    out: dict[str, Range] = {
        "t_min": Range(0.1 * t_end, 0.9 * t_end, 0.5 * t_end),
    }
    for k, arrs in vals.items():
        if k in cs.nodes and cs.nodes[k].categorical:
            continue
        a = np.concatenate(arrs)
        a = a[np.isfinite(a)]
        if len(a):
            lo, med, hi = np.percentile(a, [10, 50, 90])
            out[k] = Range(float(lo), float(hi), float(med))
    return out


@dataclass
class NodeSketch:
    """Everything the item editor shows for one node."""

    name: str
    role: str
    inputs: list[Connection] = field(default_factory=list)
    affects: list[str] = field(default_factory=list)


def sketch(cs: CompiledScenario, name: str) -> NodeSketch:
    node = cs.nodes[name]
    role = "target" if name == cs.label_node else "measurement" if node.observed else "hidden factor"
    return NodeSketch(name, role, connections_into(cs, name), users_of(cs, name))
