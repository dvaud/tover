"""Semantic validation: names, scopes, DAG, states, noise, features and label.

:func:`compile_scenario` turns a parsed :class:`~sdg.spec.ScenarioSpec` into a :class:`CompiledScenario` with every
expression compiled once. All problems found are collected and raised together as a
:class:`~sdg.spec.ScenarioError` whose entries carry the YAML path and a hint.
"""

from __future__ import annotations

import difflib
import keyword
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import yaml
from pydantic import ValidationError

from . import dists as D
from . import features as F
from . import noise as N
from .expr import Expr, ExprError, compile_expr, referenced_names
from .graph import SCOPE_RANK, find_cycle, toposort
from .io import META_COLUMNS
from .spec import DistSpec, DraftScenarioSpec, NodeSpec, ScenarioError, ScenarioSpec, _pydantic_issues

# builtin name -> lowest scope where it exists
BUILTINS: dict[str, str] = {
    "days": "session",
    "session_index": "session",
    "duration_min": "session",
    "t": "frame",
    "t_min": "frame",
    "dt": "frame",
    "frame": "frame",
}

# fields each node type may set (besides the common ones)
_COMMON = {"scope", "type", "observed", "clip", "noise", "description"}
_TYPE_FIELDS = {
    "random": {"dist"},
    "formula": {"expr"},
    "markov": {"states", "initial", "dwell_s", "next"},
    "smooth": {"mean", "reversion_s", "sd"},
    "event": {"rate_per_min", "min_gap_s", "fields"},
}
_REQUIRED = {
    "random": ["dist"],
    "formula": ["expr"],
    "markov": ["states", "initial", "dwell_s", "next"],
    "smooth": ["mean", "reversion_s", "sd"],
    "event": ["rate_per_min"],
}


# ---------------------------------------------------------------------------------------------------------------
# compiled structures
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class CDist:
    name: str
    dist: D.Dist
    params: dict[str, Expr]
    weights: list[Expr] | None = None   # 'choice' only, in label order
    labels: list[str] | None = None

    @property
    def names(self) -> frozenset[str]:
        out: set[str] = set()
        for e in self.params.values():
            out |= e.names
        for e in self.weights or []:
            out |= e.names
        return frozenset(out)

    def eval_params(self, env) -> dict:
        if self.weights is not None:
            return {"weights": [w(env) for w in self.weights]}
        return {k: e(env) for k, e in self.params.items()}

    def sample(self, rng: np.random.Generator, env, size: int | None = None):
        return self.dist.sample(rng, self.eval_params(env), size)


@dataclass
class CNoise:
    type: N.NoiseType
    field: str | None
    params: dict[str, Expr]
    dists: dict[str, CDist]
    shared: str | None
    path: str


@dataclass
class CField:
    name: str
    dist: CDist
    when: Expr | None
    clip: tuple[float | None, float | None] | None


@dataclass
class CNode:
    name: str
    scope: str
    type: str
    observed: bool
    description: str
    clip: tuple[float | None, float | None] | None = None
    categorical: bool = False
    states: list[str] | None = None
    parents: set[str] = field(default_factory=set)
    # random
    dist: CDist | None = None
    # formula
    expr: Expr | None = None
    # markov
    initial: list[Expr | None] | None = None
    dwell: list[CDist] | None = None
    next: list[list[tuple[int, Expr]]] | None = None
    # smooth
    mean: Expr | None = None
    reversion: Expr | None = None
    sd: Expr | None = None
    # event
    rate: Expr | None = None
    min_gap_s: float = 0.0
    fields: list[CField] = field(default_factory=list)
    noise: list[CNoise] = field(default_factory=list)

    @property
    def kind(self) -> str:
        """Channel kind for noise/features: continuous | categorical | event | scalar."""
        if self.scope == "event":
            return "event"
        if self.scope in ("participant", "session"):
            return "scalar"
        return "categorical" if self.categorical else "continuous"


@dataclass
class FeatureItem:
    channel: str
    field: str | None          # event field, or None
    kind: str                  # continuous | categorical | event | field
    stats: list[str]


@dataclass
class CompiledScenario:
    spec: ScenarioSpec | DraftScenarioSpec
    clock_hz: float
    params: dict[str, float]
    nodes: dict[str, CNode]
    order: dict[str, list[str]]            # scope -> topological order
    topo: list[str]
    edges: list[tuple[str, str]]           # (parent, child)
    categories: dict[str, list[str]]
    channels: list[str]
    blocks: list[str]
    label_node: str
    stages: list[tuple[str, float]]
    session_minutes: CDist
    dropouts: dict[str, tuple[Expr, CDist]]
    features: list[FeatureItem]
    warnings: list[tuple[str, str]] = field(default_factory=list)  # (yaml_path, message); not fatal
    draft_missing: list[str] = field(default_factory=list)         # what is still needed to simulate/train

    @property
    def is_draft(self) -> bool:
        """True when the scenario is an incomplete draft (missing nodes or a target)."""
        return bool(self.draft_missing)

    @property
    def truth_blocks(self) -> list[str]:
        """Participant/session-scope building blocks (written as ``truth__*`` columns)."""
        return [n for n in self.topo if self.nodes[n].scope in ("participant", "session") and not self.nodes[n].observed]

    def feature_names(self) -> list[str]:
        out = []
        for item in self.features:
            out += F.expand_names(item, self.nodes[item.channel].states)
        return out

    def summary(self) -> str:
        sp = self.spec
        lines = [f"Scenario '{sp.name}' is valid.", ""]
        if sp.description:
            lines += [sp.description.strip(), ""]
        lines.append(f"clock: {self.clock_hz:g} Hz   knobs (params): " + (", ".join(f"{k}={v:g}" for k, v in self.params.items()) or "(none)"))
        pop = sp.population
        lines.append(f"population: {pop.participants} participants x {pop.sessions_per_participant} sessions")
        lines.append("")
        lines.append(f"Hidden factors ({len(self.blocks)}; * = the target):")
        for scope in ("participant", "session", "frame"):
            names = [n for n in self.order[scope] if not self.nodes[n].observed]
            if names:
                lines.append(f"  {scope:<12} " + ", ".join(_desc(self.nodes[n], self.label_node) for n in names))
        lines.append(f"Measurements ({len(self.channels)}):")
        for n in self.channels:
            node = self.nodes[n]
            noise = ", ".join(z.type.name + (f"[{z.field}]" if z.field else "") + (f"(shared {z.shared})" if z.shared else "") for z in node.noise)
            lines.append(f"  {n:<14} {node.scope:<6} {node.type:<7} noise: {noise or 'none'}")
        lines.append(f"Connections ({len(self.edges)}):")
        for child in self.topo:
            ps = sorted(self.nodes[child].parents, key=self.topo.index)
            if ps:
                lines.append(f"  {child:<14} <- " + ", ".join(ps))
        if self.dropouts:
            lines.append("Shared sensor dropouts: " + ", ".join(self.dropouts))
        lines.append(f"Features: {len(self.feature_names())} per session")
        if self.label_node:
            lines.append(f"Target: {self.label_node}  stages: " + ", ".join(f"{n} (<= {m:g})" for n, m in self.stages))
        else:
            lines.append("Target: (none yet)")
        return "\n".join(lines)


def _desc(node: CNode, label: str) -> str:
    tag = "*" if node.name == label else ""
    return f"{node.name}{tag} ({node.type})"


# ---------------------------------------------------------------------------------------------------------------
# compiler
# ---------------------------------------------------------------------------------------------------------------
class _Validator:
    def __init__(self, spec: ScenarioSpec | DraftScenarioSpec, *, allow_draft: bool = False):
        self.spec = spec
        self.allow_draft = allow_draft
        self.issues: list[tuple[str, str]] = []
        self.params = dict(spec.params)
        self.categories: dict[str, list[str]] = {}
        self.node_scope = {n: s.scope for n, s in spec.nodes.items()}

    def err(self, path: str, msg: str) -> None:
        self.issues.append((path, msg))

    # ---- helpers ------------------------------------------------------------------------------------------
    def _known(self) -> set[str]:
        return set(self.params) | set(BUILTINS) | set(self.spec.nodes)

    def compile(self, source, path: str, scope: str, who: str, extra: dict[str, str] | None = None) -> Expr | None:
        """Compile an expression evaluated at ``scope``; ``extra`` maps extra allowed names to their scope."""
        extra = extra or {}
        try:
            names = referenced_names(source)
        except ExprError as e:
            self.err(path, e.message)
            return None
        known = self._known() | set(extra)
        bad = False
        for n in sorted(names - known):
            close = difflib.get_close_matches(n, sorted(known), n=1)
            hint = f" (did you mean {close[0]!r}?)" if close else ""
            self.err(path, f"unknown name {n!r}{hint}")
            bad = True
        if bad:
            return None
        if not self._check_scope(names, path, scope, who, extra):
            return None
        try:
            return compile_expr(source, known, self.categories)
        except ExprError as e:
            self.err(path, e.message)
            return None

    def _check_scope(self, names, path, scope, who, extra) -> bool:
        ok = True
        rank = SCOPE_RANK[scope]
        for n in sorted(names):
            if n in self.params or n in extra:
                continue
            if n in BUILTINS:
                if SCOPE_RANK[BUILTINS[n]] > rank:
                    self.err(path, f"builtin {n!r} only exists at {BUILTINS[n]} scope or finer, but {who} is evaluated per {scope}")
                    ok = False
                continue
            s = self.node_scope[n]
            if s == "event":
                what = {"event": "event nodes cannot reference other events (use earlier fields of the same event)"}.get(
                    scope, f"{scope} nodes cannot reference events (count events per window in features instead)"
                )
                self.err(path, f"references {n!r} (scope event) but {what}")
                ok = False
            elif SCOPE_RANK[s] > rank:
                allowed = {
                    "participant": "params and participant nodes",
                    "session": "params, participant and session nodes, days, session_index, duration_min",
                }.get(scope, "nodes of the same or a coarser scope")
                self.err(path, f"references {n!r} (scope {s}) but {who} is evaluated per {scope} and can only reference {allowed}")
                ok = False
        return ok

    def compile_dist(
        self, spec: DistSpec, path: str, scope: str, who: str, extra=None, allow_choice=False, skip=()
    ) -> CDist | None:
        if spec.dist not in D.REGISTRY:
            self.err(f"{path}.dist", f"unknown distribution {spec.dist!r} (valid: {', '.join(D.REGISTRY)})")
            return None
        dist = D.REGISTRY[spec.dist]
        params = {k: v for k, v in spec.params.items() if k not in skip}
        if dist.categorical:
            if not allow_choice:
                self.err(f"{path}.dist", "'choice' is only allowed in random nodes (it produces a categorical value)")
                return None
            w = params.get("weights")
            extra_keys = set(params) - {"weights"}
            if extra_keys:
                self.err(path, f"unknown parameter(s) {sorted(extra_keys)} for choice (expected: weights)")
            if not isinstance(w, dict) or len(w) < 2:
                self.err(f"{path}.weights", "choice needs 'weights: {label: weight, ...}' with at least 2 labels")
                return None
            labels = [str(k) for k in w]
            ws = [self.compile(v, f"{path}.weights.{k}", scope, who, extra) for k, v in w.items()]
            if any(x is None for x in ws):
                return None
            return CDist("choice", dist, {}, ws, labels)
        missing = [p for p in dist.params if p not in params]
        unknown = [p for p in params if p not in dist.params]
        for p in missing:
            self.err(f"{path}.{p}", f"missing parameter for {spec.dist} (needs: {', '.join(dist.params)})")
        for p in unknown:
            self.err(f"{path}.{p}", f"unknown parameter for {spec.dist} (valid: {', '.join(dist.params)})")
        if missing or unknown:
            return None
        out = {}
        for k in dist.params:
            v = params[k]
            if isinstance(v, (dict, list)):
                self.err(f"{path}.{k}", "parameter must be a number or an expression string")
                return None
            e = self.compile(v, f"{path}.{k}", scope, who, extra)
            if e is None:
                return None
            out[k] = e
        return CDist(spec.dist, dist, out)

    # ---- phases -------------------------------------------------------------------------------------------
    def run(self) -> CompiledScenario:
        sp = self.spec
        self.check_names()
        self.collect_categories()
        if self.issues:
            raise ScenarioError(self.issues)

        nodes: dict[str, CNode] = {}
        for name, ns in sp.nodes.items():
            node = self.compile_node(name, ns)
            if node is not None:
                nodes[name] = node
        dropouts = self.compile_dropouts()
        sm = self.compile_dist(
            sp.population.session_minutes, "population.session_minutes", "participant", "population.session_minutes",
            extra={"days": "participant", "session_index": "participant"},
        )
        if self.issues:
            raise ScenarioError(self.issues)

        # noise needs dropouts; compile after nodes
        for name, ns in sp.nodes.items():
            nodes[name].noise = self.compile_noise(nodes[name], ns, dropouts)

        names = list(sp.nodes)
        parents = {n: nodes[n].parents for n in names}
        cyc = find_cycle(names, parents)
        if cyc:
            self.err("nodes", "connections form a cycle: " + " -> ".join(cyc) + " (the graph must be a DAG)")
            raise ScenarioError(self.issues)
        topo = toposort(names, parents)
        order = {s: [n for n in topo if nodes[n].scope == s] for s in SCOPE_RANK}
        edges = [(p, c) for c in topo for p in sorted(nodes[c].parents, key=topo.index)]

        channels = [n for n in topo if nodes[n].observed]
        blocks = [n for n in topo if not nodes[n].observed]
        label_node, stages = self.check_label(nodes)
        feats = self.compile_features(nodes, channels)
        if self.issues:
            raise ScenarioError(self.issues)
        used = {p for p, _ in edges}
        warnings = [
            (f"nodes.{n}", f"'{n}' is a hidden factor (observed: false) that nothing uses, so it has no effect. "
                           "If it is something you measure, add 'observed: true'.")
            for n in blocks if n not in used and n != label_node
        ]
        draft_missing: list[str] = []
        if self.allow_draft:
            pop = sp.population
            unit = (pop.unit_label or "participant").strip() or "participant"
            sess = (pop.session_label or "session").strip() or "session"
            if not nodes:
                draft_missing.append("Add at least one hidden factor or measurement")
            if not label_node:
                draft_missing.append(
                    f"Choose a target (a numeric hidden factor with once-per-{unit} or once-per-{sess} scope)"
                )
        return CompiledScenario(
            spec=sp, clock_hz=float(sp.clock_hz), params=self.params, nodes={n: nodes[n] for n in names},
            order=order, topo=topo, edges=edges, categories=self.categories, channels=channels, blocks=blocks,
            label_node=label_node, stages=stages, session_minutes=sm, dropouts=dropouts, features=feats,
            warnings=warnings, draft_missing=draft_missing,
        )

    def check_names(self):
        sp = self.spec
        for n in [*sp.params, *sp.nodes]:
            if not n.isidentifier() or keyword.iskeyword(n):
                self.err(f"nodes.{n}" if n in sp.nodes else f"params.{n}", "name must be a valid identifier (letters, digits, _), not a Python keyword")
        for n in sp.nodes:
            if n in BUILTINS:
                self.err(f"nodes.{n}", f"name collides with builtin {n!r} (builtins: {', '.join(BUILTINS)})")
            if n in sp.params:
                self.err(f"nodes.{n}", f"name collides with param {n!r}")
            if "__" in n:
                self.err(f"nodes.{n}", "node names may not contain '__' (used as the feature-name separator)")
            if n in META_COLUMNS:
                self.err(f"nodes.{n}", f"name collides with an output metadata column ({', '.join(META_COLUMNS)})")
        for p in sp.params:
            if p in BUILTINS:
                self.err(f"params.{p}", f"name collides with builtin {p!r}")

    def collect_categories(self):
        for name, ns in self.spec.nodes.items():
            if ns.type == "markov" and ns.states:
                if len(set(ns.states)) != len(ns.states):
                    self.err(f"nodes.{name}.states", "state names must be unique")
                if len(ns.states) < 2:
                    self.err(f"nodes.{name}.states", "a markov node needs at least 2 states")
                if len(ns.states) > 127:
                    self.err(f"nodes.{name}.states", "at most 127 states are supported")
                self.categories[name] = list(ns.states)
            if ns.type == "random" and ns.dist is not None and ns.dist.dist == "choice":
                w = ns.dist.params.get("weights")
                if isinstance(w, dict):
                    self.categories[name] = [str(k) for k in w]

    def compile_node(self, name: str, ns: NodeSpec) -> CNode | None:
        path = f"nodes.{name}"
        who = f"node {name!r}"
        set_fields = ns.model_fields_set - _COMMON
        wrong = set_fields - _TYPE_FIELDS[ns.type]
        for f_ in sorted(wrong):
            owner = next((t for t, fs in _TYPE_FIELDS.items() if f_ in fs), "?")
            self.err(f"{path}.{f_}", f"field belongs to type '{owner}', not '{ns.type}'")
        for f_ in _REQUIRED[ns.type]:
            if getattr(ns, f_) is None:
                self.err(f"{path}.{f_}", f"required for type '{ns.type}'")
        if (ns.type == "event") != (ns.scope == "event"):
            self.err(path, "type 'event' requires scope 'event', and scope 'event' requires type 'event'")
        if ns.type == "markov" and ns.scope != "frame":
            self.err(f"{path}.scope", "markov nodes must have scope 'frame'")
        if ns.type == "smooth" and ns.scope != "frame":
            self.err(f"{path}.scope", "smooth nodes must have scope 'frame'")
        if ns.observed and ns.scope not in ("frame", "event"):
            self.err(f"{path}.observed", "channels (observed: true) must have scope 'frame' or 'event'")
        if ns.scope == "event" and not ns.observed:
            self.err(f"{path}.observed", "event nodes must be channels (observed: true); nothing can reference an event node")
        if ns.noise and not ns.observed:
            self.err(f"{path}.noise", "noise is only allowed on channels (observed: true)")
        categorical = name in self.categories
        if ns.clip is not None:
            if categorical:
                self.err(f"{path}.clip", "clip is not allowed on categorical nodes")
            if ns.type == "event":
                self.err(f"{path}.clip", "clip is not allowed on event nodes; put 'clip' on individual fields")
            lo, hi = ns.clip
            if lo is not None and hi is not None and lo > hi:
                self.err(f"{path}.clip", f"min {lo} is greater than max {hi}")
        if wrong or any(getattr(ns, f_) is None for f_ in _REQUIRED[ns.type]):
            return None

        node = CNode(name, ns.scope, ns.type, ns.observed, ns.description, clip=ns.clip, categorical=categorical,
                     states=self.categories.get(name), min_gap_s=ns.min_gap_s)
        refs: set[str] = set()
        sc = ns.scope

        def add(x):
            if x is not None:
                refs.update(x.names)
            return x

        if ns.type == "random":
            node.dist = add(self.compile_dist(ns.dist, f"{path}.dist", sc, who, allow_choice=True))
        elif ns.type == "formula":
            node.expr = add(self.compile(ns.expr, f"{path}.expr", sc, who))
        elif ns.type == "smooth":
            node.mean = add(self.compile(ns.mean, f"{path}.mean", sc, who))
            node.reversion = add(self.compile(ns.reversion_s, f"{path}.reversion_s", "session", f"{who}.reversion_s (must resolve to a scalar)"))
            node.sd = add(self.compile(ns.sd, f"{path}.sd", "session", f"{who}.sd (must resolve to a scalar)"))
            if node.reversion is not None and node.reversion.is_constant and node.reversion.constant <= 0:
                self.err(f"{path}.reversion_s", "must be > 0")
        elif ns.type == "markov":
            self._compile_markov(node, ns, path, who, add)
        elif ns.type == "event":
            node.rate = add(self.compile(ns.rate_per_min, f"{path}.rate_per_min", "frame", who))
            if ns.min_gap_s < 0:
                self.err(f"{path}.min_gap_s", "must be >= 0")
            extra: dict[str, str] = {}
            taken = set(self.params) | set(BUILTINS) | set(self.spec.nodes)
            for fname, fs in (ns.fields or {}).items():
                fpath = f"{path}.fields.{fname}"
                if not fname.isidentifier() or "__" in fname:
                    self.err(fpath, "field name must be an identifier without '__'")
                if fname == "events":
                    self.err(fpath, "'events' is reserved (features use it for whole-event stats); rename the field")
                if fname in taken:
                    self.err(fpath, f"field name collides with a node, param or builtin named {fname!r}")
                if fs.clip is not None and None not in fs.clip and fs.clip[0] > fs.clip[1]:
                    self.err(f"{fpath}.clip", f"min {fs.clip[0]} is greater than max {fs.clip[1]}")
                cd = add(self.compile_dist(fs, fpath, "event", f"{who}.fields.{fname}", extra=extra))
                when = add(self.compile(fs.when, f"{fpath}.when", "event", f"{who}.fields.{fname}", extra)) if fs.when else None
                if cd is not None:
                    node.fields.append(CField(fname, cd, when, fs.clip))
                extra = {**extra, fname: "event"}
            refs -= set(ns.fields or {})
        node.parents = {r for r in refs if r in self.spec.nodes}
        if name in node.parents:
            self.err(path, f"node {name!r} references itself")
            node.parents.discard(name)
        return node

    def _compile_markov(self, node: CNode, ns: NodeSpec, path, who, add):
        states = ns.states or []
        valid = ", ".join(states)
        for key in ("initial", "dwell_s", "next"):
            for s in getattr(ns, key) or {}:
                if s not in states:
                    self.err(f"{path}.{key}.{s}", f"unknown state {s!r} (valid: {valid})")
        init = []
        for s in states:
            v = (ns.initial or {}).get(s)
            init.append(add(self.compile(v, f"{path}.initial.{s}", "frame", who)) if v is not None else None)
        if all(x is None for x in init):
            self.err(f"{path}.initial", "give a weight for at least one state")
        node.initial = init
        dwell = []
        for s in states:
            if s not in (ns.dwell_s or {}):
                self.err(f"{path}.dwell_s", f"missing dwell distribution for state {s!r}")
                continue
            dwell.append(add(self.compile_dist(ns.dwell_s[s], f"{path}.dwell_s.{s}", "frame", who)))
        node.dwell = dwell
        nxt = []
        for s in states:
            row = (ns.next or {}).get(s)
            if not row:
                self.err(f"{path}.next.{s}", f"missing next-state weights for state {s!r}")
                nxt.append([])
                continue
            entries = []
            for tgt, w in row.items():
                if tgt == s:
                    self.err(f"{path}.next.{s}.{tgt}", "self transitions are not allowed (a visit's length is its dwell time)")
                    continue
                if tgt not in states:
                    self.err(f"{path}.next.{s}.{tgt}", f"unknown state {tgt!r} (valid: {valid})")
                    continue
                e = add(self.compile(w, f"{path}.next.{s}.{tgt}", "frame", who))
                if e is not None:
                    entries.append((states.index(tgt), e))
            nxt.append(entries)
        node.next = nxt

    def compile_dropouts(self) -> dict[str, tuple[Expr, CDist]]:
        out = {}
        for name, ds in self.spec.sensor_dropouts.items():
            path = f"sensor_dropouts.{name}"
            who = f"sensor dropout {name!r}"
            e = self.compile(ds.starts_per_min, f"{path}.starts_per_min", "session", who)
            d = self.compile_dist(ds.duration_s, f"{path}.duration_s", "session", who)
            if e is not None and d is not None:
                out[name] = (e, d)
        return out

    def compile_noise(self, node: CNode, ns: NodeSpec, dropouts) -> list[CNoise]:
        out = []
        kind = node.kind
        field_names = [f.name for f in node.fields]
        for i, z in enumerate(ns.noise):
            path = f"nodes.{node.name}.noise[{i}]"
            who = f"noise on {node.name!r}"
            if z.type not in N.REGISTRY:
                self.err(f"{path}.type", f"unknown noise type {z.type!r} (valid: {', '.join(N.REGISTRY)})")
                continue
            nt = N.REGISTRY[z.type]
            raw = z.params
            eff_kind = kind
            if kind == "event":
                if z.field is not None:
                    eff_kind = "field"
                    if z.field not in field_names:
                        self.err(f"{path}.field", f"unknown field {z.field!r} (valid: {', '.join(field_names) or 'none'})")
                        continue
            elif z.field is not None:
                self.err(f"{path}.field", "'field' is only used for noise on event channels")
                continue
            if eff_kind not in nt.kinds:
                hint = " (add 'field: <name>' to target one event field)" if kind == "event" and "field" in nt.kinds else ""
                self.err(f"{path}.type", f"noise {z.type!r} does not apply to {eff_kind} channels (applies to: {', '.join(sorted(nt.kinds))}){hint}")
                continue
            if nt.validate:
                msg = nt.validate(raw)
                if msg:
                    self.err(path, msg)
                    continue
            if "shared" in raw and z.type != "dropout":
                self.err(f"{path}.shared", "'shared' is only used by dropout noise")
                continue
            shared = raw.pop("shared", None)
            if shared is not None and shared not in dropouts:
                self.err(f"{path}.shared", f"unknown shared dropout {shared!r} (defined under sensor_dropouts: {', '.join(dropouts) or 'none'})")
                continue
            allowed = set(nt.required) | set(nt.optional) | set(nt.dist_params)
            unknown = set(raw) - allowed
            for u in sorted(unknown):
                self.err(f"{path}.{u}", f"unknown parameter for noise {z.type!r} (valid: {', '.join(sorted(allowed)) or 'none'})")
            missing = [p for p in nt.required if p not in raw]
            for m in missing:
                self.err(f"{path}.{m}", f"missing parameter for noise {z.type!r}")
            if unknown or missing:
                continue
            params, dparams = {}, {}
            for k, v in raw.items():
                if k in nt.dist_params:
                    if not isinstance(v, dict):
                        self.err(f"{path}.{k}", "must be a distribution spec, e.g. {dist: uniform, low: 0.2, high: 2}")
                        continue
                    try:
                        cd = self.compile_dist(DistSpec.model_validate(v), f"{path}.{k}", "session", who)
                    except Exception as e:  # pydantic error: missing 'dist'
                        self.err(f"{path}.{k}", f"invalid distribution spec: {e}")
                        continue
                    if cd is not None:
                        dparams[k] = cd
                        node.parents |= {r for r in cd.names if r in self.spec.nodes}
                else:
                    e = self.compile(v, f"{path}.{k}", "session", who)
                    if e is not None:
                        params[k] = e
                        node.parents |= {r for r in e.names if r in self.spec.nodes}
            out.append(CNoise(nt, z.field, params, dparams, shared, path))
        return out

    def check_label(self, nodes: dict[str, CNode]) -> tuple[str, list[tuple[str, float]]]:
        lab = self.spec.label
        if lab is None:
            if self.allow_draft:
                return "", []
            self.err("label", "required but missing")
            return "", []
        if lab.node not in nodes:
            close = difflib.get_close_matches(lab.node, list(nodes), n=1)
            self.err("label.node", f"unknown node {lab.node!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
            return lab.node, []
        node = nodes[lab.node]
        if node.scope not in ("participant", "session"):
            self.err("label.node", f"label must be a participant- or session-scope node; {lab.node!r} has scope {node.scope}")
        if node.categorical:
            self.err("label.node", f"label must be numeric; {lab.node!r} is categorical")
        stages = [(s.name, float(s.max)) for s in lab.stages]
        names = [s for s, _ in stages]
        if len(set(names)) != len(names):
            self.err("label.stages", "stage names must be unique")
        maxes = [m for _, m in stages]
        if any(b <= a for a, b in zip(maxes, maxes[1:], strict=False)):
            self.err("label.stages", "stage 'max' values must be strictly increasing")
        if node.clip and node.clip[1] is not None and maxes and maxes[-1] < node.clip[1]:
            self.err("label.stages", f"last stage max ({maxes[-1]:g}) must cover the label's range (clip max {node.clip[1]:g})")
        return lab.node, stages

    def compile_features(self, nodes: dict[str, CNode], channels: list[str]) -> list[FeatureItem]:
        fs = self.spec.features
        items: list[FeatureItem] = []
        if fs == "auto":
            for ch in channels:
                node = nodes[ch]
                if node.kind == "event":
                    items.append(FeatureItem(ch, None, "event", list(F.DEFAULTS["event"])))
                    for f_ in node.fields:
                        items.append(FeatureItem(ch, f_.name, "field", list(F.DEFAULTS["field"])))
                else:
                    items.append(FeatureItem(ch, None, node.kind, list(F.DEFAULTS[node.kind])))
            return items
        for ch, spec in fs.items():
            path = f"features.{ch}"
            if ch == "cross":
                self.err(path, "cross features are not supported in this version")
                continue
            if ch not in nodes:
                self.err(path, f"unknown channel {ch!r} (channels: {', '.join(channels)})")
                continue
            node = nodes[ch]
            if not node.observed:
                self.err(path, f"{ch!r} is a building block (observed: false); features are only computed for channels")
                continue
            if node.kind == "event":
                if not isinstance(spec, dict):
                    self.err(path, "event channels take a mapping: {events: [count, rate_per_min], <field>: [stats...]}")
                    continue
                fnames = [f_.name for f_ in node.fields]
                for key, stats in spec.items():
                    if key == "events":
                        items.append(FeatureItem(ch, None, "event", self._check_stats(stats, "event", f"{path}.events")))
                    elif key in fnames:
                        items.append(FeatureItem(ch, key, "field", self._check_stats(stats, "field", f"{path}.{key}")))
                    else:
                        self.err(f"{path}.{key}", f"unknown field {key!r} (valid: events, {', '.join(fnames)})")
            else:
                if not isinstance(spec, list):
                    self.err(path, f"frame channels take a list of stats (valid: {', '.join(F.STATS[node.kind])})")
                    continue
                items.append(FeatureItem(ch, None, node.kind, self._check_stats(spec, node.kind, path)))
        return items

    def _check_stats(self, stats, kind, path) -> list[str]:
        valid = F.STATS[kind]
        good = []
        for s in stats:
            if s not in valid:
                self.err(path, f"stat {s!r} does not fit a {kind} channel (valid: {', '.join(valid)})")
            else:
                good.append(s)
        return good


def compile_scenario(spec: ScenarioSpec) -> CompiledScenario:
    return _Validator(spec).run()


def compile_draft(raw: dict[str, Any]) -> tuple[DraftScenarioSpec, CompiledScenario, list[str]]:
    """Validate and compile an in-progress draft scenario (allowing empty ``nodes`` and/or missing ``label``).

    Every section that IS present is validated with the same strict rules as :func:`compile_scenario`; real syntax
    or semantic mistakes still raise :class:`~sdg.spec.ScenarioError`. Returns ``(spec, compiled, draft_missing)``.
    """
    if not isinstance(raw, dict):
        raise ScenarioError([("", "scenario file must be a YAML mapping")])
    data = dict(raw)
    for map_key in ("nodes", "params", "sensor_dropouts"):
        if map_key in data and data[map_key] is None:
            data[map_key] = {}
    try:
        spec = DraftScenarioSpec.model_validate(data)
    except ValidationError as e:
        raise ScenarioError(_pydantic_issues(e)) from None
    cs = _Validator(spec, allow_draft=True).run()
    return spec, cs, list(cs.draft_missing)


def compile_draft_text(text: str) -> tuple[DraftScenarioSpec, CompiledScenario, list[str]]:
    """Parse YAML ``text`` and compile it as a draft scenario (see :func:`compile_draft`)."""
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ScenarioError([("", f"YAML syntax error: {e}")]) from None
    return compile_draft(raw)
