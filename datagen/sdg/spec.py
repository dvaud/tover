"""Pydantic models for the YAML scenario format, loading, and parameter overrides.

Distribution form (used consistently everywhere): a distribution is a mapping ``{dist: <name>, <param>: ...}``.
A ``random`` node puts it under ``dist:``; markov ``dwell_s`` maps each state to one; an event field IS one (with
the extra keys ``when`` and ``clip``); ``population.session_minutes`` and dropout ``duration_s`` are one.
"""

from __future__ import annotations

import copy
import hashlib
import json
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

if TYPE_CHECKING:  # pragma: no cover
    from .validate import CompiledScenario

ExprT = float | str  # a number or an expression string
Scope = Literal["participant", "session", "frame", "event"]
NodeType = Literal["random", "formula", "markov", "smooth", "event"]


class ScenarioError(ValueError):
    """One or more problems in a scenario. ``issues`` is a list of ``(yaml_path, message)``."""

    def __init__(self, issues: list[tuple[str, str]]):
        self.issues = issues
        super().__init__(self._fmt())

    def _fmt(self) -> str:
        lines = [f"{len(self.issues)} problem(s) in scenario:"]
        lines += [f"  - {p}: {m}" if p else f"  - {m}" for p, m in self.issues]
        return "\n".join(lines)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DistSpec(BaseModel):
    """``{dist: name, <param>: number | expression, ...}``; params are the extra keys."""

    model_config = ConfigDict(extra="allow")
    dist: str

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


class EventFieldSpec(DistSpec):
    when: str | None = None
    clip: tuple[float | None, float | None] | None = None


class NoiseSpec(BaseModel):
    """``{type: <noise type>, field: <event field>?, <param>: ...}``; params are the extra keys."""

    model_config = ConfigDict(extra="allow")
    type: str
    field: str | None = None

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


class DropoutSpec(_Strict):
    starts_per_min: ExprT
    duration_s: DistSpec


class NodeSpec(_Strict):
    scope: Scope
    type: NodeType
    observed: bool = False
    clip: tuple[float | None, float | None] | None = None
    noise: list[NoiseSpec] = Field(default_factory=list)
    description: str = ""
    # random
    dist: DistSpec | None = None
    # formula
    expr: ExprT | None = None
    # markov
    states: list[str] | None = None
    initial: dict[str, ExprT] | None = None
    dwell_s: dict[str, DistSpec] | None = None
    next: dict[str, dict[str, ExprT]] | None = None
    # smooth
    mean: ExprT | None = None
    reversion_s: ExprT | None = None
    sd: ExprT | None = None
    # event
    rate_per_min: ExprT | None = None
    min_gap_s: float = 0.0
    fields: dict[str, EventFieldSpec] | None = None


class PopulationSpec(_Strict):
    participants: int = Field(ge=1)
    sessions_per_participant: int = Field(ge=1)
    session_minutes: DistSpec
    days_between_sessions: float = 0.0
    unit_label: str = Field(default="participant", min_length=1)
    session_label: str = Field(default="session", min_length=1)


class StageSpec(_Strict):
    name: str
    max: float


class LabelSpec(_Strict):
    node: str
    stages: list[StageSpec] = Field(min_length=1)


FeaturesT = Literal["auto"] | dict[str, list[str] | dict[str, list[str]]]


class ScenarioSpec(_Strict):
    name: str
    description: str = ""
    clock_hz: float = Field(30.0, gt=0)
    params: dict[str, float] = Field(default_factory=dict)
    population: PopulationSpec
    sensor_dropouts: dict[str, DropoutSpec] = Field(default_factory=dict)
    nodes: dict[str, NodeSpec] = Field(min_length=1)
    features: FeaturesT = "auto"
    label: LabelSpec


class DraftScenarioSpec(_Strict):
    """Relaxed scenario spec for in-progress drafts (empty ``nodes`` and/or missing ``label``)."""

    name: str
    description: str = ""
    clock_hz: float = Field(30.0, gt=0)
    params: dict[str, float] = Field(default_factory=dict)
    population: PopulationSpec
    sensor_dropouts: dict[str, DropoutSpec] = Field(default_factory=dict)
    nodes: dict[str, NodeSpec] = Field(default_factory=dict)
    features: FeaturesT = "auto"
    label: LabelSpec | None = None


def _pydantic_issues(e: ValidationError) -> list[tuple[str, str]]:
    out = []
    for err in e.errors():
        loc = [str(x) for x in err["loc"] if not str(x).startswith(("function-", "literal["))]
        # drop union-branch markers pydantic adds (e.g. 'list[str]', 'dict[str,list[str]]')
        loc = [x for x in loc if "[" not in x]
        msg = err["msg"]
        if err["type"] == "extra_forbidden":
            msg = "unknown field (see docs/scenario-reference.md for what is allowed here)"
        elif err["type"] == "missing":
            msg = "required but missing"
        out.append((".".join(loc), msg))
    # de-duplicate while keeping order
    seen, uniq = set(), []
    for item in out:
        if item not in seen:
            seen.add(item)
            uniq.append(item)
    return uniq


class Scenario:
    """A loaded scenario: the raw YAML dict, the parsed spec and (lazily) the compiled, validated model."""

    def __init__(self, raw: dict[str, Any], source: str | None = None):
        if not isinstance(raw, dict):
            raise ScenarioError([("", "scenario file must be a YAML mapping")])
        self.raw = raw
        self.source = source
        try:
            self.spec = ScenarioSpec.model_validate(raw)
        except ValidationError as e:
            raise ScenarioError(_pydantic_issues(e)) from None

    # ---- construction --------------------------------------------------------------------------------------
    @classmethod
    def from_yaml(cls, path: str | Path) -> Scenario:
        p = Path(path)
        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        except yaml.YAMLError as e:
            raise ScenarioError([("", f"YAML syntax error: {e}")]) from None
        return cls(raw, source=str(p))

    @classmethod
    def from_string(cls, text: str) -> Scenario:
        try:
            raw = yaml.safe_load(text)
        except yaml.YAMLError as e:
            raise ScenarioError([("", f"YAML syntax error: {e}")]) from None
        return cls(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Scenario:
        return cls(copy.deepcopy(raw))

    def with_params(self, **overrides: float) -> Scenario:
        """Return a copy with ``params`` overridden. Unknown names are an error."""
        unknown = [k for k in overrides if k not in self.spec.params]
        if unknown:
            valid = ", ".join(self.spec.params) or "(none)"
            raise ScenarioError([(f"params.{k}", f"unknown param (valid: {valid})") for k in unknown])
        raw = copy.deepcopy(self.raw)
        raw.setdefault("params", {})
        for k, v in overrides.items():
            raw["params"][k] = float(v)
        return Scenario(raw, source=self.source)

    def with_population(self, participants: int | None = None, sessions: int | None = None) -> Scenario:
        raw = copy.deepcopy(self.raw)
        if participants is not None:
            raw["population"]["participants"] = int(participants)
        if sessions is not None:
            raw["population"]["sessions_per_participant"] = int(sessions)
        return Scenario(raw, source=self.source)

    # ---- derived --------------------------------------------------------------------------------------------
    @cached_property
    def compiled(self) -> CompiledScenario:
        from .validate import compile_scenario

        return compile_scenario(self.spec)

    def validate(self) -> CompiledScenario:
        return self.compiled

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def params(self) -> dict[str, float]:
        return dict(self.spec.params)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.raw, sort_keys=False, allow_unicode=True)

    @property
    def spec_hash(self) -> str:
        canon = json.dumps(self.raw, sort_keys=True, default=str).encode()
        return hashlib.sha256(canon).hexdigest()

    def __repr__(self) -> str:
        return f"Scenario({self.name!r}, nodes={len(self.spec.nodes)})"
