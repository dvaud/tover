"""Shared helpers: a minimal valid scenario dict that tests mutate."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from sdg import Scenario, ScenarioError, simulate_session

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "scenarios"


def make_dict(nodes: dict | None = None, minutes: float = 2, hz: float = 10, **top) -> dict:
    """A minimal valid scenario: participant ``sev`` (the label) and observed smooth channel ``sig``.

    ``nodes`` is merged into the default nodes; a value of ``None`` deletes that node.
    Extra keyword arguments replace top-level keys (``params``, ``sensor_dropouts``, ``label`` ...).
    """
    d = {
        "name": "t",
        "clock_hz": hz,
        "params": {},
        "population": {
            "participants": 3,
            "sessions_per_participant": 2,
            "session_minutes": {"dist": "constant", "value": minutes},
        },
        "nodes": {
            "sev": {"scope": "participant", "type": "random", "dist": {"dist": "uniform", "low": 0, "high": 1}},
            "sig": {"scope": "frame", "type": "smooth", "observed": True, "mean": "sev", "reversion_s": 1, "sd": 0.1},
        },
        "features": "auto",
        "label": {"node": "sev", "stages": [{"name": "lo", "max": 0.5}, {"name": "hi", "max": 1.0}]},
    }
    for k, v in (nodes or {}).items():
        if v is None:
            d["nodes"].pop(k, None)
        else:
            d["nodes"][k] = v
    d.update(top)
    return copy.deepcopy(d)


def scenario(d: dict) -> Scenario:
    sc = Scenario.from_dict(d)
    sc.validate()
    return sc


def build(d: dict):
    """Validate ``d`` and return the CompiledScenario."""
    return scenario(d).compiled


def errors(d: dict) -> ScenarioError:
    """Return the ScenarioError raised by loading + validating ``d`` (fails the test if none)."""
    with pytest.raises(ScenarioError) as ei:
        Scenario.from_dict(d).validate()
    return ei.value


def issue_text(err: ScenarioError) -> str:
    return "\n".join(f"{p}: {m}" for p, m in err.issues)


def run1(d: dict, seed: int = 1, participant: int = 0, session: int = 0):
    return simulate_session(scenario(d), seed=seed, participant=participant, session=session)


def rich_dict(minutes: float = 1, hz: float = 5) -> dict:
    """Small scenario with a markov channel, a smooth channel, an event channel, noise and dropouts."""
    return make_dict(
        minutes=minutes,
        hz=hz,
        sensor_dropouts={"logger": {"starts_per_min": 2, "duration_s": {"dist": "constant", "value": 1}}},
        nodes={
            "sig": {
                "scope": "frame", "type": "smooth", "observed": True,
                "mean": "5 + 3*sev + 2*(mode == 'b')", "reversion_s": 2, "sd": 0.5,
                "noise": [{"type": "jitter", "sd": 0.2}, {"type": "dropout", "shared": "logger"}],
            },
            "mode": {
                "scope": "frame", "type": "markov", "observed": True, "states": ["a", "b"],
                "initial": {"a": 1, "b": 1},
                "dwell_s": {"a": {"dist": "gamma", "shape": 2, "scale": "2 + sev"}, "b": {"dist": "constant", "value": 3}},
                "next": {"a": {"b": 1}, "b": {"a": 1}},
                "noise": [{"type": "flip", "p": 0.02}, {"type": "dropout", "shared": "logger"}],
            },
            "ev": {
                "scope": "event", "type": "event", "observed": True, "rate_per_min": "6", "min_gap_s": 1,
                "fields": {"rt": {"dist": "normal", "mean": "300 + 100*sev", "sd": 20}},
                "noise": [{"field": "rt", "type": "jitter", "sd": 5}, {"type": "drop_event", "p": 0.1}],
            },
        },
    )
