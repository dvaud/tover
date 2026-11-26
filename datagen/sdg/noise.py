"""Measurement noise layers.

Noise applies only to observed nodes (channels), in the order listed, AFTER every clean value has been computed.
It never feeds back into the graph. Each layer is registered in :data:`REGISTRY` so users can add their own.

Channel kinds a layer can apply to:

- ``continuous``: a float frame channel
- ``categorical``: an int8 frame channel (missing = -1)
- ``field``: one numeric field of an event channel (needs ``field: <name>`` in the spec)
- ``event``: a whole event channel (rows are removed or shifted)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

MISSING_CODE = -1


@dataclass
class EventTable:
    frame: np.ndarray                       # int64 frame index
    t: np.ndarray                           # float64 seconds
    fields: dict[str, np.ndarray]           # float64 per field
    src: np.ndarray | None = None           # row index in the clean table (kept through noise)

    def __len__(self) -> int:
        return len(self.frame)

    def take(self, idx: np.ndarray) -> EventTable:
        src = None if self.src is None else self.src[idx]
        return EventTable(self.frame[idx], self.t[idx], {k: v[idx] for k, v in self.fields.items()}, src)

    def copy(self) -> EventTable:
        src = None if self.src is None else self.src.copy()
        return EventTable(self.frame.copy(), self.t.copy(), {k: v.copy() for k, v in self.fields.items()}, src)


@dataclass
class NoiseContext:
    clock_hz: float
    n_frames: int
    n_states: int = 0                                         # categorical channels only
    shared_masks: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class NoiseType:
    name: str
    kinds: frozenset[str]
    required: tuple[str, ...]
    optional: dict[str, float]
    fn: Callable  # (rng, x, params, ctx) -> new x
    dist_params: tuple[str, ...] = ()       # params that are distribution specs, not expressions
    validate: Callable[[dict], str | None] | None = None  # extra check on the raw params; returns an error


REGISTRY: dict[str, NoiseType] = {}


def register(
    name: str,
    fn: Callable,
    kinds: set[str] | frozenset[str],
    required: tuple[str, ...] = (),
    optional: dict[str, float] | None = None,
    dist_params: tuple[str, ...] = (),
    validate: Callable[[dict], str | None] | None = None,
) -> None:
    """Register a noise layer. ``fn(rng, x, params, ctx)`` returns the noisy copy of ``x``."""
    REGISTRY[name] = NoiseType(name, frozenset(kinds), tuple(required), dict(optional or {}), fn, dist_params, validate)


def dropout_mask(rng: np.random.Generator, n: int, clock_hz: float, starts_per_min: float, durations) -> np.ndarray:
    """Boolean mask of bursts. Starts are a per-frame Bernoulli; ``durations(k)`` returns k durations in seconds."""
    p = float(np.clip(starts_per_min / 60.0 / clock_hz, 0.0, 1.0))
    starts = np.flatnonzero(rng.random(n) < p)
    if len(starts) == 0:
        return np.zeros(n, dtype=bool)
    dur = np.maximum(1, np.round(np.asarray(durations(len(starts)), dtype=np.float64) * clock_hz)).astype(np.int64)
    delta = np.zeros(n + 1, dtype=np.int32)
    np.add.at(delta, starts, 1)
    np.add.at(delta, np.minimum(starts + dur, n), -1)
    return np.cumsum(delta[:-1]) > 0


# ---------------------------------------------------------------------------------------------------------------
# built-in layers
# ---------------------------------------------------------------------------------------------------------------
def _mask(rng, n, p):
    if p >= 1:
        return np.ones(n, dtype=bool)
    return rng.random(n) < max(0.0, p)


def _jitter(rng, x, prm, ctx):
    m = _mask(rng, len(x), prm["p"]) & np.isfinite(x)
    x[m] = x[m] + rng.normal(0.0, max(0.0, prm["sd"]), int(m.sum()))
    return x


def _outlier(rng, x, prm, ctx):
    m = _mask(rng, len(x), prm["p"]) & np.isfinite(x)
    if prm.get("add") is not None and not np.isnan(prm.get("add", np.nan)):
        x[m] = x[m] + prm["add"]
    else:
        x[m] = x[m] * prm["scale"]
    return x


def _quantize(rng, x, prm, ctx):
    step = prm["step"]
    if step > 0:
        x = np.round(x / step) * step
    return x


def _flip(rng, x, prm, ctx):
    k = ctx.n_states
    if k < 2:
        return x
    m = _mask(rng, len(x), prm["p"]) & (x >= 0)
    shift = rng.integers(1, k, int(m.sum()))
    x[m] = ((x[m].astype(np.int64) + shift) % k).astype(x.dtype)
    return x


def _dropout(rng, x, prm, ctx):
    if "shared" in prm:
        mask = ctx.shared_masks[prm["shared"]]
    else:
        mask = dropout_mask(rng, len(x), ctx.clock_hz, prm["starts_per_min"], prm["duration_s"])
    if x.dtype.kind in "iu":
        x[mask] = MISSING_CODE
    else:
        x[mask] = np.nan
    return x


def _drop_event(rng, ev: EventTable, prm, ctx):
    keep = rng.random(len(ev)) >= max(0.0, min(1.0, prm["p"]))
    return ev.take(np.flatnonzero(keep))


def _time_jitter(rng, ev: EventTable, prm, ctx):
    if len(ev) == 0:
        return ev
    t = ev.t + rng.normal(0.0, max(0.0, prm["sd_ms"]) / 1000.0, len(ev))
    t = np.clip(t, 0.0, (ctx.n_frames - 1) / ctx.clock_hz)
    order = np.argsort(t, kind="stable")
    out = ev.take(order)
    out.t = t[order]
    out.frame = np.clip(np.round(out.t * ctx.clock_hz), 0, ctx.n_frames - 1).astype(np.int64)
    return out


def _validate_outlier(raw: dict) -> str | None:
    if ("scale" in raw) == ("add" in raw):
        return "outlier needs exactly one of 'scale' or 'add'"
    return None


def _validate_dropout(raw: dict) -> str | None:
    has_shared = "shared" in raw
    has_own = "starts_per_min" in raw or "duration_s" in raw
    if has_shared and has_own:
        return "dropout takes either 'shared: <name>' or 'starts_per_min' + 'duration_s', not both"
    if not has_shared and not ("starts_per_min" in raw and "duration_s" in raw):
        return "dropout needs 'shared: <name>' or both 'starts_per_min' and 'duration_s'"
    return None


register("jitter", _jitter, {"continuous", "field"}, ("sd",), {"p": 1.0})
register("outlier", _outlier, {"continuous", "field"}, ("p",), {"scale": 1.0, "add": float("nan")}, validate=_validate_outlier)
register("quantize", _quantize, {"continuous", "field"}, ("step",))
register("flip", _flip, {"categorical"}, ("p",))
register(
    "dropout", _dropout, {"continuous", "categorical"}, (), {"starts_per_min": 0.0},
    dist_params=("duration_s",), validate=_validate_dropout,
)
register("drop_event", _drop_event, {"event"}, ("p",))
register("time_jitter", _time_jitter, {"event"}, ("sd_ms",))
