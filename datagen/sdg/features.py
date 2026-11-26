"""Generic per-session feature extraction.

Feature names: ``<channel>__<stat>`` or ``<channel>__<field>__<stat>``; per-state stats add ``_<state>``.
All statistics are NaN-aware and computed in float64. Fewer than 2 valid points gives NaN, never an error.

Add a stat with :func:`register_stat`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from .noise import EventTable
    from .validate import FeatureItem

NAN = float("nan")


# ---------------------------------------------------------------------------------------------------------------
# continuous stats: fn(values float64 with NaN, t_min float64) -> float
# ---------------------------------------------------------------------------------------------------------------
def _valid(x):
    return x[np.isfinite(x)]


def _guard(fn):
    def wrapped(x, tm):
        v = np.isfinite(x)
        if v.sum() < 2:
            return NAN
        return float(fn(x[v], tm[v]))

    return wrapped


def _slope(x, tm):
    tc = tm - tm.mean()
    den = float(np.dot(tc, tc))
    if den <= 0:
        return NAN
    return float(np.dot(tc, x - x.mean()) / den)


def _cv(x, tm):
    m = x.mean()
    return NAN if m == 0 else x.std(ddof=1) / abs(m)


CONTINUOUS: dict[str, Callable] = {
    "mean": _guard(lambda x, tm: x.mean()),
    "sd": _guard(lambda x, tm: x.std(ddof=1)),
    "median": _guard(lambda x, tm: np.median(x)),
    "p10": _guard(lambda x, tm: np.percentile(x, 10)),
    "p90": _guard(lambda x, tm: np.percentile(x, 90)),
    "cv": _guard(_cv),
    "slope_per_min": _guard(_slope),
    "missing_frac": lambda x, tm: float(np.mean(~np.isfinite(x))) if len(x) else NAN,
}

# ---------------------------------------------------------------------------------------------------------------
# categorical stats: fn(codes int8 with -1 = missing, n_states, clock_hz, duration_min) -> {suffix: value}
# suffix "" means a single feature; otherwise "_<state>".
# ---------------------------------------------------------------------------------------------------------------


def _runs(codes: np.ndarray):
    """Run-length encode: (values, lengths) of consecutive equal codes, including -1 runs."""
    if len(codes) == 0:
        return np.array([], dtype=codes.dtype), np.array([], dtype=np.int64)
    change = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    starts = np.concatenate(([0], change))
    lengths = np.diff(np.concatenate((starts, [len(codes)])))
    return codes[starts], lengths


def _occupancy(codes, k, hz, dur):
    valid = codes >= 0
    nv = int(valid.sum())
    if nv < 2:
        return [NAN] * k
    counts = np.bincount(codes[valid].astype(np.int64), minlength=k)[:k]
    return list(counts / nv)


def _mean_dwell(codes, k, hz, dur):
    vals, lens = _runs(codes)
    if int((codes >= 0).sum()) < 2:
        return [NAN] * k
    out = []
    for s in range(k):
        m = vals == s
        out.append(float(lens[m].mean() / hz) if m.any() else NAN)
    return out


def _transitions(codes):
    """Codes of the NEW state for every change between consecutive valid frames (dropout gaps break runs)."""
    vals, _ = _runs(codes)
    if len(vals) < 2:
        return np.array([], dtype=np.int64)
    prev, cur = vals[:-1], vals[1:]
    ok = (prev >= 0) & (cur >= 0)
    return cur[ok].astype(np.int64)


def _entries(codes, k, hz, dur):
    if int((codes >= 0).sum()) < 2 or dur <= 0:
        return [NAN] * k
    return list(np.bincount(_transitions(codes), minlength=k)[:k] / dur)


def _transitions_per_min(codes, k, hz, dur):
    if int((codes >= 0).sum()) < 2 or dur <= 0:
        return [NAN]
    return [len(_transitions(codes)) / dur]


def _cat_missing(codes, k, hz, dur):
    return [float(np.mean(codes < 0)) if len(codes) else NAN]


CATEGORICAL: dict[str, tuple[Callable, bool]] = {  # name -> (fn, per_state)
    "occupancy": (_occupancy, True),
    "mean_dwell_s": (_mean_dwell, True),
    "entries_per_min": (_entries, True),
    "transitions_per_min": (_transitions_per_min, False),
    "missing_frac": (_cat_missing, False),
}

# ---------------------------------------------------------------------------------------------------------------
# whole-event stats: fn(n_events, duration_min) -> float
# ---------------------------------------------------------------------------------------------------------------
EVENT: dict[str, Callable] = {
    "count": lambda n, dur: float(n),
    "rate_per_min": lambda n, dur: float(n / dur) if dur > 0 else NAN,
}

STATS: dict[str, list[str]] = {
    "continuous": list(CONTINUOUS),
    "categorical": list(CATEGORICAL),
    "event": list(EVENT),
    "field": list(CONTINUOUS),
}
DEFAULTS: dict[str, list[str]] = {
    "continuous": ["mean", "sd", "median", "p10", "p90", "cv", "slope_per_min", "missing_frac"],
    "categorical": ["occupancy", "mean_dwell_s", "entries_per_min", "transitions_per_min", "missing_frac"],
    "event": ["count", "rate_per_min"],
    "field": ["mean", "sd", "median", "p90", "cv", "slope_per_min", "missing_frac"],
}


def register_stat(kind: str, name: str, fn: Callable, per_state: bool = False) -> None:
    """Add a statistic. ``kind`` is continuous | field | categorical | event (see module docs for signatures)."""
    if kind in ("continuous", "field"):
        CONTINUOUS[name] = fn
        for k in ("continuous", "field"):
            if name not in STATS[k]:
                STATS[k].append(name)
    elif kind == "categorical":
        CATEGORICAL[name] = (fn, per_state)
        STATS["categorical"].append(name)
    elif kind == "event":
        EVENT[name] = fn
        STATS["event"].append(name)
    else:
        raise ValueError(f"unknown kind {kind!r}")


def expand_names(item: FeatureItem, states: list[str] | None) -> list[str]:
    base = item.channel if item.field is None else f"{item.channel}__{item.field}"
    out = []
    for s in item.stats:
        if item.kind == "categorical" and CATEGORICAL[s][1]:
            out += [f"{base}__{s}_{st}" for st in states or []]
        else:
            out.append(f"{base}__{s}")
    return out


def extract(
    items: list[FeatureItem],
    frames: dict[str, np.ndarray],
    events: dict[str, EventTable],
    states: dict[str, list[str]],
    t_min: np.ndarray,
    clock_hz: float,
    duration_min: float,
) -> dict[str, float]:
    """Compute one session's feature row from OBSERVED channel values."""
    row: dict[str, float] = {}
    for item in items:
        if item.kind == "continuous":
            x = frames[item.channel].astype(np.float64)
            for s in item.stats:
                row[f"{item.channel}__{s}"] = CONTINUOUS[s](x, t_min)
        elif item.kind == "categorical":
            codes = frames[item.channel]
            st = states[item.channel]
            for s in item.stats:
                fn, per_state = CATEGORICAL[s]
                vals = fn(codes, len(st), clock_hz, duration_min)
                if per_state:
                    for name, v in zip(st, vals, strict=True):
                        row[f"{item.channel}__{s}_{name}"] = float(v)
                else:
                    row[f"{item.channel}__{s}"] = float(vals[0])
        elif item.kind == "event":
            n = len(events[item.channel])
            for s in item.stats:
                row[f"{item.channel}__{s}"] = EVENT[s](n, duration_min)
        elif item.kind == "field":
            ev = events[item.channel]
            x = ev.fields[item.field].astype(np.float64)
            tm = ev.t / 60.0
            for s in item.stats:
                row[f"{item.channel}__{item.field}__{s}"] = CONTINUOUS[s](x, tm) if len(x) else NAN
    return row
