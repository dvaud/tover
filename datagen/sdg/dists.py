"""Distribution registry with vectorised sampling.

Every sampler has the signature ``fn(rng, params, size) -> np.ndarray | float`` where ``params`` maps parameter
names to Python scalars or numpy arrays (already evaluated) and ``size`` is ``None`` (one scalar) or an int.
Arrays broadcast against ``size``.

Invalid parameter values (negative sd, p outside [0, 1], ...) are clipped into the valid range and counted in
:data:`WARNINGS`; they never crash a run. Users can add distributions with :func:`register`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

WARNINGS: Counter[str] = Counter()
_TINY = 1e-12


def _fix(name: str, dist: str, x, lo=None, hi=None, *, strict_lo=False):
    """Clip ``x`` into [lo, hi] (or (lo, hi] when ``strict_lo``) and count how many values had to be clipped."""
    arr = np.asarray(x, dtype=np.float64)
    bad = np.zeros(arr.shape, dtype=bool)
    if lo is not None:
        bad |= (arr <= lo) if strict_lo else (arr < lo)
    if hi is not None:
        bad |= arr > hi
    bad |= ~np.isfinite(arr)
    if bad.any():
        WARNINGS[f"{dist}.{name} clipped to valid range"] += int(bad.sum())
        arr = np.where(np.isfinite(arr), arr, lo if lo is not None else 0.0)
        lo_v = (lo + _TINY) if (strict_lo and lo is not None) else lo
        arr = np.clip(arr, lo_v, hi)
    return arr if arr.ndim else float(arr)


@dataclass(frozen=True)
class Dist:
    name: str
    params: tuple[str, ...]          # required parameter names
    sample: Callable                 # fn(rng, params, size)
    categorical: bool = False        # True for 'choice' (produces state codes)
    discrete: bool = False           # True for bernoulli / poisson (still stored as float)


REGISTRY: dict[str, Dist] = {}


def register(name: str, fn: Callable, params: tuple[str, ...] | list[str] = (), *, discrete: bool = False):
    """Register a custom numeric distribution.

    ``fn(rng, params: dict, size) -> array``; params values may be arrays and must broadcast to ``size``.
    """
    REGISTRY[name] = Dist(name, tuple(params), fn, discrete=discrete)


def _constant(rng, p, size):
    v = np.asarray(p["value"], dtype=np.float64)
    if size is None:
        return v if v.ndim else float(v)
    return np.broadcast_to(v, (size,)).copy()


def _normal(rng, p, size):
    return rng.normal(p["mean"], _fix("sd", "normal", p["sd"], 0.0), size)


def _lognormal(rng, p, size):
    return rng.lognormal(p["mean_log"], _fix("sd_log", "lognormal", p["sd_log"], 0.0), size)


def _uniform(rng, p, size):
    low = np.asarray(p["low"], dtype=np.float64)
    high = np.asarray(p["high"], dtype=np.float64)
    if np.any(high < low):
        WARNINGS["uniform.high < low (swapped)"] += int(np.sum(high < low))
        low, high = np.minimum(low, high), np.maximum(low, high)
    return rng.uniform(low, high, size)


def _beta(rng, p, size):
    return rng.beta(_fix("a", "beta", p["a"], 0.0, strict_lo=True), _fix("b", "beta", p["b"], 0.0, strict_lo=True), size)


def _gamma(rng, p, size):
    return rng.gamma(
        _fix("shape", "gamma", p["shape"], 0.0, strict_lo=True), _fix("scale", "gamma", p["scale"], 0.0), size
    )


def _bernoulli(rng, p, size):
    prob = _fix("p", "bernoulli", p["p"], 0.0, 1.0)
    u = rng.random(size)
    return (u < prob).astype(np.float64) if size is not None else float(u < prob)


def _poisson(rng, p, size):
    out = rng.poisson(_fix("lam", "poisson", p["lam"], 0.0), size)
    return out.astype(np.float64) if size is not None else float(out)


def _choice(rng, p, size):
    """``p['weights']`` is a list of (already evaluated) weights in state order. Returns integer codes."""
    w = [np.asarray(_fix("weights", "choice", x, 0.0), dtype=np.float64) for x in p["weights"]]
    w = np.broadcast_arrays(*w)
    W = np.stack(w, axis=-1)
    tot = W.sum(axis=-1, keepdims=True)
    zero = tot <= 0
    if np.any(zero):
        WARNINGS["choice.weights all zero (uniform used)"] += int(np.sum(zero))
        W = np.where(zero, 1.0, W)
        tot = W.sum(axis=-1, keepdims=True)
    cum = np.cumsum(W / tot, axis=-1)
    u = rng.random(size)
    if size is None and cum.ndim == 1:
        return int(np.searchsorted(cum, u, side="right").clip(0, len(w) - 1))
    if cum.ndim == 1:
        cum = np.broadcast_to(cum, (size, cum.shape[0]))
    codes = (u[:, None] >= cum).sum(axis=-1)
    return np.minimum(codes, len(w) - 1).astype(np.int8)


for _n, _f, _p, _d in [
    ("constant", _constant, ("value",), False),
    ("normal", _normal, ("mean", "sd"), False),
    ("lognormal", _lognormal, ("mean_log", "sd_log"), False),
    ("uniform", _uniform, ("low", "high"), False),
    ("beta", _beta, ("a", "b"), False),
    ("gamma", _gamma, ("shape", "scale"), False),
    ("bernoulli", _bernoulli, ("p",), True),
    ("poisson", _poisson, ("lam",), True),
]:
    register(_n, _f, _p, discrete=_d)
REGISTRY["choice"] = Dist("choice", ("weights",), _choice, categorical=True)


def mean_of(name: str, p: dict[str, float]) -> float:
    """Expected value for scalar params (used by tests and docs)."""
    if name == "constant":
        return p["value"]
    if name == "normal":
        return p["mean"]
    if name == "lognormal":
        return float(np.exp(p["mean_log"] + p["sd_log"] ** 2 / 2))
    if name == "uniform":
        return (p["low"] + p["high"]) / 2
    if name == "beta":
        return p["a"] / (p["a"] + p["b"])
    if name == "gamma":
        return p["shape"] * p["scale"]
    if name == "bernoulli":
        return p["p"]
    if name == "poisson":
        return p["lam"]
    raise KeyError(name)
