"""Node interface.

A node runner has the signature ``run(node, env, rng, ctx) -> value``:

- ``node``: the compiled :class:`~sdg.validate.CNode`
- ``env``: name -> value for everything already computed (params, builtins, upstream nodes)
- ``rng``: a :class:`numpy.random.Generator` private to this node and session
- ``ctx``: :class:`SimContext`

Participant/session-scope nodes return a Python float (or int code for categorical nodes). Frame-scope nodes
return a full-length array (float32, or int8 codes). Event nodes return an :class:`~sdg.noise.EventTable`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass
class SimContext:
    n_frames: int
    clock_hz: float

    @property
    def dt(self) -> float:
        return 1.0 / self.clock_hz


def as_frame_array(v, n: int, dtype=np.float32) -> np.ndarray:
    """Broadcast a scalar or array expression result to a full-length frame array."""
    a = np.asarray(v)
    if a.dtype == np.bool_:
        a = a.astype(np.float32)
    if a.ndim == 0:
        return np.full(n, a, dtype=dtype)
    return a.astype(dtype, copy=False)


def as_scalar(v) -> float:
    a = np.asarray(v, dtype=np.float64)
    if a.ndim:
        raise ValueError("expected a scalar but the expression produced an array")
    return float(a)


def apply_clip(x, clip):
    if clip is None:
        return x
    lo, hi = clip
    if isinstance(x, np.ndarray):
        return np.clip(x, lo, hi, out=x) if x.dtype.kind == "f" else x
    if lo is not None and x < lo:
        x = float(lo)
    if hi is not None and x > hi:
        x = float(hi)
    return x


NodeRunner = Callable[..., object]
