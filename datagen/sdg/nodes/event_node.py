"""``event``: irregular events with value fields.

Event frames are a per-frame Bernoulli with ``p = clip(rate_per_min/60*dt, 0, 1)``, then ``min_gap_s`` is enforced
in one pass. Fields are evaluated in order; frame-scope values are sampled at each event's frame; where ``when`` is
false the field is NaN.
"""

from __future__ import annotations

import numpy as np

from ..noise import EventTable
from .base import as_frame_array


def run(node, env, rng, ctx):
    n = ctx.n_frames
    rate = as_frame_array(node.rate(env), n, np.float64)
    p = np.clip(rate / 60.0 * ctx.dt, 0.0, 1.0)
    frames = np.flatnonzero(rng.random(n) < p)
    gap = int(round(node.min_gap_s * ctx.clock_hz))
    if gap > 0 and len(frames) > 1:
        keep = np.empty(len(frames), dtype=bool)
        last = -(10**12)
        for i, f in enumerate(frames.tolist()):
            keep[i] = f - last >= gap
            if keep[i]:
                last = f
        frames = frames[keep]
    m = len(frames)
    # environment sampled at event frames
    ev_env = {}
    for k, v in env.items():
        if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == n:
            ev_env[k] = v[frames]
        else:
            ev_env[k] = v
    fields = {}
    for f in node.fields:
        if f.when is None:
            vals = np.asarray(f.dist.sample(rng, ev_env, m), dtype=np.float64)
        else:
            # sample only where `when` holds, so inactive rows (often NaN inputs) never reach the sampler
            # NaN (e.g. an earlier gated field that was not drawn) counts as false
            w = np.asarray(f.when(ev_env), dtype=np.float64)
            mask = np.broadcast_to(np.isfinite(w) & (w != 0), (m,))
            idx = np.flatnonzero(mask)
            sub_env = {k: (v[idx] if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == m else v)
                       for k, v in ev_env.items()}
            vals = np.full(m, np.nan)
            vals[idx] = f.dist.sample(rng, sub_env, len(idx))
        if f.clip is not None:
            vals = np.clip(vals, f.clip[0], f.clip[1])
        fields[f.name] = vals
        ev_env[f.name] = vals
    return EventTable(frames.astype(np.int64), frames / ctx.clock_hz, fields)
