"""``markov``: semi-Markov categorical process (a sequence of visits with sampled dwell times).

Every dwell-parameter and next-weight expression is evaluated ONCE as a full-length array before the loop. The
Python loop then runs over visits (hundreds to a few thousand per session), not over frames.
"""

from __future__ import annotations

import numpy as np

from .. import dists
from .base import as_frame_array


def run(node, env, rng, ctx):
    n = ctx.n_frames
    hz = ctx.clock_hz
    k = len(node.states)
    codes = np.empty(n, dtype=np.int8)
    if n == 0:
        return codes

    # initial weights at frame 0
    w0 = np.zeros(k)
    for i, e in enumerate(node.initial):
        if e is not None:
            v = np.asarray(e(env), dtype=np.float64)
            w0[i] = v.ravel()[0] if v.ndim else float(v)
    state = _pick(rng, w0)

    # dwell params as full arrays: per state, param -> array(n)
    dwell = []
    for cd in node.dwell:
        prm = {p: as_frame_array(v, n, np.float64) for p, v in cd.eval_params(env).items()}
        dwell.append((cd.dist.sample, prm))
    # next weights: per state, (target codes, matrix [n_targets, n])
    nxt = []
    for row in node.next:
        tgts = np.array([c for c, _ in row], dtype=np.int64)
        mat = np.stack([as_frame_array(e(env), n, np.float64) for _, e in row]) if row else np.zeros((0, n))
        nxt.append((tgts, mat))

    pos = 0
    while pos < n:
        sample, prm = dwell[state]
        d = sample(rng, {p: float(a[pos]) for p, a in prm.items()}, None)
        if not np.isfinite(d):
            dists.WARNINGS["markov dwell not finite (1 frame used)"] += 1
            d = 0.0
        end = min(n, pos + max(1, int(round(d * hz))))
        codes[pos:end] = state
        if end >= n:
            break
        tgts, mat = nxt[state]
        if len(tgts) == 0:  # absorbing state (validation prevents this, but stay safe)
            codes[end:] = state
            break
        state = int(tgts[_pick(rng, mat[:, end - 1])])
        pos = end
    return codes


def _pick(rng, w):
    w = np.asarray(w, dtype=np.float64)
    bad = ~np.isfinite(w) | (w < 0)
    if bad.any():
        dists.WARNINGS["markov weights clipped to >= 0"] += int(bad.sum())
        w = np.where(bad, 0.0, w)
    tot = w.sum()
    if tot <= 0:
        dists.WARNINGS["markov weights all zero (uniform used)"] += 1
        w = np.ones_like(w)
        tot = w.sum()
    c = np.cumsum(w / tot)
    return int(min(np.searchsorted(c, rng.random(), side="right"), len(w) - 1))
