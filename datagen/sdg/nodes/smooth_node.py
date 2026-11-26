"""``smooth``: AR(1) / Ornstein-Uhlenbeck signal tracking a time-varying mean.

With ``a = exp(-dt/tau)``: ``x[0] ~ N(mean[0], sd)`` and
``x[i] = a*x[i-1] + (1-a)*mean[i] + sd*sqrt(1-a^2)*z[i]``, computed with :func:`scipy.signal.lfilter`.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .. import dists
from .base import apply_clip, as_frame_array, as_scalar


def run(node, env, rng, ctx):
    n = ctx.n_frames
    mean = as_frame_array(node.mean(env), n, np.float64)
    tau = as_scalar(node.reversion(env))
    sd = as_scalar(node.sd(env))
    if not np.isfinite(tau) or tau <= 0:
        dists.WARNINGS["smooth.reversion_s invalid (set to 1e-6 s)"] += 1
        tau = 1e-6
    if not np.isfinite(sd) or sd < 0:
        dists.WARNINGS["smooth.sd invalid (set to 0)"] += 1
        sd = 0.0
    a = float(np.exp(-ctx.dt / tau))
    z = rng.standard_normal(n)
    x = np.empty(n, dtype=np.float64)
    if n == 0:
        return x.astype(np.float32)
    x[0] = mean[0] + sd * z[0]
    if n > 1:
        u = (1 - a) * mean[1:] + sd * np.sqrt(1 - a * a) * z[1:]
        x[1:], _ = lfilter([1.0], [1.0, -a], u, zi=[a * x[0]])
    return apply_clip(x.astype(np.float32), node.clip)
