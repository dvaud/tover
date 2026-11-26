"""``random``: draw from a distribution once per unit of the node's scope."""

from __future__ import annotations

import numpy as np

from .base import apply_clip, as_frame_array


def run(node, env, rng, ctx):
    if node.scope == "frame":
        v = node.dist.sample(rng, env, ctx.n_frames)
        if node.categorical:
            return np.asarray(v, dtype=np.int8)
        return apply_clip(as_frame_array(v, ctx.n_frames), node.clip)
    v = node.dist.sample(rng, env, None)
    if node.categorical:
        return int(v)
    return apply_clip(float(v), node.clip)
