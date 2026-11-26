"""``formula``: a deterministic expression of its parents."""

from __future__ import annotations

from .base import apply_clip, as_frame_array, as_scalar


def run(node, env, rng, ctx):
    v = node.expr(env)
    if node.scope == "frame":
        return apply_clip(as_frame_array(v, ctx.n_frames), node.clip)
    return apply_clip(as_scalar(v), node.clip)
