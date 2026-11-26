"""Node type registry: ``type`` name -> runner ``run(node, env, rng, ctx)``."""

from . import event_node, formula_node, markov_node, random_node, smooth_node
from .base import SimContext

RUNNERS = {
    "random": random_node.run,
    "formula": formula_node.run,
    "markov": markov_node.run,
    "smooth": smooth_node.run,
    "event": event_node.run,
}

__all__ = ["RUNNERS", "SimContext"]
