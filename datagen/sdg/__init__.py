"""sdg: rules-based synthetic time-series generator.

Building blocks (hidden nodes) -> connections (expressions) -> channels (observed nodes) -> noise -> features ->
label. Everything domain-specific lives in a YAML scenario; the engine knows nothing about the domain.
"""

from .runner import bench, simulate, simulate_session
from .session import SessionResult
from .spec import Scenario, ScenarioError

__version__ = "0.1.0"
__all__ = ["Scenario", "ScenarioError", "SessionResult", "bench", "simulate", "simulate_session"]
