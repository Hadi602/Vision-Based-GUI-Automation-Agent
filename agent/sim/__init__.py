"""Headless simulated desktop.

The simulator implements the exact same :class:`PerceptionBackend` and
:class:`ActionExecutor` interfaces the real desktop does, so the whole
orchestrator, reliability layer, and eval harness run in CI with no GPU, no
display, and no model API. It is a deterministic state machine, which is
what lets the evaluation produce a *reproducible* success number and a
*reproducible* no-verification baseline delta.
"""

from .desktop import SimDesktop
from .planner import HeuristicSimPlanner

__all__ = ["SimDesktop", "HeuristicSimPlanner"]
