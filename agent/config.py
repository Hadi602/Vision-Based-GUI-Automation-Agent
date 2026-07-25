"""Runtime configuration for a single run of the orchestrator.

Kept as one typed object so every knob that governs reliability
(max_steps, timeouts, retries, dry_run, the destructive-action gate) lives
in one obvious place and can be logged with the run.
"""

from __future__ import annotations

import os
from pydantic import BaseModel, Field


# Actions that change the world in a hard-to-undo way. When
# ``confirm_destructive`` is on, the actor refuses these unless a
# confirmation callback approves them.
DESTRUCTIVE_KEYWORDS = ("delete", "remove", "overwrite", "send", "discard", "format")


class AgentConfig(BaseModel):
    # ---- loop bounds -------------------------------------------------------
    max_steps: int = Field(15, description="Hard cap on planner iterations.")
    max_duration_s: float = Field(180.0, description="Wall-clock budget per task.")
    step_timeout_s: float = Field(30.0, description="Budget for one perceive/plan/act/verify step.")
    max_replans: int = Field(2, description="Retries after a verify failure (R).")

    # ---- reliability toggles ----------------------------------------------
    verify_enabled: bool = Field(True, description="Turn the verifier on/off (baseline uses off).")
    dry_run: bool = Field(False, description="Log intended actions without executing them.")
    confirm_destructive: bool = Field(True, description="Gate delete/overwrite/send actions.")

    # ---- perception --------------------------------------------------------
    action_settle_s: float = Field(
        0.6, description="Pause after an action before re-perceiving (UI settle time)."
    )

    # ---- storage -----------------------------------------------------------
    runs_dir: str = Field(
        default_factory=lambda: os.environ.get("AGENT_RUNS_DIR", "runs"),
        description="Directory for JSONL logs and screenshots.",
    )

    def baseline(self) -> "AgentConfig":
        """Return a copy configured as the no-verification baseline."""
        data = self.model_dump()
        data.update(verify_enabled=False, max_replans=0)
        return AgentConfig(**data)
