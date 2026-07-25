"""Typed data contracts shared across the whole agent.

Everything that crosses a module boundary is a pydantic model so that
malformed data (especially the planner's JSON output) is rejected loudly
at the edge instead of blowing up three steps later. Read this file first:
it is the vocabulary the rest of the codebase speaks.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, List, Optional, Tuple

from pydantic import BaseModel, Field, model_validator


# --------------------------------------------------------------------------- #
# Perception
# --------------------------------------------------------------------------- #
class Element(BaseModel):
    """One interactable (or informative) thing on screen.

    Produced by a perception backend. The planner only ever references an
    element by ``id`` -- it never emits raw pixel coordinates. The
    orchestrator is the single place that maps ``id -> bbox -> center``.
    """

    id: int = Field(..., description="Stable index within a single parse.")
    bbox: Tuple[int, int, int, int] = Field(
        ..., description="(x1, y1, x2, y2) in absolute screen pixels."
    )
    type: str = Field("unknown", description="button | text | icon | field | ...")
    interactable: bool = Field(True, description="Whether it accepts clicks/typing.")
    caption: str = Field("", description="Short natural-language label.")

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def short(self) -> str:
        """One-line rendering used inside the planner prompt."""
        tag = "" if self.interactable else " (read-only)"
        return f"[{self.id}] {self.type}: {self.caption!r}{tag}"


class PerceptionResult(BaseModel):
    """A parsed screen: the element set plus paths to saved screenshots."""

    elements: List[Element] = Field(default_factory=list)
    screenshot_path: Optional[str] = None
    annotated_path: Optional[str] = None
    # Free-form backend hints (e.g. active window title) the verifier may use.
    context: dict = Field(default_factory=dict)

    def by_id(self, element_id: int) -> Optional[Element]:
        for el in self.elements:
            if el.id == element_id:
                return el
        return None

    def elements_block(self) -> str:
        if not self.elements:
            return "(no elements detected)"
        return "\n".join(el.short() for el in self.elements)


# --------------------------------------------------------------------------- #
# Action
# --------------------------------------------------------------------------- #
class ActionType(str, Enum):
    CLICK = "click"
    TYPE = "type"
    SCROLL = "scroll"
    HOTKEY = "hotkey"
    WAIT = "wait"
    DONE = "done"
    FAIL = "fail"


class Action(BaseModel):
    """The strict contract the planner must emit -- exactly one action.

    Field-level validation here is a load-bearing part of the reliability
    story: an action that does not carry the arguments its type needs is
    rejected, which triggers a replan rather than a wild misclick.
    """

    thought: str = Field("", description="Why this action, in one sentence.")
    action: ActionType
    element_id: Optional[int] = Field(None, description="Reference into the parsed set.")
    text: Optional[str] = Field(None, description="Text to type (action=type).")
    keys: Optional[List[str]] = Field(None, description="Hotkey combo (action=hotkey).")
    direction: Optional[str] = Field(None, description="up|down (action=scroll).")
    amount: Optional[int] = Field(None, description="Scroll clicks / wait seconds.")
    expect: str = Field(
        "",
        description="Postcondition the verifier checks after the action runs.",
    )
    reason_if_fail: Optional[str] = Field(None, description="Only for action=fail.")

    @model_validator(mode="after")
    def _check_required_args(self) -> "Action":
        a = self.action
        if a == ActionType.CLICK and self.element_id is None:
            raise ValueError("click requires element_id")
        if a == ActionType.TYPE:
            if self.element_id is None:
                raise ValueError("type requires element_id")
            if self.text is None:
                raise ValueError("type requires text")
        if a == ActionType.HOTKEY and not self.keys:
            raise ValueError("hotkey requires a non-empty keys list")
        if a == ActionType.SCROLL and self.direction not in ("up", "down"):
            raise ValueError("scroll requires direction in {up, down}")
        if a == ActionType.FAIL and not self.reason_if_fail:
            raise ValueError("fail requires reason_if_fail")
        return self

    def is_terminal(self) -> bool:
        return self.action in (ActionType.DONE, ActionType.FAIL)


# --------------------------------------------------------------------------- #
# Verification + logging
# --------------------------------------------------------------------------- #
class VerifyResult(BaseModel):
    ok: bool
    detail: str = ""


class StepLog(BaseModel):
    """One fully-described step, appended to the run's JSONL log."""

    timestamp: float = Field(default_factory=time.time)
    goal: str
    step_index: int
    attempt: int = 0
    elements_count: int = 0
    thought: str = ""
    action: dict = Field(default_factory=dict)
    expect: str = ""
    verify_ok: Optional[bool] = None
    verify_detail: str = ""
    screenshot_path: Optional[str] = None
    latency_ms: int = 0
    error: Optional[str] = None


class RunStatus(str, Enum):
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    STOPPED = "stopped"
    TIMEOUT = "timeout"


class RunResult(BaseModel):
    run_id: str
    goal: str
    app: str = ""
    status: RunStatus = RunStatus.RUNNING
    steps: List[StepLog] = Field(default_factory=list)
    started_at: float = Field(default_factory=time.time)
    finished_at: Optional[float] = None
    dry_run: bool = False
    verify_enabled: bool = True
    detail: str = ""

    def duration_s(self) -> float:
        end = self.finished_at or time.time()
        return round(end - self.started_at, 3)


def as_jsonable(model: BaseModel) -> Any:
    """Uniform dict conversion regardless of pydantic minor version."""
    if hasattr(model, "model_dump"):
        return model.model_dump(mode="json")
    return model.dict()  # pragma: no cover - pydantic v1 fallback
