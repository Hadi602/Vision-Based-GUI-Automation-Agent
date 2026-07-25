"""Actor: execute one validated :class:`Action` against the machine.

The orchestrator hands the actor an :class:`Action` plus the current
:class:`PerceptionResult` (so ``element_id`` can be resolved to a screen
point). Safety guards live here, not in the loop: FAILSAFE, dry-run, and
the destructive-action confirmation gate.
"""

from __future__ import annotations

import abc
from typing import Callable, Optional

from .config import DESTRUCTIVE_KEYWORDS, AgentConfig
from .schema import Action, ActionType, PerceptionResult


class ExecutionResult:
    def __init__(self, ok: bool, detail: str = "", skipped: bool = False) -> None:
        self.ok = ok
        self.detail = detail
        self.skipped = skipped  # True when dry-run or a declined confirmation


# Confirmation callback: given a human-readable description of a destructive
# action, return True to allow it. Default denies (safe by default).
ConfirmFn = Callable[[str], bool]


class ActionExecutor(abc.ABC):
    """Interface implemented by the real desktop and the simulator alike."""

    @abc.abstractmethod
    def execute(self, action: Action, perception: PerceptionResult) -> ExecutionResult:
        raise NotImplementedError


def _is_destructive(action: Action) -> bool:
    haystack = " ".join(
        filter(None, [action.expect.lower(), (action.text or "").lower(), action.thought.lower()])
    )
    if any(k in haystack for k in DESTRUCTIVE_KEYWORDS):
        return True
    if action.action == ActionType.HOTKEY and action.keys:
        combo = "+".join(k.lower() for k in action.keys)
        if combo in ("ctrl+d", "shift+delete", "cmd+delete"):
            return True
    return False


class GuardedExecutor(ActionExecutor):
    """Wraps a raw executor with dry-run and destructive-action gating.

    This keeps every concrete executor (pyautogui, sim) free of safety
    policy -- they just do the mechanical thing, and the guard decides
    whether they are allowed to.
    """

    def __init__(
        self,
        inner: "ActionExecutor",
        config: AgentConfig,
        confirm: Optional[ConfirmFn] = None,
    ) -> None:
        self.inner = inner
        self.config = config
        self.confirm = confirm or (lambda _desc: False)

    def execute(self, action: Action, perception: PerceptionResult) -> ExecutionResult:
        if action.action in (ActionType.DONE, ActionType.FAIL):
            return ExecutionResult(ok=True, detail=f"terminal:{action.action.value}")

        if self.config.confirm_destructive and _is_destructive(action):
            desc = f"{action.action.value} — {action.expect or action.thought}"
            if not self.confirm(desc):
                return ExecutionResult(
                    ok=False, detail=f"destructive action denied: {desc}", skipped=True
                )

        if self.config.dry_run:
            return ExecutionResult(
                ok=True, detail=f"dry_run: {action.action.value}", skipped=True
            )

        return self.inner.execute(action, perception)


class PyAutoGuiActor(ActionExecutor):
    """Real actions via pyautogui. ``pyautogui`` is imported lazily so the
    module loads on a headless box; ``FAILSAFE`` is forced on at import.
    """

    def __init__(self, action_pause: float = 0.1) -> None:
        self._pg = None
        self.action_pause = action_pause

    def _pyautogui(self):
        if self._pg is None:
            import pyautogui  # type: ignore

            pyautogui.FAILSAFE = True  # slam mouse to a corner to abort
            pyautogui.PAUSE = self.action_pause
            self._pg = pyautogui
        return self._pg

    def execute(self, action: Action, perception: PerceptionResult) -> ExecutionResult:
        pg = self._pyautogui()
        a = action.action

        if a in (ActionType.CLICK, ActionType.TYPE):
            el = perception.by_id(action.element_id) if action.element_id is not None else None
            if el is None:
                return ExecutionResult(ok=False, detail=f"unknown element_id={action.element_id}")
            x, y = el.center
            pg.click(x, y)
            if a == ActionType.TYPE:
                pg.typewrite(action.text or "", interval=0.02)
            return ExecutionResult(ok=True, detail=f"{a.value}@({x},{y})")

        if a == ActionType.HOTKEY:
            pg.hotkey(*(action.keys or []))
            return ExecutionResult(ok=True, detail=f"hotkey:{'+'.join(action.keys or [])}")

        if a == ActionType.SCROLL:
            clicks = (action.amount or 3) * (1 if action.direction == "up" else -1)
            pg.scroll(clicks * 100)
            return ExecutionResult(ok=True, detail=f"scroll:{action.direction}")

        if a == ActionType.WAIT:
            import time

            time.sleep(min(action.amount or 1, 10))
            return ExecutionResult(ok=True, detail="wait")

        return ExecutionResult(ok=False, detail=f"unhandled action {a}")
