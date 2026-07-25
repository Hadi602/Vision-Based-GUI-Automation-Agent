"""A state-driven planner for the simulated desktop, with injected errors.

Why a bespoke planner instead of the VLM one? Because the whole point of
the eval is to *quantify the reliability layer* deterministically. This
planner:

  * reads the world only through perception (element captions + window
    title), exactly like the VLM planner, and re-derives the next step from
    the current state every call -- so it is naturally robust to replans;
  * deliberately injects reproducible mistakes (a premature ``done``, or a
    wrong navigation click) at a configurable rate.

That injection is what makes verification measurable: with the verifier on,
a bad action fails its postcondition and is retried; with it off (baseline),
a premature ``done`` silently ends the run and a wrong click wastes the step
budget. Same planner, same seed -> reproducible success and baseline numbers.
"""

from __future__ import annotations

import random
import re
from typing import List, Optional

from ..planner import Planner
from ..schema import Action, PerceptionResult, StepLog


class Intents:
    def __init__(self, goal: str) -> None:
        g = goal.lower()
        # Text to type into the editor: the first quoted phrase.
        m = re.search(r"['\"]([^'\"]+)['\"]", goal)
        self.text: Optional[str] = m.group(1) if m and ("type" in g or "write" in g or "enter" in g) else None
        # Filename to save as: a token with an extension, or after "as".
        fm = re.search(r"\b([A-Za-z0-9_\-]+\.[A-Za-z0-9]{1,5})\b", goal)
        self.filename: Optional[str] = fm.group(1) if fm else None
        # Dark mode intent.
        self.dark: Optional[bool] = None
        if "dark mode" in g:
            self.dark = not any(w in g for w in ("off", "disable", "turn off"))


class HeuristicSimPlanner(Planner):
    def __init__(self, error_rate: float = 0.35, seed: int = 0) -> None:
        self.error_rate = error_rate
        self.rng = random.Random(seed)

    # -------------------------------------------------- perception helpers
    @staticmethod
    def _title(p: PerceptionResult) -> str:
        return str(p.context.get("window_title", ""))

    @staticmethod
    def _find(p: PerceptionResult, needle: str) -> Optional[int]:
        for el in p.elements:
            if needle.lower() in el.caption.lower():
                return el.id
        return None

    @staticmethod
    def _caption_of(p: PerceptionResult, needle: str) -> str:
        for el in p.elements:
            if needle.lower() in el.caption.lower():
                return el.caption
        return ""

    # ---------------------------------------------------- satisfaction tests
    def _text_done(self, p: PerceptionResult, text: str, history: List[StepLog]) -> bool:
        # Observable now (we're on the editor screen)...
        body = self._caption_of(p, "Document body:")
        if body and text.lower() in body.lower():
            return True
        # ...or confirmed earlier in history. Sub-goals that scroll off screen
        # (the editor body is hidden inside the Save dialog) must be remembered,
        # exactly as a real agent would use its action history, otherwise the
        # planner regresses and re-does completed work forever.
        for step in history:
            act = step.action
            if (
                act.get("action") == "type"
                and text.lower() in (act.get("text") or "").lower()
                and step.verify_ok
            ):
                return True
        return False

    def _saved(self, p: PerceptionResult, filename: str) -> bool:
        return filename.lower() in self._caption_of(p, "File:").lower()

    def _dark_on(self, p: PerceptionResult) -> bool:
        return "dark mode: on" in self._caption_of(p, "Dark Mode:").lower()

    # ------------------------------------------------------- navigation
    def _go_editor(self, p: PerceptionResult) -> Action:
        title = self._title(p)
        if title == "Text Editor":
            return Action(action="wait", amount=0, thought="already in editor", expect="")
        if title == "Save As dialog":
            cid = self._find(p, "Cancel")
            return Action(action="click", element_id=cid, thought="leave dialog",
                          expect="'Text Editor' window is shown")
        if title == "Desktop":
            eid = self._find(p, "Text Editor app")
            return Action(action="click", element_id=eid, thought="open editor",
                          expect="'Text Editor' window is shown")
        home = self._find(p, "Home")
        return Action(action="click", element_id=home, thought="go home to reach editor",
                      expect="'Desktop' is shown")

    def _go_settings(self, p: PerceptionResult) -> Action:
        title = self._title(p)
        if title == "Settings":
            return Action(action="wait", amount=0, thought="already in settings", expect="")
        if title == "Desktop":
            sid = self._find(p, "Settings app")
            return Action(action="click", element_id=sid, thought="open settings",
                          expect="'Dark Mode' toggle is shown")
        home = self._find(p, "Home") or self._find(p, "Cancel")
        return Action(action="click", element_id=home, thought="go home to reach settings",
                      expect="'Desktop' is shown")

    # ---------------------------------------------------------- correct step
    def _next_correct(self, goal: str, p: PerceptionResult, history: List[StepLog]) -> Action:
        intents = Intents(goal)
        title = self._title(p)

        # 1) editor text
        if intents.text and not self._text_done(p, intents.text, history):
            if title != "Text Editor":
                return self._go_editor(p)
            body_id = self._find(p, "Document body:")
            return Action(
                action="type", element_id=body_id, text=intents.text,
                thought="type the requested text into the document",
                expect=f"document body contains '{intents.text}'",
            )

        # 2) save-as
        if intents.filename and not self._saved(p, intents.filename):
            if title == "Text Editor":
                sid = self._find(p, "Save")
                return Action(action="click", element_id=sid, thought="open save dialog",
                              expect="'Save As dialog' is shown")
            if title == "Save As dialog":
                current = self._caption_of(p, "File name:")
                if intents.filename.lower() not in current.lower():
                    fid = self._find(p, "File name:")
                    return Action(action="type", element_id=fid, text=intents.filename,
                                  thought="enter the file name",
                                  expect=f"'File name: {intents.filename}' is shown")
                cid = self._find(p, "Save file")
                return Action(action="click", element_id=cid, thought="confirm save",
                              expect=f"'File: {intents.filename}' is shown")
            return self._go_editor(p)

        # 3) dark mode
        if intents.dark and not self._dark_on(p):
            if title != "Settings":
                return self._go_settings(p)
            tid = self._find(p, "Dark Mode:")
            return Action(action="click", element_id=tid, thought="toggle dark mode on",
                          expect="'Dark Mode: On' is shown")

        # everything observable is satisfied -> declare done with a checkable
        # postcondition anchored to whatever the final screen actually shows.
        return Action(action="done", thought="goal appears satisfied",
                      expect=self._done_expect(intents, p))

    def _done_expect(self, intents: Intents, p: PerceptionResult) -> str:
        if intents.filename:
            return f"'File: {intents.filename}' is shown"
        if intents.text:
            return f"document body contains '{intents.text}'"
        if intents.dark:
            return "'Dark Mode: On' is shown"
        return "task complete"

    # ------------------------------------------------------ error injection
    def _wrong_action(self, correct: Action, p: PerceptionResult, final_expect: str) -> Action:
        """Return a plausible-but-wrong action whose postcondition is false."""
        if self.rng.random() < 0.5:
            # Premature done: claim the *final goal* postcondition, which is
            # not yet observable -> the verifier must reject it. (A wrong
            # intermediate expect could coincidentally match the screen.)
            return Action(action="done", thought="looks finished (mistaken)",
                          expect=final_expect)
        # Wrong navigation click with an impossible postcondition.
        distractor = self._find(p, "Home") or self._find(p, "Cancel") or (p.elements[0].id if p.elements else 0)
        return Action(action="click", element_id=distractor,
                      thought="misclick",
                      expect="'operation succeeded' banner is shown")

    def plan(self, goal: str, perception: PerceptionResult, history: List[StepLog]) -> Action:
        # stash goal so premature-done expect can be computed
        perception.context["goal"] = goal
        correct = self._next_correct(goal, perception, history)
        # Never corrupt a legitimate terminal 'done' or a no-op wait.
        if correct.action.value in ("done", "wait"):
            return correct
        if self.rng.random() < self.error_rate:
            final_expect = self._done_expect(Intents(goal), perception)
            return self._wrong_action(correct, perception, final_expect)
        return correct
