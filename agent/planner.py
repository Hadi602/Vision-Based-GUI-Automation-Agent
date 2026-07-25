"""Planner: goal + history + parsed elements -> exactly one validated Action.

This is the "brain" boundary. A :class:`Planner` is handed the current
world (perception) and the story so far (history) and must return one
:class:`Action`. The default :class:`VLMPlanner` delegates the reasoning to
a :class:`VLMClient` and is responsible for three things the model cannot be
trusted to do itself:

1. building a disciplined prompt (goal, action schema, element list, history),
2. extracting JSON from whatever the model actually returned, and
3. validating that JSON into an :class:`Action`, raising on malformed output
   so the orchestrator can replan.
"""

from __future__ import annotations

import abc
import json
import re
from typing import List, Optional

from pydantic import ValidationError

from .schema import Action, PerceptionResult, StepLog
from .vlm_client import VLMClient


class PlannerError(Exception):
    """Raised when the model's output cannot be turned into a valid Action."""


class Planner(abc.ABC):
    @abc.abstractmethod
    def plan(
        self, goal: str, perception: PerceptionResult, history: List[StepLog]
    ) -> Action:
        raise NotImplementedError


SYSTEM_PROMPT = """\
You are the planning module of a desktop GUI automation agent.
You see a list of on-screen ELEMENTS, each with a numeric id, and you must
choose EXACTLY ONE next action to advance toward the user's GOAL.

Rules:
- Reference elements only by their numeric id. NEVER output pixel coordinates.
- Emit a single JSON object and nothing else. No prose, no markdown fences.
- Every action must include an "expect": a concrete, checkable postcondition
  describing what will be true on screen AFTER the action (used to verify it).
- Use action="done" when the GOAL is already satisfied.
- Use action="fail" with reason_if_fail when the GOAL is impossible here.

JSON schema:
{
  "thought": "one sentence of reasoning",
  "action": "click | type | scroll | hotkey | wait | done | fail",
  "element_id": <int, for click/type>,
  "text": "<string, for type>",
  "keys": ["ctrl","s"],            // for hotkey
  "direction": "up|down",          // for scroll
  "amount": <int>,                 // scroll clicks or wait seconds
  "expect": "what is true after this action",
  "reason_if_fail": "<string, only for fail>"
}
"""


class VLMPlanner(Planner):
    def __init__(self, client: VLMClient, use_image: bool = True) -> None:
        self.client = client
        self.use_image = use_image

    def build_user_prompt(
        self, goal: str, perception: PerceptionResult, history: List[StepLog]
    ) -> str:
        lines = [f"GOAL: {goal}", ""]
        if perception.context.get("window_title"):
            lines.append(f"ACTIVE WINDOW: {perception.context['window_title']}")
        lines.append("ELEMENTS:")
        lines.append(perception.elements_block())
        lines.append("")
        lines.append("HISTORY (most recent last):")
        if not history:
            lines.append("(none yet)")
        else:
            for h in history[-6:]:
                verdict = "" if h.verify_ok is None else (" -> ok" if h.verify_ok else " -> FAILED")
                act = h.action.get("action", "?")
                lines.append(f"  step {h.step_index}: {act} (expect: {h.expect}){verdict}")
        lines.append("")
        lines.append("Return the next single action as JSON.")
        return "\n".join(lines)

    def plan(
        self, goal: str, perception: PerceptionResult, history: List[StepLog]
    ) -> Action:
        user = self.build_user_prompt(goal, perception, history)
        image = perception.annotated_path if self.use_image else None
        raw = self.client.complete(SYSTEM_PROMPT, user, image_path=image)
        return parse_action(raw)


# --------------------------------------------------------------------------- #
# parsing -- deliberately forgiving about wrappers, strict about content
# --------------------------------------------------------------------------- #
def extract_json(raw: str) -> str:
    """Pull the first balanced JSON object out of a model response.

    Handles ```json fences and leading/trailing prose, then finds the first
    brace-balanced object so a single stray sentence does not break parsing.
    """
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()

    start = text.find("{")
    if start == -1:
        raise PlannerError(f"no JSON object found in model output: {raw!r}")
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    raise PlannerError(f"unbalanced JSON braces in model output: {raw!r}")


def parse_action(raw: str) -> Action:
    try:
        payload = json.loads(extract_json(raw))
    except json.JSONDecodeError as exc:
        raise PlannerError(f"invalid JSON from model: {exc}: {raw!r}") from exc
    try:
        return Action(**payload)
    except ValidationError as exc:
        raise PlannerError(f"action failed schema validation: {exc}") from exc


class ScriptedPlanner(Planner):
    """Test/demo planner that replays a fixed list of Actions in order.

    Useful for exercising the orchestrator deterministically without any
    model. When the list is exhausted it emits a ``done`` action.
    """

    def __init__(self, actions: List[Action]) -> None:
        self._actions = list(actions)
        self.calls = 0

    def plan(
        self, goal: str, perception: PerceptionResult, history: List[StepLog]
    ) -> Action:
        self.calls += 1
        if self._actions:
            return self._actions.pop(0)
        return Action(action="done", thought="script exhausted", expect="")
