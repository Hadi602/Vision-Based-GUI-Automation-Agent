"""Verifier: did the action actually do what it claimed?

After the actor runs, the orchestrator re-perceives and asks the verifier
whether the action's ``expect`` postcondition now holds. This is the single
most important reliability lever in the project: without it the agent
barrels ahead on a misclick; with it a failed expectation triggers a replan.

The default verifier is intentionally simple and model-free: it checks the
``expect`` string against the freshly parsed screen using cheap heuristics
(element appeared/disappeared, caption/text present, window title changed).
A stronger LLM-judge verifier can be dropped in behind the same interface.
"""

from __future__ import annotations

import abc
from typing import List, Optional

from .schema import Action, ActionType, Element, PerceptionResult, VerifyResult


class Verifier(abc.ABC):
    @abc.abstractmethod
    def verify(
        self,
        action: Action,
        before: PerceptionResult,
        after: PerceptionResult,
    ) -> VerifyResult:
        raise NotImplementedError


def _captions(p: PerceptionResult) -> List[str]:
    return [e.caption.lower() for e in p.elements if e.caption]


def _significant_tokens(expect: str) -> List[str]:
    """Content words in the postcondition, quoted phrases kept whole."""
    import re

    quoted = re.findall(r"['\"]([^'\"]+)['\"]", expect)
    if quoted:
        return [q.lower() for q in quoted]
    stop = {
        "the", "a", "an", "is", "are", "was", "should", "be", "will", "now",
        "to", "of", "in", "on", "and", "with", "that", "this", "it", "has",
        "shows", "show", "appears", "appear", "visible", "opens", "open",
        "displayed", "field", "menu", "button", "window", "screen",
    }
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9_./\\-]+", expect.lower())
    return [w for w in words if w not in stop and len(w) > 2]


class HeuristicVerifier(Verifier):
    """Model-free postcondition checker built on string/element heuristics."""

    def verify(
        self,
        action: Action,
        before: PerceptionResult,
        after: PerceptionResult,
    ) -> VerifyResult:
        # FAIL is acknowledged by the orchestrator, not verified here. DONE is
        # NOT self-verifying: its postcondition is checked against the screen
        # below, so a premature 'done' is caught instead of trusted.
        if action.action == ActionType.FAIL:
            return VerifyResult(ok=True, detail="fail acknowledged")
        if action.action == ActionType.WAIT:
            return VerifyResult(ok=True, detail="wait")

        expect = (action.expect or "").strip()
        if not expect:
            # No postcondition given: fall back to "the screen changed at all".
            changed = _screen_changed(before, after)
            return VerifyResult(ok=changed, detail="screen changed" if changed else "no change")

        tokens = _significant_tokens(expect)
        after_caps = " | ".join(_captions(after))
        title = str(after.context.get("window_title", "")).lower()
        haystack = after_caps + " || " + title

        if not tokens:
            changed = _screen_changed(before, after)
            return VerifyResult(ok=changed, detail="no salient tokens; used change heuristic")

        hits = [t for t in tokens if t in haystack]
        # "disappeared"/"closed" postconditions invert the check.
        negated = any(w in expect.lower() for w in ("disappear", "closed", "gone", "no longer"))
        if negated:
            ok = len(hits) == 0
            return VerifyResult(ok=ok, detail=f"negated expect; residual hits={hits}")

        ok = len(hits) > 0
        return VerifyResult(
            ok=ok,
            detail=f"matched {hits} of {tokens}" if ok else f"none of {tokens} present",
        )


def _screen_changed(before: PerceptionResult, after: PerceptionResult) -> bool:
    b = {(e.type, e.caption) for e in before.elements}
    a = {(e.type, e.caption) for e in after.elements}
    return b != a or before.context.get("window_title") != after.context.get("window_title")


class AlwaysOkVerifier(Verifier):
    """Baseline stand-in: accepts everything (i.e. no real verification)."""

    def verify(self, action, before, after) -> VerifyResult:  # noqa: D401
        return VerifyResult(ok=True, detail="verification disabled")
