"""A tiny simulated desktop: home screen, a text editor, and a settings pane.

The important design choice is that on-screen state is *observable through
perception the way a real screen is*: the editor's current text, the save
dialog's filename field, and the dark-mode toggle's on/off state all appear
in element captions. That means the planner and the verifier see the world
only through :class:`Element`s -- never through privileged internal state --
so behaviour here transfers to the real OmniParser backend.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from ..actor import ActionExecutor, ExecutionResult
from ..perception import PerceptionBackend
from ..schema import Action, ActionType, Element, PerceptionResult


# Each rendered element carries a stable *semantic key* so actions can be
# resolved back to an intent. The planner never sees the key -- only id +
# caption -- exactly like the real backend.
class _El:
    __slots__ = ("key", "type", "caption", "interactable")

    def __init__(self, key: str, type_: str, caption: str, interactable: bool = True):
        self.key = key
        self.type = type_
        self.caption = caption
        self.interactable = interactable


class SimDesktop(PerceptionBackend, ActionExecutor):
    """Deterministic desktop model used for tests and the eval harness."""

    def __init__(self) -> None:
        self.screen = "home"
        self.editor_text = ""
        self.filename_field = ""
        self.saved_filename: Optional[str] = None
        self.dark_mode = False
        # Maps the *current* render's element id -> semantic key.
        self._id_to_key: Dict[int, str] = {}
        self.action_count = 0

    # ---------------------------------------------------------------- state
    def snapshot(self) -> dict:
        """Ground-truth state the eval harness checks against success specs."""
        return {
            "screen": self.screen,
            "editor_text": self.editor_text,
            "saved_filename": self.saved_filename,
            "dark_mode": self.dark_mode,
            "filename_field": self.filename_field,
        }

    # ----------------------------------------------------------- perception
    def _layout(self) -> List[_El]:
        if self.screen == "home":
            return [
                _El("open_editor", "icon", "Text Editor app"),
                _El("open_settings", "icon", "Settings app"),
            ]
        if self.screen == "editor":
            body = self.editor_text or "(empty document)"
            fname = self.saved_filename or "Untitled"
            return [
                # A read-only status line, like a real editor's title bar --
                # this is how "the file was saved as X" becomes observable
                # through perception rather than privileged internal state.
                _El("file_status", "text", f"File: {fname}", interactable=False),
                _El("editor_body", "field", f"Document body: {body[:60]}"),
                _El("editor_save", "button", "Save"),
                _El("go_home", "button", "Home"),
            ]
        if self.screen == "save_dialog":
            fn = self.filename_field or "(empty)"
            return [
                _El("filename_input", "field", f"File name: {fn}"),
                _El("confirm_save", "button", "Save file"),
                _El("cancel_save", "button", "Cancel"),
            ]
        if self.screen == "settings":
            state = "On" if self.dark_mode else "Off"
            return [
                _El("dark_toggle", "button", f"Dark Mode: {state}"),
                _El("go_home", "button", "Home"),
            ]
        return []

    def perceive(self, save_prefix: Optional[str] = None) -> PerceptionResult:
        layout = self._layout()
        self._id_to_key = {}
        elements: List[Element] = []
        for i, el in enumerate(layout):
            self._id_to_key[i] = el.key
            # Lay elements out on a notional 1000x700 screen in a column.
            y = 80 + i * 90
            elements.append(
                Element(
                    id=i,
                    bbox=(100, y, 900, y + 60),
                    type=el.type,
                    interactable=el.interactable,
                    caption=el.caption,
                )
            )
        return PerceptionResult(
            elements=elements,
            screenshot_path=None,
            annotated_path=None,
            context={"window_title": self._title(), "screen": self.screen},
        )

    def _title(self) -> str:
        titles = {
            "home": "Desktop",
            "editor": "Text Editor",
            "save_dialog": "Save As dialog",
            "settings": "Settings",
        }
        return titles.get(self.screen, self.screen)

    # --------------------------------------------------------------- actions
    def execute(self, action: Action, perception: PerceptionResult) -> ExecutionResult:
        self.action_count += 1
        a = action.action

        if a == ActionType.HOTKEY:
            combo = "+".join(k.lower() for k in (action.keys or []))
            if combo in ("ctrl+s",) and self.screen == "editor":
                self.screen = "save_dialog"
                return ExecutionResult(ok=True, detail="hotkey save -> dialog")
            return ExecutionResult(ok=True, detail=f"hotkey {combo} (no-op)")

        if a == ActionType.SCROLL:
            return ExecutionResult(ok=True, detail="scroll (no-op in sim)")

        if a == ActionType.WAIT:
            return ExecutionResult(ok=True, detail="wait")

        key = self._id_to_key.get(action.element_id) if action.element_id is not None else None
        if key is None and a in (ActionType.CLICK, ActionType.TYPE):
            return ExecutionResult(ok=False, detail=f"no element with id={action.element_id}")

        if a == ActionType.CLICK:
            return self._click(key)
        if a == ActionType.TYPE:
            return self._type(key, action.text or "")

        return ExecutionResult(ok=False, detail=f"unhandled {a}")

    def _click(self, key: str) -> ExecutionResult:
        transitions = {
            "open_editor": ("editor", "opened editor"),
            "open_settings": ("settings", "opened settings"),
            "editor_save": ("save_dialog", "opened save dialog"),
            "go_home": ("home", "went home"),
            "cancel_save": ("editor", "cancelled save"),
        }
        if key in transitions:
            self.screen, detail = transitions[key]
            return ExecutionResult(ok=True, detail=detail)
        if key == "confirm_save":
            self.saved_filename = self.filename_field
            self.screen = "editor"
            return ExecutionResult(ok=True, detail=f"saved as {self.saved_filename!r}")
        if key == "dark_toggle":
            self.dark_mode = not self.dark_mode
            return ExecutionResult(ok=True, detail=f"dark_mode={self.dark_mode}")
        if key == "editor_body":
            return ExecutionResult(ok=True, detail="focused editor body")
        if key == "filename_input":
            return ExecutionResult(ok=True, detail="focused filename input")
        return ExecutionResult(ok=False, detail=f"clicking {key} does nothing")

    def _type(self, key: str, text: str) -> ExecutionResult:
        if key == "editor_body":
            self.editor_text += text
            return ExecutionResult(ok=True, detail=f"typed into editor: {text!r}")
        if key == "filename_input":
            self.filename_field += text
            return ExecutionResult(ok=True, detail=f"typed filename: {text!r}")
        return ExecutionResult(ok=False, detail=f"cannot type into {key}")


def check_success(snapshot: dict, spec: dict) -> Tuple[bool, str]:
    """Evaluate a declarative success spec against a sim snapshot.

    Supported keys: ``dark_mode_is``, ``saved_filename_equals``,
    ``editor_text_contains``, ``editor_text_equals``, ``screen_is``.
    """
    for rule, expected in spec.items():
        if rule == "dark_mode_is":
            if snapshot["dark_mode"] != expected:
                return False, f"dark_mode={snapshot['dark_mode']} != {expected}"
        elif rule == "saved_filename_equals":
            if snapshot["saved_filename"] != expected:
                return False, f"saved_filename={snapshot['saved_filename']!r} != {expected!r}"
        elif rule == "editor_text_contains":
            if expected.lower() not in (snapshot["editor_text"] or "").lower():
                return False, f"{expected!r} not in editor_text {snapshot['editor_text']!r}"
        elif rule == "editor_text_equals":
            if (snapshot["editor_text"] or "") != expected:
                return False, f"editor_text {snapshot['editor_text']!r} != {expected!r}"
        elif rule == "screen_is":
            if snapshot["screen"] != expected:
                return False, f"screen={snapshot['screen']} != {expected}"
        else:
            return False, f"unknown success rule: {rule}"
    return True, "all checks passed"
