"""Perception: turn the current screen into a set of :class:`Element`.

The orchestrator only ever talks to the :class:`PerceptionBackend`
interface, so the real OmniParser-backed implementation and the simulated
desktop are interchangeable. Screen capture lives here too because it is
the natural front half of "look at the screen".
"""

from __future__ import annotations

import abc
from typing import Optional

from .schema import PerceptionResult


class PerceptionBackend(abc.ABC):
    """Anything that can answer 'what is on the screen right now?'."""

    @abc.abstractmethod
    def perceive(self, save_prefix: Optional[str] = None) -> PerceptionResult:
        """Capture + parse the current screen.

        ``save_prefix`` is a path stem the backend may use to persist the
        raw and annotated screenshots (``<prefix>.png`` / ``<prefix>_annotated.png``).
        """
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - optional cleanup hook
        pass


class OmniParserPerception(PerceptionBackend):
    """Real perception: screen capture -> OmniParser V2 -> elements.

    OmniParser V2 (Microsoft) runs a YOLOv8 icon detector plus a Florence-2
    captioner locally on a GPU; there is no LLM in the parse loop. Note the
    YOLO icon-detection weights are AGPL -- see the README before you ship.

    Heavy dependencies (torch, the OmniParser package, mss/pyautogui for
    capture) are imported lazily so that importing this module -- and running
    the whole test suite against the simulated backend -- needs none of them.
    """

    def __init__(
        self,
        weights_dir: str = "weights",
        box_threshold: float = 0.05,
        device: str = "cuda",
    ) -> None:
        self.weights_dir = weights_dir
        self.box_threshold = box_threshold
        self.device = device
        self._parser = None  # lazily constructed

    def _capture(self, path: str) -> str:
        """Grab the full screen to ``path`` and return it. Uses mss."""
        import mss  # type: ignore
        import mss.tools  # type: ignore

        with mss.mss() as sct:
            shot = sct.grab(sct.monitors[0])
            mss.tools.to_png(shot.rgb, shot.size, output=path)
        return path

    def _ensure_parser(self):
        if self._parser is None:
            # Imported here so the module is importable without OmniParser.
            from omniparser import Omniparser  # type: ignore

            self._parser = Omniparser(
                {
                    "som_model_path": f"{self.weights_dir}/icon_detect/model.pt",
                    "caption_model_path": f"{self.weights_dir}/icon_caption_florence",
                    "BOX_TRESHOLD": self.box_threshold,
                    "device": self.device,
                }
            )
        return self._parser

    def perceive(self, save_prefix: Optional[str] = None) -> PerceptionResult:
        import os

        prefix = save_prefix or os.path.join("runs", "_scratch", "frame")
        os.makedirs(os.path.dirname(prefix), exist_ok=True)
        raw_path = f"{prefix}.png"
        self._capture(raw_path)

        parser = self._ensure_parser()
        annotated_b64, parsed = parser.parse(raw_path)

        annotated_path = f"{prefix}_annotated.png"
        _write_b64_png(annotated_b64, annotated_path)

        elements = _omniparser_to_elements(parsed)
        return PerceptionResult(
            elements=elements,
            screenshot_path=raw_path,
            annotated_path=annotated_path,
            context={"window_title": _active_window_title()},
        )


# --------------------------------------------------------------------------- #
# helpers (kept out of the class so they are unit-testable in isolation)
# --------------------------------------------------------------------------- #
def _omniparser_to_elements(parsed) -> list:
    """Normalise OmniParser's per-element dicts into our :class:`Element`."""
    from .schema import Element

    elements = []
    for i, item in enumerate(parsed):
        bbox = item.get("bbox") or item.get("box")
        # OmniParser can return normalised (0..1) xywh or xyxy; try to be robust.
        x1, y1, x2, y2 = _normalise_bbox(bbox, item)
        elements.append(
            Element(
                id=i,
                bbox=(int(x1), int(y1), int(x2), int(y2)),
                type=item.get("type", "icon"),
                interactable=bool(item.get("interactivity", item.get("interactable", True))),
                caption=str(item.get("content", item.get("caption", ""))).strip(),
            )
        )
    return elements


def _normalise_bbox(bbox, item):
    x1, y1, x2, y2 = bbox
    if max(x1, y1, x2, y2) <= 1.0:  # normalised coords -> scale by screen size
        w = item.get("_screen_w", 1920)
        h = item.get("_screen_h", 1080)
        x1, x2 = x1 * w, x2 * w
        y1, y2 = y1 * h, y2 * h
    return x1, y1, x2, y2


def _write_b64_png(b64: str, path: str) -> None:
    import base64

    with open(path, "wb") as fh:
        fh.write(base64.b64decode(b64))


def _active_window_title() -> str:  # pragma: no cover - platform dependent
    try:
        import pygetwindow  # type: ignore

        win = pygetwindow.getActiveWindow()
        return win.title if win else ""
    except Exception:
        return ""
