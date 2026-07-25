"""Structured, replayable run logs.

Every run gets its own directory under ``runs/<run_id>/`` containing:
  - ``run.json``   -- the :class:`RunResult` (rewritten as it progresses)
  - ``steps.jsonl``-- one :class:`StepLog` per line, appended live
  - ``step_*.png`` -- per-step screenshots (when perception saved any)

Writing JSONL line-by-line means a crashed run is still fully inspectable,
and the FastAPI layer can tail ``steps.jsonl`` to stream progress.
"""

from __future__ import annotations

import json
import os
from typing import Optional

from .schema import RunResult, StepLog, as_jsonable


class RunLogger:
    def __init__(self, runs_dir: str, run_id: str) -> None:
        self.run_dir = os.path.join(runs_dir, run_id)
        os.makedirs(self.run_dir, exist_ok=True)
        self.steps_path = os.path.join(self.run_dir, "steps.jsonl")
        self.run_path = os.path.join(self.run_dir, "run.json")

    def frame_prefix(self, step_index: int, attempt: int = 0) -> str:
        return os.path.join(self.run_dir, f"step_{step_index:02d}_{attempt}")

    def append_step(self, step: StepLog) -> None:
        with open(self.steps_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(as_jsonable(step)) + "\n")

    def write_run(self, run: RunResult) -> None:
        # Atomic-ish rewrite so a reader never sees a half-written file.
        tmp = self.run_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(as_jsonable(run), fh, indent=2)
        os.replace(tmp, self.run_path)


def load_run(runs_dir: str, run_id: str) -> Optional[RunResult]:
    path = os.path.join(runs_dir, run_id, "run.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return RunResult(**json.load(fh))


def list_runs(runs_dir: str) -> list:
    if not os.path.isdir(runs_dir):
        return []
    out = []
    for run_id in sorted(os.listdir(runs_dir)):
        run = load_run(runs_dir, run_id)
        if run is not None:
            out.append(run)
    out.sort(key=lambda r: r.started_at, reverse=True)
    return out
