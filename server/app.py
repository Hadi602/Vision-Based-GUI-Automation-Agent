"""The human-in-the-loop control panel.

A vision agent that clicks around your desktop needs a supervisor: a way to
watch what it is about to do, stop it instantly, and review what it did.
This FastAPI app is that supervisor. It runs each task in a background
thread, streams every step over Server-Sent Events, and exposes a kill
switch backed by the orchestrator's ``stop_event``.

Runnable headless out of the box: the default backend is the simulator, so
``uvicorn server.app:app`` works on this box with no GPU, display, or model
key. Point it at the real desktop with ``AGENT_BACKEND=real``.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from agent.config import AgentConfig
from agent.factory import build_real_orchestrator, build_sim_orchestrator
from agent.logging_utils import list_runs, load_run
from agent.schema import StepLog, as_jsonable

app = FastAPI(title="Vision GUI Automation Agent — Control Panel")

BACKEND = os.environ.get("AGENT_BACKEND", "sim")
RUNS_DIR = os.environ.get("AGENT_RUNS_DIR", "runs")


# --------------------------------------------------------------------------- #
# In-memory registry of live runs
# --------------------------------------------------------------------------- #
@dataclass
class LiveRun:
    run_id: str
    goal: str
    status: str = "running"
    stop_event: threading.Event = field(default_factory=threading.Event)
    queue: "queue.Queue" = field(default_factory=queue.Queue)
    thread: Optional[threading.Thread] = None
    # Pending destructive-action confirmations keyed by an opaque token.
    pending_confirm: Dict[str, dict] = field(default_factory=dict)


RUNS: Dict[str, LiveRun] = {}
_LOCK = threading.Lock()


class RunRequest(BaseModel):
    goal: str
    dry_run: bool = False
    verify: bool = True
    error_rate: float = 0.35  # sim only: how flaky the demo planner is
    seed: int = 0


def _make_config(req: RunRequest) -> AgentConfig:
    cfg = AgentConfig(
        dry_run=req.dry_run,
        verify_enabled=req.verify,
        max_replans=2 if req.verify else 0,
        runs_dir=RUNS_DIR,
        action_settle_s=0.3 if BACKEND == "sim" else 0.6,
    )
    return cfg


def _run_worker(live: LiveRun, req: RunRequest) -> None:
    def on_step(step: StepLog) -> None:
        live.queue.put(as_jsonable(step))

    cfg = _make_config(req)
    if BACKEND == "real":
        orch = build_real_orchestrator(config=cfg, on_step=on_step)
    else:
        orch = build_sim_orchestrator(
            config=cfg, error_rate=req.error_rate, seed=req.seed, on_step=on_step
        )
    try:
        result = orch.run(req.goal, run_id=live.run_id, stop_event=live.stop_event)
        live.status = result.status.value
    except Exception as exc:  # surface worker crashes to the stream
        live.status = "error"
        live.queue.put({"error": str(exc)})
    finally:
        live.queue.put({"_end": True, "status": live.status})


@app.post("/api/run")
def start_run(req: RunRequest) -> dict:
    run_id = uuid.uuid4().hex[:12]
    live = LiveRun(run_id=run_id, goal=req.goal)
    with _LOCK:
        RUNS[run_id] = live
    live.thread = threading.Thread(target=_run_worker, args=(live, req), daemon=True)
    live.thread.start()
    return {"run_id": run_id, "backend": BACKEND}


@app.post("/api/stop/{run_id}")
def stop_run(run_id: str) -> dict:
    live = RUNS.get(run_id)
    if not live:
        raise HTTPException(404, "unknown run")
    live.stop_event.set()
    return {"run_id": run_id, "stopping": True}


@app.get("/api/runs")
def get_runs() -> dict:
    live = [
        {"run_id": r.run_id, "goal": r.goal, "status": r.status, "live": True}
        for r in RUNS.values()
    ]
    persisted = [
        {
            "run_id": r.run_id,
            "goal": r.goal,
            "status": r.status.value,
            "steps": len(r.steps),
            "duration_s": r.duration_s(),
            "verify_enabled": r.verify_enabled,
            "dry_run": r.dry_run,
        }
        for r in list_runs(RUNS_DIR)
    ]
    return {"backend": BACKEND, "live": live, "runs": persisted}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict:
    result = load_run(RUNS_DIR, run_id)
    if result is None:
        raise HTTPException(404, "unknown run")
    return as_jsonable(result)


@app.get("/api/stream/{run_id}")
def stream_run(run_id: str) -> StreamingResponse:
    live = RUNS.get(run_id)
    if not live:
        raise HTTPException(404, "unknown or finished run")

    def event_gen():
        yield _sse({"_start": True, "run_id": run_id, "goal": live.goal})
        while True:
            try:
                item = live.queue.get(timeout=30)
            except queue.Empty:
                yield ": keep-alive\n\n"
                continue
            yield _sse(item)
            if item.get("_end"):
                break

    return StreamingResponse(event_gen(), media_type="text/event-stream")


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "static", "index.html"), encoding="utf-8") as fh:
        return fh.read()


@app.get("/health")
def health() -> dict:
    return {"ok": True, "backend": BACKEND}
