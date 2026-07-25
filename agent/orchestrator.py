"""The loop that is the whole point of the project.

    perceive -> plan -> act -> verify -> log
      ^                                   |
      +------------- replan --------------+   (up to R times, on verify-fail)

The orchestrator owns every reliability guarantee: the step budget
(``max_steps``), the wall-clock budgets (per-step and per-task), the replan
retries, the kill switch, and the structured logging. It is deliberately
agnostic about *how* perception/planning/action happen -- it only knows the
four interfaces -- so the same loop drives the real desktop and the sim.
"""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Callable, List, Optional

from .actor import ActionExecutor, ExecutionResult
from .config import AgentConfig
from .logging_utils import RunLogger
from .perception import PerceptionBackend
from .planner import Planner, PlannerError
from .schema import (
    Action,
    ActionType,
    PerceptionResult,
    RunResult,
    RunStatus,
    StepLog,
    as_jsonable,
)
from .verifier import Verifier

# Called after each StepLog is finalised (used by the API for SSE streaming).
StepCallback = Callable[[StepLog], None]


class Orchestrator:
    def __init__(
        self,
        perception: PerceptionBackend,
        planner: Planner,
        actor: ActionExecutor,
        verifier: Verifier,
        config: Optional[AgentConfig] = None,
        on_step: Optional[StepCallback] = None,
    ) -> None:
        self.perception = perception
        self.planner = planner
        self.actor = actor
        self.verifier = verifier
        self.config = config or AgentConfig()
        self.on_step = on_step

    def run(
        self,
        goal: str,
        app: str = "",
        run_id: Optional[str] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> RunResult:
        run_id = run_id or uuid.uuid4().hex[:12]
        stop_event = stop_event or threading.Event()
        logger = RunLogger(self.config.runs_dir, run_id)
        result = RunResult(
            run_id=run_id,
            goal=goal,
            app=app,
            dry_run=self.config.dry_run,
            verify_enabled=self.config.verify_enabled,
        )
        logger.write_run(result)

        deadline = time.time() + self.config.max_duration_s
        history: List[StepLog] = []

        for step_index in range(self.config.max_steps):
            if stop_event.is_set():
                result.status = RunStatus.STOPPED
                result.detail = "stopped by user"
                break
            if time.time() > deadline:
                result.status = RunStatus.TIMEOUT
                result.detail = "task max_duration exceeded"
                break

            step = self._run_step(goal, step_index, history, logger, stop_event)
            history.append(step)
            result.steps.append(step)
            logger.append_step(step)
            logger.write_run(result)
            if self.on_step:
                self.on_step(step)

            terminal = self._terminal_status(step)
            if terminal is not None:
                result.status = terminal
                result.detail = step.error or step.action.get("action", "")
                break
        else:
            result.status = RunStatus.FAILED
            result.detail = f"max_steps ({self.config.max_steps}) reached"

        result.finished_at = time.time()
        logger.write_run(result)
        return result

    # ------------------------------------------------------------------ #
    def _run_step(
        self,
        goal: str,
        step_index: int,
        history: List[StepLog],
        logger: RunLogger,
        stop_event: threading.Event,
    ) -> StepLog:
        """Run one perceive/plan/act/verify step, with per-step timeout.

        Replanning happens *inside* one logical step: if verification fails
        we re-perceive and re-plan up to ``max_replans`` times before the
        step is recorded as a hard failure.
        """
        started = time.time()
        step = StepLog(goal=goal, step_index=step_index, expect="")
        try:
            step = self._execute_step_with_timeout(
                goal, step_index, history, logger, stop_event
            )
        except FutureTimeout:
            step.error = f"step timeout ({self.config.step_timeout_s}s)"
            step.verify_ok = False
        except PlannerError as exc:
            step.error = f"planner error: {exc}"
            step.verify_ok = False
        except Exception as exc:  # defensive: one bad step must not kill the loop
            step.error = f"unexpected: {exc}"
            step.verify_ok = False
        step.latency_ms = int((time.time() - started) * 1000)
        return step

    def _execute_step_with_timeout(self, *args) -> StepLog:
        # NB: shut the pool down with wait=False so a hung step (e.g. a real
        # perception call that never returns) does not block the loop. The
        # abandoned worker is a daemon; the timeout is what actually protects
        # us, and it only works if we refuse to join the stuck thread here.
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(self._perceive_plan_act_verify, *args)
        try:
            return future.result(timeout=self.config.step_timeout_s)
        finally:
            pool.shutdown(wait=False)

    def _perceive_plan_act_verify(
        self,
        goal: str,
        step_index: int,
        history: List[StepLog],
        logger: RunLogger,
        stop_event: threading.Event,
    ) -> StepLog:
        attempt = 0
        last_step: Optional[StepLog] = None

        while attempt <= self.config.max_replans:
            if stop_event.is_set():
                s = StepLog(goal=goal, step_index=step_index, attempt=attempt)
                s.error = "stopped by user"
                s.verify_ok = False
                return s

            before = self.perception.perceive(logger.frame_prefix(step_index, attempt))
            action = self.planner.plan(goal, before, history)

            step = StepLog(
                goal=goal,
                step_index=step_index,
                attempt=attempt,
                elements_count=len(before.elements),
                thought=action.thought,
                action=as_jsonable(action),
                expect=action.expect,
                screenshot_path=before.annotated_path or before.screenshot_path,
            )

            # Terminal actions short-circuit act, but a claimed "done" is
            # itself verified against its postcondition -- a premature done is
            # the classic silent failure, so we make the verifier catch it and
            # force a replan instead of trusting the model's self-report.
            if action.action == ActionType.FAIL:
                step.verify_ok = True
                step.verify_detail = "fail acknowledged"
                return step
            if action.action == ActionType.DONE:
                if self.config.verify_enabled:
                    vr = self.verifier.verify(action, before, before)
                    step.verify_ok = vr.ok
                    step.verify_detail = vr.detail
                    if vr.ok:
                        return step
                    step.error = f"premature done: {vr.detail}"
                    last_step = step
                    attempt += 1
                    continue
                step.verify_ok = True
                step.verify_detail = "not verified"
                return step

            exec_result = self.actor.execute(action, before)
            if not exec_result.ok and not exec_result.skipped:
                step.error = f"actor failed: {exec_result.detail}"
                step.verify_ok = False
                last_step = step
                attempt += 1
                continue
            step.error = None if exec_result.ok else exec_result.detail

            # Let the UI settle, then verify against a fresh parse.
            time.sleep(self.config.action_settle_s)
            if self.config.verify_enabled and not exec_result.skipped:
                after = self.perception.perceive(logger.frame_prefix(step_index, attempt) + "_after")
                vr = self.verifier.verify(action, before, after)
                step.verify_ok = vr.ok
                step.verify_detail = vr.detail
                if vr.ok:
                    return step
                # verify failed -> replan
                last_step = step
                attempt += 1
                continue

            # verification disabled (baseline) or skipped action: accept.
            step.verify_ok = True
            step.verify_detail = "not verified" if not self.config.verify_enabled else "skipped"
            return step

        # Exhausted replans.
        assert last_step is not None
        last_step.error = last_step.error or "verification failed after replans"
        last_step.verify_ok = False
        return last_step

    @staticmethod
    def _terminal_status(step: StepLog) -> Optional[RunStatus]:
        act = step.action.get("action")
        if act == ActionType.DONE.value and step.verify_ok:
            return RunStatus.SUCCESS
        if act == ActionType.FAIL.value:
            return RunStatus.FAILED
        # A step that hard-failed after replans ends the run as FAILED.
        if step.verify_ok is False and step.error and act != ActionType.FAIL.value:
            return RunStatus.FAILED
        return None
