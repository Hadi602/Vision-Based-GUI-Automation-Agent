import threading
import time

from agent.actor import ExecutionResult, GuardedExecutor
from agent.config import AgentConfig
from agent.orchestrator import Orchestrator
from agent.perception import PerceptionBackend
from agent.planner import Planner
from agent.schema import Action, PerceptionResult, RunStatus
from agent.sim import HeuristicSimPlanner, SimDesktop
from agent.sim.desktop import check_success
from agent.verifier import AlwaysOkVerifier, HeuristicVerifier


def _cfg(tmp_runs, **kw):
    base = dict(action_settle_s=0.0, runs_dir=tmp_runs, max_steps=25)
    base.update(kw)
    return AgentConfig(**base)


def test_happy_path_reaches_success(tmp_runs):
    desk = SimDesktop()
    planner = HeuristicSimPlanner(error_rate=0.0, seed=0)
    cfg = _cfg(tmp_runs, verify_enabled=True, max_replans=2)
    orch = Orchestrator(desk, planner, GuardedExecutor(desk, cfg), HeuristicVerifier(), cfg)
    res = orch.run("Open Settings and turn on dark mode", run_id="happy")
    assert res.status == RunStatus.SUCCESS
    ok, _ = check_success(desk.snapshot(), {"dark_mode_is": True})
    assert ok


def test_kill_switch_stops_run(tmp_runs):
    desk = SimDesktop()
    planner = HeuristicSimPlanner(error_rate=0.0, seed=0)
    cfg = _cfg(tmp_runs, verify_enabled=True)
    orch = Orchestrator(desk, planner, GuardedExecutor(desk, cfg), HeuristicVerifier(), cfg)
    stop = threading.Event()
    stop.set()  # already requested before we start
    res = orch.run("Open Settings and turn on dark mode", run_id="killed", stop_event=stop)
    assert res.status == RunStatus.STOPPED


class _HangingPerception(PerceptionBackend):
    def perceive(self, save_prefix=None):
        time.sleep(5)
        return PerceptionResult()


class _NoopActor:
    def execute(self, action, perception):
        return ExecutionResult(ok=True)


def test_step_timeout_fires(tmp_runs):
    cfg = _cfg(tmp_runs, step_timeout_s=0.3, max_steps=1, verify_enabled=False)
    orch = Orchestrator(
        _HangingPerception(),
        HeuristicSimPlanner(0.0, 0),
        _NoopActor(),
        AlwaysOkVerifier(),
        cfg,
    )
    t0 = time.time()
    res = orch.run("anything", run_id="hang")
    assert time.time() - t0 < 3  # did not wait the full 5s hang
    assert res.status == RunStatus.FAILED
    assert "timeout" in (res.steps[-1].error or "")


def test_max_steps_bounds_the_loop(tmp_runs):
    # A planner that never finishes: always clicks a no-op.
    class _Loop(Planner):
        def plan(self, goal, perception, history):
            return Action(action="wait", amount=0, expect="")

    desk = SimDesktop()
    cfg = _cfg(tmp_runs, max_steps=4, verify_enabled=False)
    orch = Orchestrator(desk, _Loop(), GuardedExecutor(desk, cfg), AlwaysOkVerifier(), cfg)
    res = orch.run("never done", run_id="bounded")
    assert res.status == RunStatus.FAILED
    assert len(res.steps) == 4


def test_run_is_logged_to_disk(tmp_runs):
    import os

    desk = SimDesktop()
    cfg = _cfg(tmp_runs, verify_enabled=True, max_replans=2)
    orch = Orchestrator(
        desk, HeuristicSimPlanner(0.0, 0), GuardedExecutor(desk, cfg), HeuristicVerifier(), cfg
    )
    orch.run("Open Settings and turn on dark mode", run_id="logged")
    assert os.path.exists(os.path.join(tmp_runs, "logged", "run.json"))
    assert os.path.exists(os.path.join(tmp_runs, "logged", "steps.jsonl"))
