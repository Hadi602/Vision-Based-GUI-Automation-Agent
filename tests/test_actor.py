from agent.actor import ExecutionResult, GuardedExecutor, _is_destructive
from agent.config import AgentConfig
from agent.schema import Action, PerceptionResult


class _RecordingActor:
    def __init__(self):
        self.executed = []

    def execute(self, action, perception):
        self.executed.append(action)
        return ExecutionResult(ok=True, detail="ran")


def _p():
    return PerceptionResult()


def test_dry_run_skips_execution():
    inner = _RecordingActor()
    g = GuardedExecutor(inner, AgentConfig(dry_run=True))
    res = g.execute(Action(action="hotkey", keys=["ctrl", "s"]), _p())
    assert res.skipped and res.ok
    assert inner.executed == []


def test_destructive_action_denied_by_default():
    inner = _RecordingActor()
    g = GuardedExecutor(inner, AgentConfig(confirm_destructive=True))  # default confirm denies
    res = g.execute(Action(action="hotkey", keys=["ctrl", "s"], expect="delete the file"), _p())
    assert not res.ok and res.skipped
    assert inner.executed == []


def test_destructive_action_allowed_when_confirmed():
    inner = _RecordingActor()
    g = GuardedExecutor(inner, AgentConfig(confirm_destructive=True), confirm=lambda d: True)
    res = g.execute(Action(action="hotkey", keys=["shift", "delete"], expect="remove item"), _p())
    assert res.ok and inner.executed


def test_non_destructive_passes_through():
    inner = _RecordingActor()
    g = GuardedExecutor(inner, AgentConfig())
    g.execute(Action(action="click", element_id=1, expect="button pressed"), _p())
    assert len(inner.executed) == 1


def test_is_destructive_detection():
    assert _is_destructive(Action(action="click", element_id=1, expect="delete the row"))
    assert _is_destructive(Action(action="hotkey", keys=["ctrl", "d"]))
    assert not _is_destructive(Action(action="click", element_id=1, expect="open the menu"))


def test_terminal_actions_short_circuit():
    inner = _RecordingActor()
    g = GuardedExecutor(inner, AgentConfig())
    assert g.execute(Action(action="done"), _p()).ok
    assert inner.executed == []
