"""Sim state-machine tests plus the headline eval invariant: verification
must beat the no-verification baseline, and must not produce false successes.
"""

from agent.actor import GuardedExecutor
from agent.config import AgentConfig
from agent.orchestrator import Orchestrator
from agent.schema import Action, RunStatus
from agent.sim import HeuristicSimPlanner, SimDesktop
from agent.sim.desktop import check_success
from agent.verifier import HeuristicVerifier


def test_sim_navigation_and_typing():
    d = SimDesktop()
    p = d.perceive()
    # click "Text Editor app"
    eid = next(e.id for e in p.elements if "Text Editor" in e.caption)
    d.execute(Action(action="click", element_id=eid, expect=""), p)
    assert d.screen == "editor"
    p = d.perceive()
    body = next(e.id for e in p.elements if "Document body" in e.caption)
    d.execute(Action(action="type", element_id=body, text="hi there", expect=""), p)
    assert d.editor_text == "hi there"


def test_sim_save_flow_sets_filename():
    d = SimDesktop()
    d.screen = "editor"
    p = d.perceive()
    save = next(e.id for e in p.elements if e.caption == "Save")
    d.execute(Action(action="click", element_id=save, expect=""), p)
    assert d.screen == "save_dialog"
    p = d.perceive()
    fld = next(e.id for e in p.elements if "File name" in e.caption)
    d.execute(Action(action="type", element_id=fld, text="a.txt", expect=""), p)
    p = d.perceive()
    ok_btn = next(e.id for e in p.elements if e.caption == "Save file")
    d.execute(Action(action="click", element_id=ok_btn, expect=""), p)
    assert d.saved_filename == "a.txt" and d.screen == "editor"


def test_check_success_rules():
    snap = {"screen": "editor", "editor_text": "hello world", "saved_filename": "n.txt",
            "dark_mode": True, "filename_field": "n.txt"}
    assert check_success(snap, {"editor_text_contains": "hello"})[0]
    assert not check_success(snap, {"editor_text_contains": "bye"})[0]
    assert check_success(snap, {"dark_mode_is": True})[0]
    assert not check_success(snap, {"saved_filename_equals": "other.txt"})[0]


def _rate(goal, spec, verify, trials=30, error_rate=0.35, runs_dir="runs"):
    wins = false_success = 0
    for seed in range(trials):
        desk = SimDesktop()
        planner = HeuristicSimPlanner(error_rate=error_rate, seed=seed)
        cfg = AgentConfig(verify_enabled=verify, max_replans=2 if verify else 0,
                          action_settle_s=0.0, max_steps=25, runs_dir=runs_dir)
        orch = Orchestrator(desk, planner, GuardedExecutor(desk, cfg), HeuristicVerifier(), cfg)
        res = orch.run(goal, run_id=f"{verify}_{seed}")
        ok, _ = check_success(desk.snapshot(), spec)
        wins += ok
        if res.status == RunStatus.SUCCESS and not ok:
            false_success += 1
    return wins / trials, false_success / trials


def test_verification_beats_baseline(tmp_runs):
    goal = "Open the text editor, type 'meeting notes' and save the file as notes.txt"
    spec = {"saved_filename_equals": "notes.txt", "editor_text_contains": "meeting notes"}
    v_rate, v_false = _rate(goal, spec, True, runs_dir=tmp_runs)
    b_rate, b_false = _rate(goal, spec, False, runs_dir=tmp_runs)
    # verification should materially improve success on this multi-step task...
    assert v_rate > b_rate + 0.2
    # ...and eliminate silent false-successes that the baseline suffers.
    assert v_false == 0.0
    assert b_false > 0.0
