from agent.schema import Action, Element, PerceptionResult
from agent.verifier import HeuristicVerifier


def _screen(*captions, title=""):
    return PerceptionResult(
        elements=[Element(id=i, bbox=(0, 0, 1, 1), caption=c) for i, c in enumerate(captions)],
        context={"window_title": title},
    )


def test_postcondition_present_passes():
    v = HeuristicVerifier()
    a = Action(action="click", element_id=0, expect="the 'Save As dialog' is shown")
    r = v.verify(a, _screen("Editor"), _screen("File name:", title="Save As dialog"))
    assert r.ok


def test_postcondition_absent_fails():
    v = HeuristicVerifier()
    a = Action(action="click", element_id=0, expect="document body contains 'hello world'")
    r = v.verify(a, _screen("Home"), _screen("Settings", title="Settings"))
    assert not r.ok


def test_negated_postcondition():
    v = HeuristicVerifier()
    a = Action(action="click", element_id=0, expect="the dialog has disappeared")
    # 'dialog' still present -> negated expectation fails
    assert not v.verify(a, _screen("dialog"), _screen("dialog")).ok
    # 'dialog' gone -> negated expectation holds
    assert v.verify(a, _screen("dialog"), _screen("home")).ok


def test_premature_done_is_caught():
    v = HeuristicVerifier()
    done = Action(action="done", expect="'File: notes.txt' is shown")
    # nothing saved yet -> a premature done must NOT verify
    before = _screen("File name: notes.txt", title="Save As dialog")
    assert not v.verify(done, before, before).ok
    # once saved and observable, the same done verifies
    after = _screen("File: notes.txt", "Document body: hi", title="Text Editor")
    assert v.verify(done, after, after).ok


def test_empty_expect_uses_change_heuristic():
    v = HeuristicVerifier()
    a = Action(action="click", element_id=0, expect="")
    assert not v.verify(a, _screen("A"), _screen("A")).ok
    assert v.verify(a, _screen("A"), _screen("B")).ok
