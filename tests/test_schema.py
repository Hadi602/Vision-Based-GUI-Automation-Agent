import pytest
from pydantic import ValidationError

from agent.schema import Action, ActionType, Element, PerceptionResult


def test_click_requires_element_id():
    with pytest.raises(ValidationError):
        Action(action="click")


def test_type_requires_text_and_element():
    with pytest.raises(ValidationError):
        Action(action="type", element_id=1)
    with pytest.raises(ValidationError):
        Action(action="type", text="hi")
    Action(action="type", element_id=1, text="hi")  # ok


def test_hotkey_requires_keys():
    with pytest.raises(ValidationError):
        Action(action="hotkey")
    Action(action="hotkey", keys=["ctrl", "s"])


def test_scroll_requires_direction():
    with pytest.raises(ValidationError):
        Action(action="scroll", direction="sideways")
    Action(action="scroll", direction="down")


def test_fail_requires_reason():
    with pytest.raises(ValidationError):
        Action(action="fail")
    a = Action(action="fail", reason_if_fail="impossible")
    assert a.is_terminal()


def test_done_is_terminal():
    assert Action(action="done").is_terminal()
    assert not Action(action="click", element_id=0).is_terminal()


def test_element_center():
    el = Element(id=0, bbox=(10, 20, 30, 60))
    assert el.center == (20, 40)


def test_perception_lookup_and_block():
    p = PerceptionResult(elements=[Element(id=0, bbox=(0, 0, 1, 1), caption="Save")])
    assert p.by_id(0).caption == "Save"
    assert p.by_id(9) is None
    assert "Save" in p.elements_block()
