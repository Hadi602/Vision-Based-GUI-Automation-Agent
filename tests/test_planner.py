import pytest

from agent.planner import PlannerError, VLMPlanner, extract_json, parse_action
from agent.schema import Element, PerceptionResult, StepLog
from agent.vlm_client import EchoVLMClient


def test_extract_json_from_fence():
    raw = "Sure!\n```json\n{\"action\": \"done\", \"expect\": \"\"}\n```\n"
    assert "done" in extract_json(raw)


def test_extract_json_with_prose_and_nested_braces():
    raw = 'Here you go: {"action":"type","element_id":1,"text":"{x}","expect":"a"} thanks'
    obj = extract_json(raw)
    assert obj.startswith("{") and obj.endswith("}")
    act = parse_action(raw)
    assert act.text == "{x}"


def test_parse_action_rejects_invalid_schema():
    with pytest.raises(PlannerError):
        parse_action('{"action": "click"}')  # missing element_id


def test_parse_action_rejects_non_json():
    with pytest.raises(PlannerError):
        parse_action("no json here at all")


def test_vlm_planner_builds_prompt_and_parses():
    client = EchoVLMClient(['{"action":"click","element_id":2,"expect":"menu opens"}'])
    planner = VLMPlanner(client, use_image=False)
    p = PerceptionResult(
        elements=[Element(id=2, bbox=(0, 0, 5, 5), caption="File menu")],
        context={"window_title": "Editor"},
    )
    action = planner.plan("open the file menu", p, [])
    assert action.action.value == "click" and action.element_id == 2
    # the prompt actually carried the goal + elements
    sent = client.calls[-1]["user"]
    assert "open the file menu" in sent and "File menu" in sent


def test_vlm_planner_history_truncation():
    client = EchoVLMClient(['{"action":"done","expect":""}'])
    planner = VLMPlanner(client, use_image=False)
    hist = [StepLog(goal="g", step_index=i, expect=f"e{i}", action={"action": "click"}) for i in range(10)]
    planner.plan("g", PerceptionResult(), hist)
    # only the last handful of steps are included to bound prompt size
    assert "step 9" in client.calls[-1]["user"]
    assert "step 0:" not in client.calls[-1]["user"]
