import json

import pytest

from schema.atif import ATIFTrajectory, Step, ToolCall
from scripts.atif_to_std_common import normalize_terminal_trajectory


def normalize(message, **kwargs):
    step = Step(step_id=1, source="agent", message=message, **kwargs)
    return normalize_terminal_trajectory(ATIFTrajectory(steps=[step])).steps[0]


def test_terminal_commands_preserve_order_and_provenance():
    text = json.dumps(
        {
            "analysis": "Check the files.",
            "plan": "List them twice.",
            "commands": [{"keystrokes": "ls\n", "duration": 0.2}, {"keystrokes": "ls\n"}],
            "task_complete": True,
        }
    )
    step = normalize(text, extra={"source_id": 7}, reasoning_content="Earlier reasoning")
    assert step.message == "Check the files.\n\nList them twice."
    assert step.reasoning_content == "Earlier reasoning"
    assert step.extra == {"source_id": 7, "raw_terminal_json": text}
    assert [call.function_name for call in step.tool_calls] == ["terminal", "terminal", "finish"]
    assert [call.arguments for call in step.tool_calls[:2]] == [{"command": "ls"}] * 2
    assert step.tool_calls[-1].arguments == {"message": step.message, "task_completed": True}
    assert len({call.tool_call_id for call in step.tool_calls}) == 3


def test_terminal_command_without_completion():
    step = normalize('{"commands": [{"keystrokes": "pwd\\n"}], "task_complete": false}')
    assert len(step.tool_calls) == 1
    assert step.tool_calls[0].function_name == "terminal"
    assert step.tool_calls[0].arguments == {"command": "pwd"}


def test_terminal_finish_only():
    text = '{"analysis": "Done", "commands": [], "task_complete": true}'
    step = normalize(text)
    assert step.message == "Done"
    assert [call.function_name for call in step.tool_calls] == ["finish"]
    assert step.extra["raw_terminal_json"] == text


@pytest.mark.parametrize(
    "text",
    [
        '{"commands": [',
        '{"commands": [{"keystrokes": "pwd"}, null], "task_complete": true}',
        '{"commands": [{"keystrokes": "pwd"}, {"keystrokes": 3}]}',
        '{"commands": [{"keystrokes": "\\n"}]}',
        '{"commands": [], "task_complete": "false"}',
        '{"commands": "ls", "task_complete": true}',
        '{"analysis": "Thinking", "commands": []}',
    ],
)
def test_unrecognized_terminal_payload_is_untouched(text):
    step = normalize(text)
    assert step.message == text
    assert not step.tool_calls
    assert step.extra is None


def test_terminal_calls_do_not_duplicate_existing_actions():
    text = '{"commands": [{"keystrokes": "pwd"}]}'
    call = ToolCall(tool_call_id="existing", function_name="terminal", arguments={"command": "pwd"})
    step = normalize(text, tool_calls=[call])
    assert step.message == text
    assert [c.tool_call_id for c in step.tool_calls] == ["existing"]


def test_terminal_preserves_existing_provenance():
    text = '{"commands": [{"keystrokes": "pwd"}]}'
    step = normalize(text, extra={"raw_terminal_json": "original"})
    assert step.extra == {"raw_terminal_json": "original"}
    assert step.message == text
    assert not step.tool_calls


def test_observation_is_not_detached_or_reassigned():
    text = '{"commands": [{"keystrokes": "pwd"}]}'
    step = normalize(text, observation={"results": [{"content": "/example"}]})
    assert step.observation.results[0].content == "/example"
    assert step.message == text
    assert not step.tool_calls


@pytest.mark.parametrize("key", ["C-c", "C-d"])
def test_terminal_control_keys_are_input(key):
    raw = json.dumps({"commands": [{"keystrokes": key + "\r\n"}, {"keystrokes": "echo " + key}]})
    step = normalize(raw)
    assert step.extra["raw_terminal_json"] == raw
    assert [call.arguments for call in step.tool_calls] == [
        {"command": key, "is_input": True},
        {"command": "echo " + key},
    ]


def test_preparsed_control_key_keeps_its_observation():
    call = ToolCall(tool_call_id="interrupt", function_name="bash", arguments={"command": "C-c"})
    step = normalize(
        "Stop the pager.",
        tool_calls=[call],
        observation={"results": [{"source_call_id": "interrupt", "content": "^C"}]},
    )
    assert step.tool_calls[0].arguments == {"command": "C-c", "is_input": True}
    assert step.observation.results[0].source_call_id == step.tool_calls[0].tool_call_id
    assert step.message == "Stop the pager."
