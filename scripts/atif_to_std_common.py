"""Shared ATIF-to-standardized-ATIF normalization helpers."""

from __future__ import annotations

import json
import re
import sys
from typing import Any

from schema.atif import (
    ATIFTrajectory,
    Step,
    ToolCall,
    content_to_text,
    normalize_atif_trajectory,
)

SYSTEM_PROMPT_PREFIXES = (
    "You are web shopping.\n",
    "You are an agent for science world.",
    "Interact with a household to solve a task.",
)

RESPONSE_FORMAT_PROMPT = re.compile(
    r"\nYour response should use the following format:.*\Z",
    re.DOTALL,
)
TERMINAL_CONTROL_KEYS = ("C-c", "C-d")
TERMINAL_TASK_DESCRIPTION_MARKER = "\n\nTask Description:\n"


def _string_arg(arguments: dict[str, Any], *names: str) -> str:
    for name in names:
        value = arguments.get(name)
        if value is not None:
            return str(value)
    return ""


def _normalize_edit_tool_input(tool_input: Any) -> dict[str, Any] | None:
    if not isinstance(tool_input, dict):
        return None
    path = _string_arg(tool_input, "path", "file_path")
    if "old_string" in tool_input or "new_string" in tool_input:
        return {
            "command": "str_replace",
            "path": path,
            "old_str": _string_arg(tool_input, "old_string", "old_str"),
            "new_str": _string_arg(tool_input, "new_string", "new_str"),
        }
    if "content" in tool_input or "file_text" in tool_input:
        return {
            "command": "create",
            "path": path,
            "file_text": _string_arg(tool_input, "content", "file_text"),
        }
    return None


def standardize_tool_call(tool_call: ToolCall) -> ToolCall:
    normalized = tool_call.model_copy(deep=True)
    function_name = normalized.function_name
    arguments = dict(normalized.arguments)
    if function_name in {"execute_bash", "bash"}:
        normalized.function_name = "terminal"
        normalized.arguments = {"command": _string_arg(arguments, "command", "code")}
    elif function_name == "execute_ipython_cell":
        normalized.function_name = "python"
        normalized.arguments = {"code": _string_arg(arguments, "code", "command")}
    elif function_name in {"str_replace_editor", "file_editor"}:
        normalized.function_name = "file_editor"
        normalized.arguments = arguments
    elif function_name == "edit_file":
        normalized.function_name = "file_editor"
        normalized.arguments = {
            "command": "str_replace",
            "path": _string_arg(arguments, "path"),
            "old_str": _string_arg(arguments, "old_str"),
            "new_str": _string_arg(arguments, "content", "new_str"),
        }
    elif function_name == "generic_tool":
        raw_tool = str(arguments.get("tool_name") or "").lower()
        tool_input = arguments.get("tool_input")
        if raw_tool in {"edit", "write", "read"}:
            edit_arguments = _normalize_edit_tool_input(tool_input)
            if edit_arguments is not None:
                normalized.function_name = "file_editor"
                normalized.arguments = edit_arguments
        elif raw_tool == "bash" and isinstance(tool_input, dict):
            normalized.function_name = "terminal"
            normalized.arguments = {"command": _string_arg(tool_input, "command")}
        elif raw_tool == "websearch" and isinstance(tool_input, dict):
            normalized.function_name = "web_search"
            normalized.arguments = {"query": _string_arg(tool_input, "query")}
    elif function_name in {"submit", "stop"}:
        normalized.function_name = "finish"
        normalized.arguments = {
            "message": _string_arg(arguments, "message", "output"),
            "task_completed": True,
        }
    return normalized


def normalize_prompt_boilerplate(trajectory: ATIFTrajectory) -> None:
    for step in trajectory.steps:
        if step.source != "user" or not isinstance(step.message, str):
            continue
        if step.message.startswith(SYSTEM_PROMPT_PREFIXES):
            step.source = "system"
            continue
        step.message = RESPONSE_FORMAT_PROMPT.sub("", step.message).strip()
    if (
        len(trajectory.steps) >= 3
        and trajectory.steps[0].source == "system"
        and trajectory.steps[1].source == "agent"
        and trajectory.steps[2].source == "user"
        and isinstance(trajectory.steps[1].message, str)
        and trajectory.steps[1].message.lower().strip().startswith(("ok.", "okay", "sure"))
        and not trajectory.steps[1].tool_calls
        and trajectory.steps[1].observation is None
    ):
        del trajectory.steps[1]
        for index, step in enumerate(trajectory.steps, start=1):
            step.step_id = index


def renumber_steps(steps: list[Step]) -> list[Step]:
    for index, step in enumerate(steps, start=1):
        step.step_id = index
    return steps


def split_terminal_task_description_prompt(trajectory: ATIFTrajectory) -> bool:
    if not trajectory.steps:
        return False
    first_step = trajectory.steps[0]
    if first_step.source != "user" or not isinstance(first_step.message, str):
        return False
    if TERMINAL_TASK_DESCRIPTION_MARKER not in first_step.message:
        return False
    system_prompt, task_prompt = first_step.message.split(TERMINAL_TASK_DESCRIPTION_MARKER, 1)
    first_step.source = "system"
    first_step.message = system_prompt.strip()
    trajectory.steps.insert(
        1,
        Step(
            step_id=0,
            source="user",
            message=f"Task Description:\n{task_prompt.strip()}",
        ),
    )
    trajectory.steps = renumber_steps(trajectory.steps)
    return True


def terminal_arguments(keys: str) -> dict[str, Any]:
    command = keys.rstrip("\r\n")
    if command in TERMINAL_CONTROL_KEYS:
        return {"command": command, "is_input": True}
    return {"command": command}


def structure_terminal_json_step(step: Step) -> bool:
    """Convert a complete text-only action batch, leaving ambiguous steps intact."""
    if (
        step.source != "agent"
        or step.tool_calls
        or step.observation is not None
        or "raw_terminal_json" in (step.extra or {})
        or not isinstance(step.message, str)
        or not step.message.lstrip().startswith("{")
    ):
        return False
    try:
        payload = json.loads(step.message)
    except json.JSONDecodeError:
        return False

    commands = payload.get("commands", [])
    complete = payload.get("task_complete", False)
    if not isinstance(commands, list) or not isinstance(complete, bool):
        return False
    parts = [payload.get(key, "") for key in ("analysis", "plan")]
    if not all(isinstance(part, str) for part in parts):
        return False
    message = "\n\n".join(part.strip() for part in parts if part.strip())

    calls = []
    for index, command in enumerate(commands, start=1):
        keys = command.get("keystrokes") if isinstance(command, dict) else None
        # Enter-only input is not a standalone shell command. Never keep
        # just part of a batch, even if it also declares task completion.
        if not isinstance(keys, str) or not keys.strip():
            return False
        calls.append(
            ToolCall(
                tool_call_id=f"terminal_{step.step_id}_{index}",
                function_name="terminal",
                arguments=terminal_arguments(keys),
                extra={"raw_format": "terminal_json"},
            )
        )
    if complete:
        if not message:
            return False
        calls.append(
            ToolCall(
                tool_call_id=f"finish_{step.step_id}",
                function_name="finish",
                arguments={"message": message, "task_completed": True},
                extra={"raw_format": "terminal_json"},
            )
        )
    if not calls:
        return False
    step.extra = {**(step.extra or {}), "raw_terminal_json": step.message}
    step.message = message
    step.tool_calls = calls
    return True


def is_empty_message_only_step(step: Step) -> bool:
    return (
        step.observation is None
        and not step.tool_calls
        and not content_to_text(step.message).strip()
    )


def standardize_tools(trajectory: ATIFTrajectory) -> ATIFTrajectory:
    normalized = trajectory.model_copy(deep=True)
    normalize_prompt_boilerplate(normalized)
    for step in normalized.steps:
        if step.tool_calls:
            step.tool_calls = [standardize_tool_call(tool_call) for tool_call in step.tool_calls]
    return normalized


def normalize_terminal_steps(trajectory: ATIFTrajectory) -> None:
    split_terminal_task_description_prompt(trajectory)
    for step in trajectory.steps:
        if not step.tool_calls:
            structure_terminal_json_step(step)
            continue
        # The raw converter may already have extracted commands from a batch.
        for call in step.tool_calls:
            if (
                call.function_name == "terminal"
                and call.arguments.get("command") in TERMINAL_CONTROL_KEYS
            ):
                call.arguments.setdefault("is_input", True)


def normalize_terminal_trajectory(trajectory: ATIFTrajectory) -> ATIFTrajectory:
    normalized = standardize_tools(normalize_atif_trajectory(trajectory))
    normalize_terminal_steps(normalized)
    normalized.steps = renumber_steps(
        [step for step in normalized.steps if not is_empty_message_only_step(step)]
    )
    return normalized


def main(script_file: str | None = None) -> None:  # noqa: ARG001
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        trajectory = ATIFTrajectory(**json.loads(line))
        normalized = standardize_tools(normalize_atif_trajectory(trajectory))
        print(normalized.model_dump_json(exclude_none=True))


def terminal_main(script_file: str | None = None) -> None:  # noqa: ARG001
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        trajectory = ATIFTrajectory(**json.loads(line))
        normalized = normalize_terminal_trajectory(trajectory)
        print(normalized.model_dump_json(exclude_none=True))


if __name__ == "__main__":
    main(__file__)
