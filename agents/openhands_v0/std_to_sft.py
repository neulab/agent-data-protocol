import argparse
import ast
import json
import os
import re
import sys
import traceback

from agents.openhands_v0.api import (
    browser_default_apis,
    get_api_tool_description,
    openhands_v0_default_tools,
)
from agents.openhands_v0.system_prompt.system import get_system_message
from agents.openhands_v0.system_prompt.user import get_web_user_message
from scripts.atif_input import (
    ApiAction,
    CodeAction,
    MessageAction,
    TextObservation,
    WebObservation,
    load_trajectory,
)

dataset = os.getenv("MY_DATASET")
assert dataset, "Please set the environment variable MY_DATASET"
generate_axtree = None


def get_generate_axtree():
    global generate_axtree
    if generate_axtree is None:
        from scripts.html_to_axtree import HTMLToAXTree

        generate_axtree = HTMLToAXTree(dataset)
    return generate_axtree


action_function = {"python": "execute_ipython_cell", "bash": "execute_bash", "web": "browser"}
function_args = {"execute_ipython_cell": "code", "execute_bash": "command", "browser": "code"}
function_call_patterns = ("<function=", "<function_calls>", "<invoke name=")
HF_ROLE_MAP = {
    "human": "user",
    "observation": "user",
    "gpt": "assistant",
    "function_call": "assistant",
}


def contains_function_call_pattern(content: str) -> bool:
    return any(pattern in content for pattern in function_call_patterns)


def escape_function_call_patterns(content: str) -> str:
    return (
        content.replace("<function=", "&lt;function=")
        .replace("<function_calls>", "&lt;function_calls>")
        .replace("<invoke name=", "&lt;invoke name=")
    )


def ensure_execution_result_prefix(content: str, function_name: str) -> str:
    if content.startswith("EXECUTION RESULT of ["):
        return content
    return f"EXECUTION RESULT of [{function_name}]:\n{content}"


def to_hf_messages(conversations: list[dict]) -> list[dict]:
    messages = []
    for message in conversations:
        role = HF_ROLE_MAP.get(message["from"])
        if role is None:
            raise ValueError(f"Cannot convert SFT role to Hugging Face role: {message['from']}")
        messages.append({"role": role, "content": message["value"]})
    return messages


def action_text_prefix(event) -> str:
    parts = []
    reasoning = getattr(event, "reasoning_content", None)
    description = getattr(event, "description", None)
    if reasoning:
        parts.append(reasoning)
    if description and description != reasoning:
        parts.append(description)
    return "\n\n".join(parts) + ("\n\n" if parts else "")


def format_call_argument(value):
    if isinstance(value, str):
        try:
            ast.literal_eval(value)
            return value
        except (ValueError, SyntaxError):
            return repr(value)
    return repr(value)


def format_python_call(function_name: str, arguments: dict) -> str:
    return f"{function_name}({', '.join([f'{k}={format_call_argument(arguments[k])}' for k in arguments])})"


def verify_args(required_args, optional_args, input_args):
    # all required args should be included
    for arg in required_args:
        if arg not in input_args:
            return False
    # all input args should be one of the specified args of the function
    for arg in input_args:
        if arg not in required_args + optional_args:
            return False
    return True


# Convert function call to OH format
def format_function(function_name, parameters):
    # Example OH function format:
    """
    <function=example_function_name>
    <parameter=example_parameter_1>value_1</parameter>
    <parameter=example_parameter_2>
    This is the value for the second parameter
    that can span
    multiple lines
    </parameter>
    </function>
    """
    function_call = ""
    for parameter in parameters:
        value = parameters[parameter]
        function_call += f"<parameter={parameter}>\n{value}\n</parameter>\n"
    function_call = f"<function={function_name}>\n{function_call}</function>"
    return function_call


# Extract the tool in a OH format function call
def extract_function_call(content):
    for tool in openhands_v0_default_tools:
        if f"<function={tool}" in content:
            return tool
    return None


PREV_BID = None


def standardized_event_to_openhands_v0_message(
    id,
    event: ApiAction | CodeAction | MessageAction | TextObservation | WebObservation,
    previous_web_actions: list,
    is_web: bool,
    api_env: str = None,
    api_sigs=None,
    languages: list = [],
) -> dict:
    global PREV_BID
    if isinstance(event, WebObservation):
        html_to_axtree = get_generate_axtree()
        if event.axtree is not None:
            axtree = event.axtree
        elif html_to_axtree.last_html != event.html:
            axtree = html_to_axtree.build_axtree(id, event.html, "all")
        else:
            axtree = html_to_axtree.last_xtree
        prompt = get_web_user_message("", event.url, axtree, PREV_BID)
        return {"from": "human", "value": escape_function_call_patterns(prompt)}

    if isinstance(event, ApiAction):
        PREV_BID = None
        thought = action_text_prefix(event)
        function_name = event.function
        raw_arguments = dict(event.kwargs)
        arguments = {k: v for k, v in raw_arguments.items() if k not in ["element_id", "xpath"]}
        if function_name == "file_editor":
            function_name = "str_replace_editor"

        # for tool that are one of the default OH tools
        if function_name in openhands_v0_default_tools and function_name not in api_sigs:
            tool_args = openhands_v0_default_tools[function_name]
            if not verify_args(tool_args["required"], tool_args["optional"], arguments):
                return {"from": "gpt", "value": escape_function_call_patterns(thought.strip())}
            function_call = format_function(function_name, arguments)
            return {"from": "function_call", "value": f"{thought}{function_call}"}

        # for OH default browser based apis that don't require bid
        if (
            is_web
            and function_name in browser_default_apis
            and function_name not in api_sigs
            and "bid" not in browser_default_apis[function_name]["required"]
        ):
            api_args = browser_default_apis[function_name]
            if not verify_args(api_args["required"], api_args["optional"], arguments):
                raise ValueError(f"Function call with wrong argument: {event}")
            api_action = format_python_call(function_name, arguments)
            previous_web_actions.extend([api_action])
            function_call = format_function("browser", {"code": api_action})
            return {"from": "function_call", "value": f"{thought}{function_call}"}

        # try to directly get the browsergym_id from the event kwargs
        browsergym_id = raw_arguments.get("bid", None)
        if not browsergym_id:
            browsergym_id = raw_arguments.get("element_id", None)
        # this gets the browsergym_id of the element that the user is interacting with
        # the latest(last seen) html's obs is updated whenever build_axtree is called
        # the latest obs is used to get the browsergym_id
        if not browsergym_id:
            event_xpath = raw_arguments.get("xpath", None)
            if event_xpath:
                browsergym_id = get_generate_axtree().get_bid(id, event_xpath, "all")
                if not browsergym_id:
                    browsergym_id = json.dumps(event_xpath)
        # for tool calls that are not browser based since there is no browsergym_id
        # and tool calls that are specified as non-web
        # these should all be dataset specific apis
        if (not browsergym_id or not is_web) and function_name in api_sigs:
            if not api_env:
                # Default to 'execute_ipython_cell' if api_env is not specified
                api_env = "execute_ipython_cell"
            if not verify_args(
                api_sigs[function_name]["required"], api_sigs[function_name]["optional"], arguments
            ):
                if thought:
                    return {"from": "gpt", "value": escape_function_call_patterns(thought.strip())}
                raise ValueError(f"Function call with wrong argument: {event}")
            api_action = format_python_call(function_name, arguments)
            function_call = format_function(
                api_env, {function_args.get(api_env, "code"): api_action}
            )
            return {"from": "function_call", "value": f"{thought}{function_call}"}

        api_env = "browser"
        if not browsergym_id:
            if thought:
                return {"from": "gpt", "value": escape_function_call_patterns(thought.strip())}
            raise ValueError(f"Undefined API or missing browser element identifier: {event}")
        if not browsergym_id[0] == browsergym_id[-1] == '"':
            browsergym_id = json.dumps(browsergym_id)
        PREV_BID = browsergym_id
        # for apis that are browser based but are not OH default browser apis
        # these should all be dataset specific apis
        if function_name in api_sigs:
            browser_arguments = dict(raw_arguments)
            if "bid" in api_sigs[function_name]["required"] and browsergym_id:
                browser_arguments["bid"] = browsergym_id
                browser_arguments.pop("xpath", None)
                browser_arguments.pop("element_id", None)
                browser_arguments.pop("id", None)
            if not verify_args(
                api_sigs[function_name]["required"],
                api_sigs[function_name]["optional"],
                browser_arguments,
            ):
                if thought:
                    return {"from": "gpt", "value": escape_function_call_patterns(thought.strip())}
                raise ValueError(f"Function call with wrong argument: {event}")
            api_action = format_python_call(function_name, browser_arguments)
            function_call = format_function(
                api_env, {function_args.get(api_env, "code"): api_action}
            )
            return {"from": "function_call", "value": f"{thought}{function_call}"}

        # for tool calls that are browser based and need bid
        api_args = browser_default_apis[function_name]
        arguments = dict(raw_arguments)
        if browsergym_id:
            arguments["bid"] = browsergym_id
            arguments.pop("xpath", None)
            arguments.pop("element_id", None)
            arguments.pop("id", None)

        # to handle mismatching "bid" and "id" arguments
        if "bid" not in arguments:
            if "id" in arguments:
                arguments["bid"] = arguments.pop("id")
                PREV_BID = arguments["bid"]
        if not verify_args(api_args["required"], api_args["optional"], arguments):
            raise ValueError(f"Function call with wrong argument: {event}")
        api_action = format_python_call(function_name, arguments)
        previous_web_actions.extend([api_action])
        function_call = format_function(api_env, {function_args.get(api_env, "code"): api_action})
        return {"from": "function_call", "value": f"{thought}{function_call}"}

    if isinstance(event, CodeAction):
        thought = action_text_prefix(event)
        function_name = action_function.get(event.language, f"execute_{event.language}")
        code_content = event.content
        if function_name not in openhands_v0_default_tools:
            languages.append(event.language)
            function_name = "execute_ipython_cell"
            code_content = f'{event.language}("{code_content}")'
        arg = function_args.get(function_name, "code")
        arguments = {arg: code_content}
        if function_name == "execute_bash" and event.is_input:
            arguments["is_input"] = "true"
        code_action = format_function(function_name, arguments)
        return {"from": "function_call", "value": f"{thought}{code_action}"}

    elif isinstance(event, MessageAction):
        thought = action_text_prefix(event)
        if contains_function_call_pattern(event.content):
            return {"from": "function_call", "value": f"{thought}{event.content}"}
        if "<finish>" in event.content and "</finish>" in event.content:
            match = re.search(r"<finish>(.*?)</finish>", event.content, re.DOTALL)
            content = match.group(1).strip()
            finish_function_call = format_function(
                "finish", {"message": content, "task_completed": "true"}
            )
            return {"from": "function_call", "value": f"{thought}{finish_function_call}"}
        return {"from": "gpt", "value": escape_function_call_patterns(f"{thought}{event.content}")}

    elif isinstance(event, TextObservation):
        if event.source == "user":
            event.source = "human"

        elif event.source == "agent":
            event.source = "gpt"

        elif event.source == "environment":
            event.source = "observation"

        else:
            raise ValueError(f"Wrong event source: {event.source}")
        return {"from": event.source, "value": escape_function_call_patterns(event.content)}

    elif hasattr(event, "__class__") and event.__class__.__name__ == "ImageObservation":
        # Handle ImageObservation
        annotations_text = ""
        if hasattr(event, "annotations") and event.annotations:
            annotations = []
            for annotation in event.annotations:
                if hasattr(annotation, "text") and annotation.text:
                    annotations.append(f"{annotation.text} ({annotation.element_type})")
            if annotations:
                annotations_text = "Elements detected: " + ", ".join(annotations)

        image_path = getattr(event, "content", "unknown_image_path")
        return {
            "from": "observation",
            "value": escape_function_call_patterns(f"[Image: {image_path}]\n{annotations_text}"),
        }

    else:
        raise ValueError(f"Unknown event type: {type(event)}\n{event}")


def follows_terminal_batch(events, index: int) -> bool:
    """Was a terminal command followed by finish in the same JSON response?"""
    if index < 2:
        return False
    command, finish = events[index - 2 : index]
    return (
        isinstance(command, CodeAction)
        and command.language == "bash"
        and command.batch_id is not None
        and isinstance(finish, MessageAction)
        and finish.batch_id == command.batch_id
    )


def process_row(line, is_web, api_env, api_tool_description, api_sigs):
    trajectory = load_trajectory(line)
    id = trajectory.id
    events = trajectory.content
    if trajectory.available_apis is not None:
        try:
            exclude_apis = browser_default_apis if is_web else {}
            api_tool_description, api_sigs = get_api_tool_description(
                dataset,
                exclude_apis,
                api_env,
                include_apis=trajectory.available_apis,
            )
        except Exception as e:
            print(e, file=sys.stderr)
            return None
    conversations = []
    previous_web_actions = []
    languages = []
    for i in range(len(events)):
        event = events[i]
        try:
            message = standardized_event_to_openhands_v0_message(
                id, event, previous_web_actions, is_web, api_env, api_sigs, languages
            )
            if not message:
                return None
            if len(conversations) == 0:
                conversations.extend([message])
                continue

            # Combine consecutive user message and web observation
            if conversations[-1]["from"] == "human" and isinstance(event, WebObservation):
                conversations[-1]["value"] += "\n\n" + message["value"]
                continue

            # Match observations to function_calls
            if conversations[-1]["from"] == "function_call" and isinstance(event, TextObservation):
                function_name = extract_function_call(conversations[-1]["value"])
                # Unlinked terminal output belongs to the command, not the completion signal.
                if (
                    function_name == "finish"
                    and message["from"] == "human"
                    and event.tool_call_id is None
                    and "New Terminal Output:" in event.content
                    and follows_terminal_batch(events, i)
                ):
                    function_name = "execute_bash"
                message["from"] = "observation"
                if function_name:
                    message["value"] = ensure_execution_result_prefix(
                        message["value"], function_name
                    )

            conversations.extend([message])

        except Exception as e:
            traceback.print_exc()
            print(e, file=sys.stderr)
            return None
    return {
        "id": trajectory.id,
        "conversations": to_hf_messages(conversations),
        "system": get_system_message(codeact_enable_browsing=is_web),
    }


def process_line(line, is_web, api_env):
    exclude_apis = browser_default_apis if is_web else {}
    api_tool_description, api_sigs = get_api_tool_description(dataset, exclude_apis, api_env)
    output_line = process_row(
        line,
        is_web=is_web,
        api_env=api_env,
        api_tool_description=api_tool_description,
        api_sigs=api_sigs,
    )
    output_line = json.dumps(output_line)
    # if output_line:
    #     # print("Successfully processed line", file=sys.stderr)
    #     with open(f"datasets/{dataset}/full_sft_openhands_v0.jsonl", "a") as f:
    #         try:
    #             f.write(json.dumps(output_line) + "\n")
    #         except Exception as e:
    #             traceback.print_exc()
    #             print(e)
    #             continue
    return output_line


# Keep the old main function for backward compatibility
def main_with_args(line, is_web, api_env):
    return process_line(line, is_web, api_env)


def main():
    parser = argparse.ArgumentParser(description="Convert standardized data to SFT format")
    parser.add_argument(
        "--is_web",
        type=str,
        choices=["yes", "no"],
        help="Does the dataset contain web api",
        required=True,
        default="no",
    )
    parser.add_argument(
        "--api_env",
        type=str,
        choices=list(openhands_v0_default_tools.keys()) + [None],
        help="The environment in which the APIs are pre-defined",
        default=None,
    )
    args = parser.parse_args()
    args.is_web = args.is_web == "yes"
    for line in sys.stdin:
        out = main_with_args(line, args.is_web, args.api_env)
        if out:
            print(out)


if __name__ == "__main__":
    main()
