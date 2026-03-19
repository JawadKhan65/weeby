from colorama import Fore, Style, init as colorama_init
from typing import Any
import json

colorama_init(autoreset=True)


def _stringify_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, dict)):
        try:
            return json.dumps(content, indent=2, ensure_ascii=True)
        except TypeError:
            return str(content)
    return str(content)


def _print_divider() -> None:
    print(Fore.CYAN + "-" * 70)


def _print_message(msg: Any, idx: int) -> None:
    msg_type = msg.__class__.__name__
    role_color = Fore.WHITE
    role_label = msg_type

    if msg_type == "HumanMessage":
        role_color = Fore.YELLOW
        role_label = "Human"
    elif msg_type == "AIMessage":
        role_color = Fore.GREEN
        role_label = "AI"
    elif msg_type == "ToolMessage":
        role_color = Fore.MAGENTA
        role_label = "Tool"

    print(role_color + f"[{idx}] {role_label}")

    content = _stringify_content(getattr(msg, "content", ""))
    if content:
        print(Style.BRIGHT + "Content:" + Style.RESET_ALL)
        print(content)

    tool_calls = getattr(msg, "tool_calls", None)
    if tool_calls:
        print(Style.BRIGHT + "Tool Calls:" + Style.RESET_ALL)
        print(json.dumps(tool_calls, indent=2, ensure_ascii=True))

    additional_kwargs = getattr(msg, "additional_kwargs", None)
    if isinstance(additional_kwargs, dict) and additional_kwargs:
        reasoning = additional_kwargs.get("reasoning_content")
        if reasoning:
            print(Style.BRIGHT + "Reasoning (model):" + Style.RESET_ALL)
            print(str(reasoning).strip())


def print_agent_result(result: Any) -> None:
    _print_divider()
    print(Fore.CYAN + Style.BRIGHT + "Agent Trace")

    if not isinstance(result, dict):
        print(Fore.RED + "Unexpected result type:", type(result).__name__)
        print(_stringify_content(result))
        _print_divider()
        return

    messages = result.get("messages", [])
    if not isinstance(messages, list) or not messages:
        print(Fore.RED + "No messages found in result.")
        print(_stringify_content(result))
        _print_divider()
        return

    for idx, msg in enumerate(messages, start=1):
        _print_message(msg, idx)
        _print_divider()
