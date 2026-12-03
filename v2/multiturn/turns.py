"""Token-level pieces of a multi-turn episode, built on v1's renderer and labeller.

A conversation is kept as one growing list of token ids. Each sampled turn is appended verbatim
(thinking included, closed with the end-of-turn token), and the replies to it, tool results or a
user message, are appended in the form tml_v0 renders them:

    <|message_tool|>read_file<|content_text|>...<|end_message|>
    <|message_user|><|content_text|>...<|end_message|>

So the model always sees its own earlier turns exactly as it wrote them, which is also how the
renderer writes an assistant message with thinking into a history.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

V1_DIR = Path(__file__).resolve().parents[2]
if str(V1_DIR) not in sys.path:
    sys.path.append(str(V1_DIR))

from cases import Case  # noqa: E402
from label import label_row  # noqa: E402
from render import INVOKE_TOOL_JSON, close_turn, load_renderer  # noqa: E402
from reuse import LEAD_IN_MAX_CHARS  # noqa: E402

DEFAULT_EFFORT = 0.9
CALL_HEADER = re.compile(r"<\|message_model\|>([^<]*)<\|content_invoke_tool_json\|>")
JSON_TYPES: dict[str, type] = {
    "string": str,
    "integer": int,
    "number": (int, float),  # type: ignore[dict-item]
    "boolean": bool,
    "array": list,
    "object": dict,
}


@dataclass
class Call:
    name: str
    arguments: Any  # a dict when the JSON parsed, otherwise None
    valid: bool  # a declared tool with arguments that fit its schema
    error: str = ""

    def signature(self) -> str:
        return f"{self.name}:{json.dumps(self.arguments, sort_keys=True)}"


@dataclass
class Turn:
    tokens: list[int]  # the turn closed with the end-of-turn token when the model ended it
    ended: bool
    outcome: str  # one of v1's OUTCOMES
    visible: str
    thinking: str
    calls: list[Call] = field(default_factory=list)
    label: dict[str, Any] = field(default_factory=dict)

    @property
    def plan_then_stop(self) -> bool:
        return self.outcome == "plan_then_stop"

    @property
    def short_no_call(self) -> bool:
        return bool(self.label.get("short_no_call"))


def openai_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": tool} for tool in tools]


def initial_prompt(
    system: str, tools: list[dict], conversation: list[dict], effort: float = DEFAULT_EFFORT
) -> list[int]:
    """The first generation prompt, tools first, as v1's ``prompt_tokens`` renders it."""
    from tml_renderers import chat

    renderer, _tokenizer = load_renderer()
    system_messages = [{"role": "system", "content": system}] if system else []
    messages = chat.MessageList.from_openai_chat_dicts(
        [*system_messages, *conversation], openai_tools(tools) or None
    )
    return renderer.build_generation_prompt(messages, effort=effort).to_ints()


_ANCHOR = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]


def followup_tokens(messages: list[dict]) -> list[int]:
    """Tool results and user messages rendered as they would follow a closed model turn."""
    from tml_renderers import chat

    renderer, _tokenizer = load_renderer()

    def render(items: list[dict]) -> list[int]:
        message_list = chat.MessageList.from_openai_chat_dicts(items, None)
        return renderer.build_generation_prompt(message_list).to_ints()

    anchor = render(_ANCHOR)
    full = render([*_ANCHOR, *messages])
    if full[: len(anchor)] != anchor:
        raise ValueError("the renderer changed the history when messages were added")
    return full[len(anchor) :]


def tool_message(name: str, content: str) -> dict:
    return {"role": "tool", "tool_call_id": f"call_{name}", "name": name, "content": content}


def user_message(content: str) -> dict:
    return {"role": "user", "content": content}


def fits_schema(arguments: Any, parameters: dict) -> bool:
    if not isinstance(arguments, dict):
        return False
    if any(name not in arguments for name in parameters.get("required", [])):
        return False
    properties = parameters.get("properties", {})
    for name, value in arguments.items():
        expected = JSON_TYPES.get(properties.get(name, {}).get("type", ""))
        if expected is None:
            continue
        if not isinstance(value, expected) or (expected is not bool and isinstance(value, bool)):
            return False
    return True


def _parsed_calls(message: dict, tools: list[dict]) -> list[Call]:
    by_name = {tool["name"]: tool for tool in tools}
    calls = []
    for tool_call in message.get("tool_calls") or []:
        name = tool_call.function.name
        try:
            arguments = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError:
            calls.append(Call(name, None, False, "arguments are not JSON"))
            continue
        if name not in by_name:
            calls.append(Call(name, arguments, False, f"unknown tool {name}"))
        elif not fits_schema(arguments, by_name[name]["parameters"]):
            calls.append(Call(name, arguments, False, "arguments do not fit the schema"))
        else:
            calls.append(Call(name, arguments, True))
    return calls


def _malformed_calls(raw_text: str) -> list[Call]:
    names = CALL_HEADER.findall(raw_text)
    return [Call(name.strip() or "unknown", None, False, "the call did not parse") for name in names]


def parse_turn(tokens: list[int], stop_type: str, tools: list[dict], scenario_id: str) -> Turn:
    """Label one sampled turn with v1's labeller and pull out every call it made."""
    renderer, _tokenizer = load_renderer()
    case = Case(scenario_id, "multiturn", "multiturn", "either", tools, [], 1)
    row = {"case": scenario_id, "key": scenario_id, "sample": 0, "temperature": 1.0,
           "tokens": tokens, "stop_type": stop_type}  # fmt: skip
    label = label_row(case, row)
    closed, ended = close_turn(tokens, stop_type)
    message, _termination = renderer.parse_response(closed)
    content = message.get("content", "")
    if isinstance(content, str) and INVOKE_TOOL_JSON in closed:
        calls = _malformed_calls(content)
    else:
        calls = _parsed_calls(message, tools)
    label = {key: value for key, value in label.items() if key != "turn"}
    outcome = label["outcome"]
    if calls and outcome not in ("tool_call", "invalid_tool_call"):
        outcome = label["outcome"] = "invalid_tool_call"  # a call the v1 scorer could not see
    visible = "" if isinstance(content, str) and calls else label.get("visible", "")
    return Turn(closed, ended, outcome, visible, _thinking(content), calls, label)


def _thinking(content: Any) -> str:
    if isinstance(content, str):
        return ""
    return "".join(part.get("thinking", "") for part in content if part.get("type") == "thinking")


def is_long_text(visible: str) -> bool:
    return len(visible) > LEAD_IN_MAX_CHARS


def decode(tokens: list[int]) -> str:
    _renderer, tokenizer = load_renderer()
    return tokenizer.decode(tokens)
