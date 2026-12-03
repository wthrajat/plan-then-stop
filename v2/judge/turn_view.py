"""Decode one sampled turn into the parts a rater reads: thinking, visible text, calls, shape.

The shape is one letter per block, as in v1's notebook: ``T`` thinking, ``X`` text, ``C`` tool
call, then ``$`` when the model ended the turn. A turn cut by the token cap has no ``$``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

V1 = Path(__file__).resolve().parents[2]
if str(V1) not in sys.path:
    sys.path.insert(0, str(V1))

from render import (  # noqa: E402
    CONTENT_TEXT,
    CONTENT_THINKING,
    END_SAMPLING,
    INVOKE_TOOL_JSON,
    MESSAGE_MODEL,
    close_turn,
    load_renderer,
)


def block_shape(turn: list[int], ended: bool) -> str:
    letters = []
    for index, token in enumerate(turn[:-1]):
        if token != MESSAGE_MODEL:
            continue
        opener = turn[index + 1]
        if opener == CONTENT_THINKING:
            letters.append("T")
        elif opener == CONTENT_TEXT:
            letters.append("X")
        else:
            letters.append("C")
    return "".join(letters) + ("$" if ended else "")


def _calls(message: dict) -> list[dict]:
    calls = []
    for call in message.get("tool_calls") or []:
        try:
            arguments = json.loads(call.function.arguments)
        except json.JSONDecodeError:
            arguments = None
        calls.append({"name": call.function.name, "arguments": arguments})
    for raw in message.get("unparsed_tool_calls") or []:
        calls.append({"name": "", "arguments": None, "unparsed": str(raw)[:300]})
    return calls


def _parts(message: dict, kind: str, field: str) -> list[str]:
    content = message.get("content", "")
    if isinstance(content, str):
        return [content] if kind == "text" and content else []
    return [part.get(field, "") for part in content if part.get("type") == kind]


def view_turn(tokens: list[int], stop_type: str) -> dict:
    """The decoded parts of one sampled turn."""
    renderer, _tokenizer = load_renderer()
    turn, ended = close_turn(tokens, stop_type)
    message, _termination = renderer.parse_response(turn)
    texts = _parts(message, "text", "text")
    thoughts = _parts(message, "thinking", "thinking")
    return {
        "thinking": "\n\n".join(thoughts),
        "visible": "".join(texts),
        "text_blocks": texts,
        "calls": _calls(message),
        "shape": block_shape(turn, ended),
        "ended": ended,
        "has_invoke": INVOKE_TOOL_JSON in turn,
        "output_tokens": len(turn) - (1 if turn and turn[-1] == END_SAMPLING else 0),
    }
