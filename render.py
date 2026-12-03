"""Prompt rendering and turn surgery with the official tml_renderers renderer.

Prompts go through ``MessageList.from_openai_chat_dicts``, so the tool declaration comes first,
as in the Hugging Face chat template and the vLLM and SGLang servers.

A sampled turn is a run of blocks, each ``<|message_model|> ... <|end_message|>``, closed by
``<|content_model_end_sampling|>``. Whether the model stops or opens another block is decided
by the single token after a block's ``<|end_message|>``. That token is the decision point.
"""

from __future__ import annotations

import functools
import json
from typing import Any

from cases import ORDERS, Case

MODEL = "thinkingmachines/Inkling-2-Mini"
MESSAGE_MODEL = 200001
CONTENT_TEXT = 200004
END_SAMPLING = 200006
CONTENT_THINKING = 200008
END_MESSAGE = 200010
INVOKE_TOOL_JSON = 200049
SPECIAL_TOKENS = {
    MESSAGE_MODEL: "<|message_model|>",
    CONTENT_TEXT: "<|content_text|>",
    END_SAMPLING: "<|content_model_end_sampling|>",
    CONTENT_THINKING: "<|content_thinking|>",
    END_MESSAGE: "<|end_message|>",
    INVOKE_TOOL_JSON: "<|content_invoke_tool_json|>",
}
CLEAN_STOPS = {"eos", "word", "stop"}


@functools.cache
def load_renderer() -> tuple[Any, Any]:
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(MODEL)
    renderer = get_renderer("tml_v0", tokenizer)
    if renderer.get_stop_sequences() != [END_SAMPLING]:
        raise SystemExit(f"unexpected stop tokens: {renderer.get_stop_sequences()}")
    for token, text in SPECIAL_TOKENS.items():
        if tokenizer.decode([token]) != text:
            raise SystemExit(f"token {token} is not {text}; the tokenizer has changed")
    return renderer, tokenizer


def openai_tools(case: Case) -> list[dict]:
    return [{"type": "function", "function": tool} for tool in case.tools]


def _system_first(case: Case, system: list[dict]) -> list[dict]:
    """The same messages with the tool declaration after the system message."""
    declaration = json.dumps(openai_tools(case), separators=(",", ":"))
    declare = {"role": "tool_declare", "content": declaration}
    return [*system, declare, *case.conversation]


def prompt_tokens(case: Case) -> list[int]:
    """The generation prompt for a case as token ids. Tools come first unless the case says so."""
    from tml_renderers import chat

    renderer, _tokenizer = load_renderer()
    if case.order not in ORDERS:
        raise ValueError(f"{case.case_id}: unknown order {case.order}")
    system = [{"role": "system", "content": case.system}] if case.system else []
    if case.order == "system_first" and case.tools and system:
        messages: Any = _system_first(case, system)
    else:
        messages = chat.MessageList.from_openai_chat_dicts(
            [*system, *case.conversation], openai_tools(case) or None
        )
    return renderer.build_generation_prompt(messages, effort=case.effort).to_ints()


def close_turn(tokens: list[int], stop_type: str) -> tuple[list[int], bool]:
    """Return the sampled turn up to its end-of-turn token, and whether the model ended it."""
    if END_SAMPLING in tokens:
        return tokens[: tokens.index(END_SAMPLING) + 1], True
    if stop_type in CLEAN_STOPS:
        return [*tokens, END_SAMPLING], True
    return list(tokens), False


def decision_prefix(turn: list[int]) -> list[int] | None:
    """A finished turn without its end-of-turn token; None unless a whole block comes before it."""
    if len(turn) < 2 or turn[-1] != END_SAMPLING or turn[-2] != END_MESSAGE:
        return None
    return turn[:-1]


def call_header(turn: list[int]) -> list[int] | None:
    """The tokens that open the first tool call, from its block start to its invoke marker."""
    if INVOKE_TOOL_JSON not in turn:
        return None
    end = turn.index(INVOKE_TOOL_JSON)
    starts = [index for index in range(end) if turn[index] == MESSAGE_MODEL]
    if not starts:
        return None
    return turn[starts[-1] : end + 1]


@functools.cache
def call_header_for(tool_name: str) -> tuple[int, ...]:
    """The call header the renderer writes for a tool name."""
    from tinker_cookbook.renderers import Message, ToolCall

    renderer, _tokenizer = load_renderer()
    call = ToolCall(function=ToolCall.FunctionBody(name=tool_name, arguments=json.dumps({})))
    user = Message(role="user", content="Hi")
    assistant = Message(role="assistant", content="", tool_calls=[call])
    prompt_length = len(renderer.build_generation_prompt([user]).to_ints())
    turn = renderer.build_supervised_example([user, assistant])[0].to_ints()[prompt_length:]
    header = call_header(turn)
    if header is None:
        raise ValueError(f"the renderer wrote no call header for {tool_name}")
    return tuple(header)


def opens_with_call(continuation: list[int]) -> bool:
    """True when a continuation sampled after ``<|message_model|>`` goes straight to a call."""
    if INVOKE_TOOL_JSON not in continuation:
        return False
    before_call = continuation[: continuation.index(INVOKE_TOOL_JSON)]
    return not any(token in SPECIAL_TOKENS for token in before_call)
