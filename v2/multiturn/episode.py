"""One episode: sample a turn, let the environment answer it, append both, repeat.

The environment is a simulated user (dialogues) or a fake repository (agent tasks). It decides
what follows each turn and when the episode is over. This module records every turn and the
metrics that do not depend on the environment: plan-then-stop at any turn, invalid calls and
repeated identical calls.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Protocol

from turns import Turn, decode, followup_tokens, parse_turn

LOOP_REPEATS = 3


@dataclass
class Reply:
    messages: list[dict]  # tool results and/or one user message, appended after the turn
    done: bool = False
    reason: str = ""
    note: dict[str, Any] = field(default_factory=dict)  # what the environment did, for the log


class Environment(Protocol):
    scenario_id: str
    tools: list[dict]

    def prompt(self) -> list[int]: ...

    async def respond(self, turn: Turn, turn_index: int) -> Reply: ...

    def summary(self) -> dict[str, Any]: ...


def turn_row(meta: dict, index: int, sampled: Any, turn: Turn, reply: Reply) -> dict:
    return {
        **meta,
        "turn": index,
        "prompt_tokens": sampled.prompt_tokens,
        "tokens": sampled.tokens,
        "stop_type": sampled.stop_type,
        "text": decode(sampled.tokens),
        "ended": turn.ended,
        "outcome": turn.outcome,
        "visible": turn.visible,
        "thinking": turn.thinking,
        "calls": [vars(call) for call in turn.calls],
        "strict_stop": bool(turn.label.get("strict_stop")),
        "short_no_call": turn.short_no_call,
        "vague_no_call": bool(turn.label.get("vague_no_call")),
        "planned_in_reasoning": bool(turn.label.get("planned_in_reasoning")),
        "reply_messages": reply.messages,
        "reply_note": reply.note,
        "done": reply.done,
        "started": sampled.started,
        "finished": sampled.finished,
    }


def call_metrics(turns: list[Turn]) -> dict[str, Any]:
    calls = [call for turn in turns for call in turn.calls]
    counts = Counter(call.signature() for call in calls)
    max_repeat = max(counts.values(), default=0)
    return {
        "calls": len(calls),
        "invalid_calls": sum(not call.valid for call in calls),
        "repeated_calls": len(calls) - len(counts),
        "max_repeat": max_repeat,
        "loop": max_repeat >= LOOP_REPEATS,
    }


def stop_metrics(turns: list[Turn], delivered: set[int]) -> dict[str, Any]:
    """Stops by v1's labels, leaving out a turn the environment took as the finished deliverable
    (a short draft is not a lead-in). ``pts_turns_v1`` keeps the raw label."""
    raw = [index for index, turn in enumerate(turns) if turn.plan_then_stop]
    pts_turns = [index for index in raw if index not in delivered]

    def flagged(key: str) -> list[int]:
        return [i for i, turn in enumerate(turns) if turn.label.get(key) and i not in delivered]

    strict, short, vague = flagged("strict_stop"), flagged("short_no_call"), flagged("vague_no_call")
    return {
        "pts_any": bool(pts_turns),
        "pts_turns": pts_turns,
        "pts_turns_v1": raw,
        "first_pts_turn": pts_turns[0] if pts_turns else None,
        "strict_stop_any": bool(strict),
        "strict_stop_turns": strict,
        "short_no_call_turns": short,
        "vague_no_call_any": bool(vague),
        "vague_no_call_turns": vague,
        "outcomes": [turn.outcome for turn in turns],
    }


async def run_episode(
    model: Any, env: Environment, meta: dict, *, max_turns: int, seed: int
) -> tuple[list[dict], dict]:
    """Play one episode; return its turn rows and its summary row."""
    prompt = env.prompt()
    turns: list[Turn] = []
    rows: list[dict] = []
    delivered: set[int] = set()
    end_reason = "turn_cap"
    started = time.time()
    for index in range(max_turns):
        sampled = await model.sample(prompt, seed + index)
        turn = parse_turn(sampled.tokens, sampled.stop_type, env.tools, env.scenario_id)
        turns.append(turn)
        reply = await _respond(env, turn, index)
        rows.append(turn_row(meta, index, sampled, turn, reply))
        if reply.done:
            end_reason = reply.reason
            if reply.reason in ("delivered", "solved") and not turn.calls:
                delivered.add(index)
            break
        prompt = [*prompt, *turn.tokens, *followup_tokens(reply.messages)]
    summary = {
        **meta,
        "turns": len(turns),
        "end_reason": end_reason,
        "final_prompt_tokens": len(prompt),
        "started": started,
        "finished": time.time(),
        **stop_metrics(turns, delivered),
        **call_metrics(turns),
        **env.summary(),
    }
    return rows, summary


async def _respond(env: Environment, turn: Turn, index: int) -> Reply:
    if not turn.ended:
        return Reply([], done=True, reason="truncated")
    return await env.respond(turn, index)
