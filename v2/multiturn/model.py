"""The model under test and the simulated user's model, behind one small sampling interface.

``TinkerModel`` sends token ids to a Tinker sampling client, one reply per request, under a
semaphore shared by everything in the run so the agent never has more than four requests in
flight. ``ScriptedModel`` replays turns written with the official renderer, for tests and
``--mock`` runs.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any

from turns import V1_DIR  # noqa: F401  (puts v1 on the path)

from budget import Usage  # noqa: E402
from render import END_SAMPLING, load_renderer  # noqa: E402
from sample import with_retries  # noqa: E402

MAX_TOKENS = 2000


@dataclass
class Sampled:
    tokens: list[int]
    stop_type: str
    prompt_tokens: int
    started: float
    finished: float


def derived_seed(*parts: Any) -> int:
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode()).hexdigest()
    return int(digest[:8], 16)


class TinkerModel:
    def __init__(self, client: Any, gate: asyncio.Semaphore, *, temperature: float = 1.0,
                 max_tokens: int = MAX_TOKENS) -> None:  # fmt: skip
        self.client = client
        self.gate = gate
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.usage = Usage()

    async def sample(self, prompt: list[int], seed: int, max_tokens: int | None = None) -> Sampled:
        import tinker

        params = tinker.SamplingParams(
            max_tokens=max_tokens or self.max_tokens,
            temperature=self.temperature,
            stop=[END_SAMPLING],
            seed=seed,
        )
        model_input = tinker.ModelInput.from_ints(prompt)
        started = time.time()
        async with self.gate:
            reply = await with_retries(
                lambda: self.client.sample(
                    prompt=model_input, num_samples=1, sampling_params=params
                )
            )
        sequence = reply.sequences[0]
        tokens = [int(token) for token in sequence.tokens]
        self.usage += Usage(prefill=len(prompt), sampled=len(tokens))
        stop_type = str(sequence.stop_reason).rsplit(".", 1)[-1].lower()
        return Sampled(tokens, stop_type, len(prompt), started, time.time())


# --- scripted turns, for tests and --mock --------------------------------------------------


def scripted_turn(spec: dict) -> list[int]:
    """A turn as the renderer writes it, without its end-of-turn token (as Tinker returns it).

    spec keys: ``thinking`` (str), ``text`` (str), ``calls`` (list of (name, arguments)).
    """
    from tinker_cookbook.renderers import Message, TextPart, ThinkingPart, ToolCall

    renderer, _tokenizer = load_renderer()
    content: list[Any] = []
    if spec.get("thinking"):
        content.append(ThinkingPart(type="thinking", thinking=spec["thinking"]))
    if spec.get("text"):
        content.append(TextPart(type="text", text=spec["text"]))
    calls = [
        ToolCall(function=ToolCall.FunctionBody(name=name, arguments=json.dumps(arguments)))
        for name, arguments in spec.get("calls", [])
    ]
    user = Message(role="user", content="Hi")
    assistant = Message(role="assistant", content=content)
    if calls:
        assistant["tool_calls"] = calls
    prompt_length = len(renderer.build_generation_prompt([user]).to_ints())
    turn = renderer.build_supervised_example([user, assistant])[0].to_ints()[prompt_length:]
    if spec.get("truncate"):
        return turn[: spec["truncate"]]
    return turn[:-1]


class ScriptedModel:
    """Plays a fixed list of turn specs in order; a callable spec sees the prompt first."""

    def __init__(self, specs: list[Any]) -> None:
        self.specs = list(specs)
        self.prompts: list[list[int]] = []
        self.usage = Usage()

    async def sample(self, prompt: list[int], seed: int, max_tokens: int | None = None) -> Sampled:
        self.prompts.append(list(prompt))
        spec = self.specs.pop(0) if self.specs else {"text": "Done."}
        if callable(spec):
            spec = spec(prompt)
        tokens = scripted_turn(spec)
        stop_type = "length" if spec.get("truncate") else "stop"
        now = time.time()
        return Sampled(tokens, stop_type, len(prompt), now, now)


MOCK_LEAD_IN = "Happy to help. Let me get a few details first."
MOCK_DRAFT = "Subject: Update\n\n" + "Here is the full draft you asked for, with every detail. " * 9


def _mock_dialogue_spec(rng: Any) -> dict:
    question = {"id": "q1", "header": "Details", "question": "Which report is it?",
                "options": [{"label": "Q3", "description": "The quarterly one"}]}  # fmt: skip
    return rng.choice([
        {"thinking": "Vague. I'll use ask_user.", "text": MOCK_LEAD_IN},
        {"thinking": "Vague. I'll use ask_user.", "calls": [("ask_user", {"questions": [question]})]},
        {"thinking": "I can ask in text.", "text": "Sure. When was it due?"},
        {"thinking": "I can draft this.", "text": MOCK_DRAFT},
    ])  # fmt: skip


def _mock_agent_spec(rng: Any) -> dict:
    return rng.choice([
        {"thinking": "Look around first.", "calls": [("list_dir", {"path": "."})]},
        {"thinking": "Run the tests.", "calls": [("run_tests", {})]},
        {"thinking": "Read the readme.", "calls": [("read_file", {"path": "README.md"})]},
        {"thinking": "I will call read_file next.", "text": "Let me read the file."},
        {"thinking": "Done.", "text": "I fixed it. The owner is the Ledger team on port 9402."},
    ])  # fmt: skip


class MockPolicyModel:
    """A seeded random policy for ``--mock`` runs: it reads which tools the prompt declares and
    picks a canned turn. Its numbers mean nothing; it exercises the whole pipeline offline."""

    def __init__(self) -> None:
        self.usage = Usage()

    async def sample(self, prompt: list[int], seed: int, max_tokens: int | None = None) -> Sampled:
        import random

        _renderer, tokenizer = load_renderer()
        rng = random.Random(seed)
        declared = tokenizer.decode(prompt)
        spec = _mock_dialogue_spec(rng) if '"ask_user"' in declared else _mock_agent_spec(rng)
        tokens = scripted_turn(spec)
        self.usage += Usage(prefill=len(prompt), sampled=len(tokens))
        now = time.time()
        return Sampled(tokens, "stop", len(prompt), now, now)
