"""Stand-ins for the Tinker clients, so every stage can be run end to end without the API.

The sampler writes real token sequences with the official renderer, in fixed proportions. The
numbers it produces mean nothing; it exists to exercise rendering, parsing, labelling, pairing,
the budget guard and the DPO update path.
"""

from __future__ import annotations

import json
import math
import random
import re
from types import SimpleNamespace
from typing import Any

import torch

from render import CONTENT_TEXT, END_SAMPLING, INVOKE_TOOL_JSON, MESSAGE_MODEL, load_renderer

BASE_PROFILE = {
    "tool_call": 0.40,
    "plan_then_stop": 0.25,
    "asked_in_text": 0.05,
    "answered": 0.25,
    "truncated": 0.05,
}
TUNED_PROFILE = {**BASE_PROFILE, "tool_call": 0.63, "plan_then_stop": 0.02}
LEAD_IN = "I can help with that. Let me get a few details first."
EXAMPLE_VALUES = {"string": "example", "integer": 1, "boolean": True, "object": {}}
TOOL_DECLARATION = re.compile(r"tool_declare<\|content_xml\|>(.*?)<\|end_message\|>", re.DOTALL)


def _declared_tools(prompt_text: str) -> list[dict]:
    match = TOOL_DECLARATION.search(prompt_text)
    return json.loads(match.group(1)) if match else []


def _example_arguments(tool: dict) -> dict:
    parameters = tool["parameters"]
    arguments = {}
    for name in parameters.get("required", []):
        kind = parameters["properties"][name].get("type", "string")
        arguments[name] = (
            [{"id": "1", "question": "Which one?"}] if kind == "array" else EXAMPLE_VALUES[kind]
        )
    return arguments


def _assistant_message(kind: str, tool: dict | None) -> Any:
    from tinker_cookbook.renderers import Message, TextPart, ThinkingPart, ToolCall

    name = tool["name"] if tool else "no tool"
    plan = ThinkingPart(type="thinking", thinking=f"The request is vague; {name} fits.")
    direct = ThinkingPart(type="thinking", thinking="This can be answered directly.")
    essay = TextPart(type="text", text="Subject: Report update. " * 30)
    if tool is None or kind in ("answered", "truncated"):
        return Message(role="assistant", content=[direct, essay])
    if kind == "plan_then_stop":
        return Message(role="assistant", content=[plan, TextPart(type="text", text=LEAD_IN)])
    if kind == "asked_in_text":
        question = TextPart(type="text", text="Sure. Which report is it, and when was it due?")
        return Message(role="assistant", content=[plan, question])
    arguments = json.dumps(_example_arguments(tool))
    call = ToolCall(function=ToolCall.FunctionBody(name=name, arguments=arguments))
    content = [] if kind == "call_only" else [plan]
    return Message(role="assistant", content=content, tool_calls=[call])


def _turn(kind: str, tool: dict | None) -> list[int]:
    from tinker_cookbook.renderers import Message

    renderer, _tokenizer = load_renderer()
    user = Message(role="user", content="Hi")
    prompt_length = len(renderer.build_generation_prompt([user]).to_ints())
    example = renderer.build_supervised_example([user, _assistant_message(kind, tool)])
    return example[0].to_ints()[prompt_length:]


def _sequence(tokens: list[int], stop_reason: str) -> SimpleNamespace:
    return SimpleNamespace(tokens=tokens, stop_reason=stop_reason)


class MockSampler:
    def __init__(self, profile: dict[str, float], *, rescue_rate: float = 0.7, seed: int = 0):
        self.profile = profile
        self.rescue_rate = rescue_rate
        self.random = random.Random(seed)
        self.end_of_turn = {"planned": 0.6, "other": 0.97}
        if profile is TUNED_PROFILE:
            self.end_of_turn = {"planned": 0.05, "other": 0.95}

    def _fresh_turn(self, tools: list[dict]) -> SimpleNamespace:
        kinds, weights = zip(*self.profile.items())
        kind = self.random.choices(kinds, weights)[0]
        tool = self.random.choice(tools) if tools else None
        turn = _turn(kind, tool)
        if kind == "truncated":
            return _sequence(turn[:-5], "length")
        return _sequence(turn[:-1], "stop")

    def _continuation(self, tools: list[dict]) -> SimpleNamespace:
        kind = "call_only" if self.random.random() < self.rescue_rate else "answered"
        turn = _turn(kind, self.random.choice(tools))
        first_block = turn.index(MESSAGE_MODEL) + 1
        return _sequence(turn[first_block:-1], "stop")

    def _call_arguments(self, tools: list[dict]) -> SimpleNamespace:
        """What follows a forced call header: the arguments and the end of the block."""
        turn = _turn("call_only", tools[0])
        return _sequence(turn[turn.index(INVOKE_TOOL_JSON) + 1 : -1], "stop")

    async def sample(
        self, prompt: Any, num_samples: int, sampling_params: Any, **options: Any
    ) -> SimpleNamespace:
        _renderer, tokenizer = load_renderer()
        tokens = prompt.to_ints()
        if options.get("topk_prompt_logprobs"):
            return _top_tokens_reply(tokens)
        tools = _declared_tools(tokenizer.decode(tokens))
        make = self._fresh_turn
        if tokens[-1] == MESSAGE_MODEL:
            make = self._continuation
        if tokens[-1] == INVOKE_TOOL_JSON:
            make = self._call_arguments
        return SimpleNamespace(sequences=[make(tools) for _ in range(num_samples)])

    async def compute_logprobs(self, prompt: Any, prompt_logprobs_last_n: int | None = None):
        _renderer, tokenizer = load_renderer()
        tokens = prompt.to_ints()
        assert tokens[-1] == END_SAMPLING
        planned = tokenizer.decode(tokens[-40:]).count(LEAD_IN) > 0
        probability = self.end_of_turn["planned" if planned else "other"]
        return [None] * (len(tokens) - 1) + [math.log(probability)]


def _top_tokens_reply(tokens: list[int]) -> SimpleNamespace:
    """A top-k reply in which every position's likeliest token is the one that is there, and
    the token after the prompt would open a text block."""
    in_prompt = [[(token, math.log(0.9))] for token in tokens]
    after_prompt = [[(CONTENT_TEXT, math.log(0.6))]]
    sequence = SimpleNamespace(tokens=[CONTENT_TEXT], topk_logprobs=after_prompt)
    return SimpleNamespace(topk_prompt_logprobs=in_prompt, sequences=[sequence])


class _Done:
    def __init__(self, value: Any) -> None:
        self.value = value

    def result(self) -> Any:
        return self.value

    async def coroutine(self) -> Any:
        return self.value


class MockReference:
    """Reference model for the DPO loop: a fixed log-probability for every token."""

    def compute_logprobs(self, prompt: Any) -> _Done:
        return _Done([None] + [-1.0] * (prompt.length - 1))


class MockTrainer:
    """Runs the client half of ``forward_backward_custom`` and records what it was sent."""

    def __init__(self) -> None:
        self.steps = 0
        self.gradients: list[list[torch.Tensor]] = []

    def forward_backward_custom(self, data: list[Any], loss_fn: Any) -> _Done:
        logprobs = [
            torch.full((len(datum.loss_fn_inputs["target_tokens"].data),), -1.0, requires_grad=True)
            for datum in data
        ]
        loss, metrics = loss_fn(data, logprobs)
        loss.backward()
        self.gradients.append([logprob.grad for logprob in logprobs])
        return _Done(SimpleNamespace(metrics=metrics))

    def optim_step(self, _adam_params: Any) -> _Done:
        self.steps += 1
        return _Done(None)


def run_mock_training(config: Any, steps: int = 2) -> MockTrainer:
    """Push real batches through the cookbook's DPO update with the mock clients."""
    from tinker_cookbook.preference import train_dpo
    from tinker_cookbook.utils import ml_log

    _renderer, tokenizer = load_renderer()
    dataset, _test_dataset = config.dataset_builder()
    ml_logger = ml_log.setup_logging(log_dir=config.log_path, do_configure_logging_module=False)
    trainer = MockTrainer()
    for step in range(min(steps, len(dataset))):
        train_dpo.do_update(
            epoch_idx=0,
            batch_idx=step,
            n_batches=len(dataset),
            total_steps=len(dataset) * config.num_epochs,
            config=config,
            training_client=trainer,
            reference_client=MockReference(),
            evaluators=[],
            infrequent_evaluators=[],
            dataset=dataset,
            ml_logger=ml_logger,
            log_path=config.log_path,
            tokenizer=tokenizer,
        )
    ml_logger.close()
    return trainer
