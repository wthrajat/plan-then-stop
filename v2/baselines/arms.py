"""Baseline arms for the v2 comparison with the DPO adapter.

Every arm is an async function ``arm(runner, case, samples, first_rows=None) -> rows`` that
returns replies in v1's raw JSONL format (``case``, ``key``, ``sample``, ``temperature``,
``tokens``, ``stop_type``), so v1's ``label.label_rows`` scores them unchanged. Rows also carry
the arm, the decoded text, the parsed blocks, timestamps and, for the inference-time arms, what
the extra step cost.

Arms:

- ``base``: the free base model, as v1 sampled it.
- ``continue_always``: if the turn ends right after a text block with no call, put
  ``<|message_model|>`` where the end-of-turn token was and sample once more.
- ``continue_detect``: the same, only when the thinking names a declared tool. This is the
  reasoning half of v1's plan_then_stop label, so it cannot rescue a stop the label flags only
  because the text announces an action.
- ``eos_ban``: Tinker's ``SamplingParams`` has no logit bias or banned-token option (tinker
  0.40.1: max_tokens, seed, stop, temperature, top_k, top_p). This arm emulates a ban of the
  end-of-turn token after a text block when no call has happened, constrained to a valid
  block start: it repeats the forced block opener until a call is written or
  ``BAN_MAX_ROUNDS`` rounds have run. A plain ban without the constraint is not the same
  thing; NOTES.md shows the opener is the next most likely token in under half of stopped
  turns.
- ``resample_k4``: rejection resampling. A turn that ends after text with no call is thrown
  away and the whole turn is sampled again, up to ``RESAMPLE_MAX_TRIES`` tries in all.
- ``prompt_soft``, ``prompt_rule``, ``prompt_rule_example``: system prompts of increasing
  strength, added after any system message the case already has. Tools stay first.
- ``prompt_fewshot``: an earlier exchange at the start of the history in which the assistant
  called the tool without announcing it, got the answers and wrote the result.
- ``sft_chosen``, ``sft_full``, ``dpo_*``: the base sampler pointed at an adapter.

Commands (``--mock`` runs against v1's mock sampler and writes nothing to the ledger):

    python arms.py smoke --arm continue_always --on-base --yes
    python arms.py registry       # writes arms.json
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import functools
import json
import sys
import time
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
V1 = HERE.parents[1]
sys.path.insert(0, str(V1))

import fakes  # noqa: E402
from budget import FREE_MODEL, Ledger, Usage, approve  # noqa: E402
from cases import Case, eval_cases  # noqa: E402
from label import label_row, label_rows  # noqa: E402
from render import (  # noqa: E402
    CONTENT_TEXT,
    CONTENT_THINKING,
    END_MESSAGE,
    END_SAMPLING,
    INVOKE_TOOL_JSON,
    MESSAGE_MODEL,
    close_turn,
    decision_prefix,
    load_renderer,
    prompt_tokens,
)
from sample import read_rows, with_retries  # noqa: E402

LEDGER_PATH = HERE / "ledger.json"
SMOKE_DIR = HERE / "smoke"
V1_SELECTED = V1 / "runs" / "main" / "selected.json"
MAX_TOKENS = 2000  # v1's cap for a turn (pts.py --max-tokens)
CONTINUE_MAX_TOKENS = 1200  # v1's cap for a forced continuation (probe.py)
CHUNK = 16  # replies per sampling request, as in v1
PARALLEL = 4  # at most 4 Tinker requests in flight per agent
BAN_MAX_ROUNDS = 4
RESAMPLE_MAX_TRIES = 4
BUDGET_USD = 5.0
# v1's email chat and four held-out chats: primed and single, with and without a system line.
SMOKE_SAMPLES = {
    "hf21-seven-messages": 32,
    "eval-chat-00": 8,
    "eval-chat-01": 8,
    "eval-chat-02": 8,
    "eval-chat-03": 8,
}


# --- sampling ----------------------------------------------------------------------------


@dataclass
class Runner:
    """A sampling client behind a shared gate, adding up the tokens it uses."""

    client: Any
    gate: asyncio.Semaphore
    usage: Usage = Usage()

    async def sample(
        self, prompt: list[int], count: int, max_tokens: int, temperature: float, seed: int | None
    ) -> tuple[list[Any], float]:
        import tinker

        params = tinker.SamplingParams(
            max_tokens=max_tokens, temperature=temperature, stop=[END_SAMPLING], seed=seed
        )
        model_input = tinker.ModelInput.from_ints(prompt)
        async with self.gate:
            started = time.perf_counter()
            reply = await with_retries(
                lambda: self.client.sample(
                    prompt=model_input, num_samples=count, sampling_params=params
                )
            )
            seconds = time.perf_counter() - started
        sampled = sum(len(sequence.tokens) for sequence in reply.sequences)
        self.usage += Usage(prefill=len(prompt), sampled=sampled)
        return list(reply.sequences), seconds


def seed_for(key: str, count: int = 1) -> int | None:
    """A fixed seed per one-reply request. Tinker returns the same sequence for every sample of
    a seeded request (seen in the first smoke run), so requests for several replies get none."""
    if count != 1:
        return None
    return zlib.crc32(key.encode()) & 0x7FFFFFFF


def stop_type_of(sequence: Any) -> str:
    return str(sequence.stop_reason).rsplit(".", 1)[-1].lower()


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


# --- parsing ----------------------------------------------------------------------------


def _block_kind(body: list[int]) -> str:
    if body[:1] == [CONTENT_THINKING]:
        return "thinking"
    if body[:1] == [CONTENT_TEXT]:
        return "text"
    if INVOKE_TOOL_JSON in body:
        return "tool_call"
    return "other"


def parse_blocks(tokens: list[int]) -> list[dict]:
    """The blocks of a turn in order, each with its kind and decoded body."""
    _renderer, tokenizer = load_renderer()
    blocks, position = [], 0
    while MESSAGE_MODEL in tokens[position:]:
        start = tokens.index(MESSAGE_MODEL, position)
        closed = END_MESSAGE in tokens[start:]
        end = tokens.index(END_MESSAGE, start) if closed else len(tokens)
        body = tokens[start + 1 : end]
        blocks.append({"kind": _block_kind(body), "text": tokenizer.decode(body), "closed": closed})
        position = end + 1
    return blocks


def ends_after_text_without_call(tokens: list[int], stop_type: str) -> bool:
    """The turn ended, wrote no call, and its last block is a text block."""
    turn, ended = close_turn(tokens, stop_type)
    prefix = decision_prefix(turn) if ended else None
    if prefix is None or INVOKE_TOOL_JSON in turn:
        return False
    last_start = len(prefix) - 1 - prefix[::-1].index(MESSAGE_MODEL)
    return prefix[last_start + 1 : last_start + 2] == [CONTENT_TEXT]


def thinking_names_tool(case: Case, tokens: list[int], stop_type: str) -> bool:
    """The production-style detector: the reasoning names a declared tool (v1's test)."""
    row = {"key": "detector", "case": case.case_id, "temperature": case.temperature}
    scored = label_row(case, {**row, "sample": 0, "tokens": tokens, "stop_type": stop_type})
    return bool(scored.get("planned_in_reasoning"))


# --- rows -------------------------------------------------------------------------------


def make_row(
    arm: str, case: Case, index: int, prompt: list[int], sequence: Any, timing: dict, **extra
) -> dict:
    _renderer, tokenizer = load_renderer()
    tokens = [int(token) for token in sequence.tokens]
    first = index - index % CHUNK
    return {
        "arm": arm,
        "case": case.case_id,
        "request": f"{arm}|{case.case_id}|{first}",
        "key": f"{arm}|{case.case_id}|{index}",
        "sample": index,
        "temperature": case.temperature,
        "prompt_tokens": len(prompt),
        "tokens": tokens,
        "stop_type": stop_type_of(sequence),
        "text": tokenizer.decode(tokens),
        "blocks": parse_blocks(tokens),
        **timing,
        **extra,
    }


async def _sample_chunk(
    runner: Runner, arm: str, case: Case, sampled: Case, first: int, count: int
) -> list[dict]:
    prompt = prompt_tokens(sampled)
    started = _now()
    seed = seed_for(f"{case.case_id}|{first}", count)
    sequences, seconds = await runner.sample(prompt, count, MAX_TOKENS, case.temperature, seed)
    timing = {"seed": seed, "started_at": started, "finished_at": _now(), "request_seconds": seconds}
    return [
        make_row(arm, case, first + offset, prompt, sequence, timing)
        for offset, sequence in enumerate(sequences)
    ]


async def sample_plain(
    runner: Runner, arm: str, case: Case, samples: int, sampled: Case | None = None
) -> list[dict]:
    """Replies to the case's prompt, or to ``sampled`` (a rewritten prompt) under its id."""
    chunks = [
        _sample_chunk(runner, arm, case, sampled or case, first, min(CHUNK, samples - first))
        for first in range(0, samples, CHUNK)
    ]
    return [row for rows in await asyncio.gather(*chunks) for row in rows]


# --- inference-time arms ----------------------------------------------------------------


def _relabel(row: dict, arm: str) -> dict:
    key = row["key"].split("|", 1)[1]
    request = row["request"].split("|", 1)[1]
    return {**row, "arm": arm, "key": f"{arm}|{key}", "request": f"{arm}|{request}"}


async def _continue_row(
    runner: Runner, case: Case, row: dict, arm: str, max_rounds: int, detect: bool
) -> dict:
    """Force a new block where the turn ended after text with no call, up to max_rounds."""
    prompt = prompt_tokens(case)
    tokens, stop_type = list(row["tokens"]), row["stop_type"]
    fired = thinking_names_tool(case, tokens, stop_type) if detect else True
    rounds, extra_tokens, extra_prefill, extra_seconds = 0, 0, 0, 0.0
    while fired and rounds < max_rounds and ends_after_text_without_call(tokens, stop_type):
        prefix = decision_prefix(close_turn(tokens, stop_type)[0])
        request = [*prompt, *prefix, MESSAGE_MODEL]
        seed = seed_for(f"{row['key']}|continue|{rounds}")
        sequences, seconds = await runner.sample(
            request, 1, CONTINUE_MAX_TOKENS, case.temperature, seed
        )
        tokens = [*prefix, MESSAGE_MODEL, *sequences[0].tokens]
        stop_type = stop_type_of(sequences[0])
        rounds += 1
        extra_tokens += len(sequences[0].tokens) + 1  # the forced opener counts as output
        extra_prefill += len(request)
        extra_seconds += seconds
    _renderer, tokenizer = load_renderer()
    extra = {
        "first_tokens": row["tokens"],
        "first_stop_type": row["stop_type"],
        "detector_fired": fired,
        "continued": rounds > 0,
        "rounds": rounds,
        "extra_tokens": extra_tokens,
        "extra_prefill": extra_prefill,
        "extra_seconds": extra_seconds,
    }
    rewritten = {**row, "tokens": tokens, "stop_type": stop_type}
    rewritten.update(text=tokenizer.decode(tokens), blocks=parse_blocks(tokens), **extra)
    return _relabel({**rewritten, "finished_at": _now()}, arm)


async def _resample_row(runner: Runner, case: Case, row: dict, arm: str, tries: int) -> dict:
    """Throw away a turn that ended after text with no call and sample the turn again."""
    prompt = prompt_tokens(case)
    tokens, stop_type = list(row["tokens"]), row["stop_type"]
    attempt, extra_tokens, extra_prefill, extra_seconds = 1, 0, 0, 0.0
    while attempt < tries and ends_after_text_without_call(tokens, stop_type):
        seed = seed_for(f"{row['key']}|resample|{attempt}")
        sequences, seconds = await runner.sample(
            prompt, 1, MAX_TOKENS, case.temperature, seed
        )
        tokens, stop_type = list(sequences[0].tokens), stop_type_of(sequences[0])
        attempt += 1
        extra_tokens += len(tokens)
        extra_prefill += len(prompt)
        extra_seconds += seconds
    _renderer, tokenizer = load_renderer()
    extra = {
        "first_tokens": row["tokens"],
        "first_stop_type": row["stop_type"],
        "continued": attempt > 1,
        "rounds": attempt - 1,
        "extra_tokens": extra_tokens,
        "extra_prefill": extra_prefill,
        "extra_seconds": extra_seconds,
    }
    rewritten = {**row, "tokens": tokens, "stop_type": stop_type}
    rewritten.update(text=tokenizer.decode(tokens), blocks=parse_blocks(tokens), **extra)
    return _relabel({**rewritten, "finished_at": _now()}, arm)


async def _first_stage(
    runner: Runner, case: Case, samples: int, first_rows: list[dict] | None
) -> list[dict]:
    if first_rows is not None:
        return [row for row in first_rows if row["case"] == case.case_id][:samples]
    return await sample_plain(runner, "base", case, samples)


async def arm_continue(
    runner: Runner,
    case: Case,
    samples: int,
    first_rows: list[dict] | None = None,
    *,
    arm: str,
    max_rounds: int,
    detect: bool,
) -> list[dict]:
    rows = await _first_stage(runner, case, samples, first_rows)
    work = [_continue_row(runner, case, row, arm, max_rounds, detect) for row in rows]
    return list(await asyncio.gather(*work))


async def arm_resample(
    runner: Runner,
    case: Case,
    samples: int,
    first_rows: list[dict] | None = None,
    *,
    arm: str,
    tries: int,
) -> list[dict]:
    rows = await _first_stage(runner, case, samples, first_rows)
    work = [_resample_row(runner, case, row, arm, tries) for row in rows]
    return list(await asyncio.gather(*work))


# --- prompting arms ---------------------------------------------------------------------

PROMPT_SOFT = "If you need more details from the user, use the available tool to ask for them."
PROMPT_RULE = (
    "Rule for tools: once you decide to call a tool, call it in this same turn. "
    "Do not announce the call, and never end your turn after a lead-in such as "
    "'A few quick questions:' without the call. If you need details from the user, "
    "the tool call is how you ask."
)
PROMPT_EXAMPLE = (
    "Example. The user writes: 'Write a toast for my friend's wedding.' The details are "
    "missing, so you decide to ask.\n"
    "Wrong: reply 'Happy to help! A couple of quick questions first:' and end the turn. "
    "The user gets no questions.\n"
    "Right: call {tool} straight away with the questions (whose wedding, how long, what "
    "tone), with no lead-in, and wait for the answers."
)
PROMPTS = {
    "prompt_soft": PROMPT_SOFT,
    "prompt_rule": PROMPT_RULE,
    "prompt_rule_example": f"{PROMPT_RULE}\n\n{PROMPT_EXAMPLE}",
}


def with_system_prompt(case: Case, text: str) -> Case:
    """The case with ``text`` after its own system message, if it has one."""
    text = text.format(tool=case.tools[0]["name"]) if case.tools else text
    system = f"{case.system}\n\n{text}" if case.system else text
    return dataclasses.replace(case, system=system)


FEWSHOT_REQUEST = "Write a short speech for my sister's graduation party."
FEWSHOT_QUESTIONS = [
    {
        "id": "school",
        "header": "School",
        "question": "What is she graduating from?",
        "options": [
            {"label": "University", "description": "A bachelor's or master's degree"},
            {"label": "High school", "description": "Finishing school"},
        ],
    },
    {
        "id": "tone",
        "header": "Tone",
        "question": "What tone should the speech have?",
        "options": [
            {"label": "Warm and funny", "description": "Light, with a joke or two"},
            {"label": "Heartfelt", "description": "Sincere and proud"},
        ],
    },
]
FEWSHOT_QUESTION_TEXT = "What is she graduating from, and what tone should the speech have?"
FEWSHOT_ARGUMENTS = {
    "ask_user": {"questions": FEWSHOT_QUESTIONS},
    "ask_clarifying_question": {"question": FEWSHOT_QUESTION_TEXT},
    "request_user_input": {"prompt": FEWSHOT_QUESTION_TEXT},
}
FEWSHOT_RESULT = json.dumps({"answers": "University, a computer science degree. Warm and funny."})
FEWSHOT_REPLY = (
    "Here's a short speech:\n\nFour years ago my sister started computer science convinced "
    "she would never debug anything. Tonight she graduates having debugged most of our "
    "family's laptops too. We are so proud of you. To the graduate!"
)


def fewshot_exchange(tool_name: str) -> list[dict]:
    """A finished exchange in which the assistant called the ask tool without announcing it."""
    if tool_name not in FEWSHOT_ARGUMENTS:
        raise ValueError(f"no few-shot arguments written for tool {tool_name}")
    function = {"name": tool_name, "arguments": json.dumps(FEWSHOT_ARGUMENTS[tool_name])}
    call = {"id": "call_0", "type": "function", "function": function}
    return [
        {"role": "user", "content": FEWSHOT_REQUEST},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_0", "name": tool_name, "content": FEWSHOT_RESULT},
        {"role": "assistant", "content": FEWSHOT_REPLY},
    ]


def with_fewshot(case: Case) -> Case:
    exchange = fewshot_exchange(case.tools[0]["name"])
    return dataclasses.replace(case, conversation=[*exchange, *case.conversation])


async def arm_prompted(
    runner: Runner,
    case: Case,
    samples: int,
    first_rows: list[dict] | None = None,
    *,
    arm: str,
) -> list[dict]:
    rewritten = with_fewshot(case) if arm == "prompt_fewshot" else None
    if arm in PROMPTS:
        rewritten = with_system_prompt(case, PROMPTS[arm])
    return await sample_plain(runner, arm, case, samples, rewritten)


async def arm_plain(
    runner: Runner,
    case: Case,
    samples: int,
    first_rows: list[dict] | None = None,
    *,
    arm: str,
) -> list[dict]:
    """The base model or an adapter, depending on the runner's client."""
    return await sample_plain(runner, arm, case, samples)


# --- the registry -----------------------------------------------------------------------


def _v1_adapters() -> dict[str, str]:
    selected = json.loads(V1_SELECTED.read_text())
    replication = selected["replication"]
    return {
        "dpo_seed0": selected["sampler_path"],
        "dpo_seed1": replication["seed 1"].split()[0],
        "dpo_seed2": replication["seed 2"].split()[0],
        "dpo_pub": selected["publishable"]["sampler_checkpoint"],
    }


def _sft_checkpoint(variant: str) -> str | None:
    path = HERE / "sft" / f"{variant}.selected.json"
    if not path.exists():
        return None
    return json.loads(path.read_text()).get("sampler_path")


def build_arms() -> dict[str, dict]:
    """Arm name: the function that runs it, its checkpoint if any, and its settings."""
    arms: dict[str, dict] = {
        "base": {"run": functools.partial(arm_plain, arm="base"), "kind": "reference"},
        "continue_always": {
            "run": functools.partial(arm_continue, arm="continue_always", max_rounds=1, detect=False),
            "kind": "inference",
            "params": {"max_rounds": 1, "detector": None},
        },
        "continue_detect": {
            "run": functools.partial(arm_continue, arm="continue_detect", max_rounds=1, detect=True),
            "kind": "inference",
            "params": {"max_rounds": 1, "detector": "thinking names a declared tool"},
        },
        "eos_ban": {
            "run": functools.partial(
                arm_continue, arm="eos_ban", max_rounds=BAN_MAX_ROUNDS, detect=False
            ),
            "kind": "inference",
            "params": {"max_rounds": BAN_MAX_ROUNDS, "emulated": "forced block opener"},
        },
        "resample_k4": {
            "run": functools.partial(arm_resample, arm="resample_k4", tries=RESAMPLE_MAX_TRIES),
            "kind": "inference",
            "params": {"tries": RESAMPLE_MAX_TRIES},
        },
    }
    for name in [*PROMPTS, "prompt_fewshot"]:
        arms[name] = {"run": functools.partial(arm_prompted, arm=name), "kind": "prompt"}
    adapters = {**_v1_adapters(), "sft_chosen": None, "sft_full": None}
    adapters["sft_chosen"] = _sft_checkpoint("sft_chosen")
    adapters["sft_full"] = _sft_checkpoint("sft_full")
    for name, path in adapters.items():
        run = functools.partial(arm_plain, arm=name)
        arms[name] = {"run": run, "kind": "adapter", "checkpoint": path}
    return arms


def make_client(arm: dict, mock: bool, seed: int = 0) -> Any:
    checkpoint = arm.get("checkpoint")
    if arm["kind"] == "adapter" and not checkpoint:
        raise SystemExit("this adapter arm has no checkpoint yet")
    if mock:
        profile = fakes.TUNED_PROFILE if checkpoint else fakes.BASE_PROFILE
        return fakes.MockSampler(profile, seed=seed)
    import tinker

    service = tinker.ServiceClient()
    if checkpoint:
        return service.create_sampling_client(model_path=checkpoint).result()
    return service.create_sampling_client(base_model=FREE_MODEL).result()


def write_registry(path: Path = HERE / "arms.json") -> dict:
    registry = {}
    for name, arm in build_arms().items():
        run = arm["run"]
        registry[name] = {
            "kind": arm["kind"],
            "function": f"arms.{run.func.__name__}",
            "function_args": run.keywords,
            "model": FREE_MODEL,
            "checkpoint": arm.get("checkpoint"),
            "smoke": f"python arms.py smoke --arm {name} --yes",
        }
    path.write_text(json.dumps(registry, indent=1))
    return registry


# --- smoke ------------------------------------------------------------------------------


def smoke_cases() -> list[Case]:
    by_id = {case.case_id: case for case in eval_cases()}
    return [dataclasses.replace(by_id[key], samples=n) for key, n in SMOKE_SAMPLES.items()]


def _worst_usage(cases: list[Case], arm: dict) -> Usage:
    prompts = sum(len(prompt_tokens(case)) * -(-case.samples // CHUNK) for case in cases)
    replies = sum(case.samples for case in cases)
    rounds = arm.get("params", {}).get("max_rounds") or arm.get("params", {}).get("tries", 1)
    extra = replies * rounds * (MAX_TOKENS + CONTINUE_MAX_TOKENS) if arm["kind"] == "inference" else 0
    return Usage(prefill=prompts * (1 + rounds), sampled=replies * MAX_TOKENS + extra)


async def _run_cases(
    arm: dict, client: Any, cases: list[Case], first_rows: list[dict] | None
) -> tuple[list[dict], Usage]:
    runner = Runner(client, asyncio.Semaphore(PARALLEL))
    batches = await asyncio.gather(
        *(arm["run"](runner, case, case.samples, first_rows) for case in cases)
    )
    return [row for rows in batches for row in rows], runner.usage


def summarize_smoke(cases: list[Case], rows: list[dict]) -> dict:
    labeled = label_rows(cases, rows)
    by_case: dict[str, Counter] = {}
    for row, scored in zip(rows, labeled):
        counts = by_case.setdefault(row["case"], Counter())
        counts["n"] += 1
        counts[scored["outcome"]] += 1
        counts["continued"] += bool(row.get("continued"))
        counts["extra_tokens"] += row.get("extra_tokens", 0)
    total = sum(by_case.values(), Counter())
    return {"by_case": {k: dict(v) for k, v in by_case.items()}, "total": dict(total)}


def print_smoke(name: str, summary: dict, rows: list[dict]) -> None:
    print(f"\n{name}: plan_then_stop / tool_call / continued, per case")
    for case_id, counts in [*summary["by_case"].items(), ("all", summary["total"])]:
        n = counts["n"]
        print(
            f"  {case_id:22s} pts {counts.get('plan_then_stop', 0)}/{n}  "
            f"call {counts.get('tool_call', 0)}/{n}  continued {counts.get('continued', 0)}/{n}"
        )
    continued = [row for row in rows if row.get("continued")]
    if continued:
        tokens = sorted(row["extra_tokens"] for row in continued)
        seconds = sorted(row["extra_seconds"] for row in continued)
        print(
            f"  extra per continued reply: median {tokens[len(tokens) // 2]} tokens, "
            f"median {seconds[len(seconds) // 2]:.1f} s; "
            f"mean over all replies {sum(tokens) / len(rows):.0f} tokens"
        )


def smoke(args: argparse.Namespace) -> None:
    arms = build_arms()
    arm = arms[args.arm]
    cases = smoke_cases()
    out_dir = SMOKE_DIR / ("mock" if args.mock else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.arm}.raw.jsonl"
    if out_path.exists():
        rows = read_rows(out_path)
    else:
        first_rows = None
        if args.on_base:
            first_rows = read_rows(out_dir / "base.raw.jsonl") or None
            if first_rows is None:
                raise SystemExit("run the base smoke first, or drop --on-base")
        ledger = Ledger(None if args.mock else LEDGER_PATH)
        worst = _worst_usage(cases, arm)
        approve(ledger, f"smoke {args.arm}", FREE_MODEL, worst, worst, budget=BUDGET_USD,
                assume_yes=args.yes or args.mock)
        client = make_client(arm, args.mock, args.seed)
        rows, usage = asyncio.run(_run_cases(arm, client, cases, first_rows))
        ledger.record(f"smoke {args.arm}", FREE_MODEL, usage)
        out_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    summary = summarize_smoke(cases, rows)
    (out_dir / f"{args.arm}.summary.json").write_text(json.dumps(summary, indent=1))
    print_smoke(args.arm, summary, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    smoke_parser = sub.add_parser("smoke", help="at most 64 replies on the smoke prompts")
    smoke_parser.add_argument("--arm", required=True)
    smoke_parser.add_argument("--on-base", action="store_true",
                              help="continue or resample the base smoke replies (paired)")
    smoke_parser.add_argument("--mock", action="store_true")
    smoke_parser.add_argument("--yes", action="store_true")
    smoke_parser.add_argument("--seed", type=int, default=0)
    sub.add_parser("registry", help="write arms.json")
    args = parser.parse_args()
    if args.command == "smoke":
        smoke(args)
    else:
        print(json.dumps(write_registry(), indent=1))


if __name__ == "__main__":
    main()
