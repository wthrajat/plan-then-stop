"""Shared pieces of the standard-benchmark harnesses (BFCL, When2Call, IFEval, GSM8K).

Every harness renders prompts with v1's tml_v0 renderer (tools first, then the system message,
as the model's own chat template orders them), samples token ids on Tinker, parses the model's
blocks back with the same renderer, and scores with the benchmark's official logic.

The same code runs any arm: the base model (no ``--model-path``) or a LoRA sampler checkpoint
(``--model-path tinker://.../sampler_weights/...``). Item selection depends only on ``--seed`` and
``--n``, so two arms run with the same flags see the same items, which the paired McNemar test
in ``compare`` needs.

Raw replies go to ``runs/<bench>/<arm>.raw.jsonl``, one row per reply, appended as they finish,
so an interrupted run resumes without re-sampling finished items.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

BENCH_DIR = Path(__file__).resolve().parent
V1_DIR = BENCH_DIR.parents[1]
DATA_DIR = BENCH_DIR / "data"
RUNS_DIR = BENCH_DIR / "runs"
LEDGER_PATH = BENCH_DIR / "ledger.json"

sys.path.insert(0, str(V1_DIR))
sys.path.append(str(BENCH_DIR / "_deps"))  # appended so the shared venv's packages win
os.environ.setdefault("NLTK_DATA", str(BENCH_DIR / "_deps" / "nltk_data"))

import reuse  # noqa: E402,F401  (puts order_experiment on sys.path)
from budget import FREE_MODEL, HARD_CAP_USD, Ledger, Usage, approve  # noqa: E402
from order_experiment import mcnemar_exact  # noqa: E402
from render import END_MESSAGE, END_SAMPLING, close_turn, load_renderer  # noqa: E402
from sample import with_retries  # noqa: E402

# Thinking effort for every arm and benchmark. 0.9 is the renderer's default and the effort every
# v1 adapter was trained and evaluated at, so the benchmarks measure the model as it is used.
EFFORT = 0.9
TEMPERATURE = 0.0  # greedy, as IFEval, GSM8K and BFCL's leaderboard runs specify
MAX_PARALLEL = 4  # the per-agent cap on concurrent Tinker requests
SAMPLING_SEED = 0


@dataclass(frozen=True)
class Item:
    item_id: str
    messages: list[dict]
    tools: list[dict] | None = None  # function schemas, as {"name", "description", "parameters"}
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RunConfig:
    arm: str
    model_path: str | None
    max_tokens: int
    effort: float = EFFORT
    temperature: float = TEMPERATURE
    parallel: int = MAX_PARALLEL
    mock: bool = False
    assume_yes: bool = False


# --- rendering and parsing ------------------------------------------------------------------


def prompt_tokens(item: Item, effort: float = EFFORT) -> list[int]:
    """The generation prompt as token ids, with the tool declaration before the system message."""
    from tml_renderers import chat

    renderer, _tokenizer = load_renderer()
    tools = [{"type": "function", "function": tool} for tool in item.tools or []]
    messages = chat.MessageList.from_openai_chat_dicts(item.messages, tools or None)
    return renderer.build_generation_prompt(messages, effort=effort).to_ints()


def _text_parts(message: dict, kind: str, key: str) -> str:
    content = message.get("content", "")
    if isinstance(content, str):
        return content if kind == "text" else ""
    return "".join(part.get(key, "") for part in content if part.get("type") == kind)


def _closed(turn: list[int]) -> list[int]:
    """A cut-off turn with its open block and the turn closed, so the renderer can split it.
    The cut-off block keeps its kind: an unfinished thought stays thinking, never visible text."""
    tail = [] if turn and turn[-1] == END_MESSAGE else [END_MESSAGE]
    return [*turn, *tail, END_SAMPLING]


def parse_turn(tokens: list[int], stop_type: str) -> dict:
    """Split a sampled turn into visible text, thinking and tool calls, as the renderer reads it."""
    renderer, tokenizer = load_renderer()
    turn, ended = close_turn(list(tokens), stop_type)
    message, _termination = renderer.parse_response(turn if ended else _closed(turn))
    calls = [
        {"name": call.function.name, "arguments": call.function.arguments}
        for call in message.get("tool_calls") or []
    ]
    return {
        "visible": _text_parts(message, "text", "text"),
        "thinking": _text_parts(message, "thinking", "thinking"),
        "tool_calls": calls,
        "unparsed_tool_calls": bool(message.get("unparsed_tool_calls")),
        "ended": ended,
        "text": tokenizer.decode(turn),
    }


def call_arguments(call: dict) -> Any:
    """A call's arguments as JSON, or None when they do not parse."""
    try:
        return json.loads(call["arguments"])
    except (json.JSONDecodeError, TypeError):
        return None


# --- item selection -------------------------------------------------------------------------


def select(items: list[Item], n: int | None, seed: int) -> list[Item]:
    """A fixed random slice: the same n and seed always give the same items, in id order."""
    if n is None or n >= len(items):
        return sorted(items, key=lambda item: item.item_id)
    chosen = random.Random(seed).sample(sorted(items, key=lambda item: item.item_id), n)
    return sorted(chosen, key=lambda item: item.item_id)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


# --- sampling -------------------------------------------------------------------------------


class MockClient:
    """Answers each prompt with a turn built by the renderer from ``reply(item)``. No network."""

    def __init__(self, items: list[Item], reply: Callable[[Item], Any], effort: float):
        self.by_prompt = {tuple(prompt_tokens(item, effort)): item for item in items}
        self.reply = reply

    async def sample(self, prompt: Any, num_samples: int, sampling_params: Any) -> Any:
        from tinker_cookbook.renderers import Message

        renderer, _tokenizer = load_renderer()
        item = self.by_prompt[tuple(prompt.to_ints())]
        user = Message(role="user", content="Hi")
        prefix = len(renderer.build_generation_prompt([user]).to_ints())
        full = renderer.build_supervised_example([user, self.reply(item)])[0].to_ints()
        turn = full[prefix:-1] if full[-1] == END_SAMPLING else full[prefix:]
        sequence = SimpleNamespace(tokens=turn, stop_reason="stop")
        return SimpleNamespace(sequences=[sequence] * num_samples)


def make_client(config: RunConfig, items: list[Item], mock_reply: Callable | None) -> Any:
    if config.mock:
        return MockClient(items, mock_reply, config.effort)
    import tinker

    service = tinker.ServiceClient()
    if config.model_path:
        return service.create_sampling_client(model_path=config.model_path).result()
    return service.create_sampling_client(base_model=FREE_MODEL).result()


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


async def _sample_one(client: Any, prompt: list[int], config: RunConfig) -> Any:
    import tinker

    params = tinker.SamplingParams(
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        stop=[END_SAMPLING],
        seed=SAMPLING_SEED,
    )
    model_input = tinker.ModelInput.from_ints(prompt)
    return await with_retries(
        lambda: client.sample(prompt=model_input, num_samples=1, sampling_params=params)
    )


def _raw_row(bench: str, item: Item, prompt: list[int], reply: Any, config: RunConfig) -> dict:
    sequence = reply.sequences[0]
    tokens = [int(token) for token in sequence.tokens]
    stop_type = str(sequence.stop_reason).rsplit(".", 1)[-1].lower()
    return {
        "bench": bench,
        "item_id": item.item_id,
        "arm": config.arm,
        "sample": 0,
        "model": FREE_MODEL,
        "model_path": config.model_path,
        "effort": config.effort,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "seed": SAMPLING_SEED,
        "prompt_tokens": len(prompt),
        "tokens": tokens,
        "stop_type": stop_type,
        "parsed": parse_turn(tokens, stop_type),
    }


async def _sample_all(
    bench: str, client: Any, items: list[Item], out_path: Path, config: RunConfig
) -> Usage:
    gate = asyncio.Semaphore(min(config.parallel, MAX_PARALLEL))
    usage = Usage()

    async def work(item: Item) -> Usage:
        prompt = prompt_tokens(item, config.effort)
        async with gate:
            started = _now()
            try:
                reply = await _sample_one(client, prompt, config)
            except Exception as error:  # left for a rerun; the row is simply not written
                print(f"  failed, left for a rerun: {item.item_id}: {error!r}")
                return Usage()
        row = _raw_row(bench, item, prompt, reply, config)
        row.update(started_at=started, finished_at=_now())
        append_jsonl(out_path, [row])
        return Usage(prefill=len(prompt), sampled=len(row["tokens"]))

    tasks = [work(item) for item in items]
    for done, task in enumerate(asyncio.as_completed(tasks), start=1):
        usage += await task
        if done % 10 == 0:
            print(f"  {done}/{len(items)} items", flush=True)
    return usage


def sample_items(
    bench: str,
    items: list[Item],
    out_path: Path,
    config: RunConfig,
    mock_reply: Callable | None = None,
) -> None:
    """Sample every item not already in out_path, after the budget guard approves the step."""
    done = {row["item_id"] for row in read_jsonl(out_path)}
    todo = [item for item in items if item.item_id not in done]
    if not todo:
        return
    step = f"bench {bench} {config.arm}"
    ledger = Ledger(None) if config.mock else Ledger(LEDGER_PATH)
    prompts = [len(prompt_tokens(item, config.effort)) for item in todo]
    worst = Usage(prefill=sum(prompts), sampled=len(todo) * config.max_tokens)
    approve(
        ledger, step, FREE_MODEL, worst, worst, budget=HARD_CAP_USD, assume_yes=config.assume_yes
    )
    client = make_client(config, todo, mock_reply)
    usage = asyncio.run(_sample_all(bench, client, todo, out_path, config))
    ledger.record(step, FREE_MODEL, usage)


# --- statistics -----------------------------------------------------------------------------


def rate(values: list[bool]) -> dict:
    hits = sum(bool(value) for value in values)
    return {"hits": hits, "n": len(values), "rate": hits / len(values) if values else None}


def paired(base: dict[str, bool], arm: dict[str, bool]) -> dict:
    """McNemar on the items both arms answered: b = only base right, c = only arm right."""
    shared = sorted(set(base) & set(arm))
    n = len(shared)
    only_base = sum(base[key] and not arm[key] for key in shared)
    only_arm = sum(arm[key] and not base[key] for key in shared)
    diff = (only_arm - only_base) / n if n else 0.0
    spread = math.sqrt(max(only_base + only_arm - n * diff * diff, 0.0)) / n if n else 0.0
    return {
        "n": n,
        "base_rate": sum(base[key] for key in shared) / n if n else None,
        "arm_rate": sum(arm[key] for key in shared) / n if n else None,
        "diff": diff,
        "ci95": (diff - 1.96 * spread, diff + 1.96 * spread),
        "only_base": only_base,
        "only_arm": only_arm,
        "p_mcnemar": mcnemar_exact(only_base, only_arm),
    }


def mcnemar_items_needed(discordant: float, delta: float, power: float = 0.8) -> int:
    """Items for a two-sided 0.05 McNemar test to detect a paired difference of delta
    (Connor 1987), given the share of items on which the two arms disagree."""
    z_alpha, z_beta = 1.959964, {0.8: 0.841621, 0.9: 1.281552}[power]
    if delta <= 0 or discordant < delta:
        raise ValueError("need 0 < delta <= discordant")
    top = z_alpha * math.sqrt(discordant) + z_beta * math.sqrt(discordant - delta * delta)
    return math.ceil((top / delta) ** 2)


# --- the command line -----------------------------------------------------------------------


@dataclass
class Bench:
    name: str
    load_items: Callable[[argparse.Namespace], list[Item]]
    score: Callable[[Item, dict], dict]  # adds at least "correct" (bool) to a raw row's scores
    summarize: Callable[[list[dict]], dict]
    mock_reply: Callable[[Item], Any]
    max_tokens: int
    add_args: Callable[[argparse.ArgumentParser], None] = lambda parser: None
    after_sampling: Callable[[list[Item], Path, RunConfig, argparse.Namespace], None] | None = None
    scorer_for: Callable[[Path], Callable[[Item, dict], dict]] | None = None  # needs side files


def run_dir(bench: str, mock: bool) -> Path:
    return RUNS_DIR / ("mock" if mock else "live") / bench


def _parser(bench: Bench) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"{bench.name} on Inkling 2 Mini via Tinker")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="sample the selected items, then score them")
    run.add_argument("--arm", required=True, help="name for this model, e.g. base or both-pub")
    run.add_argument("--model-path", help="tinker://.../sampler_weights/... ; omit for base")
    run.add_argument("--n", type=int, help="items to select (default: all)")
    run.add_argument("--seed", type=int, default=0, help="item-selection seed")
    run.add_argument("--max-tokens", type=int, default=bench.max_tokens)
    run.add_argument("--effort", type=float, default=EFFORT)
    run.add_argument("--parallel", type=int, default=MAX_PARALLEL)
    run.add_argument("--mock", action="store_true", help="answer from a local stub; no network")
    run.add_argument("--yes", action="store_true", help="do not ask before sampling")
    bench.add_args(run)
    compare = commands.add_parser("compare", help="paired comparison of two scored arms")
    compare.add_argument("--base", required=True)
    compare.add_argument("--arm", required=True)
    compare.add_argument("--mock", action="store_true")
    return parser


def score_file(bench: Bench, items: list[Item], raw_path: Path) -> list[dict]:
    by_id = {item.item_id: item for item in items}
    score = bench.scorer_for(raw_path) if bench.scorer_for else bench.score
    scored = []
    for row in read_jsonl(raw_path):
        item = by_id.get(row["item_id"])
        if item is not None:
            row = {**row, "parsed": parse_turn(row["tokens"], row["stop_type"])}  # current parser
            scored.append({"item_id": row["item_id"], **score(item, row)})
    return sorted(scored, key=lambda row: row["item_id"])


def _run(bench: Bench, args: argparse.Namespace) -> None:
    config = RunConfig(
        arm=args.arm,
        model_path=args.model_path,
        max_tokens=args.max_tokens,
        effort=args.effort,
        parallel=args.parallel,
        mock=args.mock,
        assume_yes=args.yes or args.mock,
    )
    items = select(bench.load_items(args), args.n, args.seed)
    folder = run_dir(bench.name, args.mock)
    raw_path = folder / f"{args.arm}.raw.jsonl"
    sample_items(bench.name, items, raw_path, config, bench.mock_reply)
    if bench.after_sampling is not None:
        bench.after_sampling(items, raw_path, config, args)
    scored = score_file(bench, items, raw_path)
    write_jsonl(folder / f"{args.arm}.scored.jsonl", scored)
    summary = {
        "bench": bench.name,
        "arm": args.arm,
        "model_path": args.model_path,
        "n_items": len(items),
        "seed": args.seed,
        "effort": args.effort,
        "max_tokens": args.max_tokens,
        **bench.summarize(scored),
    }
    (folder / f"{args.arm}.summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def _compare(bench: Bench, args: argparse.Namespace) -> None:
    folder = run_dir(bench.name, args.mock)
    base = {row["item_id"]: row for row in read_jsonl(folder / f"{args.base}.scored.jsonl")}
    arm = {row["item_id"]: row for row in read_jsonl(folder / f"{args.arm}.scored.jsonl")}
    metrics = sorted({key for row in base.values() for key in row.get("binary", {})})
    report = {}
    for metric in metrics:
        base_values = {key: row["binary"][metric] for key, row in base.items()}
        arm_values = {key: row["binary"][metric] for key, row in arm.items()}
        base_values = {key: value for key, value in base_values.items() if value is not None}
        arm_values = {key: value for key, value in arm_values.items() if value is not None}
        report[metric] = paired(base_values, arm_values)
    print(json.dumps(report, indent=1))


def main(bench: Bench, argv: list[str] | None = None) -> None:
    args = _parser(bench).parse_args(argv)
    if args.command == "run":
        _run(bench, args)
    else:
        _compare(bench, args)
