"""Run multi-turn episodes (simulated-user dialogues or agent loops) and report on them.

    python run.py run --kind dialogue --smoke --samples 1 --yes          # base, 4 dialogues
    python run.py run --kind agent --smoke --samples 1 --yes             # base, 4 agent tasks
    python run.py run --kind dialogue --arm both-pub \\
        --model-path tinker://.../sampler_weights/000005 --samples 8 --yes
    python run.py run --kind agent --mock --samples 2                    # offline
    python run.py report --name smoke-dialogue-base

Output goes to ``v2/runs/<name>.turns.jsonl`` (one row per sampled turn, the raw tokens and what
the environment answered) and ``<name>.episodes.jsonl`` (one row per episode with its metrics).
An episode is written only once it has finished, so an interrupted run resumes cleanly.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from agent_env import MAX_AGENT_TURNS, AgentEnv
from agent_tasks import AGENT_TASKS, SMOKE_TASKS
from dialogue_env import MAX_DIALOGUE_TURNS, DialogueEnv
from dialogues import DIALOGUES, SMOKE_DIALOGUES
from episode import run_episode
from model import MAX_TOKENS, MockPolicyModel, TinkerModel, derived_seed
from summarize import print_report
from usersim import USER_SIM_VERSION, LlmUser

from budget import FREE_MODEL, Ledger, Usage, approve  # noqa: E402
from sample import read_rows  # noqa: E402

RUNS_DIR = Path(__file__).resolve().parents[1] / "runs"
MAX_PARALLEL_REQUESTS = 4
MAX_PARALLEL_EPISODES = 8
EXPECTED_TURN_PROMPT = 3000
EXPECTED_TURN_OUTPUT = 700


def scenarios(kind: str, ids: list[str] | None, smoke: bool) -> list[Any]:
    pool = DIALOGUES if kind == "dialogue" else AGENT_TASKS
    smoke_ids = SMOKE_DIALOGUES if kind == "dialogue" else SMOKE_TASKS
    wanted = smoke_ids if smoke else ids
    if not wanted:
        return list(pool)
    by_id = {_scenario_id(item): item for item in pool}
    return [by_id[item_id] for item_id in wanted]


def _scenario_id(item: Any) -> str:
    return getattr(item, "dialogue_id", None) or item.task_id


def make_env(kind: str, item: Any, llm_user: Any) -> Any:
    return DialogueEnv(item, llm_user) if kind == "dialogue" else AgentEnv(item)


def max_turns(kind: str) -> int:
    return MAX_DIALOGUE_TURNS if kind == "dialogue" else MAX_AGENT_TURNS


def episode_meta(args: argparse.Namespace, item: Any, sample: int) -> dict:
    scenario = _scenario_id(item)
    return {
        "kind": args.kind,
        "scenario": scenario,
        "arm": args.arm,
        "sample": sample,
        "episode": f"{args.kind}|{scenario}|{args.arm}|{sample}",
        "model_path": args.model_path,
        "user_sim": USER_SIM_VERSION if args.kind == "dialogue" and not args.no_user_llm else None,
        "max_tokens": MAX_TOKENS,
    }


def pending_episodes(args: argparse.Namespace, episodes_path: Path) -> list[tuple[Any, int]]:
    done = {row["episode"] for row in read_rows(episodes_path)}
    items = scenarios(args.kind, args.ids, args.smoke)
    todo = [(item, sample) for item in items for sample in range(args.samples)]
    return [(item, s) for item, s in todo if episode_meta(args, item, s)["episode"] not in done]


def append_rows(path: Path, rows: list[dict]) -> None:
    with path.open("a") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_models(args: argparse.Namespace) -> tuple[Any, Any]:
    if args.mock:
        return MockPolicyModel(), None
    import tinker

    gate = asyncio.Semaphore(MAX_PARALLEL_REQUESTS)
    service = tinker.ServiceClient()
    base = service.create_sampling_client(base_model=FREE_MODEL).result()
    client = base
    if args.model_path:
        client = service.create_sampling_client(model_path=args.model_path).result()
    model = TinkerModel(client, gate)
    if args.kind != "dialogue" or args.no_user_llm:
        return model, None
    return model, TinkerModel(base, gate, temperature=0.0)


async def run_all(
    args: argparse.Namespace, todo: list[tuple[Any, int]], paths: dict, models: tuple
) -> tuple[Usage, Usage]:
    model, user_model = models
    llm_user = LlmUser(user_model) if user_model is not None else None
    episode_gate = asyncio.Semaphore(MAX_PARALLEL_EPISODES)

    async def one(item: Any, sample: int) -> None:
        meta = episode_meta(args, item, sample)
        env = make_env(args.kind, item, llm_user)
        seed = derived_seed(args.seed, meta["episode"])
        async with episode_gate:
            try:
                rows, summary = await run_episode(
                    model, env, meta, max_turns=max_turns(args.kind), seed=seed
                )
            except Exception as error:  # left for a rerun, like v1's sampler
                print(f"  failed, left for a rerun: {meta['episode']}: {error!r}", flush=True)
                return
        append_rows(paths["turns"], rows)
        append_rows(paths["episodes"], [summary])
        print(f"  {meta['episode']}: {summary['turns']} turns, {summary['end_reason']}", flush=True)

    await asyncio.gather(*(one(item, sample) for item, sample in todo))
    return model.usage, user_model.usage if user_model is not None else Usage()


def estimate(args: argparse.Namespace, episodes: int) -> tuple[Usage, Usage]:
    turns = max_turns(args.kind)
    expected = Usage(
        prefill=episodes * 3 * EXPECTED_TURN_PROMPT, sampled=episodes * 3 * EXPECTED_TURN_OUTPUT
    )
    worst_prompt = EXPECTED_TURN_PROMPT + turns * MAX_TOKENS // 2
    worst = Usage(prefill=episodes * turns * worst_prompt, sampled=episodes * turns * MAX_TOKENS)
    return expected, worst


def command_run(args: argparse.Namespace) -> None:
    name = args.name or f"{'mock-' if args.mock else ''}{args.kind}-{args.arm}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "turns": out_dir / f"{name}.turns.jsonl",
        "episodes": out_dir / f"{name}.episodes.jsonl",
    }
    todo = pending_episodes(args, paths["episodes"])
    print(f"{name}: {len(todo)} episodes to run")
    if not todo:
        return
    ledger = Ledger(None if args.mock else out_dir / "ledger.json")
    expected, worst = estimate(args, len(todo))
    step = f"multiturn-{name}"
    approve(ledger, step, FREE_MODEL, expected, worst, budget=0.0, assume_yes=args.yes or args.mock)
    models = build_models(args)
    usage, user_usage = asyncio.run(run_all(args, todo, paths, models))
    ledger.record(step, FREE_MODEL, usage)
    if user_usage != Usage():
        ledger.record(f"{step}-usersim", FREE_MODEL, user_usage)


def command_report(args: argparse.Namespace) -> None:
    rows = read_rows(Path(args.out_dir) / f"{args.name}.episodes.jsonl")
    if not rows:
        raise SystemExit(f"no episodes in {args.name}")
    print_report(rows, by_scenario=args.by_scenario)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--kind", choices=("dialogue", "agent"), required=True)
    run.add_argument("--arm", default="base")
    run.add_argument("--model-path", default=None, help="a tinker:// sampler checkpoint")
    run.add_argument("--ids", nargs="*", default=None)
    run.add_argument("--smoke", action="store_true")
    run.add_argument("--samples", type=int, default=1)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--name", default=None)
    run.add_argument("--no-user-llm", action="store_true")
    run.add_argument("--mock", action="store_true")
    run.add_argument("--out-dir", default=str(RUNS_DIR))
    run.add_argument("--yes", action="store_true")
    report = commands.add_parser("report")
    report.add_argument("--name", required=True)
    report.add_argument("--by-scenario", action="store_true")
    report.add_argument("--out-dir", default=str(RUNS_DIR))
    return parser.parse_args(argv)


def main(argv: list[str]) -> None:
    args = parse_args(argv)
    if args.command == "run":
        command_run(args)
    else:
        command_report(args)


if __name__ == "__main__":
    main(sys.argv[1:])
