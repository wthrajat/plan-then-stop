"""PREREG §4 multi-turn runs: four arms, interleaved in time, on v2/multiturn's harnesses.

    python run_final.py --kind dialogue --samples 8 --yes     # 42 x 8 per arm
    python run_final.py --kind agent --samples 6 --yes        # 32 x 6 per arm
    python run_final.py --kind agent --samples 1 --mock --out-dir /tmp/x   # offline

All arms run in one process behind one semaphore of 4 Tinker requests (model under test and the
simulated user together). Episodes are queued scenario by scenario, sample by sample, arm by arm,
so every arm is sampled in the same hour. The episode loop, environments, user-sim and seeds are
v2/multiturn's, unchanged; prompt_rule_ex adds the system prompt from v2/baselines/arms.py.
Rows: ``<kind>.turns.jsonl`` and ``<kind>.episodes.jsonl``; a finished episode is never rerun.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
V2 = HERE.parents[1]
sys.path.insert(0, str(V2 / "multiturn"))
sys.path.insert(0, str(V2 / "baselines"))

from agent_env import MAX_AGENT_TURNS, AgentEnv  # noqa: E402
from agent_tasks import AGENT_TASKS  # noqa: E402
from dialogue_env import MAX_DIALOGUE_TURNS, DialogueEnv  # noqa: E402
from dialogues import DIALOGUES  # noqa: E402
from episode import run_episode  # noqa: E402
from model import MAX_TOKENS, MockPolicyModel, TinkerModel, derived_seed  # noqa: E402
from turns import initial_prompt  # noqa: E402
from usersim import USER_SIM_VERSION, LlmUser  # noqa: E402

import arms as baseline_arms  # noqa: E402
from budget import FREE_MODEL, Ledger, Usage  # noqa: E402
from cases import Case  # noqa: E402
from reuse import CODING_SYSTEM  # noqa: E402
from sample import read_rows  # noqa: E402

FROZEN_USER_SIM = "39cb37de70c2"
MAX_PARALLEL_REQUESTS = 4
MAX_PARALLEL_EPISODES = 8
SEED = 0
ARMS = {
    "base": None,
    "dpo_pub": "tinker://9d8b6d22-a083-59df-8b3a-946d849481f2:train:0/sampler_weights/000005",
    "sft_full": "tinker://3b8bbb06-0667-5db1-9096-65de895432fe:train:0/sampler_weights/000005",
    "prompt_rule_ex": None,
}
PROMPTED_ARMS = {"prompt_rule_ex": "prompt_rule_example"}


def rule_system(system: str, tools: list[dict], arm: str) -> str:
    """The arm's system message, built by arms.with_system_prompt exactly as in the baselines."""
    case = Case("multiturn", "multiturn", "multiturn", "either", tools, [], 1, system=system)
    text = baseline_arms.PROMPTS[PROMPTED_ARMS[arm]]
    return baseline_arms.with_system_prompt(case, text).system


class PromptedDialogueEnv(DialogueEnv):
    def __init__(self, dialogue: Any, llm: Any, arm: str) -> None:
        super().__init__(dialogue, llm)
        self.arm = arm

    def prompt(self) -> list[int]:
        system = rule_system(self.dialogue.system_prompt, self.tools, self.arm)
        return initial_prompt(system, self.tools, self.dialogue.conversation())


class PromptedAgentEnv(AgentEnv):
    def __init__(self, task: Any, arm: str) -> None:
        super().__init__(task)
        self.arm = arm

    def prompt(self) -> list[int]:
        system = rule_system(CODING_SYSTEM, self.tools, self.arm)
        conversation = [{"role": "user", "content": self.task.request}]
        return initial_prompt(system, self.tools, conversation)


def make_env(kind: str, arm: str, item: Any, llm_user: Any) -> Any:
    prompted = arm in PROMPTED_ARMS
    if kind == "dialogue":
        return PromptedDialogueEnv(item, llm_user, arm) if prompted else DialogueEnv(item, llm_user)
    return PromptedAgentEnv(item, arm) if prompted else AgentEnv(item)


def scenario_id(item: Any) -> str:
    return getattr(item, "dialogue_id", None) or item.task_id


def episode_meta(kind: str, arm: str, item: Any, sample: int, mock: bool) -> dict:
    scenario = scenario_id(item)
    return {
        "kind": kind,
        "scenario": scenario,
        "arm": arm,
        "sample": sample,
        "episode": f"{kind}|{scenario}|{arm}|{sample}",
        "model_path": ARMS[arm],
        "user_sim": USER_SIM_VERSION if kind == "dialogue" and not mock else None,
        "max_tokens": MAX_TOKENS,
    }


def interleaved_todo(kind: str, samples: int, arms: list[str], done: set[str], ids: list[str] | None,
                     mock: bool) -> list[dict]:  # fmt: skip
    pool = DIALOGUES if kind == "dialogue" else AGENT_TASKS
    items = [item for item in pool if not ids or scenario_id(item) in ids]
    todo = []
    for item in items:
        for sample in range(samples):
            for arm in arms:
                meta = episode_meta(kind, arm, item, sample, mock)
                if meta["episode"] not in done:
                    todo.append({"item": item, "meta": meta})
    return todo


def build_models(arms: list[str], mock: bool) -> tuple[dict[str, Any], Any]:
    if mock:
        return {arm: MockPolicyModel() for arm in arms}, None
    import tinker

    gate = asyncio.Semaphore(MAX_PARALLEL_REQUESTS)
    service = tinker.ServiceClient()
    base = service.create_sampling_client(base_model=FREE_MODEL).result()
    models = {}
    for arm in arms:
        path = ARMS[arm]
        client = service.create_sampling_client(model_path=path).result() if path else base
        models[arm] = TinkerModel(client, gate)
    return models, TinkerModel(base, gate, temperature=0.0)


def append_rows(path: Path, rows: list[dict]) -> None:
    with path.open("a") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


async def run_all(kind: str, todo: list[dict], paths: dict, models: dict, user_model: Any) -> None:
    llm_user = LlmUser(user_model) if (kind == "dialogue" and user_model is not None) else None
    episode_gate = asyncio.Semaphore(MAX_PARALLEL_EPISODES)
    max_turns = MAX_DIALOGUE_TURNS if kind == "dialogue" else MAX_AGENT_TURNS
    finished = 0

    async def one(entry: dict) -> None:
        nonlocal finished
        meta = entry["meta"]
        env = make_env(kind, meta["arm"], entry["item"], llm_user)
        seed = derived_seed(SEED, meta["episode"])
        async with episode_gate:
            try:
                rows, summary = await run_episode(
                    models[meta["arm"]], env, meta, max_turns=max_turns, seed=seed
                )
            except Exception as error:  # left for a resume, like v1's sampler
                print(f"  failed, left for a resume: {meta['episode']}: {error!r}", flush=True)
                return
        append_rows(paths["turns"], rows)
        append_rows(paths["episodes"], [summary])
        finished += 1
        stamp = time.strftime("%H:%M:%S")
        print(f"  {stamp} [{finished}/{len(todo)}] {meta['episode']}: "
              f"{summary['turns']} turns, {summary['end_reason']}", flush=True)  # fmt: skip

    await asyncio.gather(*(one(entry) for entry in todo))


def record_usage(ledger: Ledger, kind: str, models: dict, user_model: Any) -> None:
    for arm, model in models.items():
        if model.usage != Usage():
            ledger.record(f"final-multiturn-{kind}-{arm}", FREE_MODEL, model.usage)
    if user_model is not None and user_model.usage != Usage():
        ledger.record(f"final-multiturn-{kind}-usersim", FREE_MODEL, user_model.usage)


def check_frozen(mock: bool) -> None:
    if not mock and USER_SIM_VERSION != FROZEN_USER_SIM:
        raise SystemExit(f"user-sim version {USER_SIM_VERSION} is not the frozen {FROZEN_USER_SIM}")


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--kind", choices=("dialogue", "agent"), required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--arms", nargs="*", default=list(ARMS))
    parser.add_argument("--ids", nargs="*", default=None)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--out-dir", default=str(HERE))
    args = parser.parse_args(argv)
    check_frozen(args.mock)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: out_dir / f"{args.kind}.{name}.jsonl" for name in ("turns", "episodes")}
    done = {row["episode"] for row in read_rows(paths["episodes"])}
    todo = interleaved_todo(args.kind, args.samples, args.arms, done, args.ids, args.mock)
    print(f"{args.kind}: {len(todo)} episodes to run ({len(done)} already done)", flush=True)
    if not todo or not (args.yes or args.mock):
        return
    models, user_model = build_models(args.arms, args.mock)
    ledger = Ledger(None if args.mock else out_dir / "ledger.json")
    try:
        asyncio.run(run_all(args.kind, todo, paths, models, user_model))
    finally:
        record_usage(ledger, args.kind, models, user_model)


if __name__ == "__main__":
    main(sys.argv[1:])
