"""Shared paths, arm names and append-only JSONL helpers for the v2 main eval (runner R1)."""

from __future__ import annotations

import dataclasses
import fcntl
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parents[1]
V1 = V2.parent
for folder in (V1, V2 / "baselines", V2 / "evalset", V2 / "judge"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from budget import FREE_MODEL, Ledger, Usage  # noqa: E402

LEDGER_PATH = HERE / "ledger.json"
SAMPLES_PER_CASE = 8
EMAIL_CASE = "hf21-seven-messages"
EMAIL_SAMPLES = 160
EMAIL_CHUNK = 16
MAX_PARALLEL = 8

# PREREG arm name -> name in v2/baselines/arms.py (build_arms)
SAMPLED_ARMS = {
    "base": "base",
    "dpo_pub": "dpo_pub",
    "dpo_s0": "dpo_seed0",
    "dpo_s1": "dpo_seed1",
    "dpo_s2": "dpo_seed2",
    "sft_full": "sft_full",
    "sft_chosen": "sft_chosen",
    "prompt_rule_ex": "prompt_rule_example",
}
INFERENCE_ARMS = {"continue_detect": "continue_detect", "force_call": "eos_ban"}
ALL_ARMS = [*SAMPLED_ARMS, *INFERENCE_ARMS]


def out_dir(mock: bool) -> Path:
    path = HERE / ("mock" if mock else "") / "raw"
    path.mkdir(parents=True, exist_ok=True)
    return path


def raw_path(arm: str, mock: bool) -> Path:
    return out_dir(mock) / f"{arm}.raw.jsonl"


def judge_path(mock: bool) -> Path:
    return out_dir(mock).parent / "judge.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    """Rows of an append-only file; a torn last line (crash mid-write) is skipped."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def append_jsonl(path: Path, rows: list[dict]) -> None:
    """Append rows in one locked write, so a unit's rows land together."""
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    with path.open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        file.write(text)
        file.flush()
        fcntl.flock(file, fcntl.LOCK_UN)


def record_usage(step: str, usage: Usage, calls: int, mock: bool) -> None:
    """Add one ledger entry, holding a lock so the sampler and judge processes don't race."""
    if mock or (usage.prefill == 0 and usage.sampled == 0):
        return
    lock_path = HERE / ".ledger.lock"
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = Ledger(LEDGER_PATH)
        ledger.record(step, FREE_MODEL, usage)
        ledger.entries[-1]["calls"] = calls
        LEDGER_PATH.write_text(json.dumps(ledger.entries, indent=1))
        fcntl.flock(lock, fcntl.LOCK_UN)


def v2_cases() -> list:
    from load import load_cases

    return load_cases()


def email_case():
    from cases import eval_cases

    case = next(c for c in eval_cases() if c.case_id == EMAIL_CASE)
    return dataclasses.replace(case, samples=EMAIL_SAMPLES)


def all_cases() -> dict:
    cases = {case.case_id: case for case in v2_cases()}
    email = email_case()
    cases[email.case_id] = email
    return cases
