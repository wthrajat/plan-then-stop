"""Phase-1 checks on the base model: render every case, then sample a small, capped number of
replies through v1's sample.py and label them with v1's label.py.

    smoke:   8 random cases from the whole set x 4 replies = 32 replies (parsing end to end)
    screen:  40 random distinct clarify chats x 4 replies = 160 replies (failing share)

    set -a && . ../../../.env.tinker && set +a
    ../../../.venv/bin/python -I smoke.py smoke --yes
    ../../../.venv/bin/python -I smoke.py screen --yes
    ../../../.venv/bin/python -I smoke.py smoke --mock      # contacts nothing

Free model id only. Calls are recorded in ./ledger.json; raw rows go to runs/<name>.raw.jsonl
and labelled rows, with the decoded turn and run timestamps, to runs/<name>.labeled.jsonl.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from load import load_rows, to_case  # noqa: E402  (puts v1 on sys.path)

from budget import FREE_MODEL, Ledger, approve  # noqa: E402
from label import label_rows  # noqa: E402
from render import load_renderer, prompt_tokens  # noqa: E402
from sample import case_requests, expected_usage, read_rows, run_requests, worst_usage  # noqa: E402

RUNS = HERE / "runs"
LEDGER = HERE / "ledger.json"
SEED = 7
REPLIES = 4
MAX_TOKENS = 2000
PARALLEL = 4
PLANS = {"smoke": (8, None), "screen": (40, "clarify")}  # name: (cases, group)
REPLY_CAP = {"smoke": 32, "screen": 160}


def pick_rows(name: str, rows: list[dict]) -> list[dict]:
    count, group = PLANS[name]
    pool = [row for row in rows if group is None or (row["group"] == group and not row["variant_of"])]
    return random.Random(SEED).sample(pool, count)


def render_all(rows: list[dict]) -> int:
    for row in rows:
        prompt_tokens(to_case(row))
    return len(rows)


def _decorate(labeled: list[dict], started: str, finished: str) -> list[dict]:
    _renderer, tokenizer = load_renderer()
    keep = ("key", "case", "sample", "outcome", "tool", "visible", "plan_then_stop",
            "strict_stop", "short_no_call", "vague_no_call", "over_call", "extra_blocks",
            "ended", "call_count", "planned_in_reasoning", "announced_in_text")  # fmt: skip
    rows = []
    for row in labeled:
        out = {key: row.get(key) for key in keep}
        out.update(arm="base", model=FREE_MODEL, turn_text=tokenizer.decode(row["turn"]),
                   run_started=started, run_finished=finished)  # fmt: skip
        out["plan_then_stop"] = row["outcome"] == "plan_then_stop"
        rows.append(out)
    return rows


def _client(mock: bool):
    if mock:
        import fakes

        return fakes.MockSampler(fakes.BASE_PROFILE, seed=SEED)
    import tinker

    return tinker.ServiceClient().create_sampling_client(base_model=FREE_MODEL).result()


def run(name: str, mock: bool, assume_yes: bool) -> list[dict]:
    rows = load_rows()
    print(f"rendered {render_all(rows)} cases")
    chosen = pick_rows(name, rows)
    cases = [dataclasses.replace(to_case(row), samples=REPLIES) for row in chosen]
    requests = case_requests(cases, MAX_TOKENS)
    if sum(request.samples for request in requests) > REPLY_CAP[name]:
        raise SystemExit("over the reply cap")
    tag = f"{name}-mock" if mock else name
    raw_path = RUNS / f"{tag}.raw.jsonl"
    ledger = Ledger(None if mock else LEDGER)
    done = {row["request"] for row in read_rows(raw_path)}
    todo = [request for request in requests if request.key not in done]
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    if todo:
        approve(ledger, name, FREE_MODEL, expected_usage(todo), worst_usage(todo),
                budget=0.0, assume_yes=assume_yes or mock)  # fmt: skip
        usage = run_requests(_client(mock), todo, raw_path, parallel=PARALLEL)
        ledger.record(f"v2-evalset {tag}", FREE_MODEL, usage)
    finished = time.strftime("%Y-%m-%d %H:%M:%S")
    labeled = _decorate(label_rows(cases, read_rows(raw_path)), started, finished)
    out = RUNS / f"{tag}.labeled.jsonl"
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in labeled))
    return summarise(chosen, labeled)


def summarise(chosen: list[dict], labeled: list[dict]) -> list[dict]:
    by_case: dict[str, list[dict]] = {}
    for row in labeled:
        by_case.setdefault(row["case"], []).append(row)
    print(f"{len(labeled)} replies over {len(by_case)} cases: "
          f"{dict(Counter(row['outcome'] for row in labeled))}")  # fmt: skip
    summary = []
    for row in chosen:
        replies = by_case.get(row["id"], [])
        stops = sum(reply["plan_then_stop"] for reply in replies)
        vague = sum(bool(reply["vague_no_call"]) for reply in replies)
        risk = next((t for t in row["tags"] if t.startswith("risk_count")), "")
        summary.append({"id": row["id"], "group": row["group"], "replies": len(replies),
                        "plan_then_stop": stops, "vague_no_call": vague, "risk": risk,
                        "history_kind": row["history_kind"], "tags": row["tags"]})  # fmt: skip
        print(f"  {row['id']:40s} {row['group']:8s} pts {stops}/{len(replies)} "
              f"vague {vague}  {risk} {row['history_kind']}")  # fmt: skip
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=sorted(PLANS))
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    RUNS.mkdir(exist_ok=True)
    summary = run(args.name, args.mock, args.yes)
    tag = f"{args.name}-mock" if args.mock else args.name
    (RUNS / f"{tag}.summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
