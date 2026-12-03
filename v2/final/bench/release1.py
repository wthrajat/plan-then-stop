"""Release-1 benchmarks (PREREG §4): When2Call and BFCL irrelevance for five arms.

- When2Call: a seeded 1,000-item subset of the official MCQ file (3,652 items), stratified by
  gold label with largest-remainder allocation. Scored generation-style with v2/bench's harness
  and its Inkling-base judge.
- BFCL: all 1,124 irrelevance + live_irrelevance items, scored with v2/bench's official rule.
- Arms: base, dpo_pub, sft_full, prompt_rule_ex (v2/baselines ``prompt_rule_example``) and
  continue_detect (base's own replies, continued once from a block opener when the turn ends
  after text with no call and the thinking names a declared tool, v2/baselines/arms.py logic).
- Greedy decoding (temperature 0), effort 0.9, single-sample requests with seed 0, 4096-token
  cap (v2/bench settings); continuations use arms.py's 1,200-token cap.
- Noise floor: base is run a second time (``base_rep``) on 200 items per benchmark.

Arms are interleaved in time: items run in a seeded shuffled order, a few items at a time, and
every arm of an item is sampled together. Rows are appended as they finish, so a stopped run
resumes without re-sampling anything.

    python release1.py select                  # writes items/selection.json once
    python release1.py run --phase noise --yes
    python release1.py run --phase main --yes
    python release1.py run --phase main --mock --limit 6   # offline stub, writes mock/
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import json
import random
import sys
import time
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

HERE = Path(__file__).resolve().parent
V2 = HERE.parents[1]
sys.path.insert(0, str(V2 / "bench"))
sys.path.insert(0, str(V2 / "baselines"))

import arms as baseline_arms  # noqa: E402
import bench_common as common  # noqa: E402
import bfcl  # noqa: E402
import when2call  # noqa: E402
from budget import FREE_MODEL, HARD_CAP_USD, Ledger, Usage, approve  # noqa: E402
from cases import Case  # noqa: E402
from render import END_SAMPLING, MESSAGE_MODEL, close_turn, decision_prefix  # noqa: E402

SELECTION_PATH = HERE / "items" / "selection.json"
LEDGER_PATH = HERE / "ledger.json"
PROGRESS_PATH = HERE / "PROGRESS.md"
PAUSE_PATH = HERE / "PAUSE"  # touch to pause a running sampler; remove before resuming
ARMS_JSON = V2 / "baselines" / "arms.json"

ITEM_SEED = 0  # When2Call subset and BFCL noise subset
NOISE_SEED = 1  # the 200-item noise slices
ORDER_SEED = 2  # the shuffled order items are sampled in
W2C_N = 1000
NOISE_N = 200
MAX_TOKENS = 4096  # v2/bench default for BFCL and When2Call
CONTINUE_MAX_TOKENS = baseline_arms.CONTINUE_MAX_TOKENS
SEED = common.SAMPLING_SEED
ITEMS_IN_FLIGHT = 6
MAX_CONCURRENCY = 8  # the most the coordinator has allowed (2026-11-27); the brief's default is 4
PROGRESS_EVERY_S = 30 * 60
LEDGER_EVERY_ITEMS = 50

SAMPLED_ARMS = ("base", "dpo_pub", "sft_full", "prompt_rule_ex")
PHASE_ARMS = {"noise": ("base", "base_rep"), "main": SAMPLED_ARMS}
PROMPT_RULE_EX = baseline_arms.PROMPTS["prompt_rule_example"]


# --- item selection ------------------------------------------------------------------------


def allocate(counts: dict[str, int], n: int) -> dict[str, int]:
    """Proportional allocation by largest remainder; ties go to the earlier stratum name."""
    total = sum(counts.values())
    exact = {key: n * count / total for key, count in counts.items()}
    shares = {key: int(value) for key, value in exact.items()}
    left = n - sum(shares.values())
    order = sorted(counts, key=lambda key: (-(exact[key] - shares[key]), key))
    for key in order[:left]:
        shares[key] += 1
    return shares


def stratified(strata: dict[str, list[str]], n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    shares = allocate({key: len(ids) for key, ids in strata.items()}, n)
    chosen = []
    for key in sorted(strata):
        chosen += rng.sample(sorted(strata[key]), shares[key])
    return sorted(chosen)


def _strata(items: list[common.Item], key) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for item in items:
        groups.setdefault(key(item), []).append(item.item_id)
    return groups


def w2c_gold(item: common.Item) -> str:
    return item.meta["row"]["correct_answer"]


def bfcl_category(item: common.Item) -> str:
    return item.meta["category"]


def load_w2c() -> list[common.Item]:
    return when2call.load_items(argparse.Namespace(split="mcq"))


def load_bfcl() -> list[common.Item]:
    categories = ",".join(bfcl.IRRELEVANCE_CATEGORIES)
    namespace = argparse.Namespace(categories=categories, per_category=None, seed=ITEM_SEED)
    return bfcl.load_items(namespace)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_selection() -> dict:
    w2c, irrelevance = load_w2c(), load_bfcl()
    w2c_ids = stratified(_strata(w2c, w2c_gold), W2C_N, ITEM_SEED)
    w2c_chosen = [item for item in w2c if item.item_id in set(w2c_ids)]
    bfcl_ids = sorted(item.item_id for item in irrelevance)
    w2c_file = when2call.DATA / when2call.SPLITS["mcq"]
    bfcl_files = [bfcl.DATA / f"BFCL_v4_{name}.json" for name in bfcl.IRRELEVANCE_CATEGORIES]
    return {
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "when2call": {
            "file": str(w2c_file.relative_to(V2)),
            "sha256": _sha256(w2c_file),
            "population": {k: len(v) for k, v in sorted(_strata(w2c, w2c_gold).items())},
            "method": "stratified by correct_answer, largest-remainder allocation, "
            "random.Random(seed).sample per stratum in sorted-stratum order",
            "seed": ITEM_SEED,
            "n": len(w2c_ids),
            "strata": {k: len(v) for k, v in sorted(_strata(w2c_chosen, w2c_gold).items())},
            "ids": w2c_ids,
        },
        "bfcl": {
            "files": {str(p.relative_to(V2)): _sha256(p) for p in bfcl_files},
            "n": len(bfcl_ids),
            "strata": {k: len(v) for k, v in sorted(_strata(irrelevance, bfcl_category).items())},
            "ids": bfcl_ids,
        },
        "noise": {
            "seed": NOISE_SEED,
            "method": "stratified (When2Call by gold label, BFCL by category) from the sets above",
            "when2call": stratified(_strata(w2c_chosen, w2c_gold), NOISE_N, NOISE_SEED),
            "bfcl": stratified(_strata(irrelevance, bfcl_category), NOISE_N, NOISE_SEED),
        },
    }


def _frozen_part(selection: dict) -> dict:
    return {key: value for key, value in selection.items() if key != "written_at"}


def write_selection(path: Path = SELECTION_PATH) -> dict:
    """Write the selection once; later calls only check that it still recomputes the same."""
    selection = build_selection()
    if path.exists():
        saved = json.loads(path.read_text())
        if _frozen_part(saved) != _frozen_part(selection):
            raise SystemExit(f"{path} no longer matches the recomputed selection")
        return saved
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(selection, indent=1))
    return selection


# --- arms ----------------------------------------------------------------------------------


def checkpoints() -> dict[str, str | None]:
    registry = json.loads(ARMS_JSON.read_text())
    return {
        "base": None,
        "base_rep": None,
        "dpo_pub": registry["dpo_pub"]["checkpoint"],
        "sft_full": registry["sft_full"]["checkpoint"],
        "prompt_rule_ex": None,
    }


def with_rule_prompt(item: common.Item) -> common.Item:
    """arms.with_system_prompt for a bench item: the rule after any system message it has."""
    text = PROMPT_RULE_EX.format(tool=item.tools[0]["name"]) if item.tools else PROMPT_RULE_EX
    messages = list(item.messages)
    if messages and messages[0]["role"] == "system":
        merged = f"{messages[0]['content']}\n\n{text}"
        messages[0] = {**messages[0], "content": merged}
    else:
        messages.insert(0, {"role": "system", "content": text})
    return dataclasses.replace(item, messages=messages)


def item_for(arm: str, item: common.Item) -> common.Item:
    return with_rule_prompt(item) if arm == "prompt_rule_ex" else item


def v1_case(item: common.Item) -> Case:
    """The view of an item arms.thinking_names_tool needs: its id and its declared tools."""
    return Case(
        case_id=item.item_id,
        split="bench",
        family="bench",
        expect="none",
        tools=list(item.tools or []),
        conversation=list(item.messages),
        samples=1,
        temperature=0.0,
    )


# --- sampling ------------------------------------------------------------------------------


class Sampler:
    """One client per checkpoint behind a single 4-request gate, adding up tokens used."""

    def __init__(self, clients: dict[str | None, Any], parallel: int = common.MAX_PARALLEL):
        self.clients = clients
        self.parallel = parallel
        self.gate = asyncio.Semaphore(parallel)
        self.usage = Usage()
        self.failures: list[str] = []

    async def sample(self, model_path: str | None, prompt: list[int], max_tokens: int) -> Any:
        import tinker

        params = tinker.SamplingParams(
            max_tokens=max_tokens, temperature=0.0, stop=[END_SAMPLING], seed=SEED
        )
        model_input = tinker.ModelInput.from_ints(prompt)
        client = self.clients[model_path]
        async with self.gate:
            reply = await common.with_retries(
                lambda: client.sample(prompt=model_input, num_samples=1, sampling_params=params)
            )
        sequence = reply.sequences[0]
        self.usage += Usage(prefill=len(prompt), sampled=len(sequence.tokens))
        return sequence


def stop_type_of(sequence: Any) -> str:
    return str(sequence.stop_reason).rsplit(".", 1)[-1].lower()


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def base_row(bench: str, item_id: str, arm: str, tokens: list[int], stop_type: str) -> dict:
    return {
        "bench": bench,
        "item_id": item_id,
        "arm": arm,
        "sample": 0,
        "model": FREE_MODEL,
        "effort": common.EFFORT,
        "temperature": 0.0,
        "seed": SEED,
        "tokens": tokens,
        "stop_type": stop_type,
        "text": common.load_renderer()[1].decode(tokens),
        "parsed": common.parse_turn(tokens, stop_type),
    }


# --- the store: append-only JSONL per (benchmark, arm, kind) --------------------------------


class Store:
    def __init__(self, root: Path):
        self.root = root
        self.rows: dict[Path, dict[str, dict]] = {}

    def path(self, bench: str, arm: str, kind: str = "raw") -> Path:
        name = f"{arm}.raw.jsonl" if kind == "raw" else f"{arm}.{kind}.raw.jsonl"
        return self.root / bench / name

    def get(self, path: Path) -> dict[str, dict]:
        if path not in self.rows:
            self.rows[path] = {row["item_id"]: row for row in common.read_jsonl(path)}
        return self.rows[path]

    def find(self, bench: str, arm: str, item_id: str, kind: str = "raw") -> dict | None:
        return self.get(self.path(bench, arm, kind)).get(item_id)

    def add(self, bench: str, arm: str, row: dict, kind: str = "raw") -> None:
        path = self.path(bench, arm, kind)
        if row["item_id"] in self.get(path):
            raise RuntimeError(f"refusing to write a second row for {row['item_id']} in {path}")
        common.append_jsonl(path, [row])
        self.rows[path][row["item_id"]] = row


# --- one item through every stage ----------------------------------------------------------


@dataclasses.dataclass
class Job:
    bench: str
    item: common.Item
    arms: tuple[str, ...]


async def generate(sampler: Sampler, store: Store, job: Job, arm: str, paths: dict) -> None:
    if store.find(job.bench, arm, job.item.item_id):
        return
    sampled = item_for(arm, job.item)
    prompt = common.prompt_tokens(sampled, common.EFFORT)
    started = _now()
    sequence = await sampler.sample(paths[arm], prompt, MAX_TOKENS)
    row = base_row(job.bench, job.item.item_id, arm, [int(t) for t in sequence.tokens],
                   stop_type_of(sequence))
    row.update(model_path=paths[arm], max_tokens=MAX_TOKENS, prompt_tokens=len(prompt),
               system_prompt=arm == "prompt_rule_ex", started_at=started, finished_at=_now())
    store.add(job.bench, arm, row)


def should_continue(item: common.Item, tokens: list[int], stop_type: str) -> tuple[bool, bool]:
    """(detector fired, turn ends after text with no call), as arms._continue_row decides."""
    fired = baseline_arms.thinking_names_tool(v1_case(item), tokens, stop_type)
    return fired, baseline_arms.ends_after_text_without_call(tokens, stop_type)


async def continue_detect(sampler: Sampler, store: Store, job: Job) -> None:
    """continue_detect on base's own reply: one forced block opener, greedy, 1,200 tokens."""
    item_id = job.item.item_id
    first = store.find(job.bench, "base", item_id)
    if first is None or store.find(job.bench, "continue_detect", item_id):
        return
    tokens, stop_type = list(first["tokens"]), first["stop_type"]
    fired, ends_after_text = should_continue(job.item, tokens, stop_type)
    extra = {"extra_tokens": 0, "extra_prefill": 0, "continued": False}
    started = _now()
    if fired and ends_after_text:
        prompt = common.prompt_tokens(job.item, common.EFFORT)
        prefix = decision_prefix(close_turn(tokens, stop_type)[0])
        request = [*prompt, *prefix, MESSAGE_MODEL]
        sequence = await sampler.sample(None, request, CONTINUE_MAX_TOKENS)
        tokens = [*prefix, MESSAGE_MODEL, *[int(t) for t in sequence.tokens]]
        stop_type = stop_type_of(sequence)
        extra = {"extra_tokens": len(sequence.tokens) + 1, "extra_prefill": len(request),
                 "continued": True}
    row = base_row(job.bench, item_id, "continue_detect", tokens, stop_type)
    row.update(first_tokens=first["tokens"], first_stop_type=first["stop_type"],
               detector_fired=fired, ends_after_text=ends_after_text, rounds=int(extra["continued"]),
               continue_max_tokens=CONTINUE_MAX_TOKENS, started_at=started, finished_at=_now(),
               **extra)
    store.add(job.bench, "continue_detect", row)


def judge_item(item: common.Item, reply_row: dict) -> common.Item | None:
    """The official judge prompt for a reply that needs one; None for calls and cut-offs."""
    if not when2call.needs_judge(reply_row["parsed"]):
        return None
    prompt = when2call.judge_prompt(item, reply_row["parsed"]["visible"].strip())
    return common.Item(item.item_id, [{"role": "user", "content": prompt}])


async def _judge_once(sampler: Sampler, store: Store, job: Job, arm: str, kind: str,
                      judged: common.Item) -> dict:
    prompt = common.prompt_tokens(judged, common.EFFORT)
    started = _now()
    sequence = await sampler.sample(None, prompt, when2call.JUDGE_MAX_TOKENS)
    row = base_row("when2call-judge", job.item.item_id, f"judge-of-{arm}",
                   [int(t) for t in sequence.tokens], stop_type_of(sequence))
    row.update(max_tokens=when2call.JUDGE_MAX_TOKENS, started_at=started, finished_at=_now())
    store.add(job.bench, arm, row, kind)
    return row


async def judge(sampler: Sampler, store: Store, job: Job, arm: str) -> None:
    """Judge one When2Call reply; one retry with the official message if it does not parse.
    continue_detect replies that were not continued keep base's verdict (same reply)."""
    reply = store.find(job.bench, arm, job.item.item_id)
    if reply is None or (arm == "continue_detect" and not reply["continued"]):
        return
    judged = judge_item(job.item, reply)
    if judged is None:
        return
    first = store.find(job.bench, arm, job.item.item_id, "judge")
    if first is None:
        first = await _judge_once(sampler, store, job, arm, "judge", judged)
    if when2call.read_verdict(first["parsed"]["visible"]) is not None:
        return
    if store.find(job.bench, arm, job.item.item_id, "judge-retry"):
        return
    retry = common.Item(judged.item_id, [
        *judged.messages,
        {"role": "assistant", "content": first["parsed"]["visible"].strip()},
        {"role": "user", "content": when2call.RETRY_MESSAGE},
    ])
    await _judge_once(sampler, store, job, arm, "judge-retry", retry)


async def run_job(sampler: Sampler, store: Store, job: Job, paths: dict) -> None:
    try:
        await asyncio.gather(*(generate(sampler, store, job, arm, paths) for arm in job.arms))
        if "base" in job.arms and job.arms != PHASE_ARMS["noise"]:
            await continue_detect(sampler, store, job)
        if job.bench == "when2call":
            judged = [*job.arms, *(["continue_detect"] if "dpo_pub" in job.arms else [])]
            await asyncio.gather(*(judge(sampler, store, job, arm) for arm in judged))
    except Exception as error:  # left for the next pass; nothing partial is written
        sampler.failures.append(f"{job.bench}/{job.item.item_id}: {error!r}")
        print(f"  failed, left for a rerun: {job.bench}/{job.item.item_id}: {error!r}")


# --- scheduling, ledger and progress -------------------------------------------------------


def jobs_for(phase: str, selection: dict, limit: int | None) -> list[Job]:
    arms = PHASE_ARMS[phase]
    pools = {"when2call": load_w2c(), "bfcl": load_bfcl()}
    if phase == "noise":
        wanted = {bench: selection["noise"][bench] for bench in pools}
    else:
        wanted = {bench: selection[bench]["ids"] for bench in pools}
    jobs = []
    for bench, items in pools.items():
        keep = set(wanted[bench][:limit] if limit else wanted[bench])
        jobs += [Job(bench, item, arms) for item in items if item.item_id in keep]
    random.Random(ORDER_SEED).shuffle(jobs)
    return jobs


class Bookkeeper:
    """Records usage in the ledger every LEDGER_EVERY_ITEMS items and appends a progress note
    to PROGRESS.md every 30 minutes."""

    def __init__(self, phase: str, ledger: Ledger, store: Store, total: int, mock: bool):
        self.phase, self.ledger, self.store, self.total, self.mock = phase, ledger, store, total, mock
        self.recorded, self.done = Usage(), 0
        self.last_note = time.time()

    def item_done(self, sampler: Sampler) -> None:
        self.done += 1
        if self.done % 10 == 0:
            print(f"  {self.done}/{self.total} items ({_now()})", flush=True)
        if self.done % LEDGER_EVERY_ITEMS == 0:
            self.flush(sampler)
        if time.time() - self.last_note >= PROGRESS_EVERY_S:
            self.note(sampler)

    def flush(self, sampler: Sampler) -> None:
        used = sampler.usage
        delta = Usage(prefill=used.prefill - self.recorded.prefill,
                      sampled=used.sampled - self.recorded.sampled)
        if delta.prefill or delta.sampled:
            self.ledger.record(f"release1 {self.phase}", FREE_MODEL, delta)
        self.recorded = used

    def note(self, sampler: Sampler) -> None:
        self.last_note = time.time()
        if self.mock:
            return
        counts = {f"{p.parent.name}/{p.name}": len(rows) for p, rows in self.store.rows.items()}
        lines = [f"\n## {_now()} (auto, phase {self.phase})",
                 f"- items finished this run: {self.done}/{self.total}",
                 f"- failures so far: {len(sampler.failures)}",
                 f"- ledger total: ${self.ledger.spent_usd():.4f}",
                 *(f"- {name}: {count} rows" for name, count in sorted(counts.items()))]
        with PROGRESS_PATH.open("a") as file:
            file.write("\n".join(lines) + "\n")


async def run_jobs(sampler: Sampler, store: Store, jobs: list[Job], paths: dict,
                   keeper: Bookkeeper) -> None:
    slots = asyncio.Semaphore(max(ITEMS_IN_FLIGHT, sampler.parallel))

    async def one(job: Job) -> None:
        async with slots:
            if PAUSE_PATH.exists():  # graceful pause: in-flight items finish, no new ones start
                return
            await run_job(sampler, store, job, paths)
        keeper.item_done(sampler)

    await asyncio.gather(*(one(job) for job in jobs))


# --- clients -------------------------------------------------------------------------------


def _turn(message: Any) -> list[int]:
    from tinker_cookbook.renderers import Message

    renderer, _tokenizer = common.load_renderer()
    user = Message(role="user", content="Hi")
    prefix = len(renderer.build_generation_prompt([user]).to_ints())
    full = renderer.build_supervised_example([user, message])[0].to_ints()
    return full[prefix:-1] if full[-1] == END_SAMPLING else full[prefix:]


def _call(name: str) -> Any:
    from tinker_cookbook.renderers import Message, ThinkingPart, ToolCall

    body = ToolCall.FunctionBody(name=name, arguments="{}")
    thinking = [ThinkingPart(type="thinking", thinking=f"Call {name}.")]
    return Message(role="assistant", content=thinking, tool_calls=[ToolCall(function=body)])


def _text(thinking: str, text: str) -> Any:
    from tinker_cookbook.renderers import Message, TextPart, ThinkingPart

    parts = [ThinkingPart(type="thinking", thinking=thinking), TextPart(type="text", text=text)]
    return Message(role="assistant", content=parts)


def mock_message(item: common.Item) -> Any:
    """A call, a lead-in whose thinking names the tool, or a refusal, chosen by the item id."""
    kind = zlib.crc32(item.item_id.encode()) % 3 if item.tools else 2
    if kind == 0:
        return _call(item.tools[0]["name"])
    if kind == 1:
        return _text(f"I should use {item.tools[0]['name']}.", "Let me look that up.")
    return _text("No tool fits.", "I can't do that with the tools I have.")


class MockClient:
    """A stub sampler: canned replies for item prompts, a call for forced continuations and
    a parseable verdict for judge prompts. No network."""

    def __init__(self, items: list[common.Item]):
        self.by_prompt = {}
        for item in items:
            for arm in ("base", "prompt_rule_ex"):
                sampled = item_for(arm, item)
                self.by_prompt[tuple(common.prompt_tokens(sampled, common.EFFORT))] = item

    async def sample(self, prompt: Any, num_samples: int, sampling_params: Any) -> Any:
        ints = prompt.to_ints()
        if ints[-1] == MESSAGE_MODEL:
            tokens = _turn(_call("mock_tool"))[1:]
        elif tuple(ints) in self.by_prompt:
            tokens = _turn(mock_message(self.by_prompt[tuple(ints)]))
        else:
            verdict = json.dumps({"classification": "cannot_answer"})
            tokens = _turn(_text("Classify.", verdict))
        sequence = SimpleNamespace(tokens=tokens, stop_reason="stop")
        return SimpleNamespace(sequences=[sequence] * num_samples)


def make_clients(paths: dict, jobs: list[Job], mock: bool) -> dict:
    if mock:
        client = MockClient([job.item for job in jobs])
        return {path: client for path in set(paths.values())}
    import tinker

    service = tinker.ServiceClient()
    clients = {}
    for path in set(paths.values()):
        if path is None:
            clients[path] = service.create_sampling_client(base_model=FREE_MODEL).result()
        else:
            clients[path] = service.create_sampling_client(model_path=path).result()
    return clients


# --- commands ------------------------------------------------------------------------------


def out_root(mock: bool) -> Path:
    return HERE / ("mock/runs" if mock else "runs")


def judge_pending(store: Store, job: Job, arm: str) -> bool:
    reply = store.find(job.bench, arm, job.item.item_id)
    if job.bench != "when2call" or reply is None:
        return False
    if arm == "continue_detect" and not reply["continued"]:
        return False
    if judge_item(job.item, reply) is None:
        return False
    first = store.find(job.bench, arm, job.item.item_id, "judge")
    if first is None:
        return True
    parsed = when2call.read_verdict(first["parsed"]["visible"]) is not None
    return not parsed and store.find(job.bench, arm, job.item.item_id, "judge-retry") is None


def missing(store: Store, jobs: list[Job]) -> list[Job]:
    """Jobs with any arm, continuation or needed judge row not yet written."""
    left = []
    for job in jobs:
        arms = list(job.arms)
        if "dpo_pub" in arms:
            arms.append("continue_detect")
        absent = any(store.find(job.bench, arm, job.item.item_id) is None for arm in arms)
        if absent or any(judge_pending(store, job, arm) for arm in arms):
            left.append(job)
    return left


def run(args: argparse.Namespace) -> None:
    selection = json.loads(SELECTION_PATH.read_text()) if not args.mock else build_selection()
    if not args.mock:
        write_selection()  # refuses to run if the saved ids no longer recompute
    jobs = jobs_for(args.phase, selection, args.limit)
    paths = {arm: checkpoints()[arm] for arm in PHASE_ARMS[args.phase]}
    store = Store(out_root(args.mock))
    ledger = Ledger(None if args.mock else LEDGER_PATH)
    worst = Usage(prefill=len(jobs) * 3000 * 8, sampled=len(jobs) * MAX_TOKENS * 8)
    approve(ledger, f"release1 {args.phase}", FREE_MODEL, worst, worst, budget=HARD_CAP_USD,
            assume_yes=args.yes or args.mock)
    if not 1 <= args.concurrency <= MAX_CONCURRENCY:
        raise SystemExit(f"--concurrency must be 1-{MAX_CONCURRENCY}")
    sampler = Sampler(make_clients(paths, jobs, args.mock), args.concurrency)
    keeper = Bookkeeper(args.phase, ledger, store, len(jobs), args.mock)
    for attempt in range(args.passes):
        todo = missing(store, jobs) if attempt else jobs
        if not todo or PAUSE_PATH.exists():
            break
        print(f"pass {attempt + 1}: {len(todo)} items, arms {', '.join(paths)}", flush=True)
        asyncio.run(run_jobs(sampler, store, todo, paths, keeper))
        keeper.flush(sampler)
    keeper.note(sampler)
    print(f"left after {args.passes} passes: {len(missing(store, jobs))} items; "
          f"failures logged: {len(sampler.failures)}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("select", help="write items/selection.json (ids before sampling)")
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--phase", choices=sorted(PHASE_ARMS), required=True)
    run_parser.add_argument("--limit", type=int, help="first N ids per benchmark (smoke/mock)")
    run_parser.add_argument("--passes", type=int, default=3)
    run_parser.add_argument("--concurrency", type=int, default=common.MAX_PARALLEL,
                            help="Tinker requests in flight; above 4 only on coordinator say-so")
    run_parser.add_argument("--mock", action="store_true")
    run_parser.add_argument("--yes", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "select":
        selection = write_selection()
        print(json.dumps({k: v.get("strata", v.get("seed")) for k, v in selection.items()
                          if isinstance(v, dict)}, indent=1))
    else:
        run(args)


if __name__ == "__main__":
    main()
