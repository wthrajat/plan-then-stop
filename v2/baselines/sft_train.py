"""SFT baselines: the same 40 pairs v1's seed-0 DPO adapter saw, trained with tinker-cookbook's
supervised loop, then a step chosen on v1's dev split with v1's rule.

Which 40 pairs. ``train_dpo`` calls ``dataset.set_epoch(seed=0)`` before the first epoch, and
v1's ``PairDataset.set_epoch`` shuffles the pair list with ``random.Random(0)``. So the 40 pairs
of steps 0-4 are the first 40 *after* that shuffle, not the first 40 in file order. Their mix
(15 call_after_thinking, 3 call_after_plan, 9 text_after_thinking, 9 stop_after_call,
4 stop_after_answer, 27 prompts) matches LAB_NOTEBOOK.md section 21.1; the first 40 in file
order do not (10/3/12/11/4, 28 prompts). This script uses the shuffled 40, in the order DPO
saw them.

Variants:

- ``sft_chosen``: each pair's prompt and shared prefix, then its chosen tokens; the loss is on
  the chosen tokens only. These are exactly the tokens DPO scored on the chosen side.
- ``sft_full``: each pair's whole rescued turn, with the loss on the whole completion (the
  assistant turn) and none on the prompt. For a call pair that is the turn with the model's
  own call (the forced call after the thinking, or the continuation after the lead-in, the
  first valid one as v1 took it); for a guard pair it is the original turn.

Matched compute: batch 8, so steps 0-4 see the 40 examples once, in DPO's order, at DPO's
learning rates (1e-4 decaying linearly over a 25-step schedule). Rank 32 and the default LoRA
targets (MLP, attention, unembedding) are the same as DPO's. To give the dev rule a dose curve
the run goes on to 25 steps (5 passes over the 40; later passes reshuffled with
``Random(epoch)``), saving every 5 steps, as v1's runs did. Step 5 is the compute-matched one.

Commands:

    python sft_train.py data                          # writes sft/*.examples.jsonl
    python sft_train.py train --variant sft_chosen --yes
    python sft_train.py dev --variant sft_chosen --yes   # dev rule, step by step
    python sft_train.py select --variant sft_chosen --cleanup --yes
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
V1 = HERE.parents[1]
sys.path.insert(0, str(V1))

import chz  # noqa: E402
import tinker  # noqa: E402
import torch  # noqa: E402
from tinker_cookbook.supervised.common import datum_from_model_input_weights  # noqa: E402
from tinker_cookbook.supervised.types import SupervisedDataset, SupervisedDatasetBuilder  # noqa: E402

import evaluate  # noqa: E402
import probe  # noqa: E402
from budget import FREE_MODEL, Ledger, Usage, approve  # noqa: E402
from cases import dev_cases, train_cases  # noqa: E402
from dpo_data import PairDataset, load_pairs  # noqa: E402
from label import label_rows  # noqa: E402
from sample import case_requests, expected_usage, pending, read_rows, run_requests, worst_usage  # noqa: E402

V1_RUNS = V1 / "runs" / "main"
OUT = HERE / "sft"
LEDGER_PATH = HERE / "ledger.json"
VARIANTS = ("sft_chosen", "sft_full")
SEEN_PAIRS = 40
BATCH_SIZE = 8
EPOCHS = 5  # 25 steps over 40 examples; step 5 is the compute-matched checkpoint
SAVE_EVERY = 5
LORA_RANK = 32
LEARNING_RATE = 1e-4
MAX_LENGTH = 8192
MAX_TOKENS = 2000
PARALLEL = 4
BUDGET_USD = 5.0
DELETE_POLL_SECONDS = 15


# --- data -------------------------------------------------------------------------------


def seen_pairs(path: Path = V1_RUNS / "pairs-both.train.jsonl") -> list[dict]:
    """The pairs of seed-0 DPO's first five steps, in the order it trained on them."""
    dataset = PairDataset(load_pairs(path), BATCH_SIZE, None)
    dataset.set_epoch(seed=0)
    return dataset.pairs[:SEEN_PAIRS]


def chosen_example(pair: dict) -> dict:
    context = [*pair["prompt"], *pair["shared"]]
    return {
        "pair_id": pair["pair_id"],
        "kind": pair["kind"],
        "tokens": [*context, *pair["chosen"]],
        "loss_from": len(context),
    }


def full_example(pair: dict, turn: list[int]) -> dict:
    expected = [*pair["shared"], *pair["chosen"]]
    if turn[: len(expected)] != expected:
        raise ValueError(f"{pair['pair_id']}: the rescued turn does not extend the pair")
    return {
        "pair_id": pair["pair_id"],
        "kind": pair["kind"],
        "tokens": [*pair["prompt"], *turn],
        "loss_from": len(pair["prompt"]),
    }


def _source_key(pair: dict) -> str:
    return pair["pair_id"].split("|", 1)[1]


def _first_valid_turns(labeled: list[dict]) -> dict[str, list[int]]:
    turns: dict[str, list[int]] = {}
    for row in labeled:
        if row["valid_call"]:
            turns.setdefault(row["source"], row["turn"])
    return turns


def rescued_turns(pairs: list[dict]) -> dict[str, list[int]]:
    """pair_id: the whole turn the pair's chosen side belongs to."""
    cases = train_cases()
    keys = {_source_key(pair) for pair in pairs}
    raw = [row for row in read_rows(V1_RUNS / "train.raw.jsonl") if row["key"] in keys]
    sources = {row["key"]: row for row in label_rows(cases, raw)}
    stops = list(sources.values())
    forced = _first_valid_turns(probe.forced_turns(cases, stops, V1_RUNS / "train.forced.jsonl"))
    continued = _first_valid_turns(
        probe.continued_turns(cases, stops, V1_RUNS / "train.continue.jsonl")
    )
    by_kind = {"call_after_thinking": forced, "call_after_plan": continued}
    turns = {}
    for pair in pairs:
        key = _source_key(pair)
        rescued = by_kind.get(pair["kind"], {key: sources[key]["turn"]})
        turns[pair["pair_id"]] = rescued[key]
    return turns


def build_examples() -> dict[str, list[dict]]:
    pairs = seen_pairs()
    turns = rescued_turns(pairs)
    return {
        "sft_chosen": [chosen_example(pair) for pair in pairs],
        "sft_full": [full_example(pair, turns[pair["pair_id"]]) for pair in pairs],
    }


def examples_path(variant: str) -> Path:
    return OUT / f"{variant}.examples.jsonl"


def write_examples() -> None:
    OUT.mkdir(exist_ok=True)
    for variant, examples in build_examples().items():
        lines = "".join(json.dumps(example) + "\n" for example in examples)
        examples_path(variant).write_text(lines)
        loss_tokens = sum(len(e["tokens"]) - e["loss_from"] for e in examples)
        total = sum(len(e["tokens"]) for e in examples)
        print(f"{variant}: {len(examples)} examples, {total:,} tokens, {loss_tokens:,} in the loss")


# --- training ---------------------------------------------------------------------------


def to_datum(example: dict) -> tinker.Datum:
    tokens = example["tokens"]
    weights = torch.zeros(len(tokens))
    weights[example["loss_from"] :] = 1.0
    model_input = tinker.ModelInput.from_ints(tokens)
    return datum_from_model_input_weights(model_input, weights, MAX_LENGTH)


class FixedOrderDataset(SupervisedDataset):
    """Epoch 0 in DPO's order; later epochs reshuffled with Random(epoch)."""

    def __init__(self, examples: list[dict], batch_size: int) -> None:
        self.original = list(examples)
        self.examples = list(examples)
        self.batch_size = batch_size

    def __len__(self) -> int:
        return -(-len(self.examples) // self.batch_size)

    def set_epoch(self, seed: int = 0) -> None:
        self.examples = list(self.original)
        if seed:
            random.Random(seed).shuffle(self.examples)

    def get_batch(self, index: int) -> list[tinker.Datum]:
        batch = self.examples[index * self.batch_size : (index + 1) * self.batch_size]
        return [to_datum(example) for example in batch]


def load_examples(variant: str) -> list[dict]:
    return read_rows(examples_path(variant))


@chz.chz
class ExamplesBuilder(SupervisedDatasetBuilder):
    examples_path: str
    batch_size: int = BATCH_SIZE

    def __call__(self) -> tuple[SupervisedDataset, SupervisedDataset | None]:
        examples = read_rows(Path(self.examples_path))
        return FixedOrderDataset(examples, self.batch_size), None


def sft_config(variant: str):
    from tinker_cookbook.supervised import train as supervised

    return supervised.Config(
        log_path=str(OUT / f"run-{variant}"),
        model_name=FREE_MODEL,
        recipe_name="plan_then_stop_sft_baseline",
        dataset_builder=ExamplesBuilder(examples_path=str(examples_path(variant))),
        renderer_name="tml_v0",
        learning_rate=LEARNING_RATE,
        lr_schedule="linear",
        num_epochs=EPOCHS,
        lora_rank=LORA_RANK,
        save_every=SAVE_EVERY,
        eval_every=0,
        infrequent_eval_every=0,
    )


def training_usage(examples: list[dict]) -> Usage:
    return Usage(trained=sum(len(example["tokens"]) for example in examples) * EPOCHS)


def _state_paths(log_path: Path) -> list[str]:
    from tinker_cookbook import checkpoint_utils

    if not (log_path / "checkpoints.jsonl").exists():
        return []
    records = checkpoint_utils.load_checkpoints_file(str(log_path))
    return [record.state_path for record in records if record.state_path]


def delete_states(log_path: Path, done: set[str]) -> None:
    """Delete training-state checkpoints (4.4 GB each) this run wrote; none will be resumed."""
    rest = tinker.ServiceClient().create_rest_client()
    for path in _state_paths(log_path):
        if path in done:
            continue
        try:
            rest.delete_checkpoint_from_tinker_path(path).result()
            print(f"  deleted training state {path}", flush=True)
        except Exception as error:
            print(f"  could not delete {path}: {error!r}", flush=True)
        done.add(path)


def _state_deleter(log_path: Path, stop: threading.Event, done: set[str]) -> None:
    while not stop.wait(DELETE_POLL_SECONDS):
        delete_states(log_path, done)


def train(variant: str, assume_yes: bool) -> None:
    from tinker_cookbook import checkpoint_utils
    from tinker_cookbook.supervised import train as supervised

    examples = load_examples(variant)
    usage = training_usage(examples)
    ledger = Ledger(LEDGER_PATH)
    approve(ledger, f"train {variant}", FREE_MODEL, usage, usage, budget=BUDGET_USD,
            assume_yes=assume_yes)
    config = sft_config(variant)
    log_path = Path(config.log_path)
    stop, done = threading.Event(), set()
    deleter = threading.Thread(target=_state_deleter, args=(log_path, stop, done), daemon=True)
    deleter.start()
    try:
        asyncio.run(supervised.main(config))
    finally:
        stop.set()
        deleter.join()
        delete_states(log_path, done)
        ledger.record(f"train {variant}", FREE_MODEL, usage)
    records = checkpoint_utils.load_checkpoints_file(str(log_path))
    saved = [{"name": r.name, "sampler_path": r.sampler_path} for r in records if r.sampler_path]
    (OUT / f"{variant}.checkpoints.json").write_text(json.dumps(saved, indent=1))
    print("saved:", [checkpoint["name"] for checkpoint in saved])


# --- dev selection ----------------------------------------------------------------------


def _checkpoints(variant: str) -> list[dict]:
    return json.loads((OUT / f"{variant}.checkpoints.json").read_text())


def dev_result(variant: str, checkpoint: dict, assume_yes: bool) -> dict:
    """Sample one checkpoint on v1's dev split and apply v1's eligibility rules."""
    name = checkpoint["name"]
    result_path = OUT / f"dev-{variant}-{name}.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    cases = dev_cases()
    out_path = OUT / f"dev-{variant}-{name}.raw.jsonl"
    todo = pending(case_requests(cases, MAX_TOKENS), out_path)
    if todo:
        ledger = Ledger(LEDGER_PATH)
        approve(ledger, f"dev {variant} {name}", FREE_MODEL, expected_usage(todo),
                worst_usage(todo), budget=BUDGET_USD, assume_yes=assume_yes)
        client = tinker.ServiceClient().create_sampling_client(
            model_path=checkpoint["sampler_path"]
        )
        usage = run_requests(client, todo, out_path, parallel=PARALLEL)
        ledger.record(f"dev {variant} {name}", FREE_MODEL, usage)
    if pending(case_requests(cases, MAX_TOKENS), out_path):
        raise SystemExit("some dev requests failed; run again to resume")
    return _score_dev(cases, checkpoint, out_path, result_path)


def _score_dev(cases: list, checkpoint: dict, out_path: Path, result_path: Path) -> dict:
    base = label_rows(cases, read_rows(V1_RUNS / "dev-base.raw.jsonl"))
    tuned = label_rows(cases, read_rows(out_path))
    base_summary = evaluate.summarize(base, evaluate.DEV_SPEC)
    tuned_summary = evaluate.summarize(tuned, evaluate.DEV_SPEC)
    evaluate.print_comparison(base_summary, tuned_summary)
    selection = evaluate.dev_checks(base_summary, tuned_summary)
    document = {"checkpoint": checkpoint, "base": base_summary, "lora": tuned_summary,
                "selection": selection}
    result_path.write_text(json.dumps(document, indent=1))
    return document


def select(results: list[dict]) -> tuple[dict | None, str]:
    """v1's step rule (LAB_NOTEBOOK.md 3.2, 6.2, 8, 11), checkpoints oldest first: the earliest
    eligible checkpoint with primed plan_then_stop at most 5%; else the final checkpoint if it
    is eligible; else the latest eligible one; else none."""
    for result in results:
        if result["selection"]["eligible"] and result["selection"]["fixed"]:
            return result, "earliest eligible checkpoint with primed plan_then_stop <= 5%"
    if results and results[-1]["selection"]["eligible"]:
        return results[-1], "final checkpoint, eligible, primed plan_then_stop above 5%"
    eligible = [result for result in results if result["selection"]["eligible"]]
    if eligible:
        return eligible[-1], "latest eligible checkpoint (final not eligible)"
    return None, "no checkpoint is eligible"


def run_dev(variant: str, assume_yes: bool) -> None:
    """Sample checkpoints oldest first and stop once the rule's first clause picks one."""
    checkpoints = _checkpoints(variant)
    results = []
    for checkpoint in checkpoints:
        results.append(dev_result(variant, checkpoint, assume_yes))
        if results[-1]["selection"]["eligible"] and results[-1]["selection"]["fixed"]:
            break
    picked, reason = select(results)
    print(f"\n{variant}: sampled {[r['checkpoint']['name'] for r in results]}; picked "
          f"{picked['checkpoint']['name'] if picked else None} ({reason})")


def _all_results(variant: str) -> list[dict]:
    results = []
    for checkpoint in _checkpoints(variant):
        path = OUT / f"dev-{variant}-{checkpoint['name']}.json"
        if path.exists():
            results.append(json.loads(path.read_text()))
    return results


def finish(variant: str, cleanup: bool) -> None:
    """Write the selection, keep its sampler checkpoint with no expiry, delete the others."""
    results = _all_results(variant)
    picked, reason = select(results)
    if picked is None:
        picked, reason = results[-1], f"{reason}; kept the last sampled checkpoint, flagged"
    document = {
        "variant": variant,
        "name": picked["checkpoint"]["name"],
        "sampler_path": picked["checkpoint"]["sampler_path"],
        "reason": reason,
        "sampled_on_dev": [r["checkpoint"]["name"] for r in results],
        "primed_plan_then_stop": picked["lora"][evaluate.DEV_PRIMED]["plan_then_stop"],
        "hyperparameters": {"lora_rank": LORA_RANK, "learning_rate": LEARNING_RATE,
                            "batch_size": BATCH_SIZE, "epochs": EPOCHS, "examples": SEEN_PAIRS},
    }
    (OUT / f"{variant}.selected.json").write_text(json.dumps(document, indent=1))
    print(json.dumps(document, indent=1))
    if cleanup:
        _cleanup(variant, document["sampler_path"])


def _cleanup(variant: str, keep: str) -> None:
    rest = tinker.ServiceClient().create_rest_client()
    rest.set_checkpoint_ttl_from_tinker_path(keep, None).result()
    print(f"  removed the expiry of {keep}")
    for checkpoint in _checkpoints(variant):
        if checkpoint["sampler_path"] != keep:
            rest.delete_checkpoint_from_tinker_path(checkpoint["sampler_path"]).result()
            print(f"  deleted {checkpoint['sampler_path']}")


def mock_check(variant: str) -> None:
    """Build the dataset and every batch offline, and print the learning-rate schedule."""
    from tinker_cookbook.utils.lr_scheduling import compute_schedule_lr_multiplier

    dataset, _ = ExamplesBuilder(examples_path=str(examples_path(variant)))()
    steps = len(dataset) * EPOCHS
    for epoch in range(EPOCHS):
        dataset.set_epoch(seed=epoch)
        for index in range(len(dataset)):
            step = epoch * len(dataset) + index
            batch = dataset.get_batch(index)
            rate = LEARNING_RATE * compute_schedule_lr_multiplier("linear", step, steps)
            loss = sum(sum(d.loss_fn_inputs["weights"].data) for d in batch)
            print(f"step {step:2d} lr {rate:.2e} examples {len(batch)} loss tokens {loss:.0f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("data", "train", "dev", "select"))
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--mock", action="store_true", help="train: build batches offline only")
    parser.add_argument("--cleanup", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    if args.command == "data":
        write_examples()
    elif args.command == "train" and args.mock:
        mock_check(args.variant)
    elif args.command == "train":
        train(args.variant, args.yes)
    elif args.command == "dev":
        run_dev(args.variant, args.yes)
    else:
        finish(args.variant, args.cleanup)


if __name__ == "__main__":
    main()
