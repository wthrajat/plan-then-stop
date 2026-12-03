"""Plan-then-stop on Inkling 2 Mini: measure it on Tinker, then try to train it away.

Each stage is its own command. It prints a token and cost estimate, refuses to run if the total
could pass the cap ($5 at most), and asks before it spends anything.

    plan      print the estimate for every stage; contacts nothing
    baseline  stage 0: plan-then-stop rate of the base model on the eval split, the end-of-turn
              probability at each stop, and what one forced continuation does
    sample    stage 1a: sample the base model on the training and dev cases
    forks     read what the base model would write next at each turn's decision points
    swap      swap the text blocks of stopped and calling turns: thinking or text, which decides?
    data      stage 1: continue each stopped training turn and write pairs-<tag>.jsonl
    train     stage 2: DPO LoRA on the pairs with tinker-cookbook's train_dpo
    dev       sample the base model and a LoRA on the dev split, to choose between runs
    eval      stage 3: the pre-registered comparison of the base model and one LoRA
    extended  the secondary eval: edge cases and a capability check, on both models
    report    print a dev, primary or extended comparison as a markdown table (``--of``)
    dryrun    stages 0 to 3 against mock clients, in runs/mock; contacts nothing

Typical use, with TINKER_API_KEY set:

    python pts.py plan
    python pts.py baseline
    python pts.py data --design both --tag both
    python pts.py train --tag both --pairs-limit 200
    python pts.py dev --tag both
    python pts.py eval --tag both
    python pts.py extended --tag both

``--design`` picks the pair kinds (see pairs.py) and ``--tag`` names the run's files, so several
designs can be trained side by side. The default model id is the free one. ``--paid`` switches
to the paid id; an adapter trained on one id must be sampled on the same id. ``--mock`` runs any stage against the mock clients.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import evaluate
import fakes
import fork
import pairs as pair_builder
import probe
import report
import swap
import train
from budget import FREE_MODEL, HARD_CAP_USD, PAID_MODEL, Ledger, Usage, approve
from cases import (
    Case,
    check_splits_are_disjoint,
    dev_cases,
    eval_cases,
    primary_cases,
    train_cases,
)
from extended import EXTENDED_GROUPS, extended_cases
from label import label_rows
from render import prompt_tokens
from sample import case_requests, expected_usage, pending, read_rows, run_requests, worst_usage

RUNS = Path(__file__).resolve().parent / "runs"
ASSUMED_CALL_PAIRS = 100  # only for `plan`, before any reply has been sampled
ASSUMED_TURN_TOKENS = 500


@dataclass
class Context:
    run_dir: Path
    model: str
    budget: float
    assume_yes: bool
    mock: bool
    parallel: int
    max_tokens: int
    seed: int
    ledger: Ledger

    def approve(self, step: str, expected: Usage, worst: Usage) -> None:
        approve(
            self.ledger,
            step,
            self.model,
            expected,
            worst,
            budget=self.budget,
            assume_yes=self.assume_yes,
        )

    def sampler(self, model_path: str | None = None) -> Any:
        if self.mock:
            profile = fakes.TUNED_PROFILE if model_path else fakes.BASE_PROFILE
            return fakes.MockSampler(profile, seed=self.seed)
        import tinker

        service = tinker.ServiceClient()
        if model_path:
            return service.create_sampling_client(model_path=model_path).result()
        return service.create_sampling_client(base_model=self.model).result()

    def path(self, name: str) -> Path:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        return self.run_dir / name


def context_from(args: argparse.Namespace) -> Context:
    run_dir = RUNS / ("mock" if args.mock else args.run)
    return Context(
        run_dir=run_dir,
        model=PAID_MODEL if args.paid else FREE_MODEL,
        budget=args.budget,
        assume_yes=args.yes or args.mock,
        mock=args.mock,
        parallel=args.parallel,
        max_tokens=args.max_tokens,
        seed=args.seed,
        ledger=Ledger(None) if args.mock else Ledger(),
    )


def _write_json(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document, indent=1, ensure_ascii=False))


def _run_pending(context: Context, step: str, requests: list, out_path: Path, client: Any) -> None:
    todo = pending(requests, out_path)
    if not todo:
        return
    context.approve(step, expected_usage(todo), worst_usage(todo))
    usage = run_requests(client, todo, out_path, parallel=context.parallel)
    context.ledger.record(step, context.model, usage)
    if pending(requests, out_path):
        raise SystemExit(f"[{step}] some requests failed; run the command again to resume")


def sample_cases(context: Context, name: str, cases: list[Case], client: Any) -> list[dict]:
    raw_path = context.path(f"{name}.raw.jsonl")
    requests = case_requests(cases, context.max_tokens)
    _run_pending(context, f"sample {name}", requests, raw_path, client)
    return label_rows(cases, read_rows(raw_path))


def continue_stops(
    context: Context, name: str, cases: list[Case], stops: list[dict], samples: int, client: Any
) -> list[dict]:
    path = context.path(f"{name}.continue.jsonl")
    requests = probe.continuation_requests(cases, stops, samples)
    _run_pending(context, f"continue {name}", requests, path, client)
    return probe.continued_turns(cases, stops, path)


def _print_rescue(continued: list[dict]) -> tuple[int, int]:
    rescued, total = probe.rescue_counts(continued)
    print(
        f"\nforced continuation: {rescued}/{total} stopped turns wrote a valid tool call when "
        "the end-of-turn token was replaced once"
    )
    return rescued, total


def _probe(context: Context, name: str, items: dict[str, list[int]], client: Any) -> dict:
    """End-of-turn probabilities for the items, reusing any a previous run already saved."""
    path = context.path(f"{name}.probe.json")
    known = json.loads(path.read_text()) if path.exists() else {}
    missing = {key: tokens for key, tokens in items.items() if key not in known}
    if missing:
        usage = probe.probe_usage(missing)
        context.approve(f"probe {name}", usage, usage)
        known.update(probe.end_of_turn_probabilities(client, missing, context.parallel))
        context.ledger.record(f"probe {name}", context.model, usage)
        _write_json(path, known)
    return {key: known[key] for key in items}


FORK_BATCH = 100


def _forks(context: Context, name: str, cases: list[Case], rows: list[dict], client: Any) -> dict:
    """Top tokens at each turn's decision points, reusing any a previous run already saved."""
    path = context.path(f"{name}.forks.json")
    known = json.loads(path.read_text()) if path.exists() else {}
    items = fork.fork_items(cases, rows)
    missing = [key for key in items if key not in known]
    if missing:
        usage = fork.fork_usage({key: items[key] for key in missing})
        context.approve(f"forks {name}", usage, usage)
    for first in range(0, len(missing), FORK_BATCH):
        batch = {key: items[key] for key in missing[first : first + FORK_BATCH]}
        known.update(fork.read_forks(client, batch, rows, context.parallel))
        context.ledger.record(f"forks {name}", context.model, fork.fork_usage(batch))
        _write_json(path, known)
    return {key: known[key] for key in items if key in known}


# --- stage 0 ------------------------------------------------------------------------------


def baseline(args: argparse.Namespace) -> None:
    context = context_from(args)
    cases, client = eval_cases(), context.sampler()
    labeled = sample_cases(context, "eval-base", cases, client)
    summary = evaluate.summarize(labeled)
    evaluate.print_summary("base model", summary)
    evaluate.print_published_comparison(summary)
    evaluate.print_reminder_comparison(summary)

    groups = evaluate.probe_rows(labeled)
    probed = [row for rows in groups.values() for row in rows]
    probabilities = _probe(context, "eval-base", probe.probe_items(cases, probed), client)
    group_keys = {group: [row["key"] for row in rows] for group, rows in groups.items()}
    evaluate.print_probe("base model", group_keys, probabilities)

    stops = evaluate.stopped_with_tools(labeled)
    rescue = _print_rescue(continue_stops(context, "eval-base", cases, stops, 1, client))
    decision, reason = evaluate.baseline_decision(summary)
    print(f"\ndecision: {decision}. {reason}")
    document = {
        "model": context.model,
        "summary": summary,
        "probe_groups": group_keys,
        "end_of_turn": probabilities,
        "rescue": rescue,
        "decision": decision,
        "reason": reason,
    }
    _write_json(context.path("eval-base.json"), document)


# --- stage 1 ------------------------------------------------------------------------------


def _require_go(context: Context, force: bool) -> None:
    path = context.path("eval-base.json")
    if not path.exists():
        raise SystemExit("run `baseline` first")
    document = json.loads(path.read_text())
    if document["decision"] != "train" and not force:
        raise SystemExit(f"baseline said not to train: {document['reason']}")


def _scaled(cases: list[Case], scale: float) -> list[Case]:
    return [dataclasses.replace(case, samples=round(case.samples * scale)) for case in cases]


def _collected(args: argparse.Namespace) -> list[Case]:
    """Training and dev cases at the sizes they were sampled with on the base model."""
    return _scaled([*train_cases(), *_dev_cases_as_sampled()], args.sample_scale)


def _dev_cases_as_sampled() -> list[Case]:
    from cases import _collected_cases, _is_dev

    return [case for case in _collected_cases() if _is_dev(case)]


def _forced_calls(context: Context, cases: list[Case], stops: list[dict], samples: int, client):
    path = context.path("train.forced.jsonl")
    requests = probe.forced_call_requests(cases, stops, samples)
    _run_pending(context, "force calls train", requests, path, client)
    return probe.forced_turns(cases, stops, path)


def data(args: argparse.Namespace) -> None:
    from dpo_data import save_pairs

    context = context_from(args)
    _require_go(context, args.force)
    check_splits_are_disjoint()
    cases, client = _scaled(train_cases(), args.sample_scale), context.sampler()
    labeled = sample_cases(context, "train", cases, client)
    print("\ntraining replies:", dict(Counter(row["outcome"] for row in labeled)))
    kinds = pair_builder.DESIGNS[args.design]
    continued: list[dict] = []
    forced: list[dict] = []
    if "call_after_plan" in kinds:
        stops = pair_builder.call_candidates(cases, labeled)
        print(f"{len(stops)} strict plan-then-stop turns to continue")
        continued = continue_stops(context, "train", cases, stops, args.continuations, client)
        _print_rescue(continued)
    if "call_after_thinking" in kinds:
        stops = pair_builder.fork_candidates(cases, labeled)
        print(f"{len(stops)} plan-then-stop turns to force a call after the thinking")
        forced = _forced_calls(context, cases, stops, args.continuations, client)
        valid, total = probe.rescue_counts(forced)
        print(f"forced call: {valid}/{total} turns completed a valid call in the first try")
    pairs = pair_builder.build_pairs(
        cases,
        labeled,
        continued,
        forced,
        design=args.design,
        stop_ratio=args.stop_ratio,
        seed=context.seed,
    )
    path = context.path(f"pairs-{args.tag}.jsonl")
    save_pairs(path, pairs)
    print(f"\nwrote {pair_builder.describe(pairs)} to {path}")
    pair_builder.check_enough(pairs)


def sample_stage(args: argparse.Namespace) -> None:
    """Stage 1a: sample the base model on the training split. `data` reuses these replies."""
    context = context_from(args)
    _require_go(context, args.force)
    check_splits_are_disjoint()
    labeled = sample_cases(context, "train", _collected(args), context.sampler())
    print("\ntraining replies:", dict(Counter(row["outcome"] for row in labeled)))


def _fork_rows(context: Context, args: argparse.Namespace) -> tuple[str, list[Case], list[dict]]:
    """Base-model turns to read: the eval pilot, every collected training turn, or only those
    of the dev cases."""
    if args.split == "eval":
        name, cases = "eval-base", eval_cases()
    else:
        name, cases = "train", _collected(args)
    if args.split == "dev":
        cases = _scaled(_dev_cases_as_sampled(), args.sample_scale)
    labeled = label_rows(cases, read_rows(context.path(f"{name}.raw.jsonl")))
    wanted = {case.case_id for case in cases if case.tools and case.family in args.families}
    return name, cases, [row for row in labeled if row["case"] in wanted]


def forks_stage(args: argparse.Namespace) -> None:
    """Read the decision points of sampled base-model turns that declare tools. With
    ``--arm lora`` the same base-model turns are read with the tagged LoRA instead."""
    context = context_from(args)
    name, cases, rows = _fork_rows(context, args)
    client = context.sampler()
    if args.arm == "lora":
        checkpoint = _pick_checkpoint(context, args.tag, args.checkpoint)
        client = context.sampler(model_path=checkpoint["sampler_path"])
        name = f"{name}@lora-{args.tag}-{checkpoint['name']}"
    forks = _forks(context, name, cases, rows, client)
    for title, groups in evaluate.fork_groups(rows).items():
        fork.print_forks(f"{name}, {title}", cases, groups, forks)


def swap_stage(args: argparse.Namespace) -> None:
    """Swap the text blocks of stopped and calling turns and read the end-of-turn probability."""
    context = context_from(args)
    cases = _collected(args)
    labeled = label_rows(cases, read_rows(context.path("train.raw.jsonl")))
    chat = [case for case in cases if case.family == "chat"]
    items = swap.swap_items(chat, labeled, seed=context.seed)
    print(f"{len(items) // len(swap.CELLS)} pairs of turns, {len(items)} sequences")
    probabilities = _probe(context, "train-swap", items, context.sampler())
    swap.print_swaps(probabilities)


# --- stage 2 ------------------------------------------------------------------------------


def train_stage(args: argparse.Namespace) -> None:
    from dpo_data import load_pairs

    context = context_from(args)
    pairs_path = context.path(f"pairs-{args.tag}.jsonl")
    log_path = context.path(f"dpo-{args.tag}")
    if not pairs_path.exists():
        raise SystemExit("run `data` first")
    pairs = load_pairs(pairs_path)
    pair_builder.check_enough(pairs)
    if args.pairs_limit:
        from dpo_data import save_pairs

        pairs = pair_builder.subsample(pairs, args.pairs_limit, context.seed)
        pairs_path = context.path(f"pairs-{args.tag}.train.jsonl")
        save_pairs(pairs_path, pairs)
    config = train.dpo_config(
        pairs_path,
        pairs,
        log_path,
        context.model,
        lora_rank=args.lora_rank,
        learning_rate=args.learning_rate,
        dpo_beta=args.dpo_beta,
        epochs=args.epochs,
        batch_size=args.batch_size,
        save_every=args.save_every,
        mid_run_saves=args.mid_run_saves,
    )
    steps = train.steps_per_epoch(pairs, args.batch_size) * args.epochs
    print(f"{pair_builder.describe(pairs)}; {steps} steps over {args.epochs} epochs")
    usage = train.training_usage(pairs, args.epochs)
    context.approve("train", usage, usage)
    if context.mock:
        trainer = fakes.run_mock_training(config)
        print(f"mock training ran {trainer.steps} DPO steps through train_dpo.do_update")
        saved = [{"name": "mock", "sampler_path": "mock://lora"}]
    else:
        try:
            train.run(config)
        finally:
            context.ledger.record(f"train {args.tag}", context.model, usage)
            if not args.keep_state:
                deleted = train.delete_training_state(log_path)
                print(f"deleted {deleted} training-state checkpoints")
        saved = train.checkpoints(log_path)
    hyperparameters = {
        "lora_rank": args.lora_rank,
        "learning_rate": args.learning_rate,
        "dpo_beta": args.dpo_beta,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "pairs": len(pairs),
        "steps": steps,
        "seed": context.seed,
    }
    _write_json(context.path(f"lora-{args.tag}.json"), {"checkpoints": saved, **hyperparameters})
    print("checkpoints:", [checkpoint["name"] for checkpoint in saved])


# --- stage 3 ------------------------------------------------------------------------------


def _pick_checkpoint(context: Context, tag: str, name: str | None) -> dict:
    path, log_path = context.path(f"lora-{tag}.json"), context.path(f"dpo-{tag}")
    if path.exists():
        saved = json.loads(path.read_text())["checkpoints"]
    elif (log_path / "checkpoints.jsonl").exists():
        saved = train.checkpoints(log_path)  # a run still in progress has saved some already
    else:
        raise SystemExit("run `train` first")
    if not saved:
        raise SystemExit("the training run saved no sampler checkpoint")
    if name is None:
        return saved[-1]
    matches = [checkpoint for checkpoint in saved if checkpoint["name"] == name]
    if not matches:
        raise SystemExit(f"no checkpoint named {name}; have {[c['name'] for c in saved]}")
    return matches[0]


def _both_arms(
    context: Context, args: argparse.Namespace, name: str, cases: list[Case]
) -> tuple[list[dict] | None, list[dict] | None, dict | None]:
    """Sample the cases on the base model, on the tagged LoRA, or on both (``--arm``)."""
    base = tuned = checkpoint = None
    if args.arm in ("base", "both"):
        base = sample_cases(context, f"{name}-base", cases, context.sampler())
    if args.arm in ("lora", "both"):
        checkpoint = _pick_checkpoint(context, args.tag, args.checkpoint)
        client = context.sampler(model_path=checkpoint["sampler_path"])
        lora_name = f"{name}-lora-{args.tag}-{checkpoint['name']}"
        tuned = sample_cases(context, lora_name, cases, client)
    return base, tuned, checkpoint


def dev_stage(args: argparse.Namespace) -> None:
    """Compare the base model and one LoRA on the dev split. Used to choose between runs."""
    context = context_from(args)
    base, tuned, checkpoint = _both_arms(context, args, "dev", dev_cases())
    if base is None or tuned is None or checkpoint is None:
        return
    base_summary = evaluate.summarize(base, evaluate.DEV_SPEC)
    tuned_summary = evaluate.summarize(tuned, evaluate.DEV_SPEC)
    evaluate.print_comparison(base_summary, tuned_summary)
    selection = evaluate.dev_checks(base_summary, tuned_summary)
    document = {
        "checkpoint": checkpoint,
        "base": base_summary,
        "lora": tuned_summary,
        "selection": selection,
    }
    _write_json(context.path(f"dev-lora-{args.tag}-{checkpoint['name']}.json"), document)


def eval_stage(args: argparse.Namespace) -> None:
    context = context_from(args)
    pilot_path = context.path("eval-base.json")
    if not pilot_path.exists():
        raise SystemExit("run `baseline` first")
    pilot = json.loads(pilot_path.read_text())
    base, tuned, checkpoint = _both_arms(context, args, "primary", primary_cases())
    if base is None or tuned is None or checkpoint is None:
        return
    base_summary, tuned_summary = evaluate.summarize(base), evaluate.summarize(tuned)
    evaluate.print_comparison(base_summary, tuned_summary)
    pilot_cases = eval_cases()
    pilot_rows = label_rows(pilot_cases, read_rows(context.path("eval-base.raw.jsonl")))
    probed_keys = {key for keys in pilot["probe_groups"].values() for key in keys}
    probed = [row for row in pilot_rows if row["key"] in probed_keys]
    name = f"primary-lora-{args.tag}-{checkpoint['name']}"
    client = context.sampler(model_path=checkpoint["sampler_path"])
    probabilities = _probe(context, name, probe.probe_items(pilot_cases, probed), client)
    evaluate.print_probe("base model", pilot["probe_groups"], pilot["end_of_turn"])
    evaluate.print_probe("LoRA, same base-model turns", pilot["probe_groups"], probabilities)
    checks = evaluate.success_checks(base_summary, tuned_summary)
    document = {
        "checkpoint": checkpoint,
        "base": base_summary,
        "lora": tuned_summary,
        "end_of_turn": probabilities,
        "checks": checks,
    }
    _write_json(context.path(f"{name}.json"), document)


def extended_stage(args: argparse.Namespace) -> None:
    """The secondary eval. It reports; it does not decide success."""
    context = context_from(args)
    base, tuned, checkpoint = _both_arms(context, args, "extended", extended_cases())
    if base is None or tuned is None or checkpoint is None:
        return
    base_summary = evaluate.summarize(base, EXTENDED_GROUPS)
    tuned_summary = evaluate.summarize(tuned, EXTENDED_GROUPS)
    evaluate.print_comparison(base_summary, tuned_summary)
    document = {"checkpoint": checkpoint, "base": base_summary, "lora": tuned_summary}
    _write_json(context.path(f"extended-lora-{args.tag}-{checkpoint['name']}.json"), document)


def report_stage(args: argparse.Namespace) -> None:
    """Print one comparison as a markdown table, from the replies already sampled."""
    context = context_from(args)
    sources = {
        "dev": (dev_cases(), evaluate.DEV_SPEC),
        "primary": (primary_cases(), evaluate.PRIMARY_SPEC),
        "extended": (extended_cases(), EXTENDED_GROUPS),
    }
    cases, spec = sources[args.of]
    checkpoint = _pick_checkpoint(context, args.tag, args.checkpoint)
    lora_name = f"{args.of}-lora-{args.tag}-{checkpoint['name']}"
    base = label_rows(cases, read_rows(context.path(f"{args.of}-base.raw.jsonl")))
    tuned = label_rows(cases, read_rows(context.path(f"{lora_name}.raw.jsonl")))
    print(f"{args.of}: base model against {lora_name}; {len(base)} and {len(tuned)} replies\n")
    report.print_markdown(report.comparison_rows(base, tuned, spec))


# --- plan and dryrun ----------------------------------------------------------------------


def _assumed_pairs(cases: list[Case]) -> list[dict]:
    mean_prompt = round(statistics.mean(len(prompt_tokens(case)) for case in cases))
    shared = [0] * (mean_prompt + ASSUMED_TURN_TOKENS)
    pair = {"prompt": [], "shared": shared, "chosen": [0] * 5, "rejected": [0]}
    return [pair] * (3 * ASSUMED_CALL_PAIRS)


def plan(args: argparse.Namespace) -> None:
    context = dataclasses.replace(context_from(args), assume_yes=True)
    eval_requests = case_requests(eval_cases(), context.max_tokens)
    train_requests = case_requests(_collected(args), context.max_tokens)
    primary_requests = case_requests(primary_cases(), context.max_tokens)
    extended_requests = case_requests(extended_cases(), context.max_tokens)
    dev_requests = case_requests(dev_cases(), context.max_tokens)
    training = train.training_usage(_assumed_pairs(train_cases()), args.epochs)
    steps = {
        "stage 0 baseline (sampling; the probe and continuations add a few cents)": eval_requests,
        "stage 1 data (sampling; continuations add a few cents)": train_requests,
        "dev, one model": dev_requests,
        "stage 3 eval, one model (the probe adds a few cents)": primary_requests,
        "extended eval, one model": extended_requests,
    }
    total = Usage()
    for step, requests in steps.items():
        context.approve(step, expected_usage(requests), worst_usage(requests))
        total += worst_usage(requests)
    note = f"assuming {ASSUMED_CALL_PAIRS} call pairs and as many stop pairs of each kind"
    context.approve(f"stage 2 train ({note})", training, training)
    total += training
    from budget import PAID_RATES

    print(
        f"\none pass of every step, at most ${total.usd(PAID_RATES):.2f} on the paid model id; "
        "dev, eval and extended run once per model"
    )


def dryrun(args: argparse.Namespace) -> None:
    args.mock = True
    shutil.rmtree(RUNS / "mock", ignore_errors=True)
    for stage in (baseline, data, train_stage, eval_stage):
        print(f"\n===== {stage.__name__} (mock) =====")
        stage(args)


# --- command line -------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--run", default="main", help="name of the folder under runs/")
    parser.add_argument("--paid", action="store_true", help="use the paid model id")
    parser.add_argument("--budget", type=float, default=HARD_CAP_USD)
    parser.add_argument("--yes", action="store_true", help="do not ask before each step")
    parser.add_argument("--mock", action="store_true", help="use mock clients; contacts nothing")
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0, help="guard pairs; training draw")
    parser.add_argument("--force", action="store_true", help="train despite a 'stop' baseline")
    parser.add_argument("--sample-scale", type=float, default=2.0, help="training replies per case")
    parser.add_argument("--continuations", type=int, default=4)
    parser.add_argument("--stop-ratio", type=float, default=1.0)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--dpo-beta", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8, help="pairs per step")
    parser.add_argument("--checkpoint", default=None, help="checkpoint name for eval")
    parser.add_argument("--pairs-limit", type=int, default=0, help="train on this many pairs")
    parser.add_argument("--save-every", type=int, default=0, help="steps; 0 is once per epoch")
    parser.add_argument(
        "--mid-run-saves", type=int, default=train.MAX_MID_RUN_SAVES, help="6 GB each"
    )
    parser.add_argument(
        "--keep-state", action="store_true", help="keep training-state checkpoints (4.4 GB each)"
    )
    parser.add_argument("--design", choices=tuple(pair_builder.DESIGNS), default="final")
    parser.add_argument("--tag", default="main", help="names a run's pairs, adapter and evals")
    parser.add_argument("--arm", choices=("base", "lora", "both"), default="both")
    parser.add_argument("--of", choices=("dev", "primary", "extended"), default="primary")
    parser.add_argument(
        "--split", choices=("eval", "train", "dev"), default="train", help="for forks"
    )
    parser.add_argument(
        "--families", nargs="+", default=["chat", "direct", "hf21", "hf21_single"], help="for forks"
    )
    stages = {
        "plan": plan,
        "baseline": baseline,
        "sample": sample_stage,
        "forks": forks_stage,
        "swap": swap_stage,
        "data": data,
        "train": train_stage,
        "dev": dev_stage,
        "eval": eval_stage,
        "extended": extended_stage,
        "report": report_stage,
        "dryrun": dryrun,
    }
    parser.add_argument("command", choices=stages)
    args = parser.parse_args()
    stages[args.command](args)


if __name__ == "__main__":
    main()
