"""Sample the pre-registered main eval (PREREG §2-§4), arms interleaved in time.

    python run_main.py --mock --limit-batches 2     # contacts nothing, writes mock/
    python run_main.py --yes --parallel 6           # free id; resumable, append-only

Work is a list of units (arm, case, first sample, count). Cases are shuffled once (seed
20261127) and cut into batches of 10; inside a batch every case is sampled by every arm in
turn, so all arms move through the eval together. The email chat's 10 chunks of 16 are spread
over the first batches the same way. When a base unit lands, its continue_detect and
force_call units go to the front of the queue and run on those exact base replies.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
import traceback
from collections import deque
from dataclasses import dataclass

import common as cm
from budget import Usage

BATCH = 10
SHUFFLE_SEED = 20261127
FLUSH_EVERY_UNITS = 40
PROGRESS_EVERY_SECONDS = 30 * 60


@dataclass(frozen=True)
class Unit:
    arm: str  # PREREG name
    case: str
    first: int
    count: int
    batch: int


def case_units(case_ids: list[str], batch: int) -> list[Unit]:
    return [
        Unit(arm, case_id, 0, cm.SAMPLES_PER_CASE, batch)
        for case_id in case_ids
        for arm in cm.SAMPLED_ARMS
    ]


def email_units(batch: int, chunk: int) -> list[Unit]:
    first = chunk * cm.EMAIL_CHUNK
    return [Unit(arm, cm.EMAIL_CASE, first, cm.EMAIL_CHUNK, batch) for arm in cm.SAMPLED_ARMS]


def schedule(case_ids: list[str]) -> list[Unit]:
    """Round-robin over case batches; email chunks spread evenly over the batches."""
    order = sorted(case_ids)
    random.Random(SHUFFLE_SEED).shuffle(order)
    batches = [order[i : i + BATCH] for i in range(0, len(order), BATCH)]
    chunks = cm.EMAIL_SAMPLES // cm.EMAIL_CHUNK
    email_at = {round(k * len(batches) / chunks): k for k in range(chunks)}
    units: list[Unit] = []
    for index, batch in enumerate(batches):
        if index in email_at:
            units += email_units(index, email_at[index])
        units += case_units(batch, index)
    return units


def inference_units(base_unit: Unit) -> list[Unit]:
    return [
        Unit(arm, base_unit.case, base_unit.first, base_unit.count, base_unit.batch)
        for arm in cm.INFERENCE_ARMS
    ]


def done_units(mock: bool) -> dict[str, set[tuple[str, int]]]:
    done = {}
    for arm in cm.ALL_ARMS:
        rows = cm.read_jsonl(cm.raw_path(arm, mock))
        done[arm] = {(row["case"], row["unit_first"]) for row in rows}
    return done


def base_rows_of(unit: Unit, mock: bool) -> list[dict]:
    rows = cm.read_jsonl(cm.raw_path("base", mock))
    picked = [r for r in rows if r["case"] == unit.case and r["unit_first"] == unit.first]
    return sorted(picked, key=lambda row: row["sample"])


class Sampler:
    def __init__(self, args: argparse.Namespace) -> None:
        import arms

        self.arms = arms
        self.args = args
        self.mock = args.mock
        self.registry = arms.build_arms()
        self.cases = cm.all_cases()
        self.gate = asyncio.Semaphore(args.parallel)
        self.runners: dict[str, arms.Runner] = {}
        self.recorded: dict[str, Usage] = {}
        self.calls: dict[str, int] = {}
        self.failed_arms: dict[str, str] = {}
        self.queue: deque[Unit] = deque()
        self.units_done = 0
        self.unit_errors: list[dict] = []
        self.started = time.time()

    # --- clients ------------------------------------------------------------------------

    def open_clients(self) -> None:
        base_client = None
        for arm, registry_name in cm.SAMPLED_ARMS.items():
            try:
                client = self.arms.make_client(self.registry[registry_name], self.mock)
            except BaseException as error:  # noqa: BLE001 - SystemExit from make_client too
                self.failed_arms[arm] = f"{type(error).__name__}: {error}"
                continue
            self.runners[arm] = self.arms.Runner(client, self.gate)
            if arm == "base":
                base_client = client
        for arm in cm.INFERENCE_ARMS:
            if base_client is None:
                self.failed_arms[arm] = "base client unavailable"
                continue
            self.runners[arm] = self.arms.Runner(base_client, self.gate)

    # --- one unit -----------------------------------------------------------------------

    def prompt_for(self, unit: Unit):
        case = self.cases[unit.case]
        registry_name = cm.SAMPLED_ARMS[unit.arm]
        if registry_name in self.arms.PROMPTS:
            return self.arms.with_system_prompt(case, self.arms.PROMPTS[registry_name])
        return case

    async def sample_unit(self, unit: Unit) -> list[dict]:
        case = self.cases[unit.case]
        registry_name = cm.SAMPLED_ARMS[unit.arm]
        return await self.arms._sample_chunk(
            self.runners[unit.arm], registry_name, case, self.prompt_for(unit),
            unit.first, unit.count,
        )  # fmt: skip

    async def infer_unit(self, unit: Unit) -> list[dict]:
        case = self.cases[unit.case]
        first_rows = base_rows_of(unit, self.mock)
        if len(first_rows) != unit.count:
            raise RuntimeError(f"base unit incomplete: {len(first_rows)} rows")
        run = self.registry[cm.INFERENCE_ARMS[unit.arm]]["run"]
        return await run(self.runners[unit.arm], case, unit.count, first_rows=first_rows)

    def finish_rows(self, unit: Unit, rows: list[dict]) -> list[dict]:
        written = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        out = []
        for row in rows:
            registry_arm = row["arm"]
            row = self.arms._relabel(row, unit.arm)
            row.update(registry_arm=registry_arm, unit_first=unit.first,
                       schedule_batch=unit.batch, written_at=written)  # fmt: skip
            out.append(row)
        return out

    async def run_unit(self, unit: Unit) -> None:
        inference = unit.arm in cm.INFERENCE_ARMS
        rows = await (self.infer_unit(unit) if inference else self.sample_unit(unit))
        cm.append_jsonl(cm.raw_path(unit.arm, self.mock), self.finish_rows(unit, rows))
        self.calls[unit.arm] = self.calls.get(unit.arm, 0) + (
            sum(r.get("rounds", 0) for r in rows) if inference else 1
        )
        if unit.arm == "base":
            for follow in inference_units(unit):
                if follow.arm in self.runners:
                    self.queue.appendleft(follow)

    # --- the loop -----------------------------------------------------------------------

    async def worker(self) -> None:
        while self.queue:
            unit = self.queue.popleft()
            try:
                await self.run_unit(unit)
            except Exception as error:  # noqa: BLE001 - logged, rerun resumes
                self.unit_errors.append({"unit": unit.__dict__, "error": repr(error),
                                         "trace": traceback.format_exc()[-800:]})  # fmt: skip
                cm.append_jsonl(cm.HERE / ("mock" if self.mock else "") / "unit_errors.jsonl",
                                [self.unit_errors[-1]])  # fmt: skip
            self.units_done += 1
            if self.units_done % FLUSH_EVERY_UNITS == 0:
                self.flush_ledger()

    async def progress_loop(self) -> None:
        import progress

        while True:
            await asyncio.sleep(PROGRESS_EVERY_SECONDS)
            progress.write(self.mock, note=self.status_line())

    def status_line(self) -> str:
        minutes = (time.time() - self.started) / 60
        return (f"sampler: {self.units_done} units this session in {minutes:.0f} min, "
                f"{len(self.queue)} queued, {len(self.unit_errors)} unit errors")  # fmt: skip

    def flush_ledger(self) -> None:
        for arm, runner in self.runners.items():
            last = self.recorded.get(arm, Usage())
            delta = Usage(runner.usage.prefill - last.prefill, runner.usage.sampled - last.sampled)
            cm.record_usage(f"main sample {arm}", delta, self.calls.pop(arm, 0), self.mock)
            self.recorded[arm] = runner.usage

    def fill_queue(self, units: list[Unit]) -> None:
        done = done_units(self.mock)
        for unit in units:
            if unit.arm in self.failed_arms or (unit.case, unit.first) in done[unit.arm]:
                continue
            self.queue.append(unit)
        for unit in (u for u in units if u.arm == "base" and (u.case, u.first) in done["base"]):
            for follow in inference_units(unit):
                missing = (follow.case, follow.first) not in done[follow.arm]
                if missing and follow.arm not in self.failed_arms:
                    self.queue.appendleft(follow)

    async def run(self, units: list[Unit]) -> None:
        self.fill_queue(units)
        print(f"{len(self.queue)} units to run; failed arms: {self.failed_arms or 'none'}")
        ticker = asyncio.create_task(self.progress_loop())
        await asyncio.gather(*(self.worker() for _ in range(self.args.workers)))
        ticker.cancel()
        self.flush_ledger()


def log_failed_arms(failed: dict[str, str], mock: bool) -> None:
    if not failed:
        return
    path = cm.HERE / ("mock" if mock else "") / "DEVIATIONS.md"
    stamp = time.strftime("%Y-%m-%d %H:%M")
    lines = [f"- {stamp}: arm `{arm}` not sampled; client failed to load ({why}). "
             "Stopped that arm; no substitute.\n" for arm, why in failed.items()]  # fmt: skip
    with path.open("a") as file:
        file.writelines(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--parallel", type=int, default=cm.MAX_PARALLEL)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit-batches", type=int, default=None)
    args = parser.parse_args()
    if args.parallel > cm.MAX_PARALLEL:
        raise SystemExit(f"at most {cm.MAX_PARALLEL} concurrent requests")
    if not (args.yes or args.mock):
        raise SystemExit("pass --yes to sample on the free id, or --mock")
    units = schedule([case.case_id for case in cm.v2_cases()])
    if args.limit_batches is not None:
        units = [unit for unit in units if unit.batch < args.limit_batches]
    sampler = Sampler(args)
    sampler.open_clients()
    log_failed_arms(sampler.failed_arms, args.mock)
    asyncio.run(sampler.run(units))
    import progress

    progress.write(args.mock, note=sampler.status_line())
    pending = sum(1 for _ in sampler.unit_errors)
    if not pending and not sampler.failed_arms and args.limit_batches is None:
        (cm.out_dir(args.mock) / "SAMPLING_DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(json.dumps({"units": sampler.units_done, "errors": pending,
                      "failed_arms": sampler.failed_arms}))  # fmt: skip


if __name__ == "__main__":
    main()
