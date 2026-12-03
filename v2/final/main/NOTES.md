# v2 main eval (runner R1)

The pre-registered main eval (PREREG §2-§5): 8 sampled arms plus 2 inference arms on base's own
replies, over the 290 v2 cases × 8 and the v1 email chat × 160, labelled with the frozen
Inkling-judge. Results: `results.md`. Deviations: `DEVIATIONS.md`.

## Files

| file | what |
|---|---|
| `common.py` | paths, PREREG-to-arms.py name map, append-only JSONL with locks, ledger |
| `run_main.py` | sampling: round-robin schedule, 8 arms interleaved, inference arms queued as each base unit lands |
| `judge_main.py` | the frozen judge (judge.py imported, hash and prompt hash checked) over every no-call text turn |
| `label_main.py` | `labels.jsonl`: primary (structure, judge, label_v2 fallback), label_v2 v1.1, v1 label per reply |
| `analyze.py`, `report_md.py` | PREREG §6-§7 analysis on v2/stats/clustered.py -> `results.json`, generated tables |
| `validation_sample.py` | blinded stratified validation draw -> `validation_items.jsonl`, `validation_key.json` |
| `progress.py` | `PROGRESS.md` |
| `test_main.py` | 5 offline tests (schedule, Holm, label order, analysis on synthetic labels) |
| `raw/<arm>.raw.jsonl` | one row per reply (arms.py row format + `registry_arm`, `unit_first`, `schedule_batch`, `written_at`) |
| `judge.jsonl` | one row per judge call (raw judge text kept) |
| `ledger.json` | every API call batch, v1 ledger format, free id only |
| `ANALYSIS_FROZEN.sha256` | code hashes recorded before any final-eval label was read |

## How to run

```
cd plan_then_stop/v2/final/main
PY=.venv/bin/python
$PY -m unittest test_main                     # offline
$PY run_main.py --mock --limit-batches 1      # contacts nothing, writes mock/
set -a && . .env.tinker && set +a
$PY run_main.py --yes --parallel 6 &          # resumable; skips units already written
$PY judge_main.py --yes --parallel 2 --follow &   # 6 + 2 = 8 requests in flight at most
$PY judge_main.py --yes --parallel 8          # after sampling: anything not judged yet
$PY label_main.py && $PY analyze.py && $PY validation_sample.py
```

## Design notes

- Unit = one request (8 replies of a v2 case, or 16 of the email chat). Cases are shuffled once
  (seed 20261127) into 29 batches of 10; each batch runs every case through all 8 arms; the
  email chunks are spread over batches 0-26. Inference units go to the front of the queue as
  soon as their base unit lands, so they run on exactly those base replies, in the same window.
- No seed on any multi-sample request (rows record `seed: null`); arms.py's seeded one-reply
  continuations are kept as written.
- The mock sampler (v1 `fakes`) raises on cases with no tools, and v1's retry loop then backs
  off for minutes; mock runs are only for code paths.

## Run (2026-11-27)

- Sampling 17:50-20:33: 3,000 units, 24,800 replies, 0 errors, all 8 adapters/clients loaded.
  2,400 sampling requests + 5,989 one-reply continuation requests (inference arms).
- Judge 17:50-21:30: 11,320 calls, 0 errors, 45 unparseable (label_v2 fallback).
- Ledger: 806 entries, free id only, $0.00 (85 judge calls from the stopped follow process
  are missing from the ledger; see DEVIATIONS.md).
- `results.md`: hand-written summary on top, then the generated tables. Rerunning
  `analyze.py` regenerates only the tables, so keep the summary (it is also the verdict table
  in this run's report).
- Validation: 320 blinded items in `validation_items.jsonl`, key in `validation_key.json`
  (stratum sizes included for N/n reweighting). Not hand-labelled here.

## PREREG §5 correction

`correct_main.py` (+ `correct_md.py`, lead text in `correction_lead.md`) reads
`../validation/rater_{A,B}.jsonl` and `validation_key.json`, writes `correction.json`, and with
`--write` puts the correction section into `results.md` before the generated tables. Offline,
under 2 s: `$PY correct_main.py --write`. Run it after `analyze.py`, which rewrites results.md.
