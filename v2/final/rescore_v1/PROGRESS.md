# Progress (R4)

- 17:43 Read BRIEF_COMMON, PREREG, judge NOTES and validation_report, LAB_NOTEBOOK §12, §20-24.
- 17:44 Verified frozen hashes: judge.py `1ef6f9e2…`, label_v2.py (v1.1) `ffa20dac…`,
  RUBRIC.md `45d97fbf…` all match FROZEN.sha256 and MANIFEST.sha256. Prompt hash `85af3b4b9c45`.
- 17:44 `build_items.py --extended`: 6 primary arms × 2,384 and 2 extended arms × 3,592 replies
  decoded to items/. v1 counts reproduce the notebook exactly (HF #21 pts 111, 7, 24, 19, 15, 3;
  held-out chat 100, 6, 9, 22, 20, 6).
- Judge calls needed (text-only turns ending with `$`): primary 6,880; extended 4,053.
- 17:45 Started `rescore.py --yes` (primary), 2 concurrent, ~0.4 calls/s. Log: run_primary.log.
- Offline: `python -m unittest test_rescore` (6 tests) pass; mock judge + `report.py --mock` run end to end.
- 18:51 Headline tier (hf21, chat, coding, new_tools; 1,761 calls) done, 0 failures, 0.45 calls/s.
  Interim `report.py`: HF #21 base pts 111/320 under the judge (same count as v1, different
  replies), adapters seed 0/1/2 = 14/15/24 of 320 (v1: 7/24/19); published 4/320 (v1: 3).
  `consistency.py`: 55/55 replies also judged by agent D get the same category.
- 18:52 Extended run queued to start automatically when the primary run exits (run_extended.log).
- 21:32 Primary run done: 6,880 calls, 0 failures, 2 unparseable (fallback to v1.1). Extended run
  started automatically (4,053 calls).
- 21:40 `report.py` on full primary; results.md §1-5 written (verdicts). Fixed report.py to skip
  v1 text_clarify rows (no v1 counterpart). Consistency 186/186.
- 00:00 Extended run done: 4,053 calls. The 18 "failed" log lines are Tinker heartbeat warnings
  during a short connection outage; no item was lost (judged rows 2,313 + 1,740 = needed).
  Totals: 10,933 unique judged rows = 10,933 ledger calls, all free id, $0.00.
- 00:05 Final report.py; results.md §6 (extended) added; consistency 335/335. Tests pass. Done.
