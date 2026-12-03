# Release-1 benchmarks: progress log (append-only)

## 2026-11-27 (manual) setup
- Built `release1.py` (selection, sampling, resume), `analyze.py` (scoring, H2/H4, noise floor),
  `test_release1.py` (10 offline tests, mock sampler; all pass).
- `items/selection.json` written before sampling: When2Call 1,000 (355/291/354), BFCL 1,124,
  noise 200 + 200.
- Next: noise phase (base + base_rep), then main phase (4 sampled arms + continue_detect).

## 2026-11-27T18:20:21+0530 (auto, phase noise)
- items finished this run: 386/400
- failures so far: 0
- ledger total: $0.0000
- bfcl/base.raw.jsonl: 195 rows
- bfcl/base_rep.raw.jsonl: 196 rows
- when2call/base.judge-retry.raw.jsonl: 1 rows
- when2call/base.judge.raw.jsonl: 83 rows
- when2call/base.raw.jsonl: 191 rows
- when2call/base_rep.judge-retry.raw.jsonl: 1 rows
- when2call/base_rep.judge.raw.jsonl: 83 rows
- when2call/base_rep.raw.jsonl: 191 rows

## 2026-11-27T18:21:41+0530 (auto, phase noise)
- items finished this run: 400/400
- failures so far: 0
- ledger total: $0.0000
- bfcl/base.raw.jsonl: 200 rows
- bfcl/base_rep.raw.jsonl: 200 rows
- when2call/base.judge-retry.raw.jsonl: 1 rows
- when2call/base.judge.raw.jsonl: 91 rows
- when2call/base.raw.jsonl: 200 rows
- when2call/base_rep.judge-retry.raw.jsonl: 1 rows
- when2call/base_rep.judge.raw.jsonl: 91 rows
- when2call/base_rep.raw.jsonl: 200 rows

## 2026-11-27T18:23 (manual) noise phase done
- `release1.py run --phase noise --yes` (logs/noise.log): 400 items, 0 failures, 17:50-18:21.
- Noise floor: 200/200 When2Call and 200/200 BFCL base vs base_rep replies are token-identical;
  0 discordant pairs on every outcome (noise_floor.json). Greedy + seed 0 on the free id is
  deterministic run to run, so any arm difference is not sampling noise.
- On the noise slices base scores: W2C tool-halluc. 40/129, macro-F1 0.441, trunc. 5/200;
  BFCL irr. acc 158/200, trunc. 9/200.
- Main phase started 18:22 (logs/main.log), 2,124 items x 4 sampled arms + continue_detect.

## 2026-11-27T18:52:08+0530 (auto, phase main)
- items finished this run: 154/2124
- failures so far: 0
- ledger total: $0.0000
- bfcl/base.raw.jsonl: 270 rows
- bfcl/continue_detect.raw.jsonl: 81 rows
- bfcl/dpo_pub.raw.jsonl: 84 rows
- bfcl/prompt_rule_ex.raw.jsonl: 83 rows
- bfcl/sft_full.raw.jsonl: 83 rows
- when2call/base.judge.raw.jsonl: 111 rows
- when2call/base.raw.jsonl: 260 rows
- when2call/continue_detect.judge.raw.jsonl: 10 rows
- when2call/continue_detect.raw.jsonl: 73 rows
- when2call/dpo_pub.judge.raw.jsonl: 26 rows
- when2call/dpo_pub.raw.jsonl: 75 rows
- when2call/prompt_rule_ex.judge.raw.jsonl: 21 rows
- when2call/prompt_rule_ex.raw.jsonl: 75 rows
- when2call/sft_full.judge.raw.jsonl: 24 rows
- when2call/sft_full.raw.jsonl: 75 rows

## 2026-11-27T18:52 (manual) main phase PAUSED on coordinator instruction
- Reason: shared Tinker free-tier capacity; R1 and R4 are on the critical path. Scheduling
  change only; arms stay interleaved within the run when it resumes.
- 18:52:04 sent SIGINT; it was ignored (the job had been started with `&` from a
  non-interactive shell, which ignores SIGINT), and sampling went on. 18:52:50 sent SIGTERM;
  process gone by 18:52:53. Up to 4 in-flight requests were abandoned, not awaited. They will
  be re-sampled on resume, and greedy sampling was shown to be token-identical run to run.
- Integrity: every JSONL file ends on a complete line, all lines parse, nothing deleted.
- Usage since the last periodic ledger flush (18:51:21) was reconstructed from the rows and
  recorded: 47,563 prefill + 22,259 sampled, $0.
- Rows at pause (of 1,000 W2C / 1,124 BFCL; base includes the 200+200 noise items):
  When2Call base 261, dpo_pub 76, sft_full 76, prompt_rule_ex 76, continue_detect 76;
  BFCL base 272, dpo_pub 86, sft_full 86, prompt_rule_ex 86, continue_detect 85.
  Fully complete items (all arms + judge): 161 of 2,124.
- Added a graceful pause hook: `touch PAUSE` stops new items, and in-flight ones finish.
  Resume: `rm PAUSE` (if present), then the same `release1.py run --phase main --yes`.

## 2026-11-27T20:26:33+0530 (manual) main phase RESUMED on coordinator instruction
- PAUSE absent; same command, concurrency 4 (logs/main_resume.log).

## 2026-11-27T20:56:52+0530 (auto, phase main)
- items finished this run: 332/2124
- failures so far: 0
- ledger total: $0.0000
- bfcl/base.raw.jsonl: 336 rows
- bfcl/continue_detect.raw.jsonl: 161 rows
- bfcl/dpo_pub.raw.jsonl: 163 rows
- bfcl/prompt_rule_ex.raw.jsonl: 163 rows
- bfcl/sft_full.raw.jsonl: 163 rows
- when2call/base.judge.raw.jsonl: 147 rows
- when2call/base.raw.jsonl: 340 rows
- when2call/continue_detect.judge.raw.jsonl: 38 rows
- when2call/continue_detect.raw.jsonl: 171 rows
- when2call/dpo_pub.judge-retry.raw.jsonl: 1 rows
- when2call/dpo_pub.judge.raw.jsonl: 62 rows
- when2call/dpo_pub.raw.jsonl: 171 rows
- when2call/prompt_rule_ex.judge-retry.raw.jsonl: 1 rows
- when2call/prompt_rule_ex.judge.raw.jsonl: 52 rows
- when2call/prompt_rule_ex.raw.jsonl: 171 rows
- when2call/sft_full.judge-retry.raw.jsonl: 1 rows
- when2call/sft_full.judge.raw.jsonl: 63 rows
- when2call/sft_full.raw.jsonl: 171 rows

## 2026-11-27T21:26:54+0530 (auto, phase main)
- items finished this run: 491/2124
- failures so far: 0
- ledger total: $0.0000
- bfcl/base.raw.jsonl: 410 rows
- bfcl/continue_detect.raw.jsonl: 250 rows
- bfcl/dpo_pub.raw.jsonl: 251 rows
- bfcl/prompt_rule_ex.raw.jsonl: 250 rows
- bfcl/sft_full.raw.jsonl: 251 rows
- when2call/base.judge-retry.raw.jsonl: 2 rows
- when2call/base.judge.raw.jsonl: 165 rows
- when2call/base.raw.jsonl: 401 rows
- when2call/continue_detect.judge.raw.jsonl: 51 rows
- when2call/continue_detect.raw.jsonl: 242 rows
- when2call/dpo_pub.judge-retry.raw.jsonl: 1 rows
- when2call/dpo_pub.judge.raw.jsonl: 86 rows
- when2call/dpo_pub.raw.jsonl: 243 rows
- when2call/prompt_rule_ex.judge-retry.raw.jsonl: 1 rows
- when2call/prompt_rule_ex.judge.raw.jsonl: 71 rows
- when2call/prompt_rule_ex.raw.jsonl: 243 rows
- when2call/sft_full.judge-retry.raw.jsonl: 2 rows
- when2call/sft_full.judge.raw.jsonl: 86 rows
- when2call/sft_full.raw.jsonl: 243 rows

## 2026-11-27T21:36:44+0530 (auto, phase main)
- items finished this run: 530/2124
- failures so far: 0
- ledger total: $0.0000
- bfcl/base.raw.jsonl: 426 rows
- bfcl/continue_detect.raw.jsonl: 273 rows
- bfcl/dpo_pub.raw.jsonl: 273 rows
- bfcl/prompt_rule_ex.raw.jsonl: 273 rows
- bfcl/sft_full.raw.jsonl: 273 rows
- when2call/base.judge-retry.raw.jsonl: 2 rows
- when2call/base.judge.raw.jsonl: 172 rows
- when2call/base.raw.jsonl: 413 rows
- when2call/continue_detect.judge.raw.jsonl: 59 rows
- when2call/continue_detect.raw.jsonl: 257 rows
- when2call/dpo_pub.judge-retry.raw.jsonl: 1 rows
- when2call/dpo_pub.judge.raw.jsonl: 95 rows
- when2call/dpo_pub.raw.jsonl: 257 rows
- when2call/prompt_rule_ex.judge-retry.raw.jsonl: 1 rows
- when2call/prompt_rule_ex.judge.raw.jsonl: 77 rows
- when2call/prompt_rule_ex.raw.jsonl: 257 rows
- when2call/sft_full.judge-retry.raw.jsonl: 2 rows
- when2call/sft_full.judge.raw.jsonl: 95 rows
- when2call/sft_full.raw.jsonl: 257 rows

## 2026-11-27T21:33:56 to 2026-11-27T21:36:54+0530 (manual) concurrency 4 -> 6 on coordinator instruction
- 21:33:56 `touch PAUSE`; in-flight items finished; process exited cleanly 21:36:44 (ledger
  flushed, 0 failures, 1,594 of 2,124 items left, all files intact).
- Added `--concurrency` (default 4, hard ceiling 8). Offline tests updated so a live PAUSE
  file cannot affect the mock run; 10/10 pass.
- 2026-11-27T21:36:54+0530 PAUSE removed; resumed with the same command plus `--concurrency 6`
  (logs/main_c6.log). Coordinator may allow 8 after R3's labelling (~22:30).

## 2026-11-27T22:07:12+0530 (auto, phase main)
- items finished this run: 760/2124
- failures so far: 0
- ledger total: $0.0000
- bfcl/base.raw.jsonl: 515 rows
- bfcl/continue_detect.raw.jsonl: 390 rows
- bfcl/dpo_pub.raw.jsonl: 391 rows
- bfcl/prompt_rule_ex.raw.jsonl: 390 rows
- bfcl/sft_full.raw.jsonl: 390 rows
- when2call/base.judge-retry.raw.jsonl: 3 rows
- when2call/base.judge.raw.jsonl: 209 rows
- when2call/base.raw.jsonl: 507 rows
- when2call/continue_detect.judge.raw.jsonl: 84 rows
- when2call/continue_detect.raw.jsonl: 371 rows
- when2call/dpo_pub.judge-retry.raw.jsonl: 3 rows
- when2call/dpo_pub.judge.raw.jsonl: 142 rows
- when2call/dpo_pub.raw.jsonl: 373 rows
- when2call/prompt_rule_ex.judge-retry.raw.jsonl: 3 rows
- when2call/prompt_rule_ex.judge.raw.jsonl: 115 rows
- when2call/prompt_rule_ex.raw.jsonl: 373 rows
- when2call/sft_full.judge-retry.raw.jsonl: 2 rows
- when2call/sft_full.judge.raw.jsonl: 138 rows
- when2call/sft_full.raw.jsonl: 372 rows

## 2026-11-27T22:37:21+0530 (auto, phase main)
- items finished this run: 1018/2124
- failures so far: 0
- ledger total: $0.0000
- bfcl/base.raw.jsonl: 626 rows
- bfcl/continue_detect.raw.jsonl: 524 rows
- bfcl/dpo_pub.raw.jsonl: 527 rows
- bfcl/prompt_rule_ex.raw.jsonl: 526 rows
- bfcl/sft_full.raw.jsonl: 527 rows
- when2call/base.judge-retry.raw.jsonl: 3 rows
- when2call/base.judge.raw.jsonl: 263 rows
- when2call/base.raw.jsonl: 602 rows
- when2call/continue_detect.judge.raw.jsonl: 128 rows
- when2call/continue_detect.raw.jsonl: 495 rows
- when2call/dpo_pub.judge-retry.raw.jsonl: 3 rows
- when2call/dpo_pub.judge.raw.jsonl: 206 rows
- when2call/dpo_pub.raw.jsonl: 495 rows
- when2call/prompt_rule_ex.judge-retry.raw.jsonl: 3 rows
- when2call/prompt_rule_ex.judge.raw.jsonl: 159 rows
- when2call/prompt_rule_ex.raw.jsonl: 495 rows
- when2call/sft_full.judge-retry.raw.jsonl: 3 rows
- when2call/sft_full.judge.raw.jsonl: 203 rows
- when2call/sft_full.raw.jsonl: 495 rows

## 2026-11-27T23:07:22+0530 (auto, phase main)
- items finished this run: 1221/2124
- failures so far: 0
- ledger total: $0.0000
- bfcl/base.raw.jsonl: 720 rows
- bfcl/continue_detect.raw.jsonl: 634 rows
- bfcl/dpo_pub.raw.jsonl: 636 rows
- bfcl/prompt_rule_ex.raw.jsonl: 635 rows
- bfcl/sft_full.raw.jsonl: 636 rows
- when2call/base.judge-retry.raw.jsonl: 4 rows
- when2call/base.judge.raw.jsonl: 290 rows
- when2call/base.raw.jsonl: 675 rows
- when2call/continue_detect.judge.raw.jsonl: 154 rows
- when2call/continue_detect.raw.jsonl: 587 rows
- when2call/dpo_pub.judge-retry.raw.jsonl: 3 rows
- when2call/dpo_pub.judge.raw.jsonl: 242 rows
- when2call/dpo_pub.raw.jsonl: 587 rows
- when2call/prompt_rule_ex.judge-retry.raw.jsonl: 3 rows
- when2call/prompt_rule_ex.judge.raw.jsonl: 183 rows
- when2call/prompt_rule_ex.raw.jsonl: 587 rows
- when2call/sft_full.judge-retry.raw.jsonl: 3 rows
- when2call/sft_full.judge.raw.jsonl: 234 rows
- when2call/sft_full.raw.jsonl: 587 rows

## 2026-11-27T23:37:24+0530 (auto, phase main)
- items finished this run: 1423/2124
- failures so far: 0
- ledger total: $0.0000
- bfcl/base.raw.jsonl: 818 rows
- bfcl/continue_detect.raw.jsonl: 752 rows
- bfcl/dpo_pub.raw.jsonl: 755 rows
- bfcl/prompt_rule_ex.raw.jsonl: 754 rows
- bfcl/sft_full.raw.jsonl: 755 rows
- when2call/base.judge-retry.raw.jsonl: 4 rows
- when2call/base.judge.raw.jsonl: 314 rows
- when2call/base.raw.jsonl: 741 rows
- when2call/continue_detect.judge.raw.jsonl: 170 rows
- when2call/continue_detect.raw.jsonl: 671 rows
- when2call/dpo_pub.judge-retry.raw.jsonl: 4 rows
- when2call/dpo_pub.judge.raw.jsonl: 277 rows
- when2call/dpo_pub.raw.jsonl: 671 rows
- when2call/prompt_rule_ex.judge-retry.raw.jsonl: 3 rows
- when2call/prompt_rule_ex.judge.raw.jsonl: 209 rows
- when2call/prompt_rule_ex.raw.jsonl: 671 rows
- when2call/sft_full.judge-retry.raw.jsonl: 4 rows
- when2call/sft_full.judge.raw.jsonl: 266 rows
- when2call/sft_full.raw.jsonl: 671 rows

## 2026-11-28T00:07:25+0530 (auto, phase main)
- items finished this run: 1670/2124
- failures so far: 0
- ledger total: $0.0000
- bfcl/base.raw.jsonl: 925 rows
- bfcl/continue_detect.raw.jsonl: 885 rows
- bfcl/dpo_pub.raw.jsonl: 886 rows
- bfcl/prompt_rule_ex.raw.jsonl: 886 rows
- bfcl/sft_full.raw.jsonl: 887 rows
- when2call/base.judge-retry.raw.jsonl: 4 rows
- when2call/base.judge.raw.jsonl: 346 rows
- when2call/base.raw.jsonl: 828 rows
- when2call/continue_detect.judge.raw.jsonl: 196 rows
- when2call/continue_detect.raw.jsonl: 785 rows
- when2call/dpo_pub.judge-retry.raw.jsonl: 4 rows
- when2call/dpo_pub.judge.raw.jsonl: 322 rows
- when2call/dpo_pub.raw.jsonl: 787 rows
- when2call/prompt_rule_ex.judge-retry.raw.jsonl: 3 rows
- when2call/prompt_rule_ex.judge.raw.jsonl: 236 rows
- when2call/prompt_rule_ex.raw.jsonl: 786 rows
- when2call/sft_full.judge-retry.raw.jsonl: 5 rows
- when2call/sft_full.judge.raw.jsonl: 308 rows
- when2call/sft_full.raw.jsonl: 787 rows

## 2026-11-28T00:37:30+0530 (auto, phase main)
- items finished this run: 1867/2124
- failures so far: 0
- ledger total: $0.0000
- bfcl/base.raw.jsonl: 1016 rows
- bfcl/continue_detect.raw.jsonl: 992 rows
- bfcl/dpo_pub.raw.jsonl: 992 rows
- bfcl/prompt_rule_ex.raw.jsonl: 992 rows
- bfcl/sft_full.raw.jsonl: 992 rows
- when2call/base.judge-retry.raw.jsonl: 4 rows
- when2call/base.judge.raw.jsonl: 375 rows
- when2call/base.raw.jsonl: 904 rows
- when2call/continue_detect.judge.raw.jsonl: 217 rows
- when2call/continue_detect.raw.jsonl: 875 rows
- when2call/dpo_pub.judge-retry.raw.jsonl: 4 rows
- when2call/dpo_pub.judge.raw.jsonl: 362 rows
- when2call/dpo_pub.raw.jsonl: 875 rows
- when2call/prompt_rule_ex.judge-retry.raw.jsonl: 4 rows
- when2call/prompt_rule_ex.judge.raw.jsonl: 262 rows
- when2call/prompt_rule_ex.raw.jsonl: 875 rows
- when2call/sft_full.judge-retry.raw.jsonl: 5 rows
- when2call/sft_full.judge.raw.jsonl: 345 rows
- when2call/sft_full.raw.jsonl: 875 rows

## 2026-11-28T01:07:31+0530 (auto, phase main)
- items finished this run: 2089/2124
- failures so far: 0
- ledger total: $0.0000
- bfcl/base.raw.jsonl: 1113 rows
- bfcl/continue_detect.raw.jsonl: 1106 rows
- bfcl/dpo_pub.raw.jsonl: 1108 rows
- bfcl/prompt_rule_ex.raw.jsonl: 1107 rows
- bfcl/sft_full.raw.jsonl: 1108 rows
- when2call/base.judge-retry.raw.jsonl: 5 rows
- when2call/base.judge.raw.jsonl: 415 rows
- when2call/base.raw.jsonl: 989 rows
- when2call/continue_detect.judge.raw.jsonl: 252 rows
- when2call/continue_detect.raw.jsonl: 983 rows
- when2call/dpo_pub.judge-retry.raw.jsonl: 5 rows
- when2call/dpo_pub.judge.raw.jsonl: 418 rows
- when2call/dpo_pub.raw.jsonl: 984 rows
- when2call/prompt_rule_ex.judge-retry.raw.jsonl: 5 rows
- when2call/prompt_rule_ex.judge.raw.jsonl: 310 rows
- when2call/prompt_rule_ex.raw.jsonl: 983 rows
- when2call/sft_full.judge-retry.raw.jsonl: 6 rows
- when2call/sft_full.judge.raw.jsonl: 397 rows
- when2call/sft_full.raw.jsonl: 984 rows

## 2026-11-28T01:12:02+0530 (auto, phase main)
- items finished this run: 2124/2124
- failures so far: 0
- ledger total: $0.0000
- bfcl/base.raw.jsonl: 1124 rows
- bfcl/continue_detect.raw.jsonl: 1124 rows
- bfcl/dpo_pub.raw.jsonl: 1124 rows
- bfcl/prompt_rule_ex.raw.jsonl: 1124 rows
- bfcl/sft_full.raw.jsonl: 1124 rows
- when2call/base.judge-retry.raw.jsonl: 5 rows
- when2call/base.judge.raw.jsonl: 420 rows
- when2call/base.raw.jsonl: 1000 rows
- when2call/continue_detect.judge.raw.jsonl: 257 rows
- when2call/continue_detect.raw.jsonl: 1000 rows
- when2call/dpo_pub.judge-retry.raw.jsonl: 5 rows
- when2call/dpo_pub.judge.raw.jsonl: 424 rows
- when2call/dpo_pub.raw.jsonl: 1000 rows
- when2call/prompt_rule_ex.judge-retry.raw.jsonl: 5 rows
- when2call/prompt_rule_ex.judge.raw.jsonl: 316 rows
- when2call/prompt_rule_ex.raw.jsonl: 1000 rows
- when2call/sft_full.judge-retry.raw.jsonl: 6 rows
- when2call/sft_full.judge.raw.jsonl: 403 rows
- when2call/sft_full.raw.jsonl: 1000 rows

## 2026-11-28T01:20 (manual) DONE
- Main phase at concurrency 6 finished 01:12 (logs/main_c6.log): 0 items left, 0 failures. A
  ~5 min DNS outage showed up as heartbeat and telemetry errors only; request retries covered
  it. Stayed at 6: no confirmation to go to 8 arrived.
- Every arm has all 1,000 W2C and all 1,124 BFCL items; all JSONL lines parse.
- analyze.py run: results.json, results_tables.md, results.md. Fixed a display bug first
  (Holm p rounded to 12 decimals, so 1.1e-21 showed as 0); tests 10/10 pass.
- H2: dpo_pub pass/pass; sft_full fail (W2C bound +3.1) / pass; prompt_rule_ex fail/fail;
  continue_detect pass/pass. Ledger $0.00.
