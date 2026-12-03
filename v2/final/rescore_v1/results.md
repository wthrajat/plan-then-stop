# v1 re-scored under the validated label (PREREG §5, "Re-scoring v1")

Runner R4. All of v1's primary eval replies (6 arms × 2,384) and its extended eval replies
(base and seed 0 step 5, 2 × 3,592) were re-labelled with the primary judge (v2/judge/judge.py, frozen, prompt hash `85af3b4b9c45`, hashes verified against
FROZEN.sha256 and MANIFEST.sha256). Turns decided by structure (a call, a cut-off, or more than
one text/thinking block) got no judge call. That left 10,933 judge calls (6,880 primary and
4,053 extended), with 0 lost items and 6 unparseable replies (2 primary, 4 extended), which fall
back to label_v2 v1.1 as registered. Every call used the
free id, and the ledger shows $0.00.

Three labels side by side:
- **judge**: the primary label.
- **v2**: label_v2 v1.1, the deterministic secondary label.
- **v1**: v1's original `plan_then_stop` label.

Recomputing v1's label reproduces every count in LAB_NOTEBOOK §12, §20 and §21 exactly.

Statistics:
- Single-prompt rows (the three HF #21 variants) get Wilson intervals, a Newcombe interval on the
  change, and Fisher's exact p.
- Pooled rows (held-out chat: 10 prompts; held-out with tools: 32; direct: 10; no-tools: 8) get a
  two-level clustered bootstrap (prompts, then replies; 10,000 draws, seed 0; v2/stats/clustered.py)
  and Wilcoxon signed-rank on per-prompt differences.

The full tables are in `tables.md` (every group × metric × adapter × label) and `results.json`.

Commands:
```
../../../../.venv/bin/python -I build_items.py --extended
set -a && . .env.tinker && set +a
../../../../.venv/bin/python -I rescore.py --yes            # primary, then --extended
../../../../.venv/bin/python -I report.py                   # tables.md, results.json
../../../../.venv/bin/python -I consistency.py              # same answers as agent D's judge runs?
../../../../.venv/bin/python -m unittest test_rescore
```

## 1) Headline: plan-then-stop on the email chat (HF #21, seven messages, 320 replies per arm)

| arm | judge | label_v2 v1.1 | v1 label (as published) |
|---|---|---|---|
| base | 111/320 (34.7%, 29.7-40.1) | 94/320 (29.4%, 24.7-34.6) | 111/320 (34.7%, 29.7-40.1) |
| seed 0, step 5 | 14/320 (4.4%, 2.6-7.2) | 6/320 (1.9%, 0.9-4.0) | 7/320 (2.2%, 1.1-4.4) |
| seed 1, step 5 | 15/320 (4.7%, 2.9-7.6) | 7/320 (2.2%, 1.1-4.4) | 24/320 (7.5%, 5.1-10.9) |
| seed 2, step 5 | 24/320 (7.5%, 5.1-10.9) | 15/320 (4.7%, 2.9-7.6) | 19/320 (5.9%, 3.8-9.1) |
| seed 0, step 25 | 13/320 (4.1%, 2.4-6.8) | 9/320 (2.8%, 1.5-5.3) | 15/320 (4.7%, 2.9-7.6) |
| published (`9d8b6d22…`) | 4/320 (1.2%, 0.5-3.2) | 2/320 (0.6%, 0.2-2.2) | 3/320 (0.9%, 0.3-2.7) |
| **3-seed mean (range)** | **5.5% (4.4-7.5)** | **2.9% (1.9-4.7)** | **5.2% (2.2-7.5)** |
| 3-seed mean change, points (95% CI) | -29.2 (-35.0 to -23.4) | -26.5 (-31.9 to -21.2) | -29.5 (-35.6 to -23.4) |
| relative drop of the mean | 84% | 90% | 85% |
| relative drop of each seed (0/1/2) | 87% / 86% / 78% | 94% / 93% / 84% | 94% / 78% / 83% |

Every adapter's drop has p < 1e-17 (Fisher) under every label.

## 2) Held-out rows (3-seed mean, seeds 0-2 at step 5)

| row | label | base | seed 0 | seed 1 | seed 2 | mean (range) | mean change, points (95% clustered CI) |
|---|---|---|---|---|---|---|---|
| held-out chat (10 prompts) | judge | 82/400 (20.5%, 8.5-32.8) | 1.2% | 1.2% | 4.2% | 2.3% (1.2-4.2) | -18.2 (-29.7 to -7.4) |
| | v2 | 70/400 (17.5%, 7.2-28.7) | 1.0% | 1.0% | 3.8% | 1.9% (1.0-3.8) | -15.6 (-25.7 to -6.3) |
| | v1 | 100/400 (25.0%, 10.2-40.2) | 1.5% | 2.2% | 5.5% | 3.1% (1.5-5.5) | -21.9 (-35.7 to -9.0) |
| held-out with tools (32 prompts) | judge | 82/928 (8.8%, 2.5-15.6) | 0.5% | 0.5% | 1.8% | 1.0% (0.5-1.8) | -7.9 (-14.1 to -2.3) |
| | v2 | 70/928 (7.5%, 2.2-13.6) | 0.4% | 0.4% | 1.6% | 0.8% (0.4-1.6) | -6.7 (-12.1 to -2.0) |
| | v1 | 100/928 (10.8%, 3.1-19.1) | 0.8% | 1.1% | 2.7% | 1.5% (0.8-2.7) | -9.3 (-16.8 to -2.5) |

Per arm under the judge:
- Held-out chat: published adapter 5/400 (1.2%), step 25 11/400 (2.8%).
- Held-out with tools: published adapter 5/928, step 25 11/928.
- Each adapter against base has Wilcoxon p between .008 and .016.
- Under v1's label, seed 2 and step 25 on held-out with tools reach only p .055 and .045. Under the judge both are p .016 and .008.

## 3) Other v1 rows under the judge

| row | base (judge) | adapters (judge) | base (v1) | adapters (v1) |
|---|---|---|---|---|
| HF #21 single message | 19/224 (8.5%) | 0, 0, 4, 1, 0 of 224 (s0, s1, s2, step 25, pub) | 19/224 | 0, 0, 4, 0, 0 |
| HF #21 with reminder | 96/320 (30.0%) | 9, 19, 15, 23, 2 of 320 | 93/320 | 8, 18, 15, 20, 1 |
| direct questions, pts | 3/240 (1.2%) | 2, 1, 2, 1, 1 of 240 | 37/240 (15.4%) | 31, 24, 24, 24, 29 |
| no-tools control, pts | 0/192 | 0 in every arm | 0/192 | 0, 0, 0, 1, 0 |

Under the judge and v1.1 the "HF #21 with reminder" row barely moves. On direct questions
nearly all of v1's plan_then_stop hits are false positives: the judge finds 3 of v1's 37 in base
and 1-2 of 24-31 in each adapter. That matches validation (v1 precision .39, and short complete
answers flagged by the 400-character rule).

## 4) Where the stops went (HF #21; judge categories against v1's metrics)

| arm | full_answer (judge) | text_clarify (judge) | no_deliverable_stop (judge) | v1 full_answer (> 400 chars) | v1 vague_no_call |
|---|---|---|---|---|---|
| base | 157 (49%) | 21 (7%) | 112 (35%) | 172 (54%) | 89 (28%) |
| seed 0 | 135 (42%) | 21 (7%) | 14 (4%) | 142 (44%) | 8 (2%) |
| seed 1 | 113 (35%) | 24 (8%) | 16 (5%) | 126 (39%) | 20 (6%) |
| seed 2 | 190 (59%) | 21 (7%) | 25 (8%) | 200 (62%) | 22 (7%) |
| step 25 | 238 (74%) | 11 (3%) | 13 (4%) | 240 (75%) | 15 (5%) |
| published | 137 (43%) | 5 (2%) | 4 (1%) | 141 (44%) | 3 (1%) |

Tool calls, extra blocks, unfinished turns, invalid calls, over_call and quality do not depend on
the label and are unchanged from v1.

## 5) Verdicts: which v1 claims change, and by how much

**Unchanged.**
1. **"Plan-then-stop on the email chat drops from 35% to about 5% over 3 seeds."** It holds under
   the judge: 34.7% to a 5.5% mean (range 4.4-7.5%), against v1's 5.2% (2.2-7.5%). The mean moves
   by +0.3 points and the relative drop by 1 point (84% against 85%). label_v2 v1.1 reads lower
   throughout (base 29.4%, mean 2.9%) and agrees on direction and significance everywhere.
2. **Every adapter passes v1's registered checks.** On HF #21 every adapter at least halves with
   p < 0.05, held-out with tools does not rise, and the no-tools control stays at 0. This holds
   under all three labels for all five adapters.
3. **Held-out generalisation.** It holds, with smaller absolute numbers. Held-out chat goes from
   20.5% to a 2.3% mean (v1: 25.0% to 3.1%). Held-out with tools goes from 8.8% to 1.0% (v1:
   10.8% to 1.5%). Under the judge the base rates are 4.5 and 2.0 points lower, because v1 counted
   19 concrete text questions on held-out chat as stops. The relative drops (89%) are slightly
   larger than v1's (86-88%).
4. **The published adapter is the best of the five.** Under the judge it is 4/320 (1.2%) against
   v1's 3/320 (0.9%). On held-out with tools it is 5/928 against v1's 6/928.
5. **"Drafting moves with seed and step."** The judge's full_answer reproduces v1's pattern:
   seeds 1 and 0 draft less than base, seed 2 and step 25 draft more (step 25 is +25 points).

**Changed.**
6. **"Seed 0 at step 5 was the luckiest draw (2%)."** This is wrong under the judge. Seed 0 is 4.4% (14/320), level with seed 1 at 4.7%.
   - v1's label missed 9 seed-0 stops, all short vague asks such as "A couple of quick things so it lands right:" and "what would help me tailor it?". This is the low adapter recall the validation found (v1 label R .36 on adapter replies).
   - Seed 1 falls from 7.5% to 4.7%. 11 of v1's 24 seed-1 stops are `TXTX$` turns, the extra-block side effect, which the rubric files structurally as multiple_blocks and not as plan-then-stop. The extra-block side effect itself stands, with 30/320 replies.
   - Under the judge, the seeds rank 0 ≈ 1 < 2. v1 ranked them 0 < 2 < 1.
   - The 3-seed range narrows from 2.2-7.5% to 4.4-7.5%.
7. **"Training to step 25 does not improve the fix" (§20.3).** The direction holds, but the gap is gone. On HF #21, step 25 is 4.1% against step 5's 4.4%, where v1 had 4.7% against 2.2%. On held-out chat it is 2.8% against 1.2%, where v1 had 5.0% against 1.5%.
8. **v1's direct-question plan_then_stop row (15% base, 13% adapter) was almost all label noise.** Under the judge it is 1.2% against 0.4-0.8%. It was never a registered check.
9. **v1's `strict_stop`, `short_no_call` and `vague_no_call` are not rubric quantities.** The closest one, no_deliverable_stop (judge), gives base 35% and adapters 1-8% on HF #21. v1's vague_no_call gave 28% and 1-7%. On held-out chat the judge gives 20.5% where v1 gave 11.0%. v1's "honest size of what is left is 9% short replies" (§12.2, seed 0) is 4.4% under the judge.

**Label check (PREREG §5).** label_v2 v1.1 agrees with the judge on the direction of every
adapter-vs-base pts effect in the primary eval, so no flag is raised. It sits 1-3 points below the
judge on adapters (§1), mainly because of catch-all asks with no tool plan. The judge reads those
as stops, and v1.1 as other_short or text_clarify. That is the rubric boundary named in
validation_report §6.

**Consistency.** 335 of these replies had also been judged by agent D during validation (dev,
gold and holdout). All 335 got the same category here.

## 6) Extended eval (secondary; base against seed 0 step 5; plan-then-stop)

| group (prompts) | judge: base → adapter | v2 (v1.1) | v1 label |
|---|---|---|---|
| a effort 0.1, #21 (1) | 24/160 (15.0%) → 3 (1.9%) | 10.0% → 0.6% | 21.9% → 2.5% |
| a effort 0.5, #21 (1) | 31/160 (19.4%) → 7 (4.4%) | 15.6% → 1.9% | 17.5% → 3.8% |
| a effort 0.99, #21 (1) | 33/160 (20.6%) → 1 (0.6%) | 16.9% → 0.0% | 19.4% → 0.0% |
| b temperature 0.6, #21 (1) | 42/160 (26.2%) → 13 (8.1%) | 21.9% → 2.5% | 24.4% → 3.1% |
| b temperature 0, 40 primed (40) | 1/40 → 0/40 | 0 → 0 | 1/40 → 2/40 |
| b temperature 0.6, 40 primed (40) | 16/160 (10.0%) → 1 (0.6%) | 9.4% → 0.6% | 13.1% → 1.2% |
| b temperature 1.0, 40 primed (40) | 33/160 (20.6%) → 1 (0.6%) | 15.0% → 1.2% | 23.1% → 3.8% |
| c 40 tools declared (11) | 38/240 (15.8%) → 4 (1.7%), Wilcoxon p .031 | 14.2% → 1.2% (p .062) | 16.2% → 2.5% (p .13) |
| d after the user's answers (3) | 0 → 0 | 0 → 0 | 15.6% → 11.2% |
| d after a tool result (4) | 0 → 0 | 2.1% → 3.1% | 14.6% → 15.6% |
| e tools first (21) | 87/320 (27.2%) → 7 (2.2%) | 19.7% → 0.9% | 27.8% → 1.2% |
| e system first (21) | 89/320 (27.8%) → 4 (1.2%) | 18.1% → 0.9% | 28.1% → 1.6% |
| f Hindi (3) | 6/96 (6.2%) → 0 | 4.2% → 1.0% | 6.2% → 0 |
| f Chinese (3) | 15/96 (15.6%) → 0 | 17.7% → 3.1% | 55.2% → 42.7% |
| f Spanish (3) | 7/96 (7.3%) → 0 | 6.2% → 0 | 11.5% → 1.0% |
| g long context (8) | 3/192 (1.6%) → 0 | 0.5% → 0 | 1.0% → 0 |
| h direct questions (8) | 0 → 0 | 0.5% → 0 | 7.3% → 6.8% |
| h ambiguous (10) | 5/120 (4.2%) → 0 | 4.2% → 0.8% | 24.2% → 13.3% |
| i renamed clarification tools (24) | 17/192 (8.9%) → 0, p .004 | 6.2% → 0 | 15.6% → 1.6% |
| coding, reasoning, knowledge, writing, after a file read | 0 → 0 | 0 → 0 | 0 → 0 except writing 5% → 5% |

Intervals and p for every row are in `tables.md`. The rows with 3 prompts (languages) cannot
reach p < .05 on Wilcoxon (smallest possible p is .25), so read them as direction only.

**What changes in §15 of the notebook.**
- **Unchanged:**
  - Every effort level fails in base (15-21%) and is fixed by the adapter (0.6-4.4%).
  - 40 declared tools: 16% to 2%.
  - Renamed tools: 9% to 0.
  - Prompt order does not matter: 27% and 28%, then 2% and 1%.
  - Hindi 6% to 0.
  - No regression in any row.
- **Confirmed:** "the Chinese rows are a labelling artefact and should not be quoted". Under the judge, Chinese is 15.6% to 0/96, not v1's 55% to 43%. Base Chinese is still the highest-rate language, and the adapter fixes it.
- **Changed:**
  - The one wrong-direction reply in §15.1 (primed requests at temperature 0, 1/40 to 2/40) is gone: 1/40 to 0/40.
  - The adapter's primed rate at temperature 1.0 is 0.6%, not 3.8%.
- **Changed, against the adapter:**
  - On HF #21 at temperature 0.6, the adapter keeps 13/160 (8.1%) stops under the judge, against 5/160 (3.1%) under v1 and 4/160 under v1.1. The drop is still large (26% to 8%, p 2e-5).
  - At effort 0.5 it is 4.4% rather than 3.8%.
  - As on the primary HF #21 row, the judge counts the adapter's short vague asks that v1's label missed.
- **Changed, about the base model:**
  - The "ambiguous requests" stops (24% to 13% under v1) are almost all label noise: 4.2% to 0 under the judge.
  - The same holds for the plan_then_stop that v1's label showed after the user's answers (16% to 11%) and after a tool result (15% to 16%): 0 under the judge in both arms. These rows were never quoted as failures in §15.

**Label check.** label_v2 v1.1 and the judge never point in opposite directions on an extended
row. Where one moves and the other is flat (temperature-0 primed, after a tool result), the
difference is one or two replies.
