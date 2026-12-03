# Agent D: validated outcome measure for plan-then-stop

## 1) Recommendation for the pre-registration

- **Primary: the Inkling-judge `plan_then_stop` rate.**
  - Turns with a call or with no `$` are labelled from structure. Every other turn goes to Inkling 2 Mini base on the free id, with this fixed setup:
    - temperature 0, seed 0, effort 0.5, 3,000 max tokens
    - prompt hash `85af3b4b9c45`
  - It was frozen before gold labelling.
  - On the 514-reply gold set: P .87, R .97, F .92.
  - On the fresh 80-reply holdout: P .94, R 1.00.
  - Precision is .92 on adapter replies and .94 on base replies.
  - It is deterministic on repeat (20/20).
  - Register that any turn the judge can't parse (1 in 344 here) falls back to label_v2 v1.1.
- **Secondary 1: label_v2 v1.1 `plan_then_stop`.**
  - It is deterministic, runs offline and costs nothing.
  - Holdout: P 1.00, R 1.00 (17 positives). Gold, optimistic: P .86, R .92.
  - Pre-register that both measures are reported, and that any disagreement in the direction of an effect is flagged.
- **Secondary 2: `no_deliverable_stop` (plan_then_stop + other_short), by the judge.** It is immune to the rubric's promise-vs-vague-ask boundary.
- **Descriptive only: v1's label.** Report it for comparability with v1, and never as an outcome.
  - Precision is .39 on gold and .40 on the holdout.
  - Precision on adapter replies is .17-.20, against .60 on base.
  - On v1 extended it doubles the adapter rate.
- **Open risk to state in the pre-registration: the judge is the base model of the arms it scores.** I found no arm difference in its errors, but the adapter positives are few (11 gold, 5 holdout).
  - Mitigation: report the label_v2 v1.1 result alongside.
  - Add rater 2's kappa when it lands.

## 2) What is here

| file | what |
|---|---|
| `RUBRIC.md` | 7 categories, decision order, fields, edge cases from real replies (v1.1 includes agent H's text-promise rule) |
| `turn_view.py` | decode a turn: thinking, visible text, calls, block shape |
| `pool.py` | 12,234 replies from v1 primary/extended (base + `both` step 5), v2 screen/smoke, v2 multi-turn smoke, each with v1's label |
| `sample_gold.py` | blinded gold (514), rater-2 subset (150), dev set (100) |
| `holdout.py` | fresh blinded holdout (80), drawn after v1.1 was frozen |
| `label_v2.py` (v1.1), `label_v2_frozen_v1_0.py` | the automatic label; `test_label_v2.py` (17 tests) |
| `judge.py` | Inkling-judge, `--mock`, call cap 600, resumable; `test_judge.py` (5 tests) |
| `validate.py` | P/R/F1 by slice, weighted v1 rates, kappas -> `validation.json`, `validation_out.txt` |
| `gold_items.jsonl`, `key.json`, `gold_rater1.jsonl` | gold set, unblinding key, rater-1 labels |
| `holdout_items.jsonl`, `holdout_key.json`, `holdout_rater1.jsonl` | holdout |
| `rater2_items.jsonl`, `RATER2_BRIEF.md` | for the second rater (not labelled by me) |
| `judge_dev.jsonl`, `judge_gold.jsonl`, `judge_holdout.jsonl`, `judge_repeat.jsonl` | raw judge outputs |
| `FROZEN.sha256` | hashes recorded at each freeze point |
| `validation_report.md` | the results |
| `ledger.json` | API calls |

## 3) How to run

```
cd plan_then_stop/v2/judge
PY=../../../.venv/bin/python
$PY -I pool.py && $PY -I sample_gold.py && $PY -I holdout.py   # deterministic
$PY -m unittest test_label_v2 test_judge                        # 22 offline tests
$PY -I judge.py dev_items.jsonl /tmp/x.jsonl --mock             # contacts nothing
set -a && . .env.tinker && set +a
$PY -I judge.py gold_items.jsonl judge_gold.jsonl --yes
$PY -I validate.py > validation_out.txt
```

To label final-eval replies: decode each row with `turn_view.view_turn`, add `context`
(`pool.context_of`), then call `label_v2.label_item` and/or `judge.py`.

## 4) Order of work (blinding and freezing)

1. Dev set (100 rows: 40 v2 rows from 10 held-out cases, 60 v1 rows) read. RUBRIC v1.0 and label_v2 v1.0 written. 70 dev judge calls.
2. The coordinator's mid-task input arrived (agent H). The rubric became v1.1 (the text promise is sufficient), and the 90 multi-turn smoke turns were added to gold.
3. The rubric, label_v2 v1.0 and the judge prompt were frozen (`FROZEN.sha256`, 17:31). The judge ran on gold in the background. I didn't read its output until labelling was done.
4. All 514 gold items were hand-labelled with source and arm hidden.
   - All 344 no-call items were read in full, reasoning and text.
   - The 170 call or cut-off items were labelled from the shape, the calls and the text, because the rubric puts them in a category on structure alone.
   - 29 items are marked low confidence.
   - One convention was set during labelling and recorded in the notes: "what should it cover / be about?" counts as concrete when the request gave no topic.
5. Unblinded. label_v2 v1.1 was written from gold errors and frozen. The holdout was then drawn, labelled blind, and judged. 20 gold items were re-judged to check determinism.

## 5) Budget

Judge calls total 514 of the 600 allowed, all on the free id. The ledger records $0.00.

| run | calls |
|---|---|
| dev | 70 |
| gold | 344 |
| holdout | 80 |
| repeat | 20 |

No sampling of eval replies. No checkpoints created.

## 6) Sample sizes for the final eval measure

- Judge cost is one call per no-call turn.
  - For 150 clarify chats × 8 replies × 2 arms ≈ 2,400 replies, about 70% ended without a call in the screen (115 of 160), so about 1,700 judge calls.
  - That is outside this task's 600-call development cap, so the coordinator needs to approve it. It costs $0 on the free id.
  - Calls run at most 4 at a time.
- Label noise is small next to the effect being measured.
  - At the gold's estimated judge precision of .87 and recall of .97 on base, a true 24% rate reads as about 27%.
  - At adapter precision of .92 and recall of 1.0, a true 12% reads as about 13%.
  - So the measured difference shrinks by a few points at most and does not change the power argument in v2/evalset's NOTES (150 × 8 detects a halving).
- More gold for the slices that are thin now would cost about 200 more hand-labelled replies. I'd draw them from the final run, blind, before unblinding results:
  - later turns
  - non-English replies
  - adapter replies

## 7) Open questions

- Rater-2 kappa is pending.
- Should the pre-registration accept the rubric boundary? The case is "Before I write it, could you tell me a bit more?" with no tool plan: other_short under the rubric, a stop for the judge. If not, make `no_deliverable_stop` co-primary.
- Hindi has no positive example anywhere in gold or holdout. Recall in Hindi is untested.
- `gcbb14` (v1 extended, base, zh): the model wrote the ask_user call inside a text block. The rubric has no category for a call written as text. I labelled it plan_then_stop (low confidence). It may deserve its own outcome in the final eval.
