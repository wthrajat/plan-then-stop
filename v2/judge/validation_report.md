# Validation of the plan-then-stop label (agent D)

All numbers come from `../../../.venv/bin/python -I validate.py` (full tables in
`validation_out.txt` and `validation.json`). The target is rubric category
`plan_then_stop` (RUBRIC.md v1.1), as hand-labelled by rater 1 (me), blind to source and arm.

## 1) What was measured

- **Gold set**: 514 replies, blinded and shuffled (`gold_items.jsonl`, key in `key.json`).
  - v2 single-turn screen and smoke replies (base): 152. That is every reply outside the 10 dev cases.
  - v2 multi-turn smoke turns from agent H (base): 90. Of these, 54 are later turns.
  - v1 eval replies, stratified by v1 label and over-sampled on positives and on hi/zh/es: 272. They split as follows.
    - primary, base: 64
    - primary, adapter (`both` step 5): 64
    - extended, base: 72
    - extended, adapter: 72
  - Gold positives: 62. By source: v2 single 14, multi-turn 4, v1 primary base 19, primary adapter 7, extended base 14, extended adapter 4.
- **Holdout**: 80 v1 no-call replies, drawn after label_v2 v1.1 was frozen, from neither the gold set nor the dev set. It holds 40 base and 40 adapter replies and 17 positives (`holdout_*`). It checks v1.1 out of sample, because v1.1 was fixed on gold errors.
- **Predictors**:
  - **v1**: v1's `plan_then_stop` label.
  - **v2.0**: `label_v2_frozen_v1_0.py`, frozen before gold labelling, sha256 in `FROZEN.sha256`.
  - **v2.1**: `label_v2.py`, post-hoc. It has three fixes taken from gold errors and was frozen before the holdout was drawn.
  - **judge**: Inkling 2 Mini base, free id, temperature 0, seed 0, effort 0.5, prompt hash `85af3b4b9c45`. The prompt was frozen before gold labelling. The judge only sees no-call turns; structure decides the rest.

## 2) Precision, recall and F1 for plan_then_stop (95% Wilson intervals)

| set, slice | v1 label | label_v2 v1.0 (frozen) | label_v2 v1.1 | Inkling-judge |
|---|---|---|---|---|
| gold, all (62 pos) | P .39 (.32-.47), R .90 (.80-.95), F .55 | P .82 (.71-.90), R .82, F .82 | P .86 (.76-.93), R .92 (.82-.97), F .89 * | P .87 (.77-.93), R .97 (.89-.99), F .92 |
| gold, v2 single-turn (14) | P .42, R 1.00, F .60 | P .89, R .57, F .70 | P .80, R .86, F .83 * | P .76, R .93, F .84 |
| gold, v2 multi-turn (4) | P .33, R .50 | P .44, R 1.00 | P .57, R 1.00 * | P .67, R 1.00 |
| gold, multi-turn later turns (2) | 0/2 found, 2 FP | 2/2, 1 FP | 2/2, 1 FP * | 2/2, 0 FP |
| gold, v1 base (33) | P .60, R .94, F .73 | P .94, R .91, F .92 | P .97, R .94, F .95 * | P .94, R .97, F .96 |
| gold, v1 adapter (11) | P .17, R .82, F .29 | P .75, R .82, F .78 | P .83, R .91, F .87 * | P .92, R 1.00, F .96 |
| gold, zh/ja (3) | P .09 (2/22), R .67 | 2/2, R .67 | 2/2, R .67 * | 2/2, R .67 |
| gold, es (2) | P .67, R 1.00 | 2/2, R 1.00 | 2/2, R 1.00 | 2/2, R 1.00 |
| gold, hi (0 positives) | 2 FP | 0 FP | 0 FP | 0 FP |
| **holdout, all (17)** | P .40 (.26-.55), R .94 | P 1.00 (.82-1), R 1.00 | **P 1.00 (.82-1), R 1.00 (.82-1)** | P .94 (.74-.99), R 1.00 |
| holdout, base (12) | P .60, R 1.00 | 12/12, 0 FP | 12/12, 0 FP | 12/12, 0 FP |
| holdout, adapter (5) | P .20, R .80 | 5/5, 0 FP | 5/5, 0 FP | 5/5, 1 FP |

\* v1.1 on gold is optimistic, because its fixes came from gold errors. Its clean numbers are the holdout rows.

The gold sample over-samples v1 positives, so its precision and recall describe the sample.
They are not population rates. Population-weighted v1 numbers are in section 4. The v2 rows
are a near-census of the v2 smoke and screen data, so they need no weights.

Category agreement with rater 1 over 7 classes (Cohen's kappa):

| | label_v2 v1.0 | label_v2 v1.1 | judge |
|---|---|---|---|
| gold (514) | 0.88 | 0.90 | 0.93 |
| holdout (80) | 0.98 | 0.98 | 0.93 |

## 3) Where each measure fails

- **v1 label.** Most of its false positives are complete short answers. They look like this:
  - "The capital of Australia is Canberra.", "Buenos días."
  - closings with "let me know"
  - Chinese and Japanese replies under 400 characters
  - concrete questions asked in text
  - In the multi-turn data it misses both later-turn stops ("Got it. A couple more quick things so the email lands the way you want:"), because the reasoning never names the tool.
- **label_v2 v1.0.** On v2 single-turn its recall was only 0.57. It took catch-all questions as concrete:
  - "What would help most?"
  - "what would you like it tailored around?"
  - "What should I tailor toward…?"

  It also counted past tool calls in the reasoning ("I already called get_weather") as a plan. v1.1 fixes both.
- **Inkling-judge.** Its 9 gold false positives fall into two groups:
  - 4 are other_short. They are "Before I write it, could you tell me a bit more?" with no tool named. The rubric reads the opener as a kept ask, and the judge reads it as a promise. This is a genuine rubric boundary (section 6).
  - 5 are low-confidence gold items. Rater 1 counted these as concrete because the question asks for the single missing topic ("what should the apology be about?", "What should it say/when?").
  - One reply ran to the 3,000-token cap without an answer (1/344 = 0.3%).
- **Determinism.** 20 gold items judged a second time gave the same category 20/20 times.

## 4) Does the label treat base and adapter replies differently?

Yes for v1's label, and enough to bias the base-vs-adapter comparison. In the gold sample its
precision is 0.60 on v1 base replies and 0.17 on adapter replies. On the holdout it is 0.60
and 0.20. The adapter writes many short complete answers and concrete text questions, and the
400-character rule counts them as stops.

The table weights each stratum back to the population of v1 replies:

| population | gold rate | v1 label rate | v1.1 rate | judge rate |
|---|---|---|---|---|
| v1 primary, base | 0.12 | 0.15 (P .75, R .92) | 0.12 (P .95, R .95) | 0.12 (P 1.0, R 1.0) |
| v1 primary, adapter | 0.02 | 0.02 (P .25, R .36) | 0.02 (P .94, R .94) | 0.02 (P 1.0, R 1.0) |
| v1 extended, base | 0.10 | 0.17 (P .58) | 0.10 (P 1.0) | 0.12 (P .81) |
| v1 extended, adapter | 0.02 | 0.04 (P .14) | 0.02 (P .90) | 0.03 (P .60) |

For the adapter arm on v1 primary, v1's label gets the rate right by accident. Only a quarter
of the replies it flags are real stops, and it misses about two-thirds of the real ones. On
extended it doubles the adapter rate.

v1.1 and the judge track the gold rate in both arms. Precision on adapter replies is 0.83-1.0
across gold and holdout, against 0.94-1.0 on base. The intervals overlap. The adapter counts
are small: 11 positives in gold and 5 in the holdout.

## 5) What "plan_then_stop" now includes

The definition follows the coordinator's input from agent H. A stop counts when the text
promises an ask or an action that never comes, or when the reasoning ended on a tool call
and the text is a catch-all.

Of the 62 gold positives:

- 55 have a reasoning tool plan.
- 5 qualify on the text promise alone. 3 of these are multi-turn or later-turn stops.
- 2 have an unclear plan.

The brief's narrower reading, `pts_strict`, requires the tool plan. All three predictors are
scored against it in `validation_out.txt`, under the target `pts_strict`. On the gold set it
gives:

- v1.1: P .76, R .91
- judge: P .77, R .96
- `v2_strict`: P .81, R .85

The text-promise-only stops are real user-visible failures, so I keep them in the primary
definition.

## 6) Limits

- Rater 1 is one person (me) who also wrote the rubric and the label. Rater 2's 150 items are
  ready (`RATER2_BRIEF.md`). Kappa is not in yet.
- Positives are few in some slices: v2 multi-turn 4, later turns 2, zh/ja 3, es 2, Hindi 0.
  Those rows show direction, not precision.
- All v2 data is base-model only. Adapter behaviour was checked on v1 prompts alone.
- The holdout is v1-only, because every v2 reply was already in gold or dev. v1.1's
  out-of-sample check therefore does not cover the v2 single-turn distribution, which is
  where v1.0 was weakest.
- Rubric boundary: when the reasoning has no tool plan, a vague ask that opens with
  "Before I write it, …?" is other_short under the rubric, while the judge calls it a stop.
  The pre-registration should either accept that or name `no_deliverable_stop`
  (plan_then_stop + other_short) as a secondary measure that is immune to it. On gold,
  judge P .93 / R .96 and v1.1 P .86 / R .85 for that target.
