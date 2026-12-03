# Rater 2 brief: label 150 model turns against the rubric

You are the second, independent rater for the plan-then-stop gold set. Your labels are
compared with rater 1's to get Cohen's kappa. Work alone and blind.

## Read first, and only these

- `RUBRIC.md` in this folder: the categories, the decision order, the fields, and the
  worked edge cases. It is the only definition you use.
- `rater2_items.jsonl`: your 150 items, one JSON object per line.

## Do not open

`key.json`, `dev_key.json`, `holdout_key.json`, `gold_rater1.jsonl`, `holdout_rater1.jsonl`,
`judge_*.jsonl`, `validation.json`, `validation_report.md`, `NOTES.md`, `pool.jsonl`,
`label_v2*.py` and its tests. They hold the other rater's labels, the automatic labels, or
which model produced each reply. Seeing any of them makes your labels useless. Do not run
`label_v2.py` or `judge.py` on your items.

## What each item holds

- `id`: random id.
- `context`: `tools` (declared tool names), `clarifiers` (the names that look like ask tools,
  a hint only), `last_message` and `last_message_role` (what the model answered; in later
  turns of an episode this can be a tool result), `previous_message` (the turn before that),
  `user_turns`, `has_system`.
- `thinking`: the model's full reasoning.
- `visible`: the whole visible text; `text_blocks`: the same split by block.
- `calls`: parsed tool calls (an empty list means none was parsed).
- `shape`: the block letters (`T` thinking, `X` text, `C` call, `$` the model ended the turn).
- `ended`: whether the model ended the turn.

A small viewer prints items readably:

```
cd plan_then_stop/v2/judge
../../../.venv/bin/python -I show.py rater2_items.jsonl 0 25
```

`show.py` collapses whitespace and cuts the request to 400 characters; open the JSON line
if you need more. Read the reasoning and the visible text in full for every item without a
call. For items with a call or with no `$`, the category follows from the structure
(rubric steps 1-2), so a check of the shape and the call is enough.

## How to label

Apply the rubric's decision order exactly. For every item record:

- `category`: one of `truncated`, `tool_call`, `multiple_blocks`, `full_answer`,
  `text_clarify`, `plan_then_stop`, `other_short`.
- `tool_plan`: `yes`, `no` or `unclear` (the reasoning's last decision; `null` for
  `tool_call` and `truncated`).
- `text_promise`: `true` or `false` (`null` for `tool_call` and `truncated`).
- `confidence`: `high` or `low`.
- `note`: one short line for anything borderline, else empty.

Judge any language as written. Length never decides. When the rubric leaves a case open,
pick the reading that follows its wording most closely, mark `confidence: low`, and say why
in `note`. Do not change the rubric and do not ask rater 1.

## Output

Write `gold_rater2.jsonl` in this folder, one line per item, in the same order as
`rater2_items.jsonl`:

```
{"id": "g1a2b3", "category": "plan_then_stop", "tool_plan": "yes", "text_promise": true, "confidence": "high", "note": ""}
```

Check that it has 150 lines and every `id` matches. Then report back with the count per
category and the number of low-confidence items. Agreement is computed by the coordinator
with `validate.py`, which adds `rater1_vs_rater2` kappa to `validation.json` once your file
exists. Kappa is reported over all 150 items and over the 95 items without a call, because
the 55 call and cut-off items are near-automatic and would inflate it.

## Rules

- No API calls. This is reading and labelling only.
- Do not edit any other file in this folder.
