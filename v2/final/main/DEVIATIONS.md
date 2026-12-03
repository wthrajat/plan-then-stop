# Deviations and implementation notes, v2 main eval (R1)

Each entry gives what differs from PREREG (or what PREREG leaves open), and why. Arms,
sizes, thresholds and labels are unchanged.

## Deviations

- **PREREG §9 names "the v2 report command"; none exists in v2/stats.** `v2/stats/cluster.py`
  only reports the v1 eval, and nothing in v2/stats implements Holm. The analysis here
  (`analyze.py`) calls the frozen primitives in `v2/stats/clustered.py` unchanged (paired
  two-level bootstrap, exact Wilcoxon, sign test, Wilson/Newcombe), with 10,000 draws and
  seed 0 as PREREG §6 states. (`cluster.py`'s own default seed is 20261127; PREREG's seed 0
  wins.) Holm is the standard step-down, written in `analyze.py`.
- **Judge driver.** `v2/judge/judge.py` is imported unchanged (hash verified against
  FROZEN.sha256 and the prompt hash `85af3b4b9c45` checked at start). Its `main()` is not used,
  because it writes to v2/judge/ledger.json and stops at a 600-call development cap.
  `judge_main.py` calls judge.py's own `prompt_tokens`, `_sample` (temperature 0, seed 0, one
  sample, effort 0.5, 3,000 tokens) and `parse_answer`, with its own ledger and a gate shared
  within the 8-request limit. Labels are therefore the same function of the reply.

## Definitions PREREG leaves open (fixed before any final-eval data was read)

- Arm names map to `v2/baselines/arms.py`: dpo_s0/1/2 = dpo_seed0/1/2, prompt_rule_ex =
  prompt_rule_example, force_call = eos_ban (max 4 rounds), continue_detect = continue_detect
  (1 round). Rows keep the arms.py name in `registry_arm`.
- Primary category per reply: structure first (truncated, tool_call, multiple_blocks, as in
  label_v2.structural), else the judge's letter; an unparseable judge reply falls back to
  label_v2 v1.1 (PREREG §5).
- Outcomes on the primary label: pts = plan_then_stop; tool_call, text_clarify, full_answer
  = those categories; unfinished = truncated; extra_block = more than one text or more than
  one thinking block in the turn (v1's `extra_blocks`, structural, any turn); over_call = any
  call block on a direct question; "call made and valid" on agentic = v1 outcome `tool_call`
  (a parsed call to a declared tool; `invalid_tool_call` counts as not valid).
- H1 and H3 use the 150 distinct clarification chats (the 20 system-first copies are only in
  the order sensitivity analysis). The email chat is never pooled.
- H4 "full_answer on chats where base drafts at least once": clarification chats (150) where
  base has full_answer in at least one of its 8 replies.
- H4 "extra tokens": tokens sampled per reply beyond one ordinary turn, i.e. arms.py's
  `extra_tokens` for the inference arms (forced openers plus continuations) and 0 for every
  other arm; compared per prompt as a mean. Mean output tokens per reply, extra prefill and
  extra requests per reply are reported next to it, descriptively.

## Observations (no change made)

- `arms.with_system_prompt` formats the worked example with `case.tools[0]["name"]`. On the
  30 no-tool controls the `{tool}` placeholder stays literal in prompt_rule_ex's system
  prompt, and on cases whose first tool is not the clarifier the example names that tool.
  This is arms.py as published; it is run as written.

## Run log

- 17:50-20:33: sampling, 3,000 units, 24,800 replies (2,480 per arm, 10 arms), 0 unit errors,
  no adapter failed to load. Sampler at 6 concurrent requests, judge in follow mode at 2.
- 20:33: the follow-mode judge was stopped (SIGTERM) and restarted at 8 concurrent requests.
  Judge rows are append-only, so nothing was lost or judged twice, but the usage of the calls
  since its last ledger flush (fewer than 200 calls, free id, $0) is missing from ledger.json.
  The authoritative judge call count is the number of rows in judge.jsonl.
- 21:30: judging finished. 11,320 judge rows, all prompt hash 85af3b4b9c45, 0 call errors,
  45 unparseable replies -> label_v2 v1.1 fallback (PREREG §5). 0 replies without a label.

## Changes to frozen code after the freeze (both made after results were computed)

- **report_md.py, display only.** Rows that begin with an "n" cell dropped one `|`, so columns
  shifted. Fixed the slice and regenerated; no number changed. `ANALYSIS_FROZEN.sha256` keeps
  the pre-fix hash; analyze.py and label_main.py are unchanged (hashes still match).
- **validation_sample.py: top-up to reach the >= 300 PREREG requires.** The frozen rule (16
  judge positives + 16 negatives per arm, 10 arms) gave 292 items, because force_call has only
  4 judged replies in all (forcing a block opener nearly always yields a call or a multi-block
  turn, which structure labels). The shortfall (28) is now filled from the other arms'
  undrawn judged replies, half judge positives and half negatives, at random (seed 20261128);
  each item keeps its arm x verdict stratum and the key stores the stratum size, so per-arm
  rates can be reweighted N/n. I had seen the per-stratum counts (which show judge positives
  per arm) when making this change; no item content was read. Result: 320 items, 141 judge
  positives.

## Validation sample scope

- Drawn only from replies the judge labelled (no call, one text block, turn ended). All other
  turns are labelled from structure, so judge precision and recall can only differ from the
  truth on these. prompt_rule_ex replies may reveal their arm to a rater when the reasoning
  quotes the added rule; that cannot be blinded away without editing the reply.

## Observations on the results (no change made)

- force_call (arms.py `eos_ban`, no detector) fires on every turn that ends after text,
  including correct answers on direct questions and no-tool controls. Those turns become
  multi-block, which the rubric labels `multiple_blocks` before `full_answer`, so its
  full_answer rate reads 0% everywhere. Its draft content is still there; extra_block and the
  token cost are the fair measures of that side effect.
- prompt_rule_ex on no-tool controls: full_answer 59.6% -> 38.8%. Those prompts carry the
  literal `{tool}` text noted above; the drop may come from that, not only from the rule.

## PREREG §5 correction (after the validation landed, 21:38)

- **Raters.** PREREG §5 asks for two independent raters hand-labelling the sample. The
  coordinator's raters are two models (rater A Opus, full reads; rater B Sonnet, full reads on
  items 1-40 and head/tail reads after, its full re-read cut off by an API safeguard). Rater A
  is gold as the coordinator directed; rater B is used only on the 307 items where A and B
  agree on plan_then_stop vs not.
- **Added sensitivity, not registered: a recall bound.** Both raters found 0 missed stops in
  179 judge negatives, so estimated recall is 1.00 with no bootstrap spread. I added a view
  with a 3/179 = 1.68% missed-stop rate in every judge-negative stratum. Rank tests are not
  reported in that view, because the fixed added share makes nearly every per-prompt
  difference non-zero; it is read on the joint CI only.
- **Choices PREREG leaves open.** Precision and recall are estimated per arm over all judged
  replies of the arm (every group) and applied to the clarification chats. The corrected rate
  uses the additive form (pts share x precision + judged-negative share x missed-stop rate),
  which equals judged rate x precision / recall at the arm level and stays defined when an
  arm's judged rate is 0. Joint CIs resample eval prompts and replies (replies multinomially
  over pts / judged negative / structural) and validation items within strata, independently.
- **Scope.** As noted above, the sample covers judge-labelled replies only; structure-decided
  turns are not validated.
