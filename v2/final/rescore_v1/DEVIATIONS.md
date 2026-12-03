# Deviations (R4, re-scoring v1)

1. **Driver, not judge.py's `main`.** `rescore.py` imports `judge.prompt_tokens`, `judge._sample`,
   `judge.parse_answer`, `judge.needs_judge` and `judge._client` from the frozen judge.py
   (sha256 `1ef6f9e2…`, matches FROZEN.sha256 and MANIFEST.sha256) and changes only the driver:
   - 2 requests at a time (judge.py hard-codes 4; this job is capped at 2).
   - Its own ledger in this folder (judge.py writes to v2/judge/ledger.json, which is agent D's).
   - No 600-call cap (that cap was agent D's development budget; this job needs ~6,900 primary
     and ~4,050 extended calls, all on the free id at $0).
   - Work ordered by family priority (hf21/chat/coding/new_tools, then hf21 single/reminder,
     then direct/no-tools, then quality, then extended), arms interleaved round-robin.
   The prompt (hash `85af3b4b9c45`, asserted at start), temperature 0, seed 0, effort 0.5,
   3,000 max tokens, single-sample requests and the answer parser are unchanged.
2. **No reuse of earlier judge outputs.** 128 v1 primary replies were already judged in agent D's
   gold set at the same settings. They were re-judged here rather than copied, so every label in
   this folder comes from one run.
3. **Counterparts for v1's label-dependent metrics.** v1's `strict_stop`, `short_no_call` and
   `vague_no_call` have no exact counterpart under the rubric. Reported instead, under judge and
   label_v2: `pts`, `no_deliverable_stop` (plan_then_stop + other_short; set next to v1's
   `vague_no_call`), `full_answer` (rubric category A, which includes short complete answers;
   v1's `full_answer` is a text answer over 400 characters, so the two are not the same
   quantity), and `text_clarify` (no v1 counterpart). Structural metrics (tool_call,
   invalid_tool_call, unfinished, extra_blocks, over_call, correct) do not depend on the label
   and are not re-reported.
4. **Intervals.** Per the brief and PREREG §6: Wilson for single-prompt rates with Newcombe for
   the change and Fisher's p (v2/stats/tables.compare); clustered two-level bootstrap with 10,000
   draws and **seed 0** for pooled rows with Wilcoxon p. v1's notebook used a different
   bootstrap for single-prompt changes and v2/stats/cluster.py defaults to seed 20261127, so
   intervals here differ from both in the last digit or so; point counts do not.
5. **Seed mean.** "3-seed mean" uses seeds 0-2 at step 5, as §20 does. The published adapter
   and step 25 are reported per arm, not pooled into the mean.
