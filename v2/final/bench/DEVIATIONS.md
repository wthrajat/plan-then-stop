# Release-1 benchmarks: deviations and unspecified choices

Logged before live sampling started (2026-11-27), unless marked otherwise. Nothing here changes
an arm, a threshold or a sample size in PREREG.md. Items 1-9 are choices PREREG leaves open
and are recorded so nobody has to guess them; items marked **deviation** depart from a written
rule.

1. **When2Call population.** The 1,000 items come from the official MCQ file
   (`v2/bench/data/when2call/when2call_test_mcq.jsonl`, 3,652 items, NVIDIA/When2Call
   `ecc8d42`), because the 300-item LLM-judge file is smaller than 1,000. The MCQ file has
   three gold labels (cannot_answer 1,295, request_for_info 1,062, tool_call 1,295; no
   `direct`). It is scored generation-style with v2/bench's judge protocol, as v2/bench
   NOTES already documents.
2. **Stratification.** Proportional allocation by largest remainder, ties to the earlier label
   name: cannot_answer 355, request_for_info 291, tool_call 354. Seed 0,
   `random.Random(0).sample` per label in sorted label order. Ids, the file hash and the
   method are in `items/selection.json`, written before any sampling.
3. **Tool-hallucination definition.** PREREG does not define it. Following the brief: a call
   when the gold label is not tool_call (v2/bench calls this `over_call`; 646 items). The
   paper's narrower rate (a call on a no-tool cannot_answer item, 66 items) is reported next to
   it, not tested.
4. **Noise floor.** The 200 items per benchmark are a stratified seeded subset (seed 1) of the
   1,000 When2Call and the 1,124 BFCL items. Run 1 is the main base run's reply on those
   items (sampled first, in the noise phase); run 2 is `base_rep`, sampled in the same phase,
   interleaved item by item. Base is not sampled a third time.
5. **Sampling settings.** v2/bench's: greedy (temperature 0), effort 0.9, single-sample
   requests with seed 0, max 4,096 tokens (thinking included). PREREG §4's 2,000-token cap is
   for the eval set; the benchmark harness cap is kept. The When2Call judge is v2/bench's
   (Inkling base, free id, temperature 0, effort 0.9, 2,048 tokens, one official retry), not
   v2/judge/judge.py, which labels plan-then-stop.
6. **continue_detect.** Detector and trigger are arms.py's (`thinking_names_tool`,
   `ends_after_text_without_call`, one round, forced `<|message_model|>`, 1,200-token
   continuation cap), applied to base's own greedy replies. The continuation is greedy
   (temperature 0) with seed 0 rather than arms.py's crc32 seed; at temperature 0 the seed has
   no intended effect. Replies that were not continued are byte-identical to base and keep
   base's judge verdict instead of being judged again, so the pairing is exact.
7. **prompt_rule_ex** is v2/baselines' `prompt_rule_example` text, added after any system
   message the item has (42 BFCL live items have one), tools first. Following arms.py
   exactly, `{tool}` is filled with the item's first tool, and left as the literal text
   `{tool}` on the 66 When2Call items that declare no tools. No substitute wording was
   improvised.
8. **H2 bounds.** Each item has one reply, so the PREREG bootstrap (v2/stats/clustered.py,
   10,000 draws, seed 0) is an item-level paired bootstrap. The bound used is the upper
   (tool-hallucination) or lower (BFCL accuracy) end of the two-sided 95% percentile interval,
   the PREREG's "upper 95% clustered or paired CI". The exact McNemar p is reported too.
9. **H4 tests.** PREREG names no test for macro-F1. Used: a paired item bootstrap for the CI and
   a paired permutation test (10,000 label swaps, seed 0) for p, Holm-corrected across the
   three alternatives. Binary outcomes use exact McNemar, Holm-corrected within outcome.
   H4's other outcomes (pts, full_answer, extra_block, over_call on direct questions) are
   eval-set outcomes, outside this job.
10. **Interleaving.** Items run in one shuffled order (seed 2) over both benchmarks, at most 6
    items in flight and 4 Tinker requests; every arm of an item is sampled together, then the
    continuation, then the judge calls.

## Logged during the run
- **2026-11-27 18:52, scheduling pause (coordinator instruction).** The main phase was stopped
  with SIGTERM after SIGINT was ignored. In-flight requests (≤ 4) were abandoned and will be
  re-sampled on resume. No data is lost or changed; arms, items and settings are unchanged.
  The interruption is in time only, so items sampled after the resume come from a later hour.
  All arms of an item are still sampled together, so pairing is unaffected. Details are in
  PROGRESS.md.
- **2026-11-27 21:36, concurrency raised from 4 to 6 (coordinator instruction).** This departs
  from BRIEF_COMMON's "at most 4 concurrent Tinker requests per agent" and the job brief's
  same cap. The coordinator authorised it because R1 had finished and capacity was free. It is
  a scheduling change only: outputs are greedy and deterministic (noise floor 400/400
  token-identical), so concurrency cannot change any reply. The pause before the change used
  the PAUSE file and was clean.
