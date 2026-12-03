# Deviations and notes: final multi-turn runs (R3)

Each entry says what differs from PREREG §4-§6 or from the brief, why, and how it is reported.

## 1) Notes (not deviations, recorded so a reader can check them)

- **Arm name.** PREREG's `prompt_rule_ex` is `prompt_rule_example` in `v2/baselines/arms.py`
  and `arms.json`. The system text is built by `arms.with_system_prompt` itself, appended after
  the scenario's own system message (or alone for the 9 dialogues that send none).
- **prompt_rule_ex in the agent loops says "call list_dir straight away with the questions".**
  `arms.with_system_prompt` fills `{tool}` with the first declared tool, which is `ask_user` in
  every dialogue but `list_dir` in the agent toolset. Used as registered, unchanged. The agent
  result for this arm should be read with that in mind.
- **Seeds.** Every multi-turn request is a single-sample request. Each turn gets the seed
  `derived_seed(0, episode key) + turn index` from v2/multiturn. The episode key includes the arm
  and sample index, so no two requests share a seed. PREREG bans seeds only on multi-sample
  requests. The judge (temperature 0, seed 0, one sample) and user-sim (temperature 0, seed 0)
  run as frozen.
- **One user-sim cache across arms.** All four arms run in one process, so the LLM user's
  per-(scenario, question) cache is shared. The user is temperature 0 and seed 0, so a cached
  answer is the answer it would have given again.
- **Concurrency.** One semaphore of 4 covers the model under test (all arms) and the user-sim.
  Labelling runs after sampling, never alongside it.
- **Interleaving.** The queue is scenario, then sample, then arm, with at most 8 episodes open.
  The judge queue is round-robin over arms.
- **Judge items** are built as `v2/judge/pool.py` built the 90 multi-turn smoke turns the judge
  was validated on: for a later turn, the "message before" is a one-line summary of the model's
  previous turn and the "last message" is the user-sim's reply or the tool result.
- **v1's label in multi-turn.** v2/multiturn's episode metric `pts_turns` drops a turn the
  environment accepted as the deliverable; `pts_turns_v1` keeps the raw v1 label. Both are
  reported as v1-label rows. The primary judge label is used per turn, as is.

## 2) Deviations

None. No episode failed, none was re-run, no prompt was dropped. 3 of 1,282 dialogue judge replies were unparseable and fell back to label_v2 v1.1, as registered (2 hit the judge's 3,000-token cap). One delivered turn (`dialogue|product-copy|prompt_rule_ex|5`, turn 1) was judged plan_then_stop and counts as one under the primary label, as registered.
