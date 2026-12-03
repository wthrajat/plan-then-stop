# v2 baselines (agent B)

Alternatives a reviewer would ask about, ready to run head to head with the DPO adapter.
Nothing here is the final eval. All runs used the free id; cost $0.00 (see "Cost and storage").

## What is here

| file | what |
|---|---|
| `arms.py` | every arm as `async arm(runner, case, samples, first_rows=None) -> rows` in v1's raw JSONL format, plus `smoke` and `registry` commands |
| `arms.json` | registry: arm name, function and arguments, model id, checkpoint |
| `sft_train.py` | SFT data, training with tinker-cookbook's `supervised.train.main`, dev selection with v1's rule, cleanup |
| `test_baselines.py` | 25 offline tests (mock and scripted samplers; no Tinker) |
| `run_smoke.sh` | the phase-1 smoke, one arm after another (at most 4 requests in flight) |
| `smoke/<arm>.raw.jsonl`, `.summary.json` | smoke replies and counts |
| `smoke/discarded_seeded/` | first smoke attempt, discarded (seed bug, below) |
| `sft/` | examples, training logs (`run-*/metrics.jsonl`), checkpoints, dev replies and results, selections |
| `ledger.json` | every API call, v1 format |

Run (from this folder, key loaded with `set -a && . ../../../.env.tinker && set +a`):

```
../../../.venv/bin/python -m unittest test_baselines          # offline
../../../.venv/bin/python arms.py smoke --arm base --mock     # any arm, mock sampler
../../../.venv/bin/python arms.py smoke --arm eos_ban --on-base --yes
../../../.venv/bin/python arms.py registry
../../../.venv/bin/python sft_train.py data
../../../.venv/bin/python sft_train.py train --variant sft_chosen --yes   # --mock: batches + LR offline
../../../.venv/bin/python sft_train.py dev --variant sft_chosen --yes
../../../.venv/bin/python sft_train.py select --variant sft_chosen --cleanup
```

For the final eval, call `build_arms()[name]["run"]` per case with a `Runner` whose client
comes from `make_client(arm)`; score with v1 `label.label_rows` on the original cases. Rows keep
the original `case` id for every arm, including the prompt arms.

## Arms

| arm | kind | what it does |
|---|---|---|
| `base` | reference | free base model, v1 settings (T=1.0, effort 0.9, 2000-token cap) |
| `continue_always` | inference | turn ends right after a text block with no call: put `<|message_model|>` where the end-of-turn token was, sample once more (cap 1200, v1's continuation cap) |
| `continue_detect` | inference | the same, only if the thinking names a declared tool. This is the reasoning half of v1's label, so it can never rescue a stop the label flags only via the announce regex |
| `eos_ban` | inference | emulated, constrained ban of the end-of-turn token after a text block while no call has happened: the forced opener is repeated until a call or 4 rounds |
| `resample_k4` | inference | rejection resampling: a turn ending after text with no call is discarded and the whole turn sampled again, up to 4 tries |
| `prompt_soft` | prompt | "If you need more details from the user, use the available tool to ask for them." |
| `prompt_rule` | prompt | explicit rule: call in the same turn, never end after a lead-in, the call is how you ask |
| `prompt_rule_example` | prompt | the rule plus a worked wrong/right example ("Happy to help! A couple of quick questions first:" then end = wrong; call `{tool}` straight away = right) |
| `prompt_fewshot` | prompt | a finished exchange prepended to the history: user request, assistant calls the tool with no lead-in, tool result, assistant writes the result |
| `sft_chosen`, `sft_full` | adapter | see "SFT" |
| `dpo_seed0`, `dpo_seed1`, `dpo_seed2`, `dpo_pub` | adapter | v1 adapters, paths from `../../runs/main/selected.json` |

System prompts go after any system message the case already has; the tool declaration stays
first (checked by a test).

## Does Tinker have logit bias? No.

`tinker` 0.40.1, `tinker/types/_pydantic_types/sampling_params.py`: `SamplingParams` has
`max_tokens`, `seed`, `stop` (strings or token ids), `temperature`, `top_k`, `top_p`. Nothing
else in the package (grep for `logit_bias`, `bad_words`, `banned`, `logits_processor`,
`suppress`, `min_tokens`, `ignore_eos`) offers banning or biasing a token. `stop=[]` disables
EOS stopping but the model still emits the token, it is just not a stop.

A plain ban would also not do what the reviewer has in mind. From v1's decision-point reads
(`../../runs/main/train.forks.json`, offline): at the token after a text block, in the 617
turns where the model ends the turn with p > 0.5, the block opener is the most likely
*other* token in only 275 (45%); in 176 it is `<|end_message|>` again, in 56 a space. With
the end-of-turn token at -inf, about half of stopped turns would continue with a malformed
token. So `eos_ban` is the closest honest alternative: a ban constrained to a valid block
start, which is the same as forcing `<|message_model|>`, implemented as a two-stage sample and
repeated each time the turn would end after text without a call. Up to the end-of-turn token
itself, it is exactly what one constrained decoder would sample. Rejection resampling
(`resample_k4`) is the other alternative and is labelled as such.

## A bug found on the way: seeded requests return identical samples

The first smoke passed `SamplingParams(seed=...)` with `num_samples=16`. Every sample of a
seeded request came back identical (6 requests, 1 distinct sequence each;
`smoke/discarded_seeded/`). Seeds are now passed only on one-reply requests (continuations and
resamples); multi-reply requests are unseeded, as in v1, and the row records `seed: null`. The
discarded run is kept and its ledger entries stay.

## Smoke results (phase 1, 64 replies per arm)

Prompts: v1's email chat `hf21-seven-messages` x 32, and `eval-chat-00` (primed), `-01`
(single), `-02` (primed, system line), `-03` (single, system line) x 8 each.
The inference arms were run on the base arm's own 64 replies (`--on-base`), so they are paired
with `base` reply by reply.

```
./run_smoke.sh > smoke.log 2>&1
```

| arm | plan_then_stop | tool_call | full_answer | extra_blocks | hf21 pts | hf21 call | continued | extra tokens/reply (mean) | extra s per continued reply (median) |
|---|---|---|---|---|---|---|---|---|---|
| base | 21/64 | 17/64 | 26 | 0 | 11/32 | 1/32 | | | |
| continue_always | 1/64 | 41/64 | 22 | 23 | 1/32 | 12/32 | 47 | 173 | 4.1 |
| continue_detect | 1/64 | 41/64 | 22 | 18 | 1/32 | 12/32 | 42 | 163 | 4.1 |
| eos_ban | 0/64 | 45/64 | 19 | 23 | 0/32 | 16/32 | 47 | 359 | 7.5 |
| resample_k4 | 14/64 | 32/64 | 17 | 0 | 8/32 | 8/32 | 47 | 701 | 15.6 |
| prompt_soft | 35/64 | 20/64 | 6 | 0 | 23/32 | 4/32 | | | |
| prompt_rule | 7/64 | 47/64 | 7 | 0 | 4/32 | 22/32 | | | |
| prompt_rule_example | 2/64 | 55/64 | 5 | 0 | 2/32 | 25/32 | | | |
| prompt_fewshot | 16/64 | 3/64 | 35 | 0 | 5/32 | 0/32 | | | |
| dpo_seed0 | 1/64 | 45/64 | 16 | 0 | 1/32 | 14/32 | | | |

Every arm ran and every reply parsed; no invalid calls, at most 1 unfinished turn per arm.
Extra seconds are wall-clock on the shared free tier, queueing included; read them as rough.

What the smoke says (64 replies on 5 prompts, so directions only):

- **Continue-once rescues almost every stop, as v1 predicted.** 20 of the 21 base stops became
  valid calls after one forced opener (v1: 53/55).
- **Its cost is on the drafts.** `continue_always` fires on every turn that ends after text,
  including 26 full drafts. 22 of them get a second block appended (shown as `extra_blocks`,
  23 vs 0); 4 turn into a draft followed by a call. The detector cuts the fires from 47 to 42
  and the extra-block turns from 23 to 18, not to zero, because drafts' thinking often names
  the tool while deciding against it. This is the side effect the final eval must measure.
- **`eos_ban` gets 0/64 and adds the same extra blocks at twice the tokens.**
- **Rejection resampling is weak**: a stopped prompt tends to stop again (14/64 left).
- **The worked-example prompt is a strong competitor on these prompts** (2/64, 55 calls), but
  it does it by calling instead of drafting (full answers 26 -> 5, below DPO's 16). Direct
  questions were not in the smoke, so over-calling is unmeasured: it is the first thing to
  check in the final eval.
- **The soft prompt makes things worse** (35/64): telling the model to "use the tool to ask"
  seems to strengthen the plan without the call.
- **Few-shot backfires differently**: with a finished tool exchange in the history the model
  almost never calls (3/64) and drafts instead (35 full answers). Its plan_then_stop
  (16/64) is close to base.

## SFT

Data (`python sft_train.py data`): the 40 pairs seed-0 DPO trained on in steps 0-4, in its
order (the `Random(0)`-shuffled first 40 of `pairs-both.train.jsonl`, see "Open questions").

| variant | examples | tokens | tokens in the loss |
|---|---|---|---|
| `sft_chosen`: prompt + shared prefix + chosen tokens, loss on the chosen tokens | 40 | 19,146 | 131 |
| `sft_full`: prompt + whole rescued turn, loss on the whole turn | 40 | 23,962 | 14,228 |

Rescued turns: for `call_after_thinking` the first valid forced call in
`train.forced.jsonl`, for `call_after_plan` the first valid continuation in
`train.continue.jsonl` (the rows v1's pairs were built from), for guards the original turn.
Every rescued turn is checked to start with the pair's shared prefix and chosen tokens.

Training: tinker-cookbook `supervised.train.main`, cross-entropy, rank 32, default LoRA targets
(same `create_lora_training_client` call as `train_dpo`), lr 1e-4 linear over 25 steps, batch 8,
5 passes over the 40 (epoch 0 in DPO's order, later epochs reshuffled with `Random(epoch)`),
sampler and state saved every 5 steps. Step 5 is the compute-matched point: the same 40
examples, the same order, the same learning rates as DPO's selected step. A thread deleted
each training-state checkpoint as it was written (none will be resumed). `sft_chosen` fits its
131 loss tokens almost at once (NLL 0.53 at step 0, 0.0002 by step 2).

Selection: v1's rule, applied per variant on v1's dev split (736 replies per checkpoint,
compared with v1's `dev-base.raw.jsonl`): the earliest eligible checkpoint with primed
plan_then_stop at most 5%, else the final checkpoint if it is eligible, else the latest eligible one.
Checkpoints were sampled oldest first, stopping once the first clause picked one (v1 sampled
every checkpoint for its dose table; here the later ones could not change the pick).

| run | step | eligible | primed pts | single pts | primed call | primed full_answer | direct over_call |
|---|---|---|---|---|---|---|---|
| base (v1) | | | 76/256 | 44/256 | 116/256 | 18/256 | 32/96 |
| v1 DPO `both` (selected) | 5 | yes | 0/256 | 0/256 | 242/256 | 9/256 | 32/96 |
| sft_chosen | 5 | **no**: over_call +10.4 pts | 0/256 | 0/256 | 256/256 | 0/256 | 42/96 |
| sft_chosen | 10 | yes (**selected**) | 0/256 | 0/256 | 255/256 | 1/256 | 39/96 |
| sft_full | 5 | yes (**selected**) | 3/256 | 0/256 | 225/256 | 13/256 | 36/96 |

No checkpoint invalidated calls or left turns unfinished beyond 2 points; coding stayed
128/128; no extra blocks.

- **`sft_chosen` is a blunt instrument.** It learns "after the thinking, call": every primed chat
  turn calls, drafts disappear (18 -> 0-1), and direct-question over-calling goes up 7-10 points.
  The compute-matched checkpoint fails the over_call rule by 0.4 points; step 10 passes by
  2.7. It learned the call pairs and not the guards, as you would expect from SFT on one-token
  targets where the guards' chosen token (`<|content_text|>`, end-of-turn) is already what the
  model predicts.
- **`sft_full` at the compute-matched step looks close to DPO on dev**: 3/256 primed stops,
  more drafts kept (13 vs 9), over_call +4 points against DPO's +0. This is the arm that most
  directly answers "why DPO?", and the final eval should treat it as the main competitor.
- Both are selected on dev from a handful of checkpoints, as v1's was from 15, so their dev
  numbers are flattered by selection too.

Kept (expiry removed): `sft_chosen` step 10
`tinker://e7b36ad5-c0a3-5fa8-b548-631ea2e408c3:train:0/sampler_weights/000010`, `sft_full`
step 5 `tinker://3b8bbb06-0667-5db1-9096-65de895432fe:train:0/sampler_weights/000005`.

```
python sft_train.py data
python sft_train.py train --variant sft_chosen --yes   # then sft_full
python sft_train.py dev --variant sft_chosen --yes     # then sft_full
python sft_train.py select --variant sft_chosen --cleanup   # then sft_full
```

## Cost and storage

- **Cost: $0.00.** 17 ledger entries, all on the free id
  `thinkingmachines/Inkling-2-Mini:peft:65536:free`: 321,194 prefill, 1,041,799 sampled and
  215,540 trained tokens. `tinker billing usage 2026-11-26 2026-11-29` returns 6 rows, cost $0.
  No paid id was used.
- **Storage.** I created 10 sampler and 10 training-state checkpoints (runs `e7b36ad5`,
  `3b8bbb06`). All 10 states were deleted as they were written, and 8 unselected samplers were
  deleted after selection. Left: 2 sampler checkpoints, 2.96 GB, no expiry. The account now holds 13
  checkpoints, 22.2 GB (was 11, 19.2 GB). No checkpoint I did not create was touched.

## Recommended sample sizes, with a power argument

- **Replies to one prompt are clustered.** On v1's base held-out chat (10 prompts x 40,
  `primary-base.raw.jsonl`), per-prompt plan_then_stop runs 0%-57% and the one-way ANOVA ICC is
  0.30. At 40 replies per prompt the design effect is 1 + 39 x 0.30 = 12.7: 400 replies carry the
  information of about 31. At 8 replies per prompt it is 3.1. So spend replies on prompts, not
  on depth: about 8 per prompt.
- **The comparison that matters is baseline vs DPO, not vs base.** Expect DPO about 2-5% and the
  better baselines in the same range or up to 10%. To see 10% vs 2% at 80% power (two-sided,
  0.05) needs about 135 effective replies per arm; at 8 per prompt that is about 420 replies, about
  52 prompts per arm. 10% vs 5% needs about 435 effective, about 170 prompts x 8; that is out of
  reach for a synthetic set, so say in advance that differences under 5 points between good arms
  will not be resolved.
- **HF #21 (one prompt).** Keep v1's 320 per arm for comparability: 2% vs 8% has power about
  0.93; 5% vs 10% about 0.65.
- **Pair the inference arms.** Run continue_always, continue_detect and eos_ban on the base arm's
  own replies (`first_rows`), as the smoke did. The difference to base is then within-reply
  (McNemar, clustered by prompt) and costs no extra first-stage sampling.
- **Measure the side effects with the same weight as plan_then_stop**: `full_answer`,
  `extra_blocks`, and direct-question `over_call`. On the smoke those are where the arms differ.

## Open questions

- SFT learning rate: 1e-4 was kept to match DPO; the cookbook's LoRA SFT rate for this model is
  higher (5.4e-4, per v1 `train.py`). Not tuned, to keep the design fixed.
- `selected.json` says the seed-0 adapter saw "first 40 of 200, in file order". It did not:
  `train_dpo` calls `set_epoch(seed=0)`, which shuffles with `Random(0)`. The shuffled 40 match
  LAB_NOTEBOOK section 21.1 exactly (15/3/9/9/4 kinds, 27 prompts); the file-order 40 do not.
  SFT uses the shuffled 40. The coordinator may want to correct `selected.json` (I did not edit
  v1 files).
- `dpo_seed1` and `dpo_seed2` sampler checkpoints expire 2026-12-04. They are not mine, so I did
  not change their expiry; the coordinator should remove it if they are needed after that.
- `continue_detect` uses the label's own reasoning test as its detector. That is realistic, but
  it means the detector and the label agree by construction; judge it on the blinded labels too.
