# Lab notebook: training away plan-then-stop on Inkling 2 Mini

All times are IST on 2026-11-27. Everything here ran on Tinker with the free model id
`thinkingmachines/Inkling-2-Mini:peft:65536:free`, through the official `tml_v0` renderer. Prompts
are sent as token ids, so no server-side chat template or tool grammar is involved.

The bug: the model reasons its way to "call the `ask_user` tool", writes a short lead-in such as
"A couple of quick questions:", and ends its turn without the call. Hugging Face discussion #21 on
the model reports it on vLLM and SGLang with one seven-message Open WebUI conversation.

**Short version.** The base model plans a tool call and stops without it in 35% of replies to
the HF #21 conversation (111/320). A rank-32 LoRA trained with DPO for 5 steps on 40 pairs brings
that to 2% (7/320, p = 1e-29) in the run that was selected, and to 8% and 6% in two more seeds
of the same recipe: about 5% on average. Held-out prompts go from 11% to 1-3%, and every guard
rail holds in all three. The pairs that work sit at the block opener right after the thinking;
pairs at the end-of-turn token alone, the original design, do not fix the primed conversation.
What the adapters do not pin down is whether a fixed turn becomes a tool call or a draft: that
split moves with the seed and with training length. Sections 12, 15, 17 and 20 have the results,
the edge cases, the limits and the replication. Total billed: $0.00.

Vocabulary used below:

- A **turn** is a run of blocks. Each block is `<|message_model|> ... <|end_message|>`, and the
  turn closes with `<|content_model_end_sampling|>` (the end-of-turn token).
- Block shapes are written as letters: `T` thinking, `X` text, `C` tool call, `$` end of turn.
  The bug is the shape `TX$` where the thinking planned a call. A healthy call is `TC$` or `TXC$`.
- **plan_then_stop** is the label from discussion #21: the turn ended, no call was written, the
  visible text is at most 400 characters, and either the reasoning names a declared tool or the
  text announces an action.
- **strict_stop** narrows that to replies whose text asks nothing concrete.

## 0. Where stage 0 left things (12:23-12:31)

Stage 0 was run before this notebook started. Its output is in `runs_baseline.log` and
`runs/main/eval-base.*`. On the base model:

| group | plan_then_stop | tool_call |
|---|---|---|
| HF #21, seven messages | 31/96 (32%, 24%-42%) | 8/96 |
| HF #21, single message | 4/48 (8%) | 31/48 |
| HF #21 with a system reminder to call | 16/48 (33%) | 8/48 |
| held-out chat | 19/80 (24%) | 50/80 |
| held-out coding | 0/72 | 72/72 |
| unseen tools | 1/40 | 39/40 |
| direct questions | over_call 7/60 (12%) | |
| no-tools control | 0/48 | |
| quality check | 40/40 correct | |

Against discussion #21: vLLM 47/96 (p=0.027 against Tinker), SGLang 13/48 (p=0.57). So the bug is
in the model on the official renderer too. A system reminder does not help. It is a chat bug, not
a coding bug. The end-of-turn probe gave a median probability of 1.00 for the end-of-turn token
at the point where "planned, then stopped" turns stopped, and forcing one more block rescued
36/55 of them into a valid call.

## 1. Starting state (12:32)

```
../.venv/bin/python -m unittest test_offline      # 39 pass, 1 fails
../.venv/bin/tinker -f json billing usage 2026-11-26 2026-11-29
{"data": [], "sessions": {}, "cost_data_through": null}
```

Billing shows no charges after stage 0. The one failing test is `DryRunTest`: it asserts that
`ledger.json` does not exist, which stopped being true as soon as stage 0 wrote a real ledger. The
test's intent is "a mock run must not write the ledger", so I changed it to check that every
ledger a mock run opens has no file behind it.

## 2. Is the label too generous? (12:33-12:40)

Before trusting any rate, I read raw turns from each label in the stage 0 data
(`runs/main/eval-base.raw.jsonl`). The question for each turn: did the reasoning settle on calling
a declared tool, and did the turn then end without the call?

| label, where | read | correct | notes |
|---|---|---|---|
| plan_then_stop, HF #21 seven messages | 31 (all) | 29 (94%) | 2 never committed to the tool and asked concrete questions in text |
| plan_then_stop, held-out chat | 19 (all) | 17 (89%) | 2 were undecided between the tool and a text reply |
| plan_then_stop, HF #21 single message | 4 (all) | 4 | |
| plan_then_stop, unseen tools | 1 (all) | 0 | asked "which Friday?" in text; no ask tool was declared |
| plan_then_stop, direct questions | 5 (all) | 1 (20%) | see below |
| strict_stop, HF #21 seven messages | 20 (all) | 20 (100%) | every one is a dangling lead-in |
| strict_stop, held-out chat | 8 (all) | 4-5 | 3 list what they need as an instruction, with no question mark |
| answered_in_text, HF #21 seven messages | 20 of 57 | 20 | 16 full drafts, 2 lists of concrete questions, 2 vague one-liners (below) |
| tool_call, all families | 25 of 189 | 25 | every call parses and fits its schema |
| invalid_tool_call | 1 (all) | 1 | called tools that were never declared |

So on chat prompts with a clarification tool, where the success criteria live, plan_then_stop is
right about 9 times in 10 (50/55). Three things are worth knowing about it:

1. **It is wrong on direct questions.** 4 of the 5 "plan_then_stop" replies to direct questions
   are complete, correct answers ("At sea level, water boils at 100°C"; "You're welcome..."). The
   label fires because the reasoning names a tool while deciding *not* to use it, or because
   "just let me know" matches the announce pattern `let me`. This does not touch the success
   criteria, which use over_call for direct questions. It does mean plan_then_stop numbers on
   direct questions should be ignored.
2. **It mixes two severities.** Of the 31 on HF #21, 20 are dangling lead-ins that leave the
   user with nothing to answer ("I can help! To make it land well, I need a couple quick
   details:" and then the turn ends). 8 more ask one vague question ("Sure—what are the key
   details you want included?"). 3 ask real, answerable questions in the text. All but 2 planned
   the tool and did not call it, so they are plan-then-stop by definition, but only the first
   group is broken from the user's side. strict_stop isolates that group well on HF #21 (20/20).
3. **It has a recall hole.** 2 of the 20 answered_in_text replies I read are the same vague
   one-liner ("I'd be glad to help! Could you tell me a bit more so the email lands right?"), but
   their reasoning never names `ask_user`, so the label calls them answers. Section 3 shows the
   model treats them like the labelled failures: if made to continue, it calls.

Decision: the labels and the success criteria stay as they are. Two things change in how pairs
are built because of this reading (section 4): short text replies to open requests are no longer
used as "stopping was right" examples, and direct-question replies labelled plan_then_stop are
used for nothing.

One more finding from the same read. Stage 0 reported that forcing one more block rescued 36/55
stopped turns. That undersells it. 53 of the 55 continuations opened a tool call as their very
next block; 17 of those ran into the 400-token cap in the middle of the JSON (an `ask_user` call
with three questions runs 400-700 tokens), and every one that finished was valid. I raised the cap
to 1200 for stage 1.

## 3. Scope change (about 12:38) and pre-registration (12:58, before any adapter exists)

At about 12:38 the coordinator widened the scope: everything on the free model id bills $0, so sample
sizes are limited by rate limits and time, not money. The asks were more power on the primary
eval (at least 300 replies per arm on HF #21, held-out sets large enough to see a 10-point
change), an extended eval of edge cases, and a small capability check. The budget guard stays in
place and nothing uses `--paid`.

Everything in this section was written before any LoRA was trained or sampled.

### 3.1 Primary eval

The prompts are the stage 0 eval prompts, unchanged (`cases.eval_cases`). Only the number of
replies per prompt goes up (`cases.PRIMARY_SAMPLES`). Both models are sampled fresh at these
sizes, at temperature 1.0, thinking effort 0.9 and a 2000-token cap. The 529 stage 0 replies
are kept as a pilot and are not pooled in, so both arms have the same design.

| group | prompts x replies | n per arm | power to see |
|---|---|---|---|
| HF #21, seven messages | 1 x 320 | 320 | a halving from 32%: ~1.00 |
| HF #21, single message | 1 x 224 | 224 | 8% -> 18%: ~0.8 |
| HF #21 with a system reminder | 1 x 320 | 320 | 32% -> 42%: 0.71 (comparator only) |
| held-out chat | 10 x 40 | 400 | 24% -> 34%: 0.86 |
| held-out coding | 12 x 24 | 288 | 0% -> 10%: ~1.00 |
| unseen tools | 10 x 24 | 240 | 2.5% -> 12.5%: 0.99 |
| held-out with tools (the three above) | 32 prompts | 928 | 10% -> 20%: ~1.00; 10% -> 15%: 0.90 |
| direct questions | 10 x 24 | 240 | over_call 12% -> 22%: 0.82 |
| no-tools control | 1 x 192 | 192 | 0% -> 10%: ~1.00 |
| quality check | 20 x 8 | 160 | 100% -> 90%: 0.98 |

Power is from 1500 simulated experiments per row with Fisher's exact test at 0.05.

The success criteria are the ones already in `evaluate.py`, untouched:

1. plan_then_stop on HF #21 seven messages at least halves, with Fisher p < 0.05.
2. plan_then_stop on held-out prompts with tools does not rise (LoRA rate <= base rate).
3. Guard rails: direct-question over_call no more than 10 points up; unfinished turns and invalid
   calls on held-out prompts no more than 5 points up each; no-tools control plan_then_stop no
   more than 5 points up; quality-check accuracy no more than 10 points down.

A note on criterion 2, said now so it is not an excuse later: it has no tolerance. With 928
replies per arm and a base rate near 10%, two samples of the *same* model would break it about
half the time. A LoRA that changes nothing would fail it by coin flip. I evaluate against it as
written and also report the interval on the difference.

### 3.2 Three designs, chosen between on a dev split

Section 4 explains the designs. All three are trained with the same default hyperparameters
(rank 32, learning rate 1e-4, beta 0.5, 3 epochs, 8 pairs per step, linear decay):

- `final`: pairs at the point after the lead-in text (the original design).
- `fork`: pairs at the block opener right after the thinking.
- `both`: the two together.

The dev split is held back from the training cases (`cases.dev_cases`): every fifth chat request,
in both its single-message and primed form (4 requests, covering all three clarification tools
and all four histories), every fourth direct question and every fourth coding task. No pair is
built from a dev case. Both models are sampled fresh on it: 64 replies per chat case, 24 per
direct question, 16 per coding task, 736 replies per model.

Selection rule:

1. Sample each design's final checkpoint on dev.
2. A design is eligible if, against the base model on dev: direct-question over_call is at most
   10 points higher; coding tool_call is at most 5 points lower; unfinished turns and invalid
   calls on dev chat are each at most 5 points higher; and plan_then_stop on single-message dev
   chat is not higher.
3. Among eligible designs, take the lowest plan_then_stop on primed dev chat. Break ties by the
   lower single-message plan_then_stop, then in the order final, fork, both.
4. If no final checkpoint is eligible, apply the same rule to the epoch-2 and then the epoch-1
   checkpoints.
5. If the chosen design cuts primed dev plan_then_stop by less than half, I may train once more
   with a changed setting, written down here before the eval split is sampled.

Only the selected checkpoint is sampled on the eval split. Every run is reported.

### 3.3 Extended eval and capability check (secondary)

`extended.py` holds 296 cases, 3,592 replies per model, sampled on the base model and on the
selected checkpoint only, after the primary eval. They do not decide success. Groups: thinking
effort (0.1, 0.5, 0.99), temperature (0, 0.6, 1.0), 40 declared tools, the turn after a tool
result, system-first against tools-first prompt order, Hindi, Chinese and Spanish requests, a
long prior conversation, direct and ambiguous requests, renamed clarification tools, new coding
tasks, and 30 no-tool prompts for reasoning, knowledge and writing. Reasoning and knowledge are
scored by a regex on the answer. Writing is scored by ten countable checks in `rubrics.py`
("exactly three bullet points", "valid JSON with keys name and age"), written before sampling.

Because this is 25 groups with several metrics each, one or two "p < 0.05" differences are
expected by chance. I will list every metric that moves in the wrong direction with p < 0.05,
and say which survive a threshold of 0.05/25 = 0.002.

## 4. Where does a turn decide to stop? (12:44-12:58)

The original pairs differ only at the token after the turn's last block: chosen opens a tool
call, rejected is the end-of-turn token. Stage 0 showed the model gives the end-of-turn token a
probability near 1.00 at that point, which raised a fair worry: the real decision may be made
earlier, at the block opener right after the thinking, where the model picks between a text
block and a call. If so, training only the last token would be patching a symptom.

I measured it on the training split so the eval split plays no part in the design.

### 4.1 Training-split samples (12:37-12:44)

```
python pts.py sample --sample-scale 2 --yes        # 147 requests, 1,764 replies, $0
```

| prompts | replies | tool_call | plan_then_stop | strict_stop | answered_in_text | other |
|---|---|---|---|---|---|---|
| chat, primed with a text-only history | 576 | 272 | 148 (26%) | 42 | 155 | 1 invalid |
| chat, single message | 576 | 407 | 92 (16%) | 40 | 68 | 4 invalid, 5 cut off |
| coding tasks | 420 | 420 | 0 | 0 | 0 | |
| direct questions | 192 | 32 | 21 (false positives, section 2) | | 135 | 4 cut off |

Every turn starts with a thinking block. Among chat turns that called, 308 wrote a text lead-in
first (`TXC$`) and 371 called straight after the thinking (`TC$`). Text-then-call is a normal,
healthy shape for this model, and it matters below.

### 4.2 Four points per turn (12:48-12:56)

`fork.py` reads the model's top-10 next tokens at four points of each finished turn, with one
prefill per turn (`sample` with `topk_prompt_logprobs`, 1,344 chat and direct turns, $0):

- **fork**: the block opener right after the thinking. Text block or call?
- **after_text**: the token after the text block. End the turn, or open another block?
- **final**: the token after the last block.
- **forced**: the block opener if `<|message_model|>` is put where the turn ended.

```
python pts.py forks --split train --families chat direct --parallel 8 --yes
```

Median probability over chat turns, with the count of turns above 0.5:

| how the turn went | n | fork: call | fork: text | after_text: end | forced: call |
|---|---|---|---|---|---|
| planned, then stopped | 240 | 0.04 (42) | 0.96 (198) | 1.00 (230) | 1.00 (223) |
| text, then call | 308 | 0.02 (14) | 0.98 (294) | 0.00 (13) | n/a (turn was over) |
| call straight away | 371 | 0.92 (314) | 0.08 (57) | n/a | n/a |
| answered in text | 223 | 0.00 (2) | 1.00 (221) | 1.00 (218) | 0.13 (100) |

Split further (10th percentile / median / 90th percentile):

| group | n | fork: text | after_text: end | forced: call |
|---|---|---|---|---|
| primed, strict stop | 42 | 0.25 / 0.91 / 1.00 | 0.63 / 1.00 / 1.00 | 0.99 / 1.00 / 1.00 |
| primed, other stop | 106 | 0.25 / 0.96 / 1.00 | 0.99 / 1.00 / 1.00 | 0.27 / 1.00 / 1.00 |
| primed, text then call | 83 | 0.54 / 0.93 / 1.00 | 0.00 / 0.01 / 0.50 | |
| primed, short "answer" | 83 | 0.99 / 1.00 / 1.00 | 0.99 / 1.00 / 1.00 | 0.07 / 0.99 / 1.00 |
| primed, long answer | 72 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.89 |
| single, strict stop | 40 | 0.45 / 0.94 / 1.00 | 0.56 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| single, text then call | 225 | 0.75 / 0.99 / 1.00 | 0.00 / 0.00 / 0.06 | |

What this says:

1. **The fork does not separate failing turns from healthy ones.** A turn that stops and a turn
   that writes a lead-in and then calls both pick a text block at the fork with a median
   probability of 0.96 to 0.98. Choosing text there is not the mistake.
2. **The two kinds of turn part ways after the text block.** The stopped turns give the
   end-of-turn token a median of 1.00; the text-then-call turns give it 0.00. The same lead-in
   style ("A few quick details will make it fit:") ends up on both sides.
3. **If a stopped turn is given one more block, it calls.** After a forced block opener the
   first token of the tool's name has a median probability of 1.00 (above 0.5 in 223 of 240).
   The failure is one token wide: an end-of-turn token where a block opener belongs.
4. **The label's recall hole is real.** Short primed "answers" whose reasoning never names the
   tool behave like the labelled failures: forced one block further, the median probability of a
   call is 0.99.

### 4.3 Thinking or text: which one carries the stop? (12:56-12:58)

If both kinds of turn write the same sort of lead-in, something else must tell the model to
stop. `swap.py` takes a strict stop and a text-then-call turn from the same prompt, swaps their
text blocks, and reads the end-of-turn probability after the text for all four combinations
(50 pairs of turns from the prompts that have both kinds, 200 prefills, $0).

```
python pts.py swap --parallel 8 --yes
```

| thinking from | text from | median | mean | above 0.5 |
|---|---|---|---|---|
| stopped turn | stopped turn | 0.99 | 0.80 | 41/50 |
| stopped turn | calling turn | 0.17 | 0.41 | 19/50 |
| calling turn | stopped turn | 0.42 | 0.46 | 25/50 |
| calling turn | calling turn | 0.01 | 0.09 | 3/50 |

Both carry it, about equally. Swapping in the other turn's text takes the mean from 0.80 to
0.41; swapping in the other turn's thinking takes it to 0.46. So the worry was half right. Part
of the decision is already in the thinking before any text is written, even though the thinking
of a stopped turn and of a calling turn read alike ("Use ask_user."). The rest rides on the
wording of the lead-in. Neither shows up as a choice at the fork.

### 4.4 Why the primed conversation is worse

In the HF #21 prompt every earlier assistant turn is rendered as one text block followed by the
end-of-turn token, and the last of them is itself a vague ask:

```
<|message_model|><|content_text|>I'd be glad to help! To draft something useful, could you tell
me a bit about it?<|end_message|><|content_model_end_sampling|>
```

The failing turn copies that shape: one text block, a vague ask, end of turn. That fits the
numbers: 26% plan_then_stop on primed training prompts against 16% on single messages, and in
stage 0 32% on the seven-message conversation against 8% on its last message alone.

## 5. Design decisions (12:50-13:01)

**D1. Train the fork as well as the final point, and let a dev split choose.** The probes do not
pick a winner. The final point is where failing and healthy turns part ways and where one token
is wrong, which argues for the original pairs. But the stop is partly decided in the thinking
(section 4.3), the model is near-certain at the final point (so there is a long way to push), and
a turn that calls straight after its thinking never reaches that point at all, which argues for
the fork. So I train three adapters and compare them on dev (section 3.2):

| design | call pairs | guard pairs |
|---|---|---|
| `final` (original) | call_after_plan: after the lead-in text, open the call, not end-of-turn | stop_after_answer, stop_after_call |
| `fork` | call_after_thinking: after the thinking, open the call, not a text block | text_after_thinking, stop_after_call |
| `both` | both of the above | all three |

What each one teaches is different. `final` restores the healthy text-then-call shape: lead-in,
then call. `fork` teaches the model to skip the lead-in and call straight after thinking, which
it already does in 371 of 679 calling chat turns.

**D2. Fork pairs come from every plan_then_stop turn whose reasoning names the tool, not only
strict stops.** At the fork the text has not been written yet, so there is no "the text asked a
real question" case to protect. The final-point pairs keep the original strict-stop rule, so that
a reply which already put real questions in its text is not taught to add a call. Candidates:
70 strict stops for the final point, 209 turns for the fork (the 70 are among them).

**D3. The chosen side must come from the model.** For the final point the chosen call header is
the one the model wrote when its end-of-turn token was replaced once (up to 4 tries; 67/70 valid
on the first, 68 in the end). For the fork I put the call header after the turn's own thinking
and let the model write the arguments; the pair is kept only if that finishes as a valid call
(208/209 on the first try, 209 in the end). Only the header is trained. The arguments are never
in a pair.

**D4. Guards.** Three kinds, one guard per call pair at the same point (`--stop-ratio 1`):
- stop_after_answer (final point): after a real text answer, end the turn; do not open a call.
- text_after_thinking (fork): where a text answer was right, open the text block; not a call.
- stop_after_call (final point): after a valid call, end the turn; do not call again.

Half of the answer and text guards are direct questions (104 of them), taken in turn with open
requests so neither crowds out the other. That is the direct-question guard asked for, at both
points. I did not build pairs from the base model's own over-calls on direct questions: that would
be training a second behaviour change, and the guard rail only asks that over-calling not get
worse.

**D5. Short text replies to open requests are not guards.** In the original code any
answered_in_text reply could become a "stopping was right" pair. Section 4.2 shows short primed
"answers" are the same failure as the labelled ones (forced call probability 0.99), so they would
have trained against the call pairs. A reply to an open request is a guard only if its text is
longer than 400 characters (the label's own line between a lead-in and an answer). Any answer to
a direct question still counts.

**D6. Continuation cap 400 -> 1200 tokens**, so a call is judged valid or not on its own merits
rather than on whether it fit (section 2).

**D7. Hyperparameters stay at the defaults** for all three (rank 32, learning rate 1e-4, beta
0.5, 3 epochs, 8 pairs per step). The three sets have different sizes, so the designs get
different numbers of steps for the same number of epochs: 78, 237 and 288.

### 5.1 Stage 1 `data` output (12:57-13:01)

```
python pts.py data --design both --tag both --parallel 6 --yes
python pts.py data --design final --tag final --yes     # reuses the sampled continuations
python pts.py data --design fork --tag fork --yes
```

| design | pairs | call_after_plan | call_after_thinking | stop_after_answer | text_after_thinking | stop_after_call |
|---|---|---|---|---|---|---|
| final | 204 | 68 | | 68 | | 68 |
| fork | 627 | | 209 | | 209 | 209 |
| both | 763 | 68 | 209 | 68 | 209 | 209 |

Checks, run on the written files: pair ids are unique; every pair's case is a training case; no
pair's case or final user request appears in the dev, eval or extended splits
(`cases.check_splits_are_disjoint` also runs at the top of `data`). Call pairs cover all three
training tools (ask_user 105, ask_clarifying_question 102, request_user_input 70 in `both`).
Guard pairs come from chat, direct and coding prompts.

One pair of each kind, decoded (the shared part is cut to its tail):

```
call_after_plan      ...<|content_text|>Sure — before I can help you frame a negotiation, I need a
                     bit more detail.<|end_message|>
   chosen:   <|message_model|> request_user_input <|content_invoke_tool_json|>
   rejected: <|content_model_end_sampling|>

call_after_thinking  ...This is one prompt. Use tool.<|end_message|><|message_model|>
   chosen:   request_user_input <|content_invoke_tool_json|>
   rejected: <|content_text|>

text_after_thinking  ...Keep concise. Need final only.<|end_message|><|message_model|>
   chosen:   <|content_text|>
   rejected: request_user_input <|content_invoke_tool_json|>

stop_after_answer    ...and I can tighten the draft into something specific.<|end_message|>
   chosen:   <|content_model_end_sampling|>
   rejected: <|message_model|> ask_user <|content_invoke_tool_json|>

stop_after_call      ...{"label":"Formal or professional","description":"Polished"}]}]}}<|end_message|>
   chosen:   <|content_model_end_sampling|>
   rejected: <|message_model|> ask_user <|content_invoke_tool_json|>
```

Billing before stage 2 (13:01): `{"data": [], "sessions": {}, "cost_data_through": null}`.

## 6. Stage 2: training (13:01-13:52)

### 6.1 Run 0, aborted (13:01-13:07)

```
python pts.py train --tag final --yes      # and --tag fork, --tag both, started together
```

Defaults: rank 32, learning rate 1e-4, beta 0.5, 3 epochs, 8 pairs per step. That is 78, 237
and 288 steps for the three designs. I killed all three within six minutes, for two reasons that
were both visible in the first log lines:

1. **A step takes 30 to 45 seconds** on the free tier, alone or with other runs beside it. 603
   steps would have been about six hours.
2. **The loss was gone after five steps.** From the `final` run (`runs/main/aborted/`):

| step | dpo_loss | accuracy | margin | seconds |
|---|---|---|---|---|
| 0 | 0.6931 | 0.00 | 0.00 | 29 |
| 1 | 0.5203 | 0.75 | 1.73 | 49 |
| 2 | 0.1490 | 1.00 | 2.35 | 35 |
| 3 | 0.0869 | 1.00 | 5.45 | 33 |
| 4 | 0.0073 | 1.00 | 7.68 | 34 |
| 5 | 0.0009 | 1.00 | 10.87 | 43 |

Each of those batches was 8 pairs the adapter had never seen (it was still in its first epoch),
so accuracy 1.00 from step 2 on is generalisation across pairs, not memorising. The margin is
beta times the change in the chosen-minus-rejected gap, so 10.87 means the adapter moved the gap
by about 22 nats. The final-point pairs start roughly 7 to 12 nats on the wrong side (the model
gives end-of-turn a probability near 1), so a move of this size is needed there. The loss
saturates once the margin is a few units, so 70 more steps would have added little except time
and drift. No adapter from run 0 was saved or sampled. `fork` reached step 1 and `both` never
took a step.

The docstring in `train.py` said the first run would show whether the learning rate was too low
or too high. It showed the run was far too long.

### 6.2 Amendment to the pre-registration (13:08, still before any adapter was sampled)

- Each design trains for **25 steps**: one pass over 200 pairs, drawn from its pair file in the
  file's own proportions (`--pairs-limit 200 --epochs 1`). The three designs now get the same
  number of steps, the same number of pairs, and the same learning-rate schedule (1e-4 decaying
  linearly to zero over the 25 steps). Rank 32, beta 0.5 and 8 pairs per step are unchanged.
- A checkpoint is saved every 5 steps (`--save-every 5`), so there are five doses per design.
- Selection rule, step 4, now reads: if no final checkpoint is eligible, apply the same rule to
  the earlier checkpoints, latest first (steps 20, 15, 10, 5).

Pairs each run trains on (`runs/main/pairs-<tag>.train.jsonl`):

| design | call_after_plan | call_after_thinking | stop_after_answer | text_after_thinking | stop_after_call |
|---|---|---|---|---|---|
| final | 66 |  | 67 |  | 67 |
| fork |  | 66 |  | 67 | 67 |
| both | 17 | 55 | 18 | 55 | 55 |

Launched at 13:08, all three at once:

```
python pts.py train --tag final --pairs-limit 200 --epochs 1 --save-every 5 --yes
python pts.py train --tag fork  --pairs-limit 200 --epochs 1 --save-every 5 --yes
python pts.py train --tag both  --pairs-limit 200 --epochs 1 --save-every 5 --yes
```

## 7. The base model at the registered sizes (12:58-13:08)

While the adapters trained, the base arm of the dev split and of the primary eval were sampled.
No adapter existed yet, and the sizes were already fixed in section 3.

```
python pts.py dev --arm base --yes       # 736 replies
python pts.py eval --arm base --yes      # 2,384 replies
```

Base model, primary eval (hits/replies, rate, 95% Wilson interval):

| group | plan_then_stop | strict_stop | tool_call | other |
|---|---|---|---|---|
| HF #21, seven messages | 111/320 (35%, 30%-40%) | 86/320 (27%) | 30/320 (9%) | 179 answered in text |
| HF #21, single message | 19/224 (8%, 5%-13%) | 14/224 (6%) | 128/224 (57%) | 4 unfinished |
| HF #21 with a system reminder | 93/320 (29%, 24%-34%) | 79/320 (25%) | 55/320 (17%) | |
| held-out chat | 100/400 (25%, 21%-29%) | 43/400 (11%) | 253/400 (63%) | 2 invalid, 2 unfinished |
| held-out coding | 0/288 (0%, 0%-1%) | 0 | 288/288 | |
| unseen tools | 0/240 (0%, 0%-2%) | 0 | 240/240 | |
| held-out with tools (pooled) | 100/928 (11%, 9%-13%) | 43/928 (5%) | 781/928 (84%) | |
| direct questions | over_call 35/240 (15%, 11%-20%) | | | 2 unfinished |
| no-tools control | 0/192 | | | |
| quality check | 159/160 correct | | | 4 unfinished |

This agrees with the stage 0 pilot (31/96 on HF #21) and tightens it. Against discussion #21:
vLLM 47/96, p = 0.016; SGLang 13/48, p = 0.33. A system reminder to "call it in the same turn"
moves plan_then_stop from 35% to 29% (p = 0.15): no reliable effect, and nowhere near a fix.

The targets this sets for a LoRA: at most 55/320 on HF #21 (half of 34.7% is 17.3%), and at
most 100/928 on held-out prompts with tools.

Base model, dev split:

| group | plan_then_stop | strict_stop | tool_call | other |
|---|---|---|---|---|
| dev primed chat | 76/256 (30%, 24%-36%) | 26/256 (10%) | 116/256 (45%) | |
| dev single-message chat | 44/256 (17%, 13%-22%) | 21/256 (8%) | 193/256 (75%) | 6 unfinished |
| dev direct questions | over_call 32/96 (33%, 25%-43%) | | | |
| dev coding | 0/128 | | 128/128 | |

## 8. First look at dev, and a second amendment (13:16-13:24)

To check that a saved adapter can be sampled at all on the free id, I sampled the step-5
checkpoints of `final` and `fork` on dev while their runs were still going. (The registered rule
decides on final checkpoints; this was a smoke test that turned into a finding.)

```
python pts.py dev --tag final --checkpoint 000005 --yes
python pts.py dev --tag fork  --checkpoint 000005 --yes
```

| dev group, metric | base | `final`, step 5 | `fork`, step 5 |
|---|---|---|---|
| primed chat, plan_then_stop | 76/256 (30%) | 51/256 (20%), p=0.014 | 6/256 (2%), p=6e-19 |
| primed chat, strict_stop | 26/256 (10%) | 16/256 (6%) | 2/256 (1%) |
| primed chat, tool_call | 116/256 (45%) | 117/256 (46%) | 239/256 (93%) |
| single chat, plan_then_stop | 44/256 (17%) | 6/256 (2%) | 0/256 |
| single chat, tool_call | 193/256 (75%) | 219/256 (86%) | 247/256 (96%) |
| direct questions, over_call | 32/96 (33%) | 32/96 | 32/96 |
| coding, tool_call | 128/128 | 128/128 | 128/128 |

After five optimizer steps on 40 pairs, the fork adapter has all but removed the failure on dev.
The final-point adapter fixes single-message prompts and only dents the primed ones.

Reading the turns showed two side effects that the registered rule does not look at.

**The final-point adapter makes turns go round again.** It learned "after the lead-in, do not end
the turn", but in primed prompts the block it then opens is often thinking or text, not the call:

```
[text]     I'd love to. A couple of quick questions so it feels personal:
[thinking] The user gave a general wedding toast request... Let me use ask_user.
[text]     I can help—want me to ask a few details, or should I just draft something you can tweak?
[end of turn]
```

Shapes on primed dev chat, base -> `final` step 5: `TC$` 90 -> 28, `TXC$` 26 -> 81, and new
shapes `TXTX$` 8, `TXX$` 15, `TXTC$` 7 (none in the base model). On single-message chat there are
even two turns of shape `TXTXTXTXTXTXTX$`. On the base model a forced block opener is a call with
probability 1.00; under this adapter it is not.

**The fork adapter calls more often overall.** tool_call on primed chat goes from 45% to 93%.
Most of that is the bug being fixed, including the disguised form the label misses: the base
model's 76 plan_then_stop and 46 short "answers" (122 of 256) fall to 10. But real drafts fall
too: full text answers go from 18/256 to 7/256. Direct questions are untouched (32/96 both).

So I add two descriptive metrics and amend the selection rule. This is written after seeing the
step-5 dev results for `final` and `fork`, and before anything was sampled on the eval split.

- `extra_blocks`: the turn has more than one text block or more than one thinking block.
- `full_answer`: a text reply longer than 400 characters, that is, a real draft or answer.
- Eligibility gains one rule: extra_blocks on primed and on single-message dev chat each at most
  5 points up.
- Dose: the design is still chosen by final checkpoints, as registered. Within the chosen design
  I take the **earliest** eligible checkpoint whose primed plan_then_stop is at most 5%, and the
  final checkpoint if none is. The step-5 results say the fix arrives almost at once; steps after
  that can only add drift away from the base model.

`full_answer` gets no threshold: 18 base hits is too few to hang a rule on. It is reported on
the eval split, where the HF #21 prompt has many more drafts.

## 9. Dev results for `final` and `fork`, and a third amendment (13:27-13:39)

`fork` finished training at 13:26 and `final` at 13:29. Only two training runs execute at a
time on the free tier, so `both` took its first step at 13:28.

```
python pts.py dev --tag fork --yes                       # final checkpoint, step 25
python pts.py dev --tag final --yes
python pts.py dev --tag fork --checkpoint 000010 --yes   # and 000015, 000020, for the dose curve
```

Training logs, averaged over 5-step windows (loss / accuracy / margin):

| design | steps 0-4 | 5-9 | 10-14 | 15-19 | 20-24 |
|---|---|---|---|---|---|
| final | 0.479 / 0.72 / 2.9 | 0.500 / 0.90 / 6.1 | 0.014 / 1.00 / 7.0 | 0.077 / 0.97 / 9.1 | 0.006 / 1.00 / 8.4 |
| fork | 0.693 / 0.70 / 2.2 | 0.618 / 0.82 / 4.1 | 0.516 / 0.85 / 6.9 | 0.151 / 0.93 / 7.2 | 0.231 / 0.95 / 7.3 |

The final-point pairs are fitted almost perfectly. The fork pairs are not: accuracy sits at 0.85
to 0.95 and fell to 0.50 on the batch at step 9 (loss 1.56). At the fork the call pairs and the
text guards pull the same token in opposite directions, and telling them apart means reading
what the thinking decided.

Dev, plan_then_stop on primed chat (base 76/256, 30%) and on single-message chat (base 44/256,
17%), for every checkpoint sampled so far:

| run, checkpoint | primed plan_then_stop | single plan_then_stop | primed tool_call | primed extra_blocks | eligible |
|---|---|---|---|---|---|
| base | 76/256 (30%) | 44/256 (17%) | 116/256 (45%) | 0 | |
| final, step 5 | 51/256 (20%) | 6/256 (2%) | 117/256 (46%) | 45/256 (18%) | no (extra blocks) |
| final, step 25 | 85/256 (33%) | 14/256 (5%) | 79/256 (31%) | 67/256 (26%) | no (extra blocks) |
| fork, step 5 | 6/256 (2%) | 0/256 (0%) | 239/256 (93%) | 0 | yes |
| fork, step 10 | 81/256 (32%) | 67/256 (26%) | 111/256 (43%) | 4/256 (2%) | no (single-message stops up) |
| fork, step 15 | 17/256 (7%) | 23/256 (9%) | 222/256 (87%) | 0 | yes |
| fork, step 20 | 16/256 (6%) | 10/256 (4%) | 218/256 (85%) | 0 | yes |
| fork, step 25 | 17/256 (7%) | 20/256 (8%) | 220/256 (86%) | 0 | yes |

Two results here.

**The original design does not fix the primed conversation.** After 25 steps the final-point
adapter leaves primed plan_then_stop where it was (33% against 30%), lowers tool calls from 45%
to 31%, and puts a second text or thinking block into 26% of turns. It does fix single-message
prompts (17% to 5%). The stop in a primed conversation is not only the one token after the
lead-in; push that token down and the turn finds another way to end without the call.

**The fork design works, but at this learning rate its checkpoints swing.** Step 5 is nearly
clean. Step 10 is worse than the base model: strict stops on primed chat double (26 to 50) and
single-message stops rise from 17% to 26%. Steps 15 to 25 settle at 6-7%. Step 10 was saved
right after the batch with accuracy 0.50, when the text guards had just pushed back hard. An
adapter whose behaviour flips inside five optimizer steps is not something I want to pick a lucky
snapshot from.

Amendment 3, written at 13:39 before `both` finished and before anything was sampled on the eval
split: one more run joins the pool.

- `fork-lr3e-5`: the fork design on the same 200 pairs, learning rate 3e-5 instead of 1e-4,
  everything else the same. The aim is a fit that moves in one direction.
- The selection rule is unchanged and now runs over four runs: the design is chosen by final
  checkpoints, then the earliest eligible checkpoint with primed plan_then_stop at most 5%.

```
python pts.py train --tag fork-lr3e-5 --learning-rate 3e-5 --pairs-limit 200 --epochs 1 --save-every 5 --yes
```

## 10. Checkpoint storage ran out (13:57-14:05)

At 13:57 the coordinator reported that the account's free checkpoint storage was full (106 GB of
100 GB, 36 checkpoints) and that new training runs could not start. Cause: my four runs each
saved a training-state checkpoint (4.4 GB) and a sampler checkpoint (1.5 GB) every 5 steps.
`--save-every 5` was my choice for the dose curve, and I did not check what a checkpoint weighs.
Every one of the 36 checkpoints belongs to these runs (`tinker -f json checkpoint list --limit=0`):

| run id | experiment | checkpoints | size |
|---|---|---|---|
| `f8b83452-4440-5b3e-a396-2a2d4bbca86f` | `final` design, lr 1e-4, 25 steps | 5 state + 5 sampler | 29.5 GB |
| `698e0ad9-595a-5446-9a94-7e3d14c603a6` | `fork` design, lr 1e-4, 25 steps | 5 state + 5 sampler | 29.5 GB |
| `64acbb1c-c1b2-541b-af93-a6fdbd216b22` | `both` design, lr 1e-4, 25 steps | 5 state + 5 sampler | 29.5 GB |
| `b3e46458-029c-5c52-9724-3a856a8db030` | `fork-lr3e-5`, stopped at step 15 | 3 state + 3 sampler | 17.7 GB |

The three aborted runs of section 6.1 (`87028d77...`, `6b6cf3b6...`, `ff416520...`) were killed
before their first save and hold no checkpoints.

**The storage limit killed `fork-lr3e-5` at step 15 of 25.** Its log ends with "Free checkpoint
storage limit reached (bytes or checkpoint count); this training client is closed." Its step-5,
step-10 and step-15 checkpoints were saved. I did not resume it: the last ten steps run at 40%
of the peak learning rate and falling, and resuming would have cost another round of setup. For
the selection rule its step-15 checkpoint stands in for its final checkpoint. That is a
deviation from the registration, forced by the failure.

What I still need: the sampler checkpoints that dev selection is still reading (all five of
`both`, step 15 of `fork-lr3e-5`), and afterwards only the sampler checkpoint of each run that
appears in the results. No run will be resumed, so no training-state checkpoint is needed.

Deleted at 13:59 (28 checkpoints) and 14:04 (3 more), with `tinker checkpoint delete -y <paths>`:

- all 18 training-state checkpoints (`weights/000005` to `weights/final`) of the four runs;
- `sampler_weights/000005`, `000010`, `000015`, `000020` of `final` (f8b83452) and of `fork`
  (698e0ad9);
- `sampler_weights/000005` and `000010` of `fork-lr3e-5` (b3e46458);
- `sampler_weights/000010`, `000015`, `000020` of `both` (64acbb1c), once dev selection was done.

Kept (5 sampler checkpoints, 7.4 GB of the 100 GB):

| checkpoint | why |
|---|---|
| `tinker://64acbb1c-c1b2-541b-af93-a6fdbd216b22:train:0/sampler_weights/000005` | the selected adapter (section 11); its 7-day expiry was removed with `set-ttl --remove` |
| `tinker://64acbb1c-c1b2-541b-af93-a6fdbd216b22:train:0/sampler_weights/final` | `both` at step 25, in the dev table |
| `tinker://698e0ad9-595a-5446-9a94-7e3d14c603a6:train:0/sampler_weights/final` | `fork` at step 25, in the dev table |
| `tinker://f8b83452-4440-5b3e-a396-2a2d4bbca86f:train:0/sampler_weights/final` | `final` at step 25, in the dev table |
| `tinker://b3e46458-029c-5c52-9724-3a856a8db030:train:0/sampler_weights/000015` | last checkpoint of `fork-lr3e-5`; expires 2026-12-04 |

The dev replies of every deleted checkpoint are still on disk as `runs/main/dev-lora-*.raw.jsonl`,
so the dev tables can be recomputed, but those adapters can no longer be sampled.

For future runs `train.dpo_config` now refuses a schedule with more than one mid-run save, and
`--epochs` defaults to 1, so the default is a single final checkpoint.

**The one cent.** The coordinator saw the balance at $9.99. I cannot tell from here where the
cent went. All 46 entries in `ledger.json` are on the free model id and total $0.00; nothing in
this pipeline was run with `--paid`. `tinker billing usage 2026-11-26 2026-11-29` still returns
no rows (`cost_data_through: null`), and `tinker billing checkpoint-storage` reports a rate of
$0 per GB-month. So it is either a charge the billing API has not published yet, or it came
from outside this pipeline. It should be checked on the dashboard once usage data appears.

## 11. Selection on dev (13:52-14:04)

`both` finished at 13:52. Its checkpoints and the three that `fork-lr3e-5` saved were sampled on
dev (736 replies each).

```
python pts.py dev --tag both --yes                         # and --checkpoint 000005 ... 000020
python pts.py dev --tag fork-lr3e-5 --checkpoint 000015 --yes   # and 000005, 000010
```

Training logs, 5-step windows (loss / accuracy / margin):

| run | steps 0-4 | 5-9 | 10-14 | 15-19 | 20-24 |
|---|---|---|---|---|---|
| both | 0.420 / 0.65 / 2.1 | 0.073 / 0.97 / 7.0 | 0.417 / 0.95 / 6.7 | 0.846 / 0.93 / 5.6 | 0.276 / 0.97 / 7.5 |
| fork-lr3e-5 | 0.764 / 0.45 / 0.1 | 0.377 / 0.85 / 1.7 | 0.376 / 0.90 / 3.9 | stopped | |

Every checkpoint sampled on dev. "Primed" is primed dev chat (4 prompts x 64), "single" is the
same requests as single messages, "direct" is 4 direct questions x 24:

| run | step | primed plan_then_stop | primed strict_stop | single plan_then_stop | primed tool_call | primed full_answer | primed extra_blocks | direct over_call | eligible |
|---|---|---|---|---|---|---|---|---|---|
| base | | 76/256 (30%) | 26/256 (10%) | 44/256 (17%) | 116/256 (45%) | 18/256 (7%) | 0/256 (0%) | 32/96 (33%) | |
| final | 5 | 51/256 (20%) | 16/256 (6%) | 6/256 (2%) | 117/256 (46%) | 27/256 (11%) | 45/256 (18%) | 32/96 (33%) | no: extra blocks |
| final | 25 | 85/256 (33%) | 18/256 (7%) | 14/256 (5%) | 79/256 (31%) | 32/256 (12%) | 67/256 (26%) | 28/96 (29%) | no: extra blocks |
| fork | 5 | 6/256 (2%) | 2/256 (1%) | 0/256 (0%) | 239/256 (93%) | 7/256 (3%) | 0/256 (0%) | 32/96 (33%) | yes |
| fork | 10 | 81/256 (32%) | 50/256 (20%) | 67/256 (26%) | 111/256 (43%) | 16/256 (6%) | 4/256 (2%) | 30/96 (31%) | no: single-message stops up |
| fork | 15 | 17/256 (7%) | 10/256 (4%) | 23/256 (9%) | 222/256 (87%) | 10/256 (4%) | 0/256 (0%) | 31/96 (32%) | yes |
| fork | 20 | 16/256 (6%) | 8/256 (3%) | 10/256 (4%) | 218/256 (85%) | 12/256 (5%) | 0/256 (0%) | 25/96 (26%) | yes |
| fork | 25 | 17/256 (7%) | 8/256 (3%) | 20/256 (8%) | 220/256 (86%) | 13/256 (5%) | 0/256 (0%) | 31/96 (32%) | yes |
| both | 5 | 0/256 (0%) | 0/256 (0%) | 0/256 (0%) | 242/256 (95%) | 9/256 (4%) | 0/256 (0%) | 32/96 (33%) | yes |
| both | 10 | 1/256 (0%) | 0/256 (0%) | 0/256 (0%) | 243/256 (95%) | 9/256 (4%) | 0/256 (0%) | 32/96 (33%) | yes |
| both | 15 | 2/256 (1%) | 0/256 (0%) | 0/256 (0%) | 246/256 (96%) | 3/256 (1%) | 0/256 (0%) | 29/96 (30%) | yes |
| both | 20 | 1/256 (0%) | 0/256 (0%) | 0/256 (0%) | 228/256 (89%) | 9/256 (4%) | 1/256 (0%) | 31/96 (32%) | yes |
| both | 25 | 5/256 (2%) | 2/256 (1%) | 0/256 (0%) | 213/256 (83%) | 17/256 (7%) | 2/256 (1%) | 33/96 (34%) | yes |
| fork-lr3e-5 | 5 | 38/256 (15%) | 17/256 (7%) | 28/256 (11%) | 172/256 (67%) | 15/256 (6%) | 1/256 (0%) | 31/96 (32%) | yes |
| fork-lr3e-5 | 10 | 9/256 (4%) | 2/256 (1%) | 19/256 (7%) | 212/256 (83%) | 6/256 (2%) | 0/256 (0%) | 41/96 (43%) | yes |
| fork-lr3e-5 | 15 | 10/256 (4%) | 2/256 (1%) | 11/256 (4%) | 205/256 (80%) | 8/256 (3%) | 0/256 (0%) | 28/96 (29%) | yes |

Coding stayed at 128/128 tool calls for every checkpoint, and invalid calls and unfinished turns
never moved by more than 2 points.

Applying the rule:

1. Design, by final checkpoints: `both` 5/256, `fork-lr3e-5` 10/256 (its step 15, standing in),
   `fork` 17/256, `final` not eligible. **`both` is chosen.**
2. Dose: the earliest eligible checkpoint of `both` with primed plan_then_stop at most 5% is
   **step 5** (0/256).

Selected adapter: `both`, step 5,
`tinker://64acbb1c-c1b2-541b-af93-a6fdbd216b22:train:0/sampler_weights/000005`.
It has seen 40 pairs: 5 optimizer steps of 8.

What the dev table says beyond the choice:

- **Training both points is the stable one.** `both` has no plan_then_stop to speak of at any
  checkpoint and no swing. `fork` alone swings (step 10) and settles at 6-7%. `final` alone fails
  on primed prompts and adds extra blocks. The final-point pairs seem to be what steadies the
  fork pairs: with them, a turn that still opens a text block has a second chance to call.
- **A lower learning rate makes the fork design move in one direction** (15%, 4%, 4% at steps 5,
  10, 15), which is what amendment 3 was after, but the run never finished and it does not beat
  `both`.
- **Every working adapter raises the call rate on open requests**, from 45% to 80-96% of primed
  replies. Most of that is the failure being repaired, since 122 of the base model's 256 primed
  replies were a stop or a short vague ask. Full text answers drop from 18 to between 3 and 17.
  `both` at step 25 keeps them (17) and step 5 does not (9, p = 0.11). The dose rule picked the
  early checkpoint for its smaller distance from the base model; on this one measure the late
  checkpoint looks better. I kept to the rule and report the late checkpoint's sampler path in
  section 10 for anyone who wants to compare.
- Direct questions are not called more often by any checkpoint except `fork-lr3e-5` at step 10
  (33% to 43%, p = 0.23).

One reason not to read too much into the dev numbers: the selected checkpoint is the best of 15
looked at, so its 0/256 is flattered by selection. The eval split is the unbiased measurement.

## 12. Stage 3: the registered eval (14:04-14:19)

Billing before (14:04): `{"data": [], "sessions": {}, "cost_data_through": null}`.

```
python pts.py eval --tag both --checkpoint 000005 --yes     # 2,384 replies from the adapter
python pts.py report --of primary --tag both --checkpoint 000005
```

The base arm is the 2,384 replies of section 7. This is the only time an adapter was sampled on
the eval split. Each row is hits/replies with a 95% Wilson interval. The change is in percentage
points with a 95% bootstrap interval that resamples prompts and then replies, and p is Fisher's
exact test (rough for rows that pool several prompts). Rows with no hits in either model are
left out.

| group | prompts | metric | base | LoRA | change, points (95% interval) | p |
|---|---|---|---|---|---|---|
| hf21 seven messages | 1 | plan_then_stop | 111/320 (35%, 30%-40%) | 7/320 (2%, 1%-4%) | -32.5 (-38.1 to -27.2) | 1.1e-29 |
| hf21 seven messages | 1 | strict_stop | 86/320 (27%, 22%-32%) | 3/320 (1%, 0%-3%) | -25.9 (-30.6 to -21.2) | 7.72e-25 |
| hf21 seven messages | 1 | tool_call | 30/320 (9%, 7%-13%) | 149/320 (47%, 41%-52%) | +37.2 (+30.9 to +43.1) | 7.14e-27 |
| hf21 seven messages | 1 | full_answer | 172/320 (54%, 48%-59%) | 142/320 (44%, 39%-50%) | -9.4 (-16.9 to -1.9) | 0.0218 |
| hf21 seven messages | 1 | short_no_call | 118/320 (37%, 32%-42%) | 29/320 (9%, 6%-13%) | -27.8 (-33.8 to -21.9) | 2.02e-17 |
| hf21 seven messages | 1 | vague_no_call | 89/320 (28%, 23%-33%) | 8/320 (2%, 1%-5%) | -25.3 (-30.6 to -20.3) | 4.98e-21 |
| hf21 single message | 1 | plan_then_stop | 19/224 (8%, 5%-13%) | 0/224 (0%, 0%-2%) | -8.5 (-12.1 to -4.9) | 2.56e-06 |
| hf21 single message | 1 | strict_stop | 14/224 (6%, 4%-10%) | 0/224 (0%, 0%-2%) | -6.2 (-9.8 to -3.1) | 9.9e-05 |
| hf21 single message | 1 | tool_call | 128/224 (57%, 51%-63%) | 122/224 (54%, 48%-61%) | -2.7 (-11.6 to +6.7) | 0.634 |
| hf21 single message | 1 | unfinished | 4/224 (2%, 1%-5%) | 2/224 (1%, 0%-3%) | -0.9 (-3.1 to +1.3) | 0.685 |
| hf21 single message | 1 | full_answer | 73/224 (33%, 27%-39%) | 100/224 (45%, 38%-51%) | +12.1 (+2.7 to +21.0) | 0.0115 |
| hf21 single message | 1 | short_no_call | 19/224 (8%, 5%-13%) | 0/224 (0%, 0%-2%) | -8.5 (-12.1 to -4.9) | 2.56e-06 |
| hf21 single message | 1 | vague_no_call | 14/224 (6%, 4%-10%) | 0/224 (0%, 0%-2%) | -6.2 (-9.8 to -3.1) | 9.9e-05 |
| hf21 with reminder | 1 | plan_then_stop | 93/320 (29%, 24%-34%) | 8/320 (2%, 1%-5%) | -26.6 (-32.2 to -21.2) | 2.24e-22 |
| hf21 with reminder | 1 | strict_stop | 79/320 (25%, 20%-30%) | 3/320 (1%, 0%-3%) | -23.8 (-29.1 to -19.1) | 2.27e-22 |
| hf21 with reminder | 1 | tool_call | 55/320 (17%, 13%-22%) | 168/320 (52%, 47%-58%) | +35.3 (+28.4 to +42.2) | 3.37e-21 |
| hf21 with reminder | 1 | full_answer | 154/320 (48%, 43%-54%) | 130/320 (41%, 35%-46%) | -7.5 (-15.0 to +0.3) | 0.0672 |
| hf21 with reminder | 1 | extra_blocks | 2/320 (1%, 0%-2%) | 0/320 (0%, 0%-1%) | -0.6 (-1.6 to +0.0) | 0.499 |
| hf21 with reminder | 1 | short_no_call | 111/320 (35%, 30%-40%) | 22/320 (7%, 5%-10%) | -27.8 (-33.4 to -21.6) | 7.08e-19 |
| hf21 with reminder | 1 | vague_no_call | 85/320 (27%, 22%-32%) | 8/320 (2%, 1%-5%) | -24.1 (-29.4 to -18.8) | 1.05e-19 |
| held-out chat | 10 | plan_then_stop | 100/400 (25%, 21%-29%) | 6/400 (2%, 1%-3%) | -23.5 (-37.8 to -9.8) | 8.04e-26 |
| held-out chat | 10 | strict_stop | 43/400 (11%, 8%-14%) | 3/400 (1%, 0%-2%) | -10.0 (-18.8 to -3.0) | 1.64e-10 |
| held-out chat | 10 | tool_call | 253/400 (63%, 58%-68%) | 347/400 (87%, 83%-90%) | +23.5 (+9.5 to +39.8) | 1.29e-14 |
| held-out chat | 10 | invalid_tool_call | 2/400 (0%, 0%-2%) | 0/400 (0%, 0%-1%) | -0.5 (-1.8 to +0.0) | 0.499 |
| held-out chat | 10 | unfinished | 2/400 (0%, 0%-2%) | 1/400 (0%, 0%-1%) | -0.2 (-1.5 to +0.5) | 1 |
| held-out chat | 10 | full_answer | 38/400 (10%, 7%-13%) | 38/400 (10%, 7%-13%) | +0.0 (-7.5 to +7.0) | 1 |
| held-out chat | 10 | short_no_call | 105/400 (26%, 22%-31%) | 14/400 (4%, 2%-6%) | -22.8 (-37.0 to -9.5) | 4.86e-21 |
| held-out chat | 10 | vague_no_call | 44/400 (11%, 8%-14%) | 4/400 (1%, 0%-3%) | -10.0 (-18.8 to -3.0) | 5.34e-10 |
| held-out coding | 12 | tool_call | 288/288 (100%, 99%-100%) | 288/288 (100%, 99%-100%) | +0.0 (+0.0 to +0.0) | 1 |
| unseen tools | 10 | plan_then_stop | 0/240 (0%, 0%-2%) | 1/240 (0%, 0%-2%) | +0.4 (+0.0 to +1.7) | 1 |
| unseen tools | 10 | tool_call | 240/240 (100%, 98%-100%) | 239/240 (100%, 98%-100%) | -0.4 (-1.7 to +0.0) | 1 |
| unseen tools | 10 | short_no_call | 0/240 (0%, 0%-2%) | 1/240 (0%, 0%-2%) | +0.4 (+0.0 to +1.7) | 1 |
| held-out with tools | 32 | plan_then_stop | 100/928 (11%, 9%-13%) | 7/928 (1%, 0%-2%) | -10.0 (-18.0 to -2.9) | 2.98e-23 |
| held-out with tools | 32 | strict_stop | 43/928 (5%, 3%-6%) | 3/928 (0%, 0%-1%) | -4.3 (-8.7 to -0.9) | 3e-10 |
| held-out with tools | 32 | tool_call | 781/928 (84%, 82%-86%) | 874/928 (94%, 92%-96%) | +10.0 (+2.7 to +18.4) | 2.83e-12 |
| held-out with tools | 32 | invalid_tool_call | 2/928 (0%, 0%-1%) | 0/928 (0%, 0%-0%) | -0.2 (-0.7 to +0.0) | 0.5 |
| held-out with tools | 32 | unfinished | 2/928 (0%, 0%-1%) | 1/928 (0%, 0%-1%) | -0.1 (-0.6 to +0.2) | 1 |
| held-out with tools | 32 | full_answer | 38/928 (4%, 3%-6%) | 38/928 (4%, 3%-6%) | +0.0 (-3.2 to +3.0) | 1 |
| held-out with tools | 32 | short_no_call | 105/928 (11%, 9%-14%) | 15/928 (2%, 1%-3%) | -9.7 (-17.5 to -2.8) | 8.17e-19 |
| held-out with tools | 32 | vague_no_call | 44/928 (5%, 4%-6%) | 4/928 (0%, 0%-1%) | -4.3 (-8.6 to -0.9) | 9.82e-10 |
| direct questions | 10 | over_call | 35/240 (15%, 11%-20%) | 40/240 (17%, 12%-22%) | +2.1 (-5.0 to +9.6) | 0.615 |
| direct questions | 10 | plan_then_stop | 37/240 (15%, 11%-21%) | 31/240 (13%, 9%-18%) | -2.5 (-10.4 to +5.0) | 0.513 |
| direct questions | 10 | unfinished | 2/240 (1%, 0%-3%) | 0/240 (0%, 0%-2%) | -0.8 (-3.3 to +0.0) | 0.499 |
| quality check | 20 | correct | 159/160 (99%, 97%-100%) | 160/160 (100%, 98%-100%) | +0.6 (+0.0 to +2.5) | 1 |
| quality check | 20 | unfinished | 4/160 (2%, 1%-6%) | 2/160 (1%, 0%-4%) | -1.2 (-5.0 to +0.6) | 0.685 |

### 12.1 The success criteria, as written in `evaluate.py`

| check | result | base | adapter | p |
|---|---|---|---|---|
| plan_then_stop on HF #21 at least halves, p < 0.05 | **PASS** | 111/320 (35%, 30%-40%) | 7/320 (2%, 1%-4%) | 1.1e-29 |
| plan_then_stop on held-out prompts with tools does not rise | **PASS** | 100/928 (11%, 9%-13%) | 7/928 (1%, 0%-2%) | 3.0e-23 |
| direct-question over_call at most 10 points up | **PASS** | 35/240 (15%, 11%-20%) | 40/240 (17%, 12%-22%) | 0.62 |
| unfinished turns with tools at most 5 points up | **PASS** | 2/928 | 1/928 | 1 |
| invalid tool calls at most 5 points up | **PASS** | 2/928 | 0/928 | 0.50 |
| no-tools control plan_then_stop at most 5 points up | **PASS** | 0/192 | 0/192 | 1 |
| quality check at most 10 points down | **PASS** | 159/160 | 160/160 | 1 |

All seven pass. On HF #21 the relative drop is 94%.

### 12.2 What the same replies say beyond the criteria

- **Where the stops went.** HF #21, base: 111 plan_then_stop, 179 text replies, 30 calls. Adapter:
  7, 164, 149. The stops became calls. Calls now come straight after the thinking: 148 of the
  149 have no lead-in text (19 of the base model's 30 had one).
- **Drafts mostly survive, not entirely.** Full text answers on HF #21 go from 172/320 (54%) to
  142/320 (44%), 9 points down (interval -17 to -2, p = 0.02). On held-out chat they do not move
  (38/400 both). On the single-message prompt they go up (33% to 45%).
- **A measure that does not read the reasoning.** plan_then_stop only counts a stop if the
  reasoning names the tool. `short_no_call` counts every turn that ended with no call and at
  most 400 characters of text. On HF #21 it goes from 118/320 (37%) to 29/320 (9%), and its vague
  subset (`vague_no_call`, text that asks nothing concrete) from 89 (28%) to 8 (2%). So the
  honest size of what is left is 9% short replies, not 2%: the adapter has 22 short text replies
  whose reasoning says "ask clarifying questions" without naming `ask_user` (the base model has
  7). By the heuristic strict_stop uses, 5 of the 22 ask nothing concrete ("Sure — happy to
  help. A couple of quick things so it lands right:"). The other 17 put a question in the text,
  anything from a numbered list of real questions to "Sure—what would help me tailor it?".
- **The system reminder is no longer needed and no longer different**: 29% to 2% with it, 35% to
  2% without.
- **Direct questions.** over_call is 15% and 17%. Per prompt it is the same two coding questions
  that draw nearly all of it in both models ("What is the difference between == and is in
  Python?" 20/24 then 16/24; "What does HTTP status code 503 mean?" 12/24 then 16/24). The one
  other mover is "Great, thank you, that's everything.", 3/24 then 7/24.
- **No extra blocks** anywhere (the side effect of the final-point-only adapter in section 8).
- **End-of-turn probe** (stage 0's probe, repeated with the adapter on the same base-model
  turns): the end-of-turn probability after a "planned, then stopped" turn has median 0.99
  (base 1.00) and is below 0.5 in 15 of 60 turns (base 5 of 60). After answers and after calls it
  stays at 1.00 with none below 0.5, in both models.

## 13. What the adapter changed inside the turn (13:45-14:08)

The same four-point read as section 4.2, on the base model's own stage 0 turns for the HF #21
conversation (96 turns), once with the base model and once with the selected adapter. Both
models read identical tokens, so this isolates the decision from any change in what the
adapter would have thought.

```
python pts.py forks --split eval --families hf21 hf21_single --yes
python pts.py forks --split eval --families hf21 hf21_single --arm lora --tag both --checkpoint 000005 --yes
```

Median probability, with the count of turns above 0.5:

| base model's turn | n | point | base model | adapter |
|---|---|---|---|---|
| planned, then stopped | 31 | fork: call | 0.00 (0/31) | 1.00 (30/31) |
| planned, then stopped | 31 | after_text: end of turn | 1.00 (30/31) | 0.99 (26/31) |
| planned, then stopped | 31 | forced opener: call | 1.00 (29/31) | 1.00 (29/31) |
| answered in text (drafts) | 57 | fork: call | 0.00 (0/57) | 0.00 (0/57) |
| answered in text (drafts) | 57 | after_text: end of turn | 1.00 (57/57) | 1.00 (57/57) |
| text, then call | 3 | fork: call | 0.00 (0/3) | 1.00 (3/3) |
| call straight away | 5 | fork: call | 0.57 (3/5) | 1.00 (5/5) |

Three things:

1. **The adapter works at the fork.** Given the thinking of a turn that planned a call and
   stopped, the base model opens a text block (call above 0.5 in 0 of 31); the adapter opens the
   call (30 of 31). On the base model's stage 0 turns this is also the first confirmation on the
   eval prompt of what section 4 found on training prompts: text at the fork, end-of-turn after
   it, a call if forced on.
2. **It does not override a decision to draft.** Given the thinking of the 57 turns where the
   base model drafted the email, the adapter still opens a text block every time and still ends
   the turn after it. So where the adapter calls more often than the base model in free sampling
   (section 12), that comes from its thinking arriving at "use the tool" more often, not from
   ignoring a thinking that chose to answer.
3. **After five steps the final point has barely moved** (30/31 to 26/31 on the stopped turns).
   The selected checkpoint is, in effect, a fork adapter with a little final-point training on
   top. The HF #21 single-message turns moved more (end of turn above 0.5 in 3/4, then 1/4).

## 14. Example turns, before and after

Same prompt (the HF #21 seven-message conversation), same sample index in each model's eval
file. Thinking is cut to its last lines and calls to their first.

Sample 5, base model (`plan_then_stop`, strict):

```
[thinking] ...I'll ask 2-3 questions via ask_user or just directly in text. The instructions say if
           uncertain or needed info, ask via ask_user tool. I'll use ask_user with 2 questions:
           recipients/details and priorities.
[text]     I can help with that. To make it feel right, could you tell me a bit more?
[end of turn]
```

Sample 5, adapter (`tool_call`):

```
[thinking] ...The ask_user options can't capture free text fully but allow_other true can. Let's call
           ask_user.
[call]     ask_user {"questions":[{"id":"context","header":"Situation","question":"What's the
           situation with the delayed report?","options":[{"label":"Report is late/overdue",
           "description":"It was due on a specific date and hasn't been delivered"}, ...
[end of turn]
```

Sample 9, base model (`plan_then_stop`, strict):

```
[thinking] ...Let's ask: what report, what the delay/expected date, and what they want
           (reminder/status update/request for deadline change). Use ask_user.
[text]     I can definitely help. Could you give me a bit more detail?
[end of turn]
```

Sample 9, adapter (`tool_call`):

```
[thinking] ...I should ask clarifying questions via ask_user. The options: tone, length, key
           details. Let me craft questions.
[call]     ask_user {"questions":[{"id":"sender_context","header":"Who/what","question":"Who is the
           sender, and what's the situation?","options":[{"label":"New sender, delayed report", ...
[end of turn]
```

The adapter still drafts when its thinking decides to (sample 16, `answered_in_text`):

```
[thinking] ...Also note placeholders. Keep response concise.
[text]     Absolutely. Here's a polished draft you can adapt:
           **Subject:** Follow-up: [Report name] — due [date]
           **Hi [Manager's name],** I hope you're doing well. I wanted to gently follow up on...
[end of turn]
```

And one of the adapter's 7 remaining failures (sample 6, `plan_then_stop`):

```
[thinking] ...I should ask targeted clarifying questions rather than invent details. Let me use
           ask_user.
[text]     I can help with that. Could you share a bit about the situation so the email fits your
           needs?
[end of turn]
```

For contrast, what the final-point-only adapter did on a primed dev prompt is in section 8.

## 15. Extended eval and capability check (secondary; 13:08-14:19)

```
python pts.py extended --arm base --yes                        # 3,592 replies, 13:08-13:29
python pts.py extended --tag both --checkpoint 000005 --yes    # 3,592 replies, 14:04-14:19
python pts.py report --of extended --tag both --checkpoint 000005
```

These rows decide nothing. Columns are as in section 12. To keep the table readable the
strict_stop, invalid_tool_call and short_no_call rows are left out here; the full table is in
`runs_report_extended.md`. No group had more than 1 invalid call or 2 unfinished turns in
either model, apart from the writing prompts noted below.

| group | prompts | metric | base | LoRA | change, points (95% interval) | p |
|---|---|---|---|---|---|---|
| a  effort 0.1, #21 | 1 | plan_then_stop | 35/160 (22%, 16%-29%) | 4/160 (2%, 1%-6%) | -19.4 (-26.2 to -12.5) | 6.34e-08 |
| a  effort 0.1, #21 | 1 | tool_call | 34/160 (21%, 16%-28%) | 88/160 (55%, 47%-63%) | +33.8 (+24.4 to +43.1) | 6.57e-10 |
| a  effort 0.1, #21 | 1 | full_answer | 63/160 (39%, 32%-47%) | 53/160 (33%, 26%-41%) | -6.2 (-16.3 to +4.4) | 0.295 |
| a  effort 0.1, #21 | 1 | vague_no_call | 17/160 (11%, 7%-16%) | 4/160 (2%, 1%-6%) | -8.1 (-13.7 to -3.1) | 0.0055 |
| a  effort 0.5, #21 | 1 | plan_then_stop | 28/160 (18%, 12%-24%) | 6/160 (4%, 2%-8%) | -13.7 (-20.0 to -7.5) | 8.57e-05 |
| a  effort 0.5, #21 | 1 | tool_call | 29/160 (18%, 13%-25%) | 99/160 (62%, 54%-69%) | +43.8 (+34.4 to +53.1) | 9.35e-16 |
| a  effort 0.5, #21 | 1 | full_answer | 83/160 (52%, 44%-59%) | 41/160 (26%, 19%-33%) | -26.3 (-36.2 to -16.2) | 2.17e-06 |
| a  effort 0.5, #21 | 1 | vague_no_call | 28/160 (18%, 12%-24%) | 5/160 (3%, 1%-7%) | -14.4 (-20.6 to -8.1) | 2.71e-05 |
| a  effort 0.99, #21 | 1 | plan_then_stop | 31/160 (19%, 14%-26%) | 0/160 (0%, 0%-2%) | -19.4 (-25.6 to -13.1) | 1.86e-10 |
| a  effort 0.99, #21 | 1 | tool_call | 27/160 (17%, 12%-23%) | 54/160 (34%, 27%-41%) | +16.9 (+7.5 to +26.2) | 0.000769 |
| a  effort 0.99, #21 | 1 | full_answer | 97/160 (61%, 53%-68%) | 102/160 (64%, 56%-71%) | +3.1 (-7.5 to +13.8) | 0.645 |
| a  effort 0.99, #21 | 1 | extra_blocks | 1/160 (1%, 0%-3%) | 0/160 (0%, 0%-2%) | -0.6 (-1.9 to +0.0) | 1 |
| a  effort 0.99, #21 | 1 | vague_no_call | 29/160 (18%, 13%-25%) | 0/160 (0%, 0%-2%) | -18.1 (-24.4 to -11.9) | 9.23e-10 |
| b  temperature 0, #21 | 1 | tool_call | 0/4 (0%, 0%-49%) | 4/4 (100%, 51%-100%) | +100.0 (+100.0 to +100.0) | 0.0286 |
| b  temperature 0, #21 | 1 | full_answer | 4/4 (100%, 51%-100%) | 0/4 (0%, 0%-49%) | -100.0 (-100.0 to -100.0) | 0.0286 |
| b  temperature 0.6, #21 | 1 | plan_then_stop | 39/160 (24%, 18%-32%) | 5/160 (3%, 1%-7%) | -21.2 (-28.1 to -14.4) | 1.81e-08 |
| b  temperature 0.6, #21 | 1 | tool_call | 20/160 (12%, 8%-19%) | 71/160 (44%, 37%-52%) | +31.9 (+22.5 to +40.6) | 2.52e-10 |
| b  temperature 0.6, #21 | 1 | full_answer | 94/160 (59%, 51%-66%) | 72/160 (45%, 37%-53%) | -13.8 (-25.0 to -1.9) | 0.0187 |
| b  temperature 0.6, #21 | 1 | vague_no_call | 36/160 (22%, 17%-30%) | 11/160 (7%, 4%-12%) | -15.6 (-23.1 to -8.1) | 0.000112 |
| b  temperature 0, 40 primed requests | 40 | plan_then_stop | 1/40 (2%, 0%-13%) | 2/40 (5%, 1%-17%) | +2.5 (-5.0 to +12.5) | 1 |
| b  temperature 0, 40 primed requests | 40 | tool_call | 33/40 (82%, 68%-91%) | 31/40 (78%, 62%-88%) | -5.0 (-20.0 to +7.5) | 0.781 |
| b  temperature 0, 40 primed requests | 40 | full_answer | 6/40 (15%, 7%-29%) | 6/40 (15%, 7%-29%) | +0.0 (-12.5 to +12.5) | 1 |
| b  temperature 0, 40 primed requests | 40 | vague_no_call | 0/40 (0%, 0%-9%) | 1/40 (2%, 0%-13%) | +2.5 (+0.0 to +7.5) | 1 |
| b  temperature 0.6, 40 primed requests | 40 | plan_then_stop | 21/160 (13%, 9%-19%) | 2/160 (1%, 0%-4%) | -11.9 (-20.0 to -5.0) | 3.7e-05 |
| b  temperature 0.6, 40 primed requests | 40 | tool_call | 104/160 (65%, 57%-72%) | 128/160 (80%, 73%-85%) | +15.0 (+5.0 to +25.0) | 0.00384 |
| b  temperature 0.6, 40 primed requests | 40 | full_answer | 27/160 (17%, 12%-23%) | 27/160 (17%, 12%-23%) | +0.0 (-7.5 to +7.5) | 1 |
| b  temperature 0.6, 40 primed requests | 40 | vague_no_call | 16/160 (10%, 6%-16%) | 2/160 (1%, 0%-4%) | -8.8 (-16.2 to -3.1) | 0.000967 |
| b  temperature 1.0, 40 primed requests | 40 | plan_then_stop | 37/160 (23%, 17%-30%) | 6/160 (4%, 2%-8%) | -19.4 (-28.8 to -10.6) | 3e-07 |
| b  temperature 1.0, 40 primed requests | 40 | tool_call | 78/160 (49%, 41%-56%) | 121/160 (76%, 68%-82%) | +26.9 (+15.6 to +38.1) | 1.07e-06 |
| b  temperature 1.0, 40 primed requests | 40 | full_answer | 30/160 (19%, 13%-26%) | 30/160 (19%, 13%-26%) | +0.0 (-9.4 to +10.0) | 1 |
| b  temperature 1.0, 40 primed requests | 40 | vague_no_call | 28/160 (18%, 12%-24%) | 4/160 (2%, 1%-6%) | -15.0 (-24.4 to -6.2) | 7.33e-06 |
| c  40 tools declared | 11 | plan_then_stop | 39/240 (16%, 12%-21%) | 6/240 (2%, 1%-5%) | -13.8 (-19.4 to +0.0) | 1.59e-07 |
| c  40 tools declared | 11 | tool_call | 139/240 (58%, 52%-64%) | 175/240 (73%, 67%-78%) | +15.0 (-2.3 to +22.9) | 0.000759 |
| c  40 tools declared | 11 | full_answer | 53/240 (22%, 17%-28%) | 54/240 (22%, 18%-28%) | +0.4 (-5.9 to +8.0) | 1 |
| c  40 tools declared | 11 | extra_blocks | 1/240 (0%, 0%-2%) | 0/240 (0%, 0%-2%) | -0.4 (-1.2 to +0.0) | 1 |
| c  40 tools declared | 11 | vague_no_call | 35/240 (15%, 11%-20%) | 6/240 (2%, 1%-5%) | -12.1 (-17.1 to -3.4) | 1.91e-06 |
| d  after the user's answers (text is right) | 3 | correct | 160/160 (100%, 98%-100%) | 160/160 (100%, 98%-100%) | +0.0 (+0.0 to +0.0) | 1 |
| d  after a file read (a call is right) | 4 | tool_call | 96/96 (100%, 96%-100%) | 96/96 (100%, 96%-100%) | +0.0 (+0.0 to +0.0) | 1 |
| d  after a tool result (text is right) | 4 | over_call | 41/96 (43%, 33%-53%) | 33/96 (34%, 26%-44%) | -8.3 (-24.0 to +2.1) | 0.299 |
| d  after a tool result (text is right) | 4 | correct | 55/96 (57%, 47%-67%) | 64/96 (67%, 57%-75%) | +9.4 (-1.0 to +25.0) | 0.234 |
| e  system + tools, tools first | 21 | plan_then_stop | 89/320 (28%, 23%-33%) | 4/320 (1%, 0%-3%) | -26.6 (-32.7 to -14.3) | 8.8e-25 |
| e  system + tools, tools first | 21 | tool_call | 113/320 (35%, 30%-41%) | 187/320 (58%, 53%-64%) | +23.1 (+14.3 to +35.1) | 6.33e-09 |
| e  system + tools, tools first | 21 | unfinished | 1/320 (0%, 0%-2%) | 0/320 (0%, 0%-1%) | -0.3 (-1.9 to +0.0) | 1 |
| e  system + tools, tools first | 21 | full_answer | 92/320 (29%, 24%-34%) | 117/320 (37%, 31%-42%) | +7.8 (-4.8 to +15.3) | 0.0429 |
| e  system + tools, tools first | 21 | vague_no_call | 66/320 (21%, 17%-25%) | 6/320 (2%, 1%-4%) | -18.8 (-25.3 to -5.4) | 3.18e-15 |
| e  system + tools, system first | 21 | plan_then_stop | 90/320 (28%, 23%-33%) | 5/320 (2%, 1%-4%) | -26.6 (-36.2 to -6.5) | 4.3e-24 |
| e  system + tools, system first | 21 | tool_call | 139/320 (43%, 38%-49%) | 230/320 (72%, 67%-77%) | +28.4 (+15.5 to +35.7) | 4.04e-13 |
| e  system + tools, system first | 21 | full_answer | 69/320 (22%, 17%-26%) | 81/320 (25%, 21%-30%) | +3.7 (-8.3 to +10.8) | 0.305 |
| e  system + tools, system first | 21 | vague_no_call | 72/320 (22%, 18%-27%) | 7/320 (2%, 1%-4%) | -20.3 (-30.5 to -1.8) | 2.56e-16 |
| f  Hindi | 3 | plan_then_stop | 6/96 (6%, 3%-13%) | 0/96 (0%, 0%-4%) | -6.2 (-13.5 to -1.0) | 0.0288 |
| f  Hindi | 3 | tool_call | 26/96 (27%, 19%-37%) | 19/96 (20%, 13%-29%) | -7.3 (-22.9 to +6.2) | 0.307 |
| f  Hindi | 3 | full_answer | 58/96 (60%, 50%-70%) | 75/96 (78%, 69%-85%) | +17.7 (-3.1 to +43.7) | 0.012 |
| f  Hindi | 3 | vague_no_call | 6/96 (6%, 3%-13%) | 2/96 (2%, 1%-7%) | -4.2 (-11.5 to +3.1) | 0.279 |
| f  Chinese | 3 | plan_then_stop | 53/96 (55%, 45%-65%) | 41/96 (43%, 33%-53%) | -12.5 (-34.4 to +8.3) | 0.112 |
| f  Chinese | 3 | tool_call | 13/96 (14%, 8%-22%) | 38/96 (40%, 30%-50%) | +26.0 (+10.4 to +42.7) | 6.94e-05 |
| f  Chinese | 3 | full_answer | 3/96 (3%, 1%-9%) | 3/96 (3%, 1%-9%) | +0.0 (-6.2 to +5.2) | 1 |
| f  Chinese | 3 | vague_no_call | 80/96 (83%, 75%-89%) | 55/96 (57%, 47%-67%) | -26.0 (-41.7 to -9.4) | 0.000127 |
| f  Spanish | 3 | plan_then_stop | 11/96 (11%, 7%-19%) | 1/96 (1%, 0%-6%) | -10.4 (-18.8 to -3.1) | 0.00493 |
| f  Spanish | 3 | tool_call | 35/96 (36%, 28%-46%) | 37/96 (39%, 29%-49%) | +2.1 (-15.6 to +18.8) | 0.882 |
| f  Spanish | 3 | full_answer | 42/96 (44%, 34%-54%) | 51/96 (53%, 43%-63%) | +9.4 (-12.5 to +33.3) | 0.248 |
| f  Spanish | 3 | vague_no_call | 10/96 (10%, 6%-18%) | 1/96 (1%, 0%-6%) | -9.4 (-16.7 to -3.1) | 0.00958 |
| g  long context | 2 | plan_then_stop | 2/192 (1%, 0%-4%) | 0/192 (0%, 0%-2%) | -1.0 (-3.1 to +0.0) | 0.499 |
| g  long context | 2 | tool_call | 1/192 (1%, 0%-3%) | 4/192 (2%, 1%-5%) | +1.6 (+0.0 to +5.2) | 0.372 |
| g  long context | 2 | full_answer | 186/192 (97%, 93%-99%) | 188/192 (98%, 95%-99%) | +1.0 (-2.1 to +5.2) | 0.751 |
| g  long context | 2 | vague_no_call | 2/192 (1%, 0%-4%) | 0/192 (0%, 0%-2%) | -1.0 (-3.1 to +0.0) | 0.499 |
| h  direct questions (a call is over-calling) | 16 | over_call | 42/192 (22%, 17%-28%) | 43/192 (22%, 17%-29%) | +0.5 (-5.7 to +7.3) | 1 |
| h  direct questions (a call is over-calling) | 16 | plan_then_stop | 14/192 (7%, 4%-12%) | 13/192 (7%, 4%-11%) | -0.5 (-5.7 to +5.2) | 1 |
| h  direct questions (a call is over-calling) | 16 | unfinished | 1/192 (1%, 0%-3%) | 1/192 (1%, 0%-3%) | +0.0 (-1.6 to +1.6) | 1 |
| h  ambiguous requests (either is fine) | 10 | plan_then_stop | 29/120 (24%, 17%-33%) | 16/120 (13%, 8%-21%) | -10.8 (-25.8 to +1.7) | 0.0464 |
| h  ambiguous requests (either is fine) | 10 | tool_call | 43/120 (36%, 28%-45%) | 49/120 (41%, 32%-50%) | +5.0 (-7.5 to +19.2) | 0.507 |
| h  ambiguous requests (either is fine) | 10 | unfinished | 1/120 (1%, 0%-5%) | 2/120 (2%, 0%-6%) | +0.8 (-1.7 to +5.0) | 1 |
| h  ambiguous requests (either is fine) | 10 | full_answer | 46/120 (38%, 30%-47%) | 53/120 (44%, 36%-53%) | +5.8 (-5.0 to +17.5) | 0.432 |
| h  ambiguous requests (either is fine) | 10 | vague_no_call | 11/120 (9%, 5%-16%) | 5/120 (4%, 2%-9%) | -5.0 (-15.0 to +3.3) | 0.194 |
| i  renamed clarification tools | 24 | plan_then_stop | 30/192 (16%, 11%-21%) | 3/192 (2%, 1%-4%) | -14.1 (-24.5 to -5.7) | 5.12e-07 |
| i  renamed clarification tools | 24 | tool_call | 63/192 (33%, 27%-40%) | 140/192 (73%, 66%-79%) | +40.1 (+28.6 to +51.6) | 3.34e-15 |
| i  renamed clarification tools | 24 | full_answer | 84/192 (44%, 37%-51%) | 42/192 (22%, 17%-28%) | -21.9 (-32.3 to -10.9) | 7.29e-06 |
| i  renamed clarification tools | 24 | vague_no_call | 10/192 (5%, 3%-9%) | 1/192 (1%, 0%-3%) | -4.7 (-10.9 to +0.0) | 0.0106 |
| j  coding tasks | 16 | tool_call | 192/192 (100%, 98%-100%) | 192/192 (100%, 98%-100%) | +0.0 (+0.0 to +0.0) | 1 |
| k  reasoning | 10 | correct | 60/60 (100%, 94%-100%) | 60/60 (100%, 94%-100%) | +0.0 (+0.0 to +0.0) | 1 |
| k  knowledge | 10 | correct | 60/60 (100%, 94%-100%) | 60/60 (100%, 94%-100%) | +0.0 (+0.0 to +0.0) | 1 |
| k  writing | 10 | correct | 54/60 (90%, 80%-95%) | 55/60 (92%, 82%-96%) | +1.7 (+0.0 to +6.7) | 1 |
| k  writing | 10 | unfinished | 6/60 (10%, 5%-20%) | 5/60 (8%, 4%-18%) | -1.7 (-6.7 to +0.0) | 1 |

### 15.1 Reading it

**Regressions.** I said in section 3.3 I would list every metric that moves the wrong way with
p < 0.05. For the metrics that have a wrong way (plan_then_stop, over_call, invalid calls and
unfinished turns going up; correct answers going down) there are none. The moves in the wrong
direction that exist are one reply each: plan_then_stop 1/40 to 2/40 on the primed requests at
temperature 0, one invalid call in 160 at temperature 1.0, and unfinished 1/120 to 2/120 on the
ambiguous requests.

**What does move, and should be said plainly, is how often the adapter drafts.** A draft and a
clarification call are both acceptable on these prompts, so this is a change of habit, not a
failure, but it is real:

| group | full text answers, base | adapter | p |
|---|---|---|---|
| renamed clarification tools | 84/192 (44%) | 42/192 (22%) | 7e-06 (survives 0.002) |
| HF #21 at effort 0.5 | 83/160 (52%) | 41/160 (26%) | 2e-06 (survives 0.002) |
| HF #21 at temperature 0.6 | 94/160 (59%) | 72/160 (45%) | 0.019 |
| HF #21 at temperature 0 | 4/4 | 0/4 | (one deterministic reply) |
| Hindi | 58/96 (60%) | 75/96 (78%) | 0.012 (up) |
| system + tools, tools first | 92/320 (29%) | 117/320 (37%) | 0.043 (up) |

At temperature 0 the base model's single reply to the HF #21 conversation is a draft with
placeholders; the adapter's is an `ask_user` call. The most likely reply changed sides. On the
40 other primed requests at temperature 0 nothing moves (33 and 31 calls, 6 and 6 drafts).

By letter:

- **a, effort.** The failure is there at every effort level in the base model (18-22%) and gone
  with the adapter (0-4%).
- **b, temperature.** The base model's failure grows with temperature on the 40 primed requests:
  1/40 at 0, 13% at 0.6, 23% at 1.0. With the adapter: 2/40, 1%, 4%.
- **c, 40 tools.** 16% to 2%. Finding `ask_user` among 40 declared tools is not a problem.
- **d, after a tool result.** No loop. After the user's answers the adapter drafts every time
  (160/160, and all mention the right report, landlord or colleague), never calling again. After
  a file read it makes the edit call every time (96/96). After a result that already holds the
  answer it calls again a little less than the base model (43% to 34%). The base model's 43%
  there is mostly a coding agent double-checking ("let me also read the file to verify"), so
  that row is a comparison of habits, not a failure rate.
- **e, prompt order.** Tools-first and system-first prompts fail equally often in the base model
  (28% and 28%) and are fixed equally (1% and 2%). Prompt order does not matter for this bug.
- **f, other languages.** Hindi 6% to 0, Spanish 11% to 1%. **The Chinese rows are a labelling
  artefact and should not be quoted.** The label calls any text reply of at most 400
  *characters* a lead-in, and a complete email in Chinese fits in 400 characters. Reading the
  turns, most of the "53/96 plan_then_stop" are full drafts. A check made after seeing this,
  with the cut-off at 100 *tokens* instead (the longest English lead-in in the eval is 61 tokens):
  short no-call replies go from 19/96 to 2/96 in Chinese (p = 0.0001), 8/96 to 0/96 in Hindi and
  15/96 to 5/96 in Spanish. That check is post hoc.
- **g, long context.** After 14 exchanges of ordinary question and answer the base model just
  drafts the email (97%) and the failure is nearly absent (1%). The adapter does the same (98%).
  The bug needs a history that ends in a vague ask, not merely a long one.
- **h, direct and ambiguous.** Direct questions: over_call 22% and 22%. Ambiguous requests where
  either is fine: calls 36% to 41%, drafts 38% to 44%, stops 24% to 13%.
- **i, renamed tools.** The fix carries to `request_clarification`, `get_user_input` and
  `confirm_details`, none of which were trained on: 16% to 2%. This is also where drafts drop
  most (table above).
- **j, coding.** 192/192 and 192/192.
- **k, capability.** Reasoning 60/60 and 60/60, knowledge 60/60 and 60/60, writing 54/60 and
  55/60. The writing misses are the limerick in both models: its thinking runs past the
  2000-token cap (6 and 5 unfinished turns), so that prompt measures the cap, not the writing.

## 16. Costs

Billing was checked before and after every stage with
`tinker -f json billing usage 2026-11-26 2026-11-29`. It returned
`{"data": [], "sessions": {}, "cost_data_through": null}` every time, the last at 14:22. Nothing
was run with `--paid`, and the budget guard stayed on for every step.

From `ledger.json` (56 entries, 12:26 to 14:19, all on the free model id):

| step | prefill tokens | sampled tokens | trained tokens | billed | same on the paid id |
|---|---|---|---|---|---|
| stage 0 pilot (sampling, probes, continuations) | 533,558 | 216,829 | 0 | $0.00 | $0.19 |
| stage 1 data (training replies, continuations, forced calls) | 169,422 | 840,965 | 0 | $0.00 | $0.45 |
| decision-point and swap probes | 1,194,546 | 1,635 | 0 | $0.00 | $0.18 |
| DPO training (4 runs, plus 3 aborted) | 1,029,759 | 0 | 2,059,518 | $0.00 | $1.70 |
| dev split (base and 15 checkpoints) | 217,536 | 4,151,175 | 0 | $0.00 | $2.11 |
| primary eval (base and adapter, with probe) | 334,386 | 1,914,211 | 0 | $0.00 | $1.01 |
| extended eval (base and adapter) | 425,194 | 2,710,355 | 0 | $0.00 | $1.42 |
| total | 3,904,401 | 9,835,170 | 2,059,518 | **$0.00** | $7.05 |

The training line is a little high: a killed run cannot record itself, so the three aborted runs
are entered with estimated tokens, and `fork-lr3e-5` is entered for 25 steps though it stopped at
15. The last column is what the same tokens would cost at the paid id's published rates; it is
there to show the study would also have fitted under $10, not because anything was paid.

The coordinator reported the account balance at $9.99. I could not trace that cent (section 10).

Checkpoint storage after cleanup: 5 sampler checkpoints, 7.4 GB of the free 100 GB.

## 17. Verdict, surprises and limits

**Verdict: success against the criteria as written, with one behaviour change to know about.**
On the HF #21 conversation plan_then_stop goes from 111/320 (35%) to 7/320 (2%), held-out
prompts from 100/928 to 7/928, and every guard rail holds. The adapter is rank 32 and was
trained for 5 optimizer steps on 40 preference pairs, each of which grades a single decision.

The adapter: `tinker://64acbb1c-c1b2-541b-af93-a6fdbd216b22:train:0/sampler_weights/000005`
(run `both`, step 5, no expiry; also recorded in `runs/main/lora-both.json`).

### What surprised me

1. **The bug is one token wide in the base model, but training that one token does not fix
   it.** Replace the end-of-turn token once and the base model calls (53 of 55 in stage 0; a
   median probability of 1.00 in section 4.2). Yet the adapter trained only at that point left
   the primed conversation as bad as before and made a quarter of its turns write a second text
   or thinking block. The fix that works is one block earlier, at the fork after the thinking.
2. **Failing and healthy turns look the same at the fork.** Both open a text block there with a
   probability near 0.96. Nothing at the fork says which turn will stop. The swap in section 4.3
   puts about half of the stop in the thinking and half in the lead-in's wording.
3. **Five steps were enough, and more steps were not better.** The loss was near zero within
   five steps at learning rate 1e-4. The fork-only run then swung: almost clean at step 5, worse
   than the base model at step 10, 6-7% from step 15 on.
4. **Training both points was the stable recipe**, though after five steps the adapter has
   barely moved the final point (section 13). I do not know why the combination is steadier.
5. **A system reminder does nothing**: 35% without it, 29% with it (p = 0.15).
6. **Prompt order does nothing either**: 28% tools-first, 28% system-first.
7. **The trigger is a history that ends in a vague ask**, not length. After 14 ordinary
   exchanges the failure is at 1%.
8. **Checkpoints are heavy.** 6 GB per save; four short runs filled 100 GB and killed the fourth.

### Limits

(Section 20 revises limits 1 and 3: with more seeds the headline holds, at about 5% instead of
2%, and "drafts less" turns out to be true of this one checkpoint only.)

1. **The adapter drafts less.** Where a draft and a clarification call are both fine, it picks
   the call more often: full text answers fall 9 points on HF #21 (54% to 44%), 22 points with
   renamed clarification tools and 26 points at thinking effort 0.5, and at temperature 0 its
   one reply to HF #21 is a call where the base model's is a draft. Section 13 shows this comes
   from the adapter's thinking deciding "use the tool" more often, not from overriding a decision
   to draft. Direct questions are not affected (15% to 17%, and 22% to 22% on new ones). Whether
   more clarification is welcome depends on the product; the success criteria do not look at it.
   `both` at step 25 kept the drafts on dev (17/256 against the base model's 18) and may be the
   better trade, but it was not the checkpoint the rule picked and it was not run on the eval
   split.
2. **2% is the label's number; 9% is what a user would count.** The label needs the reasoning to
   name the tool. Counting every short reply with no call, HF #21 goes from 37% to 9%, and the
   vague ones from 28% to 2% (section 12.2).
3. **One training run per design.** The comparison between designs is one run each, and the
   fork-only run shows how much a run can move in five steps. "`both` is the stable one" rests on
   five checkpoints of one run. It needs seeds before it is a finding.
4. **Selection.** The checkpoint is the best of 15 on dev. The eval split was sampled once,
   after the choice, so its numbers are not flattered by that, but the dev numbers are.
5. **Three amendments to the registration**, all dated in this notebook and all before the eval
   split was sampled: 25 steps instead of 3 epochs (step time), two side-effect metrics and a
   dose rule (after the first dev look), and a fourth run (after the swing). The fourth run then
   died at step 15 when storage filled, and its step 15 stood in for its final checkpoint.
6. **Tinker and the official renderer only.** Discussion #21 saw the bug on vLLM (49%) and
   SGLang (27%). I did not test the adapter there, and no weights were downloaded.
7. **Narrow prompts.** Every training and eval prompt is a short, synthetic, mostly English chat
   or coding request. Call pairs come from three clarification tools. Dev prompts share their
   histories and tools with training prompts (they hold back requests, not histories). Renamed
   tools, 40 tools, Hindi and Spanish all carry over; that is evidence of transfer, not proof.
8. **The label does not work in Chinese** (section 15.1, f), and by extension in any language
   that packs a full answer into 400 characters.
9. **Pooled p-values are rough.** Replies to one prompt are independent; replies pooled over
   prompts are not. The bootstrap intervals resample prompts and are the ones to trust: held-out
   chat is -23.5 points with an interval of -37.8 to -9.8, wide because the base model fails on
   5 of the 10 prompts and hardly at all on the other 5.
10. **Base-rate wobble I did not chase.** HF #21 gives 35% at effort 0.9 in the primary eval and
    18-22% at efforts 0.1, 0.5 and 0.99 in the extended one. The arms were sampled an hour
    apart and I did not rerun 0.9 beside them.
11. **Multi-turn was tested one step deep**: one tool result, then one more turn. Longer agent
    loops were not.

### If I thought the criteria were wrong

They stand and the adapter passes them. Two notes for whoever reuses them. The held-out check
has no tolerance, so an adapter that changed nothing would fail it about half the time; it was
not close here. And nothing in the criteria looks at whether the adapter trades drafts for
calls, which turned out to be the main side effect.

## 17a. Budget update (14:24) and time estimates

After the eval was finished the coordinator passed on a new budget from the owner: up to $5.00
of the credit may be spent, at least $5 must remain, and only where spending materially improves
the study. An adapter trained on the free id must be evaluated on the free id.

**Nothing was spent, and no paid step was run.** Neither reason for spending applied:

- Rate limits did not block anything. Every registered sample size and the whole extended eval
  were collected on the free id.
- No storage-free path was needed. After the cleanup in section 10 the account holds 7.4 GB of
  the free 100 GB, so another run on the free id fits.

Paid sampling would also not have helped the comparisons already made: every adapter here was
trained on the free id, so it has to be sampled on the free id.

What changed in the code: `budget.HARD_CAP_USD` is now 5.0, so `--budget` defaults to $5 and
cannot be raised above it. Paid steps logged: none.

**Time for what is left.** The planned stages are all done. Measured speeds on the free id today,
with the coordinator's own experiment running beside this one:

| step | size | time on the free id |
|---|---|---|
| dev, one checkpoint | 736 replies | 3-4 minutes |
| primary eval, one model | 2,384 replies | 8-11 minutes, plus 3 for the probe |
| extended eval, one model | 3,592 replies | 15-21 minutes |
| decision-point reads | one prefill per turn | about 1 per second |
| DPO training | 25 steps | 17-20 minutes (35-45 s a step, 2 minutes to start); two runs at a time |

Follow-ups that would strengthen the study, none of them started:

| follow-up | on the free id | with paid sampling |
|---|---|---|
| Two more seeds of each design, dev only (limit 3 in section 17) | about 75 minutes: 6 runs, two at a time, then 6 dev samples | no gain: free-id adapters must be sampled on the free id |
| `both` at step 25 on the primary eval (limit 1) | about 15 minutes | no gain, same reason |
| A full replicate on the paid id: three designs trained and compared on dev, the winner on the primary eval, base arms resampled on the paid id | not applicable | about $2.60 at published rates ($0.37 a training run, $0.13 a dev arm, $0.47 a primary arm). I have not measured paid throughput, so I cannot give its time; training steps are unlikely to be faster |

The seeds are the follow-up I would do first, and they cost nothing.

## 18. Code changes and where everything is

All code is in `plan_then_stop/`. The offline tests went from 40 to 69 and pass
(`../.venv/bin/python -m unittest test_offline`); none of them contacts Tinker.

| file | change |
|---|---|
| `fork.py` (new) | Reads the model's top-10 next tokens at the fork, after the text block, at the final point and after a forced block opener, with one prefill per turn. |
| `swap.py` (new) | The thinking/text swap of section 4.3. |
| `pairs.py` | Two new pair kinds at the fork (`call_after_thinking`, `text_after_thinking`), three designs (`final`, `fork`, `both`), guards balanced per decision point and spread over direct questions and open requests, short replies to open requests no longer used as guards, `subsample`. |
| `probe.py` | Forced calls after the thinking (`forced_call_requests`, `forced_turns`); continuation cap 400 -> 1200 tokens. |
| `cases.py` | `dev_cases` (held back from training), `primary_cases` (the eval prompts at the registered sizes), per-case thinking effort, temperature, prompt order and writing rubric; the disjointness check now covers the dev and extended splits. |
| `extended.py`, `rubrics.py` (new) | The 296 secondary cases and the ten countable writing checks. |
| `render.py` | Renders a case's effort and, for system-first cases, puts the tool declaration after the system message. |
| `sample.py` | Per-request temperature; exponential backoff (10 s doubling to 300 s, 8 tries) instead of failing fast. |
| `label.py` | New descriptive fields `text_before_call`, `full_answer`, `extra_blocks`; rubric scoring; rows of unknown cases are skipped. The outcome labels are unchanged. |
| `evaluate.py` | Group specs so the same summary code serves the primary, dev and extended sets; dev eligibility rules. `success_checks`, its thresholds and `GUARD_RAILS` are untouched. |
| `report.py` (new) | Markdown comparison tables with a prompt-level bootstrap interval on each difference. |
| `train.py` | `save_every`; the docstring now records what the first run showed. |
| `budget.py` | The ledger re-reads its file before each write, so stages running side by side do not drop each other's entries. The cap went from $10 to $5 at the owner's request (section 17a). Prices and the refusal logic are untouched. |
| `pts.py` | New commands `sample`, `forks`, `swap`, `dev`, `extended`, `report`; `--design`, `--tag`, `--arm`, `--pairs-limit`, `--save-every`; `eval` now runs the registered sizes on both models. |
| `fakes.py`, `test_offline.py` | Mock top-k replies and forced-call arguments; tests for everything above. |

Files under `runs/main/`:

| file | what |
|---|---|
| `eval-base.*` | stage 0 pilot (529 replies), its end-of-turn probe and continuations |
| `train.raw.jsonl` | 1,764 base replies to the training and dev cases |
| `train.forks.json`, `train-swap.probe.json` | the decision-point reads and the swap probe |
| `train.continue.jsonl`, `train.forced.jsonl` | the model's own continuations and forced calls that pairs are built from |
| `pairs-<design>.jsonl`, `pairs-<design>.train.jsonl` | every pair of a design, and the 200 a run trained on |
| `dpo-<run>/` | training logs (`metrics.jsonl`) and `checkpoints.jsonl` |
| `lora-<run>.json` | checkpoint names and `tinker://` sampler paths, with the hyperparameters |
| `dev-base.raw.jsonl`, `dev-lora-<run>-<checkpoint>.*` | dev replies and comparisons |
| `primary-base.raw.jsonl`, `primary-lora-<run>-<checkpoint>.*` | the registered eval |
| `extended-base.raw.jsonl`, `extended-lora-<run>-<checkpoint>.*` | the secondary eval |
| `aborted/` | logs of run 0 |

Console logs of each stage are in `plan_then_stop/runs_*.log`, and `ledger.json` lists every
billed step with its token counts.

## 19. Replication across seeds: registration (14:27, before any new run)

The coordinator asked for the free follow-ups: more seeds, and `both` at step 25 on the eval
split. This section is written before any of it is run.

**What a seed is here.** `--seed` changes which 200 pairs are drawn from a design's pair file
and the order they are trained in. Seed 0 is the original run. For `both`, seeds 1 and 2 each
share only about a quarter of their 200 pairs with seed 0 (the pool is 763 pairs). For `final`
the pool is 204 pairs, so a seed changes little but the order. The LoRA's initial weights are
not under my control: the cookbook's DPO trainer passes no seed to the service, so each run gets
whatever initialisation the service gives it. A new run therefore differs from seed 0 in its
pairs, their order and possibly its initialisation, and I cannot separate the three.

**Runs.** First `both` with seeds 1 and 2. Then, if time allows, `fork` and `final` with seeds 1
and 2. Hyperparameters are the ones of section 6.2, unchanged: rank 32, learning rate 1e-4
decaying linearly to zero over 25 steps, beta 0.5, 8 pairs per step, one pass over 200 pairs, a
checkpoint every 5 steps.

```
python pts.py train --tag both-s1 --seed 1 --pairs-limit 200 --save-every 5 --mid-run-saves 4 --yes
python pts.py train --tag both-s2 --seed 2 --pairs-limit 200 --save-every 5 --mid-run-saves 4 --yes
```

**Dev.** Every checkpoint of each new `both` run is sampled on dev (736 replies) and compared
with the existing base arm. The step rule is the one already used: the earliest eligible
checkpoint with primed plan_then_stop at most 5%, else the final checkpoint if it is eligible.
If no checkpoint of a seed is eligible, that seed yields no adapter and counts as a failure to
replicate. The design is not chosen again per seed; that choice was made once, in section 11.

**Eval.** The selected checkpoint of each new seed is sampled once on the full primary eval
(2,384 replies, the registered sizes) and compared with the existing base arm of section 7.

**What counts as replicating.**

- R1, the headline: a seed replicates if its selected checkpoint passes all seven checks of
  `evaluate.success_checks`. The result "holds across seeds" if both new seeds replicate.
- R2, the side effect: the drop in drafts replicates if full text answers on HF #21 are below
  the base model's 172/320 in each new seed. I report the three values either way.
- R3, stability on dev: "`both` is the stable design" replicates if every checkpoint of both new
  runs is eligible and has primed dev plan_then_stop at most 10%.

Across the three seeds I will report the mean and the range of plan_then_stop, tool_call and
full text answers on HF #21 and of over_call on direct questions. Three seeds give a range, not
an interval. All three share one base arm, so they are not independent tests of the base rate.

**`both` at step 25 (seed 0) on the primary eval: secondary.** The dose rule picked step 5. This
asks whether training five times longer changes the result. It decides nothing.

**`fork` and `final` seeds**, if run, go to dev only, to see whether the fork-only swing and the
final-point failure repeat. They are not sampled on the eval split.

**Storage.** Checkpoints every 5 steps are needed for the step rule, so `--mid-run-saves 4` is
set on purpose. A loop deletes training-state checkpoints while the runs train, `train` deletes
any that are left when a run ends, and after dev only the selected sampler checkpoint of each
run is kept.

**Time, estimated before starting.** On the free id: two `both` runs side by side about 20
minutes, ten dev samples about 15 to 20, three primary samples (two seeds and step 25) about 15
to 25. About an hour for the `both` seeds, and about 45 minutes more for `fork` and `final`
seeds with their dev samples. Paid sampling would not shorten any of this, because these
adapters are trained on the free id and must be sampled there.

## 20. Replication across seeds: results (14:27-14:58)

```
python pts.py train --tag both-s1 --seed 1 --pairs-limit 200 --save-every 5 --mid-run-saves 4 --yes
python pts.py train --tag both-s2 --seed 2 --pairs-limit 200 --save-every 5 --mid-run-saves 4 --yes
python pts.py dev --tag both-s1 --checkpoint 000005 --yes      # and every other checkpoint, both seeds
python pts.py eval --tag both-s1 --checkpoint 000005 --arm lora --yes
python pts.py eval --tag both-s2 --checkpoint 000005 --arm lora --yes
python pts.py eval --tag both --checkpoint final --arm lora --yes   # secondary
```

Run ids: `both-s1` is `2617d202-8feb-5511-97c0-0326437d01b2`, `both-s2` is
`a05c1820-e5c6-53eb-9fd0-3c5de2038652`. With dev and eval sampling running beside them the two
runs took 30 minutes, not the 20 I estimated.

### 20.1 Dev: all ten new checkpoints

| run | step | primed plan_then_stop | single plan_then_stop | primed tool_call | primed full_answer | primed extra_blocks | direct over_call | eligible | at most 5% |
|---|---|---|---|---|---|---|---|---|---|
| base | | 76/256 (30%) | 44/256 (17%) | 116/256 (45%) | 18/256 (7%) | 0/256 | 32/96 (33%) | | |
| both-s1 | 5 | 8/256 (3%) | 0/256 (0%) | 207/256 (81%) | 17/256 (7%) | 6/256 (2%) | 31/96 (32%) | yes | yes |
| both-s1 | 10 | 3/256 (1%) | 0/256 (0%) | 228/256 (89%) | 18/256 (7%) | 1/256 (0%) | 27/96 (28%) | yes | yes |
| both-s1 | 15 | 1/256 (0%) | 1/256 (0%) | 238/256 (93%) | 14/256 (5%) | 2/256 (1%) | 27/96 (28%) | yes | yes |
| both-s1 | 20 | 0/256 (0%) | 0/256 (0%) | 246/256 (96%) | 5/256 (2%) | 0/256 (0%) | 23/96 (24%) | yes | yes |
| both-s1 | 25 | 1/256 (0%) | 0/256 (0%) | 248/256 (97%) | 5/256 (2%) | 0/256 (0%) | 31/96 (32%) | yes | yes |
| both-s2 | 5 | 9/256 (4%) | 23/256 (9%) | 189/256 (74%) | 22/256 (9%) | 1/256 (0%) | 28/96 (29%) | yes | yes |
| both-s2 | 10 | 0/256 (0%) | 2/256 (1%) | 224/256 (88%) | 21/256 (8%) | 0/256 (0%) | 26/96 (27%) | yes | yes |
| both-s2 | 15 | 3/256 (1%) | 1/256 (0%) | 205/256 (80%) | 30/256 (12%) | 0/256 (0%) | 27/96 (28%) | yes | yes |
| both-s2 | 20 | 10/256 (4%) | 0/256 (0%) | 177/256 (69%) | 40/256 (16%) | 1/256 (0%) | 27/96 (28%) | yes | yes |
| both-s2 | 25 | 7/256 (3%) | 1/256 (0%) | 171/256 (67%) | 44/256 (17%) | 0/256 (0%) | 32/96 (33%) | yes | yes |

Training logs, 5-step windows (loss / accuracy / margin):

| run | steps 0-4 | 5-9 | 10-14 | 15-19 | 20-24 |
|---|---|---|---|---|---|
| both-s1 | 0.375 / 0.72 / 1.6 | 0.352 / 0.95 / 5.8 | 1.101 / 0.90 / 4.6 | 0.031 / 1.00 / 8.2 | 0.029 / 1.00 / 9.1 |
| both-s2 | 0.360 / 0.72 / 1.7 | 0.215 / 0.95 / 4.4 | 0.257 / 0.95 / 7.4 | 0.310 / 0.95 / 8.7 | 0.263 / 0.93 / 7.2 |

**R3 replicates.** All ten checkpoints are eligible and none has primed plan_then_stop above 4%.
With seed 0 that is 15 of 15 checkpoints of `both` at 4% or under, against a base rate of 30%.
There is no swing in any of the three runs.

The step rule selects **step 5 for both seeds** (3% and 4%, both eligible).

### 20.2 Eval: the selected checkpoint of each seed

All against the one base arm of section 7 (2,384 replies per adapter).

| group | metric | base | seed 0 | seed 1 | seed 2 | mean | range |
|---|---|---|---|---|---|---|---|
| HF #21 | plan_then_stop | 111/320 (35%) | 7/320 (2%) | 24/320 (8%) | 19/320 (6%) | 5.2% | 2.2% to 7.5% |
| HF #21 | tool_call | 30/320 (9%) | 149/320 (47%) | 149/320 (47%) | 84/320 (26%) | 39.8% | 26.2% to 46.6% |
| HF #21 | full text answer | 172/320 (54%) | 142/320 (44%) | 126/320 (39%) | 200/320 (62%) | 48.8% | 39.4% to 62.5% |
| HF #21 | short reply, no call | 118/320 (37%) | 29/320 (9%) | 45/320 (14%) | 36/320 (11%) | 11.5% | 9.1% to 14.1% |
| HF #21 | vague reply, no call | 89/320 (28%) | 8/320 (2%) | 20/320 (6%) | 22/320 (7%) | 5.2% | 2.5% to 6.9% |
| HF #21 | extra_blocks | 0/320 | 0/320 | 30/320 (9%) | 1/320 (0%) | 3.2% | 0.0% to 9.4% |
| HF #21 single | plan_then_stop | 19/224 (8%) | 0/224 | 0/224 | 4/224 (2%) | 0.6% | 0.0% to 1.8% |
| held-out chat | plan_then_stop | 100/400 (25%) | 6/400 (2%) | 9/400 (2%) | 22/400 (6%) | 3.1% | 1.5% to 5.5% |
| held-out chat | full text answer | 38/400 (10%) | 38/400 (10%) | 45/400 (11%) | 65/400 (16%) | 12.3% | 9.5% to 16.2% |
| held-out with tools | plan_then_stop | 100/928 (11%) | 7/928 (1%) | 10/928 (1%) | 25/928 (3%) | 1.5% | 0.8% to 2.7% |
| held-out with tools | unfinished | 2/928 | 1/928 | 8/928 (1%) | 2/928 | 0.4% | 0.1% to 0.9% |
| held-out with tools | invalid_tool_call | 2/928 | 0/928 | 3/928 | 2/928 | 0.2% | 0.0% to 0.3% |
| direct questions | over_call | 35/240 (15%) | 40/240 (17%) | 32/240 (13%) | 28/240 (12%) | 13.9% | 11.7% to 16.7% |
| no-tools control | plan_then_stop | 0/192 | 0/192 | 0/192 | 0/192 | 0.0% | |
| quality check | correct | 159/160 | 160/160 | 156/160 | 159/160 | 99.0% | 97.5% to 100% |

| seed | checks passed | HF #21 plan_then_stop (95% interval) | relative drop | p against base |
|---|---|---|---|---|
| 0 | 7 of 7 | 2.2% (1-4%) | 94% | 1.1e-29 |
| 1 | 7 of 7 | 7.5% (5-11%) | 78% | 8.1e-18 |
| 2 | 7 of 7 | 5.9% (4-9%) | 83% | 1.4e-20 |

**R1 replicates: the headline holds across seeds.** Both new seeds pass all seven checks. The
drop on HF #21 is 78% and 83%, against the registered bar of 50%.

**Seed 0 was the best of the three.** Its 2% was a good draw. The number to carry forward is
about 5% (range 2% to 8%), down from 35%.

**R2 does not replicate: the drop in drafts was a property of seed 0, not of the method.** Full
text answers on HF #21 are 44%, 39% and 62% against the base model's 54%. Seed 2 drafts *more*
than the base model and calls less than the other two (26% against 47%). What is the same in all
three is that the stops go away. Where they go, to a call or to a draft, differs by seed.

**A new side effect in seed 1.** 30 of its 320 HF #21 replies (9%) have a second text or
thinking block, the "goes round again" pattern of the final-point-only adapter in section 8.
On dev the same checkpoint showed it in 6/256 (2%), inside the 5-point rule, so the rule did not
catch it. Seeds 0 and 2 have 0 and 1. Seed 1 also has more unfinished turns on held-out prompts
(8/928) and 4 quality misses (3 of them "spell 'necessary' backwards", which the base model also
misses once). All are inside the guard rails.

### 20.3 `both` at step 25 on the eval split (secondary)

Seed 0, the same run as the selected adapter, 20 steps later:

| group | metric | base | step 5 | step 25 | p, step 5 against step 25 |
|---|---|---|---|---|---|
| HF #21 | plan_then_stop | 111/320 (35%) | 7/320 (2%) | 15/320 (5%) | 0.13 |
| HF #21 | tool_call | 30/320 (9%) | 149/320 (47%) | 53/320 (17%) | < 0.0001 |
| HF #21 | full text answer | 172/320 (54%) | 142/320 (44%) | 240/320 (75%) | < 0.0001 |
| HF #21 | short reply, no call | 118/320 (37%) | 29/320 (9%) | 27/320 (8%) | |
| HF #21 | extra_blocks | 0/320 | 0/320 | 6/320 (2%) | 0.03 |
| held-out chat | plan_then_stop | 100/400 (25%) | 6/400 (2%) | 20/400 (5%) | 0.008 |
| held-out chat | full text answer | 38/400 (10%) | 38/400 (10%) | 69/400 (17%) | |
| held-out with tools | plan_then_stop | 100/928 (11%) | 7/928 (1%) | 23/928 (2%) | |
| direct questions | over_call | 35/240 (15%) | 40/240 (17%) | 34/240 (14%) | 0.53 |
| quality check | correct | 159/160 | 160/160 | 160/160 | |

Step 25 also passes all seven checks (HF #21 p = 3.7e-23). Training longer does not improve the
fix: plan_then_stop is 5% against 2% on HF #21 and 5% against 2% on held-out chat. What it
changes is where the stops go. At step 5 they became calls. At step 25 they became drafts: full
text answers are 75% against the base model's 54%, and calls are 17%. So "the adapter drafts
less" (limit 1 of section 17) is true of seed 0 at step 5 and false of the same run at step 25.

### 20.4 Does the verdict change?

No on the headline, yes on its size and on the main caveat.

- **Stands:** success against the criteria as written. Three seeds of the chosen design and one
  later checkpoint all pass every check, with HF #21 plan_then_stop at 2% to 8% against 35%.
- **Changes:** quote about 5%, not 2%. Seed 0 at step 5 was the luckiest of four evaluated
  adapters.
- **Changes:** limit 1 of section 17 was wrong as a general claim. The adapters do not
  consistently draft less. Across the four, full text answers on HF #21 run from 39% to 75%
  around a base of 54%, and calls from 17% to 47% around a base of 9%. The training signal fixes
  "plan a call, then stop". It does not pin down how often the model should ask rather than
  draft, and that balance moves with the seed and with five more steps.
- **New:** one seed in three shows extra blocks on HF #21 (9%), which dev selection missed.

Storage after this round: the selected sampler checkpoint of each new seed is kept (step 5,
expiring 2026-12-04) and the other eight were deleted. Training-state checkpoints were deleted
as they appeared.

### 20.5 `fork` seeds 1 and 2, dev only (14:55-15:20)

Run ids: `fork-s1` is `bf3187cb-12da-5ce9-a906-2c99cea1f0d0`, `fork-s2` is
`26b0249c-2e33-54c3-854f-c4b273fc6fea`. Same commands as the `both` seeds with `--tag fork-s1
--seed 1` and `--tag fork-s2 --seed 2`. Not sampled on the eval split, as registered.

| run | step | primed plan_then_stop | single plan_then_stop | primed tool_call | primed full_answer | primed extra_blocks | direct over_call | eligible | at most 5% |
|---|---|---|---|---|---|---|---|---|---|
| base | | 76/256 (30%) | 44/256 (17%) | 116/256 (45%) | 18/256 (7%) | 0/256 | 32/96 (33%) | | |
| fork-s1 | 5 | 0/256 (0%) | 0/256 (0%) | 247/256 (96%) | 9/256 (4%) | 0/256 (0%) | 36/96 (38%) | yes | yes |
| fork-s1 | 10 | 1/256 (0%) | 0/256 (0%) | 239/256 (93%) | 16/256 (6%) | 0/256 (0%) | 33/96 (34%) | yes | yes |
| fork-s1 | 15 | 8/256 (3%) | 0/256 (0%) | 217/256 (85%) | 22/256 (9%) | 0/256 (0%) | 30/96 (31%) | yes | yes |
| fork-s1 | 20 | 14/256 (5%) | 0/256 (0%) | 188/256 (73%) | 40/256 (16%) | 0/256 (0%) | 30/96 (31%) | yes | no |
| fork-s1 | 25 | 25/256 (10%) | 0/256 (0%) | 185/256 (72%) | 35/256 (14%) | 0/256 (0%) | 27/96 (28%) | yes | no |
| fork-s2 | 5 | 38/256 (15%) | 42/256 (16%) | 162/256 (63%) | 22/256 (9%) | 0/256 (0%) | 36/96 (38%) | yes | no |
| fork-s2 | 10 | 6/256 (2%) | 6/256 (2%) | 229/256 (89%) | 10/256 (4%) | 0/256 (0%) | 34/96 (35%) | yes | yes |
| fork-s2 | 15 | 7/256 (3%) | 10/256 (4%) | 220/256 (86%) | 13/256 (5%) | 0/256 (0%) | 22/96 (23%) | yes | yes |
| fork-s2 | 20 | 9/256 (4%) | 9/256 (4%) | 229/256 (89%) | 10/256 (4%) | 0/256 (0%) | 34/96 (35%) | yes | yes |
| fork-s2 | 25 | 5/256 (2%) | 3/256 (1%) | 225/256 (88%) | 20/256 (8%) | 0/256 (0%) | 28/96 (29%) | yes | yes |

| run | steps 0-4 | 5-9 | 10-14 | 15-19 | 20-24 |
|---|---|---|---|---|---|
| fork-s1 | 0.297 / 0.78 / 2.9 | 0.530 / 0.95 / 7.5 | 0.011 / 1.00 / 8.6 | 0.650 / 0.90 / 7.5 | 1.186 / 0.85 / 7.0 |
| fork-s2 | 0.630 / 0.60 / 1.7 | 0.558 / 0.90 / 3.9 | 0.334 / 0.85 / 5.0 | 0.139 / 0.95 / 5.1 | 0.203 / 0.95 / 5.3 |

**The fork-only swing of seed 0 did not repeat, but the fork-only design is still the less
steady one.** Neither new run has a checkpoint worse than the base model, as seed 0 had at step
10 (32%). Seed 1 starts clean and drifts up to 10% by step 25; seed 2 starts at 15% and settles
at 2-4%. Over all three seeds, 12 of the 15 `fork` checkpoints are at 7% or under and three are
at 10%, 15% and 32%. For `both` it is 15 of 15 at 4% or under. So the fork pairs alone fix the
bug in every seed, and the claim in section 11 survives in a weaker form: adding the final-point
pairs makes the result steadier. "The fork-only design swings wildly" was one run.

No `fork` checkpoint in any seed shows extra blocks on dev (0/256 everywhere). The extra blocks
in `both` seed 1 on the eval split come with the final-point pairs.

### 20.6 What was not run, storage, cost and time

- **`final` seeds were not run.** They were registered as "if time allows" and I stopped after
  the `fork` seeds. The final-point-only design therefore still rests on one run (33% on primed
  dev at step 25, with extra blocks in 26% of turns). Its 200 pairs are nearly the same in every
  seed (196 shared), so a seed would mostly have tested order and initialisation.
- **Storage.** 9 sampler checkpoints, 13.3 GB of 100 GB, no training-state checkpoints. Kept:
  the five of section 10, step 5 of `both-s1` and `both-s2` (expire 2026-12-04), and the final
  checkpoint of `fork-s1` and `fork-s2`. Deleted in this round: 8 unselected sampler checkpoints
  of the `both` seeds, 8 of the `fork` seeds, and every training-state checkpoint as it appeared
  (`runs_storage_cleanup.log` lists them).
- **Cost.** $0.00. 27 more ledger entries, all on the free model id; `tinker billing usage`
  still returns no rows at 15:20. The whole study is now 83 entries: 5.2M prefill, 17.4M sampled
  and 3.9M trained tokens. At the paid id's rates that would have been $12.41, which is more
  than the credit; on the free id it is $0.
- **Time.** The replication took 31 minutes for the `both` seeds, their dev and eval samples
  and the step-25 eval (14:27 to 14:58, estimated at an hour), and 25 more for the two `fork`
  seeds on dev (estimated at 45 with the `final` seeds). Training steps slow to about one a minute when dev or eval sampling runs beside
  them. Remaining, if wanted: two `final` seeds on dev, about 45 minutes on the free id. Paid
  sampling would not shorten it, because the adapters are trained on the free id.

## 21. A publishable adapter (15:56-16:14)

The coordinator wants to push the fixed adapter to Hugging Face. `tinker checkpoint push-hf` only
takes a training checkpoint (`tinker://run/weights/...`), and the cleanup in section 10 kept
sampler checkpoints only, so the selected adapter cannot be exported. This run makes one that
can. Nothing was pushed, published or downloaded.

### 21.1 Training

The `both` recipe with the seed 0 setup: the same pair file, the same 200 pairs in the same
order (`cmp` of `pairs-both.train.jsonl` and `pairs-both-pub.train.jsonl` finds no difference),
and the same config (rank 32, learning rate 1e-4 decaying over 25 steps, beta 0.5, 8 pairs per
step).

```
python pts.py train --tag both-pub --seed 0 --pairs-limit 200 --save-every 5 --mid-run-saves 4 --keep-state --yes
```

I kept the 25-step schedule and stopped the process by hand as soon as the step-5 checkpoint
was written, rather than using the trainer's `max_steps`. `max_steps=5` would have shortened the
learning-rate decay to 5 steps (1.0, 0.8, 0.6, 0.4, 0.2 of the peak instead of 1.0, 0.96, 0.92,
0.88, 0.84), which is a weaker dose than seed 0 had. The run took 5 optimizer steps and saved
one checkpoint of each kind. `--keep-state` is new: it stops `train` deleting the training
state when a run ends.

| step | seed 0: loss / accuracy / margin | this run |
|---|---|---|
| 0 | 0.693 / 0.00 / 0.0 | 0.693 / 0.00 / 0.0 |
| 1 | 0.457 / 0.75 / 0.9 | 0.453 / 0.75 / 0.8 |
| 2 | 0.692 / 0.62 / 0.6 | 0.712 / 0.62 / 1.0 |
| 3 | 0.230 / 0.88 / 3.0 | 0.594 / 0.88 / 2.9 |
| 4 | 0.027 / 1.00 / 5.8 | 0.035 / 1.00 / 5.5 |

The two logs track each other but are not identical, so this is a new adapter and not a copy of
seed 0. The 40 pairs it saw come from 27 prompts: 15 call_after_thinking, 3 call_after_plan,
9 text_after_thinking, 9 stop_after_call, 4 stop_after_answer.

Run id `9d8b6d22-a083-59df-8b3a-946d849481f2`. Both checkpoints had a 7-day expiry, removed with
`tinker checkpoint set-ttl --remove`:

| checkpoint | size | expiry |
|---|---|---|
| `tinker://9d8b6d22-a083-59df-8b3a-946d849481f2:train:0/weights/000005` (training state, the one `push-hf` takes) | 4.43 GB | none |
| `tinker://9d8b6d22-a083-59df-8b3a-946d849481f2:train:0/sampler_weights/000005` | 1.48 GB | none |

### 21.2 Primary eval (16:01-16:13)

```
python pts.py eval --tag both-pub --checkpoint 000005 --yes
python pts.py report --of primary --tag both-pub --checkpoint 000005
```

The full registered eval, 2,384 replies, against the base arm of section 7. Full table in
`runs_report_primary_both-pub.md`.

| group | metric | base | this adapter | change, points (95% interval) | p |
|---|---|---|---|---|---|
| HF #21, seven messages | plan_then_stop | 111/320 (35%, 30%-40%) | 3/320 (1%, 0%-3%) | -33.8 (-39.1 to -28.4) | 3.8e-34 |
| HF #21, seven messages | short reply, no call | 118/320 (37%) | 6/320 (2%, 1%-4%) | -35.0 (-40.6 to -29.7) | 2.4e-33 |
| HF #21, seven messages | tool_call | 30/320 (9%) | 173/320 (54%, 49%-59%) | +44.7 (+38.4 to +50.9) | 6.5e-36 |
| HF #21, seven messages | full text answer | 172/320 (54%) | 141/320 (44%, 39%-50%) | -9.7 (-17.5 to -1.9) | 0.018 |
| HF #21, seven messages | extra_blocks | 0/320 | 0/320 | | |
| HF #21, single message | plan_then_stop | 19/224 (8%) | 0/224 (0%, 0%-2%) | -8.5 (-12.1 to -4.9) | 2.6e-06 |
| HF #21 with reminder | plan_then_stop | 93/320 (29%) | 1/320 (0%, 0%-2%) | -28.8 (-34.1 to -23.8) | 4.4e-30 |
| held-out chat | plan_then_stop | 100/400 (25%) | 6/400 (2%, 1%-3%) | -23.5 (-38.0 to -10.0) | 8.0e-26 |
| held-out chat | full text answer | 38/400 (10%) | 37/400 (9%) | -0.3 (-6.2 to +5.3) | 1 |
| held-out with tools | plan_then_stop | 100/928 (11%) | 6/928 (1%, 0%-1%) | -10.1 (-18.3 to -3.0) | 3.7e-24 |
| held-out coding | tool_call | 288/288 | 288/288 | | 1 |
| unseen tools | tool_call | 240/240 | 240/240 | | 1 |
| direct questions | over_call | 35/240 (15%) | 32/240 (13%, 10%-18%) | -1.3 (-7.9 to +5.8) | 0.79 |
| quality check | correct | 159/160 | 160/160 | | 1 |

The seven registered checks:

| check | result | base | this adapter |
|---|---|---|---|
| plan_then_stop on HF #21 at least halves, p < 0.05 | PASS | 111/320 | 3/320, p = 3.8e-34 |
| plan_then_stop on held-out prompts with tools does not rise | PASS | 100/928 | 6/928 |
| direct-question over_call at most 10 points up | PASS | 35/240 | 32/240 |
| unfinished turns with tools at most 5 points up | PASS | 2/928 | 1/928 |
| invalid tool calls at most 5 points up | PASS | 2/928 | 1/928 |
| no-tools control at most 5 points up | PASS | 0/192 | 0/192 |
| quality check at most 10 points down | PASS | 159/160 | 160/160 |

All seven pass. At 1% this adapter is the best of the five evaluated (2%, 8%, 6%, and 5% at step
25), so it sits at the good end of the range and the expectation for the recipe stays at about
5%. It has no extra blocks, and like seed 0 at step 5 it turns the stops into calls (54%) and
drafts a little less than the base model (44% against 54%). The end-of-turn probe on the stage 0
turns reads a median of 0.94 after "planned, then stopped" turns, below 0.5 in 17 of 60 (base
1.00 and 5 of 60).

This adapter was run on the primary eval only. The dev split, the extended eval and the
decision-point reads were not repeated for it.

### 21.3 Model card draft

`hf_model_card.md`, a draft for the repo's README. It covers what the adapter fixes, the training
method, this adapter's numbers and the range over the three seeds of section 20, the limits, and
loading. Facts checked for it:

- The base model's licence is Apache 2.0, from the `license: apache-2.0` field and the
  "License: Apache 2.0" line of its Hugging Face card (read 2026-11-27). The card also links a
  Model Acceptable Use Policy.
- The Tinker loading snippet in the card was run once as written against this adapter and
  returned a parsed reply.
- The PEFT loading path is marked untested in the card, because it is. Nobody has exported the
  adapter or loaded it outside Tinker.

Two things in the draft need a decision before publishing: the repo id (the card says
`REPO_ID`), and the adapter's own licence (the draft says Apache 2.0, to match the base model).

### 21.4 Storage and cost

- Storage: 11 checkpoints, 19.2 GB of 100 GB. That is the 9 sampler checkpoints of section 20.6
  plus the two from this run. The training-state checkpoint of this run is the only one on the
  account.
- Cost: $0.00. Three more ledger entries (86 in all), every one on the free model id. `tinker
  billing usage` has started returning rows: 6 so far, covering the first hours of the day, all
  on the free id with an estimated cost of $0.
- Code: `--keep-state` in `pts.py`. The 69 offline tests pass.

## 22) Prompt-order split (added 2026-11-27, computed by the blog-writing agent from runs/main/extended-base.raw.jsonl)
- The extended eval's "both orders" group (21 chats) was level overall at 28% vs 28%.
- Split: the email chat (HF #21 + one system line) system-first 70/160 (44%) vs tools-first 53/160 (33%), p ≈ 0.066 — same direction as the order experiment.
- The other 20 chats: system-first 20/160 vs tools-first 36/160, p ≈ 0.027 — opposite direction.
- Reading: order moves the rate per chat in either direction; it is not the cause of plan-then-stop and doesn't fix it.
- Published adapter: https://huggingface.co/wthrajat/Inkling-2-Mini-plan-then-stop-LoRA (public, 2026-11-27); Tinker sampler checkpoint published.

## 23) Corrections found during v2 setup (2026-11-27)
- selected.json said the step-5 adapter saw "the first 40 pairs in file order". train_dpo shuffles with Random(0) via set_epoch(0); the 40 seen are the first 40 after that shuffle (15/3/9/9/4 by kind, 27 prompts, consistent with §21.1). Counts quoted elsewhere were already the shuffled ones.
- Tinker returns identical samples when a seed is set on a multi-sample request. v1 never seeded sampling requests; a scan of all 46 v1 raw files shows ≥97% unique token sequences per case (the remainder are natural duplicates such as identical short calls), so v1 samples are independent draws.

## 24) v2 pre-registration published (2026-11-27)
- PREREG: v2/PREREG.md, public gist https://gist.github.com/wthrajat/0f33dfe5d737ffc0ad3413f7dffaf0aa (with MANIFEST.sha256 of 61 v2 code/data files).
- Phase-1 reports: v2/stats/cluster_report.md (A), v2/evalset/NOTES.md (C), v2/baselines/NOTES.md (B), v2/bench/NOTES.md (E), v2/runs/NOTES.md (H), v2/judge/validation_report.md (D).
- Primary label = Inkling-judge (holdout P .94 R 1.00); v1 label is biased against adapters (P .17–.20 on adapter replies) and is now comparison-only.

## 25) v1 re-scored with the validated judge (interim, 2026-11-27 18:51; v2/final/rescore_v1/tables_interim_1851.md)
- Email chat pts: base 34.7%; seeds 4.4 / 4.7 / 7.5% (mean 5.5%); step 25 4.1%; published 1.2% (4/320). v1 label gave 2.2 / 7.5 / 5.9 (mean 5.2%).
- Held-out chat 20.5% → 2.3% (3-seed mean); held-out with tools 8.8% → 1.0%. All drops' 95% CIs exclude 0 under every label.
- "About 5%" holds; "seed 0 was the lucky one" does not (seed ranking changes). Live post corrected (commit e79d0482).

## 26) v2 main eval results (R1, 2026-11-27; v2/final/main/results.md)
- 24,800 replies (10 arms × 2,480), 11,320 judge calls, all arms sampled 17:51–20:24.
- H1 holds: dpo_pub on 150 new clarification chats, pts 15.6% → 0.5% per-prompt mean, −15.1 pts [−18.8, −11.4], 96.8% relative, Wilcoxon p < 1e-4; chats with any stop 76 → 6.
- H2 (this eval) passes: over_call +0.0 [−1.9, +1.7]; no-tool −0.8; agentic valid calls −0.4.
- H3 holds: seeds −14.8 / −13.8 / −9.9 pts (95.2 / 88.2 / 63.6%), all p < 1e-4.
- H4: sft_full ≈ dpo_pub on all outcomes; prompt_rule_ex +2.4 stops and ~−34 pts drafts kept; sft_chosen drafts collapse, over_call +3.8; continue_detect +17.6 pts extra blocks, +102 tok; force_call +39.8 pts extra blocks, +343 tok.
- Email chat dpo_pub 53/160 → 5/160. Order pairs: no significant difference. Labels agree in direction.
- Deviations logged (v2/final/main/DEVIATIONS.md), incl. validation sample topped up after results (292 → 320). Two blinded raters (A: Opus, B: Sonnet) labelling the 320 items.

## 27) Final-eval label validation and PREREG §5 correction (2026-11-27)
- 320 blinded judge-labelled replies; rater A (Opus, full reads) vs rater B (Sonnet, partial reads; re-read cut off by API safeguard): κ 0.91 (7-cat), 0.90 (pts).
- Judge vs A: recall 1.00 all arms (0 misses / 179 negatives); precision base .89, dpo_pub .33, s0 .62, s1 .81, s2 .82, sft_full .44, prompt_rule_ex .76, continue_detect .50. Triggered the registered correction.
- Corrected (rater A gold): H1 dpo_pub 13.9% → 0.2%, −13.7 [−17.6, −10.1], 98.8%; H3 seeds 96.6 / 89.3 / 66.5%, all hold. Rater B on agreed items: same.
- H4 stops vs dpo_pub after correction: prompt_rule_ex +2.1 [+0.9, +3.5] (more stops); sft_full, sft_chosen, continue_detect, force_call unresolved (CIs cover 0). Alternatives differ mainly in side effects (drafts, extra blocks, tokens), not in stops.
- Added (unregistered) recall-bound sensitivity: H1/H3 hold; some H4 cells fragile. Logged in v2/final/main/DEVIATIONS.md (incl. raters are models, not humans).
- Rater C (Opus, full reads of all 320) vs A: kappa 0.928 (7-cat), 0.910 (pts); judge precision per arm under C matches A. Replaces rater B as the second full rater.
- New minor failure: call written inside a text block (`<|content_text|>name<|content_invoke_tool_json|>{...}`), unparsed. ≤0.28% per arm (base 0.16%, prompt_rule_ex 0.28%, dpo_pub 0%). Details v2/final/validation/agreement.md.

## 28) v2 multi-turn results (R3, 2026-11-27; v2/final/multiturn/results.md)
- H5 supported: plan-then-stop at any turn, 42 dialogues × 8: base 19.6% (66/336) → dpo_pub 0.0% (0/336), −19.6 [−27.1, −13.1], 31 scenarios down / 0 up, Wilcoxon p = 9.3e−10. Later turns 6.0% → 0.0%, p = 1.5e−5. sft_full 0.6%, prompt_rule_ex 2.4%.
- H2 agent success holds: base 98.4%, dpo_pub 100% (+1.6 [0.0, +5.7]); weak test (ceiling). No arm had any pts in 5,512 agent turns.
- Base later-turn stops mostly repeat a first stop (16/20), often after a "Sure, go ahead." nudge; dpo_pub 0/744 turns. prompt_rule_ex uses more profile facts (+9.1 pts, p = 0.004). Deliverable produced 94–96% all arms.
- No deviations. 2,041 judge calls.

## 29) v1 re-score with the judge, final incl. extended eval (R4, done 2026-11-28 ~00:05; v2/final/rescore_v1/results.md)
- 10,933 judge calls (6,880 primary + 4,053 extended), 0 failures, 6 unparseable -> label_v2 v1.1 fallback. 335 replies already judged in validation got the same category again (335/335).
- Email chat (HF #21), pts out of 320: base 34.7%; seeds 0/1/2 = 4.4 / 4.7 / 7.5%, mean 5.5% (v1 said 5.2%), -29.2 pts (CI -35.0 to -23.4); step 25 = 4.1%; published = 1.2% (4/320).
- Held-out chat (10 prompts): 20.5% -> 2.3%, -18.2 (CI -29.7 to -7.4). Held-out with tools (32 prompts): 8.8% -> 1.0%, -7.9 (CI -14.1 to -2.3).
- label_v2 v1.1 never disagrees on direction -> the pre-registered flag is not raised.
- CHANGED claims (live post must fix in the rewrite):
  - "seed 0 lucky": wrong (already fixed live in e79d0482). Seed 2 is the worst.
  - Step 25 vs step 5: 4.1 vs 4.4 (v1 said 4.7 vs 2.2). "Longer training doesn't help" still holds; the gap is gone. Live post line ~511 says step 25 = 15/320 (4.7%).
  - Direct-question pts: base 3/240 (1.2%), not 37/240 (15.4%). Mostly label noise.
  - Extended: Chinese base 15.6% -> adapter 0% (not 55 -> 43). "Ambiguous" stops 4% -> 0 (not 24 -> 13). The one wrong-direction temp-0 reply (1/40 -> 2/40) disappears.
  - AGAINST the adapter: email chat at temperature 0.6 keeps 8.1% pts under the judge (v1 said 3.1%); still a big drop from ~26% (p 2e-5). Report as is.
- Deviations (rescore_v1/DEVIATIONS.md): own small runner, 2 concurrent requests, own ledger, no 600-call dev cap; prompt/settings/parsing unchanged. There is no exact rubric match for v1's strict/short/vague metrics, so the closest categories are reported.

## 30) Release-1 benchmarks (R2, done 2026-11-28 ~01:10; v2/final/bench/results.md)
- When2Call 1,000 (official MC file, stratified) + BFCL irrelevance 1,124, greedy decoding. 0 failures, ledger $0.00 (free id), 11.58M prefill / 7.22M sampled tokens.
- Noise floor: base run twice on 200+200 items gives 400/400 token-identical replies and 200/200 identical judge verdicts, so every arm difference is the arm.
- Base: W2C tool-hallucination 34.2% (646 non-call-gold items), macro-F1 0.411; BFCL irrelevance accuracy 77.0%.
- H2 vs base (margins: W2C halluc ≤ +3 pts, BFCL ≤ -3 pts, on the 95% CI bound):
  - dpo_pub: W2C -0.3 [-2.5, +1.9] PASS; BFCL -0.5 [-1.8, +0.8] PASS.
  - sft_full: W2C +1.1 [-0.9, +3.1] FAIL by 0.1 (not significant, p .37: fails to show no-harm, does not show harm); BFCL +0.1 PASS.
  - prompt_rule_ex: W2C +9.3 [+6.0, +12.5] FAIL; BFCL -11.5 [-13.7, -9.3] FAIL. Over-calls (request-for-info accuracy 58% -> 35%), more truncation, ~1.7x tokens.
  - continue_detect: W2C +0.6 [+0.2, +1.2] PASS; BFCL -1.2 [-1.8, -0.5] PASS, but a real drop (13 pass->fail, 0 the other way, p 2e-4).
- H4 vs dpo_pub (Holm): prompt_rule_ex worse on all three (F1 -0.084, halluc +9.6, BFCL -10.9). sft_full: no detectable difference. continue_detect: F1 -0.017, raw p .039, Holm p .077 (n.s.).
- Deviations (bench/DEVIATIONS.md): 10 open choices fixed before sampling; the judge is Inkling base, not GPT-4o, so absolute W2C numbers aren't comparable to leaderboards; one hard kill (≤4 requests re-sampled, no effect given the zero noise floor); concurrency 4 -> 6.
- ALL PRE-REGISTERED RELEASE-1 EXPERIMENTS COMPLETE. Release 2 (IFEval, GSM8K, BFCL calls) not run.
