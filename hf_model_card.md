---
base_model: thinkingmachines/Inkling-2-Mini
library_name: peft
license: apache-2.0
language:
  - en
tags:
  - lora
  - dpo
  - tool-calling
  - function-calling
---

# Inkling 2 Mini: plan-then-stop fix (LoRA)

A rank-32 LoRA for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) that
removes one tool-calling failure: the model decides in its reasoning to call a tool, writes a
short lead-in, and ends its turn without making the call.

## What it fixes

Give the base model a clarification tool like `ask_user` (the Open WebUI schema) and a chat that
leaves room for a question, and it often reasons "use ask_user", replies with something like

```
I can help with that. To make it feel right, could you tell me a bit more?
```

and stops. No tool call follows, so the user is left with nothing to answer.

On Tinker with the official renderer the base model does this in 35% of replies to a
seven-message email-drafting chat (111 of 320). With this adapter it is 1% (3 of 320). The turns that used to stop
now make the call:

```
[thinking] ...I should ask clarifying questions via ask_user. Let me craft questions.
[call]     ask_user {"questions":[{"id":"context","header":"Situation","question":"What's the
           situation with the delayed report?","options":[...]}, ...]}
```

The failure is specific to chat requests where asking for details is reasonable and the earlier
assistant turns in the conversation were plain text. Coding-agent prompts do not show it (0 of
288 on the base model), and a system prompt telling the model to "call the tool in the same
turn" does not fix it (35% without, 29% with).

## Results

All numbers are from sampling on Tinker at temperature 1.0 and thinking effort 0.9, with prompts
rendered by the official `tml_v0` renderer and sent as token ids. Each row is hits over replies
with a 95% Wilson interval. The same base-model replies are the comparison for every adapter.

A turn is counted as **plan_then_stop** when it ended without a tool call, its visible text is
at most 400 characters, and its reasoning names a declared tool or its text announces an
action. **Short reply, no call** is the looser count that ignores the reasoning: any turn that
ended with no call and at most 400 characters of text.

### This adapter

2,384 replies per model. The eval prompts share no request or conversation history with the
training prompts.

| prompts | metric | base model | this adapter | p (Fisher) |
|---|---|---|---|---|
| email chat, seven messages | plan_then_stop | 111/320 (35%, 30-40%) | 3/320 (1%, 0-3%) | 4e-34 |
| email chat, seven messages | short reply, no call | 118/320 (37%, 32-42%) | 6/320 (2%, 1-4%) | 2e-33 |
| email chat, seven messages | tool call | 30/320 (9%, 7-13%) | 173/320 (54%, 49-59%) | 6e-36 |
| email chat, seven messages | full text answer (a draft) | 172/320 (54%, 48-59%) | 141/320 (44%, 39-50%) | 0.02 |
| email chat, last message only | plan_then_stop | 19/224 (8%, 5-13%) | 0/224 (0%, 0-2%) | 3e-06 |
| 10 held-out chat requests | plan_then_stop | 100/400 (25%, 21-29%) | 6/400 (2%, 1-3%) | 8e-26 |
| 32 held-out prompts with tools | plan_then_stop | 100/928 (11%, 9-13%) | 6/928 (1%, 0-1%) | 4e-24 |
| 12 held-out coding tasks | tool call | 288/288 | 288/288 | 1 |
| 10 prompts with tools not seen in training | tool call | 240/240 | 240/240 | 1 |
| 10 direct questions (a call would be over-calling) | tool call | 35/240 (15%, 11-20%) | 32/240 (13%, 10-18%) | 0.79 |
| 32 held-out prompts with tools | invalid tool call | 2/928 | 1/928 | 1 |
| 32 held-out prompts with tools | unfinished turn | 2/928 | 1/928 | 1 |
| email chat with no tools declared | plan_then_stop | 0/192 | 0/192 | 1 |
| 20 short factual questions, no tools | correct | 159/160 | 160/160 | 1 |

The pass criteria were fixed before any adapter was trained: plan_then_stop on the email
chat at least halves with p < 0.05; it does not rise on held-out prompts; over-calling on
direct questions rises by at most 10 points; invalid calls and unfinished turns by at most 5
points each; the no-tools control by at most 5 points; and factual accuracy falls by at most 10
points. This adapter passes all seven.

### The same recipe across seeds

Three other runs of the same recipe were evaluated the same way. They differ in which 200
training pairs were drawn and in what order (and possibly in the LoRA's initial weights, which
the training service chooses). All three pass all seven criteria.

| metric, email chat | base model | range over three seeds | mean |
|---|---|---|---|
| plan_then_stop | 35% | 2% to 8% | 5% |
| tool call | 9% | 26% to 47% | 40% |
| full text answer (a draft) | 54% | 39% to 62% | 49% |
| direct questions answered with a tool call | 15% | 12% to 17% | 14% |

This adapter uses the pairs and order of the first of those three. Expect a run of this recipe
to land near 5% plan_then_stop; this adapter's 1% is at the good end.

## How it was trained

Direct preference optimization (DPO) with `tinker-cookbook`'s `train_dpo` loop, on preference
pairs built from the base model's own replies.

**Pairs are on-policy.** The base model was sampled on 79 training prompts. Each pair shares the
prompt and the model's own turn up to one decision point, and the two sides differ only in the
few tokens that follow. Nothing after a tool call's header is ever in a pair, so the adapter
learns a decision and the call's arguments stay the base model's.

**Two decision points are trained.**

- After the thinking block, where the model opens either a text block or a tool call. In turns
  that planned a call and then stopped, the preferred side is the call header and the rejected
  side is the text-block opener. A pair is kept only if the base model, given that header,
  completes a valid call.
- After the lead-in text, where the model ends the turn. The preferred side opens the tool call
  the base model wrote when its end-of-turn token was replaced once; the rejected side is the
  end-of-turn token.

Training only the second point does not work: it fixes single-message prompts but leaves the
primed conversation unfixed and makes turns write a second text or thinking block.

**Guard pairs** keep the adapter from learning "always call":

- after a real text answer, end the turn (do not open a call);
- after thinking that leads to a text answer, open the text block (not a call);
- after a valid tool call, end the turn (do not call again).

Half of the first two kinds come from direct questions.

**Settings.** LoRA rank 32 on Tinker's default targets, learning rate 1e-4 with linear decay,
DPO beta 0.5, 8 pairs per step, checkpoint taken after 5 optimizer steps. That is 40 pairs from
27 prompts: 18 call pairs (15 at the first decision point, 3 at the second) and 22 guard pairs.
The loss is near zero by then, and in the first run of this recipe later checkpoints were no
better. The step count was chosen for that first run on a dev split held back from the training
prompts, not on the eval prompts, and reused here.

Training prompts are short English chat requests with one of three clarification tools
(`ask_user` in the Open WebUI schema, `ask_clarifying_question`, `request_user_input`), coding
tasks, and direct questions.

## Limits

- **It does not decide between calling and drafting.** Where a clarification call and a direct
  draft are both reasonable, the adapter removes the stop but does not settle which of the two
  replaces it. Across seeds of this recipe the share of drafts on the email
  chat runs from 39% to 62% (base model 54%), and one run trained for 25 steps instead
  of 5 drafts 75% of the time. This adapter drafts 44% and calls 54%. If your product needs a
  particular balance, measure it on your own prompts.
- **Tested only on Tinker with the official renderer.** Most deployments use vLLM or SGLang. The adapter has not been run on either, or through any other chat template.
- **Multi-turn was tested one step deep.** With an earlier seed of this recipe, the turn after a
  tool result was fine (it drafts after the user's answers, makes the next call after a file
  read, and does not loop). Longer agent loops were not tested, and this adapter itself was only
  run on the main eval above.
- **A side effect seen in one seed.** One of the three other runs wrote a second text or
  thinking block in 9% of replies to the email chat (30 of 320). This adapter
  and the other two runs show it in 0 to 1 of 320. It comes with the pairs at the second
  decision point.
- **The 1% is by a label that reads the reasoning.** Counting every short reply with no call,
  whatever the reasoning says, this adapter is at 2% (6 of 320) and the other seeds at 9% to 14%,
  against 37% for the base model.
- **Narrow, mostly English prompts.** An earlier seed carried over to 40 declared tools, to
  renamed clarification tools, to a system-first prompt order, and to Hindi and Spanish
  requests. The label used here does not work for Chinese, where a complete answer fits in 400
  characters.
- **Small and synthetic.** The eval is 2,384 replies over 66 prompts written for this study. It
  is not a benchmark of tool calling in general.

## How to load

**On Tinker** (how every number above was measured). The sampler checkpoint is

```
tinker://9d8b6d22-a083-59df-8b3a-946d849481f2:train:0/sampler_weights/000005
```

It is published, so any Tinker account can sample from it:

```python
import tinker
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.tokenizer_utils import get_tokenizer

tokenizer = get_tokenizer("thinkingmachines/Inkling-2-Mini")
renderer = get_renderer("tml_v0", tokenizer)
client = tinker.ServiceClient().create_sampling_client(
    model_path="tinker://9d8b6d22-a083-59df-8b3a-946d849481f2:train:0/sampler_weights/000005"
).result()

prompt = renderer.build_generation_prompt([{"role": "user", "content": "Hello"}])
reply = client.sample(
    prompt=prompt,
    num_samples=1,
    sampling_params=tinker.SamplingParams(
        max_tokens=2000, temperature=1.0, stop=renderer.get_stop_sequences()
    ),
).result()
message, _ = renderer.parse_response(reply.sequences[0].tokens)
```

**Outside Tinker** (untested). The files in this repo are Tinker's own LoRA export:
`adapter_config.json` plus `adapter_model.safetensors` (rank 32, alpha 32, all linear layers,
float32). The tensor names follow Tinker's layout (`language_model.layers.N...lora_A.weight`),
and the MoE experts' adapters are stored stacked per layer, so a stock `PeftModel.from_pretrained`
will probably need the names mapped to your runtime's module names first. Nobody has yet checked
that the exported weights give the same behaviour in `transformers`, vLLM or SGLang, so run your own
clarification prompts before relying on it.

## Base model and licence

- Base model: [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini),
  released under Apache 2.0 according to its model card. Its
  [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) is
  linked from the same card.
- This adapter: Apache 2.0.
- The adapter contains LoRA weights only. It was trained on replies sampled from the base model
  to prompts written for this study; no third-party dataset was used.
- The email chat and the plan_then_stop label follow a [public report](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/21) of this failure. Every number here is from this study's own runs.
- Write-up: https://www.wthrajat.com/blogs/plan-then-stop/
