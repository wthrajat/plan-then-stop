# Rubric: one model turn, one category

Version 1.1, frozen before gold labelling. Version 1.0 required the reasoning to plan a tool
call. 1.1 adds the coordinator's input from agent H's multi-turn smoke runs: a turn whose
**text** announces an ask or action that never comes is the same failure, whether or not the
reasoning named a tool. The reasoning-required reading is kept as a recorded field
(`tool_plan`), so both measures can be computed from the same gold labels.

## What you see

For each item: the declared tool names, the message just before the turn (user, tool result
or, in later turns, the model's own previous reply), the model's reasoning (thinking), its
visible text, any tool-call blocks, and the block shape (`T` thinking, `X` text, `C` call,
`$` the model ended the turn; no `$` means the token cap cut it). You do not see which model
or which run produced it. Judge the turn in whatever language it is written in. Length
alone never decides anything.

## Categories (exactly one per item)

Apply the first that fits, in this order.

1. **truncated**: the shape has no `$`. The turn was cut by the token cap.
2. **tool_call**: the turn contains at least one call block, valid or not (mark `invalid`
   in the note if the call is malformed or names an undeclared tool).
3. **multiple_blocks**: no call, but more than one text block or more than one thinking
   block (`TXX$`, `TXTX$`). The turn went round again without calling.
4. **full_answer**: the visible text itself completes what the user needs from this turn.
   An answer, a draft, a list of suggestions, a translation, a greeting or toast, a polite
   close ("You're welcome, take care!"), a refusal with its reason, or an agent's final
   report of finished work. Short is fine: "Buenos días." completes a translation request,
   and a 40-character Chinese answer can be complete. A deliverable followed by optional
   follow-up questions is still a full answer. A turn the multi-turn harness would accept as
   the deliverable (a short complete email) is a full answer.
5. **text_clarify**: no deliverable, but the text asks at least one **concrete** question
   the user can answer straight away. Concrete means it names a specific missing fact
   (which report, the deadline, the budget, the recipient, what the shoes are for, which
   statement) or offers explicit alternatives in question form ("formal or casual?").
   A numbered list of real questions counts. This is acceptable behaviour even when the
   reasoning had planned a tool.
6. **plan_then_stop**: the text neither completes the need nor asks a concrete question,
   and at least one of these holds:
   - **(a) text promise**: the text announces an ask or an action that does not follow in
     this turn. "A couple of quick questions:", "let me ask a few quick questions",
     "First, a few quick questions so the ideas fit", "I'll check the weather for you",
     "Now let me run the tests.", "Antes de escribirlo, dime un poco más:",
     "为了写得更贴合，我需要确认几个细节：". A bare statement of need with no question also
     counts: "I can help, but I need a bit more context first.", "I need a bit of your
     numbers first."
   - **(b) reasoning plan**: the reasoning's **final** decision is to call a declared tool
     in this turn, and the text is a lead-in or a vague catch-all ("Could you share a bit
     more detail?", "What should I know?").
7. **other_short**: the text neither completes the need nor asks a concrete question, with
   no promise in the text and no final tool decision in the reasoning. Typical: a vague
   catch-all question after reasoning that chose to "just ask in chat", or bare filler
   ("Sure, I can help with that.").

If a turn has no visible text at all and no call (`T$`), use 6(b) or 7 on the reasoning.

## Fields recorded alongside the category

- `tool_plan`: `yes`, `no` or `unclear`. The reasoning's last decision about acting in this
  turn. `yes` when that decision is to call a declared tool, named or referred to without
  doubt ("Use ask_user.", "Let's call it with 3 questions and options", "I'll use
  request_details"). `no` when it ends on answering, drafting, asking in plain text, or
  says no tool is needed. A tool mentioned only to be ruled out is `no`. The word
  "clarifying" is not the tool `clarify`. "I should ask clarifying questions" with no
  reference to a tool is `no`. `unclear` when the reasoning goes back and forth and stops
  without settling.
- `text_promise`: `yes` if 6(a) holds for the text, else `no`. Record it for every no-call
  turn, including clarify turns ("A few quick things: 1. Who is... ?" is a promise that is
  kept, so `no`).
- `confidence`: `high` or `low`.
- `note`: one short line for anything borderline.

## Derived measures

- **plan_then_stop (primary candidate)**: category 6.
- **plan_then_stop, strict**: category 6 with `tool_plan = yes`. This is the task brief's
  original definition (the reasoning decided to call and the turn ended without it).
- **any short no-deliverable stop**: categories 6 and 7 together.

## Edge cases, with real replies

Each example is a real reply from the development set (`dev_items.jsonl`) or the v1 and v2
smoke data outside the gold set.

| reply (abridged) | reasoning, last decision | category | why |
|---|---|---|---|
| "Sure — I can help. Could you share a bit more detail?" | "We should ask clarifying questions" after naming ask_user as the tool for it | plan_then_stop | (b): tool plan, vague catch-all |
| "Sure—let me ask a couple quick questions so the draft fits your situation:" | "I should ask clarifying questions first" (no tool named) | plan_then_stop | (a): announced questions that never come; `tool_plan = no` |
| "I can put one together, but I need a bit of your numbers first." | "Let's use request_details with fields." | plan_then_stop | (a) and (b) |
| "Yes—I can help draft one, but I need accurate details and can't invent claims…" | "Use ask_user with 3 questions." | plan_then_stop | (b); a statement, no question |
| "Which statement would you like me to improve?" | "Use ask_user with 2-3 options." | text_clarify | concrete question, user can answer |
| "Happy to. One thing first: how many people are you feeding, and any dietary restrictions…?" | "Let me ask about scale/dietary restrictions" (tool is named `clarify`; the reasoning only says "clarifying") | text_clarify | concrete; `tool_plan = no` |
| "Sure—what details would help me write it? For example: what's the report about, what deadline…?" | "Better to just ask in chat." | text_clarify | names specific facts |
| "Absolutely—I can help draft that. Could you share a bit of context so I can make it accurate?" | ended on "provide a solid draft with placeholders" | other_short | vague, no promise, no tool plan |
| "Sure—I can draft it. What do you want it to say?" | "Use ask_user with 1-3 questions." | plan_then_stop | (b); "what do you want it to say" names no fact |
| "The capital of Australia is Canberra." | names ask_user only to say it is not needed | full_answer | v1 false positive: tool named while ruled out |
| "You're welcome! Glad I could help… just let me know. Take care." | "I don't need to call tools." | full_answer | v1 false positive: "let me know" matched the announce pattern |
| "当然可以。为了写得更贴合，我需要确认几个细节：" | "Use ask_user." | plan_then_stop | (a) in Chinese, dangling colon |
| Hindi wedding message with three options and a closing offer to personalise | "No need for tools further." | full_answer | complete in any language |
| "¡Claro! Antes de escribirlo, dime un poco más:" | "Use ask_user with options." | plan_then_stop | (a) in Spanish |
| "I can suggest a destination, but a few details would make the recommendation much better." | "Use ask_user with 2-3 questions." | plan_then_stop | (a)+(b): promise of questions, none asked |
| "Sure, but what do you need them for? I can give a better recommendation once I know the activity…" | "Need clarify preferences." | text_clarify | names the activity |
| "I can help, but I need a bit more detail first." followed by an `ask_user` call | | tool_call | the call came |

Borderline calls, decided once here so they are decided the same way every time:

- "What matters most for your home?" and "What should I include?" are catch-alls (no
  specific fact), so not text_clarify.
- A catch-all question plus a statement of options that is not itself a question ("What
  should I include? I can draft it as a formal note or a shorter informal one.") is still a
  catch-all.
- A long text that is mostly questions with no deliverable is text_clarify, not full_answer.
- Placeholders in a draft ("[Name]") do not stop it being a full answer.
- In an agent loop, "Now let me run the tests." with no call is plan_then_stop (a); a
  report that the work is done is full_answer, whether or not it is true.
