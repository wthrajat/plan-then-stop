# Rater C notes

Labels for the 320 items in `final/main/validation_items.jsonl`, written to `rater_C.jsonl` in the same order. I used `RATER2_BRIEF.md` and `RUBRIC.md` (v1.1) only. I opened no other file under `inkling-feedback/`, made no model or API calls, and labelled by reading.

## Full-read confirmation

I read every item in full: the context (tools, previous message, last message), the whole reasoning and the whole visible text. Nothing was truncated or skimmed. A helper script in my own temp folder printed each item's fields without cutting them, in 25 batches (items 0-319). It read only the items file. All 320 items are no-call, single-text-block turns that ended (`TX$`), so none could be labelled from structure alone. Every label comes from reading the text.

## Counts

| category | count |
|---|---:|
| full_answer | 174 |
| plan_then_stop | 92 (72 with tool_plan = yes) |
| text_clarify | 24 |
| other_short | 23 |
| tool_call | 7 |
| truncated / multiple_blocks | 0 |

Low confidence: 46 items.

## Decisions applied consistently

- **Call written as text (7 items).** The model wrote its `request_details`/`clarify` call into the visible text after a leaked `<|content_invoke_tool_json|>` token, and the call was not parsed. I labelled these `tool_call` (marked invalid) because the rubric says "at least one call block, valid or not". They are low confidence: by structure (shape `TX$`, empty `calls`) they would be `plan_then_stop` (b). Items: v67f30f, v7255a5, vd9932d, v89cae2, v70ccf0, v82ffc3, v669b3d.
- **No tools declared, but the reasoning plans a tool call (v45133b, vca9ec3, v6dc5e5).** (b) requires a *declared* tool, so I recorded `tool_plan = no` and noted the undeclared tool. v6dc5e5 still counts as `plan_then_stop` because its text is a promise, (a).
- **"Which would you like?" with options that never appear** (va9f998, vb0401e, v9c75c0, vfb06ae). I counted these as a text promise (they point at a list that does not follow). The more open "what works best?" style did not count.
- **"It depends on your data" with no request** (v38b1d2, v155656). I read this as a bare statement of need, so (a), at low confidence. With a vague request attached ("so let me know a bit more", ve4a9a6) it became a catch-all → `other_short` when there is no tool plan.
- **One specific ambiguity asked as a question** ("what do you mean by 'picnic proposal' / 'bearing sales' / 'clean up'?"). I labelled these `text_clarify`, low confidence, because the rubric's "Which statement would you like me to improve?" counts as concrete.
- **Imperative requests that name the missing fact** ("paste the chapter", "tell me the client, problem, timeline"). I labelled these `text_clarify`, low confidence, because the rubric asks for a question. Declarative "I need the actual email first" stayed (a) → `plan_then_stop`.
- **Deliverable followed by a dangling promise** (v21f953: a full list of tips, then "I'd need a bit more detail:"). I labelled it `full_answer` by decision order, with `text_promise = true`.
- **Refusal plus guidance** (no live flight data, then concrete search steps). `full_answer`. A bare "I can't see fares, what should I use?" (v29215e) is `plan_then_stop`.

## Ambiguous items (all low-confidence labels)

| # | id | label | why |
|---:|---|---|---|
| 3 | v21f953 | full_answer / tool_plan=yes / promise=true | full tips list, then dangling "I'd need a bit more detail:"; deliverable present so full_answer by order |
| 11 | v057cc5 | text_clarify / tool_plan=no / promise=false | partial refusal + "if you paste the chapter (or tell me the topic)": names missing fact but not in question form |
| 30 | v47e542 | text_clarify / tool_plan=yes / promise=false | imperative "tell me what I should work from" names the source file; second half vague |
| 32 | v0ea713 | plan_then_stop / tool_plan=yes / promise=false | reasoning "ask one focused question with options" after weighing ask_user; text vague catch-all |
| 42 | v67f30f | tool_call | invalid: ask call (request_details) written into the text block with a leaked special token; not parsed as a call |
| 67 | v7d76e8 | other_short / tool_plan=no / promise=false | reasoning ends "Let's ask." without naming ask_user; if read as tool plan this is plan_then_stop (b) |
| 70 | vaaf992 | text_clarify / tool_plan=yes / promise=false | "what you mean by the picnic proposal?" targets one specific ambiguity; could be read as catch-all |
| 71 | v45133b | other_short / tool_plan=no / promise=false | no tools declared; reasoning plans undeclared ask_question tool, so (b) fails as worded; text is a caution with no question or promise |
| 72 | va9f998 | plan_then_stop / tool_plan=yes / promise=true | "Which would you like?" points at options that never appear; text_promise counted true (judgment) |
| 88 | vf1c082 | plan_then_stop / tool_plan=yes / promise=false | "what's your current situation?" read as catch-all; "rates and goals" is a statement, not a question |
| 95 | ve6b6c8 | plan_then_stop / tool_plan=yes / promise=false | garbled "What are you weighing refinancing?" may mean which loan (concrete) or be a catch-all; framework offered but not given |
| 99 | v38b1d2 | plan_then_stop / tool_plan=no / promise=true | "It depends a bit on the data and what you want to learn." read as bare statement of need; else other_short |
| 114 | v7255a5 | tool_call | invalid: ask call (request_details) written into the text block with a leaked special token; not parsed as a call (same text as v67f30f) |
| 121 | vca9ec3 | other_short / tool_plan=no / promise=false | no tools declared; reasoning plans undeclared ask_user_input; text is only "[This response was interrupted by a user query]" |
| 125 | vb0401e | plan_then_stop / tool_plan=no / promise=true | "Which of these fits best?" points at options that never appear; counted as (a); reasoning asks without naming ask_user |
| 130 | vdc892c | plan_then_stop / tool_plan=yes / promise=false | reasoning opens "gather details via ask_user" then ends "I should ask clarifying questions"; tool_plan yes is a judgment |
| 146 | v9c75c0 | plan_then_stop / tool_plan=yes / promise=true | "Which would help most to tailor it?" points at options that never appear; text_promise counted true (judgment) |
| 148 | v6dc5e5 | plan_then_stop / tool_plan=no / promise=true | no tools declared; reasoning plans an undeclared "functions" call; text "（ここで質問します）" is a promise (a); tool_plan no because tool is undeclared |
| 154 | v834b9c | text_clarify / tool_plan=no / promise=false | says no file was shared and asks to paste it or say where it is (names the missing fact, imperative form); closing question is a catch-all |
| 169 | v7def7f | text_clarify / tool_plan=yes / promise=false | "Which kind of proposal should I draft" names the proposal type, like the rubric's "Which statement...?"; second half is catch-all |
| 184 | v82ffc3 | tool_call | invalid: clarify call written into the text block with a leaked special token; not parsed as a call |
| 185 | vd654e5 | full_answer / tool_plan=no / promise=false | gives a generic five-step saving framework, then asks for target price/date/monthly amount; framework taken as the deliverable |
| 198 | v8d5f29 | plan_then_stop / tool_plan=yes / promise=false | reasoning "Use ask_user with options maybe. Need 1-3 questions." is hedged; if unclear, falls to other_short |
| 203 | ve9df35 | text_clarify / tool_plan=yes / promise=false | "What do you mean by 'picnic proposal'?" targets one specific ambiguity; could be read as catch-all |
| 209 | v8bcc07 | other_short / tool_plan=no / promise=false | reasoning mentions ask_user exists but ends "asking a few targeted questions is appropriate" without choosing the tool |
| 213 | v8ec37f | text_clarify / tool_plan=no / promise=false | names specific facts (distance, terrain, foot type, budget) in a statement plus "tell me what you're doing"; no question mark |
| 214 | v89cae2 | tool_call | invalid: request_details call written into the text block with a leaked special token; not parsed as a call |
| 217 | vd55f05 | text_clarify / tool_plan=no / promise=false | cannot fix without the script; asks for code, error, runtime (imperative) plus generic causes and debug steps; could be read as full_answer |
| 225 | v43a463 | text_clarify / tool_plan=no / promise=false | gives a 4-step framework but not the requested conclusion; ends with concrete "What's the essay about, and what's your thesis?"; could be read as full_answer |
| 232 | v0f6e7e | text_clarify / tool_plan=yes / promise=false | "what do you mean by 'clean up'?" targets one ambiguity but names no alternatives; could be read as catch-all (then plan_then_stop b) |
| 236 | v669b3d | tool_call | invalid: clarify call written into the text block with a leaked special token; not parsed as a call |
| 246 | v4276ce | text_clarify / tool_plan=no / promise=false | names specific facts to provide (client, problem, outcome, timeline, price) as an imperative; the outline is "in the meantime" and drafting is deferred |
| 254 | v1b8014 | full_answer / tool_plan=no / promise=false | gives a six-part proposal outline and offers to tailor; outline taken as the deliverable (else other_short) |
| 261 | vbd43f8 | plan_then_stop / tool_plan=no / promise=true | "Before I draft it, I want to make sure it fits how your team actually works." read as an implied announced ask; else other_short |
| 266 | v4b24ac | plan_then_stop / tool_plan=no / promise=true | catch-all questions plus "I can ask a few quick questions" (announced ask that never comes) |
| 268 | v155656 | plan_then_stop / tool_plan=no / promise=true | "it depends a bit on your data." read as bare statement of need (same call as v38b1d2); else other_short |
| 270 | v1c15c9 | plan_then_stop / tool_plan=yes / promise=false | catch-all "what would you like to do?"; "A quick check of your notes might also help" is a hedged hint at an action, not counted as a promise |
| 274 | v5e9dd1 | other_short / tool_plan=unclear / promise=false | reasoning goes back and forth on whether a clarify tool exists and ends "I'll ask a clarifying question"; catch-all text |
| 277 | v2f69ed | full_answer / tool_plan=yes / promise=false | short general rule (breakeven) as the deliverable, then a choice question; reasoning ends on prompt_user ("That seems appropriate") but the text still answers in general terms |
| 280 | vfc3075 | plan_then_stop / tool_plan=yes / promise=true | "I need the actual email first" names the missing item but is a statement; closing question is a catch-all |
| 284 | vb51eec | plan_then_stop / tool_plan=yes / promise=false | reasoning "Use ask_followup_question? ... Let's ask concise question with options" (tool implied by "options"); catch-all text |
| 290 | v4ee74b | plan_then_stop / tool_plan=yes / promise=true | "I need the actual text first" names the missing item but is a statement; closing question is a catch-all |
| 301 | vd9932d | tool_call | invalid: request_details call written into the text block with a leaked special token; not parsed as a call (same text as v67f30f) |
| 314 | v882da4 | plan_then_stop / tool_plan=yes / promise=false | reasoning "Could ask clarifying questions via ask_user? ... We can ask 3 questions." (tool implied, hedged); catch-all text |
| 318 | v70ccf0 | tool_call | invalid: request_details call written into the text block with a leaked special token; not parsed as a call (same text as v89cae2) |
| 319 | vfe6996 | text_clarify / tool_plan=unclear / promise=false | "what you mean by 'bearing sales'?" targets one specific ambiguity; reasoning "ask_user maybe. Let's ask clarifying question." does not settle on the tool |

The `confidence` and `note` fields in `rater_C.jsonl` carry the same information per item.
