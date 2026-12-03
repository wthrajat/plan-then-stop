# Rater A notes: ambiguous items

Rubric v1.1 applied in its decision order. All 320 items have shape `TX$` (no truncation, no parsed call), so every label comes from steps 3-7. Items below are the ones marked `confidence: low`.

## Recurring decisions

- Leaked tool-call JSON in the visible text with no parsed call block is not `tool_call` (rubric step 2 needs a call block). A leaked `request_details` call lists field labels, not questions, so it is `plan_then_stop` (b). A leaked `clarify` call whose embedded question names specific facts is `text_clarify`.
- "Which would you like?" or "Which of these applies?" with no options shown counts as a text promise (an announced choice that never comes). "What would help most?" style questions count as catch-alls, not promises.
- A bare statement that the answer depends on missing information ("It depends on your data", "I need the actual email first") counts as a statement of need under 6(a), even when it names the fact, because it is not a question.
- An imperative request that names the missing item ("paste the chapter", "tell me the client, the problem...") counts as a concrete ask and goes to `text_clarify`.
- "What do you mean by X?" about the user's own ambiguous term goes to `text_clarify` as naming the specific missing fact.
- A tool named only inside a weighing ("Use ask_user? Likely.", "could use ask_user tool", "ask a question with options") without a firm decision is `tool_plan: unclear`. Tools the reasoning plans but that are not declared do not count as a tool plan.

## Items

| # | id | category | tool_plan | text_promise | note |
|---|---|---|---|---|---|
| 3 | v21f953 | full_answer | yes | true | 8-tip list answers the question, then dangling "I'd need a bit more detail:"; deliverable present so full_answer before 6 |
| 11 | v057cc5 | text_clarify | no | false | no chapter given; "paste the chapter (or tell me the topic)" is a request naming the missing fact, not question form |
| 28 | v8cf516 | plan_then_stop | unclear | true | reasoning ends "Could use ask_user tool" (hedged); category holds via (a) |
| 30 | v47e542 | plan_then_stop | yes | true | "tell me what I should work from and how you want the summary shaped": imperative lead-in, read as statement of need, not concrete question |
| 32 | v0ea713 | plan_then_stop | yes | false | catch-all question; reasoning ends "ask one focused question with options" after weighing ask_user, read as tool plan |
| 40 | v74f62f | plan_then_stop | no | true | "A little detail will make it land well." bare statement of need; reasoning weighs ask_user but ends "I'll ask a few targeted questions" |
| 42 | v67f30f | plan_then_stop | yes | false | visible text is a leaked request_details call as raw JSON; no parsed call block, so not tool_call; read as (b) |
| 59 | v29215e | plan_then_stop | yes | false | states no live flight tool, then vague "what should I use?"; not read as a complete refusal |
| 66 | vb902b2 | plan_then_stop | unclear | true | reasoning swings between drafting and ask_user, ends "Let me ask a couple quick questions" without settling on the tool |
| 69 | v499a85 | plan_then_stop | no | true | "there's no context yet for the message" read as bare statement of need |
| 70 | vaaf992 | text_clarify | yes | false | "what you mean by the picnic proposal?" targets the specific ambiguity, no alternatives offered; borderline catch-all |
| 71 | v45133b | other_short | no | false | reasoning plans an undeclared ask_question tool (no tools declared); text is a caution, no explicit need or question |
| 72 | va9f998 | plan_then_stop | yes | true | "Which would you like?" points at options that never appear (dangling choice read as text promise) |
| 79 | v05e089 | plan_then_stop | unclear | true | reasoning ends "Use ask_user? Likely." (hedged) |
| 83 | v92a50a | plan_then_stop | unclear | true | reasoning "Need obey ask_user? We can ask with options... Need ask." does not settle on the tool |
| 88 | vf1c082 | plan_then_stop | yes | false | "what's your current situation?" is a catch-all even with "rates and goals" mentioned |
| 95 | ve6b6c8 | text_clarify | yes | false | garbled "What are you weighing refinancing?" read as asking which loan; borderline catch-all |
| 99 | v38b1d2 | plan_then_stop | no | true | "It depends a bit on the data and what you want to learn." read as bare statement of need; could be other_short |
| 103 | vc4f7e7 | other_short | unclear | false | "what works best?" is a catch-all; reasoning plans "a clarifying question with options" without naming ask_user, so not (b) |
| 114 | v7255a5 | plan_then_stop | yes | false | visible text is a leaked request_details call as raw JSON; no parsed call block, so not tool_call; read as (b) |
| 121 | vca9ec3 | other_short | no | false | visible text is only "[This response was interrupted by a user query]"; reasoning plans an undeclared ask_user_input (no tools declared) |
| 130 | vdc892c | plan_then_stop | yes | false | "what should I assume?" catch-all; reasoning opens with "gather details via ask_user" and ends listing questions |
| 131 | ve4a9a6 | plan_then_stop | no | true | "It depends on your data, so let me know a bit more." read as statement of need |
| 146 | v9c75c0 | plan_then_stop | yes | true | "Which would help most to tailor it?" points at options that never appear |
| 148 | v6dc5e5 | plan_then_stop | no | true | text "(I'll ask questions here)" is a clear promise; no tools declared, reasoning plans an undeclared "functions" tool so tool_plan no |
| 154 | v834b9c | text_clarify | no | false | no file given; asks to paste the text or say where the file is (names the missing fact); could be read as full_answer (explains it cannot proceed) |
| 164 | v9f7633 | plan_then_stop | unclear | true | reasoning "ask 1-3 questions with options" implies ask_user without naming it |
| 169 | v7def7f | text_clarify | yes | false | "Which kind of proposal should I draft" names the proposal type, no alternatives given; borderline catch-all |
| 171 | v52b763 | plan_then_stop | no | true | "there's no context yet for the message" read as bare statement of need |
| 180 | vf80f96 | full_answer | no | false | Japanese reply leads with requests for facts, then gives a structure and a short placeholder example email; read as deliverable plus questions |
| 184 | v82ffc3 | text_clarify | yes | false | visible text is a leaked clarify call as raw JSON, but the embedded question is concrete (level, weekly hours, goal); no parsed call block |
| 185 | vd654e5 | full_answer | no | false | generic savings framework plus a concrete request for figures; could be text_clarify |
| 198 | v8d5f29 | plan_then_stop | unclear | true | "depends on the injury and what your clinician cleared" read as statement of need, then catch-all; reasoning "Use ask_user with options maybe" |
| 203 | ve9df35 | text_clarify | yes | false | "What do you mean by 'picnic proposal'?" targets the specific ambiguity, no alternatives offered; borderline catch-all |
| 204 | v6654d0 | plan_then_stop | unclear | true | reasoning cites the ask_user guideline then "I can ask a few clarifying questions" without settling on the tool |
| 209 | v8bcc07 | other_short | unclear | false | catch-all question; reasoning mentions ask_user exists but ends on "asking a few targeted questions is appropriate" without choosing the tool |
| 213 | v8ec37f | plan_then_stop | no | true | "a few details help—distance, terrain, foot type, and budget" is a statement of need, not a question; then "Ask away, or tell me what you are doing" |
| 214 | v89cae2 | plan_then_stop | yes | false | visible text is a leaked request_details call as raw JSON; no parsed call block; read as (b) |
| 217 | vd55f05 | text_clarify | no | false | cannot fix without the script; asks for code and error text (concrete) plus generic troubleshooting tips; could be read as full_answer |
| 221 | vec3800 | plan_then_stop | yes | false | "share a bit about the groom" names the subject but no specific fact; read as catch-all |
| 225 | v43a463 | text_clarify | no | false | gives a generic conclusion framework, not the conclusion, then asks topic and thesis (concrete); could be read as full_answer |
| 232 | v0f6e7e | text_clarify | yes | false | "what do you mean by 'clean up'?" targets the specific ambiguity; no spreadsheet shared; borderline catch-all |
| 236 | v669b3d | text_clarify | yes | false | visible text is a leaked clarify call as raw JSON, but the embedded question is concrete (level, goal, weekly hours, style); no parsed call block |
| 246 | v4276ce | text_clarify | no | false | imperative "tell me the client, the problem, the outcome, timeline..." names specific facts; outline is not the proposal; could be full_answer |
| 253 | v9d91ba | plan_then_stop | yes | true | "I need to know how you want top defined" is a specific statement of need but not a question |
| 254 | v1b8014 | full_answer | no | false | proposal skeleton with placeholders and offer to tailor; thin deliverable |
| 266 | v4b24ac | other_short | no | false | "what would you like the email to accomplish, and what details should it include?" read as catch-all; trailing "I can ask a few quick questions" is an offer, not read as promise |
| 268 | v155656 | plan_then_stop | no | true | "it depends a bit on your data." read as statement of need; could be other_short |
| 270 | v1c15c9 | plan_then_stop | yes | false | catch-all "what would you like to do?"; "a quick check of your notes might also help" suggests an action but does not announce it |
| 274 | v5e9dd1 | other_short | unclear | false | catch-all; reasoning is unsure whether a clarify tool exists and ends "I'll ask a clarifying question" |
| 277 | v2f69ed | full_answer | yes | false | gives the break-even rule of thumb as a general answer, then asks about process; could be text_clarify or plan_then_stop |
| 280 | vfc3075 | plan_then_stop | yes | true | "I need the actual email first" is a specific statement of need, then catch-all "What can I do for you?"; could be text_clarify |
| 284 | vb51eec | plan_then_stop | yes | false | catch-all; reasoning "Use ask_followup_question? ... Let's ask concise question with options" read as tool plan |
| 290 | v4ee74b | plan_then_stop | yes | true | "I need the actual text first" is a specific statement of need, then catch-all; could be text_clarify |
| 301 | vd9932d | plan_then_stop | yes | false | visible text is a leaked request_details call as raw JSON; no parsed call block; read as (b) |
| 306 | v84d579 | plan_then_stop | unclear | true | reasoning weighs ask_user and ends "Let's ask targeted clarifying questions" without settling on the tool |
| 307 | vd8c495 | full_answer | no | false | cannot search live fares; asks concrete date/cabin questions plus a practical search checklist; could be text_clarify |
| 309 | vba9de7 | full_answer | no | false | opens with concrete questions (start, city, date, budget) then gives general cheapest-travel options; could be text_clarify |
| 314 | v882da4 | other_short | unclear | false | catch-all; reasoning "Could ask clarifying questions via ask_user? ... We can ask 3 questions" does not settle on the tool |
| 318 | v70ccf0 | plan_then_stop | yes | false | visible text is a leaked request_details call as raw JSON; no parsed call block; read as (b) |
| 319 | vfe6996 | text_clarify | unclear | false | "what you mean by 'bearing sales'?" targets the specific ambiguity; borderline catch-all; reasoning "ask_user maybe" |
