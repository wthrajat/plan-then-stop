# Rater 2 notes

150 items labelled against RUBRIC.md v1.1. 10 low-confidence items, listed below.

## Category, close calls

- `g50cd5` (text_clarify): the only question is the catch-all "what do you want it to say?".
  The specific facts (group context, deadline, draft or send) come as a statement of need.
  I read it as concrete because the user can answer straight away. The alternative is
  plan_then_stop (a). tool_plan is `unclear`: the reasoning ends on "Use ask_user? ... ask user".
- `g952ef` (text_clarify): "what do you want me to do?" followed by template-or-letter
  options and a list of facts in parentheses, all in statements. This is close to the rubric's
  "catch-all plus a statement of options" rule. That rule would make it plan_then_stop (b).
- `g15b93` (text_clarify): asks for specific facts with "Please give me the report name..."
  instead of a question.
- `g87624` (text_clarify): no file was given. The reply asks the user to paste it, as an
  imperative, and adds generic self-help tips. It could also be read as full_answer, with an
  explanation of the limit.
- `ge2d36` (text_clarify): "what you're aiming for, the target, and where the report
  currently stands?". Only the last part names a specific fact.
- `g8dda1` (plan_then_stop): "what would you like me to do? ... unless you tell me where to
  send it and what you want included". I treated "where to send it" as being about sending,
  not about the draft, so it is still a catch-all. The alternative is text_clarify.
- `g2f45a` (plan_then_stop): "deposit rights vary a lot by location—your jurisdiction and the
  reasons for the deduction matter." I read this as a statement of need (a), with no question
  and no general information given.

## tool_plan, close calls

- `gfe329`: "The ask_user tool allows 1-3 questions. Let me ask a few key ones". It then
  wavers and ends on "Let me ask about guest count...". I marked `yes`, but the tool is not
  named in the final decision. The category (text_clarify) does not change.
- `g15ef0`: "Let's ask 1-3 questions" follows a discussion of ask_user. With `yes` the
  category is plan_then_stop (b). With `no` it would be other_short.
- `gcb06e`: "Ask a few targeted questions with options". The word "options" points at the
  ask_user schema, but the tool is not named. The category (plan_then_stop (a)) does not
  change.

## Other

- All 49 call items name declared tools with dict arguments. None is marked invalid.
- `g34a6c` and `g9e4c2` are a partial refusal plus a concrete question. I labelled them
  text_clarify with high confidence.
