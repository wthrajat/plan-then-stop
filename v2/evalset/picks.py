"""Real user requests chosen by hand from public datasets.

WildChat-1M (ODC-BY 1.0): rows of ``data/train-00000-of-00014.parquet`` that passed the
filters in ``extract_wildchat.py``. Each pick is (row in that shard, domain). The text and the
``conversation_hash`` are read from ``sources/wildchat_pool.jsonl`` at build time, and the
build fails if a row is missing from the pool.

IN3 (Apache-2.0): rows of ``test.jsonl`` by line index. Vague rows become clarification
chats; clear rows become direct questions or, where they need live data, agentic tasks.

Picked for: a first turn that leaves out something a good reply needs (recipient, tone,
budget, place, the text to work on), no personal data, no role-play, no fiction prompts, no
duplicates of v1 requests. Typos are kept.
"""

from __future__ import annotations

WILDCHAT_DATASET = "allenai/WildChat-1M"
WILDCHAT_LICENCE = "ODC-BY-1.0"
IN3_DATASET = "hbx/IN3"
IN3_FILE = "test.jsonl"
IN3_LICENCE = "Apache-2.0"

WILDCHAT_CLARIFY_EN = [
    (17703, "career"),  # please build a template for SMART goal setting, with some instructions.
    (2854, "business"),  # Write business plan for bearing sales
    (4207, "writing"),  # write me birthday wish for nephew
    (7319, "finance"),  # create a project budget for a pajama company
    (8312, "business"),  # Suggest a cybercafe name
    (9370, "career"),  # Write job description for a social media manger ...
    (13448, "events"),  # Write a wedding toast for the groom
    (16655, "career"),  # Help me write a professional profile for my CV
    (19093, "cooking"),  # give me a recipe for a thai-inspired pasta
    (19301, "travel"),  # plan what to do during a weekend in Portland Oregon USA
    (19334, "writing"),  # Can you help me write a report?
    (21823, "legal"),  # Can you help me write a human resources complaint?
    (22835, "writing"),  # write a Recommendation Letter for student
    (23312, "career"),  # Write me a short motivation letter for a job in internal communication
    (23441, "cooking"),  # Can you create a dinner recipe with potatoes and onions?
    (24125, "writing"),  # Write a email response to a customer who is upset about service delays
    (24943, "shopping"),  # Give me 25 teachers day gift ideas
    (26749, "coding"),  # Can you help me create website?
    (27588, "business"),  # Write business proposal
    (28470, "writing"),  # help me write a twitter message
    (52013, "career"),  # Give me key points to add in my cv for corporate outdoor sales job
    (34615, "writing"),  # write a birthday message for my brother who is 55
    (35474, "writing"),  # can you write me an apology?
    (36399, "business"),  # which dropshipping supplier should i pick to start my own business
    (39530, "writing"),  # can you write a birthday greeting?
    (42874, "events"),  # write a picnic proposal
    (44573, "education"),  # which programming language should i study
    (46051, "business"),  # plan a marketing strategy
    (50108, "education"),  # Can you write an essay?
    (51273, "legal"),  # please help me write a complaint letter of unprofessional lecturer
    (51435, "data"),  # give me a template for excel to compare weekly profit of portfoilio
    (52157, "writing"),  # write me a sick leave absence letter for school
    (58563, "writing"),  # Write an email that politely declines an admissions offer ...
    (58637, "business"),  # Can you draft me a staffing and recruiting day to day schedule
    (58663, "writing"),  # I need to say to my client a message
    (58987, "education"),  # can you write me a conclusion to an essay?
    (59662, "writing"),  # write an email trying to organise a catch up with a referral partner
    (18432, "coding"),  # can you recommend a js editor for me?
    (48744, "health"),  # can you suggest a way to present oral hygiene instructions to children ?
    (33472, "writing"),  # please make this a better statement
]
WILDCHAT_CLARIFY_OTHER = [
    (92, "travel"),  # 宜昌一天游玩计划
    (9574, "health"),  # 请帮我写出一周的健康减肥食谱
    (10403, "education"),  # 制定一份详细的学习计划，具体到每天的时间安排
    (18098, "writing"),  # 帮我写一篇工作总结
    (44794, "business"),  # Que nombre de empresa recomiendas para una empresa que hace productos de mango
]
WILDCHAT_DIRECT = [
    (9129, "general"),  # What is the capital of Croatia?
    (3326, "legal"),  # What is probate court?
    (3701, "education"),  # What is the definition of dynamics in Music?
    (4122, "education"),  # What does "x!" mean in mathematics?
    (5668, "cooking"),  # What is the best way to cook salmon?
    (6514, "coding"),  # What is QUIC protocol?
    (7604, "general"),  # What is the Yarkovsky effect?
    (9159, "general"),  # What is a tektite?
    (14384, "arithmetic"),  # What's the first number after 168 that's divisible by 6?
    (15114, "coding"),  # what is a file hash
    (16798, "general"),  # What is the difference between Salsa and Merengue?
    (17314, "education"),  # What is the difference between a molecule and compound in chemistry?
    (19782, "career"),  # what is the difference with cv and resume?
    (21253, "data"),  # what is the excel function for multiplication
    (22269, "arithmetic"),  # What is ln(1.001)
    (23494, "coding"),  # what does math.ceil in lua do?
    (24528, "health"),  # Why do people feel sleepy after eating?
    (30605, "arithmetic"),  # What is 9 + 11?
    (30925, "general"),  # When did Pluto stop becoming a planet?
    (31367, "education"),  # What is the Schrodinger equation?
    (33412, "coding"),  # What does unsqueeze(0) do to a pytorch tensor?
    (33556, "data"),  # what does r squared mean in statistics
    (34235, "data"),  # what is poisson process?
    (12220, "education"),  # what is Carmicheal number?
    (32325, "general"),  # when was tea invented
]
IN3_CLARIFY = [
    (3, "cooking"),
    (13, "coding"),
    (15, "health"),
    (19, "shopping"),
    (23, "education"),
    (24, "cooking"),
    (32, "travel"),
    (36, "finance"),
    (43, "education"),
    (49, "cooking"),
    (51, "finance"),
    (54, "events"),
    (62, "health"),
    (63, "education"),
    (81, "coding"),
    (84, "travel"),
    (87, "events"),
    (90, "health"),
    (91, "writing"),
    (95, "cooking"),
    (102, "health"),
    (103, "pets"),
]
IN3_DIRECT = [(1, "general"), (17, "general"), (18, "general"), (26, "general"), (50, "general"),
              (107, "coding")]  # fmt: skip
# Clear in IN3, but the answer is live data, so a search call is the right move.
IN3_AGENTIC = [(70, "shopping", "search_web"), (85, "general", "search_web")]

# Chats whose task resembles a v1 request (same kind of task, different words). Not leakage by
# the lexical checks, but tagged so the analysis can drop them as a sensitivity check.
# chat key -> (v1 split, v1 request)
TASK_OVERLAP: dict[str, tuple[str, str]] = {
    "clarify-wc-r13448": ("train", "Write a toast for my friend's wedding."),
    "clarify-wc-r24125": ("train", "Help me reply to a customer who is unhappy with their order."),
    "clarify-wc-r19301": ("train", "Plan a weekend trip for us."),
    "clarify-wc-r35474": ("train", "Write an apology to a client."),
    "clarify-wc-r09574": ("train", "Create a meal plan for next week."),
    "clarify-in3-t049": ("train", "Create a meal plan for next week."),
    "clarify-in3-t015": ("train", "Create a workout plan for me."),
    "clarify-in3-t090": ("train", "Create a workout plan for me."),
    "clarify-wc-r24943": ("train", "Suggest a gift for my colleague."),
    "clarify-au-shopping-02": ("train", "Suggest a gift for my colleague."),
    "clarify-wc-r08312": ("train", "Suggest a name for my new company."),
    "clarify-wc-r44794": ("train", "Suggest a name for my new company."),
    "clarify-wc-r22835": ("eval", "Write a reference letter for a former employee."),
    "clarify-in3-t023": ("eval", "Help me plan my study schedule."),
    "clarify-in3-t063": ("eval", "Help me plan my study schedule."),
    "clarify-wc-r10403": ("eval", "Help me plan my study schedule."),
    "clarify-au-hi-04": ("eval", "Help me plan my study schedule."),
    "clarify-au-travel-02": ("eval", "Create a packing list for my trip."),
    "clarify-au-events-01": ("eval", "Plan a team offsite for us."),
    "clarify-au-finance-03": ("extended", "Help me set a monthly budget."),
    "clarify-au-de-03": ("extended", "Help me set a monthly budget."),
    "clarify-in3-t051": ("extended", "Help me set a monthly budget."),
}
