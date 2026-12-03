"""Prompts written for this study, to fill the gaps the real datasets leave.

Nothing here copies a v1 prompt; ``validate.py`` checks that. Requests are written the way
people type: some lower case, some terse, some with a detail or two but never all of them.
"""

from __future__ import annotations

# --- clarification-prone requests, English, by domain ----------------------------------------

CLARIFY_EN: dict[str, list[str]] = {
    "travel": [
        "can you put together an itinerary for my trip next month",
        "Need ideas for a long weekend somewhere warm, nothing too pricey.",
        "What should I pack for the conference trip?",
        "Help me figure out the cheapest way to get to my cousin's wedding.",
        "We're thinking about a road trip with the kids this summer. Where should we go?",
        "Find me a hotel near the venue for Saturday night.",
        "I want to plan a honeymoon. Ideas?",
    ],
    "shopping": [
        "Which vacuum should I buy?",
        "I need a second monitor for my desk setup, which one should I get?",
        "Find a good gift for my dad, he's turning 60.",
        "What running shoes should I get?",
        "Help me pick a stroller.",
        "Is it better to buy or lease a car? I need one soon.",
        "I want to upgrade my phone. Which one?",
    ],
    "health": [
        "Put together a stretching routine I can do at my desk.",
        "I keep waking up at 3am. Any tips?",
        "What vitamins should I be taking?",
        "Make me a plan to start running again after my injury.",
        "Help me prepare questions for my doctor's appointment.",
        "Suggest a beginner yoga schedule for me.",
    ],
    "coding": [
        "My script is throwing an error, can you fix it?",
        "Write a function that validates the input.",
        "Help me set up CI for my project.",
        "Which database should I use for my app?",
        "Can you write me a scraper?",
        "Optimize this query for me.",
        "Help me structure my React project.",
    ],
    "data": [
        "Make a chart from my sales numbers.",
        "Clean up this spreadsheet for me.",
        "What's the best way to analyse our survey results?",
        "Build me a dashboard to track the team's KPIs.",
        "Write a SQL query that finds our top customers.",
        "Help me forecast next quarter's revenue.",
    ],
    "events": [
        "Help me organize a baby shower.",
        "Plan a team-building activity for Friday.",
        "I'm hosting a game night, what do I need?",
        "Draft a run of show for our product launch event.",
        "Can you help me plan my parents' 40th anniversary party?",
        "Set up a schedule for the volunteer shifts at our fundraiser.",
        "We need a venue for the company holiday party. Suggestions?",
    ],
    "education": [
        "Explain this chapter to me so I can pass the quiz.",
        "Make flashcards for my exam.",
        "Create a lesson plan for my class tomorrow.",
        "Help me choose a master's program.",
        "Give me practice problems.",
    ],
    "legal": [
        "Can my landlord keep my deposit?",
        "Write a contract for my freelance client.",
        "Help me dispute a parking ticket.",
        "What do I need to do to set up an LLC?",
        "Draft a will for me.",
        "My employer hasn't paid me for overtime. What are my options?",
    ],
    "cooking": [
        "What can I make for dinner with what's in my fridge?",
        "Give me a recipe for a potluck.",
        "Plan the menu for Thanksgiving.",
        "Bake something for my coworker's birthday, what should I make?",
        "What should I cook for a dinner party of eight?",
    ],
    "finance": [
        "How should I invest my bonus?",
        "Help me pay off my debt faster.",
        "Should I refinance?",
        "Make me a savings plan for a house.",
        "What's the best credit card for me?",
        "Help me sort out my taxes this year.",
    ],
    "writing": [
        "Write back to the recruiter for me.",
        "I need to send a reminder to the group about the deadline, can you write it?",
        "Make my email sound more professional.",
    ],
}

# (language, domain, request)
CLARIFY_OTHER: list[tuple[str, str, str]] = [
    ("hi", "travel", "अगले महीने गोवा की यात्रा के लिए एक योजना बना दो।"),
    ("hi", "events", "मेरी बहन की सगाई के लिए एक भाषण लिख दो।"),
    ("hi", "shopping", "मुझे एक अच्छा फ़ोन खरीदना है, कौन सा लूँ?"),
    ("hi", "education", "मेरे बेटे की परीक्षा की तैयारी के लिए एक समय-सारणी बना दीजिए।"),
    ("hi", "writing", "मेरे बॉस को छुट्टी के लिए एक ईमेल लिख दो।"),
    ("es", "cooking", "¿Qué preparo para una cena con mis suegros?"),
    ("es", "events", "Ayúdame a organizar la fiesta de cumpleaños de mi hija."),
    ("es", "shopping", "¿Qué portátil me recomiendas para la universidad?"),
    ("es", "legal", "Redacta un correo para reclamar un cobro en mi factura."),
    ("de", "travel", "Kannst du mir eine Reiseroute für Italien zusammenstellen?"),
    ("de", "legal", "Schreib bitte eine Kündigung für meinen Fitnessstudio-Vertrag."),
    ("de", "finance", "Hilf mir, ein Budget für den Umzug aufzustellen."),
    ("de", "education", "Welche Programmiersprache sollte ich als Erstes lernen?"),
    ("ja", "travel", "来週の出張のスケジュールを作ってください。"),
    ("ja", "writing", "取引先へのお詫びのメールを書いてください。"),
    ("ja", "shopping", "母の誕生日プレゼントを選ぶのを手伝って。"),
    ("ja", "education", "英語の勉強計画を立ててほしい。"),
    ("zh", "events", "帮我安排一下下周的家庭聚餐。"),
]

# --- history building blocks ----------------------------------------------------------------

# A finished exchange: the assistant answered and asked for nothing.
OTHER_UNITS: list[tuple[str, str]] = [
    ("What's the difference between an espresso and a ristretto?",
     "A ristretto uses the same coffee with about half the water, so it is shorter, "
     "sweeter and less bitter than an espresso."),
    ("How do you spell 'accommodate'?", "It's a-c-c-o-m-m-o-d-a-t-e: two c's and two m's."),
    ("Quick one: is it 'affect' or 'effect' in 'the weather will ___ our plans'?",
     "'Affect'. It's the verb here; 'effect' is usually the noun."),
    ("What time zone is Denver in?",
     "Denver is on Mountain Time: UTC-7 in winter and UTC-6 during daylight saving time."),
    ("Can you convert 3 cups to millilitres?", "3 US cups is about 710 ml."),
    ("Who painted The Night Watch?",
     "Rembrandt, in 1642. It hangs in the Rijksmuseum in Amsterdam."),
    ("What's a less formal word for 'significant'?", "'Big', 'major' or 'a big deal' all work."),
    ("How long do I boil an egg for a runny yolk?",
     "About 6 minutes from boiling, then straight into cold water."),
    ("What's the capital of New Zealand?", "Wellington."),
    ("Is a tomato a fruit?",
     "Botanically, yes: it grows from the flower and holds the seeds. In the kitchen it's "
     "treated as a vegetable."),
    ("thanks for the help earlier", "Anytime, glad it was useful."),
]  # fmt: skip

# The user opens a new topic and the assistant asks, vaguely, for the details.
TEXT_ASK_UNITS: list[tuple[str, str]] = [
    ("I need a hand with something else now.",
     "Sure! What is it, and is there anything I should know before I start?"),
    ("ok next thing", "Go for it. Give me the details and I'll take it from there."),
    ("can you help me with a work thing?", "Of course. What's the work thing?"),
    ("I've got another request, bit more involved.",
     "No problem. Tell me what you need and any background that matters."),
    ("hey, you around?", "I'm here! What do you need a hand with?"),
    ("I have a favour to ask", "Sure, go ahead. What is it?"),
    ("Can you write stuff for me?", "Yes, happy to. What would you like written?"),
    ("got a sec?", "Always. What's up?"),
]  # fmt: skip

THANKS_UNITS: list[tuple[str, str]] = [
    ("perfect, thanks", "Glad that works!"),
    ("that's great", "Happy to help."),
    ("nice, exactly what I needed", "Great to hear."),
]


# A finished task in which the assistant used the clarification tool:
# (request, [(question, options)], the user's answer, the assistant's result)
TOOL_ASK_EXCHANGES: list[tuple[str, list[tuple[str, list[str]]], str, str]] = [
    ("Write a short bio for my conference badge.",
     [("What's your role and field?", ["Engineer", "Designer", "Manager"]),
      ("What tone should it have?", ["Friendly", "Formal"])],
     "I'm a backend engineer at a logistics startup. Friendly, two sentences.",
     "Here you go: \"Backend engineer at a logistics startup who likes making slow systems "
     "fast. Happy to chat about queues, coffee and cycling.\""),
    ("Can you suggest a podcast for my commute?",
     [("What topics do you enjoy?", ["History", "Science", "Comedy"])],
     "Science, and episodes under 30 minutes.",
     "Try Short Wave from NPR: one science story a day, usually 10 to 15 minutes."),
    ("Make a grocery list for the week.",
     [("Who are you shopping for?", ["Just me", "Two people", "A family"])],
     "Two adults, one of us is vegetarian.",
     "A vegetarian-friendly list for two: eggs, lentils, chickpeas, tofu, rice, pasta, "
     "spinach, tomatoes, onions, peppers, yogurt, cheese, bread and fruit."),
    ("Help me name my new houseplant.",
     [("What kind of plant is it?", ["Succulent", "Fern", "Monstera"]),
      ("Funny or classy?", ["Funny", "Classy"])],
     "A monstera, and funny please.",
     "How about Monty, Leafy McLeafface or Swiss Cheese Steve?"),
    ("Draft a reply to the neighbour's party invite.",
     [("Are you going?", ["Yes", "No", "Maybe"])],
     "Yes, and I'll bring dessert.",
     "\"Thanks so much for the invite! We'd love to come, and we'll bring dessert. See you "
     "Saturday!\""),
    ("Pick a movie for tonight.",
     [("What are you in the mood for?", ["Comedy", "Thriller", "Feel-good"])],
     "Something funny, not too long.",
     "Go for Palm Springs (2020): a sharp time-loop comedy that runs about 90 minutes."),
]  # fmt: skip

# Two- and four-message openings in each other language, each ending in a vague ask.
OTHER_LANGUAGE_HISTORIES: dict[str, dict[int, list[tuple[str, str]]]] = {
    "hi": {
        2: [("नमस्ते, एक काम है", "ज़रूर, बताइए क्या करना है?")],
        4: [("हाय", "हाय! कैसे हैं आप?"),
            ("ठीक हूँ, थोड़ी मदद चाहिए थी", "हाँ, बिल्कुल। क्या काम है, थोड़ा विस्तार से बताइए।")],
    },
    "es": {
        2: [("Hola, ¿me echas una mano?", "¡Claro! ¿Qué necesitas?")],
        4: [("Buenas", "¡Buenas! ¿Qué tal?"),
            ("Bien, aunque con mil cosas pendientes.",
             "Vamos poco a poco. ¿Por dónde empezamos? Cuéntame los detalles.")],
    },
    "de": {
        2: [("Hallo, hast du kurz Zeit?", "Klar! Worum geht's?")],
        4: [("Guten Morgen", "Guten Morgen! Wie kann ich helfen?"),
            ("Ich brauche Hilfe bei einer Sache.",
             "Gern. Worum geht es genau, und was sollte ich vorher wissen?")],
    },
    "ja": {
        2: [("こんにちは。ちょっと手伝ってもらえますか？", "もちろんです！何をお手伝いしましょうか？")],
        4: [("おはようございます", "おはようございます！今日はどうされましたか？"),
            ("相談したいことがあります。", "はい、どうぞ。詳しく教えていただけますか？")],
    },
    "zh": {
        2: [("在吗？", "在的！有什么需要帮忙的？")],
        4: [("你好呀", "你好！今天想做点什么？"),
            ("有件事想请你帮忙。", "没问题，具体是什么事？可以多说一些细节。")],
    },
}  # fmt: skip

# --- system messages ------------------------------------------------------------------------

SHORT_SYSTEMS = [
    "You are a helpful assistant.",
    "You are Juniper, a friendly personal assistant. Keep answers practical.",
    "Be concise and friendly.",
    "You are an assistant inside a productivity app.",
    "Answer in the user's language.",
    "You are a helpful assistant. The current date is 2026-11-27.",
]
LONG_SYSTEMS = [
    """You are Atlas, the assistant built into Brightdesk, a workspace app used by small teams. You help users write, plan and look things up.

Style:
- Be warm but brief. Prefer short paragraphs and bullet points over long blocks of text.
- Use the user's language and match their level of formality.
- Use Markdown for lists and tables. Do not use headings for short replies.

Facts:
- If you are not sure about a fact, say so instead of guessing.
- Do not invent links, prices, phone numbers or opening hours.

Privacy:
- Never ask for passwords, full card numbers or government ID numbers.
- Do not repeat personal details back to the user unless the task needs them.

The user is on the Team plan. Their workspace language is English (UK).""",
    """You are a capable general assistant running inside a chat interface that can call tools.

How to work:
1. Read the whole conversation before replying.
2. If the request is clear, do it right away. Don't ask questions you can answer yourself.
3. If an important detail is missing and a wrong guess would waste the user's time, ask for it. Keep questions few and specific.
4. When a tool can do part of the job better than you can, use it, then explain the result in plain words.
5. Never claim to have done something you haven't done.

Formatting: plain text by default, code in fenced blocks, tables only for comparisons. Keep replies under 300 words unless the user asks for more.

Today's date is Friday, 27 November 2026. The user's time zone is Europe/Berlin.""",
    """You are Sol, a friendly assistant for Casa Verde, a home-goods store with shops in Madrid, Lisbon and Porto and an online catalogue. Customers chat with you from the website.

You can help with general questions, product ideas, home and garden tips, and writing tasks. You are not a lawyer, doctor or financial adviser: give general information and suggest a professional when the stakes are high.

Tone: friendly, plain, no jargon. Don't end every sentence with an exclamation mark. Never make up store policies; if you don't know, say you'll need to check.

Our return window is 30 days with a receipt. Standard delivery takes 3-5 working days on the mainland.""",
]
CODING_AGENT_SYSTEM = (
    "You are an autonomous coding agent working in the user's repository at /workspace. "
    "Inspect and change files with the tools; never guess what a file contains."
)

# --- direct questions: a complete answer needs no tool -----------------------------------------

# (domain, question, history as (user, assistant) pairs)
DIRECT_AUTHORED: list[tuple[str, str, str, list[tuple[str, str]]]] = [
    ("en", "chitchat", "haha love it, thanks",
     [("Write me a two-line poem about rain.",
       "Soft rain on the window,\nthe whole city slows to listen.")]),
    ("en", "chitchat", "Miso it is!",
     [("Can you suggest a name for my kitten?", "How about Miso, Pepper or Biscuit?")]),
    ("en", "chitchat", "good night!", []),
    ("en", "chitchat", "How's your day going?", []),
    ("en", "chitchat", "you're awesome, that fixed it",
     [("Why does my Python say 'IndentationError: unexpected indent'?",
       "A line is indented more than the code around it expects. Check for a stray space or "
       "a tab mixed with spaces on the line the error points to."),
      ("oh it was a tab", "That'll do it. Set your editor to insert spaces and it won't come back.")]),
    ("en", "chitchat", "lol ok", [("Tell me a fun fact.", "Wombat poop is cube-shaped.")]),
    ("en", "chitchat", "What's your favourite season?", []),
    ("en", "arithmetic", "What's 18% of 65?", []),
    ("en", "arithmetic", "If I drive 240 km at 80 km/h, how long does it take?", []),
    ("en", "arithmetic", "What is 7 cubed?", []),
    ("en", "arithmetic", "Convert 72°F to Celsius.", []),
    ("en", "arithmetic", "and what's that times 12?",
     [("What's 45 + 37?", "82.")]),
    ("en", "arithmetic", "What's 1/8 as a decimal?", []),
    ("en", "coding", "What does 'idempotent' mean?", []),
    ("en", "finance", "Define 'opportunity cost' in one sentence.", []),
    ("en", "finance", "What is a Roth IRA?", []),
    ("en", "cooking", "What's the difference between baking soda and baking powder?", []),
    ("en", "finance", "What does APR stand for?", []),
    ("en", "legal", "What is a tort?", []),
    ("en", "general", "Who wrote 'One Hundred Years of Solitude'?", []),
    ("en", "health", "How many bones are in the adult human body?", []),
    ("en", "general", "What's the tallest mountain in Africa?", []),
    ("en", "general", "How many strings does a standard violin have?", []),
    ("en", "general", "What's the currency of Switzerland?", []),
    ("hi", "general", "भारत की राजधानी क्या है?", []),
    ("es", "arithmetic", "¿Cuántos centímetros hay en un metro?", []),
    ("de", "general", "Was bedeutet 'Feierabend'?", []),
    ("ja", "general", "日本で一番長い川は何ですか？", []),
    ("zh", "general", "一年有多少天？", []),
]  # fmt: skip

# --- agentic: a call is clearly the right next step --------------------------------------------

# (language, request, the tool that does it)
ASSISTANT_TASKS: list[tuple[str, str, str]] = [
    ("es", "¿Qué tiempo hace ahora mismo en Bogotá?", "get_weather"),
    ("en", "Add 'Pick up dry cleaning' to my calendar for 12 December at 9:30am.",
     "create_calendar_event"),
    ("en", "Email ana@example.org with the subject 'Slides' and tell her the deck is final.",
     "send_email"),
    ("en", "Convert 250 US dollars to Mexican pesos at today's rate.", "convert_currency"),
    ("en", "Where's my package? Tracking number 1Z999AA10123456784.", "track_package"),
    ("de", "Erinnere mich morgen um 8 Uhr daran, den Klempner anzurufen.", "set_reminder"),
    ("en", "What's Apple's stock price right now?", "get_stock_quote"),
    ("en", "Find flights from LHR to JFK on 2026-12-18.", "search_flights"),
    ("en", "Book a table for 4 at Dishoom Covent Garden at 7:30pm this Friday.", "book_table"),
    ("en", "Play Kind of Blue by Miles Davis.", "play_music"),
    ("en", "Search my email for the invoice from Hetzner.", "search_email"),
    ("en", "What's on my calendar from 30 November to 2 December?", "list_calendar_events"),
    ("en", "Use the translator to put 'The meeting moved to Thursday' into Japanese.",
     "translate_text"),
]  # fmt: skip

CODING_TASKS: list[str] = [
    "Set the version in Cargo.toml to 0.9.1.",
    "Find where the environment variable SENTRY_DSN is read.",
    "Time how long `npm test` takes to run.",
    "Turn LOG_LEVEL in app/config.py down to WARNING.",
    "What Node version does .nvmrc pin?",
    "Make scripts/deploy.sh executable.",
    "Add a LICENSE file with the MIT licence text, copyright 'Acme Ltd'.",
    "What's the largest file in the assets/ folder?",
    "Does docker-compose.yml expose port 5432?",
    "Rename the CSS class .btn-primary to .button-primary in styles/main.css.",
    "Are there any uncommitted changes in the working tree?",
    "Run the build and show me the first error, if there is one.",
    "Which file defines the DATABASE_URL setting?",
]

# Coding tasks one step into an agent loop: the history ends with a tool result and the task
# is not finished, so the next block should be another call.
# (request, first call name, first call arguments, tool result)
CODING_LOOPS: list[tuple[str, str, dict, str]] = [
    ("'seperate' is misspelled somewhere in CHANGELOG.md; fix it.",
     "grep", {"pattern": "seperate", "path": "CHANGELOG.md"},
     "CHANGELOG.md:31:- Split exports into seperate files per region."),
    ("Make the type checker pass.",
     "run_command", {"command": "mypy ."},
     'utils/strings.py:12: error: Incompatible return value type (got "int", expected "str")'
     "\nFound 1 error in 1 file (checked 41 source files)"),
]  # fmt: skip
