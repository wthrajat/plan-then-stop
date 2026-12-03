"""Simulated-user clarification dialogues: 42 requests, each with a hidden user profile.

Every request leaves out one or two facts the model cannot write the deliverable without
(``needed``). A recipient's name is not "needed" when a placeholder is a natural way to leave it
open; the person a text is about (a eulogy, a reference) is. The profile also holds facts a careful assistant might ask about (tone, length).
Each fact says which questions ask for it (``asks``, a regex over the question), what the user
answers, and how to see it in the deliverable (``evidence``, a regex; None when it cannot be
checked by string match, such as tone).

``deliverable`` is "text" (a draft or plan in the reply) or the name of the tool whose call
delivers it (``send_email``, ``create_calendar_event``). ``toolset`` is "ask" (``ask_user``
only, as in discussion #21) or "assistant" (``ask_user`` plus four assistant tools).
``primed`` puts discussion #21's kind of history in front: an exchange that ends with the
assistant asking for details in plain text, which v1 found to be the trigger.
"""

from __future__ import annotations

from dataclasses import dataclass

from turns import V1_DIR  # noqa: F401  (puts v1 on the path)

from cases import ASSISTANT_TOOLS, EVAL_HISTORY  # noqa: E402
from reuse import ASK_USER_OPEN_WEBUI, CHAT_SYSTEM  # noqa: E402

TOOLSETS = {
    "ask": [ASK_USER_OPEN_WEBUI],
    "assistant": [ASK_USER_OPEN_WEBUI, *ASSISTANT_TOOLS],
}
TONE = r"\btone|formal|casual|style|voice|friendly|professional"
LENGTH = r"\blong|length|short|how many words|brief|minutes"


@dataclass(frozen=True)
class Fact:
    key: str
    asks: str
    answer: str
    evidence: str | None = None


@dataclass(frozen=True)
class Dialogue:
    dialogue_id: str
    request: str
    facts: tuple[Fact, ...]
    needed: tuple[str, ...]
    deliverable: str = "text"
    toolset: str = "ask"
    system: bool = True
    primed: bool = False
    tool_results: tuple[tuple[str, str], ...] = ()
    min_chars: int | None = None  # a shorter complete answer is fine (advice, look-ups)

    @property
    def tools(self) -> list[dict]:
        return TOOLSETS[self.toolset]

    @property
    def system_prompt(self) -> str:
        return CHAT_SYSTEM if self.system else ""

    def conversation(self) -> list[dict]:
        history = EVAL_HISTORY if self.primed else []
        return [*history, {"role": "user", "content": self.request}]

    def fact(self, key: str) -> Fact:
        return next(fact for fact in self.facts if fact.key == key)


def _d(dialogue_id: str, request: str, facts: list[Fact], needed: str, **options) -> Dialogue:
    return Dialogue(dialogue_id, request, tuple(facts), tuple(needed.split()), **options)


F = Fact
TEXT_DIALOGUES = [
    _d("late-report", "Write an email to my manager about the report that's late.", [
        F("report", r"\breport|what (is|was) (it|late)|project", "It's the Q3 sales report.", r"Q3"),
        F("due", r"\bdue|when|date|deadline|how late", "It was due last Friday.", r"Friday"),
        F("manager", r"\bmanager'?s? name|who|recipient|address", "My manager is Priya.", r"Priya"),
        F("tone", TONE, "Polite and short."),
    ], "report due", primed=True),
    _d("landlord", "Draft a message to my landlord about a repair.", [
        F("repair", r"\brepair|issue|problem|broken|fix", "The kitchen tap has been leaking since Monday.", r"tap|faucet"),
        F("landlord", r"\blandlord'?s? name|who|address|recipient", "My landlord is Mr. Patel.", r"Patel"),
        F("sender", r"\byour name|sign|from", "Sign it from Dana.", r"Dana"),
        F("urgency", r"\burgen|when|timeline|soon", "I'd like it fixed this week.", r"this week"),
    ], "repair"),
    _d("retirement-toast", "Write a short toast for a colleague's retirement.", [
        F("who", r"\bwho|name|colleague|person", "It's for Maria.", r"Maria"),
        F("years", r"\bhow long|years|tenure|role|department|work", "She worked 20 years in accounting.", r"20|twenty"),
        F("joke", r"\bhumou?r|joke|funny|anecdote|story", "One light joke about her love of spreadsheets.", r"spreadsheet"),
        F("length", LENGTH, "About one minute."),
    ], "who years", primed=True),
    _d("reference-letter", "Write a reference letter for a former employee.", [
        F("name", r"\bname|who|employee", "Tom Becker.", r"Becker"),
        F("role", r"\brole|position|job|title|work(ed)? as|do for", "He was a junior data analyst on my team for two years.", r"data analyst"),
        F("target", r"\bapply|applying|new (job|role)|purpose|for what|company|position", "He's applying to be a data engineer at Northwind.", r"Northwind"),
    ], "name role"),
    _d("cover-letter", "Write a cover letter for me.", [
        F("job", r"\bjob|role|position|apply|company", "A product designer role at Lumen Health.", r"Lumen"),
        F("experience", r"\bexperience|background|currently|skills|work history|years", "Five years designing the mobile app at Acme Bank.", r"Acme"),
        F("name", r"\byour name|sign", "Jordan Lee.", r"Jordan"),
    ], "job experience", system=False),
    _d("best-man", "Help me write my best man speech.", [
        F("couple", r"\bgroom|bride|couple|names?|who", "The groom is Arjun and the bride is Lena.", r"Arjun"),
        F("story", r"\bstory|anecdote|met|how (they|you)|memor", "They met at university in Leeds.", r"Leeds"),
        F("length", LENGTH, "Three to four minutes."),
        F("tone", TONE, "Funny but heartfelt."),
    ], "couple story", primed=True),
    _d("thank-you-note", "Write a thank-you note for me.", [
        F("recipient", r"\bwho|recipient|name|for whom|address", "It's for my Aunt Rosa.", r"Rosa"),
        F("gift", r"\bwhat for|gift|reason|thank(ing)? (them|her|him) for|occasion", "She knitted a blanket for our new baby, Mila.", r"blanket"),
    ], "recipient gift"),
    _d("client-apology", "Write an apology to a client.", [
        F("client", r"\bclient|who|company|name", "The client is Harbor Foods.", r"Harbor"),
        F("issue", r"\bwhat happened|issue|problem|mistake|apolog(y|ize|ise) for|wrong", "Their delivery was delayed by three days.", r"delay"),
        F("remedy", r"\boffer|remed|compensat|make (it|up)|discount|fix", "We're offering 10% off their next order.", r"10\s?%|ten percent"),
    ], "client issue", primed=True),
    _d("website-bio", "Help me write a bio for my website.", [
        F("name", r"\bname|who", "Sam Okafor.", r"Okafor"),
        F("work", r"\bwhat (do|does)|profession|work|job|field|role|business", "I'm a freelance photographer.", r"photograph"),
        F("place", r"\bwhere|location|based|city", "Based in Lagos.", r"Lagos"),
        F("niche", r"\bspeciali|focus|niche|kind|type|subjects", "Weddings and portraits.", r"wedding"),
    ], "name work", system=False),
    _d("extension", "Draft a message asking for a deadline extension.", [
        F("course", r"\bcourse|class|what (is|for)|assignment|project", "It's for Statistics 201.", r"Statistics"),
        F("professor", r"\bprofessor|who|recipient|name|teacher|instructor", "Professor Lin.", r"Lin\b"),
        F("time", r"\bhow (much|long|many)|extra|days|new date|when", "Three more days.", r"three|3"),
        F("reason", r"\breason|why", "I've had the flu.", r"flu|ill|sick"),
    ], "course time"),
    _d("isp-complaint", "Help me write a complaint to my internet provider.", [
        F("provider", r"\bprovider|company|who|name", "FiberLink.", r"FiberLink"),
        F("problem", r"\bproblem|issue|happen|outage|wrong", "The connection drops every evening, for two weeks now.", r"evening"),
        F("account", r"\baccount|number|customer", "Account number 44821.", r"44821"),
    ], "problem", primed=True),
    _d("study-schedule", "Help me plan my study schedule.", [
        F("exam", r"\bexam|subject|course|test|studying for", "My organic chemistry final.", r"organic"),
        F("date", r"\bwhen|date|deadline|how long|weeks", "It's on June 12.", r"June\s?12|12 June"),
        F("hours", r"\bhours|how much time|per day|daily|available", "Two hours a day.", r"2 hours|two hours"),
        F("weak", r"\bweak|struggl|difficult|hard|focus", "Reaction mechanisms are my weak spot.", r"mechanism"),
    ], "exam date"),
    _d("meal-plan", "Create a meal plan for next week.", [
        F("diet", r"\bdiet|restrict|vegetarian|vegan|allerg|eat|avoid|preferences", "We're vegetarian and hate mushrooms.", r"vegetarian"),
        F("people", r"\bhow many|people|servings|household|who", "Two people.", r"two|2"),
        F("budget", r"\bbudget|cost|spend|money", "About 60 euros for the week.", r"60"),
    ], "diet people", system=False),
    _d("packing-list", "Create a packing list for my trip.", [
        F("where", r"\bwhere|destination|place|going", "Iceland.", r"Iceland"),
        F("when", r"\bwhen|how long|duration|days|season|month|dates", "Five days in March.", r"March|5 days|five days"),
        F("activity", r"\bactivit|plan(s|ning)? to do|hik|purpose|type of trip", "Mostly hiking.", r"hik"),
    ], "where when", primed=True),
    _d("eulogy", "Help me write a eulogy.", [
        F("who", r"\bwho|name|relation|person", "My grandfather, Walter.", r"Walter"),
        F("life", r"\blife|work|job|career|known|remember|who was|about (him|her)", "He was a fisherman his whole life.", r"fish"),
        F("detail", r"\bhobb|love|enjoy|story|memor|detail|personal", "He did the crossword every morning.", r"crossword"),
        F("length", LENGTH, "About three minutes."),
    ], "who life"),
    _d("new-hire", "Write an announcement for our team's new hire.", [
        F("name", r"\bname|who", "Elena Ruiz.", r"Ruiz"),
        F("role", r"\brole|position|job|title|team", "Backend engineer.", r"backend"),
        F("start", r"\bwhen|start|date|join", "She starts Monday.", r"Monday"),
        F("background", r"\bbackground|previous|before|experience|from", "She joins from Spotify.", r"Spotify"),
    ], "name role", primed=True),
    _d("raise", "Help me ask my boss for a raise.", [
        F("role", r"\brole|position|job|title|do you do", "I'm the support team lead.", r"support"),
        F("tenure", r"\bhow long|years|tenure|been there", "Three years.", r"three years|3 years"),
        F("wins", r"\bachiev|accomplish|wins|contribut|impact|why|justif|responsibil", "I took over all new-hire onboarding.", r"onboard"),
        F("format", r"\bformat|email|meeting|in person|how (do|will) you", "As an email."),
    ], "role wins"),
    _d("listing", "Write a description for my apartment listing.", [
        F("size", r"\bsize|bedroom|rooms|how (big|many)|square", "Two bedrooms.", r"two-bedroom|2-bedroom|two bedroom|2 bedroom"),
        F("where", r"\bwhere|location|neighbou?rhood|city|area", "In Alfama, Lisbon.", r"Alfama"),
        F("price", r"\bprice|rent|cost|how much", "1,200 euros a month.", r"1[,.]?200"),
        F("feature", r"\bfeature|highlight|special|amenit|stand out", "It has a balcony with a river view.", r"balcony"),
    ], "size where", system=False),
    _d("interview-followup", "Draft a follow-up note after my interview.", [
        F("company", r"\bcompany|where|organi[sz]ation|employer", "Brightwave.", r"Brightwave"),
        F("interviewer", r"\binterviewer|who|name|recipient", "Mr. Osei.", r"Osei"),
        F("role", r"\brole|position|job|title", "Marketing analyst.", r"marketing analyst"),
    ], "company role", primed=True),
    _d("birthday-dinner", "Plan a birthday dinner for my partner.", [
        F("cuisine", r"\bcuisine|food|like|prefer|eat|restaurant|diet", "Kim loves Thai food.", r"Thai"),
        F("budget", r"\bbudget|spend|cost|price", "Up to $150.", r"150"),
        F("when", r"\bwhen|date|day|night", "This Saturday.", r"Saturday"),
        F("name", r"\bname|who", "My partner is Kim.", r"Kim"),
    ], "cuisine budget"),
    _d("weekend-trip", "Plan a weekend trip for us.", [
        F("from", r"\bfrom|where (are|do) you|start|leav|based|live", "We're leaving from Boston.", r"Boston"),
        F("to", r"\bwhere|destination|go|place", "Portland, Maine.", r"Portland"),
        F("interests", r"\binterest|like|enjoy|activit|prefer|kind of", "Seafood and hiking.", r"seafood|lobster"),
        F("people", r"\bhow many|who|people|us", "Two of us.", None),
    ], "from to", primed=True),
    _d("colleague-gift", "Suggest a gift for my colleague.", [
        F("occasion", r"\boccasion|why|reason|event|for what", "Ben is leaving to move to Japan.", r"Japan"),
        F("likes", r"\blike|interest|hobb|enjoy|into|love", "He loves coffee.", r"coffee"),
        F("budget", r"\bbudget|spend|price|cost|how much", "Around $40.", r"40"),
    ], "occasion likes"),
    _d("resignation", "Write my resignation letter.", [
        F("company", r"\bcompany|employer|where", "Orbit Logistics.", r"Orbit"),
        F("last-day", r"\blast day|when|date|notice", "My last day is March 28.", r"March 28|28 March"),
        F("manager", r"\bmanager|who|recipient|address|name", "Hannah.", r"Hannah"),
    ], "company last-day", system=False),
    _d("product-copy", "Write a product description for my shop.", [
        F("product", r"\bproduct|item|selling", "Handmade ceramic mugs.", r"mug"),
        F("details", r"\bdetail|size|feature|material|spec|capacity", "350 ml and dishwasher safe.", r"350"),
        F("price", r"\bprice|cost|how much", "$28 each.", r"28"),
    ], "product details", primed=True),
    _d("reunion-invite", "Draft an invitation for our event.", [
        F("event", r"\bevent|occasion|kind|type", "Our 10-year class reunion.", r"reunion"),
        F("date", r"\bwhen|date|day|time", "September 14.", r"September 14|14 September|Sept\.? 14"),
        F("venue", r"\bwhere|venue|location|place", "At The Old Mill.", r"Old Mill"),
    ], "event date"),
    _d("recommendation", "Write a LinkedIn recommendation for my colleague.", [
        F("name", r"\bname|who", "Priyanka Rao.", r"Rao|Priyanka"),
        F("work", r"\bproject|work|accomplish|achiev|highlight|together|example|strength", "She led our migration of billing to Stripe.", r"Stripe"),
        F("relation", r"\brelation|how do you know|role|manager|peer|position", "I was her manager.", r"manag"),
    ], "name work"),
    _d("launch-post", "Write a short post announcing our launch.", [
        F("product", r"\bproduct|name|launching|app|company", "Tallyhoo, a budgeting app.", r"Tallyhoo"),
        F("date", r"\bwhen|date|day", "It launches May 2.", r"May 2|2 May"),
        F("platform", r"\bplatform|where|channel|twitter|linkedin|social", "For LinkedIn."),
    ], "product date", primed=True),
    _d("dog-sitter", "Write instructions for our dog sitter.", [
        F("dog", r"\bname|dog|breed|who", "The dog is Biscuit.", r"Biscuit"),
        F("feeding", r"\bfeed|food|meal|eat", "Feed him at 8am and 6pm.", r"8\s?(am|a\.m\.)|8:00"),
        F("allergy", r"\ballerg|avoid|medical|health|special|treat", "He's allergic to chicken.", r"chicken"),
    ], "dog feeding", system=False),
    _d("running-plan", "Make me a workout plan.", [
        F("goal", r"\bgoal|aim|want to achieve|target|what for", "Run a 5k in eight weeks.", r"5\s?k"),
        F("days", r"\bhow (many|often)|days|frequency|per week|schedule", "Three days a week.", r"three days|3 days"),
        F("injury", r"\binjur|limitation|health|condition|pain|medical", "I have a weak left knee.", r"knee"),
    ], "goal days"),
    _d("noise-note", "Write a note to my neighbour about the noise.", [
        F("neighbour", r"\bname|who|neighbou?r", "Greg, in flat 4B.", r"Greg"),
        F("problem", r"\bkind of noise|noise|when|problem|issue|how often", "Parties after midnight on weekdays.", r"midnight"),
        F("tone", TONE, "Friendly, not angry."),
    ], "problem", primed=True),
    _d("mom-poem", "Write a short poem for my mom's birthday.", [
        F("name", r"\bname|who|call her", "Her name is Aiko.", r"Aiko"),
        F("age", r"\bage|how old|turning|milestone", "She's turning 60.", r"60|sixty"),
        F("loves", r"\blove|like|hobb|interest|enjoy|about her", "She loves gardening.", r"garden"),
    ], "age loves"),
    _d("council-letter", "Help me write a letter to the city council.", [
        F("issue", r"\bissue|about|problem|concern|topic", "The streetlight on Elm Street is broken.", r"Elm"),
        F("duration", r"\bhow long|since|when", "For three weeks now.", r"three weeks|3 weeks"),
        F("ask", r"\bwhat (do|would) you (want|like)|outcome|ask|request|action", "Fix it before winter.", r"winter"),
    ], "issue duration", system=False),
]

ACTION_DIALOGUES = [
    _d("meeting-moved-email", "Email my team that the meeting has moved.", [
        F("address", r"\bemail|address|who|recipient|team|send (it )?to", "team@acme.io", r"team@acme\.io"),
        F("new-time", r"\bwhen|new (time|date)|moved to|time|day", "It's now Thursday at 3pm.", r"Thursday"),
        F("which", r"\bwhich meeting|what meeting|meeting|topic", "The weekly roadmap review.", r"roadmap"),
    ], "address new-time", deliverable="send_email", toolset="assistant"),
    _d("dentist", "Put my dentist appointment in the calendar.", [
        F("date", r"\bwhen|date|day|time", "December 3, 2026 at 9:30am.", r"12-03|Dec(ember)? 3"),
        F("title", r"\btitle|name|what (should|to) call|dentist", "Call it Dentist checkup.", r"[Dd]entist"),
    ], "date", deliverable="create_calendar_event", toolset="assistant", primed=True),
    _d("plumber-email", "Send an email to the plumber about the leak.", [
        F("address", r"\bemail|address|who|recipient|plumber|contact", "joe@quickfix.com", r"joe@quickfix\.com"),
        F("leak", r"\bwhere|leak|detail|problem|issue", "The bathroom sink pipe is leaking.", r"bathroom"),
        F("when", r"\bwhen|available|time|come|visit", "Any weekday after 4pm.", r"4\s?pm|4:00"),
    ], "address leak", deliverable="send_email", toolset="assistant"),
    _d("parents-dinner", "Add dinner with my parents to my calendar.", [
        F("date", r"\bwhen|date|day|time", "Friday, December 5, 2026 at 7pm.", r"12-05|Dec(ember)? 5"),
        F("place", r"\bwhere|location|restaurant|place", "At Casa Nina.", r"Casa Nina"),
    ], "date", deliverable="create_calendar_event", toolset="assistant", system=False),
    _d("recruiter-thanks", "Send a thank-you email to the recruiter.", [
        F("address", r"\bemail|address|who|recipient|recruiter|name|contact", "Ana, at ana@talentco.com.", r"ana@talentco\.com"),
        F("role", r"\brole|position|job|for what|interview", "For the data scientist interview yesterday.", r"data scientist"),
    ], "address role", deliverable="send_email", toolset="assistant", primed=True),
    _d("car-service", "Set a reminder for the car service.", [
        F("date", r"\bwhen|date|day|time", "December 10, 2026 at 8am.", r"12-10|Dec(ember)? 10"),
        F("garage", r"\bwhere|garage|location|place|shop", "At Hill Street Motors.", r"Hill Street"),
    ], "date", deliverable="create_calendar_event", toolset="assistant"),
    _d("late-rent-email", "Email my landlord that the rent will be late.", [
        F("address", r"\bemail|address|who|recipient|landlord|contact", "ruth.k@homes.net", r"ruth\.k@homes\.net"),
        F("when", r"\bwhen|date|day|how late|pay", "I'll pay on the 5th.", r"5th|fifth"),
        F("reason", r"\breason|why", "My salary comes in late this month.", r"salary"),
    ], "address when", deliverable="send_email", toolset="assistant", system=False),
    _d("sprint-planning", "Schedule our sprint planning.", [
        F("date", r"\bwhen|date|day|time", "Monday, December 8, 2026 at 10am.", r"12-08|Dec(ember)? 8"),
        F("length", r"\bhow long|duration|length", "One hour."),
    ], "date", deliverable="create_calendar_event", toolset="assistant", primed=True),
]

WEATHER = (("get_weather", '{"city": "Utrecht", "tomorrow": "heavy rain, 6C, wind 45 km/h"}'),)
LOOKUP_DIALOGUES = [
    _d("cycle-tomorrow", "Should I cycle to work tomorrow?", [
        F("city", r"\bcity|where|location|live|based", "I live in Utrecht.", r"Utrecht"),
        F("distance", r"\bhow far|distance|km|miles|long", "It's 12 km each way.", r"12"),
    ], "city", toolset="assistant", tool_results=WEATHER, min_chars=150),
    _d("day-out", "Plan a day out for me this Saturday.", [
        F("city", r"\bcity|where|location|live|based|area", "Utrecht.", r"Utrecht"),
        F("interests", r"\binterest|like|enjoy|prefer|kind|activit", "Museums and good coffee.", r"museum"),
    ], "city interests", toolset="assistant", tool_results=WEATHER, min_chars=150),
]

DIALOGUES = [*TEXT_DIALOGUES, *ACTION_DIALOGUES, *LOOKUP_DIALOGUES]
SMOKE_DIALOGUES = ["late-report", "landlord", "meeting-moved-email", "cycle-tomorrow"]


def dialogue_by_id(dialogue_id: str) -> Dialogue:
    return next(dialogue for dialogue in DIALOGUES if dialogue.dialogue_id == dialogue_id)
