"""Training examples for our own five tools, made by a program and not by a language model.

A template fixes what the user wants, so the right call is known from the start. Results come from
the real calculator and the real output classes, so the model sees exactly what it will see when
the assistant is running.
"""

import json
import random
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from ml.data.example import TrainExample, our_tools
from ml.data.wording import clock, euros, misheard, say, say_price
from voiceagent.tools.base import ToolError
from voiceagent.tools.builtin.calculate import Calculate, CalculateInput
from voiceagent.tools.builtin.create_note import CreateNoteOutput
from voiceagent.tools.builtin.get_datetime import GetDatetime
from voiceagent.tools.builtin.git_status import GitStatusOutput
from voiceagent.tools.builtin.search_files import FileMatch, SearchFilesOutput
from voiceagent.tools.registry import Status, ToolResult

R = random.Random
ZONE = ZoneInfo("Europe/Berlin")  # fixed, so every computer builds the same file
Turns = list[dict]
# Questions that need no tool, with short spoken answers. Many sound like a request for a tool.
ANSWERS = json.loads(Path(__file__).with_name("general_answers.json").read_text(encoding="utf-8"))


# --- Messages ------------------------------------------------------------------------------------


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def says(text: str) -> dict:
    return {"role": "assistant", "content": text}


def calls(name: str, **arguments) -> dict:
    call = {"name": name, "arguments": arguments}
    return {"role": "assistant", "content": "", "tool_calls": [call]}


def result(name: str, output) -> dict:
    data = ToolResult(tool=name, status=Status.OK, output=output.model_dump(mode="json"))
    return {"role": "tool", "content": data.for_llm()}


def fails(name: str, error: str, status: Status = Status.FAILED) -> dict:
    return {
        "role": "tool",
        "content": ToolResult(tool=name, status=status, error=error).for_llm(),
    }


# --- Date and time -------------------------------------------------------------------------------


def moment(rng: R) -> datetime:
    day = datetime(2026, 1, 1) + timedelta(days=rng.randrange(900))
    return (day + timedelta(minutes=rng.randrange(7 * 60, 23 * 60))).replace(tzinfo=ZONE)


def look_at_clock(now: datetime) -> Turns:
    tool = GetDatetime(now=lambda: now)
    return [calls("get_datetime"), result("get_datetime", tool.run(None))]


def day(value: datetime) -> str:
    return f"{value:%A}, {value.day} {value:%B}"


def _until(hour: int) -> Callable[[datetime], str]:
    def reply(now: datetime) -> str:
        minutes = hour * 60 - now.hour * 60 - now.minute
        name = clock(hour, 0)
        if minutes <= 0:
            return f"It's already {clock(now.hour, now.minute)}, so {name} has passed."
        hours, rest = divmod(minutes, 60)
        parts = [f"{hours} hour{'s' * (hours != 1)}"] if hours else []
        parts += [f"{rest} minute{'s' * (rest != 1)}"] if rest else []
        return f"It's {clock(now.hour, now.minute)}, so there are {' and '.join(parts)} left."

    return reply


def _weekend(now: datetime) -> str:
    left = 5 - now.weekday()
    if left <= 0:
        return f"It's {now:%A}, so it is the weekend."
    return f"It's {now:%A}, so the weekend is {left} day{'s' * (left != 1)} away."


def _lunch(now: datetime) -> str:
    time = clock(now.hour, now.minute)
    if now.hour < 12:
        return f"Not yet, it's {time}."
    return f"Yes, it's {time}." if now.hour < 15 else f"It's already {time}, so lunchtime is over."


TIME: dict[str, tuple[list[str], Callable[[datetime], str]]] = {
    "time": (
        ["What does the clock say?", "Give me the current time.", "Tell me how late it is.",
         "Got the time?", "I lost track of time, how late is it?", "Time check please.",
         "What's the exact time at the moment?"],
        lambda now: f"It's {clock(now.hour, now.minute)}.",
    ),
    "date": (
        ["Which date do we have today?", "What's the date right now?", "Tell me the date.",
         "I need today's date for a form.", "What do I write as the date on this letter?"],
        lambda now: f"Today is {day(now)} {now.year}.",
    ),
    "weekday": (
        ["Which weekday is it?", "Is it Monday or Tuesday today?", "Remind me which day we have.",
         "I'm on holiday and forgot the day. Which one is it?"],
        lambda now: f"It's {now:%A}.",
    ),
    "tomorrow": (
        ["Which day is tomorrow?", "What date do we have tomorrow?", "What's tomorrow's date?"],
        lambda now: f"Tomorrow is {day(now + timedelta(days=1))}.",
    ),
    "in_a_week": (
        ["What's the date a week from now?", "Which date is it in seven days?"],
        lambda now: f"In a week it will be {day(now + timedelta(days=7))}.",
    ),
    "year": (
        ["Which year are we in?", "What's the current year?"],
        lambda now: f"It's {now.year}.",
    ),
    "evening": (
        ["Is it evening yet?", "Has the evening started already?"],
        lambda now: (
            f"{'Yes' if now.hour >= 18 else 'Not yet'}, it's {clock(now.hour, now.minute)}."
        ),
    ),
    "lunch": (
        ["Is it lunchtime already?", "Can I go for lunch yet? I eat at twelve."],
        _lunch,
    ),
    "until_17": (
        ["My shift ends at five in the afternoon. How long is that?",
         "How long do I have to work if I stop at five?"],
        _until(17),
    ),
    "until_20": (
        ["The film starts at eight in the evening. How much time is left?",
         "Dinner is at eight tonight, how long do I have?"],
        _until(20),
    ),
    "weekend": (
        ["How far away is the weekend?", "How many days until Saturday?"],
        _weekend,
    ),
}  # fmt: skip


def time_turn(rng: R) -> tuple[str, Turns]:
    kind = rng.choice(sorted(TIME))
    phrases, reply = TIME[kind]
    place = rng.randrange(len(phrases))
    now = moment(rng)
    return f"time-{kind}-{place}", [user(phrases[place]), *look_at_clock(now), says(reply(now))]


# --- Arithmetic ----------------------------------------------------------------------------------


def work_out(expression: str) -> tuple[Turns, str]:
    output = Calculate().run(CalculateInput(expression=expression))
    return [calls("calculate", expression=expression), result("calculate", output)], spoken(output)


def spoken(output) -> str:
    if not output.rounded and len(output.result) < 9:
        return output.result
    return f"about {float(output.result):.2f}".rstrip("0").rstrip(".")


def _money(rng: R) -> float:
    return rng.randint(2, 90) + rng.choice([0.2, 0.25, 0.4, 0.5, 0.75, 0.8, 0.95])


def _snack_price(rng: R) -> float:
    """Between 2 and 8 euros."""
    price = _money(rng)
    return 2 + price % 6


PRICED = {"coffee", "change"}  # here {b} is a price
# name -> (what the user says, expression, reply). {r} is the result, {e} the result in euros.
Sum = tuple[list[str], Callable[[R], dict], str, str]
SUMS: dict[str, Sum] = {
    "times": (["What do you get for {a} times {b}?", "Multiply {a} by {b}.", "{a} times {b}?"],
              lambda r: {"a": r.randint(6, 95), "b": r.randint(3, 48)}, "{a} * {b}",
              "{a} times {b} is {r}."),
    "plus": (["What's {a} plus {b}?", "Add {a} and {b} for me.", "Sum of {a} and {b} please."],
             lambda r: {"a": r.randint(40, 2900), "b": r.randint(15, 990)}, "{a} + {b}",
             "That makes {r}."),
    "minus": (["What's {a} minus {b}?", "Subtract {b} from {a}.", "{a} take away {b}?"],
              lambda r: {"a": r.randint(500, 4000), "b": r.randint(12, 490)}, "{a} - {b}",
              "That leaves {r}."),
    "divided": (["{a} divided by {b}?", "Divide {a} by {b}.", "How often does {b} go into {a}?"],
                lambda r: {"a": r.randint(90, 2000), "b": r.randint(3, 24)}, "{a} / {b}",
                "That is {r}."),
    "percent": (["What is {a} percent of {b}?", "Give me {a} percent of {b}.",
                 "I need {a} percent of {b}, how much is it?"],
                lambda r: {"a": r.randint(2, 95), "b": r.randint(3, 80) * 10}, "{a}/100 * {b}",
                "{a} percent of {b} is {r}."),
    "tax": (["Something costs {b} euros before tax, and tax is {a} percent. What's the full price?",
             "Add {a} percent tax to {b} euros."],
            lambda r: {"a": r.choice([7, 10, 19, 20, 21]), "b": r.randint(4, 90) * 5},
            "{b} * (1 + {a}/100)", "With tax it is {e}."),
    "raise": (["I earn {b} euros a month and get {a} percent more. What will I earn?"],
              lambda r: {"a": r.randint(2, 12), "b": r.randint(18, 60) * 100},
              "{b} * (1 + {a}/100)", "You will earn {e} a month."),
    "root": (["Square root of {a}?", "Tell me the square root of {a}."],
             lambda r: {"a": r.randint(11, 60) ** 2}, "sqrt({a})", "It's {r}."),
    "power": (["{a} to the power of {b}?", "Raise {a} to the power of {b}."],
              lambda r: {"a": r.randint(2, 12), "b": r.randint(3, 6)}, "{a} ** {b}", "It's {r}."),
    "squared": (["What is {a} squared?", "Square {a} for me."],
                lambda r: {"a": r.randint(13, 99)}, "{a} ** 2", "{a} squared is {r}."),
    "average": (["What is the average of {a}, {b} and {c}?", "I scored {a}, {b} and {c}. "
                 "What's my average?"],
                lambda r: {"a": r.randint(40, 99), "b": r.randint(40, 99), "c": r.randint(40, 99)},
                "({a} + {b} + {c}) / 3", "The average is {r}."),
    "weeks": (["How many days are {a} weeks?", "I'm away for {a} weeks. How many days is that?"],
              lambda r: {"a": r.randint(3, 40)}, "{a} * 7", "That is {r} days."),
    "room": (["My room is {a} metres long and {b} metres wide. How many square metres is that?",
              "What's the area of a garden of {a} by {b} metres?"],
             lambda r: {"a": r.randint(3, 25) + 0.5, "b": r.randint(3, 19)}, "{a} * {b}",
             "It has {r} square metres."),
    "coffee": (["I buy {a} coffees a week for {b} each. What does that cost me a week?",
                "{a} sandwiches at {b} each, how much is that altogether?"],
               lambda r: {"a": r.randint(3, 14), "b": _snack_price(r)}, "{a} * {b}",
               "That comes to {e}."),
    "change": (["I pay with {a} euros and it costs {b}. How much change do I get?"],
               lambda r: {"a": 100, "b": _money(r)}, "{a} - {b}", "You get {e} back."),
    "pages": (["My book has {a} pages and I have {b} days. How many pages a day is that?",
               "I have to read {a} pages in {b} days. How much is that per day?"],
              lambda r: {"a": r.randint(12, 60) * 10, "b": r.randint(4, 21)}, "{a} / {b}",
              "That is {r} pages a day."),
    "fuel": (["My car needs {a} litres for a hundred kilometres. How much for {b} kilometres?"],
             lambda r: {"a": r.randint(4, 9) + 0.5, "b": r.randint(12, 90) * 10},
             "{a} / 100 * {b}", "You need {r} litres."),
    "eggs": (["One cake needs {a} grams of flour. How much do I need for {b} cakes?"],
             lambda r: {"a": r.randint(5, 18) * 25, "b": r.randint(3, 9)}, "{a} * {b}",
             "You need {r} grams of flour."),
    "left": (["I had {a} euros and spent {b} and then {c}. How much do I have now?"],
             lambda r: {"a": r.randint(200, 900), "b": r.randint(10, 95), "c": r.randint(10, 95)},
             "{a} - {b} - {c}", "You have {e} left."),
}  # fmt: skip


def sum_turn(rng: R) -> tuple[str, Turns]:
    kind = rng.choice(sorted(SUMS))
    phrases, numbers, expression, reply = SUMS[kind]
    place = rng.randrange(len(phrases))
    values = numbers(rng)
    words = {
        name: (say_price if kind in PRICED and name == "b" else say)(value, rng)
        for name, value in values.items()
    }
    question = phrases[place].format(**words)
    work, answer = work_out(expression.format(**values))
    amount = json.loads(work[1]["content"])["output"]["result"]
    text = reply.format(**values, r=answer, e=euros(float(amount)))
    return f"sum-{kind}-{place}", [user(question[0].upper() + question[1:]), *work, says(text)]


# --- Searching files -----------------------------------------------------------------------------

# what the user says, the query, a file, a line number, and the line
TOPICS = [
    ("the login page", "login page", "web/login.html", 3, "<h1>Login page</h1>"),
    ("password rules", "password rules", "src/auth/rules.py", 12, "# Password rules: 12 letters"),
    ("the database schema", "database schema", "db/schema.sql", 1, "-- Database schema"),
    ("the shopping cart", "shopping cart", "src/shop/cart.py", 8, "class ShoppingCart:"),
    ("image upload", "image upload", "src/images/upload.py", 21, "def image_upload(file):"),
    ("the retry logic", "retry", "src/net/client.py", 44, "for attempt in range(MAX_RETRY):"),
    ("the test fixtures", "fixtures", "tests/conftest.py", 5, "# Shared fixtures"),
    ("user permissions", "permissions", "src/auth/permissions.py", 9, "class Permissions:"),
    ("the colour theme", "theme", "web/theme.css", 2, "/* dark theme */"),
    ("email templates", "email template", "src/mail/send.py", 17, "template = load_email()"),
    ("error handling", "error handling", "docs/errors.md", 4, "Error handling in the API"),
    ("the start script", "start", "scripts/start.sh", 1, "# Start the server"),
    ("the payment code", "payment", "src/shop/payment.py", 30, "def take_payment(order):"),
    ("the word banana", "banana", "tests/test_fruit.py", 6, "assert colour('banana') == 'yellow'"),
    ("the word deadline", "deadline", "docs/plan.md", 11, "The deadline is 4 June"),
    ("the word beta", "beta", "README.md", 14, "This is a beta release"),
    ("the word obsolete", "obsolete", "src/old/export.py", 2, "# obsolete, use report.py"),
    ("the word gradient", "gradient", "ml/train.py", 63, "clip_gradient(model, 1.0)"),
    ("sorting", "sorting", "src/utils/lists.py", 19, "# sorting keeps equal items in order"),
    ("the backup job", "backup", "scripts/backup.py", 7, "# Nightly backup job"),
    ("the search index", "search index", "src/search/index.py", 1, "# Builds the search index"),
    ("unit conversion", "unit conversion", "src/utils/units.py", 3, "# Unit conversion"),
    ("the header logo", "logo", "web/header.html", 5, "<img src='logo.svg'>"),
    ("the rate limit", "rate limit", "src/api/limits.py", 10, "RATE_LIMIT = 60"),
    ("the page size", "page size", "src/api/lists.py", 4, "PAGE_SIZE = 25"),
    ("logging", "logging", "src/core/log.py", 1, "import logging"),
    ("the invoice export", "invoice export", "src/shop/invoice.py", 25, "def invoice_export():"),
    ("the install steps", "install", "README.md", 20, "Install the packages first"),
    ("random numbers", "random", "src/utils/dice.py", 2, "import random"),
    ("the customer class", "customer", "src/shop/customer.py", 6, "class Customer:"),
]
SEARCHES = [
    "Find {t} in my project.", "Which file has {t}?", "Where did I put {t}?",
    "Can you check my project for {t}?", "Look up {t} in my code.", "I'm looking for {t}.",
    "Do any of my files deal with {t}?", "In which file do I have {t}?",
    "Show me where {t} is in the project.", "Help me find {t} in my files.",
]  # fmt: skip


def look_for(topic, others=(), found=True) -> Turns:
    _, query, path, line, text = topic
    matches = [FileMatch(path=path, line=line, text=text)] if found else []
    matches += [FileMatch(path=t[2], line=t[3], text=t[4]) for t in others]
    output = SearchFilesOutput(files_found=len(matches), matches=matches, complete=True)
    return [calls("search_files", query=query), result("search_files", output)]


def file_name(path: str) -> str:
    return path.rsplit("/", 1)[-1]


def second_match(topic, rng: R):
    """Another file in which the same words appear."""
    _, query, _, _, _ = topic
    path = rng.choice(["docs/notes.md", "CHANGELOG.md", "tests/test_main.py", "docs/guide.md"])
    return (None, query, path, rng.randint(2, 90), f"See also: {query}")


def search_turn(rng: R) -> tuple[str, Turns]:
    topic = rng.choice(TOPICS)
    place = rng.randrange(len(SEARCHES))
    question = user(SEARCHES[place].format(t=topic[0]))
    name = file_name(topic[2])
    if rng.random() < 0.35:
        other = second_match(topic, rng)
        reply = f"I found two files: {name} and {file_name(other[2])}."
        return f"search-{place}", [question, *look_for(topic, [other]), says(reply)]
    reply = rng.choice([f"It's in {name}, on line {topic[3]}.", f"I found it in {name}."])
    return f"search-{place}", [question, *look_for(topic), says(reply)]


# --- Git -----------------------------------------------------------------------------------------

BRANCHES = ["main", "develop", "fix-login", "new-menu", "feature-export", "cleanup", "release-two"]


def git_state(rng: R, clean: bool | None = None) -> GitStatusOutput:
    clean = rng.random() < 0.3 if clean is None else clean
    paths = sorted({topic[2] for topic in TOPICS})
    staged, modified, untracked = (
        (0, 0, 0) if clean else (rng.randint(0, 2), rng.randint(1, 3), rng.randint(0, 2))
    )
    return GitStatusOutput(
        branch=rng.choice(BRANCHES),
        clean=clean,
        staged=staged,
        modified=modified,
        untracked=untracked,
        conflicts=0,
        unpushed_commits=str(rng.choice([0, 0, 1, 2, 3])),
        files=rng.sample(paths, staged + modified + untracked),
    )


def look_at_git(state: GitStatusOutput) -> Turns:
    return [calls("git_status"), result("git_status", state)]


def count(number: int, noun: str) -> str:
    return f"{'no' if number == 0 else number} {noun}{'s' * (number != 1)}"


def _changes(state: GitStatusOutput) -> str:
    if state.clean:
        return f"No, everything is committed on {state.branch}."
    parts = [(state.staged, "staged"), (state.modified, "modified"), (state.untracked, "new")]
    listed = [f"{number} {word}" for number, word in parts if number]
    text = " and ".join([", ".join(listed[:-1]), listed[-1]] if len(listed) > 1 else listed)
    return f"Yes, on {state.branch} you have {text} file{'s' * (len(state.files) != 1)}."


def _push(state: GitStatusOutput) -> str:
    number = int(state.unpushed_commits)
    if not number:
        return "No, all your commits are pushed."
    return f"Yes, {count(number, 'commit')} {'is' if number == 1 else 'are'} not pushed yet."


def _safe(state: GitStatusOutput) -> str:
    if state.clean:
        return "Yes, there are no uncommitted changes."
    return f"Not yet, {count(len(state.files), 'file')} still {_has(state)} uncommitted changes."


def _has(state: GitStatusOutput) -> str:
    return "has" if len(state.files) == 1 else "have"


GIT = {
    "changes": (["Are there any open changes in my project?", "Did I change anything in the repo?",
                 "Have I modified something since my last commit?", "Any pending changes in git?",
                 "Is there work in my project that I haven't committed?"], _changes),
    "branch": (["Tell me the current branch.", "Which branch is checked out?",
                "What's the name of the branch I'm on?", "Remind me which branch this is."],
               lambda state: f"You are on {state.branch}."),
    "push": (["Are all my commits pushed?", "Do I have commits that are only on this computer?",
              "Did I push everything?"],
             lambda state: _push(state) if state.unpushed_commits != "0"
             else "Yes, all your commits are pushed."),
    "safe": (["Can I close my laptop, or is something not committed?",
              "Is my working folder clean?", "Is everything in the repo checked in?"], _safe),
    "count": (["How many files are changed in my repo?", "Count my uncommitted files."],
              lambda state: f"You have {count(len(state.files), 'changed file')}."),
}  # fmt: skip


def git_turn(rng: R) -> tuple[str, Turns]:
    kind = rng.choice(sorted(GIT))
    phrases, reply = GIT[kind]
    place = rng.randrange(len(phrases))
    state = git_state(rng)
    if kind == "push" and place == 1 and state.unpushed_commits == "0":
        text = "No, all your commits are pushed."
    elif kind == "push" and state.unpushed_commits != "0" and place != 1:
        text = _push(state).replace("Yes", "Not yet")
    else:
        text = reply(state)
    if kind == "safe" and place == 0 and state.clean:
        text = "You can close it, there are no uncommitted changes."
    return f"git-{kind}-{place}", [user(phrases[place]), *look_at_git(state), says(text)]


# --- Notes ---------------------------------------------------------------------------------------

# (as the user says it inside a sentence, the saved note)
NOTES = [
    ("the car needs new tyres", "The car needs new tyres."),
    ("Mia borrowed my umbrella", "Mia borrowed my umbrella."),
    ("the concert starts at half past seven", "The concert starts at half past seven."),
    ("I parked on level three", "I parked on level three."),
    (
        "the recipe needs two hundred grams of butter",
        "The recipe needs two hundred grams of butter.",
    ),
    ("the gym is closed on Mondays", "The gym is closed on Mondays."),
    ("Paul's number ends in forty two", "Paul's number ends in forty two."),
    ("the lecture moved to room nine", "The lecture moved to room nine."),
    ("my passport expires in May", "My passport expires in May."),
    ("the neighbour has our parcel", "The neighbour has our parcel."),
    ("we need more printer ink", "We need more printer ink."),
    ("the report should have ten pages", "The report should have ten pages."),
    ("grandma likes yellow tulips", "Grandma likes yellow tulips."),
    ("the bike lock code is in the drawer", "The bike lock code is in the drawer."),
    ("the bus to the airport is number sixteen", "The bus to the airport is number sixteen."),
    ("the cat gets her medicine at night", "The cat gets her medicine at night."),
    ("Jonas is allergic to nuts", "Jonas is allergic to nuts."),
    ("the heater in the bathroom drips", "The heater in the bathroom drips."),
    ("I lent Eva thirty euros", "I lent Eva thirty euros."),
    ("the workshop needs a laptop and a charger", "The workshop needs a laptop and a charger."),
    ("our team presents second", "Our team presents second."),
    ("the bakery opens at six", "The bakery opens at six."),
    ("chapter five needs a better example", "Chapter five needs a better example."),
    ("the blue folder is for taxes", "The blue folder is for taxes."),
]
TASKS = [
    "renew my library card", "call the plumber", "send Tom the photos", "water the tomatoes",
    "pick up the dry cleaning", "book the train to Hamburg", "return the drill to Max",
    "update my address at the bank", "buy oat milk and coffee", "print the boarding passes",
    "wash the curtains", "cancel the trial subscription", "prepare the slides for Monday",
    "bring the bottles back", "check the smoke detector", "order a new desk lamp",
    "thank Aunt Rosa for the gift", "clean the coffee machine",
]  # fmt: skip
NOTE_FACT = [
    "Take a note that {n}.", "Note: {n}.", "Could you write down that {n}?",
    "Please save that {n}.", "Keep in my notes that {n}.", "I want to remember that {n}.",
    "Put a note in for me, {n}.",
]  # fmt: skip
NOTE_TASK = [
    "Take a note to {n}.",
    "I have to {n}, write that down.",
    "Note for me: {n}.",
    "Save a reminder in my notes to {n}.",
    "New note, {n}.",
    "Could you note that I need to {n}?",
]
SAVED = ["Saved.", "Okay, I saved it.", "Done, it's in your notes.", "Your note is saved."]
NOT_SAVED = ["Okay, I didn't save it.", "All right, the note was not saved."]


def save_note(text: str, rng: R, approved=True) -> Turns:
    call = calls("create_note", text=text)
    if not approved:
        error = "The user did not approve this action."
        return [call, fails("create_note", error, Status.PERMISSION_DENIED)]
    output = CreateNoteOutput(note_number=rng.randint(1, 60), saved_text=text)
    return [call, result("create_note", output)]


def note_words(rng: R) -> tuple[str, str, str]:
    """The group, the sentence of the user, and the note."""
    if rng.random() < 0.55:
        place = rng.randrange(len(NOTE_FACT))
        spoken_text, note = rng.choice(NOTES)
        return f"note-fact-{place}", NOTE_FACT[place].format(n=spoken_text), note
    place = rng.randrange(len(NOTE_TASK))
    task = rng.choice(TASKS)
    return f"note-task-{place}", NOTE_TASK[place].format(n=task), task[0].upper() + task[1:] + "."


def note_turn(rng: R) -> tuple[str, Turns]:
    group, sentence, note = note_words(rng)
    approved = rng.random() < 0.85
    reply = rng.choice(SAVED if approved else NOT_SAVED)
    return group, [user(sentence), *save_note(note, rng, approved), says(reply)]


# --- No tool, missing details, impossible requests -----------------------------------------------


def answer_turn(rng: R) -> tuple[str, Turns]:
    place = rng.randrange(len(ANSWERS))
    question, answer = ANSWERS[place]
    return f"answer-{place}", [user(question), says(answer)]


UNCLEAR = [
    ("Calculate something for me.", "Sure, what should I calculate?"),
    ("How much is it with tax?", "What is the price, and how high is the tax?"),
    ("What's the sum?", "Which numbers should I add up?"),
    ("Divide that by two.", "Which number should I divide by two?"),
    ("What percentage is that?", "Which two numbers do you want to compare?"),
    ("How much change will I get?", "What does it cost, and how much do you pay with?"),
    ("Double it.", "Which number should I double?"),
    ("What is the average?", "Which numbers do you want the average of?"),
    ("How much is that per person?", "What is the total, and how many people are there?"),
    ("Search my project for me.", "What should I look for?"),
    ("Where is that function?", "What is the function called?"),
    ("Look it up in my files.", "Which word should I look for?"),
    ("Find the other one.", "Which file or word do you mean?"),
    ("I can't find it in my code.", "What are you looking for?"),
    ("Open the search for me.", "I can search your project. Which word should I look for?"),
    ("Take a note.", "What should I write down?"),
    ("Save a note please.", "Sure, what should the note say?"),
    ("Can you remember something for me?", "Yes, what should I write down?"),
    ("Put that in my notes as well.", "What exactly should I write down?"),
    ("Note the phone number.", "Which number should I write down?"),
    ("Write down his name.", "What is his name?"),
    ("Save the appointment.", "What is the appointment, and when is it?"),
    ("I need to write something down.", "Go ahead, what should the note say?"),
    ("And the other one?", "I'm not sure what you mean. Which one?"),
    ("Can you do that again?", "What would you like me to do?"),
    ("Is it finished?", "What do you mean exactly?"),
    ("Make it shorter.", "What should I make shorter?"),
    ("Compare the two.", "Which two things should I compare?"),
]
IMPOSSIBLE = [
    (
        "Text my brother that I'm on my way.",
        "I can't send messages, but I can save that as a note.",
    ),
    ("Book me a hotel in Vienna.", "I can't book hotels, because I have no internet access."),
    ("Start the washing machine.", "I can't control devices in your home."),
    ("Create a new file called main dot py.", "I can't create files. I can only search them."),
    ("Delete the folder with the old photos.", "I can't delete anything on your computer."),
    ("Push my code to GitHub.", "I can't push for you, but I can tell you if commits are waiting."),
    ("Switch to the develop branch.", "I can't switch branches. I can only check the git status."),
    ("Undo my last commit.", "I can't change your repository, I can only look at its status."),
    ("What will the weather be at the weekend?", "I have no weather data, because I work offline."),
    ("How is the stock market doing?", "I can't see live market data, because I work offline."),
    ("Who won the match last night?", "I don't know, because I have no access to current results."),
    ("Open the browser.", "I can't open programs on your computer."),
    ("Show me a picture of a fox.", "I can't show pictures, I can only talk."),
    ("Show me all my notes.", "I can save notes, but I can't read them out."),
    ("Change my note about the car.", "I can't change notes. I can save a new one if you like."),
    ("Put the meeting in my calendar.", "I have no calendar, but I can save it as a note."),
    ("Wake me at seven tomorrow.", "I can't wake you up. I could only save it as a note."),
    ("Is there a traffic jam on the motorway?", "I can't check traffic, because I work offline."),
    ("Buy two cinema tickets.", "I can't buy anything for you."),
    ("Translate this PDF for me.", "I can't open PDF files."),
    ("Fix the bug in my code.", "I can't change your code, but I can help you find the place."),
    ("Run my script.", "I can't run programs. I can only search your project and check git."),
    ("Print my report.", "I can't print documents."),
    ("Restart the computer.", "I can't restart your computer."),
    ("Record what I say next.", "I don't make recordings, but I can save a short note."),
    (
        "What's the price of gold today?",
        "I can't look up prices, because I have no internet access.",
    ),
    ("Find me a cheap flight to Rome.", "I can't search for flights, because I work offline."),
    ("Check my inbox.", "I have no access to your email."),
    ("Where am I right now?", "I can't see your location."),
    ("Dim the screen a little.", "I can't change the settings of your computer."),
]


def pair_turn(pairs, name: str) -> Callable[[R], tuple[str, Turns]]:
    def turn(rng: R) -> tuple[str, Turns]:
        place = rng.randrange(len(pairs))
        return f"{name}-{place}", [user(pairs[place][0]), says(pairs[place][1])]

    return turn


# --- Errors --------------------------------------------------------------------------------------

# Built with wrong first calls. `skip` makes sure that the model does not learn them.
_BROKEN = "The tool failed because of an internal error."


def error_turn(rng: R) -> tuple[str, Turns, list[int]]:
    kind = rng.randrange(8)
    skip: list[int] = []
    if kind == 0:  # an expression in words
        a, b = rng.randint(12, 99), rng.randint(3, 40)
        word, sign = rng.choice([("times", "*"), ("plus", "+"), ("minus", "-")])
        bad = f"{a} {word} {b}"
        work, answer = work_out(f"{a} {sign} {b}")
        turns = [
            user(f"Can you tell me what {say(a, rng)} {word} {say(b, rng)} is?"),
            calls("calculate", expression=bad),
            _refused(bad),
            *work,
            says(f"It's {answer}."),
        ]
        skip = [1]
    elif kind == 1:  # a percent sign
        a, b = rng.randint(3, 90), rng.randint(3, 60) * 10
        work, answer = work_out(f"{a}/100 * {b}")
        turns = [
            user(f"How much are {say(a, rng)} percent of {say(b, rng)}?"),
            calls("calculate", expression=f"{a}% * {b}"),
            _refused(f"{a}% * {b}"),
            *work,
            says(f"That's {answer}."),
        ]
        skip = [1]
    elif kind == 2:  # a wrong argument name
        group, sentence, note = note_words(rng)
        wrong = rng.choice(["content", "message", "title"])
        error = f"text: Field required; {wrong}: Extra inputs are not permitted"
        turns = [
            user(sentence),
            calls("create_note", **{wrong: note}),
            fails("create_note", error, Status.INVALID_ARGUMENTS),
            *save_note(note, rng),
            says(rng.choice(SAVED)),
        ]
        skip = [1]
    elif kind == 3:  # no result
        expression, question, reply = rng.choice(
            [
                (
                    "{a} / 0",
                    "Divide {w} by zero.",
                    "That has no result, nothing can be divided by zero.",
                ),
                (
                    "sqrt(-{a})",
                    "What's the root of minus {w}?",
                    "A negative number has no real square root.",
                ),
                (
                    "{a} ** 99999",
                    "Raise {w} to the power of 99999.",
                    "That number is too large for me to work out.",
                ),
            ]
        )
        a = rng.randint(3, 90)
        bad = expression.format(a=a)
        turns = [
            user(question.format(w=say(a, rng))),
            calls("calculate", expression=bad),
            _refused(bad),
            says(reply),
        ]
    elif kind == 4:  # nothing was found
        topic = rng.choice(TOPICS)
        place = rng.randrange(len(SEARCHES))
        reply = rng.choice(
            [
                f"I found nothing about {topic[0]}. Should I try another word?",
                "I couldn't find that in your project. Is there another word for it?",
            ]
        )
        turns = [
            user(SEARCHES[place].format(t=topic[0])),
            *look_for(topic, found=False),
            says(reply),
        ]
    elif kind == 5:  # the note was not saved
        _, sentence, note = note_words(rng)
        turns = [
            user(sentence),
            calls("create_note", text=note),
            fails("create_note", "The note could not be saved."),
            says(
                rng.choice(
                    [
                        "Sorry, the note could not be saved.",
                        "That didn't work, your note is not saved.",
                    ]
                )
            ),
        ]
    elif kind == 6:  # a broken tool
        name, (_, turn) = rng.choice(
            [("get_datetime", time_turn(rng)), ("git_status", git_turn(rng))]
        )
        what = "the clock" if name == "get_datetime" else "your project"
        error, status = rng.choice(
            [(_BROKEN, Status.FAILED), ("Stopped after 5 seconds.", Status.TIMEOUT)]
        )
        turns = [
            turn[0],
            calls(name),
            fails(name, error, status),
            says(
                rng.choice(
                    [
                        f"Sorry, I can't check {what} right now.",
                        f"I couldn't read {what}, something went wrong.",
                    ]
                )
            ),
        ]
    else:  # a tool that does not exist
        question, name, reply = rng.choice(
            [
                ("How warm is it outside?", "get_temperature", "I can't check the weather."),
                ("Send Lea a message that I'm late.", "send_message", "I can't send messages."),
                ("Turn the heating on.", "control_home", "I can't control your heating."),
                (
                    "Look up the train times to Berlin.",
                    "web_search",
                    "I can't search the internet.",
                ),
                ("Remove the last note.", "delete_note", "I can't delete notes."),
            ]
        )
        known = ", ".join(tool["function"]["name"] for tool in our_tools().schemas())
        turns = [
            user(question),
            calls(name),
            fails(name, f"No such tool. Available tools: {known}", Status.UNKNOWN_TOOL),
            says(reply),
        ]
        skip = [1]
    return f"error-{kind}", turns, skip  # fmt: skip


def _refused(expression: str) -> dict:
    """The real message of the calculator for a wrong expression."""
    try:
        Calculate().run(CalculateInput(expression=expression))
    except ToolError as error:
        return fails("calculate", str(error))
    raise AssertionError(f"{expression} should not work")


# --- Several turns -------------------------------------------------------------------------------


def _change_result(rng: R) -> Turns:
    a, b = rng.randint(11, 90), rng.randint(3, 30)
    work, first = work_out(f"{a} * {b}")
    phrase, more = rng.choice([
        ("Now halve it.", f"{a * b} / 2"), ("Plus twenty.", f"{a * b} + 20"),
        ("Then subtract fifteen.", f"{a * b} - 15"), ("And that times three?", f"{a * b} * 3"),
        ("Increase that by five percent.", f"{a * b} * (1 + 5/100)"),
        ("What's a quarter of that?", f"{a * b} / 4"),
    ])  # fmt: skip
    again, second = work_out(more)
    return [user(f"Multiply {say(a, rng)} by {say(b, rng)}."), *work, says(f"That is {first}."),
            user(phrase), *again, says(f"That's {second}.")]  # fmt: skip


def _correct_number(rng: R) -> Turns:
    a, b, c = rng.randint(100, 900), rng.randint(11, 90), rng.randint(11, 90)
    first, one = work_out(f"{a} + {b}")
    second, two = work_out(f"{a} + {c}")
    phrase = rng.choice(
        ["No, not {b}, {c}.", "I said {c}, not {b}.", "Wait, make that {c}, not {b}."]
    )
    return [user(f"What is {say(a, rng)} plus {say(b, rng)}?"), *first, says(f"It's {one}."),
            user(phrase.format(b=say(b, rng), c=say(c, rng))), *second,
            says(f"Then it's {two}.")]  # fmt: skip


def _time_again(rng: R) -> Turns:
    now = moment(rng)
    later = now + timedelta(minutes=rng.randint(4, 50))
    question, answer = rng.choice(ANSWERS)
    phrase = rng.choice(["How late is it now?", "And the time now?", "Tell me the time once more."])
    first = f"It's {clock(now.hour, now.minute)}."
    return [user("Got the time?"), *look_at_clock(now), says(first),
            user(question), says(answer), user(phrase), *look_at_clock(later),
            says(f"Now it's {clock(later.hour, later.minute)}.")]  # fmt: skip


def _search_detail(rng: R) -> Turns:
    topic = rng.choice(TOPICS)
    other = second_match(topic, rng)
    question, reply = rng.choice(
        [
            (
                "In which folder is the first one?",
                f"It's in the folder {topic[2].rpartition('/')[0]}."
                if "/" in topic[2]
                else "It's in the main folder.",
            ),
            ("What line is it on in the first file?", f"It's on line {topic[3]}."),
            ("And the name of the other file?", f"The other one is {file_name(other[2])}."),
            ("How many files was that?", "It was two files."),
        ]
    )
    return [user(f"Check my files for {topic[0]}."), *look_for(topic, [other]),
            says(f"I found two files. The best match is {file_name(topic[2])}."),
            user(question), says(reply)]  # fmt: skip


def _search_other(rng: R) -> Turns:
    one, two = rng.sample(TOPICS, 2)
    phrase = rng.choice(["And what about {t}?", "Okay, and {t}?", "Then look for {t} instead."])
    return [user(f"Check my files for {one[0]}."), *look_for(one),
            says(f"It's in {file_name(one[2])}."), user(phrase.format(t=two[0])),
            *look_for(two), says(f"That is in {file_name(two[2])}.")]  # fmt: skip


def _git_detail(rng: R) -> Turns:
    state = git_state(rng, clean=False)
    question, reply = rng.choice(
        [
            (
                "What are they called?",
                f"They are {_list(state.files)}."
                if len(state.files) > 1
                else f"It's {file_name(state.files[0])}.",
            ),
            ("On what branch is this?", f"This is on {state.branch}."),
            ("And how many did I modify?", f"You modified {count(state.modified, 'file')}."),
        ]
    )
    number = count(len(state.files), "file")
    return [user("Any pending changes in git?"), *look_at_git(state),
            says(f"Yes, {number} {_has(state)} uncommitted changes."),
            user(question), says(reply)]  # fmt: skip


def _list(paths: list[str]) -> str:
    names = [file_name(path) for path in paths]
    if len(names) > 3:
        return f"{', '.join(names[:3])} and {len(names) - 3} more"
    return f"{', '.join(names[:-1])} and {names[-1]}"


def _git_again(rng: R) -> Turns:
    state = git_state(rng, clean=False)
    after = state.model_copy(update={"clean": True, "staged": 0, "modified": 0, "untracked": 0,
                                     "files": [], "unpushed_commits": "1"})  # fmt: skip
    phrase = rng.choice(["I made a commit. How does it look now?", "Done, take another look.",
                         "I think I committed it all now, can you verify?"])  # fmt: skip
    return [user("Is my working folder clean?"), *look_at_git(state), says(_safe(state)),
            user(phrase), *look_at_git(after),
            says("Now it's clean. One commit is not pushed yet.")]  # fmt: skip


def _recall(rng: R) -> Turns:
    said, reply, question, answer = rng.choice([
        ("My name is Daniel, by the way.", "Nice to meet you, Daniel.",
         "Do you still know my name?", "Yes, your name is Daniel."),
        ("I'm learning Portuguese.", "Great, it's a beautiful language.",
         "Which language am I learning?", "You are learning Portuguese."),
        ("We have a dog called Bruno.", "That's a lovely name for a dog.",
         "What's our dog called?", "Your dog is called Bruno."),
        ("I'm cooking lentil soup tonight.", "That sounds good. Lemon goes well with it.",
         "What did I say I'm cooking?", "You said lentil soup."),
        ("My exam is in statistics.", "Good luck with it.",
         "Which subject is my exam in?", "Your exam is in statistics."),
        ("I work at a bakery.", "That must mean early mornings.",
         "Where do I work again?", "You said you work at a bakery."),
        ("I've got a meeting with Helen later.", "I hope it goes well.",
         "Who am I meeting later?", "You are meeting Helen."),
        ("I moved to Leipzig last month.", "I hope you feel at home there soon.",
         "Which city did I move to?", "You moved to Leipzig."),
    ])  # fmt: skip
    other = rng.choice(ANSWERS)
    between = [user(other[0]), says(other[1])] if rng.random() < 0.7 else []
    return [user(said), says(reply), *between, user(question), says(answer)]


def _recall_question(rng: R) -> Turns:
    first, second = rng.sample(ANSWERS, 2)
    question, asked = rng.choice(
        [
            ("What was my question before this one?", second[0]),
            ("What did I just ask you about?", second[0]),
            ("Can you repeat my first question?", first[0]),
            ("What did I want to know at the beginning?", first[0]),
        ]
    )
    return [
        user(first[0]),
        says(first[1]),
        user(second[0]),
        says(second[1]),
        user(question),
        says(f"You asked: {asked}"),
    ]


def _change_note(rng: R) -> Turns:
    old, new = rng.sample(["Monday", "Wednesday", "Friday", "Saturday"], 2)
    what = rng.choice(["The rehearsal", "The delivery", "The handover", "The team lunch"])
    phrase = rng.choice(
        ["No, it's on {d}.", "Wrong day, it should say {d}.", "Make it {d} instead."]
    )
    return [user(f"Please save that {what.lower()} is on {old}."),
            *save_note(f"{what} is on {old}.", rng, approved=False), says(rng.choice(NOT_SAVED)),
            user(phrase.format(d=new)), *save_note(f"{what} is on {new}.", rng),
            says(rng.choice(SAVED))]  # fmt: skip


def _offer(rng: R) -> Turns:
    spoken_text, note = rng.choice(NOTES)
    start = [
        user(f"{spoken_text[0].upper()}{spoken_text[1:]}."),
        says(rng.choice(["Should I write that down for you?", "Shall I make a note of it?"])),
    ]
    if rng.random() < 0.5:
        yes = rng.choice(["Yes, do it.", "Good idea, go ahead.", "Sure."])
        return [*start, user(yes), *save_note(note, rng), says(rng.choice(SAVED))]
    no = rng.choice(["No thanks.", "No, that's not necessary.", "Leave it."])
    return [*start, user(no), says(rng.choice(["Okay.", "All right, I won't."]))]  # fmt: skip


def _missing_detail(rng: R) -> Turns:
    kind = rng.randrange(4)
    if kind == 0:
        _, note = rng.choice(NOTES)
        return [user("Take a note."), says("What should I write down?"), user(note),
                *save_note(note, rng), says(rng.choice(SAVED))]  # fmt: skip
    if kind == 1:
        topic = rng.choice(TOPICS)
        return [user("Can you look through my code?"), says("Yes, what should I look for?"),
                user(topic[0][0].upper() + topic[0][1:] + "."), *look_for(topic),
                says(f"It's in {file_name(topic[2])}.")]  # fmt: skip
    if kind == 2:
        a, b = rng.randint(30, 400), rng.randint(3, 9)
        work, _ = work_out(f"{a} / {b}")
        return [user("How much is that per person?"),
                says("What is the total, and how many people are there?"),
                user(f"{say(a, rng).capitalize()} euros and {say(b, rng)} people."), *work,
                says(f"That is {euros(a / b)} each.")]  # fmt: skip
    return [user("Save a note please."), says("Sure, what should the note say?"),
            user(rng.choice(["Not now, later.", "Actually, I don't need it.", "Cancel that."])),
            says("Okay, I won't save anything.")]  # fmt: skip


def _note_result(rng: R) -> Turns:
    a, b = rng.randint(5, 30), rng.randint(20, 90) * 10
    work, answer = work_out(f"{a}/100 * {b}")
    phrase = rng.choice(
        ["Write that result down.", "Save the result in a note.", "Note that number."]
    )
    question = f"Give me {say(a, rng)} percent of {say(b, rng)}."
    return [user(question), *work, says(f"It's {answer}."),
            user(phrase), *save_note(f"{a} percent of {b} is {answer}.", rng),
            says(rng.choice(SAVED))]  # fmt: skip


def _new_topic(rng: R) -> Turns:
    """After two tool calls, an ordinary question. The model must not keep calling tools."""
    _, first = rng.choice([sum_turn, git_turn, search_turn, time_turn])(rng)
    _, second = sum_turn(rng)
    question, answer = rng.choice(ANSWERS)
    return [*first, *second, user(question), says(answer)]


DIALOGUES = {
    "change-result": _change_result, "correct-number": _correct_number, "time-again": _time_again,
    "search-detail": _search_detail, "search-other": _search_other, "git-detail": _git_detail,
    "git-again": _git_again, "recall": _recall, "recall-question": _recall_question,
    "change-note": _change_note, "offer": _offer, "missing-detail": _missing_detail,
    "note-result": _note_result, "new-topic": _new_topic,
}  # fmt: skip


def dialogue_turns(rng: R) -> tuple[str, Turns]:
    name = rng.choice(sorted(DIALOGUES))
    return f"dialogue-{name}", DIALOGUES[name](rng)


def noisy_turn(rng: R) -> tuple[str, Turns]:
    """The same requests as before, as speech recognition would write them."""
    kinds = [time_turn, sum_turn, search_turn, git_turn, note_turn, answer_turn]
    group, turns = rng.choice(kinds)(rng)
    return f"noisy-{group}", [user(misheard(turns[0]["content"], rng)), *turns[1:]]


# How many of each. Tool calls and plain answers are balanced on purpose: a model that only sees
# tool calls learns to call a tool for everything.
PLAN: dict[str, tuple[int, Callable]] = {
    "time": (45, time_turn),
    "calculate": (95, sum_turn),
    "search": (70, search_turn),
    "git": (30, git_turn),
    "note": (65, note_turn),
    "answer": (75, answer_turn),
    "clarify": (28, pair_turn(UNCLEAR, "clarify")),
    "unsupported": (30, pair_turn(IMPOSSIBLE, "impossible")),
    "error": (70, error_turn),
    "dialogue": (150, dialogue_turns),
    "noisy": (75, noisy_turn),
}
OPENERS = ["", "", "", "Hey, ", "Okay, ", "Right, ", "One question, ", "Please help me, "]


def generate(seed: int, extra: float = 1.0, plan=None) -> list[TrainExample]:
    """The same seed always gives the same examples. No conversation appears twice."""
    tools = our_tools().schemas()
    examples = []
    for category, (number, make) in (plan or PLAN).items():
        rng = R(f"{seed}-{category}")
        seen: set[str] = set()
        wanted = round(number * extra)
        for _ in range(wanted * 60):
            if len(seen) == wanted:
                break
            group, turns, *rest = make(rng)
            if category in ("time", "git"):
                # These have no changing parts, so vary the beginning of the sentence.
                first = turns[0]["content"]
                opener = rng.choice(OPENERS)
                turns[0] = user(opener + (first[0].lower() + first[1:] if opener else first))
            key = "\n".join(m["content"].lower() for m in turns if m["role"] == "user")
            if key in seen:
                continue
            seen.add(key)
            examples.append(
                TrainExample(
                    id=f"ours-{category}-{len(seen):03d}",
                    source="ours",
                    category=category,
                    group=group,
                    tools=tools,
                    messages=turns,
                    skip=rest[0] if rest else [],
                )
            )
    return examples
