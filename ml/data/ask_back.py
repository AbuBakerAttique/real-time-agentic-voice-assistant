"""More examples for the moment when something is missing. Added in v2 of the training data.

The first fine-tuned model had seen hundreds of tool calls and few questions, so it made up the
missing number or name. These examples show four things next to each other:

- `ask_back`: something is missing, so the assistant asks for exactly that
- `ask_then_do`: the user answers the question, and now the tool is called
- `complete`: almost the same request with everything in it, so asking would be annoying
- `remark`: the user only mentions notes, files or numbers and wants nothing done
"""

import json
from collections.abc import Callable
from pathlib import Path

from ml.data.synthetic import (
    ANSWERS,
    TOPICS,
    R,
    Turns,
    file_name,
    look_for,
    save_note,
    says,
    user,
    work_out,
)
from ml.data.wording import number_words

CHOICES = {
    "person": ["Paul", "Anna", "my boss", "my neighbour", "Julia"],
    "owner": ["my sister's", "the landlord's", "Anna's", "my doctor's", "my neighbour's"],
    "detail": ["phone number", "email address", "birthday", "room number"],
    "item": ["shopping list", "serial number", "booking code", "bank details", "guest list"],
    "fact": ["idea", "date", "price", "title", "link"],
    "topic": ["the trip", "work", "the garden", "the car", "my thesis"],
    "verb": ["buy", "pack", "prepare", "bring"],
    "room": ["garden", "kitchen", "living room", "balcony"],
    "bill": ["insurance", "subscription", "gym membership"],
    "code": ["class", "test", "variable", "comment"],
    "language": ["Spanish", "French", "Italian"],
    "other": ["number", "file", "name"],
}
# group: (what the user says, what the assistant asks, does it stay unclear after another topic)
# "Can you explain it?" after an answer is clear, and so is "that number" after an answer with a
# number in it. Those may only be used at the start.
UNCLEAR: dict[str, tuple[list[str], str, bool]] = {
    "percent-of": (["What is {n} percent of that?", "Give me {n} percent of it."],
                   "Which number should I take {n} percent of?", False),
    "discount": (["With {n} percent discount, how much is it?",
                  "It's {n} percent cheaper now. What does it cost?"],
                 "What was the price before?", True),
    "add": (["Add {n} to it.", "Plus {n}."], "What should I add {n} to?", False),
    "multiply": (["Multiply that number by {n}.", "Times {n}, please."],
                 "Which number should I multiply by {n}?", False),
    "divide": (["{n} divided by.", "Divide {n} for me."], "What should I divide {n} by?", True),
    "minus": (["{n} minus.", "Take something away from {n}."],
              "What should I subtract from {n}?", True),
    "people": (["What does it cost for {n} people?"], "What is the price for one person?", True),
    "bill": (["Split the bill between {n} of us.", "We are {n} people, what does each one pay?"],
             "How much is the bill?", True),
    "speed": (["How long does the drive take at {n} kilometres an hour?"], "How far is it?", True),
    "wage": (["How much do I earn in {n} hours?"], "How much do you earn per hour?", True),
    "pieces": (["What do {n} of them cost?", "I'm buying {n}. How much is that?"],
               "How much does one cost?", True),
    "boxes": (["How many boxes do I need for {n} bottles?"],
              "How many bottles fit in one box?", True),
    "age": (["How old will she be in {n} years?"], "How old is she now?", True),
    "fuel": (["How much fuel do I need for {n} kilometres?"],
             "How much does your car use for one hundred kilometres?", True),
    "numbers": (["Add up the numbers for me.", "Calculate the total, please."],
                "Which numbers should I add?", True),
    "area": (["Work out the area of the {room}.", "How many square metres does the {room} have?"],
             "How long and how wide is the {room}?", True),
    "monthly": (["How much is the {bill} per month?"],
                "How much do you pay for it per year?", True),
    "difference": (["What is the difference between them?"],
                   "Which two things or numbers do you mean?", False),
    "name-of": (["Which file is the {code} in?", "Find the {code} for me."],
                "What is the {code} called?", True),
    "again": (["Search again.", "Try another search."], "Which word should I search for?", True),
    "from-day": (["Find the file from yesterday.", "Where is the file from last week?"],
                 "I can only search for words. Which word is in the file?", True),
    "where": (["Show me where they are in my code.", "Is it anywhere in my project?"],
              "What are you looking for?", True),
    "detail": (["Save {owner} {detail} in my notes.", "Write down {owner} {detail}."],
               "What is {owner} {detail}?", True),
    "item": (["Write down the {item} for me.", "Put the {item} in my notes."],
             "What should I write for the {item}?", True),
    "topic": (["I want to note something about {topic}.", "Start a note about {topic}."],
              "What should I write down about {topic}?", True),
    "told": (["Note what {person} told me.", "Write down what {person} said."],
             "What did {person} say?", True),
    "this-fact": (["Make a note of the {fact}.", "Keep the {fact} for me."],
                  "Which {fact} should I write down?", True),
    "to-do": (["Put down what I have to {verb}.", "Note the things I need to {verb}."],
              "What do you have to {verb}?", True),
    "more": (["I want to add something to my notes.", "Another note, please."],
             "Go ahead, what should I write down?", True),
    "once-more": (["Do it once more with the other {other}."], "Which {other} do you mean?", True),
    "better": (["Which of them is better?"], "Which two do you want to compare?", False),
    "enough": (["Is that enough?", "Is that a lot?"], "What exactly do you mean?", False),
    "distance": (["How far is it?"], "From where to where?", False),
    "explain": (["Can you explain it?"], "Sure, what should I explain?", False),
    "translate": (["Translate this into {language}."],
                  "What should I translate into {language}?", False),
    "ready": (["When will it be ready?"], "What are you waiting for?", False),
}  # fmt: skip
# Believable numbers: first, last and step
NUMBERS = {
    "percent-of": (5, 95, 5),
    "discount": (10, 70, 5),
    "people": (3, 40, 1),
    "bill": (3, 12, 1),
    "speed": (50, 130, 10),
    "wage": (3, 40, 1),
    "pieces": (3, 24, 1),
    "boxes": (20, 200, 10),
    "age": (3, 30, 1),
    "fuel": (50, 600, 50),
}
START = ["", "", "", "Okay, ", "Hey, "]
# Remarks with a short spoken reply
REMARKS = json.loads(Path(__file__).with_name("remarks.json").read_text(encoding="utf-8"))
SAID = [
    "that the meeting room has changed",
    "that the delivery is late",
    "that the office is closed on Friday",
    "that we need a new printer",
    "that the party starts at eight",
]
NEEDS = {
    "buy": ["rice and onions", "a cake for Sunday", "two light bulbs"],
    "pack": ["two sleeping bags", "sunscreen and a hat", "the blue jacket"],
    "bring": ["the signed contract", "a cake for Sunday", "my student card"],
}
DONE = ["Saved.", "Okay, I saved it.", "Done, it's in your notes."]
MONTHS = ["January", "March", "April", "June", "August", "September", "November"]


def _capital(text: str) -> str:
    return text[0].upper() + text[1:]


def _yours(text: str) -> str:
    """The assistant repeats the words of the user: my sister's -> your sister's."""
    return "your " + text[3:] if text.startswith("my ") else text


def _small_talk(rng: R) -> Turns:
    question, answer = rng.choice(ANSWERS)
    return [user(question), says(answer)]


def _request(rng: R, group: str, **fixed) -> tuple[str, str]:
    """One way to say it, and the question of the assistant."""
    sentences, question, _ = UNCLEAR[group]
    words = {name: rng.choice(options) for name, options in CHOICES.items()}
    first, last, step = NUMBERS.get(group, (3, 60, 1))
    words["n"] = number_words(rng.randrange(first, last + 1, step))
    words |= fixed
    spoken = {name: _yours(word) for name, word in words.items()}
    return _capital(rng.choice(sentences).format(**words)), _capital(question.format(**spoken))


def ask_back_turn(rng: R) -> tuple[str, Turns]:
    group = rng.choice(sorted(UNCLEAR))
    sentence, question = _request(rng, group)
    before: Turns = []
    if UNCLEAR[group][2]:
        if rng.random() < 0.35:
            before = _small_talk(rng)
        opener = rng.choice([*START, "And "] if before else START)
        if opener and not sentence.startswith(("I ", "I'm ", "Plus", "Times")):
            sentence = opener + sentence[0].lower() + sentence[1:]
    return f"ask-{group}", [*before, user(sentence), says(question)]


def _sum(rng: R, kind: str) -> tuple[str, str, str, str]:
    """Group, number in words, what is missing in words, and the expression."""
    n = rng.randint(3, 12)
    whole = n * rng.randint(6, 40)
    other = rng.randint(13, 90)
    return {
        "bill": ("bill", number_words(n), f"{number_words(whole)} euros", f"{whole} / {n}"),
        "add": ("add", number_words(n), number_words(other), f"{other} + {n}"),
        "multiply": ("multiply", number_words(n), number_words(other), f"{other} * {n}"),
        "pieces": ("pieces", number_words(n), f"{number_words(other)} euros", f"{n} * {other}"),
        "wage": ("wage", number_words(n), f"{number_words(other)} euros", f"{n} * {other}"),
        "percent-of": (
            "percent-of",
            number_words(n * 5),
            number_words(other * 10),
            f"{other * 10} * {n * 5} / 100",
        ),
    }[kind]


SUMS = ["add", "bill", "multiply", "pieces", "percent-of", "wage"]
MONEY = {"bill", "pieces", "wage"}


def _say_result(kind: str, answer: str) -> str:
    return f"That's {answer} euros." if kind in MONEY else f"That's {answer}."


def ask_then_do_turn(rng: R) -> tuple[str, Turns]:
    kind = rng.choice([*SUMS, "find", "told", "to-do"])
    if kind in SUMS:
        group, number, missing, expression = _sum(rng, kind)
        sentence, question = _request(rng, group, n=number)
        work, answer = work_out(expression)
        end = [user(_capital(missing) + "."), *work, says(_say_result(kind, answer))]
    elif kind == "find":
        sentence, question = _request(rng, "again")
        topic = rng.choice(TOPICS)
        end = [
            user(_capital(topic[1]) + "."),
            *look_for(topic),
            says(f"I found it in {file_name(topic[2])}, on line {topic[3]}."),
        ]
    elif kind == "told":
        person = rng.choice(CHOICES["person"])
        sentence, question = _request(rng, "told", person=person)
        said = rng.choice(SAID)
        note = _capital(f"{person} said {said}.")
        end = [user(_capital(said) + "."), *save_note(note, rng), says(rng.choice(DONE))]
    else:
        verb = rng.choice(sorted(NEEDS))
        sentence, question = _request(rng, "to-do", verb=verb)
        things = rng.choice(NEEDS[verb])
        note = _capital(f"{verb} {things}.")
        end = [user(_capital(things) + "."), *save_note(note, rng), says(rng.choice(DONE))]
    return f"then-{kind}", [user(sentence), says(question), *end]


def complete_turn(rng: R) -> tuple[str, Turns]:
    """The same wishes, but nothing is missing."""
    kind = rng.choice([*SUMS, "area", "find", "birthday", "topic", "said-before", "told"])
    if kind in SUMS:
        _, n, missing, expression = _sum(rng, kind)
        sentence = {
            "add": f"Add {n} to {missing}.",
            "bill": f"Split a bill of {missing} between {n} of us.",
            "multiply": f"Multiply {missing} by {n}.",
            "pieces": f"I'm buying {n} of them at {missing} each. How much is that?",
            "percent-of": f"Give me {n} percent of {missing}.",
            "wage": f"How much do I earn in {n} hours at {missing} an hour?",
        }[kind]
        work, answer = work_out(expression)
        turns = [user(sentence), *work, says(_say_result(kind, answer))]
    elif kind == "area":
        a, b, room = rng.randint(3, 9), rng.randint(3, 12), rng.choice(CHOICES["room"])
        work, answer = work_out(f"{a} * {b}")
        size = f"{number_words(a)} by {number_words(b)} metres"
        turns = [
            user(f"Work out the area of the {room}, it's {size}."),
            *work,
            says(f"The {room} has {answer} square metres."),
        ]
    elif kind == "find":
        topic = rng.choice(TOPICS)
        turns = [
            user(f"Search again, this time for {topic[1]}."),
            *look_for(topic),
            says(f"I found it in {file_name(topic[2])}, on line {topic[3]}."),
        ]
    elif kind == "birthday":
        owner, month, date = (rng.choice(CHOICES["owner"]), rng.choice(MONTHS), rng.randint(1, 28))
        note = f"{_capital(owner)} birthday is on {date} {month}."
        turns = [
            user(f"Write down {owner} birthday, it's on {date} {month}."),
            *save_note(note, rng),
            says(rng.choice(DONE)),
        ]
    elif kind == "topic":
        topic, fact = rng.choice(
            [
                ("the car", "it needs new tyres"),
                ("the garden", "the fence is broken"),
                ("the trip", "we have to check in online"),
                ("work", "my holiday starts in August"),
                ("my thesis", "the second chapter is too long"),
            ]
        )
        turns = [
            user(f"I want to note something about {topic}, {fact}."),
            *save_note(f"{_capital(topic)}: {fact}.", rng),
            says(rng.choice(DONE)),
        ]
    elif kind == "told":
        person, said = rng.choice(CHOICES["person"]), rng.choice(SAID)
        turns = [
            user(f"Note what {person} told me, {said}."),
            *save_note(_capital(f"{person} said {said}."), rng),
            says(rng.choice(DONE)),
        ]
    else:  # "what you just said" is clear, because there is an answer to point at
        before = _small_talk(rng)
        sentence = rng.choice(
            ["Write down what you just said.", "Keep your last answer in my notes."]
        )
        turns = [
            *before,
            user(sentence),
            *save_note(before[1]["content"], rng),
            says(rng.choice(DONE)),
        ]
    return f"complete-{kind}", turns


def remark_turn(rng: R) -> tuple[str, Turns]:
    place = rng.randrange(len(REMARKS))
    return f"remark-{place}", [user(REMARKS[place][0]), says(REMARKS[place][1])]


PLAN: dict[str, tuple[int, Callable]] = {
    "ask_back": (170, ask_back_turn),
    "ask_then_do": (45, ask_then_do_turn),
    "complete": (70, complete_turn),
    "remark": (len(REMARKS), remark_turn),
}
