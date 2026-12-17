"""Numbers and times the way people say them, and the mistakes of speech recognition."""

import random
import re

_ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

# What speech recognition writes instead. Only words where the meaning stays clear.
_SOUNDS_LIKE = {
    "four": "for", "two": "too", "eight": "ate", "one": "won", "write": "right", "buy": "by",
    "know": "no", "see": "sea", "week": "weak", "hour": "our", "there": "their", "new": "knew",
    "by": "buy", "where": "wear", "whole": "hole", "find": "fined", "our": "hour",
}  # fmt: skip


def number_words(value: int) -> str:
    if value < 20:
        return _ONES[value]
    if value < 100:
        tens, ones = divmod(value, 10)
        return _TENS[tens] + (f" {_ONES[ones]}" if ones else "")
    if value < 1000:
        hundreds, rest = divmod(value, 100)
        return f"{_ONES[hundreds]} hundred" + (f" and {number_words(rest)}" if rest else "")
    if value < 1_000_000:
        thousands, rest = divmod(value, 1000)
        link = " and " if 0 < rest < 100 else " "
        return f"{number_words(thousands)} thousand" + (link + number_words(rest) if rest else "")
    raise ValueError(value)


def say(value: int | float, rng: random.Random) -> str:
    """Parakeet writes numbers sometimes as words and sometimes as digits, so we use both."""
    if rng.random() < 0.35:
        return str(value)
    whole, _, decimals = str(value).partition(".")
    words = number_words(int(whole))
    return words + (" point " + " ".join(_ONES[int(d)] for d in decimals) if decimals else "")


def euros(amount: float) -> str:
    """People say "163 euros 50", not "163.5 euros"."""
    whole, cents = divmod(round(amount * 100), 100)
    return f"{whole} euro{'s' * (whole != 1)}" + (f" {cents:02d}" if cents else "")


def say_price(amount: float, rng: random.Random) -> str:
    """A price in the user's sentence: "4.50 euros" or "four euros fifty"."""
    if rng.random() < 0.35:
        return f"{amount:.2f} euros"
    whole, cents = divmod(round(amount * 100), 100)
    return f"{number_words(whole)} euros" + (f" {number_words(cents)}" if cents else "")


def clock(hour: int, minute: int) -> str:
    part = "in the morning" if hour < 12 else "in the afternoon" if hour < 18 else "in the evening"
    if (hour, minute) == (12, 0):
        return "noon"
    return f"{(hour - 1) % 12 + 1}:{minute:02d} {part}"


def misheard(text: str, rng: random.Random) -> str:
    """Make a sentence look like the transcript of unclear speech."""
    words = re.sub(r"[.,?!]", "", text[0].lower() + text[1:]).split()
    places = [i for i, word in enumerate(words) if word in _SOUNDS_LIKE]
    if places:
        place = rng.choice(places)
        words[place] = _SOUNDS_LIKE[words[place]]
    for _ in range(rng.randint(1, 2)):
        place = rng.randrange(len(words))
        kind = rng.random()
        if kind < 0.65:
            words.insert(place, rng.choice(["um", "uh", "er", "like", "you know"]))
        else:
            words.insert(place, words[place])  # a repeated word
    return " ".join(words)
