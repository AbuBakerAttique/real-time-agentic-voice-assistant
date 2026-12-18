"""Turn conversations into token ids, and mark the tokens that the model should learn.

The model reads the whole conversation, but only its own messages count for the loss. Otherwise it
would also learn to write user questions and tool results. Wrong calls listed in `skip` do not
count either.
"""

import random
from dataclasses import dataclass

import numpy as np

from ml.data.example import PROMPTS, TrainExample
from ml.evaluation.run import MINIMAL_PROMPT

PAD_TO = 64  # few different lengths, so that MLX has to compile few versions of the step


@dataclass
class Tokens:
    ids: list[int]
    learn: list[bool]  # for each token: should the model learn to write it


def system_prompt(example: TrainExample, epoch: int) -> str:
    """Our own examples alternate between the detailed and the one-sentence prompt."""
    if example.prompt != "agent":
        return PROMPTS[example.prompt]
    start = random.Random(example.id).randrange(2)
    return MINIMAL_PROMPT if (start + epoch) % 2 else PROMPTS["agent"]


def tokenize(tokenizer, example: TrainExample, epoch: int = 0) -> Tokens:
    """Split exactly where generation starts and ends, as it happens when the assistant runs."""
    messages = [{"role": "system", "content": system_prompt(example, epoch)}, *example.messages]

    def render(count: int, generate: bool) -> str:
        return tokenizer.apply_chat_template(
            messages[:count], tools=example.tools, tokenize=False, add_generation_prompt=generate
        )

    ids: list[int] = []
    learn: list[bool] = []

    def add(text: str, learned: bool) -> None:
        new = tokenizer.encode(text, add_special_tokens=False)
        ids.extend(new)
        learn.extend([learned] * len(new))

    done = ""
    for index, message in enumerate(messages):
        if message["role"] != "assistant" or index - 1 in example.skip:
            continue
        before, after = render(index, True), render(index + 1, False)
        if not (before.startswith(done) and after.startswith(before)):
            raise ValueError(f"{example.id}: the template changes earlier messages")
        add(before[len(done) :], False)
        # The end mark is learned too, otherwise the model would not know when to stop.
        add(after[len(before) :].rstrip("\n"), True)
        done = after.rstrip("\n")
    return Tokens(ids, learn)


def make_batch(items: list[Tokens]) -> tuple[np.ndarray, np.ndarray]:
    longest = max(len(item.ids) for item in items)
    width = 1 + PAD_TO * -(-(longest - 1) // PAD_TO)
    ids = np.zeros((len(items), width), np.int32)
    learn = np.zeros((len(items), width), np.float32)
    for row, item in enumerate(items):
        ids[row, : len(item.ids)] = item.ids
        learn[row, : len(item.ids)] = item.learn
    return ids, learn


def epoch_order(lengths: list[int], batch_size: int, seed: int, epoch: int) -> list[list[int]]:
    """Groups of examples for one pass through the data.

    It depends only on the seed and the epoch, so a continued run sees the same batches. Examples
    of similar length go together, because padding is wasted work.
    """
    rng = random.Random(f"{seed}-{epoch}")
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i] // 100, rng.random()))
    groups = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(groups)
    return groups
