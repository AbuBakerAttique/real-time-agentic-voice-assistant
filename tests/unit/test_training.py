"""The right tokens are learned, and a continued run equals an uninterrupted one."""

import json

import pytest
from ml.data.synthetic import generate
from ml.evaluation.run import MINIMAL_PROMPT
from ml.training.batches import epoch_order, make_batch, system_prompt, tokenize
from ml.training.train import Config, Trainer, add_lora, learning_rate

from voiceagent.core.settings import Settings
from voiceagent.llm.chat_template import use_project_template


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        path = Settings().model_path(Settings().llm_model)
    except FileNotFoundError:
        pytest.skip("the tokenizer is not downloaded")
    return use_project_template(transformers.AutoTokenizer.from_pretrained(str(path)))


@pytest.fixture(scope="module")
def examples():
    return generate(seed=7)


def config(**changes) -> Config:
    base = dict(name="t", data="", examples=None, valid=None, seed=1, steps=8, batch_size=2)
    base |= dict(learning_rate=1e-2, warmup_steps=2, rank=4, scale=2.0, layers=2, max_tokens=2048)
    return Config(**(base | dict(report_every=4, save_every=100, valid_every=0) | changes))


def test_only_the_assistants_good_messages_are_learned(tokenizer, examples):
    for example in [e for e in examples if e.skip][:5] + examples[::60]:
        tokens = tokenize(tokenizer, example)
        learned, part = [], []
        for token, learn in zip(tokens.ids, tokens.learn, strict=True):
            if learn:
                part.append(token)
            elif part:
                learned.append(tokenizer.decode(part))
                part = []
        learned.append(tokenizer.decode(part))
        wanted = [
            m
            for i, m in enumerate(example.messages)
            if m["role"] == "assistant" and i not in example.skip
        ]
        assert len(learned) == len(wanted)
        for text, message in zip(learned, wanted, strict=True):
            assert text.endswith("<|im_end|>") and "<|im_start|>" not in text
            for call in message.get("tool_calls", []):
                inside = text.split("<tool_call>\n")[1].split("\n</tool_call>")[0]
                assert json.loads(inside) == call
            assert message["content"] in text


def test_the_tokens_are_the_ones_the_running_assistant_sees(tokenizer, examples):
    example = next(e for e in examples if e.category == "calculate")
    tokens = tokenize(tokenizer, example)
    messages = [{"role": "system", "content": system_prompt(example, 0)}, example.messages[0]]
    prompt = tokenizer.apply_chat_template(
        messages, tools=example.tools, add_generation_prompt=True, return_dict=False
    )
    assert tokens.ids[: len(prompt)] == prompt
    assert not any(tokens.learn[: len(prompt)]) and tokens.learn[len(prompt)]


def test_both_prompts_are_used(examples):
    short = [system_prompt(e, 0) == MINIMAL_PROMPT for e in examples]
    assert 0.4 < sum(short) / len(short) < 0.6
    assert all(system_prompt(e, 0) != system_prompt(e, 1) for e in examples)


def test_an_epoch_uses_every_example_once():
    lengths = [100 + i for i in range(23)]
    groups = epoch_order(lengths, 4, seed=1, epoch=0)
    assert sorted(i for group in groups for i in group) == list(range(23))
    assert groups == epoch_order(lengths, 4, seed=1, epoch=0)
    assert groups != epoch_order(lengths, 4, seed=1, epoch=1)


def test_padding_is_never_learned(tokenizer, examples):
    items = [tokenize(tokenizer, e) for e in examples[:3]]
    ids, learn = make_batch(items)
    assert (ids.shape[1] - 1) % 64 == 0
    for row, item in enumerate(items):
        assert learn[row, len(item.ids) :].sum() == 0
        assert learn[row].sum() == sum(item.learn)


def test_learning_rate_rises_and_falls():
    c = config(steps=100, warmup_steps=10)
    rates = [learning_rate(c, step) for step in range(100)]
    assert rates[0] < rates[5] < rates[9] == pytest.approx(1e-2)
    assert rates[99] < rates[50] < rates[10]
    assert rates[99] == pytest.approx(1e-3, rel=0.05)


def small_trainer(tokenizer, examples, folder):
    mx = pytest.importorskip("mlx.core")
    from mlx_lm.models.qwen3 import Model, ModelArgs

    mx.random.seed(0)
    args = dict(model_type="qwen3", hidden_size=32, num_hidden_layers=2, intermediate_size=64)
    args |= dict(num_attention_heads=2, num_key_value_heads=1, head_dim=16, rms_norm_eps=1e-6)
    args |= dict(vocab_size=151936, max_position_embeddings=4096, rope_theta=1e6)
    model = Model(ModelArgs(**args, tie_word_embeddings=True))
    add_lora(model, config())
    return Trainer(model, tokenizer, config(), folder, examples[:6], examples[6:8])


def test_a_continued_run_equals_an_uninterrupted_one(tokenizer, examples, tmp_path):
    pytest.importorskip("mlx.core")
    from mlx.utils import tree_flatten

    whole = small_trainer(tokenizer, examples, tmp_path / "whole")
    whole.run(log=lambda text: None)
    first = small_trainer(tokenizer, examples, tmp_path / "parts")
    first.run(until=3, log=lambda text: None)
    second = small_trainer(tokenizer, examples, tmp_path / "parts")
    assert second.load() and second.step == 3
    second.run(log=lambda text: None)
    assert second.step == whole.step == 8
    for trained in (lambda t: t.model.trainable_parameters(), lambda t: t.optimizer.state):
        left, right = dict(tree_flatten(trained(whole))), dict(tree_flatten(trained(second)))
        assert left.keys() == right.keys()
        assert all((left[name] == right[name]).all().item() for name in left)
    assert whole.valid_loss() == second.valid_loss()


def test_other_settings_do_not_continue_an_old_run(tokenizer, examples, tmp_path):
    trainer = small_trainer(tokenizer, examples, tmp_path)
    trainer.save("last")
    trainer.config = config(learning_rate=0.5)
    with pytest.raises(SystemExit, match="other settings"):
        trainer.load()
