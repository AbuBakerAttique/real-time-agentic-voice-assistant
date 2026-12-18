"""Fine-tune the LLM with QLoRA.

    uv run --no-sync python -m ml.training.train configs/train/smoke.yaml
    uv run --no-sync python -m ml.training.train configs/train/v1.yaml

Ctrl+C stops it safely. The same command continues from the last saved step.

The 4-bit weights stay frozen. Beside some layers, two small matrices A and B are trained, and
their product is added to the layer's output. Only they are saved, as the "adapter".
"""

import argparse
import json
import math
import shutil
import signal
import subprocess
import time
from functools import partial
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ml.data.example import TrainExample
from ml.training.batches import epoch_order, make_batch, tokenize
from voiceagent.core.settings import PROJECT_ROOT, Settings, enforce_offline

PROCESSED = PROJECT_ROOT / "data/processed"
RUNS = PROJECT_ROOT / "models/adapters"


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^\w[\w.-]*$")
    data: str
    examples: int | None  # only the first N
    valid: str | None
    seed: int
    steps: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    warmup_steps: int = Field(ge=0)
    rank: int = Field(gt=0)
    scale: float
    layers: int = Field(gt=0)  # LoRA on the last N of 36 layers
    report_every: int = Field(gt=0)
    save_every: int = Field(gt=0)
    valid_every: int = Field(ge=0)  # 0: never
    max_tokens: int


def read_examples(name: str, limit: int | None) -> list[TrainExample]:
    lines = (PROCESSED / name).read_text(encoding="utf-8").splitlines()
    return [TrainExample.model_validate_json(line) for line in lines[:limit]]


def learning_rate(config: Config, step: int) -> float:
    """Rise slowly at the start, then fall along a cosine curve to a tenth."""
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    part = (step - config.warmup_steps) / max(1, config.steps - config.warmup_steps)
    return config.learning_rate * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * part)))


def swap_mb() -> float:
    text = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(text.split("used = ")[1].split("M")[0]) if "used = " in text else 0.0


def add_lora(model, config: Config) -> None:
    import mlx.core as mx
    from mlx_lm.tuner.utils import linear_to_lora_layers

    mx.random.seed(config.seed)
    model.freeze()
    lora = {"rank": config.rank, "scale": config.scale, "dropout": 0.0}
    linear_to_lora_layers(model, config.layers, lora)


class Trainer:
    """Holds the model, the optimizer and the position in the data."""

    def __init__(self, model, tokenizer, config: Config, folder: Path, examples, valid=()):
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_map

        self.mx = mx
        self.model, self.tokenizer, self.config, self.folder = model, tokenizer, config, folder
        self.examples = list(examples)
        self.valid = [tokenize(tokenizer, e) for e in valid]
        # With the detailed prompt in one epoch and the short one in the next, check both.
        both = [[len(tokenize(tokenizer, e, epoch).ids) for epoch in (0, 1)] for e in self.examples]
        self.lengths = [first for first, _ in both]
        if max([*map(max, both), *(len(t.ids) for t in self.valid)]) > config.max_tokens:
            raise ValueError("An example is longer than max_tokens. Nothing is cut off silently.")
        self.step = 0
        self.best = math.inf
        self.optimizer = optim.AdamW(learning_rate=config.learning_rate, weight_decay=0.01)
        self.optimizer.init(model.trainable_parameters())

        def loss(model, ids, learn):
            logits = model(ids[:, :-1])
            each = nn.losses.cross_entropy(logits.astype(mx.float32), ids[:, 1:])
            wanted = learn[:, 1:]
            return (each * wanted).sum(), wanted.sum()

        gradient = nn.value_and_grad(model, loss)
        state = [model.state, self.optimizer.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def update(ids, learn):
            (total, number), grads = gradient(model, ids, learn)
            grads = tree_map(lambda g: g / number, grads)
            grads, norm = optim.clip_grad_norm(grads, max_norm=1.0)
            self.optimizer.update(model, grads)
            return total / number, number, norm

        self._state, self._update, self._loss = state, update, loss

    # --- Saving and continuing ---

    def save(self, name: str) -> None:
        """Write to a temporary folder first, so that a crash never leaves half a checkpoint."""
        from mlx.utils import tree_flatten

        target, temporary = self.folder / name, self.folder / f".{name}.tmp"
        shutil.rmtree(temporary, ignore_errors=True)
        temporary.mkdir(parents=True)
        mx = self.mx
        weights = dict(tree_flatten(self.model.trainable_parameters()))
        mx.save_safetensors(str(temporary / "adapters.safetensors"), weights)
        optimizer = dict(tree_flatten(self.optimizer.state))
        mx.save_safetensors(str(temporary / "optimizer.safetensors"), optimizer)
        config = self.config
        lora = {"rank": config.rank, "scale": config.scale, "dropout": 0.0}
        files = {
            "adapter_config.json": {
                "fine_tune_type": "lora",
                "num_layers": config.layers,
                "lora_parameters": lora,
            },
            "state.json": {"step": self.step, "best": self.best, "config": config.model_dump()},
        }
        for file, content in files.items():
            (temporary / file).write_text(json.dumps(content, indent=2) + "\n")
        old = self.folder / f".{name}.old"
        shutil.rmtree(old, ignore_errors=True)
        if target.exists():
            target.rename(old)
        temporary.rename(target)
        shutil.rmtree(old, ignore_errors=True)

    def load(self, name: str = "last") -> bool:
        """Continue from a checkpoint. False if there is none."""
        from mlx.utils import tree_map_with_path

        source, old = self.folder / name, self.folder / f".{name}.old"
        if not source.exists() and old.exists():  # it crashed between the two renames
            old.rename(source)
        if not source.exists():
            return False
        state = json.loads((source / "state.json").read_text())
        if state["config"] != self.config.model_dump():
            raise SystemExit(
                f"{source} was made with other settings. Use a new name in the config file."
            )
        self.model.load_weights(str(source / "adapters.safetensors"), strict=False)
        saved = self.mx.load(str(source / "optimizer.safetensors"))
        # Fill the fresh state instead of replacing it: the file has no entries for frozen layers,
        # but the optimizer expects empty ones.
        filled = tree_map_with_path(lambda name, _: saved[name], self.optimizer.state)
        self.optimizer.state.update(filled)
        self.mx.eval(self.model.parameters(), self.optimizer.state)
        self.step, self.best = state["step"], state["best"]
        return True

    # --- Training ---

    def batch(self, step: int):
        per_epoch = math.ceil(len(self.examples) / self.config.batch_size)
        epoch, place = divmod(step, per_epoch)
        order = epoch_order(self.lengths, self.config.batch_size, self.config.seed, epoch)
        items = [tokenize(self.tokenizer, self.examples[i], epoch) for i in order[place]]
        ids, learn = make_batch(items)
        return self.mx.array(ids), self.mx.array(learn)

    def train_step(self) -> tuple[float, int]:
        self.optimizer.learning_rate = learning_rate(self.config, self.step)
        loss, number, norm = self._update(*self.batch(self.step))
        self.mx.eval(self._state, loss, number, norm)
        if not (math.isfinite(loss.item()) and math.isfinite(norm.item())):
            raise SystemExit("The loss is no longer a number. The last checkpoint is still good.")
        self.step += 1
        return loss.item(), int(number.item())

    def valid_loss(self) -> float:
        total = number = 0.0
        items = sorted(self.valid, key=lambda t: len(t.ids))
        for start in range(0, len(items), self.config.batch_size):
            ids, learn = make_batch(items[start : start + self.config.batch_size])
            losses, count = self._loss(self.model, self.mx.array(ids), self.mx.array(learn))
            self.mx.eval(losses, count)
            total += losses.item()
            number += count.item()
        return total / number

    def run(self, until: int | None = None, log=print) -> None:
        config, mx = self.config, self.mx
        last = min(until or config.steps, config.steps)
        stop = False

        def ask_to_stop(*_) -> None:
            nonlocal stop
            stop = True
            log("\nStopping after this step ...")

        try:
            previous = signal.signal(signal.SIGINT, ask_to_stop)
        except ValueError:  # not in the main thread
            previous = None
        self.folder.mkdir(parents=True, exist_ok=True)
        swap_before = swap_mb()
        losses, tokens, trained_s, recent = 0.0, 0, 0.0, 0
        try:
            with (self.folder / "metrics.jsonl").open("a", encoding="utf-8") as file:

                def record(**values) -> None:
                    file.write(json.dumps({"step": self.step, **values}) + "\n")
                    file.flush()

                def check_valid() -> None:
                    loss = self.valid_loss()
                    better = loss < self.best
                    record(valid_loss=loss)
                    log(f"step {self.step:>4}  valid loss {loss:.4f}{'  (best)' if better else ''}")
                    if better:
                        self.best = loss
                        self.save("best")

                if self.valid and config.valid_every and self.step == 0:
                    check_valid()
                while self.step < last and not stop:
                    begin = time.perf_counter()
                    loss, number = self.train_step()
                    trained_s += time.perf_counter() - begin
                    losses, tokens, recent = losses + loss, tokens + number, recent + 1
                    if self.step % config.report_every == 0 or self.step == last:
                        peak, swap = mx.get_peak_memory() / 1e9, swap_mb() - swap_before
                        seconds = trained_s / recent
                        record(
                            train_loss=losses / recent,
                            learning_rate=learning_rate(config, self.step - 1),
                            seconds_per_step=round(seconds, 3),
                            learned_tokens=tokens,
                            peak_gb=round(peak, 2),
                            swap_mb=round(swap),
                        )
                        log(
                            f"step {self.step:>4}/{config.steps}  loss {losses / recent:.4f}  "
                            f"{seconds:.2f} s/step  peak {peak:.1f} GB  swap {swap:+.0f} MB  "
                            f"about {(config.steps - self.step) * seconds / 60:.0f} min left"
                        )
                        losses, tokens, trained_s, recent = 0.0, 0, 0.0, 0
                    if self.valid and config.valid_every and self.step % config.valid_every == 0:
                        check_valid()
                    if self.step % config.save_every == 0:
                        self.save("last")
                self.save("last")
        finally:
            if previous is not None:
                signal.signal(signal.SIGINT, previous)
        state = "Finished" if self.step >= config.steps else "Stopped"
        log(f"{state} at step {self.step}. Saved in {self.folder}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--until", type=int, help="stop at this step, for a trial")
    args = parser.parse_args()
    config = Config.model_validate(yaml.safe_load(args.config.read_text()))

    enforce_offline()
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.tuner.trainer import grad_checkpoint

    from voiceagent.llm.chat_template import use_project_template

    settings = Settings()
    print(f"Loading {settings.llm_model} ...", flush=True)
    # Keep the model in GPU memory, and give unused buffers back instead of collecting them.
    mx.set_wired_limit(int(mx.device_info()["max_recommended_working_set_size"]))
    mx.set_cache_limit(2 * 1024**3)
    model, tokenizer = load(str(settings.model_path(settings.llm_model)))
    use_project_template(tokenizer)
    add_lora(model, config)
    # Forget the results inside each layer and compute them again when needed: slower, but it
    # needs much less memory.
    grad_checkpoint(model.layers[0])
    examples = read_examples(config.data, config.examples)
    valid = read_examples(config.valid, None) if config.valid else []
    trainer = Trainer(model, tokenizer, config, RUNS / config.name, examples, valid)
    if trainer.load():
        print(f"Continuing from step {trainer.step}.")
    trainer.run(until=args.until, log=partial(print, flush=True))


if __name__ == "__main__":
    main()
