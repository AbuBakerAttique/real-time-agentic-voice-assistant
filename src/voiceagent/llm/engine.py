"""Local LLM inference with MLX.

Prompt caching: before it can write, the model must read the whole prompt (prefill),
and its result for every token is kept in the KV cache. Each turn's prompt starts with
the same tokens as the previous turn's prompt and reply, so that cache is kept between
calls and only the new tokens are read. The cache is cut back to the longest common
prefix of token ids, so a changed system prompt, other tools or a cleared history are
handled correctly, just more slowly.

Replies can differ in wording from an uncached run even at temperature 0: reading a
prompt in parts rounds differently from reading it at once, which can flip a near-tie
between two words. Splitting a prompt without any reuse has a similar effect.

The engine holds one cache and is not thread-safe. Run every call on the MLX worker.
"""

from collections.abc import Iterator

from voiceagent.core.settings import Settings
from voiceagent.llm.chat_template import use_project_template


def common_prefix_length(a: list[int], b: list[int]) -> int:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return min(len(a), len(b))


class LLMEngine:
    def __init__(self, settings: Settings | None = None):
        from mlx_lm import load

        self.settings = settings or Settings()
        path = self.settings.model_path(self.settings.llm_model)
        adapter = self.settings.llm_adapter
        if adapter and not (adapter / "adapters.safetensors").exists():
            raise FileNotFoundError(f"There are no trained weights in {adapter}")
        self.model, tokenizer = load(str(path), adapter_path=str(adapter) if adapter else None)
        self.tokenizer = use_project_template(tokenizer)
        self._lora = [m for m in self.model.modules() if hasattr(m, "lora_a")]
        self._cache = None
        self._cached_tokens: list[int] = []  # the tokens self._cache has already read
        self.reused_tokens = 0  # of the last prompt; for benchmarks and tests

    def stream(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        adapter: bool = True,
    ) -> Iterator[str]:
        """Yield the reply piece by piece as tokens are generated.

        `adapter=False` answers with the original weights, for work the adapter was not
        trained for. The adapter is a separate small sum added to the original layers, so
        multiplying it by zero switches it off without loading a second model.
        """
        if not adapter and self._lora:
            yield from self._stream_original(messages, tools, temperature, max_tokens)
            return
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        prompt: list[int] = self.tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, return_dict=False
        )
        temp = self.settings.temperature if temperature is None else temperature
        cache, self.reused_tokens = self._take_cache(prompt)
        generated: list[int] = []
        try:
            for response in stream_generate(
                self.model,
                self.tokenizer,
                prompt[self.reused_tokens :],
                max_tokens=max_tokens or self.settings.max_tokens,
                sampler=make_sampler(temp=temp),
                prompt_cache=cache,
            ):
                generated.append(response.token)
                yield response.text
        except GeneratorExit:  # the caller stopped early; what was read is still valid
            self._keep_cache(cache, prompt + generated)
            raise
        self._keep_cache(cache, prompt + generated)

    def _stream_original(self, *args) -> Iterator[str]:
        scales = [layer.scale for layer in self._lora]
        # What the trained model has read does not fit the original one, and the other way round.
        kept = self._cache, self._cached_tokens
        self._cache, self._cached_tokens = None, []
        try:
            for layer in self._lora:
                layer.scale = 0.0
            yield from self.stream(*args)
        finally:
            for layer, scale in zip(self._lora, scales, strict=True):
                layer.scale = scale
            self._cache, self._cached_tokens = kept

    def _take_cache(self, prompt: list[int]) -> tuple[list, int]:
        """Return a cache holding a prefix of `prompt`, and the length of that prefix.

        The engine lets go of the cache until the reply ends, so if generation fails
        half-way, a damaged cache is never reused.
        """
        from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache

        cache, cached = self._cache, self._cached_tokens
        self._cache, self._cached_tokens = None, []
        # At least one token must be read again to predict the next one.
        shared = min(common_prefix_length(cached, prompt), len(prompt) - 1)
        if not self.settings.prompt_cache or not shared or not can_trim_prompt_cache(cache):
            return make_prompt_cache(self.model), 0
        trim_prompt_cache(cache, len(cached) - shared)
        return cache, shared

    def _keep_cache(self, cache: list, tokens: list[int]) -> None:
        # The last generated token has been sampled but not always read by the model.
        self._cache, self._cached_tokens = cache, tokens[: cache[0].offset]

    def warm_up(self, system_prompt: str | None = None, tools: list[dict] | None = None) -> None:
        """Do the slow first-time work now, not on the user's first turn.

        Compiles the kernels and, given the system prompt, reads it into the prompt cache.
        Pass the same tools as later, because they are written into the system message.
        The first real turn then shares that prefix and only has to read the question.
        """
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        self.generate([*messages, {"role": "user", "content": "Hi"}], tools=tools, max_tokens=2)

    def generate(self, messages: list[dict], **kwargs) -> str:
        return "".join(self.stream(messages, **kwargs))
