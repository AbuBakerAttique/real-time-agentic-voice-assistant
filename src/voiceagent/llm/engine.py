"""Local LLM inference with MLX."""

from collections.abc import Iterator

from voiceagent.core.settings import Settings
from voiceagent.llm.chat_template import use_project_template


class LLMEngine:
    def __init__(self, settings: Settings | None = None):
        from mlx_lm import load

        self.settings = settings or Settings()
        path = self.settings.model_path(self.settings.llm_model)
        self.model, tokenizer = load(str(path))
        self.tokenizer = use_project_template(tokenizer)

    def stream(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Yield the reply piece by piece as tokens are generated."""
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        prompt = self.tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, return_dict=False
        )
        temp = self.settings.temperature if temperature is None else temperature
        for response in stream_generate(
            self.model,
            self.tokenizer,
            prompt,
            max_tokens=max_tokens or self.settings.max_tokens,
            sampler=make_sampler(temp=temp),
        ):
            yield response.text

    def warm_up(self) -> None:
        """Compile the kernels now, not on the user's first turn."""
        self.generate([{"role": "user", "content": "Hi"}], max_tokens=2)

    def generate(self, messages: list[dict], **kwargs) -> str:
        return "".join(self.stream(messages, **kwargs))
