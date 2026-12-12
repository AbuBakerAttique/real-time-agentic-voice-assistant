"""The single source of truth for how conversations become model input.

Training and inference must both call `use_project_template`, so the model never
learns a format it will not see when it is running.
"""

from pathlib import Path
from typing import Any

TEMPLATE_PATH = Path(__file__).parent / "templates" / "qwen3_instruct.jinja"


def use_project_template(tokenizer: Any) -> Any:
    """Replace the tokenizer's built-in chat template with ours and return it.

    Works with a Hugging Face tokenizer and with mlx-lm's TokenizerWrapper.
    """
    tokenizer.chat_template = TEMPLATE_PATH.read_text(encoding="utf-8")
    return tokenizer
