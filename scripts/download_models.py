"""Download every model into ./models. This is the only step that needs the network."""

import argparse
import json
import os

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

from huggingface_hub import HfApi, snapshot_download  # noqa: E402

from voiceagent.core.settings import Settings  # noqa: E402

# local name -> (repo, pinned revision, file patterns)
MODELS: dict[str, tuple[str, str | None, list[str] | None]] = {
    "qwen3-4b-instruct-4bit": ("mlx-community/Qwen3-4B-Instruct-2507-4bit", None, None),
    "parakeet-tdt-0.6b-v2": (
        "mlx-community/parakeet-tdt-0.6b-v2",
        "8ae155301e23d820d82aa60d24817c900e69e487",
        None,
    ),
    "whisper-small": ("mlx-community/whisper-small-mlx", None, None),
    "kokoro-82m": (
        "mlx-community/Kokoro-82M-bf16",
        None,
        ["*.json", "*.safetensors", "voices/*.safetensors", "*.md"],
    ),
    "silero-vad": ("onnx-community/silero-vad", None, ["onnx/model.onnx", "LICENSE"]),
}
OPTIONAL = {
    "qwen3.5-4b-4bit": ("mlx-community/Qwen3.5-4B-MLX-4bit", None, None),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-comparison", action="store_true", help="also fetch Qwen3.5-4B")
    parser.add_argument(
        "--tokenizer-only", action="store_true", help="only the LLM tokenizer files (used by CI)"
    )
    args = parser.parse_args()

    settings = Settings()
    settings.models_dir.mkdir(exist_ok=True)
    lock_file = settings.models_dir.parent / "models.lock.json"
    lock = json.loads(lock_file.read_text()) if lock_file.exists() else {}

    wanted = MODELS | (OPTIONAL if args.with_comparison else {})
    if args.tokenizer_only:
        repo, revision, _ = MODELS[settings.llm_model]
        wanted = {settings.llm_model: (repo, revision, ["*.json", "*.txt", "*.jinja"])}
    for name, (repo, revision, patterns) in wanted.items():
        # Reuse the recorded commit so every machine gets identical weights.
        revision = revision or lock.get(name, {}).get("revision") or HfApi().model_info(repo).sha
        print(f"-> {name}: {repo} @ {revision[:8]}", flush=True)
        snapshot_download(
            repo,
            revision=revision,
            allow_patterns=patterns,
            local_dir=settings.models_dir / name,
        )
        lock[name] = {"repo": repo, "revision": revision}
        lock_file.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")

    if args.tokenizer_only:
        return

    print("-> embeddings:", settings.embedding_model, flush=True)
    from fastembed import TextEmbedding

    TextEmbedding(settings.embedding_model, cache_dir=str(settings.models_dir / "embeddings"))
    print("All models downloaded.")


if __name__ == "__main__":
    main()
