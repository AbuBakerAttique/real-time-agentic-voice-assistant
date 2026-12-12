#!/usr/bin/env bash
# One-command setup for a fresh clone on an Apple Silicon Mac. Safe to run again.
#
#   ./scripts/setup_macos.sh                     set up everything
#   ./scripts/setup_macos.sh --with-comparison   also download Qwen3.5-4B
set -euo pipefail

cd "$(dirname "$0")/.."

fail() { echo "Error: $1" >&2; exit 1; }

[[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]] || fail "an Apple Silicon Mac is required."
command -v brew >/dev/null || fail "Homebrew is required: https://brew.sh"

echo "==> System libraries"
for package in uv ffmpeg espeak-ng; do
  if command -v "$package" >/dev/null; then
    echo "    $package already installed"
  else
    brew install "$package"
  fi
done

echo "==> Python environment"
uv sync --locked

echo "==> Models (large download on the first run)"
uv run python scripts/download_models.py "$@"

echo "==> Tests"
uv run pytest -q

echo
echo "Setup complete. Try it: uv run python scripts/try_model.py tts \"Hello\""
