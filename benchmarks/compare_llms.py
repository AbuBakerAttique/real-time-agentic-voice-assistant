"""Quick model-selection check: tool calling, speed and memory.

This is a small hand-written check for choosing a base model. It is NOT the frozen
evaluation set, and these sentences must not be reused for training or testing.

    uv run python benchmarks/compare_llms.py qwen3-4b-instruct-4bit
    uv run python benchmarks/compare_llms.py qwen3.5-4b-4bit
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from voiceagent.core.settings import Settings, enforce_offline

enforce_offline()

HERE = Path(__file__).parent
SYSTEM = "You are a helpful voice assistant. Use a tool only when it is needed."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="folder name under models/")
    name = parser.parse_args().model

    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    from voiceagent.llm.chat_template import use_project_template

    settings = Settings()
    model, tokenizer = load(str(settings.model_path(name)))
    extra = {}
    if name.startswith("qwen3-"):
        use_project_template(tokenizer)
    else:
        extra["enable_thinking"] = False  # thinking would delay the spoken reply

    data = json.loads((HERE / "llm_selection_cases.json").read_text())
    tools = data["tools"]

    def run(text: str, with_tools: bool = True, max_tokens: int = 160):
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
            tools=tools if with_tools else None,
            add_generation_prompt=True,
            return_dict=False,
            **extra,
        )
        start, first, reply, last = time.perf_counter(), None, "", None
        for last in stream_generate(
            model, tokenizer, prompt, max_tokens=max_tokens, sampler=make_sampler(temp=0)
        ):
            first = first or time.perf_counter() - start
            reply += last.text
        return reply, first, last, len(prompt)

    def parse(reply: str) -> list[dict]:
        start, end = tokenizer.tool_call_start, tokenizer.tool_call_end
        calls = []
        for chunk in reply.split(start)[1:]:
            try:
                parsed = tokenizer.tool_parser(chunk.split(end)[0].strip(), tools)
            except Exception:  # a malformed call counts as no call
                continue
            calls += parsed if isinstance(parsed, list) else [parsed]
        return calls

    run("Hello")  # warm-up, not measured
    rows, first_tokens = [], []
    for case in data["cases"]:
        reply, first, _, prompt_tokens = run(case["say"])
        calls = parse(reply)
        called = calls[0]["name"] if calls else None
        arguments = json.dumps(calls[0]["arguments"]).lower() if calls else ""
        tool_ok = called == case["tool"] and len(calls) <= 1
        ok = tool_ok and all(word in arguments for word in case["contains"])
        first_tokens.append(first)
        rows.append(
            {
                "id": case["id"],
                "expected": case["tool"],
                "called": called,
                "tool_ok": tool_ok,
                "ok": ok,
                "reply": reply,
                "prompt_tokens": prompt_tokens,
            }
        )

    speeds = [
        run("Explain how a bicycle works.", with_tools=False, max_tokens=200)[2].generation_tps
        for _ in range(3)
    ]
    summary = {
        "model": name,
        "cases": len(rows),
        "correct_tool_choice": sum(r["tool_ok"] for r in rows),
        "correct_tool_and_arguments": sum(r["ok"] for r in rows),
        "median_first_token_s": round(statistics.median(first_tokens), 3),
        "median_tokens_per_s": round(statistics.median(speeds), 1),
        "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
        "failed": [r["id"] for r in rows if not r["ok"]],
    }
    out = HERE / "results" / f"selection_{name}.json"
    out.write_text(json.dumps({"summary": summary, "cases": rows}, indent=1) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
