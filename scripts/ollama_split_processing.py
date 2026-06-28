#!/usr/bin/env python3
"""Under Chagu Hood: split-processing experiments for constrained local AI.

This is not tensor-parallel inference. Instead, it demonstrates a practical
pattern for laptop/local setups:

1. Split a long document into chunks.
2. Summarize chunks with a cheap/local model.
3. Synthesize the final answer with a stronger model, optionally on another GPU box.

Run one Ollama server on your laptop, or point --strong-host at a second machine:

    python3 ollama_split_processing.py notes.txt \
      --local-model qwen2.5:7b-instruct-q4_K_M \
      --strong-model qwen2.5-coder:32b-instruct-q4_K_M

    python3 ollama_split_processing.py notes.txt \
      --local-host http://127.0.0.1:11434 \
      --strong-host http://gpu-box.local:11434 \
      --local-model llama3.2:3b \
      --strong-model qwen2.5-coder:32b
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class OllamaEndpoint:
    host: str
    model: str
    num_ctx: int
    num_predict: int


def call_ollama(endpoint: OllamaEndpoint, prompt: str, system: str = "") -> str:
    url = endpoint.host.rstrip("/") + "/api/generate"
    payload = {
        "model": endpoint.model,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {
            "num_ctx": endpoint.num_ctx,
            "num_predict": endpoint.num_predict,
            "temperature": 0.2,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise SystemExit(f"Could not reach Ollama at {endpoint.host}: {exc}") from exc

    if "error" in data:
        raise SystemExit(f"Ollama error from {endpoint.host}: {data['error']}")
    return data.get("response", "").strip()


def chunk_words(text: str, words_per_chunk: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    if overlap >= words_per_chunk:
        raise ValueError("--overlap must be smaller than --words-per-chunk")

    chunks = []
    step = words_per_chunk - overlap
    for start in range(0, len(words), step):
        chunk = words[start : start + words_per_chunk]
        if chunk:
            chunks.append(" ".join(chunk))
    return chunks


def summarize_chunks(chunks: list[str], endpoint: OllamaEndpoint) -> list[str]:
    system = (
        "You compress text for a downstream model. Preserve facts, numbers, "
        "names, constraints, and open questions. Do not add speculation."
    )
    summaries = []
    for i, chunk in enumerate(chunks, start=1):
        prompt = f"Summarize chunk {i}/{len(chunks)} into dense technical notes:\n\n{chunk}"
        t0 = time.perf_counter()
        summary = call_ollama(endpoint, prompt, system=system)
        dt = time.perf_counter() - t0
        print(f"[map] chunk {i:03d}/{len(chunks):03d} via {endpoint.model} in {dt:0.1f}s", file=sys.stderr)
        summaries.append(summary)
    return summaries


def synthesize(summaries: list[str], endpoint: OllamaEndpoint, task: str) -> str:
    joined = "\n\n".join(f"## Chunk {i}\n{summary}" for i, summary in enumerate(summaries, start=1))
    system = (
        "You are a careful technical assistant. Use only the supplied notes. "
        "If evidence is missing, say what is missing."
    )
    prompt = f"{task}\n\nCompressed notes:\n\n{joined}"
    return call_ollama(endpoint, prompt, system=system)


def route_task(text: str, local: OllamaEndpoint, strong: OllamaEndpoint, task: str) -> tuple[str, str]:
    router_prompt = f"""Classify this task for local LLM processing.

Return exactly one word:
LOCAL if a small model can answer from the text.
STRONG if the answer needs stronger reasoning, coding, or synthesis.

Task: {task}

Text preview:
{text[:3000]}
"""
    decision = call_ollama(
        local,
        router_prompt,
        system="You are a strict router. Return only LOCAL or STRONG.",
    ).upper()
    chosen = strong if "STRONG" in decision else local
    answer = call_ollama(chosen, f"{task}\n\nText:\n{text}")
    return chosen.model, answer


def main() -> None:
    parser = argparse.ArgumentParser(description="Split-processing Ollama experiment.")
    parser.add_argument("input", nargs="?", help="Input text file. Reads stdin when omitted.")
    parser.add_argument("--local-host", default="http://127.0.0.1:11434")
    parser.add_argument("--strong-host", default=None, help="Defaults to --local-host.")
    parser.add_argument("--local-model", default="llama3.2:3b")
    parser.add_argument("--strong-model", default="qwen2.5-coder:32b")
    parser.add_argument("--local-num-ctx", type=int, default=4096)
    parser.add_argument("--strong-num-ctx", type=int, default=8192)
    parser.add_argument("--num-predict", type=int, default=512)
    parser.add_argument("--words-per-chunk", type=int, default=900)
    parser.add_argument("--overlap", type=int, default=80)
    parser.add_argument("--mode", choices=("map-reduce", "route"), default="map-reduce")
    parser.add_argument(
        "--task",
        default="Produce a concise technical summary with key decisions, risks, and next actions.",
    )
    args = parser.parse_args()

    text = Path(args.input).read_text(encoding="utf-8") if args.input else sys.stdin.read()
    if not text.strip():
        raise SystemExit("No input text provided.")

    strong_host = args.strong_host or args.local_host
    local = OllamaEndpoint(args.local_host, args.local_model, args.local_num_ctx, args.num_predict)
    strong = OllamaEndpoint(strong_host, args.strong_model, args.strong_num_ctx, args.num_predict)

    if args.mode == "route":
        model, answer = route_task(text, local, strong, args.task)
        print(f"Routed to: {model}\n")
        print(answer)
        return

    chunks = chunk_words(text, args.words_per_chunk, args.overlap)
    print(f"[split] {len(chunks)} chunks, local={local.model}, strong={strong.model}", file=sys.stderr)
    summaries = summarize_chunks(chunks, local)
    print("[reduce] synthesizing final answer", file=sys.stderr)
    print(synthesize(summaries, strong, args.task))


if __name__ == "__main__":
    main()
