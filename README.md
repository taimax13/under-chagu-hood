# Local GPU Orchestration Lab

Experiments and proposals for running local LLM workloads on constrained GPU
machines without pretending every GPU is the same kind of GPU.

The project has two tracks:

- **Apple/Ollama orchestration:** scheduling, split processing, and model
  residency tricks for one local GPU and unified memory.
- **CUDA/Triton learning:** small kernels for machines that actually have an
  NVIDIA/AMD backend suitable for Triton.

## Why This Exists

A custom kernel is often the wrong answer for local Ollama pain. On Apple
Silicon, Triton is the wrong hardware layer, and the bottleneck is often not the
math kernel anyway. The pain is usually:

- model swap thrash
- single-GPU contention
- long context memory pressure
- background jobs starving interactive work

So this repo starts with the higher-ROI layer: a tiny broker in front of Ollama.

## Contents

```text
scripts/
  ollama_gpu_broker.py          Priority queue in front of one Ollama backend
  ollama_split_processing.py    Map-reduce/routing pattern for local + strong models

triton/
  fused_softmax.py              Compact Triton softmax benchmark
  mod4_reductions_lab.py        Row sum, row max, normalize, softmax

docs/
  gpu_broker_design.md          Broker concept and future work
  formula1_hardware_fit.md      Medium-style hardware-fit essay
  ollama_split_processing_notes.md
  kernel_academy_full_map.md
  kernel_academy_mod4_notes.md
```

## Quick Start: Ollama Broker

Start Ollama normally, then run:

```bash
python3 scripts/ollama_gpu_broker.py \
  --backend http://127.0.0.1:11434 \
  --port 18080
```

Send requests to the broker instead of directly to Ollama:

```bash
curl -s http://127.0.0.1:18080/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"llama3.2:3b","prompt":"say hi","priority":5}'
```

Lower `priority` values run first. Same-model requests get a small preference to
reduce model swap thrash.

Health check:

```bash
curl http://127.0.0.1:18080/health
```

## Quick Start: Split Processing

Use a small local model for chunk summaries and a stronger model for final
synthesis:

```bash
python3 scripts/ollama_split_processing.py notes.txt \
  --local-model llama3.2:3b \
  --strong-model qwen2.5-coder:32b \
  --strong-num-ctx 8192
```

Or point the strong model at another machine:

```bash
python3 scripts/ollama_split_processing.py notes.txt \
  --local-host http://127.0.0.1:11434 \
  --strong-host http://gpu-box.local:11434 \
  --local-model llama3.2:3b \
  --strong-model qwen2.5-coder:32b
```

## Triton Track

Install dependencies on a CUDA/ROCm machine:

```bash
python3 -m pip install -r requirements-triton.txt
```

Run:

```bash
python3 triton/fused_softmax.py --rows 4096 --cols 1024 --dtype float16
python3 triton/mod4_reductions_lab.py --rows 4096 --cols 1024 --dtype float16
```

These scripts are intentionally not Apple GPU scripts. On Mac, the comparable
stack is Metal, MLX, llama.cpp, and ggml.

## Project Status

Prototype. The broker is deliberately tiny and stdlib-only so it is easy to
inspect, modify, and throw away. It is not an authenticated production proxy.

## License

MIT
