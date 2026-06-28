# Ollama GPU Broker Design

The broker is a scheduling-layer optimization for local LLM workloads.

It does not make the model faster by changing math kernels. It makes the system
less wasteful by controlling how requests reach a single constrained backend.

## Problem

On one local GPU, especially with large quantized models, multiple clients can
cause:

- model swap thrash
- memory pressure
- starvation of interactive work
- manual pause/resume juggling
- accidental parallelism that makes everything slower

The backend is usually already doing competent low-level compute. The missing
piece is often orchestration.

## Current Prototype

`scripts/ollama_gpu_broker.py` exposes:

- `POST /generate`
- `GET /health`

Features:

- one queue in front of one Ollama backend
- lower numeric priority runs first
- slight preference for same-model requests
- `keep_alive` default to reduce immediate unload/reload churn
- stdlib-only implementation

## Non-Goals

- tensor parallelism
- splitting one model across machines
- replacing llama.cpp/Metal kernels
- production auth, TLS, or multi-tenant isolation

## Useful Next Steps

1. Add request classes:
   - interactive
   - validation
   - daemon/background
   - batch

2. Add fairness:
   - weighted round-robin
   - max consecutive jobs per class
   - aging so low-priority jobs eventually run

3. Add model residency policy:
   - pin one model
   - batch same-model requests
   - delay cross-model swaps when a same-model request is queued

4. Add memory-aware admission:
   - reject known-too-large requests
   - limit `num_ctx`
   - cap parallel prompt processing

5. Add metrics:
   - queue wait time
   - backend time
   - model switch count
   - tokens per second
   - failure rate

6. Add OpenAI-compatible endpoint shape:
   - `/v1/chat/completions`
   - `/v1/completions`

7. Add config file:
   - model aliases
   - priority rules
   - host allowlist
   - default options per model

## Why This Beats a Custom Kernel Here

If the machine is an Apple Silicon laptop running Ollama, Triton is the wrong
backend. The GPU compute path is Metal/llama.cpp/ggml/MLX.

More importantly, the visible pain is often not raw compute. It is scheduling.
A custom kernel cannot stop two clients from forcing repeated model swaps. A
broker can.
