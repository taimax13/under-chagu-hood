# Under Chagu Hood: Resource Management

Chagu should not be just a model picker or a chat wrapper. The interesting layer
is under the hood: how local AI work is scheduled against limited memory,
limited GPU time, and different backend capabilities.

This repo is a proposal for that layer.

## Core Belief

Local AI systems fail less often because the model is bad and more often because
resources are unmanaged.

The symptoms look familiar:

- two jobs fight for one GPU
- a background task starves the interactive path
- a 32B model gets unloaded right before another 32B request arrives
- context length is chosen emotionally instead of by memory budget
- one laptop is asked to behave like a workstation, server, and batch cluster

This is not a prompt problem. It is resource management.

## Chagu Resource Manager

A Chagu-style resource manager would sit between clients and local/remote model
backends:

```text
clients
  -> Chagu resource manager
    -> local Ollama / llama.cpp / MLX
    -> remote CUDA box
    -> cloud fallback
```

Its job is to answer practical questions:

- Which model should run this request?
- Should this job wait, run now, or be rejected?
- Is the currently loaded model worth keeping warm?
- Would this request cause memory pressure?
- Can a small model preprocess the work before a larger model sees it?
- Should interactive work preempt background work?

## Policies To Try

### 1. Priority Classes

```text
0 validator / safety / urgent interactive
5 normal interactive
10 daemon work
20 batch/background
```

Lower number runs first.

### 2. Same-Model Batching

If the currently warm model is `qwen2.5-coder:32b`, prefer queued requests for
that model before switching to another large model. This reduces load/unload
thrash.

### 3. Memory-Aware Admission

Before a request runs, estimate:

```text
model weights + KV cache + backend overhead + OS headroom
```

Then cap or reject unsafe requests:

- lower `num_ctx`
- delay the job
- route to remote GPU
- ask for a smaller quant

### 4. Split Processing

Use smaller local models for:

- routing
- chunk summaries
- extraction
- classification
- formatting

Use larger models for:

- final synthesis
- code generation
- hard reasoning

This keeps the expensive model focused on the tokens that matter.

### 5. Backend-Aware Routing

Apple Silicon path:

```text
Metal / MLX / llama.cpp / ggml
```

NVIDIA path:

```text
CUDA / Triton / PyTorch / vLLM / FlashAttention
```

The manager should not pretend these are the same. It should route work based on
what the hardware is good at.

## Current Prototype

The repo currently includes:

- `scripts/ollama_gpu_broker.py`: one priority queue in front of Ollama
- `scripts/ollama_split_processing.py`: map-reduce and route modes
- `triton/`: CUDA/Triton literacy examples for appropriate hardware

The broker is intentionally small. It is a seed, not the final system.

## Future Shape

A stronger Chagu resource manager could add:

- OpenAI-compatible API
- model aliases and routing rules
- per-model memory budgets
- queue metrics
- weighted fairness
- same-model drain windows
- model keep-alive policy
- local/remote fallback
- Apple MLX backend experiments
- NVIDIA/vLLM backend experiments

## The Point

The naive question is:

```text
Can we write a faster kernel?
```

The better Chagu question is:

```text
Why are we making the GPU do the wrong work at the wrong time?
```

Sometimes the winning optimization is not a kernel. It is a queue.
