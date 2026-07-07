# Chagu Common Tool Protocol

This document sketches a small protocol for local AI resource management. The
goal is not to invent another model API. The goal is to give Chagu-like systems
a common way to describe work, resources, scheduling policy, and backend
capabilities.

## Problem

Local AI tools usually talk directly to a model server:

```text
client -> Ollama / llama.cpp / MLX / vLLM
```

That works until the machine has multiple clients and one constrained GPU. Then
the missing layer becomes obvious:

- no shared queue
- no priority classes
- no memory admission policy
- no model residency policy
- no backend-aware routing
- no way to say "this is interactive" versus "this is background"

The common protocol lives one layer higher:

```text
client -> Chagu resource manager -> model/tool backends
```

## Core Objects

### Request

```json
{
  "id": "req_123",
  "kind": "chat.generate",
  "priority": 5,
  "model": "qwen2.5-coder:32b",
  "class": "interactive",
  "input": {
    "messages": []
  },
  "limits": {
    "num_ctx": 8192,
    "num_predict": 512,
    "max_wait_ms": 30000
  },
  "policy": {
    "allow_remote": true,
    "allow_context_shrink": true,
    "prefer_loaded_model": true
  }
}
```

### Resource Estimate

```json
{
  "model_weights_gb": 22.5,
  "kv_cache_gb": 4.0,
  "runtime_overhead_gb": 2.0,
  "total_gb": 28.5,
  "confidence": "rough"
}
```

### Backend Capability

```json
{
  "id": "local-mac-ollama",
  "type": "ollama",
  "hardware": "apple-metal",
  "supports": ["chat.generate", "embeddings"],
  "models": ["llama3.2:3b", "qwen2.5-coder:32b"],
  "limits": {
    "max_loaded_models": 1,
    "recommended_num_ctx": 8192
  }
}
```

## Scheduling Policy

The minimal useful policy is:

```python
queue_key = (
    request.priority,
    0 if request.model == loaded_model else 1,
    request.sequence,
)
```

That means:

- urgent work runs before background work
- same-model work is favored when urgency is equal
- arrival order stays stable inside the same priority/model-affinity group

This small tuple captures the first practical win: avoid model-swap thrash
without building a full distributed inference system.

## Request Classes

Suggested classes:

```text
0 validator / safety / urgent interactive
5 normal interactive
10 daemon work
20 batch/background
```

The exact values do not matter. What matters is that clients say what kind of
work they are submitting.

## Admission Decisions

A resource manager can answer:

```json
{
  "decision": "accepted",
  "backend": "local-mac-ollama",
  "changes": {
    "num_ctx": 4096
  },
  "reason": "lowered context to avoid memory pressure"
}
```

Possible decisions:

- `accepted`
- `queued`
- `modified`
- `routed_remote`
- `rejected`

Possible modifications:

- lower context
- lower batch size
- choose smaller quant/model
- route to remote CUDA box
- delay until current model drains

## Tool Calls

The same resource manager can schedule tools, not just model calls:

```json
{
  "kind": "tool.run",
  "tool": "triton.benchmark",
  "priority": 20,
  "resources": {
    "needs_cuda": true,
    "estimated_vram_gb": 8
  }
}
```

This gives Chagu one common queue for local model work, benchmark work, and
background automation.

## Security Notes

Do not put secrets in request logs. Redact:

- API keys
- OAuth tokens
- SSH keys
- browser cookies
- model provider credentials
- local file contents unless explicitly captured for debugging

The protocol should be observable without becoming a credential leak.

## First Implementation Target

The prototype target is intentionally small:

- one local Ollama backend
- one priority queue
- same-model affinity
- `/generate`
- `/health`
- queue wait time metric
- backend latency metric

Once that works, add OpenAI-compatible endpoints and remote routing.
