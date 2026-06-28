# Ollama Split Processing Notes

This is the practical local-resource pattern:

```text
small/local model -> cheap chunk work
strong/local-or-remote model -> final synthesis
```

It does **not** split one model across machines. It splits the workload around
the model.

## Why This Helps

On a constrained laptop, one 32B model can fit, but it may leave little room for
long context, multiple resident models, or parallel requests. The workaround is
to avoid asking the big model to do every token of work.

Use the small model for:

- chunk summaries
- routing
- extraction
- classification
- formatting

Use the big model for:

- final synthesis
- code generation
- hard reasoning
- decisions that need the full compressed context

## Two Useful Topologies

Single laptop:

```text
Mac M4 Pro / 48 GB
Ollama small model for chunking
Ollama 32B model for final answer
```

Laptop plus one GPU box:

```text
Mac laptop
  -> small local model, private preprocessing

Linux/NVIDIA box
  -> 32B/70B model, CUDA/Triton-friendly backend
```

The second setup is often cheaper and more capable than trying to force every
job onto one expensive laptop.

## Example

Start Ollama on both machines. On the GPU box, expose Ollama on the network only
inside a trusted LAN/VPN.

```bash
python3 ollama_split_processing.py notes.txt \
  --local-host http://127.0.0.1:11434 \
  --strong-host http://gpu-box.local:11434 \
  --local-model llama3.2:3b \
  --strong-model qwen2.5-coder:32b \
  --mode map-reduce
```

For a single Mac:

```bash
python3 ollama_split_processing.py notes.txt \
  --local-model llama3.2:3b \
  --strong-model qwen2.5-coder:32b \
  --strong-num-ctx 8192
```

## Real Kernel Optimization Angle

For Apple Silicon:

- llama.cpp Metal backend
- MLX
- KV cache size and quantization
- GGUF quant choice
- prompt batching

For NVIDIA:

- CUDA
- Triton
- FlashAttention
- fused dequant + matmul/matvec
- Nsight profiling

The shared principle is the same: keep data movement low, keep memory resident,
and avoid doing expensive work twice.
