# You Cannot Win Formula 1 on a Bicycle, Even an Expensive One

There is a strange kind of naivety in software.

In almost every other engineering discipline, people understand that tools have
domains. Nobody expects to win Formula 1 in a luxury SUV. Nobody buys the most
expensive bicycle in the shop and asks why it cannot beat a race car on a track.
Nobody looks at a beautiful kitchen knife and says: "Can this drill through
concrete?"

But in software, we do this constantly.

We buy an expensive laptop and assume it should behave like a workstation. We
see "GPU" in the specs and assume it means "CUDA-class accelerator." We hear
"unified memory" and assume it means "infinite VRAM." We install a 32B model
locally, watch memory pressure climb, and then wonder why the machine cannot
also keep three more models warm, serve requests, run an IDE, browser, Docker,
and maybe train something on the side.

The hardware is not bad. The expectation is.

And in one recent local-LLM experiment, the fix was not a faster kernel at all.
It was a broker.

## The Kernel You Wanted Was a Scheduler

Here is the honest answer for many local Ollama experiments: a custom GPU kernel
will not help.

Wrong layer. Wrong hardware. Wrong bottleneck.

On Apple Silicon, Triton is not the normal practical path. Triton targets
NVIDIA CUDA and some AMD paths. An Apple M4 Pro is Metal, not CUDA. The
Apple-native equivalent is MLX, Metal shaders, or the Metal backend inside
llama.cpp.

But even if you could write the perfect custom shader, it probably would not fix
the pain you were feeling.

If `ollama ps` shows the GPU saturated during generation, a 32B model is already
pressing against memory bandwidth. The Metal kernels in llama.cpp are not naive
toy code. A hand-written shader might shave a few percent after weeks of work,
but it will not change the shape of the system.

The real pain in local multi-model work is often not compute:

```text
model-swap thrash: unload 28 GB, load 23 GB, repeat
single-slot contention: daemon and validator both want the GPU
manual pause/resume: SIGSTOP as a scheduling policy
starvation: one workload quietly blocks the other
```

That is not a kernel problem.

That is an orchestration problem.

The useful thing to build is a small GPU broker in front of Ollama:

```text
clients -> broker queue -> one controlled Ollama backend
```

The broker does the unglamorous work that actually changes the experience:

- keep one queue instead of accidental contention
- apply priority and fairness
- let validator jobs preempt background jobs
- batch same-model requests together
- avoid loading a 32B model, unloading it, then immediately loading it again
- keep one model warm when the next request needs the same model
- reject, delay, or shrink requests that would cause memory pressure, for
  example by lowering context or batch size

The core policy can be tiny:

```python
priority = request.priority
same_model_bonus = 0 if request.model == loaded_model else 1
queue_key = (priority, same_model_bonus, request.sequence)
```

The tuple is the policy: sort by priority first, use model affinity as the
tiebreaker, then preserve arrival order. Lower priority numbers run first. If
two jobs have similar urgency, the broker prefers the one that uses the
already-loaded model. That is not sophisticated distributed inference. It is
just respecting the cost of moving tens of gigabytes around.

This is the "kernel for managing the GPU" people often imagine. It just lives
one layer higher.

A perfect fused kernel does not help if the system spends its life swapping
models. A scheduler does.

## A MacBook Is Not a Bad Machine

This is not an anti-Mac argument. Apple Silicon machines are excellent. An M4
Pro MacBook with 48 GB unified memory is genuinely impressive. For local
development, MLX experiments, Ollama, llama.cpp, Metal acceleration, video,
battery life, and general engineering, it is a beautiful tool.

But it is not an RTX 5090 box.

It is not an H100 server.

It is not a CUDA workstation.

And that distinction matters.

The Mac has one integrated Apple GPU using unified memory through Metal. NVIDIA
GPUs have dedicated high-bandwidth VRAM, CUDA, Tensor Cores, mature kernel
tooling, Triton support, Nsight profilers, and an ecosystem built around deep
learning workloads.

Both are "GPUs" in the same way both a bicycle and a Formula 1 car are
"vehicles."

True, technically.

Misleading, practically.

## The Software World Loves Abstract Words Too Much

Software people love abstractions. We say things like:

```text
GPU acceleration
local inference
AI workload
high performance
optimized backend
```

These words are useful, but they flatten reality.

A GPU is not just a GPU. Memory bandwidth matters. VRAM capacity matters. Kernel
launch overhead matters. Tensor Core support matters. Driver maturity matters.
Compiler support matters. Profiling tools matter. Thermal envelopes matter.
Power limits matter.

A laptop GPU and a desktop GPU are not separated only by price. They are
separated by physics.

A MacBook Pro may cost more than a custom Linux box with an NVIDIA card, but
price is not architecture. Expensive does not mean specialized. Premium does not
mean appropriate.

This is where software naivety hits the floor.

## The 32B Model Problem

Take a 32B parameter model.

Quantized to Q4, it may need roughly 18-22 GB just for weights. Q5 may push into
the 22-26 GB range. Then you add KV cache. Then runtime overhead. Then macOS.
Then your browser. Then your editor. Then whatever else is alive on the machine.

Suddenly, your 48 GB Mac does not feel like 48 GB.

Because it never was "48 GB for your model." It was 48 GB shared by the whole
machine.

This is not failure. This is accounting.

And if you try to keep multiple 32B models resident, the machine pushes back.
Not because it is weak, but because you are asking it to do a job that belongs
to a different class of hardware.

## Kernel Optimization Is Not Magic Dust

There is another fantasy: "Can we optimize it with kernels?"

Sometimes yes. Often, not in the way people imagine.

On NVIDIA, you can reach for CUDA, Triton, FlashAttention, custom fused kernels,
tensor core matmul, quantized kernels, and detailed profiling. That ecosystem is
built for this kind of work.

On Apple Silicon, the path is different: Metal, MLX, llama.cpp, ggml, Metal
Performance Shaders, unified memory-aware execution. You can optimize, but you
are optimizing for Apple's stack, not pretending it is CUDA.

You do not "Triton" a Mac GPU in the normal practical sense. You Metal it. You
MLX it. You use llama.cpp's Metal backend. You choose better quantization. You
reduce context. You quantize the KV cache. You avoid keeping huge models alive
when you do not need them.

That is optimization.

Not wishing the hardware were something else.

## The Humility of Hardware

If your goal is local coding assistance, a MacBook with Ollama can be excellent.

If your goal is learning CUDA and Triton kernel optimization, get access to an
NVIDIA GPU.

If your goal is running 32B and 70B models comfortably with experimentation
room, VRAM matters more than the logo on the lid.

If your goal is serious kernel work, the boring answer is still boring:

```text
Linux
NVIDIA GPU
CUDA
Triton
Nsight
enough VRAM
```

But for local AI agents on constrained machines, the better question is often
not:

```text
Can we write a faster kernel?
```

It is:

```text
Why are we making the GPU do the wrong work at the wrong time?
```

That question leads to queues, priorities, model residency, memory budgets,
split processing, and backend-aware routing. It leads to a system that knows the
difference between Apple Metal, NVIDIA CUDA, local inference, and remote
fallback.

That is less glamorous than pretending every performance problem is a kernel
problem. It is also much more useful.

Software encourages the belief that everything is malleable. Add an abstraction.
Install a package. Swap a backend. Use a better compiler. Quantize. Cache. Fuse.
Optimize.

And yes, sometimes that works beautifully.

But eventually, the machine says no.

Memory says no. Bandwidth says no. Thermals say no. Drivers say no. The compiler
says no. The profiler says, very politely, "you are bound by physics."

That moment is healthy.

It reminds us that software does not float above the world. It runs on silicon,
power, heat, memory channels, cache lines, and buses.

The best engineers are not the ones who pretend hardware limits do not exist.
They are the ones who understand the limits clearly enough to do beautiful work
inside them.

So yes, buy the expensive laptop if it fits your life.

But do not ask it to be a race car.

And definitely do not blame the bicycle when it loses the Grand Prix.
