#!/usr/bin/env python3
"""A compact Triton fused softmax demo.

This file implements row-wise softmax as a single Triton kernel and compares it
against torch.softmax. It is meant to be small enough to study and useful enough
to benchmark.
"""

from __future__ import annotations

import argparse
import math
import statistics

import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(
    x_ptr,
    y_ptr,
    n_cols: tl.constexpr,
    stride_xm: tl.constexpr,
    stride_ym: tl.constexpr,
    block_size: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, block_size)
    mask = offsets < n_cols

    x = tl.load(x_ptr + row * stride_xm + offsets, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)
    numerator = tl.exp(x)
    denominator = tl.sum(numerator, axis=0)
    y = numerator / denominator

    tl.store(y_ptr + row * stride_ym + offsets, y, mask=mask)


def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    """Return softmax(x, dim=-1) for a contiguous 2D CUDA tensor."""
    if x.ndim != 2:
        raise ValueError("expected a 2D tensor")
    if not x.is_cuda:
        raise ValueError("expected a CUDA tensor")
    if not x.is_contiguous():
        x = x.contiguous()

    n_rows, n_cols = x.shape
    block_size = triton.next_power_of_2(n_cols)
    if block_size > 131_072:
        raise ValueError("row is too wide for this single-program softmax demo")

    y = torch.empty_like(x)
    _softmax_kernel[(n_rows,)](
        x,
        y,
        n_cols,
        x.stride(0),
        y.stride(0),
        block_size,
        num_warps=_num_warps(block_size),
    )
    return y


def _num_warps(block_size: int) -> int:
    if block_size >= 2048:
        return 8
    if block_size >= 512:
        return 4
    return 1


def _time_cuda(fn, warmup: int, iters: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    samples_ms = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples_ms.append(start.elapsed_time(end))

    return statistics.mean(samples_ms), statistics.stdev(samples_ms) if iters > 1 else 0.0


def _gbps(shape: tuple[int, int], dtype: torch.dtype, ms: float) -> float:
    element_size = torch.empty((), dtype=dtype).element_size()
    # Approximate read + write traffic. Softmax has more internal work, but this
    # makes framework-to-framework comparison easy to scan.
    bytes_moved = math.prod(shape) * element_size * 2
    return bytes_moved / (ms / 1000.0) / 1e9


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark a Triton fused softmax kernel.")
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--cols", type=int, default=1024)
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Run this on an NVIDIA GPU with CUDA.")

    dtype = getattr(torch, args.dtype)
    torch.manual_seed(0)
    x = torch.randn((args.rows, args.cols), device="cuda", dtype=dtype)

    actual = triton_softmax(x)
    expected = torch.softmax(x, dim=-1)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

    triton_ms, triton_std = _time_cuda(lambda: triton_softmax(x), args.warmup, args.iters)
    torch_ms, torch_std = _time_cuda(lambda: torch.softmax(x, dim=-1), args.warmup, args.iters)

    print(f"shape: {tuple(x.shape)}, dtype: {x.dtype}")
    print(f"triton: {triton_ms:8.4f} ms +/- {triton_std:6.4f}  {_gbps(tuple(x.shape), x.dtype, triton_ms):8.2f} GB/s")
    print(f"torch:  {torch_ms:8.4f} ms +/- {torch_std:6.4f}  {_gbps(tuple(x.shape), x.dtype, torch_ms):8.2f} GB/s")
    print(f"speedup: {torch_ms / triton_ms:0.2f}x")


if __name__ == "__main__":
    main()
