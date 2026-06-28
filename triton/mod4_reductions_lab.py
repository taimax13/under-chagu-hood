#!/usr/bin/env python3
"""Kernel Academy Module 4 companion: block reductions in Triton.

This lab focuses on the row-per-program pattern:

    one Triton program -> one matrix row -> one block reduction

It includes row sum, row max, row normalization, and stable softmax kernels.
"""

from __future__ import annotations

import argparse
import math
import statistics

import torch
import triton
import triton.language as tl


@triton.jit
def _row_sum_kernel(x_ptr, y_ptr, n_cols: tl.constexpr, stride_xm: tl.constexpr, block_size: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, block_size)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0)
    y = tl.sum(x, axis=0)
    tl.store(y_ptr + row, y)


@triton.jit
def _row_max_kernel(x_ptr, y_ptr, n_cols: tl.constexpr, stride_xm: tl.constexpr, block_size: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, block_size)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=-float("inf"))
    y = tl.max(x, axis=0)
    tl.store(y_ptr + row, y)


@triton.jit
def _row_normalize_kernel(
    x_ptr,
    y_ptr,
    n_cols: tl.constexpr,
    stride_xm: tl.constexpr,
    stride_ym: tl.constexpr,
    eps: tl.constexpr,
    block_size: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, block_size)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0)

    mean = tl.sum(x, axis=0) / n_cols
    centered = tl.where(mask, x - mean, 0.0)
    variance = tl.sum(centered * centered, axis=0) / n_cols
    normalized = centered * tl.rsqrt(variance + eps)

    tl.store(y_ptr + row * stride_ym + cols, normalized, mask=mask)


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
    cols = tl.arange(0, block_size)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=-float("inf"))

    shifted = x - tl.max(x, axis=0)
    numerator = tl.exp(shifted)
    denominator = tl.sum(numerator, axis=0)
    y = numerator / denominator

    tl.store(y_ptr + row * stride_ym + cols, y, mask=mask)


def row_sum(x: torch.Tensor) -> torch.Tensor:
    x, n_rows, n_cols, block_size = _prepare(x)
    y = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
    _row_sum_kernel[(n_rows,)](x, y, n_cols, x.stride(0), block_size, num_warps=_num_warps(block_size))
    return y


def row_max(x: torch.Tensor) -> torch.Tensor:
    x, n_rows, n_cols, block_size = _prepare(x)
    y = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
    _row_max_kernel[(n_rows,)](x, y, n_cols, x.stride(0), block_size, num_warps=_num_warps(block_size))
    return y


def row_normalize(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x, n_rows, n_cols, block_size = _prepare(x)
    y = torch.empty_like(x)
    _row_normalize_kernel[(n_rows,)](
        x,
        y,
        n_cols,
        x.stride(0),
        y.stride(0),
        eps,
        block_size,
        num_warps=_num_warps(block_size),
    )
    return y


def softmax(x: torch.Tensor) -> torch.Tensor:
    x, n_rows, n_cols, block_size = _prepare(x)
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


def _prepare(x: torch.Tensor) -> tuple[torch.Tensor, int, int, int]:
    if x.ndim != 2:
        raise ValueError("expected a 2D tensor")
    if not x.is_cuda:
        raise ValueError("expected a CUDA tensor")
    if not x.is_contiguous():
        x = x.contiguous()
    n_rows, n_cols = x.shape
    block_size = triton.next_power_of_2(n_cols)
    if block_size > 131_072:
        raise ValueError("this simple lab expects each row to fit in one Triton block")
    return x, n_rows, n_cols, block_size


def _num_warps(block_size: int) -> int:
    if block_size >= 2048:
        return 8
    if block_size >= 512:
        return 4
    return 1


def _bench(fn, warmup: int, iters: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.mean(samples), statistics.stdev(samples) if len(samples) > 1 else 0.0


def _gbps(shape: tuple[int, int], dtype: torch.dtype, ms: float, passes: int = 2) -> float:
    bytes_moved = math.prod(shape) * torch.empty((), dtype=dtype).element_size() * passes
    return bytes_moved / (ms / 1000.0) / 1e9


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Module 4-style Triton reduction kernels.")
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--cols", type=int, default=1024)
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Run this on an NVIDIA GPU with CUDA.")

    dtype = getattr(torch, args.dtype)
    torch.manual_seed(4)
    x = torch.randn((args.rows, args.cols), device="cuda", dtype=dtype)

    torch.testing.assert_close(row_sum(x), x.float().sum(dim=1), rtol=1e-2, atol=1e-2, check_dtype=False)
    torch.testing.assert_close(row_max(x), x.float().max(dim=1).values, rtol=1e-2, atol=1e-2, check_dtype=False)
    torch.testing.assert_close(row_normalize(x), torch.nn.functional.layer_norm(x, (args.cols,)), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(softmax(x), torch.softmax(x, dim=1), rtol=1e-2, atol=1e-2)

    print(f"shape: {tuple(x.shape)}, dtype: {x.dtype}")
    for name, ours, ref, passes in (
        ("row_sum", lambda: row_sum(x), lambda: x.sum(dim=1), 1),
        ("row_max", lambda: row_max(x), lambda: x.max(dim=1).values, 1),
        ("normalize", lambda: row_normalize(x), lambda: torch.nn.functional.layer_norm(x, (args.cols,)), 2),
        ("softmax", lambda: softmax(x), lambda: torch.softmax(x, dim=1), 2),
    ):
        ours_ms, ours_std = _bench(ours, args.warmup, args.iters)
        ref_ms, _ = _bench(ref, args.warmup, args.iters)
        print(
            f"{name:9s} triton {ours_ms:8.4f} ms +/- {ours_std:6.4f} "
            f"{_gbps(tuple(x.shape), x.dtype, ours_ms, passes):8.2f} GB/s "
            f"speedup {ref_ms / ours_ms:5.2f}x"
        )


if __name__ == "__main__":
    main()
