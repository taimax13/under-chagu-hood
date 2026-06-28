# Kernel Academy Module 4 Notes

Source page: <https://kernelacademy.dev/module/mod-4/lesson/mod-4-lesson-1>

I could not fetch that direct route as a standalone page, but the Kernel Academy
single-page app bundle exposes the module metadata. Module 4 is **Reductions**,
and lesson 1 is **Block Reductions**.

## Core Idea

A reduction combines multiple values into a smaller value, usually one scalar.
The lesson focuses on block-local reductions such as:

```python
total = tl.sum(x, axis=0)
maximum = tl.max(x, axis=0)
minimum = tl.min(x, axis=0)
```

For matrices, the clean beginner pattern is:

```python
row = tl.program_id(0)
cols = tl.arange(0, BLOCK_SIZE)
values = tl.load(x_ptr + row * stride + cols, mask=cols < n_cols, other=0.0)
result = tl.sum(values, axis=0)
```

That is the "one program per row" move. It is perfect for row sums, row max,
row normalization, and simple softmax when each row fits in one block.

## Mask Values Matter

Pick the masked `other` value so it cannot change the answer:

- Sum: use `0.0`
- Max: use `-float("inf")`
- Min: use `float("inf")`
- Product: use `1.0`

## The Brilliant Bit

Softmax is just reductions wearing a little costume:

```python
shifted = x - tl.max(x, axis=0)
numerator = tl.exp(shifted)
denominator = tl.sum(numerator, axis=0)
y = numerator / denominator
```

Subtracting the max keeps the exponentials numerically stable. The row still
sums to 1, but the kernel avoids overflow.

## Files In This Mini Lab

- `mod4_reductions_lab.py`: row sum, row max, row normalize, and softmax.
- `fused_softmax.py`: a smaller standalone softmax benchmark.

Run on a CUDA machine:

```bash
python3 -m pip install -r requirements.txt
python3 mod4_reductions_lab.py --rows 4096 --cols 1024 --dtype float16
```
