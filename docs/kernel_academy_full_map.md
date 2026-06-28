# Kernel Academy Full Companion Map

Source: <https://kernelacademy.dev/>

The example link pointed at Module 4, but the whole course is useful. Here is a
compact map of the full arc, plus what to build after each module.

## 1. Hello, Triton

**Goal:** understand Triton's block-of-data programming model.

Lessons:

- What is Triton?
- A Short Note on GPUs
- The GPU Programming Model
- Your First Kernel: Vector Addition

Puzzles:

- Vector Multiply
- ReLU
- Matrix-Vector Multiply

Build next:

- `vector_add`
- `vector_mul`
- `relu`
- one-row-at-a-time matvec

Key mental model: a Triton program handles a block, not a single CUDA thread.

## 2. Memory & Pointers

**Goal:** get comfortable with pointer arithmetic, offsets, strides, and masks.

Lessons:

- Pointers and Offsets
- Masks and Boundary Handling

Puzzles:

- Reverse Array
- Strided Copy

Build next:

- reverse copy
- every-kth-element gather
- masked copy for non-multiple block sizes
- column reads from row-major matrices

Key mental model: `ptr + offsets` makes a vector of addresses. Masks keep the
tail of each block safe.

## 3. Element-wise Operations

**Goal:** write activation kernels and learn why fusion matters.

Lessons:

- Activation Functions
- Fusing Operations

Puzzles:

- Fused GELU + Scale
- Fused GELU + Bias Add

Build next:

- ReLU, sigmoid, and GELU
- `x * scale + bias`
- `gelu(x * scale + bias)`
- compare one fused kernel against multiple PyTorch ops

Key mental model: fusion saves memory traffic and avoids extra kernel launches.

## 4. Reductions

**Goal:** reduce values inside a block and apply the row-per-program pattern.

Lessons:

- Block Reductions
- Softmax

Puzzles:

- Row-wise Normalize
- Row-wise Max
- Matrix-Vector Multiply over Wide Rows

Build next:

- row sum
- row max
- row normalization
- stable softmax
- wide-row reduction that loops over chunks

Key mental model: use the neutral masked value for the reduction. For sum use
`0.0`, for max use `-inf`, for min use `inf`, and for product use `1.0`.

See also:

- `mod4_reductions_lab.py`
- `fused_softmax.py`

## 5. Matrix Multiplication

**Goal:** move from 1D blocks to 2D grids and tiled matrix operations.

Lessons:

- 2D Grids and Indexing
- Matrix Multiplication

Puzzles:

- Vector Dot Product
- Outer Product

Build next:

- transpose
- dot product
- outer product
- naive tiled matmul
- matmul with masks for ragged matrix sizes

Key mental model: 2D program IDs choose an output tile; `tl.dot` multiplies
block tiles and maps to efficient hardware paths.

## 6. Advanced Kernels

**Goal:** connect the basics to production transformer patterns.

Lessons:

- Layer Normalization
- Online Softmax & Flash Attention
- Autotuning

Puzzles:

- Fused Softmax + Temperature Scaling
- Fused Residual Add + LayerNorm

Build next:

- layer norm with gamma and beta
- residual add + layer norm
- temperature-scaled softmax
- online softmax over chunks
- autotuned block sizes

Key mental model: production kernels are usually about reducing memory movement,
choosing good tile shapes, and keeping numerical stability.

## 7. Quantization

**Goal:** understand 4-bit packing, group-wise dequantization, and inference
memory savings.

Lessons:

- Why Quantization Matters
- Dequantization Kernel

Puzzles:

- 4-bit Dequantize
- 4-bit Quantize

Build next:

- pack eight 4-bit values into one int32
- unpack nibbles with shifts and masks
- group-wise dequantization
- dequantize-and-multiply toy inference kernel

Key mental model: quantized inference kernels often operate directly on packed
storage, unpacking only the data needed for the current tile.

## Suggested Build Order

1. Vector add
2. Masked vector copy
3. Strided gather
4. Fused activation
5. Row sum and row max
6. Stable softmax
7. Transpose
8. Dot product and outer product
9. Tiled matmul
10. LayerNorm
11. Online softmax
12. INT4 dequantization

That sequence turns the course into a ladder: memory first, fusion second,
reductions third, then tiling and transformer-style kernels.
