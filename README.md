# flashattention-cuda

A FlashAttention forward pass written from scratch in CUDA for the RTX 4090. It incorporates tiled keys and values, online softmax with no materialized attention matrix, and multi-head launches.

This is a personal project I wrote to understand what FlashAttention is and sharpen my memory management skills. At 16 heads and T = 4096 it runs at 20.5 TFLOP/s in FP32, which is 2.8x faster than PyTorch's unfused attention and 90% of the speed of PyTorch's fused FP32 kernel. See section 7 for how to read those numbers.

## 1. Overview

| File | What It Is |
|---|---|
| `flash_cpu.cpp` | CPU attention, written out step by step. The reference point and explains the math behind the kernel |
| `basekernel.cu` | The naive GPU attention. Materializes the full T x T score matrix in global memory |
| `flashattention.cu` | The actual kernel. Tiled, fused, online softmax, multi-head |
| `test_flash.cu` | Correctness across 16 sequence lengths, one head |
| `test_heads.cu` | Correctness across 1, 3 and 8 heads, every head checked against the CPU |
| `bench_flash.cu` | Naive vs flash, one head |
| `bench_heads.cu` | Multi-head throughput, one launch per measurement |
| `bench_pytorch.py` | PyTorch reference timings at the same shapes |
| `prof/prof_heads.cu` | One profiled launch for Nsight Compute |

## 2. Quick Start

```
make test                  # 16 sequence lengths + multi-head correctness
make bench                 # naive vs flash, one head, T = 512 to 4096
make heads                 # flash at 1, 16 and 32 heads
python bench_pytorch.py    # PyTorch at the same shapes (needs PyTorch with CUDA)
```

Note: this requires CUDA and an sm_89 card to run.

## 3. The Idea

Standard attention computes S = QK^T / sqrt(D), softmaxes it, and then multiplies by V. The issue is that S is T x T, and at T = 4096, that is 64 MB written to global memory and read back, for a result that is thrown away.

FlashAttention does the same math but in a different order:

1. **Tile the keys and values.** Take one block of BC keys at a time and compute only those scores for the query rows this block owns.

2. **Consume the block immediately.** Accumulate the scores into a running output and discard them. S is never stored.

3. **Online softmax.** You cannot normalize without the row max, and you do not have it yet. Carry two scalars per row: `m`, the largest score seen so far, and `l`, the running sum of exp. Normalize against the current `m`. When a later block contains a bigger score, `m` was wrong, so correct all the accumulated work with one multiply:
`l = l * correction + new`, `O_acc = O_acc * correction + new`

4. **Normalize once, at the end.** Divide `O_acc` by the final `l`.

The result is identical to standard attention to within float rounding. Worst observed absolute value error against the CPU reference is 1.7e-07.

## 4. Configuration and Shape

```
D  = 64     # head dimension
BR = 64     # query rows per block
BC = 32     # keys and values staged in shared memory per trip
TH = 256    # threads per block
```

Each block owns 64 query rows of one head. Inside the block, threads work in groups of 8. Each group owns 2 query rows, and each thread in the group owns 8 of the 64 columns of both rows. A thread keeps its 8 columns of Q and its 8 columns of the output accumulator in registers for each of its 2 rows.

For every key in a tile, each thread computes a partial dot product over its 8 columns. A 3-step `__shfl_xor_sync` butterfly (partners 1, 2, 4) adds the 8 partial sums, so every thread in the group ends up holding the full score. The max, `l`, and the correction are then computed redundantly by all 8 threads, which avoids another round of communication. K, V and the output all move as `float4`, two per thread per row.

Multi-head runs in one launch. The grid is `ceil(T / BR) * H` blocks. Each block computes its head as `blockIdx.x / ceil(T / BR)` and its chunk within that head as `blockIdx.x % ceil(T / BR)`, then offsets every global Q, K, V and O row by `T * head`.

`ptxas` reports 128 registers per thread, 16384 bytes of shared memory, and an 8 byte stack frame (4 bytes of spill stores). `__launch_bounds__(256, 2)` holds registers at 128, so 2 blocks fit per SM, which is 16 warps per SM.

## 5. Results

Measured on an RTX 4090, CUDA 13.5, driver 610.57.04, FP32 throughout. Every kernel is checked against the CPU reference before anything is timed.

**Correctness.** `test_flash` covers 16 sequence lengths from T = 1 to T = 512, chosen to land on and around every tile boundary. `test_heads` covers 1, 3 and 8 heads at 10 lengths from T = 1 to T = 1000, with the output pre-filled with NaN so any element the kernel fails to write shows up. A separate check at T = 1000, 2048, 4095 and 4096 also passes. Worst absolute error across all of them is 1.7e-07.

**Multi-head throughput** (`make heads`):

| T | 16 heads ms | 16 heads TFLOP/s | 32 heads ms | 32 heads TFLOP/s |
|---|---|---|---|---|
| 512 | 0.066 | 16.38 | 0.122 | 17.62 |
| 1024 | 0.216 | 19.90 | 0.453 | 18.98 |
| 2048 | 0.808 | 21.26 | 1.730 | 19.87 |
| 4096 | 3.356 | 20.48 | 6.892 | 19.94 |

**Against PyTorch** (`bench_pytorch.py`, torch 2.14.1+cu130, TF32 disabled, 16 heads). "Fused" is PyTorch's memory-efficient attention kernel. "Unfused" is matmul, softmax and matmul as separate kernels, which writes the full score matrix.

| T | This kernel | PyTorch fused | PyTorch unfused | % of fused speed | vs unfused |
|---|---|---|---|---|---|
| 512 | 0.066 ms | 0.077 ms | 0.118 ms | 117% | 1.79x faster |
| 1024 | 0.216 | 0.214 | 0.575 | 99% | 2.66x faster |
| 2048 | 0.808 | 0.783 | 2.356 | 97% | 2.92x faster |
| 4096 | 3.356 | 3.027 | 9.368 | 90% | 2.79x faster |

PyTorch's fused path was checked against an FP64 reference (worst error 6.5e-07), so it is a true FP32 kernel, not TF32.

**One head vs my naive kernel** (`make bench`):

| T | Naive ms | Flash ms | Speedup | S Matrix The Naive Kernel Writes |
|---|---|---|---|---|
| 512 | 14.888 | 0.061 | 242.3x | 1.0 MB |
| 1024 | 29.858 | 0.120 | 249.4x | 4.0 MB |
| 2048 | 59.779 | 0.237 | 252.3x | 16.0 MB |
| 4096 | 119.922 | 0.472 | 254.0x | 64.0 MB |

## 6. Optimization Ladder

Each step was measured at T = 4096. The first four rows are one head. Every row after "Heads" is 16 heads, which is the realistic case.

| Step | Change | Time | TFLOP/s |
|---|---|---|---|
| v1 | One thread per query row, BR = 64, 252 registers | 0.921 ms | 4.66 |
| 16 threads per row | Split D across 16 threads, shuffle reduction, BR = 32 | 0.484 ms | 8.87 |
| float4 | Vector loads and stores for K, V, O | 0.478 ms | 8.98 |
| 2 rows per thread | One K and V load feeds both rows | 0.395 ms | 10.87 |
| Heads | One launch, `ceil(T / BR) * H` blocks, 16 heads | 6.251 ms | 10.99 |
| Launch bounds | `__launch_bounds__(256, 2)`: 139 to 128 registers, 1 to 2 blocks per SM | 5.759 ms | 11.93 |
| 8 threads per row | 8 columns per thread, BR = 64, 3 shuffle steps instead of 4 | 4.555 ms | 15.09 |
| Bank conflict swap | Threads 4-7 of each group load and store their two `float4` halves in the opposite order | 3.356 ms | 20.48 |

What drove each step:

- **v1 to 16 threads per row.** Nsight Compute showed v1 launched only 64 blocks on 128 SMs, at about 2 warps per SM, limited by 252 registers per thread. Splitting each row across 16 threads cut registers and filled the GPU.
- **Launch bounds.** At 139 registers, only 1 block of 256 threads fit per SM. Capping at 128 let a second block fit. The compiler spilled a few bytes to reach 128, and Nsight confirmed the spill traffic was small next to the shared memory traffic.
- **8 threads per row.** A per-instruction breakdown of the stall samples on the launch bounds version showed shuffles were the single largest cost: 39.6% of all stall samples, against 15.4% for shared loads and 10.7% for FMAs. The kernel issued 537 million shuffles against 1,632 million FMAs, and shuffles share the MIO queue with shared memory at about a quarter of FMA throughput. Halving the threads per row keeps the same 64 FMAs per score but drops the shuffles per score from 64 to 24.
- **Bank conflict swap.** Profiling the 8 threads per row version showed `mio_throttle` at 53% of all stall samples, and every shared `float4` load and store taking 8 wavefronts where 4 is the minimum. Each group of 8 threads starts at columns 0, 8, ..., 56, so the thread at column 32 lands on the same banks as the thread at column 0 in the same instruction. Threads 4-7 now load and store their two halves in the opposite order, so all 8 threads hit different banks in every instruction. Q is loaded and O is stored in that same swapped order so every column still lines up.

## 7. Read The Numbers Honestly

- **The 250x is against my own naive kernel,** which is deliberately unoptimized. The meaningful comparison is PyTorch.
- **I beat PyTorch's unfused path** by 1.8x to 2.9x at every length. That is the comparison FlashAttention exists to win: same math, same precision, no score matrix in memory.
- **I mostly do not beat PyTorch's fused kernel.** I am at 90% of its speed at T = 4096 and 97% to 99% at T = 1024 and 2048. T = 512 is the one length where I am faster, at 117%.
- **Single head got slower in the last step.** Moving to BR = 64 halved the number of blocks, so one head at T = 4096 is only 64 blocks on 128 SMs. One head went from 0.395 ms to 0.650 ms while 16 heads went from 5.759 ms to 4.555 ms. Real attention always runs many heads, so I kept the version that is faster there. The bank conflict fix brought one head back down to 0.472 ms, still slower than 0.395 ms.
- **20.5 TFLOP/s is about 25% of the 4090's ~83 TFLOP/s FP32 peak.** Real FlashAttention reaches its speed with tensor cores and half precision, which this kernel does not use.
- **PyTorch was timed in a separate process,** with the same shapes and the same warmup, not interleaved with my kernel. Repeat runs agreed within a few percent.
- **The current version has not been re-profiled.** The bank conflict diagnosis above comes from the version before it.
- **T = 4096 at 16 heads is noisy.** Repeat runs land anywhere from 3.15 to 3.43 ms. The tables use the median of 11 runs, 3.356 ms.

## 8. Limitations

- **FP32 only, no tensor cores.**
- **D is fixed at 64** by `#define`, not a runtime parameter.
- **Forward pass only.** No backward pass, so this cannot train anything.
- **No causal masking,** no dropout, no attention bias. Full bidirectional attention.
- **Heads, not batch.** Batch is supported only by folding it into H, since both are independent problems laid out back to back.
- **One head at small T leaves most of the GPU idle,** because the grid is `ceil(T / 64)` blocks per head.
- **No `cudaMemcpyAsync` or stream overlap.** Timing is kernel time only.
- Arch is hardcoded to sm_89 in the Makefile.

## 9. Authorship and References

| Mine | AI-Assisted: Tooling, Instrumentation, Measurement |
|---|---|
| `flash_cpu.cpp` | `test_flash.cu`, `test_heads.cu` |
| `basekernel.cu` | `bench_flash.cu`, `bench_heads.cu`, `bench_pytorch.py` |
| `flashattention.cu` | `prof/prof_heads.cu`, `Makefile` |

Every kernel in this repo is mine, completely. The tests, benchmarks and profiling harness were built with AI assistance.

- Hwu, Kirk, and El Hajj, *Programming Massively Parallel Processors*, 5th Edition.
- Dao, Fu, Ermon, Rudra, and Ré, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (2022).
- Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning* (2023).
