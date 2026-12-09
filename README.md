# tinygpt-cuda

A small GPT-style language model written from scratch in C++ and CUDA, for learning how LLM training actually works. There is no PyTorch and no cuBLAS. Every layer has a forward and backward pass written by hand, once as plain C++ loops (the reference) and once as CUDA kernels. Tests check the GPU version against the CPU version number by number.

It trains a byte-level model on TinyShakespeare. It's in the spirit of Karpathy's [llm.c](https://github.com/karpathy/llm.c), but smaller and with more comments.

## Quick start

```bash
./data/prepare.sh           # downloads TinyShakespeare to data/input.txt
make cpu                    # CPU-only targets, needs just g++
./gradcheck                 # backward pass vs finite differences (double precision)
./train_cpu 300             # slow CPU training; loss drops from ~5.5 to ~2.5

make ARCH=sm_61             # GPU targets (sm_61 = GTX 10xx; see Makefile for others)
./test_gpu                  # compares every activation, gradient and weight, CPU vs GPU
./train_gpu 2000            # real training run, then prints a 500-character sample
```

Requirements: g++ with C++17, the CUDA toolkit (`nvcc`), and an NVIDIA GPU of the Pascal generation or newer. Everything is fp32.

## The model

| | |
|---|---|
| Tokenizer | byte-level, vocab 256 (token id = byte value) |
| Context length T | 128 |
| Layers L / heads NH / width C | 4 / 4 / 128 |
| Parameters | ~0.84M |
| Block | pre-LayerNorm: `x += attn(ln1(x)); x += mlp(ln2(x))` |
| MLP | C → 4C → GELU → C |
| Output head | tied to the token embedding |
| Optimizer | AdamW (β = 0.9, 0.95), warmup + cosine LR schedule |

## Code map, in reading order

1. `src/gpt.h` defines the config and the memory layout. All parameters live in one flat buffer, and so do all activations. It also holds the data loader, the RNG and the sampler.
2. `src/cpu_ops.h` has every layer's forward and backward as simple loops, with the math in the comments. **Start here.**
3. `src/gpt_cpu.h` chains those ops into the full model: `forward`, `backward`, `update`.
4. `tests/test_cpu_gradcheck.cpp` proves the backward pass is right by comparing it with finite differences in double precision.
5. `src/gpu_ops.cuh` has the CUDA kernels, one per CPU op. It covers warp reductions, a shared-memory tiled matmul, and atomics where gradients collide.
6. `src/gpt_gpu.cuh` is the same model as `gpt_cpu.h`, line for line, but it launches kernels.
7. `tests/test_gpu_vs_cpu.cu` runs both on identical weights and data, then diffs every tensor.
8. `src/train_cpu.cpp`, `src/train_gpu.cu`: the training loops and sampling.

## Plan / exercises, roughly in order

The first working version is in place. These are good next steps, each one a lesson on its own:

1. **Profile it.** Run `nsys profile ./train_gpu 200` or `ncu`. On a 1060 the matmuls and attention kernels should dominate.
2. **Faster matmul.** Have each thread compute a 4×4 or 8×8 block of outputs (register tiling), use float4 loads, then compare against cuBLAS `cublasSgemm`.
3. **Better attention.** Use a warp per query row instead of a thread, then a fused FlashAttention-style kernel that never stores the T×T matrices.
4. **Kill the atomics.** LayerNorm's `dw`/`db` and the encoder backward can reduce in shared memory first.
5. **Kernel fusion.** Fuse bias + GELU, or residual + LayerNorm.
6. **BPE tokenizer.** Train a small byte-pair encoding and see how the loss per character changes.
7. **Checkpoints and a KV cache** so sampling doesn't recompute the whole window.
8. **Mixed precision.** Pascal has slow fp16, so this mostly pays off on newer GPUs.
