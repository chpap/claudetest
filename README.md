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

## Translation: teaching the model to translate

The same GPT can learn to translate. Every training example is one sentence pair laid out as

```
<to-Greek tag> Good morning. <SEP> Καλημέρα. <EOS>
```

and the loss only counts the bytes after `<SEP>` (targets before it are `-1`, which the cross-entropy ignores, like PyTorch's `ignore_index`). The model reads the source for free and is graded only on the translation. To translate, feed `<tag> source <SEP>` and pick the most likely next byte until it emits `<EOS>`. The tags and separators are control bytes, so the vocabulary stays at 256. This is the same recipe instruction-tuned LLMs use, without the pretraining. Code: `src/mt.h` (data, masking, greedy decoding, chrF, checkpoints), `src/mt_cpu.cpp`, `src/mt_gpu.cu`.

### 1. A five-minute check on the CPU

`data/toy_numbers.py` writes a tiny English ↔ Greek task: numbers in words, from 1 to 9999 (`four thousand two hundred and seven` ↔ `τέσσερις χιλιάδες διακόσια επτά`). It has real structure to learn, like word order, "and", εκατό vs εκατόν, and τρεις/τέσσερις before χιλιάδες.

```bash
python3 data/toy_numbers.py   # the 2500-step run below takes ~5 min and reaches chrF ~79
make mt_cpu
./mt_cpu train --data data/translate_toy --steps 2500 --layers 2 --embd 64 --heads 4 --ctx 128 --batch 8 --lr 2e-3 --eval-every 500 --ckpt toy.bin
./mt_cpu eval  --data data/translate_toy --ckpt toy.bin --n 300
echo "three thousand and twelve" | ./mt_cpu translate --data data/translate_toy --ckpt toy.bin
```

### 2. Real corpora

`data/prepare_translation.py` builds `data/translate/{train,val,test}.tsv` from [OPUS](https://opus.nlpl.eu) corpora, your own line-aligned files, or both. It cleans, deduplicates and length-filters the pairs, and keeps val/test sentences out of training. It needs only the Python standard library.

```bash
python3 data/prepare_translation.py --src en --tgt el --opus Europarl --opus TED2020
# several translations of the same work, line-aligned (line N = the same verse in every file):
python3 data/prepare_translation.py --src el --tgt en --pair odyssey.el odyssey_a.en --pair odyssey.el odyssey_b.en
# huge web-mined corpora: cap what is read from each
python3 data/prepare_translation.py --opus CCMatrix --max-per-source 3000000
```

| Corpus (en–el) | Size | Notes |
|---|---|---|
| bible-uedin | ~60k verses | one work, many translations |
| TED2020 | ~400k | talks, conversational |
| Europarl | ~1.3M | parliament debates, formal |
| WikiMatrix | ~600k | mined from Wikipedia, noisier |
| OpenSubtitles | ~30M | short lines |
| CCMatrix | ~50M | web-mined, noisy, multi-GB download |

Pairs longer than the context (`--ctx`, 256 bytes by default; Greek is 2 bytes per letter in UTF-8) are dropped, so the model sees short and medium sentences only.

### 3. Train on the GPU

```bash
make mt_gpu ARCH=sm_61
./test_gpu                       # now also checks the masked loss
./mt_gpu train --steps 20000     # L=6, C=256, NH=8, T=256, B=16: ~4.8M params, ~1.7 GB on the GPU
./mt_gpu eval --to el --n 1000   # chrF on the test set
./mt_gpu translate --to el       # interactive; --to en for the other direction
```

It trains both directions at once (`--dir both`). Every `--eval-every` steps it prints the validation loss, three sample translations and a chrF score, then saves `mt.bin`. `--resume` continues from `mt.bin`, but restarts the optimizer and the LR schedule. If memory runs out, lower `--batch`. The attention matrices grow with T².

**chrF** is the character n-gram F-score (n = 1..6, recall weighted 2×), the usual metric for character-level models and for languages with rich morphology like Greek. It runs from 0 to 100 and matches sacreBLEU's `chrF` to within ~0.01. As a rough guide, below 30 is mostly noise, 40–50 gets the gist across, and production systems score around 60+ on Europarl.

Expect a small byte-level model trained from scratch to produce rough but recognisable translations on Europarl-style text. That is the point of step 4.

### 4. Compare: LoRA fine-tune of a pretrained LLM (PyTorch)

`finetune/finetune_lora.py` reads the same TSV files and fine-tunes a small pretrained multilingual LLM (default `Qwen/Qwen3-0.6B-Base`) with LoRA. It uses the same recipe: a prompt, and a loss on the translation only (labels `-100` on the prompt).

```bash
# GTX 10xx: the CUDA 12.8+ PyTorch wheels dropped Pascal, so use the cu126 index
pip install "torch<2.15" --index-url https://download.pytorch.org/whl/cu126
pip install -r finetune/requirements.txt
python3 finetune/finetune_lora.py train --steps 2000 --eval-before   # prints the zero-shot chrF first
python3 finetune/finetune_lora.py eval --n 1000                      # add --base to score the untouched model
echo "Good morning, everyone." | python3 finetune/finetune_lora.py translate
```

It runs in fp32 because Pascal has no bf16 and very slow fp16. Qwen3-0.6B needs about 5 GB at `--batch 8`, so a 6 GB card is enough. On a 3 GB card, use `--batch 2 --accum 4`, or a smaller `--model`. On an Apple Silicon Mac it uses the Apple GPU through PyTorch's MPS backend automatically (plain `pip install torch`; force it with `--device mps`). If an operation is missing there, set `PYTORCH_ENABLE_MPS_FALLBACK=1`. The CUDA programs can't run on a Mac, but `make cpu` and `./mt_cpu` do.

Comparing three chrF scores on the same test set is the lesson: tinygpt from scratch, the base LLM zero-shot, and the LLM after LoRA.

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
