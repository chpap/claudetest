#!/usr/bin/env python3
"""Fine-tune a small pretrained LLM to translate, with LoRA, on the same
sentence pairs that mt_gpu trains on (data/translate/*.tsv).

Where mt_gpu learns everything from zero, this starts from a model that has
already read trillions of tokens in many languages, and only teaches it the
task. The recipe is the same as mt.h, just with a real tokenizer:

    prompt  = "Translate from English to Greek.\nEnglish: <src>\nGreek:"
    target  = " <translation><eos>"
    loss    = cross-entropy on the target tokens only (prompt labels = -100)

LoRA (Hu et al. 2021) freezes the pretrained weights W and learns a low-rank
update W + (alpha/r) * B @ A, with A: r x d and B: d x r, on the attention and
MLP projections. With r = 16 that is well under 1% of the parameters, so the
optimizer state is tiny and it trains on a 6 GB GPU.

GTX 1060 notes: Pascal has no bf16 and very slow fp16 math, so this runs in
fp32. Qwen3-0.6B in fp32 takes ~2.4 GB for the weights plus ~1-2 GB for
activations at the default batch size; use --batch 2 if you run out of
memory, or a smaller --model on a 3 GB card.

Apple Silicon Macs: the Apple GPU is used automatically through PyTorch's MPS
backend (or pass --device mps). It also runs in fp32, and the weights live in
unified memory, so a Mac with 16 GB handles Qwen3-0.6B at the default batch.
If an operation is missing on MPS, run with PYTORCH_ENABLE_MPS_FALLBACK=1 so
it falls back to the CPU.

    pip install -r finetune/requirements.txt
    python3 finetune/finetune_lora.py train --steps 2000
    python3 finetune/finetune_lora.py eval --n 500
    echo "Good morning, everyone." | python3 finetune/finetune_lora.py translate
"""
import argparse
import math
import os
import random
import sys
import time

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

LANG_NAMES = {"en": "English", "el": "Greek", "de": "German", "fr": "French", "it": "Italian",
              "es": "Spanish", "pt": "Portuguese", "nl": "Dutch", "grc": "Ancient Greek", "la": "Latin"}


# ---------------------------------------------------------------------------
# Data: the same TSV + langs.txt files written by data/prepare_translation.py

def load_pairs(path):
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            a, sep, b = line.rstrip("\n").partition("\t")
            if sep and a and b:
                pairs.append((a, b))
    return pairs


def load_langs(data_dir):
    try:
        with open(os.path.join(data_dir, "langs.txt")) as f:
            a, b = f.read().split()[:2]
    except (OSError, ValueError):
        a, b = "en", "el"
    return a, b


def prompt(src, src_lang, tgt_lang):
    s, t = LANG_NAMES.get(src_lang, src_lang), LANG_NAMES.get(tgt_lang, tgt_lang)
    return f"Translate from {s} to {t}.\n{s}: {src}\n{t}:"


def examples(pairs, la, lb, direction):
    """Yield (prompt, target) with a random direction per pair for 'both'."""
    out = []
    for a, b in pairs:
        to_b = direction == "a2b" or (direction == "both" and random.random() < 0.5)
        out.append((prompt(a, la, lb), " " + b) if to_b else (prompt(b, lb, la), " " + a))
    return out


def collate(tok, batch, max_len, device):
    """Tokenize prompt+target, and set labels to -100 on the prompt and padding
    so only the translation is graded (like target -1 in mt.h)."""
    ids, labels = [], []
    for p, t in batch:
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ti = tok(t, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        x = (pi + ti)[:max_len]
        y = ([-100] * len(pi) + ti)[:max_len]
        ids.append(x)
        labels.append(y)
    n = max(len(x) for x in ids)
    pad = tok.pad_token_id
    input_ids = torch.tensor([x + [pad] * (n - len(x)) for x in ids], device=device)
    attn = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in ids], device=device)
    lab = torch.tensor([y + [-100] * (n - len(y)) for y in labels], device=device)
    return input_ids, attn, lab


# ---------------------------------------------------------------------------
# chrF (sacreBLEU's if it is installed, otherwise the same formula as mt.h)

def chrf(hyps, refs):
    try:
        import sacrebleu
        return sacrebleu.corpus_chrf(hyps, [refs]).score
    except ImportError:
        pass
    N, b2 = 6, 4.0
    H, R, M = [0] * N, [0] * N, [0] * N
    for h, r in zip(hyps, refs):
        h, r = h.replace(" ", ""), r.replace(" ", "")
        for n in range(1, N + 1):
            cnt = {}
            for i in range(len(r) - n + 1):
                cnt[r[i:i + n]] = cnt.get(r[i:i + n], 0) + 1
            R[n - 1] += max(0, len(r) - n + 1)
            H[n - 1] += max(0, len(h) - n + 1)
            for i in range(len(h) - n + 1):
                g = h[i:i + n]
                if cnt.get(g, 0) > 0:
                    cnt[g] -= 1
                    M[n - 1] += 1
    f = 0.0
    for n in range(N):
        p = M[n] / H[n] if H[n] else 1e-16
        r = M[n] / R[n] if R[n] else 1e-16
        f += (1 + b2) * p * r / (b2 * p + r) if b2 * p + r > 0 else 1e-16
    return 100 * f / N


@torch.no_grad()
def translate(model, tok, srcs, src_lang, tgt_lang, batch=16, max_new=200):
    model.eval()
    tok.padding_side = "left"  # so every prompt ends right where generation starts
    outs = []
    for i in range(0, len(srcs), batch):
        ps = [prompt(s, src_lang, tgt_lang) for s in srcs[i:i + batch]]
        enc = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, num_beams=1,
                             eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        for g in gen[:, enc["input_ids"].shape[1]:]:
            outs.append(tok.decode(g, skip_special_tokens=True).split("\n")[0].strip())
    tok.padding_side = "right"
    return outs


def evaluate(model, tok, pairs, la, lb, to_b, n, show=3):
    pairs = pairs[:n] if n > 0 else pairs
    srcs = [a if to_b else b for a, b in pairs]
    refs = [b if to_b else a for a, b in pairs]
    sl, tl = (la, lb) if to_b else (lb, la)
    hyps = translate(model, tok, srcs, sl, tl)
    for s, r, h in list(zip(srcs, refs, hyps))[:show]:
        print(f"    src: {s}\n    ref: {r}\n    out: {h}\n")
    return chrf(hyps, refs)


# ---------------------------------------------------------------------------

def load_model(args, adapter=None):
    device = args.device
    if device == "auto":  # NVIDIA GPU, else Apple GPU (MPS), else CPU
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    print(f"device: {device}")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).to(device)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter).to(device)
    return model, tok, device


def cmd_train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    la, lb = load_langs(args.data)
    train = load_pairs(os.path.join(args.data, "train.tsv"))
    val = load_pairs(os.path.join(args.data, "val.tsv"))
    print(f"data: {len(train):,} train / {len(val):,} val pairs ({la} <-> {lb})")
    model, tok, device = load_model(args)
    to_b = args.dir != "b2a"

    if args.eval_before:
        print(f"zero-shot chrF before fine-tuning: {evaluate(model, tok, val, la, lb, to_b, args.n_eval):.1f}")

    lcfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    warmup = min(100, args.steps // 10 + 1)

    def lr_at(step):  # linear warmup, cosine decay to 10%, as in mt.h
        if step <= warmup:
            return args.lr * step / warmup
        t = (step - warmup) / max(1, args.steps - warmup)
        return args.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * t)))

    model.train()
    t0, run = time.time(), 0.0
    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        loss_sum = 0.0
        for _ in range(args.accum):
            batch = examples(random.sample(train, args.batch), la, lb, args.dir)
            ids, attn, lab = collate(tok, batch, args.max_len, device)
            loss = model(input_ids=ids, attention_mask=attn, labels=lab).loss / args.accum
            loss.backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        run += loss_sum
        if step % 20 == 0 or step == 1:
            n = 1 if step == 1 else 20
            print(f"step {step:5d}  loss {run / n:.4f}  lr {lr_at(step):.2e}  {(time.time() - t0) / n:.2f} s/step", flush=True)
            t0, run = time.time(), 0.0
        if step % args.eval_every == 0 or step == args.steps:
            score = evaluate(model, tok, val, la, lb, to_b, min(args.n_eval, 64))
            print(f"            val chrF (64 pairs): {score:.1f}")
            model.save_pretrained(args.out)
            print(f"            saved LoRA adapter to {args.out}/", flush=True)
            model.train()


def cmd_eval(args):
    la, lb = load_langs(args.data)
    test = load_pairs(os.path.join(args.data, "test.tsv"))
    adapter = None if args.base else args.out
    model, tok, _ = load_model(args, adapter)
    to_b = args.to in (None, lb)
    n = min(args.n_eval, len(test)) if args.n_eval > 0 else len(test)
    s = evaluate(model, tok, test, la, lb, to_b, args.n_eval)
    print(f"chrF {'base model' if args.base else 'fine-tuned'} {la if to_b else lb}->{lb if to_b else la} on {n} test pairs: {s:.1f}")


def cmd_translate(args):
    la, lb = load_langs(args.data)
    model, tok, _ = load_model(args, None if args.base else args.out)
    to_b = args.to in (None, lb)
    sl, tl = (la, lb) if to_b else (lb, la)
    print(f"translating {sl} -> {tl}; one sentence per line (Ctrl-D to stop)", file=sys.stderr)
    for line in sys.stdin:
        if line.strip():
            print(translate(model, tok, [line.strip()], sl, tl)[0], flush=True)


def main():
    ap = argparse.ArgumentParser(description="LoRA fine-tune a small LLM for translation")
    ap.add_argument("cmd", choices=["train", "eval", "translate"])
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base", help="any Hugging Face causal LM")
    ap.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "..", "data", "translate"))
    ap.add_argument("--out", default="lora-mt", help="where the adapter is saved / loaded")
    ap.add_argument("--dir", default="both", choices=["a2b", "b2a", "both"])
    ap.add_argument("--to", default=None, help="eval/translate: target language code (default: column 2)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    ap.add_argument("--max-len", type=int, default=256, help="max tokens per example")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--n", dest="n_eval", type=int, default=200)
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    ap.add_argument("--eval-before", action="store_true", help="score the base model first")
    ap.add_argument("--base", action="store_true", help="eval/translate with the base model, no adapter")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"],
                    help="auto picks cuda, then mps (Apple GPU), then cpu")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    {"train": cmd_train, "eval": cmd_eval, "translate": cmd_translate}[args.cmd](args)


if __name__ == "__main__":
    main()
