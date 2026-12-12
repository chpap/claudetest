#!/usr/bin/env python3
"""Build the sentence-pair files that mt_cpu / mt_gpu train on.

Output (in data/translate/ by default):
    train.tsv, val.tsv, test.tsv   one pair per line: "<lang A> TAB <lang B>"
    langs.txt                      the two language codes, e.g. "en el"

Two kinds of sources, which can be mixed freely:

1. Large parallel corpora from OPUS (https://opus.nlpl.eu), downloaded in
   "moses" format (two line-aligned text files in a zip):

       python3 data/prepare_translation.py --opus Europarl --opus TED2020

   Good English-Greek choices, roughly smallest to largest:
       bible-uedin  (~60k verses)       one book, many translations
       TED2020      (~400k)             talks, conversational
       Europarl     (~1.3M)             parliament debates, formal
       WikiMatrix   (~600k)             Wikipedia, mined, noisier
       OpenSubtitles(~30M)              film subtitles, short lines
       CCMatrix     (~50M, many GB)     web-mined, noisy; use --max-per-source

2. Your own line-aligned files, e.g. several translations of the same work
   (line N of every file is the same verse/sentence):

       python3 data/prepare_translation.py \\
           --pair iliad.el iliad_murray.en --pair iliad.el iliad_butler.en

   Each --pair adds one set of pairs, so one Greek original with three English
   translations gives three different targets for every Greek line.

Uses only the Python standard library. Files are downloaded once into
data/downloads/ and reused.
"""
import argparse
import json
import os
import random
import re
import sys
import unicodedata
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OPUS_API = "https://opus.nlpl.eu/opusapi/?source={a}&target={b}&corpus={c}&preprocessing=moses&version=latest"
OPUS_FALLBACK = "https://object.pouta.csc.fi/OPUS-{c}/{v}/moses/{a}-{b}.txt.zip"
# Versions to try if the OPUS API is unreachable.
KNOWN_VERSIONS = {"Europarl": "v8", "TED2020": "v1", "bible-uedin": "v1", "WikiMatrix": "v1",
                  "OpenSubtitles": "v2018", "CCMatrix": "v1", "EUbookshop": "v2", "GlobalVoices": "v2018q4"}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def download(url, dest):
    if os.path.exists(dest):
        log(f"  using cached {dest}")
        return dest
    log(f"  downloading {url}")
    tmp = dest + ".part"
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", file=sys.stderr)
    print(file=sys.stderr)
    os.replace(tmp, dest)
    return dest


def opus_url(corpus, a, b):
    """OPUS names language pairs in alphabetical order (el-en, not en-el)."""
    lo, hi = sorted([a, b])
    try:
        with urllib.request.urlopen(OPUS_API.format(a=lo, b=hi, c=corpus), timeout=30) as r:
            info = json.load(r)
        for c in info.get("corpora", []):
            if c.get("url", "").endswith(".txt.zip"):
                return c["url"]
        log(f"  OPUS API has no moses zip for {corpus} {lo}-{hi}; trying the usual URL")
    except Exception as e:  # API down or blocked: fall back to the known layout
        log(f"  OPUS API unreachable ({e}); trying the usual URL")
    return OPUS_FALLBACK.format(c=corpus, v=KNOWN_VERSIONS.get(corpus, "v1"), a=lo, b=hi)


def read_opus_zip(path, a, b, limit):
    """Yield (text_a, text_b) from a moses zip holding <name>.<a> and <name>.<b>."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        fa = next(n for n in names if n.endswith("." + a))
        fb = next(n for n in names if n.endswith("." + b))
        with z.open(fa) as xa, z.open(fb) as xb:
            for i, (la, lb) in enumerate(zip(xa, xb)):
                if limit and i >= limit:
                    break
                yield la.decode("utf-8", "replace"), lb.decode("utf-8", "replace")


def read_pair_files(fa, fb, limit):
    with open(fa, encoding="utf-8", errors="replace") as xa, open(fb, encoding="utf-8", errors="replace") as xb:
        la, lb = xa.readlines(), xb.readlines()
    if len(la) != len(lb):
        log(f"  warning: {fa} has {len(la)} lines, {fb} has {len(lb)}; pairing the first {min(len(la), len(lb))}")
    for i, (x, y) in enumerate(zip(la, lb)):
        if limit and i >= limit:
            break
        yield x, y


SPACES = re.compile(r"\s+")


def clean(s):
    s = unicodedata.normalize("NFC", s)
    s = "".join(ch for ch in s if unicodedata.category(ch)[0] != "C")  # drop control chars (incl. tabs)
    return SPACES.sub(" ", s).strip()


def keep(x, y, max_bytes, min_chars, max_ratio):
    """Basic filters used for almost every MT corpus."""
    if len(x) < min_chars or len(y) < min_chars:
        return False
    # The model sees <tag> x <SEP> y <EOS>, which must fit in the context.
    if len(x.encode()) + len(y.encode()) + 3 > max_bytes + 1:
        return False
    r = len(x) / len(y)
    if r > max_ratio or r < 1 / max_ratio:  # probably misaligned
        return False
    if x == y:  # untranslated
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="en", help="language A (column 1), an ISO code like en")
    ap.add_argument("--tgt", default="el", help="language B (column 2), e.g. el for Greek")
    ap.add_argument("--opus", action="append", default=[], metavar="CORPUS", help="OPUS corpus name, repeatable")
    ap.add_argument("--pair", action="append", nargs=2, default=[], metavar=("FILE_A", "FILE_B"),
                    help="line-aligned files in language A and B, repeatable")
    ap.add_argument("--max-per-source", type=int, default=0, help="read at most this many lines per source (0 = all)")
    ap.add_argument("--ctx", type=int, default=256, help="model context T in bytes; longer pairs are dropped")
    ap.add_argument("--min-chars", type=int, default=3)
    ap.add_argument("--max-ratio", type=float, default=2.5, help="max length ratio between the two sides")
    ap.add_argument("--val", type=int, default=2000, help="pairs held out for validation")
    ap.add_argument("--test", type=int, default=2000, help="pairs held out for testing")
    ap.add_argument("--out", default=os.path.join(HERE, "translate"))
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if not args.opus and not args.pair:
        args.opus = ["Europarl"]
        log("no sources given; using --opus Europarl")

    os.makedirs(args.out, exist_ok=True)
    dl = os.path.join(HERE, "downloads")
    os.makedirs(dl, exist_ok=True)

    pairs, seen = [], set()

    def add(source, it):
        n_in = n_kept = 0
        for x, y in it:
            n_in += 1
            x, y = clean(x), clean(y)
            if not keep(x, y, args.ctx, args.min_chars, args.max_ratio) or (x, y) in seen:
                continue
            seen.add((x, y))
            pairs.append((x, y))
            n_kept += 1
        log(f"  {source}: kept {n_kept:,} of {n_in:,} pairs")

    for corpus in args.opus:
        log(f"{corpus} ({args.src}-{args.tgt})")
        lo, hi = sorted([args.src, args.tgt])
        path = download(opus_url(corpus, args.src, args.tgt), os.path.join(dl, f"{corpus}.{lo}-{hi}.txt.zip"))
        add(corpus, read_opus_zip(path, args.src, args.tgt, args.max_per_source))
    for fa, fb in args.pair:
        log(f"{fa} + {fb}")
        add(os.path.basename(fb), read_pair_files(fa, fb, args.max_per_source))

    if len(pairs) < args.val + args.test + 100:
        sys.exit(f"only {len(pairs)} pairs survived filtering; add data or lower --val/--test")

    random.Random(args.seed).shuffle(pairs)
    test, val, train = pairs[:args.test], pairs[args.test:args.test + args.val], pairs[args.test + args.val:]
    # Keep test sentences out of training entirely, in either language (this
    # matters with several translations of one work, where the same source
    # line appears in several pairs).
    held = {x for x, _ in test + val} | {y for _, y in test + val}
    n = len(train)
    train = [(x, y) for x, y in train if x not in held and y not in held]
    log(f"removed {n - len(train):,} training pairs that overlap val/test")

    for name, rows in (("train", train), ("val", val), ("test", test)):
        with open(os.path.join(args.out, name + ".tsv"), "w", encoding="utf-8") as f:
            for x, y in rows:
                f.write(f"{x}\t{y}\n")
    with open(os.path.join(args.out, "langs.txt"), "w") as f:
        f.write(f"{args.src} {args.tgt}\n")
    mb = sum(len(x.encode()) + len(y.encode()) for x, y in train) / 1e6
    log(f"wrote {args.out}/: {len(train):,} train ({mb:.0f} MB), {len(val):,} val, {len(test):,} test pairs")


if __name__ == "__main__":
    main()
