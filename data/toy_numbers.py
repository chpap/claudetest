#!/usr/bin/env python3
"""A tiny English <-> Greek task for checking the translation code on a CPU
in minutes: numbers written out in words, 1..9999.

    "four thousand two hundred and seven"  <->  "τέσσερις χιλιάδες διακόσια επτά"

It has real structure to learn (word order, "and", εκατό vs εκατόν, feminine
τρεις/τέσσερις before χιλιάδες) but no ambiguity. The 0.12M-parameter CPU run in the README
reaches chrF ~79 in about 5 minutes; a bigger model on the GPU should do better. Writes data/translate_toy/{train,val,test}.tsv.
"""
import os
import random

EN1 = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
EN10 = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
EL1 = "μηδέν ένα δύο τρία τέσσερα πέντε έξι επτά οκτώ εννέα δέκα έντεκα δώδεκα δεκατρία δεκατέσσερα δεκαπέντε δεκαέξι δεκαεπτά δεκαοκτώ δεκαεννέα".split()
EL10 = "_ _ είκοσι τριάντα σαράντα πενήντα εξήντα εβδομήντα ογδόντα ενενήντα".split()
EL100 = "_ εκατό διακόσια τριακόσια τετρακόσια πεντακόσια εξακόσια επτακόσια οκτακόσια εννιακόσια".split()
EL1000 = "_ χίλια δύο_χιλιάδες τρεις_χιλιάδες τέσσερις_χιλιάδες πέντε_χιλιάδες έξι_χιλιάδες επτά_χιλιάδες οκτώ_χιλιάδες εννέα_χιλιάδες".split()


def en(n):
    w = []
    if n >= 1000:
        w += [EN1[n // 1000], "thousand"]
        n %= 1000
    if n >= 100:
        w += [EN1[n // 100], "hundred"]
        n %= 100
    if n and w:
        w.append("and")
    if n >= 20:
        w.append(EN10[n // 10] + ("-" + EN1[n % 10] if n % 10 else ""))
    elif n:
        w.append(EN1[n])
    return " ".join(w)


def el(n):
    w = []
    if n >= 1000:
        w.append(EL1000[n // 1000].replace("_", " "))
        n %= 1000
    if n >= 100:
        h = EL100[n // 100]
        w.append("εκατόν" if h == "εκατό" and n % 100 else h)
        n %= 100
    if n >= 20:
        w.append(EL10[n // 10] + (" " + EL1[n % 10] if n % 10 else ""))
    elif n:
        w.append(EL1[n])
    return " ".join(w)


nums = list(range(1, 10000))
random.Random(1).shuffle(nums)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "translate_toy")
os.makedirs(out, exist_ok=True)
for name, part in (("test", nums[:300]), ("val", nums[300:600]), ("train", nums[600:])):
    with open(os.path.join(out, name + ".tsv"), "w", encoding="utf-8") as f:
        for n in part:
            f.write(f"{en(n)}\t{el(n)}\n")
with open(os.path.join(out, "langs.txt"), "w") as f:
    f.write("en el\n")
print(f"wrote {out}/ (9399 train, 300 val, 300 test pairs); e.g. {en(4207)!r} -> {el(4207)!r}")
