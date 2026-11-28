#!/usr/bin/env python3
"""Termux ላይ አንድ ጊዜ አሂድ:  python make_fidel_table.py [lyrics.txt]

ከእውነተኛው uroman (backend የሚጠቀመው) ለእያንዳንዱ ፊደል Latin ፊደል ያወጣል
-> fidel_table.json   (ይህን ወደ www/ አስገባ፤ ትንሽ ፋይል ነው)

lyrics.txt ከሰጠህ: ቃል-በቃል ሲሰራ ከሙሉ uroman ውጤት ጋር ይነጻጸራል።
"""
import json
import sys

from uroman import Uroman

u = Uroman()

RANGES = [(0x1200, 0x139F), (0x2D80, 0x2DDF), (0xAB00, 0xAB2F)]
table = {}
for lo, hi in RANGES:
    for cp in range(lo, hi + 1):
        ch = chr(cp)
        try:
            r = u.romanize_string(ch).strip().lower()
        except Exception:
            continue
        if r and r != ch:
            table[ch] = r

with open("fidel_table.json", "w", encoding="utf-8") as f:
    json.dump(table, f, ensure_ascii=False, separators=(",", ":"))
print(f"fidel_table.json: {len(table)} ፊደላት")

if len(sys.argv) > 1:
    bad = 0
    for ln, line in enumerate(open(sys.argv[1], encoding="utf-8"), 1):
        for w in line.split():
            full = u.romanize_string(w).strip().lower()
            mine = "".join(table.get(c, c if c.isascii() and c.isalpha() or c == "'" else "") for c in w)
            if full != mine:
                bad += 1
                print(f"መስመር {ln}: {w}  uroman={full!r}  table={mine!r}")
    print("ሁሉም ተመሳሳይ ✓" if bad == 0 else f"{bad} ልዩነቶች (ከላይ ተዘርዝረዋል)")
