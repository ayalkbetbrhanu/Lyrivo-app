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
