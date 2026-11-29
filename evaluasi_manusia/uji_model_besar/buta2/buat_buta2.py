"""Buat lembar acak dan kunci terpisah di evaluasi_manusia/uji_model_besar/buta2/ untuk 3 metode di 26 chapter uji."""
import csv
import os
import random
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
os.chdir(ROOT)

BUTA2 = Path("evaluasi_manusia/uji_model_besar/buta2")
LEMBAR = BUTA2 / "lembar.csv"
KUNCI = BUTA2 / "kunci.csv"
PENILAIAN = BUTA2 / "penilaian.csv"

if LEMBAR.exists() or KUNCI.exists() or PENILAIAN.exists():
    sys.exit("lembar.csv / kunci.csv / penilaian.csv sudah ada; menolak menimpa.")

chs = sorted(pd.read_csv("evaluasi_manusia/kunci.csv", encoding="utf-8-sig")["chapter"].tolist())
srcs = ["kobart_unit", "t5L_teks_806_s0", "t5_806_s0"]
rng = random.Random(20261124)

lembar_rows = []
kunci_rows = []

for c in chs:
    seen = {}
    for src in srcs:
        fn = Path("ringkasan") / src / f"{c}.md"
        kalimat = [
            ln[2:].strip()
            for ln in fn.read_text(encoding="utf-8").splitlines()
            if ln.startswith("- ")
        ]
        for k in kalimat:
            seen.setdefault(k, []).append(src)
    items = sorted(seen.items(), key=lambda x: x[0])
    rng.shuffle(items)
    for i, (kal, sumber_list) in enumerate(items, 1):
        bid = f"{c}-B{i:02d}"
        lembar_rows.append({"id": bid, "chapter": c, "kalimat": kal})
        kunci_rows.append({"id": bid, "sumber": ";".join(sumber_list)})

BUTA2.mkdir(parents=True, exist_ok=True)
pd.DataFrame(lembar_rows).to_csv(LEMBAR, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
pd.DataFrame(kunci_rows).to_csv(KUNCI, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
print(f"selesai: {len(chs)} chapter, {len(lembar_rows)} kalimat unik")
