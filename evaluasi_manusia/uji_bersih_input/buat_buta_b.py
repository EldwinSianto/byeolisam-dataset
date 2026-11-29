"""buat_buta_b.py — buat lembar acak dan kunci terpisah di buta_b/ untuk 6 chapter set setel."""
import csv
import os
import random
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)

BUTA_B = Path("evaluasi_manusia/uji_bersih_input/buta_b")
LEMBAR = BUTA_B / "lembar.csv"
KUNCI = BUTA_B / "kunci.csv"
PENILAIAN = BUTA_B / "penilaian.csv"

if LEMBAR.exists() or KUNCI.exists() or PENILAIAN.exists():
    sys.exit("buta_b sudah ada; menolak menimpa.")

CHS = ["ch001", "ch004", "ch007", "ch010", "ch013", "ch016"]
SRCS = ["kobart_asli", "kobart_bersih_gabung", "t5_large_asli", "t5_large_bersih_gabung"]
rng = random.Random(20261124)

lembar_rows = []
kunci_rows = []
for c in CHS:
    seen = {}
    for src in SRCS:
        fn = Path("evaluasi_manusia/uji_bersih_input/keluaran") / src / f"{c}.md"
        kal = [ln[2:].strip() for ln in fn.read_text(encoding="utf-8").splitlines() if ln.startswith("- ")]
        for k in kal:
            seen.setdefault(k, []).append(src)
    items = sorted(seen.items(), key=lambda x: x[0])
    rng.shuffle(items)
    for i, (kal, src_list) in enumerate(items, 1):
        bid = f"{c}-B{i:02d}"
        lembar_rows.append({"id": bid, "chapter": c, "kalimat": kal})
        kunci_rows.append({"id": bid, "sumber": ";".join(src_list)})

BUTA_B.mkdir(parents=True, exist_ok=True)
pd.DataFrame(lembar_rows).to_csv(LEMBAR, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
pd.DataFrame(kunci_rows).to_csv(KUNCI, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
print(f"selesai: {len(CHS)} chapter, {len(lembar_rows)} kalimat unik")
