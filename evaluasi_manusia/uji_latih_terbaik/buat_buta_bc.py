"""buat_buta_bc.py — buat lembar acak dan kunci terpisah di buta_bc/ untuk menilai kebenaran fakta t5_bc vs baseline."""
import csv
import os
import random
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)

BASE = Path("evaluasi_manusia/uji_latih_terbaik")
BUTA = BASE / "buta_bc"
LEMBAR = BUTA / "lembar.csv"
KUNCI = BUTA / "kunci.csv"
PENILAIAN = BUTA / "penilaian.csv"

if LEMBAR.exists() or KUNCI.exists() or PENILAIAN.exists():
    sys.exit("buta_bc sudah ada; menolak menimpa.")

CHS = ["ch001", "ch004", "ch007", "ch010", "ch013", "ch016"]
SRCS = [
    ("kobart_asli", Path("evaluasi_manusia/uji_bersih_input/keluaran/kobart_asli")),
    ("t5_base_lama", Path("evaluasi_manusia/uji_bersih_input/keluaran/t5_base_asli")),
    ("t5_bc_beam", BASE / "keluaran/t5_bc_beam"),
    ("t5_bc_rerank", BASE / "keluaran/t5_bc_rerank"),
]


def kumpul(chs):
    rng = random.Random(20261124)
    l_rows, k_rows = [], []
    for c in chs:
        seen = {}
        for sname, sdir in SRCS:
            kal = [ln[2:].strip() for ln in (sdir / f"{c}.md").read_text(encoding="utf-8").splitlines() if ln.startswith("- ")]
            for k in kal:
                seen.setdefault(k, []).append(sname)
        items = sorted(seen.items(), key=lambda x: x[0])
        rng.shuffle(items)
        for i, (kal, sl) in enumerate(items, 1):
            bid = f"{c}-B{i:02d}"
            l_rows.append({"id": bid, "chapter": c, "kalimat": kal})
            k_rows.append({"id": bid, "sumber": ";".join(sl)})
    return l_rows, k_rows


l_rows, k_rows = kumpul(CHS)
if len(l_rows) > 240:
    CHS = ["ch001", "ch004", "ch007", "ch010", "ch016"]
    l_rows, k_rows = kumpul(CHS)

BUTA.mkdir(parents=True, exist_ok=True)
pd.DataFrame(l_rows).to_csv(LEMBAR, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
pd.DataFrame(k_rows).to_csv(KUNCI, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
print(f"selesai: {len(CHS)} chapter ({','.join(CHS)}), {len(l_rows)} kalimat unik")
