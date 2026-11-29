"""gabung_atomik.py — Gabungkan hasil tervalidasi menjadi acuan/adegan_latih_atomik.csv."""
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd

SCRATCH_OUT = Path(r"C:\Users\user\.gemini\antigravity\brain\699d5335-6e37-4910-a949-4b79a6aa9446\scratch\opsi_c\out")
OUT_CSV = ROOT / "acuan/adegan_latih_atomik.csv"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ad_orig = pd.read_csv(ROOT / "acuan/adegan_latih.csv", encoding="utf-8-sig")
    merged: dict[str, str] = {}
    for jp in sorted(SCRATCH_OUT.glob("out_*.json")):
        obj = json.loads(jp.read_text(encoding="utf-8"))
        for it in obj.get("items", []):
            merged[str(it["key"])] = str(it["ringkasan_atomik"]).strip()

    rows = []
    missing = []
    for r in ad_orig.itertuples():
        key = f"{r.chapter}#{int(r.unit)}"
        atom = merged.get(key, "")
        if not atom:
            missing.append(key)
        rows.append(
            {
                "chapter": r.chapter,
                "unit": int(r.unit),
                "balon_awal": r.balon_awal,
                "balon_akhir": r.balon_akhir,
                "n_balon": int(r.n_balon),
                "ringkasan_ko": atom,
                "ringkasan_lama": str(r.ringkasan_ko),
                "bukti": "" if pd.isna(r.bukti) else str(r.bukti),
                "sumber": f"{r.sumber}; dekomposisi atomik Tahap 1 Opsi C",
            }
        )
    assert not missing, f"Ada unit hilang: {missing[:10]}"
    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    print(f"Disimpan {OUT_CSV}: {len(df_out)} baris.")

    res = subprocess.run(
        [sys.executable, str(ROOT / "evaluasi_manusia/opsi_c_data/validasi_atomik.py"), "--cek", str(OUT_CSV)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    print(res.stdout)
    if res.returncode != 0:
        print(res.stderr)
        sys.exit(res.returncode)


if __name__ == "__main__":
    main()
