"""bantu_nilai.py — Helper penilaian buta aman (HANYA baca buta_resmi/lembar.csv & data/dialog.csv; TIDAK pernah buka kunci.csv)."""
import argparse
import csv
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)

import pandas as pd

BUTA = Path("evaluasi_manusia/uji_resmi_26ch/buta_resmi")
VALID_PEN = {"Benar", "Sebagian salah", "Salah", "Tak bermakna"}
VALID_JEN = {"", "Tokoh tertukar", "Kejadian dikarang", "Hubungan/alasan salah", "Salinan dialog", "Format rusak", "Nama tidak dikenal", "Lainnya"}


def cmd_lihat(chapters: list[str]):
    df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan")
    lem = pd.read_csv(BUTA / "lembar.csv", encoding="utf-8-sig")
    for c in chapters:
        print(f"================ {c} =================")
        sub_d = df[df["chapter"] == c]
        for i, r in enumerate(sub_d.itertuples()):
            print(f"{i:03d} [{r.panel}] {r.pembicara} ({r.tipe}): {r.teks}")
        print(f"--- LEMBAR BUTA {c} ---")
        sub_l = lem[lem["chapter"] == c]
        for r in sub_l.itertuples():
            print(f"{r.id} | {r.kalimat}")


def cmd_simpan(batch_file: Path | None):
    lem = pd.read_csv(BUTA / "lembar.csv", encoding="utf-8-sig")
    valid_ids = set(lem["id"])
    p_csv = BUTA / "penilaian.csv"
    existing = {}
    if p_csv.exists():
        ep = pd.read_csv(p_csv, encoding="utf-8-sig")
        ep["jenis"] = ep["jenis"].fillna("")
        ep["catatan"] = ep["catatan"].fillna("")
        for r in ep.itertuples():
            existing[r.id] = (r.penilaian, r.jenis, r.catatan)

    src_text = batch_file.read_text(encoding="utf-8") if batch_file else sys.stdin.read()
    added = 0
    for line_no, ln in enumerate(src_text.splitlines(), 1):
        ln = ln.strip()
        if not ln or ln.startswith("id|"):
            continue
        parts = ln.split("|", 3)
        if len(parts) != 4:
            raise ValueError(f"Baris {line_no} harus berformat id|penilaian|jenis|catatan: {ln}")
        cid, pen, jen, cat = [x.strip() for x in parts]
        assert cid in valid_ids, f"ID tidak ditemukan di lembar.csv: {cid}"
        assert pen in VALID_PEN, f"Penilaian tidak valid untuk {cid}: {pen}"
        assert jen in VALID_JEN, f"Jenis tidak valid untuk {cid}: {jen}"
        existing[cid] = (pen, jen, cat)
        added += 1

    # Urutkan konsisten mengikuti urutan ID di lembar.csv
    rows = []
    for cid in lem["id"]:
        if cid in existing:
            pen, jen, cat = existing[cid]
            rows.append(dict(id=cid, penilaian=pen, jenis=jen, catatan=cat))
    pd.DataFrame(rows).to_csv(p_csv, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    rem = sorted(valid_ids - set(existing.keys()))
    print(f"Tersimpan {added} baris; total dinilai: {len(existing)}/{len(valid_ids)}; sisa: {len(rem)}")


def cmd_cek():
    lem = pd.read_csv(BUTA / "lembar.csv", encoding="utf-8-sig")
    p_csv = BUTA / "penilaian.csv"
    p = pd.read_csv(p_csv, encoding="utf-8-sig")
    p["jenis"] = p["jenis"].fillna("")
    assert len(p) == len(lem), (len(p), len(lem))
    assert set(p["id"]) == set(lem["id"]), "ID tidak cocok"
    assert not p["penilaian"].isna().any()
    assert p["penilaian"].isin(VALID_PEN).all()
    assert p["jenis"].isin(VALID_JEN).all()
    print(f"VERIFIKASI INTEGRITAS OK: {len(p)}/{len(lem)} kalimat valid!", p["penilaian"].value_counts().to_dict())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_l = sub.add_parser("lihat")
    p_l.add_argument("chapters", nargs="+")
    p_s = sub.add_parser("simpan")
    p_s.add_argument("--file", type=Path, default=None)
    sub.add_parser("cek")
    args = ap.parse_args()
    if args.cmd == "lihat":
        cmd_lihat(args.chapters)
    elif args.cmd == "simpan":
        cmd_simpan(args.file)
    elif args.cmd == "cek":
        cmd_cek()


if __name__ == "__main__":
    main()
