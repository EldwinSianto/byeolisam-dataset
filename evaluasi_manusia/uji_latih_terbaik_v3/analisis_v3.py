"""analisis_v3.py — Buka kunci buta_bc3/, gabung konsisten dengan sesi buta_bc2/, dan bandingkan v3 vs v2 secara adil."""
import csv
import json
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

BASE3 = Path("evaluasi_manusia/uji_latih_terbaik_v3")
BUTA3 = BASE3 / "buta_bc3"
BUTA2 = Path("evaluasi_manusia/uji_latih_terbaik_v2/buta_bc2")

SK = {"Benar": 1.0, "Sebagian salah": 0.5, "Salah": 0.0, "Tak bermakna": 0.0}
CHS = ["ch001", "ch004", "ch007", "ch010", "ch013", "ch016"]
n_ch = len(CHS)

# 1. Verifikasi lembar & penilaian buta_bc3
L3 = pd.read_csv(BUTA3 / "lembar.csv", encoding="utf-8-sig")
K3 = pd.read_csv(BUTA3 / "kunci.csv", encoding="utf-8-sig")
P3 = pd.read_csv(BUTA3 / "penilaian.csv", encoding="utf-8-sig")
assert len(L3) == len(K3) == len(P3) == 76, (len(L3), len(K3), len(P3))
assert set(L3.id) == set(K3.id) == set(P3.id)
assert P3["penilaian"].isin(SK.keys()).all(), P3["penilaian"].unique()

D3 = L3.merge(K3, on="id").merge(P3, on="id")
D3["jenis"] = D3["jenis"].fillna("")
D3["catatan"] = D3["catatan"].fillna("")

# Muat penilaian sesi sama dari buta_bc2 untuk 24 kalimat yang identik persis
L2 = pd.read_csv(BUTA2 / "lembar.csv", encoding="utf-8-sig")
P2 = pd.read_csv(BUTA2 / "penilaian.csv", encoding="utf-8-sig")
D2 = L2.merge(P2, on="id")
D2["jenis"] = D2["jenis"].fillna("")
D2["catatan"] = D2["catatan"].fillna("")

grade_map = {}
for r in D2.itertuples():
    grade_map[(r.chapter, r.kalimat)] = (r.id, r.penilaian, r.jenis, r.catatan)
for r in D3.itertuples():
    grade_map[(r.chapter, r.kalimat)] = (r.id, r.penilaian, r.jenis, r.catatan)

print(f"Loaded buta_bc3: {len(D3)} kalimat baru dinilai buta + 24 kalimat warisan identik buta_bc2.", flush=True)
print("Distribusi penilaian 76 kalimat baru:", D3["penilaian"].value_counts().to_dict(), flush=True)

meta_v3 = json.loads((BASE3 / "meta_16ch_v3.json").read_text(encoding="utf-8"))
VARIANTS = ["t5_bc_v3_beam0", "t5_bc_v3_rerank", "t5_ens_v3_rerank"]

rows_v3 = []
for vname in VARIANTS:
    for c in CHS:
        for no, item in enumerate(meta_v3[vname][c], 1):
            s = item["kalimat"]
            assert (c, s) in grade_map, (vname, c, s)
            gid, pen, jen, cat = grade_map[(c, s)]
            rows_v3.append(
                dict(
                    id=gid,
                    sumber=vname,
                    chapter=c,
                    no=no,
                    kalimat=s,
                    skor=float(SK[pen]),
                    penilaian=pen,
                    jenis=jen,
                    catatan=cat,
                    lolos_v3=bool(item["lolos_v3"]),
                    alasan_v3=item["alasan"],
                    verif=bool(item["verif"]),
                    pf_ch=float(item["pf_ch"]),
                    pf_cl=float(item["pf_cl"]),
                    pf_unit=float(item["pf_unit"]),
                    pf_comb=float(item["pf_comb"]),
                )
            )

R3 = pd.DataFrame(rows_v3)
R3.to_csv(BUTA3 / "kalimat_dinilai_v3.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)


def apply_gate_df(df_src: pd.DataFrame, tau: float | None, min_keep: int = 0, use_comb: bool = False) -> pd.DataFrame:
    parts = []
    col_sc = "pf_comb" if use_comb else "pf_ch"
    for c in CHS:
        g = df_src[df_src["chapter"] == c]
        valid = g[g["lolos_v3"]]
        if tau is None:
            kept = valid
        else:
            kept = valid[valid[col_sc] >= tau]
        if len(kept) < min_keep and len(valid) > len(kept):
            top_sents = set(valid.sort_values("pf_comb", ascending=False).head(min_keep)["kalimat"].tolist())
            kept = valid[valid.index.isin(kept.index) | valid["kalimat"].isin(top_sents)]
        parts.append(kept)
    return pd.concat(parts, ignore_index=True) if parts else df_src.iloc[:0]


def ringkas_df(x: pd.DataFrame) -> dict:
    if not len(x):
        return dict(
            n_kalimat=0, kalimat_per_ch=0.0, zero_ch=n_ch, skor_fakta=np.nan, skor_fakta_ch=np.nan,
            benar_pct=np.nan, benar_per_ch=0.0, sebagian_pct=np.nan, salah_pct=np.nan,
            tokoh_tertukar_pct=np.nan, kejadian_dikarang_pct=np.nan,
        )
    ch_sc = x.groupby("chapter")["skor"].mean()
    zero_ch = n_ch - len(ch_sc)
    return dict(
        n_kalimat=int(len(x)),
        kalimat_per_ch=len(x) / n_ch,
        zero_ch=int(zero_ch),
        skor_fakta=float(x["skor"].mean()),
        skor_fakta_ch=float(ch_sc.mean()),
        benar_pct=float((x["penilaian"] == "Benar").mean()),
        benar_per_ch=float((x["penilaian"] == "Benar").sum() / n_ch),
        sebagian_pct=float((x["penilaian"] == "Sebagian salah").mean()),
        salah_pct=float(x["penilaian"].isin(["Salah", "Tak bermakna"]).mean()),
        tokoh_tertukar_pct=float((x["jenis"] == "Tokoh tertukar").mean()),
        kejadian_dikarang_pct=float((x["jenis"] == "Kejadian dikarang").mean()),
    )


# Bandingkan langsung terhadap hasil v2 (buta_bc2/kalimat_dinilai.csv)
R2 = pd.read_csv(BUTA2 / "kalimat_dinilai.csv", encoding="utf-8-sig")
R2["jenis"] = R2["jenis"].fillna("")

summary_rows = []
# Baseline v2 utama untuk acuan langsung
for v2_src in ("kobart_asli", "t5L_lama", "t5_bc_beam", "t5L_bc_beam"):
    g2 = R2[R2["sumber"] == v2_src]
    for gname, sub in [
        ("semua", g2),
        ("+ cek (v2)", g2[g2["lolos"]]),
        ("+ cek + mnli(0.80) (v2)", g2[g2["lolos_mnli_80"]]),
        ("+ cek + mnli(0.96) (v2)", g2[g2["lolos_mnli_96"]]),
        ("+ cek + mnli(0.97) (v2)", g2[g2["lolos_mnli_97"]]),
    ]:
        summary_rows.append({"sumber": v2_src, "saring": gname, **ringkas_df(sub)})

# Varian baru v3
for v3_src in VARIANTS:
    g3 = R3[R3["sumber"] == v3_src]
    for gname, sub in [
        ("semua", g3),
        ("+ saring_v3", apply_gate_df(g3, None, 0)),
        ("+ saring_v3 + mnli(0.80) murni", apply_gate_df(g3, 0.80, 0)),
        ("+ saring_v3 + mnli(0.95) murni", apply_gate_df(g3, 0.95, 0)),
        ("+ saring_v3 + mnli(0.96) murni", apply_gate_df(g3, 0.96, 0)),
        ("+ saring_v3 + mnli(0.96)+fb2", apply_gate_df(g3, 0.96, 2)),
        ("+ saring_v3 + mnli(0.97) murni", apply_gate_df(g3, 0.97, 0)),
        ("+ saring_v3 + mnli(0.97)+fb2", apply_gate_df(g3, 0.97, 2)),
        ("+ saring_v3 + pf_comb(0.95)", apply_gate_df(g3, 0.95, 0, use_comb=True)),
        ("+ saring_v3 + pf_comb(0.96)", apply_gate_df(g3, 0.96, 0, use_comb=True)),
    ]:
        summary_rows.append({"sumber": v3_src, "saring": gname, **ringkas_df(sub)})

T3 = pd.DataFrame(summary_rows)
T3.round(4).to_csv(BUTA3 / "hasil_perbandingan_v3_vs_v2.csv", index=False, encoding="utf-8-sig")

print("\n=== TABEL UTAMA PERBANDINGAN v3 vs v2 (6 CHAPTER SET SETEL — PENILAI LLM BUKAN MANUSIA) ===")
print(T3.round(3).to_string(index=False))

print("\n=== RINCIAN PER CHAPTER (jumlah_kalimat(mean_skor)) ===")
check_configs = [
    ("v2: t5_bc_beam (semua)", R2[R2["sumber"] == "t5_bc_beam"]),
    ("v2: t5_bc_beam (+cek+m96)", R2[(R2["sumber"] == "t5_bc_beam") & R2["lolos_mnli_96"]]),
    ("v2: t5_bc_beam (+cek+m97)", R2[(R2["sumber"] == "t5_bc_beam") & R2["lolos_mnli_97"]]),
    ("v3: t5_bc_v3_beam0 (semua)", R3[R3["sumber"] == "t5_bc_v3_beam0"]),
    ("v3: t5_bc_v3_rerank (semua)", R3[R3["sumber"] == "t5_bc_v3_rerank"]),
    ("v3: t5_bc_v3_rerank (+v3)", apply_gate_df(R3[R3["sumber"] == "t5_bc_v3_rerank"], None, 0)),
    ("v3: t5_bc_v3_rerank (+v3+m96)", apply_gate_df(R3[R3["sumber"] == "t5_bc_v3_rerank"], 0.96, 0)),
    ("v3: t5_bc_v3_rerank (+v3+m97)", apply_gate_df(R3[R3["sumber"] == "t5_bc_v3_rerank"], 0.97, 0)),
    ("v3: t5_ens_v3_rerank (semua)", R3[R3["sumber"] == "t5_ens_v3_rerank"]),
    ("v3: t5_ens_v3_rerank (+v3)", apply_gate_df(R3[R3["sumber"] == "t5_ens_v3_rerank"], None, 0)),
    ("v3: t5_ens_v3_rerank (+v3+m96)", apply_gate_df(R3[R3["sumber"] == "t5_ens_v3_rerank"], 0.96, 0)),
    ("v3: t5_ens_v3_rerank (+v3+m97)", apply_gate_df(R3[R3["sumber"] == "t5_ens_v3_rerank"], 0.97, 0)),
]
for label, sub in check_configs:
    by_c = sub.groupby("chapter")["skor"].agg(["count", "mean"])
    parts = [
        f"{c}:{int(by_c.loc[c, 'count'])}({by_c.loc[c, 'mean']:.2f})" if c in by_c.index else f"{c}:0(-)"
        for c in CHS
    ]
    print(f"  {label:32s}: " + " | ".join(parts))

print("\n=== UJI BERPASANGAN PER CHAPTER (n=6, Wilcoxon) ===")
paired_specs = [
    (
        "t5_bc_v3_rerank (semua) vs t5_bc_beam (semua)",
        R3[R3["sumber"] == "t5_bc_v3_rerank"],
        R2[R2["sumber"] == "t5_bc_beam"],
    ),
    (
        "t5_ens_v3_rerank (semua) vs t5_bc_beam (semua)",
        R3[R3["sumber"] == "t5_ens_v3_rerank"],
        R2[R2["sumber"] == "t5_bc_beam"],
    ),
    (
        "t5_bc_v3_rerank (+v3) vs t5_bc_beam (+cek)",
        apply_gate_df(R3[R3["sumber"] == "t5_bc_v3_rerank"], None, 0),
        R2[(R2["sumber"] == "t5_bc_beam") & R2["lolos"]],
    ),
    (
        "t5_ens_v3_rerank (+v3) vs t5_bc_beam (+cek)",
        apply_gate_df(R3[R3["sumber"] == "t5_ens_v3_rerank"], None, 0),
        R2[(R2["sumber"] == "t5_bc_beam") & R2["lolos"]],
    ),
    (
        "t5_bc_v3_rerank (+v3+m96) vs t5_bc_beam (+cek+m96)",
        apply_gate_df(R3[R3["sumber"] == "t5_bc_v3_rerank"], 0.96, 0),
        R2[(R2["sumber"] == "t5_bc_beam") & R2["lolos_mnli_96"]],
    ),
    (
        "t5_ens_v3_rerank (+v3+m96) vs t5_bc_beam (+cek+m96)",
        apply_gate_df(R3[R3["sumber"] == "t5_ens_v3_rerank"], 0.96, 0),
        R2[(R2["sumber"] == "t5_bc_beam") & R2["lolos_mnli_96"]],
    ),
]
for title, xb, xa in paired_specs:
    print(f"\n-- {title} --")
    for nm, fn in [
        ("skor_fakta", lambda x: x["skor"].mean() if len(x) else np.nan),
        ("benar_per_ch", lambda x: float((x["penilaian"] == "Benar").sum())),
        ("kalimat_per_ch", lambda x: float(len(x))),
        ("tokoh_tertukar", lambda x: float((x["jenis"] == "Tokoh tertukar").mean()) if len(x) else np.nan),
    ]:
        va = np.array([fn(xa[xa["chapter"] == c]) for c in CHS])
        vb = np.array([fn(xb[xb["chapter"] == c]) for c in CHS])
        d = vb - va
        valid = ~np.isnan(d)
        dv = d[valid]
        pw = float(wilcoxon(vb[valid], va[valid]).pvalue) if (len(dv) > 0 and (dv != 0).any()) else 1.0
        print(
            f"  {nm:16s}: {np.nanmean(va):.3f} -> {np.nanmean(vb):.3f} "
            f"(selisih {np.nanmean(d):+.3f}, M={int((dv>0).sum())}/S={int((dv==0).sum())}/K={int((dv<0).sum())}, p={pw:.3f})"
        )

print("\n=== CONTOH KELUARAN LENGKAP PER CHAPTER (t5_bc_v3_rerank & t5_ens_v3_rerank) ===")
for c in ("ch001", "ch004", "ch007", "ch010", "ch016"):
    print(f"\n--- [{c}] ---")
    for vname in ("t5_bc_v3_rerank", "t5_ens_v3_rerank"):
        sub = R3[(R3["sumber"] == vname) & (R3["chapter"] == c)]
        print(f"  [{vname}] ({len(sub)} kal, mean_skor={sub['skor'].mean():.3f}):")
        for r in sub.itertuples():
            print(
                f"    #{r.no:02d} | {r.penilaian:14s} | {r.jenis or '-':21s} | v3={str(r.lolos_v3):5s}({r.alasan_v3 or 'ok'}) | "
                f"pf={r.pf_ch:.3f} comb={r.pf_comb:.3f} | {r.kalimat}"
            )
