"""analisis_v4.py — Verifikasi buta_bc4, gabung penilaian konsisten buta_bc2+buta_bc3+buta_bc4, bandingkan v4 vs v3 vs v2."""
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

BASE4 = Path("evaluasi_manusia/uji_latih_terbaik_v4")
BUTA4 = BASE4 / "buta_bc4"
BUTA3 = Path("evaluasi_manusia/uji_latih_terbaik_v3/buta_bc3")
BUTA2 = Path("evaluasi_manusia/uji_latih_terbaik_v2/buta_bc2")

SK = {"Benar": 1.0, "Sebagian salah": 0.5, "Salah": 0.0, "Tak bermakna": 0.0}
CHS = ["ch001", "ch004", "ch007", "ch010", "ch013", "ch016"]
n_ch = len(CHS)

# 1. Verifikasi lembar & penilaian buta_bc4
L4 = pd.read_csv(BUTA4 / "lembar.csv", encoding="utf-8-sig")
K4 = pd.read_csv(BUTA4 / "kunci.csv", encoding="utf-8-sig")
P4 = pd.read_csv(BUTA4 / "penilaian.csv", encoding="utf-8-sig")
assert len(L4) == len(K4) == len(P4), (len(L4), len(K4), len(P4))
assert set(L4.id) == set(K4.id) == set(P4.id)
assert P4["penilaian"].isin(SK.keys()).all(), P4["penilaian"].unique()

D4 = L4.merge(K4, on="id").merge(P4, on="id")
D4["jenis"] = D4["jenis"].fillna("")
D4["catatan"] = D4["catatan"].fillna("")

# Wariskan penilaian konsisten dari sesi yang sama: buta_bc2, buta_bc3, lalu buta_bc4
grade_map = {}
for bdir in (BUTA2, BUTA3):
    lb = pd.read_csv(bdir / "lembar.csv", encoding="utf-8-sig")
    pb = pd.read_csv(bdir / "penilaian.csv", encoding="utf-8-sig")
    db = lb.merge(pb, on="id")
    db["jenis"] = db["jenis"].fillna("")
    db["catatan"] = db["catatan"].fillna("")
    for r in db.itertuples():
        grade_map[(r.chapter, r.kalimat)] = (r.id, r.penilaian, r.jenis, r.catatan)
for r in D4.itertuples():
    grade_map[(r.chapter, r.kalimat)] = (r.id, r.penilaian, r.jenis, r.catatan)

print(f"Verified buta_bc4: {len(D4)} kalimat baru dinilai buta.", flush=True)
print("Distribusi penilaian 75 kalimat baru:", D4["penilaian"].value_counts().to_dict(), flush=True)

meta_v4 = json.loads((BASE4 / "meta_16ch_v4.json").read_text(encoding="utf-8"))
VARIANTS = ["t5_v3_beam0_nli2", "t5_v4_beam0", "t5_v4_beam0_salvage", "t5_v4_ens2_rerank"]

rows_v4 = []
for vname in VARIANTS:
    for c in CHS:
        for no, item in enumerate(meta_v4[vname][c], 1):
            s = item["kalimat"]
            assert (c, s) in grade_map, (vname, c, s)
            gid, pen, jen, cat = grade_map[(c, s)]
            rows_v4.append(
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
                    lolos_v4=bool(item["lolos_v4"]),
                    alasan_v4=item["alasan"],
                    verif=bool(item["verif"]),
                    pf_ch=float(item["pf_ch"]),
                    pf_cl=float(item["pf_cl"]),
                    pf_unit=float(item["pf_unit"]),
                    pf_comb=float(item["pf_comb"]),
                    pf_rob_ch=float(item["pf_rob_ch"]),
                    pf_rob_cl=float(item["pf_rob_cl"]),
                    pf_rob_unit=float(item["pf_rob_unit"]),
                    pf_rob_comb=float(item["pf_rob_comb"]),
                )
            )

R4 = pd.DataFrame(rows_v4)
R4.to_csv(BUTA4 / "kalimat_dinilai_v4.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)


def apply_gate_df(df_src: pd.DataFrame, tau: float | None, min_keep: int = 0, col: str = "pf_comb", pass_col: str = "lolos_v4") -> pd.DataFrame:
    parts = []
    for c in CHS:
        g = df_src[df_src["chapter"] == c]
        valid = g[g[pass_col]]
        kept = valid if tau is None else valid[valid[col] >= tau]
        if len(kept) < min_keep and len(valid) > len(kept):
            top_sents = set(valid.sort_values(col, ascending=False).head(min_keep)["kalimat"].tolist())
            kept = valid[valid.index.isin(kept.index) | valid["kalimat"].isin(top_sents)]
        parts.append(kept)
    return pd.concat(parts, ignore_index=True) if parts else df_src.iloc[:0]


def ringkas_df(x: pd.DataFrame) -> dict:
    if not len(x):
        return dict(
            n_kalimat=0, kalimat_per_ch=0.0, zero_ch=n_ch, skor_fakta=np.nan, skor_fakta_ch=np.nan,
            benar_pct=np.nan, benar_per_ch=0.0, benar_non_salinan_per_ch=0.0,
            sebagian_pct=np.nan, salah_pct=np.nan, tokoh_tertukar_pct=np.nan, kejadian_dikarang_pct=np.nan,
        )
    ch_sc = x.groupby("chapter")["skor"].mean()
    zero_ch = n_ch - len(ch_sc)
    b_nonsal = (x["penilaian"] == "Benar") & (x["jenis"] != "Salinan dialog")
    return dict(
        n_kalimat=int(len(x)),
        kalimat_per_ch=len(x) / n_ch,
        zero_ch=int(zero_ch),
        skor_fakta=float(x["skor"].mean()),
        skor_fakta_ch=float(ch_sc.mean()),
        benar_pct=float((x["penilaian"] == "Benar").mean()),
        benar_per_ch=float((x["penilaian"] == "Benar").sum() / n_ch),
        benar_non_salinan_per_ch=float(b_nonsal.sum() / n_ch),
        sebagian_pct=float((x["penilaian"] == "Sebagian salah").mean()),
        salah_pct=float(x["penilaian"].isin(["Salah", "Tak bermakna"]).mean()),
        tokoh_tertukar_pct=float((x["jenis"] == "Tokoh tertukar").mean()),
        kejadian_dikarang_pct=float((x["jenis"] == "Kejadian dikarang").mean()),
    )


R2 = pd.read_csv(BUTA2 / "kalimat_dinilai.csv", encoding="utf-8-sig")
R2["jenis"] = R2["jenis"].fillna("")
R3 = pd.read_csv(BUTA3 / "kalimat_dinilai_v3.csv", encoding="utf-8-sig")
R3["jenis"] = R3["jenis"].fillna("")

summary_rows = []
# Baseline v2
for v2_src in ("kobart_asli", "t5_bc_beam"):
    g2 = R2[R2["sumber"] == v2_src]
    gates2 = [("semua", g2), ("+ cek (v2)", g2[g2["lolos"]])]
    if v2_src == "t5_bc_beam":
        gates2.append(("+ cek + mnli(0.96) (v2)", g2[g2["lolos_mnli_96"]]))
    for gname, sub in gates2:
        summary_rows.append({"sumber": v2_src, "saring": gname, **ringkas_df(sub)})

# Baseline v3
for v3_src, gates3 in [
    (
        "t5_bc_v3_beam0",
        [
            ("semua", lambda g: g),
            ("+ saring_v3", lambda g: apply_gate_df(g, None, 0, "pf_ch", "lolos_v3")),
            ("+ saring_v3 + mnli(0.96) murni", lambda g: apply_gate_df(g, 0.96, 0, "pf_ch", "lolos_v3")),
            ("+ saring_v3 + mnli(0.96)+fb2", lambda g: apply_gate_df(g, 0.96, 2, "pf_comb", "lolos_v3")),
            ("+ saring_v3 + mnli(0.97) murni", lambda g: apply_gate_df(g, 0.97, 0, "pf_ch", "lolos_v3")),
        ],
    ),
    (
        "t5_ens_v3_rerank",
        [
            ("semua", lambda g: g),
            ("+ saring_v3", lambda g: apply_gate_df(g, None, 0, "pf_ch", "lolos_v3")),
            ("+ saring_v3 + mnli(0.96) murni", lambda g: apply_gate_df(g, 0.96, 0, "pf_ch", "lolos_v3")),
            ("+ saring_v3 + mnli(0.97) murni", lambda g: apply_gate_df(g, 0.97, 0, "pf_ch", "lolos_v3")),
        ],
    ),
]:
    g3 = R3[R3["sumber"] == v3_src]
    for gname, fn in gates3:
        summary_rows.append({"sumber": v3_src, "saring": gname, **ringkas_df(fn(g3))})

# Varian v4: ensemble NLI v2 (pf_comb) + RoBERTa tunggal (pf_rob_comb)
TAUS_ENS = [0.70, 0.75, 0.80, 0.83, 0.85, 0.88]
TAUS_ROB = [0.75, 0.80, 0.83, 0.85]
for v4_src in VARIANTS:
    g4 = R4[R4["sumber"] == v4_src]
    summary_rows.append({"sumber": v4_src, "saring": "semua", **ringkas_df(g4)})
    summary_rows.append({"sumber": v4_src, "saring": "+ saring_v4", **ringkas_df(apply_gate_df(g4, None, 0))})
    for tau in TAUS_ENS:
        summary_rows.append({"sumber": v4_src, "saring": f"+ v4 + nli2_ens({tau:.2f})", **ringkas_df(apply_gate_df(g4, tau, 0, "pf_comb"))})
        summary_rows.append({"sumber": v4_src, "saring": f"+ v4 + nli2_ens({tau:.2f})+fb2", **ringkas_df(apply_gate_df(g4, tau, 2, "pf_comb"))})
    for tau in TAUS_ROB:
        summary_rows.append({"sumber": v4_src, "saring": f"+ v4 + nli2_rob({tau:.2f})", **ringkas_df(apply_gate_df(g4, tau, 0, "pf_rob_comb"))})
        summary_rows.append({"sumber": v4_src, "saring": f"+ v4 + nli2_rob({tau:.2f})+fb2", **ringkas_df(apply_gate_df(g4, tau, 2, "pf_rob_comb"))})

T4 = pd.DataFrame(summary_rows)
T4.round(4).to_csv(BUTA4 / "hasil_perbandingan_v4_vs_v3.csv", index=False, encoding="utf-8-sig")

print("\n=== TABEL UTAMA PERBANDINGAN v4 vs v3 vs v2 (6 CHAPTER SET SETEL — PENILAI LLM BUKAN MANUSIA) ===")
show_mask = (
    T4["sumber"].isin(["kobart_asli", "t5_bc_beam", "t5_bc_v3_beam0", "t5_ens_v3_rerank"])
    | T4["saring"].isin([
        "semua", "+ saring_v4",
        "+ v4 + nli2_ens(0.75)", "+ v4 + nli2_ens(0.80)", "+ v4 + nli2_ens(0.80)+fb2",
        "+ v4 + nli2_ens(0.83)", "+ v4 + nli2_ens(0.83)+fb2", "+ v4 + nli2_ens(0.85)", "+ v4 + nli2_ens(0.85)+fb2",
        "+ v4 + nli2_rob(0.80)", "+ v4 + nli2_rob(0.83)", "+ v4 + nli2_rob(0.85)",
    ])
)
print(T4[show_mask].round(3).to_string(index=False))

print("\n=== RINCIAN PER CHAPTER (jumlah_kalimat(mean_skor)) ===")
ch_specs = [
    ("v2: t5_bc_beam (semua)", R2[R2["sumber"] == "t5_bc_beam"]),
    ("v3: t5_bc_v3_beam0 (semua)", R3[R3["sumber"] == "t5_bc_v3_beam0"]),
    ("v3: t5_bc_v3_beam0 (+v3+m96)", apply_gate_df(R3[R3["sumber"] == "t5_bc_v3_beam0"], 0.96, 0, "pf_ch", "lolos_v3")),
    ("v3: t5_ens_v3_rerank (+v3+m97)", apply_gate_df(R3[R3["sumber"] == "t5_ens_v3_rerank"], 0.97, 0, "pf_ch", "lolos_v3")),
    ("v4: t5_v3_beam0_nli2 (+v4+ens.80)", apply_gate_df(R4[R4["sumber"] == "t5_v3_beam0_nli2"], 0.80, 0, "pf_comb")),
    ("v4: t5_v4_beam0 (semua)", R4[R4["sumber"] == "t5_v4_beam0"]),
    ("v4: t5_v4_beam0 (+v4+ens.80)", apply_gate_df(R4[R4["sumber"] == "t5_v4_beam0"], 0.80, 0, "pf_comb")),
    ("v4: t5_v4_beam0 (+v4+ens.83+fb2)", apply_gate_df(R4[R4["sumber"] == "t5_v4_beam0"], 0.83, 2, "pf_comb")),
    ("v4: t5_v4_beam0_salvage (+v4+ens.80)", apply_gate_df(R4[R4["sumber"] == "t5_v4_beam0_salvage"], 0.80, 0, "pf_comb")),
    ("v4: t5_v4_beam0_salvage (+v4+ens.83+fb2)", apply_gate_df(R4[R4["sumber"] == "t5_v4_beam0_salvage"], 0.83, 2, "pf_comb")),
    ("v4: t5_v4_ens2_rerank (semua)", R4[R4["sumber"] == "t5_v4_ens2_rerank"]),
    ("v4: t5_v4_ens2_rerank (+v4+ens.80)", apply_gate_df(R4[R4["sumber"] == "t5_v4_ens2_rerank"], 0.80, 0, "pf_comb")),
    ("v4: t5_v4_ens2_rerank (+v4+ens.83)", apply_gate_df(R4[R4["sumber"] == "t5_v4_ens2_rerank"], 0.83, 0, "pf_comb")),
    ("v4: t5_v4_ens2_rerank (+v4+ens.85)", apply_gate_df(R4[R4["sumber"] == "t5_v4_ens2_rerank"], 0.85, 0, "pf_comb")),
]
for lbl, sub in ch_specs:
    by_c = sub.groupby("chapter")["skor"].agg(["count", "mean"])
    parts = [f"{c}:{int(by_c.loc[c, 'count'])}({by_c.loc[c, 'mean']:.2f})" if c in by_c.index else f"{c}:0(-)" for c in CHS]
    print(f"  {lbl:42s}: " + " | ".join(parts))

print("\n=== UJI BERPASANGAN WILCOXON PER CHAPTER (n=6) ===")
paired = [
    ("t5_v4_beam0 (semua) vs t5_bc_v3_beam0 (semua)", R4[R4["sumber"] == "t5_v4_beam0"], R3[R3["sumber"] == "t5_bc_v3_beam0"]),
    ("t5_v4_beam0_salvage (+v4+ens.80) vs t5_bc_v3_beam0 (+v3+m96)", apply_gate_df(R4[R4["sumber"] == "t5_v4_beam0_salvage"], 0.80, 0, "pf_comb"), apply_gate_df(R3[R3["sumber"] == "t5_bc_v3_beam0"], 0.96, 0, "pf_ch", "lolos_v3")),
    ("t5_v4_ens2_rerank (+v4+ens.80) vs t5_ens_v3_rerank (+v3+m97)", apply_gate_df(R4[R4["sumber"] == "t5_v4_ens2_rerank"], 0.80, 0, "pf_comb"), apply_gate_df(R3[R3["sumber"] == "t5_ens_v3_rerank"], 0.97, 0, "pf_ch", "lolos_v3")),
    ("t5_v4_ens2_rerank (+v4+ens.83) vs t5_ens_v3_rerank (+v3+m97)", apply_gate_df(R4[R4["sumber"] == "t5_v4_ens2_rerank"], 0.83, 0, "pf_comb"), apply_gate_df(R3[R3["sumber"] == "t5_ens_v3_rerank"], 0.97, 0, "pf_ch", "lolos_v3")),
    ("t5_v4_ens2_rerank (+v4+ens.85) vs t5_bc_v3_beam0 (+v3+m96)", apply_gate_df(R4[R4["sumber"] == "t5_v4_ens2_rerank"], 0.85, 0, "pf_comb"), apply_gate_df(R3[R3["sumber"] == "t5_bc_v3_beam0"], 0.96, 0, "pf_ch", "lolos_v3")),
    ("t5_v4_ens2_rerank (+v4+ens.80) vs t5_bc_beam (+cek+m96)", apply_gate_df(R4[R4["sumber"] == "t5_v4_ens2_rerank"], 0.80, 0, "pf_comb"), R2[(R2["sumber"] == "t5_bc_beam") & R2["lolos_mnli_96"]]),
]
for title, xb, xa in paired:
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
        print(f"  {nm:16s}: {np.nanmean(va):.3f} -> {np.nanmean(vb):.3f} (selisih {np.nanmean(d):+.3f}, M={int((dv>0).sum())}/S={int((dv==0).sum())}/K={int((dv<0).sum())}, p={pw:.3f})")

print("\n=== CONTOH KELUARAN LENGKAP v4 (t5_v4_beam0_salvage & t5_v4_ens2_rerank) ===")
for c in CHS:
    print(f"\n--- [{c}] ---")
    for vname in ("t5_v4_beam0_salvage", "t5_v4_ens2_rerank"):
        sub = R4[(R4["sumber"] == vname) & (R4["chapter"] == c)]
        print(f"  [{vname}] ({len(sub)} kal, mean_skor={sub['skor'].mean():.3f}):")
        for r in sub.itertuples():
            print(f"    #{r.no:02d} | {r.penilaian:14s} | {r.jenis or '-':21s} | v4={str(r.lolos_v4):5s}({r.alasan_v4 or 'ok'}) | comb={r.pf_comb:.3f} rob={r.pf_rob_comb:.3f} | {r.kalimat}")
