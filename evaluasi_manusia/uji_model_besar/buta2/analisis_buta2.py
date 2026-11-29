"""analisis_buta2.py — buka kunci penilaian fakta buta (sesi tunggal, 26 chapter uji) dan bandingkan
Metode 2 (KoBART per adegan + cek), T5-large (t5L_teks_806_s0), dan T5 base (t5_806_s0).

Skor fakta: Benar = 1,0, Sebagian salah = 0,5, Salah / Tak bermakna = 0,0.
'+ cek' = hanya kalimat yang lolos cek atribusi v2 (cek_atribusi.Penyaring).
Dilengkapi uji per chapter (Wilcoxon signed-rank + bootstrap 5.000 ulangan + Holm-Bonferroni)
serta perbandingan retrospektif konsistensi antar penilai/sesi LLM.
"""
import csv
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sentence_transformers import SentenceTransformer
from sklearn.metrics import cohen_kappa_score

import cek_atribusi as C

B = Path("evaluasi_manusia/uji_model_besar/buta2")
SK = {"Benar": 1.0, "Sebagian salah": 0.5, "Salah": 0.0, "Tak bermakna": 0.0}

L = pd.read_csv(B / "lembar.csv", encoding="utf-8-sig")
K = pd.read_csv(B / "kunci.csv", encoding="utf-8-sig")
P = pd.read_csv(B / "penilaian.csv", encoding="utf-8-sig")
assert len(L) == len(K) == len(P) == 640, (len(L), len(K), len(P))
assert set(L.id) == set(K.id) == set(P.id)

D = L.merge(K, on="id").merge(P, on="id")
D["jenis"] = D["jenis"].fillna("")
D["catatan"] = D["catatan"].fillna("")
D["skor"] = D["penilaian"].map(SK)
D["sumber_list"] = D["sumber"].astype(str).str.split(";")
UJI = sorted(D["chapter"].unique())
n = len(UJI)
assert n == 26

try:
    st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device="cuda")
    print("KR-SBERT device: cuda")
except Exception as e:
    print(f"CUDA gagal ({e}), fallback ke cpu")
    st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device="cpu")

enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig")
tk = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
Pn = C.Penyaring(tk.pembicara.tolist(), enc)


def lolos(kal, c):
    """(lolos saring, kategori cek, alasan) per kalimat: terverifikasi / diberi peringatan / tak bisa dicek."""
    lol, al = Pn.saring(list(kal), df[df.chapter == c])
    s = set(lol)
    out = []
    for k, a in zip(kal, al):
        if not Pn.klausa(k):
            ck = "tak bisa dicek"
        elif a == "":
            ck = "terverifikasi"
        else:
            ck = "diberi peringatan"
        out.append((k in s, ck, a))
    return out


METODE = [
    ("kobart_unit", "KoBART per adegan"),
    ("t5L_teks_806_s0", "T5-large"),
    ("t5_806_s0", "T5 base"),
]

rows = []
for src, nama in METODE:
    for c in UJI:
        kal = [
            ln[2:].strip()
            for ln in Path(f"ringkasan/{src}/{c}.md").read_text(encoding="utf-8").splitlines()
            if ln.startswith("- ")
        ]
        sub = D[(D["chapter"] == c) & D["sumber_list"].apply(lambda xs: src in xs)].set_index("kalimat")
        assert len(sub) == len(kal), (src, c, len(sub), len(kal))
        for no, (k, (lo, ck, al)) in enumerate(zip(kal, lolos(kal, c)), 1):
            r = sub.loc[k]
            rows.append(
                dict(
                    id=r["id"],
                    sumber=src,
                    metode=nama,
                    chapter=c,
                    no=no,
                    kalimat=k,
                    skor=float(r["skor"]),
                    penilaian=r["penilaian"],
                    jenis=r["jenis"],
                    catatan=r["catatan"],
                    lolos=bool(lo),
                    cek=ck,
                    alasan_cek=al,
                )
            )

R = pd.DataFrame(rows)
R.to_csv(B / "kalimat_dinilai.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)


def ringkas(x):
    ch_scores = x.groupby("chapter")["skor"].mean()
    return pd.Series(
        {
            "n_kalimat": int(len(x)),
            "kalimat_per_ch": len(x) / n,
            "skor_fakta": x["skor"].mean(),
            "skor_fakta_ch": ch_scores.mean(),
            "benar_per_ch": (x["penilaian"] == "Benar").sum() / n,
            "benar_bukan_salinan_per_ch": ((x["penilaian"] == "Benar") & (x["jenis"] != "Salinan dialog")).sum() / n,
            "benar_pct": (x["penilaian"] == "Benar").mean(),
            "sebagian_pct": (x["penilaian"] == "Sebagian salah").mean(),
            "salah_pct": x["penilaian"].isin(["Salah", "Tak bermakna"]).mean(),
            "tak_bermakna_pct": (x["penilaian"] == "Tak bermakna").mean(),
            "tokoh_tertukar_pct": (x["jenis"] == "Tokoh tertukar").mean(),
            "salinan_dialog_pct": (x["jenis"] == "Salinan dialog").mean(),
        }
    )


urutan_metode = [m[1] for m in METODE]
T = pd.concat(
    [
        R.groupby("metode", sort=False).apply(ringkas).reindex(urutan_metode).assign(saring="semua"),
        R[R["lolos"]].groupby("metode", sort=False).apply(ringkas).reindex(urutan_metode).assign(saring="+ cek"),
    ]
).reset_index()
T.round(4).to_csv(B / "hasil_buta.csv", index=False, encoding="utf-8-sig")

print("\n=== TABEL UTAMA (SESI BUTA TUNGGAL buta2, 26 CHAPTER) ===")
print(T.round(3).to_string(index=False))

print("\n=== DISTRIBUSI PENILAIAN (semua) ===")
print(pd.crosstab(R["metode"], R["penilaian"], margins=True).reindex(urutan_metode + ["All"]))

print("\n=== DISTRIBUSI PENILAIAN (+ cek) ===")
print(pd.crosstab(R[R["lolos"]]["metode"], R[R["lolos"]]["penilaian"], margins=True).reindex(urutan_metode + ["All"]))

print("\n=== DISTRIBUSI JENIS (semua) ===")
j_tab = pd.crosstab(R["metode"], R["jenis"].replace("", "(Kosong/Benar non-salinan)"))
print(j_tab.reindex(urutan_metode).to_string())

print("\n=== DISTRIBUSI JENIS (+ cek) ===")
j_cek = pd.crosstab(R[R["lolos"]]["metode"], R[R["lolos"]]["jenis"].replace("", "(Kosong/Benar non-salinan)"))
print(j_cek.reindex(urutan_metode).to_string())

print("\n=== EFEKTIVITAS CEK ATRIBUSI (apakah cek memisahkan benar vs salah?) ===")
eff = (
    R.groupby(["metode", "cek"])
    .agg(
        n=("skor", "size"),
        skor_fakta=("skor", "mean"),
        benar_pct=("penilaian", lambda s: (s == "Benar").mean()),
        salah_pct=("penilaian", lambda s: s.isin(["Salah", "Tak bermakna"]).mean()),
    )
    .round(3)
)
print(eff.to_string())

# Uji statistik berpasangan per chapter
def per_ch(sub, f):
    return np.array([f(sub[sub["chapter"] == c]) for c in UJI], dtype=float)


def holm_bonferroni(df_uji, group_cols):
    df_uji = df_uji.copy()
    df_uji["p_holm"] = np.nan
    for _, idx in df_uji.groupby(group_cols).groups.items():
        sub = df_uji.loc[idx].dropna(subset=["p_wilcoxon"]).sort_values("p_wilcoxon")
        m = len(sub)
        maks = 0.0
        for r, i in enumerate(sub.index):
            maks = max(maks, min(1.0, (m - r) * float(df_uji.loc[i, "p_wilcoxon"])))
            df_uji.loc[i, "p_holm"] = maks
    return df_uji


rng = np.random.default_rng(0)
stat_rows = []
metrics = [
    ("skor_fakta", lambda x: x["skor"].mean() if len(x) else np.nan),
    ("benar_per_ch", lambda x: float((x["penilaian"] == "Benar").sum())),
    ("benar_bukan_salinan_per_ch", lambda x: float(((x["penilaian"] == "Benar") & (x["jenis"] != "Salinan dialog")).sum())),
]

# 1) Dalam kondisi sama (semua, + cek)
pairs_within = [
    ("KoBART per adegan", "T5-large"),
    ("KoBART per adegan", "T5 base"),
    ("T5-large", "T5 base"),
]
for sar, X in (("semua", R), ("+ cek", R[R["lolos"]])):
    for a, b in pairs_within:
        for nm, f in metrics:
            A = per_ch(X[X["metode"] == a], f)
            Bb = per_ch(X[X["metode"] == b], f)
            m = ~np.isnan(A) & ~np.isnan(Bb)
            d = (A - Bb)[m]
            bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)])
            p = float(wilcoxon(A[m], Bb[m]).pvalue) if len(d) >= 5 and (d != 0).any() else 1.0
            stat_rows.append(
                dict(
                    kelompok=f"dalam_{sar}",
                    saring_a=sar,
                    metode_a=a,
                    saring_b=sar,
                    metode_b=b,
                    ukuran=nm,
                    n_ch=int(m.sum()),
                    rata_a=float(A[m].mean()),
                    rata_b=float(Bb[m].mean()),
                    selisih=float(d.mean()),
                    ci_bawah=float(np.percentile(bs, 2.5)),
                    ci_atas=float(np.percentile(bs, 97.5)),
                    menang_a=int((d > 0).sum()),
                    kalah_a=int((d < 0).sum()),
                    seri=int((d == 0).sum()),
                    p_wilcoxon=p,
                )
            )

# 2) Silang utama: Metode 2 (KoBART + cek) vs T5 (semua, tanpa cek)
pairs_cross = [
    ("+ cek", "KoBART per adegan", "semua", "T5-large"),
    ("+ cek", "KoBART per adegan", "semua", "T5 base"),
]
for sa, a, sb, b in pairs_cross:
    Xa = R[R["lolos"]] if sa == "+ cek" else R
    Xb = R[R["lolos"]] if sb == "+ cek" else R
    for nm, f in metrics:
        A = per_ch(Xa[Xa["metode"] == a], f)
        Bb = per_ch(Xb[Xb["metode"] == b], f)
        m = ~np.isnan(A) & ~np.isnan(Bb)
        d = (A - Bb)[m]
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)])
        p = float(wilcoxon(A[m], Bb[m]).pvalue) if len(d) >= 5 and (d != 0).any() else 1.0
        stat_rows.append(
            dict(
                kelompok="silang_metode2_vs_t5_semua",
                saring_a=sa,
                metode_a=a,
                saring_b=sb,
                metode_b=b,
                ukuran=nm,
                n_ch=int(m.sum()),
                rata_a=float(A[m].mean()),
                rata_b=float(Bb[m].mean()),
                selisih=float(d.mean()),
                ci_bawah=float(np.percentile(bs, 2.5)),
                ci_atas=float(np.percentile(bs, 97.5)),
                menang_a=int((d > 0).sum()),
                kalah_a=int((d < 0).sum()),
                seri=int((d == 0).sum()),
                p_wilcoxon=p,
            )
        )

U_df = pd.DataFrame(stat_rows)
U_df = holm_bonferroni(U_df, ["kelompok", "ukuran"])
U_df.round(4).to_csv(B / "uji_statistik.csv", index=False, encoding="utf-8-sig")

print("\n=== UJI STATISTIK PER CHAPTER (WILCOXON + BOOTSTRAP 5000 + HOLM) ===")
print(U_df.round(4).to_string(index=False))

# Cek apakah ada chapter kosong pada + cek
print("\n=== CHAPTER DENGAN N_KALIMAT = 0 PADA + CEK ===")
cnt_cek = R[R["lolos"]].groupby(["metode", "chapter"]).size().unstack(fill_value=0)
for mname in urutan_metode:
    zeros = [c for c in UJI if cnt_cek.loc[mname, c] == 0]
    print(f"{mname}: nol={zeros}, min={int(cnt_cek.loc[mname].min())}, max={int(cnt_cek.loc[mname].max())}")

# Perbandingan retrospektif antar sesi / penilai
print("\n=== KONSISTENSI ANTAR PENILAI / SESI (RETROSPEKTIF) ===")
# 1) KoBART vs uji_unit/hasil_gabung.csv (sesi Claude lama)
G_lama = pd.read_csv("evaluasi_manusia/uji_unit/hasil_gabung.csv", encoding="utf-8-sig")
G_lama["skor_lama"] = G_lama["penilaian"].map(SK)
kb_now = R[R["sumber"] == "kobart_unit"].merge(
    G_lama[["chapter", "kalimat", "penilaian", "skor_lama"]].rename(columns={"penilaian": "lama"}),
    on=["chapter", "kalimat"],
)
assert len(kb_now) == 183
kap_kb = cohen_kappa_score(kb_now["lama"], kb_now["penilaian"])
print(
    f"KoBART semua (n={len(kb_now)}): sama {(kb_now['penilaian'] == kb_now['lama']).mean():.1%}, "
    f"kappa={kap_kb:.3f}, skor sesi lama {kb_now['skor_lama'].mean():.3f} -> sesi ini {kb_now['skor'].mean():.3f}"
)
kb_cek = kb_now[kb_now["lolos"]]
kap_kb_cek = cohen_kappa_score(kb_cek["lama"], kb_cek["penilaian"])
print(
    f"KoBART + cek / Metode 2 (n={len(kb_cek)}): sama {(kb_cek['penilaian'] == kb_cek['lama']).mean():.1%}, "
    f"kappa={kap_kb_cek:.3f}, skor sesi lama {kb_cek['skor_lama'].mean():.3f} -> sesi ini {kb_cek['skor'].mean():.3f}"
)
print(pd.crosstab(kb_now["lama"], kb_now["penilaian"]))

# 2) T5-large & T5 base vs buta/kalimat_dinilai.csv (sesi Claude buta)
B1 = pd.read_csv("evaluasi_manusia/uji_model_besar/buta/kalimat_dinilai.csv", encoding="utf-8-sig")
for src, nm in (("t5L_teks_806_s0", "T5-large"), ("t5_806_s0", "T5 base")):
    sub1 = B1[B1["metode"] == nm][["chapter", "kalimat", "penilaian", "skor"]].rename(
        columns={"penilaian": "claude_buta", "skor": "skor_claude"}
    )
    sub2 = R[R["sumber"] == src].merge(sub1, on=["chapter", "kalimat"])
    kap = cohen_kappa_score(sub2["claude_buta"], sub2["penilaian"])
    print(
        f"\n{nm} (n={len(sub2)}): sama {(sub2['penilaian'] == sub2['claude_buta']).mean():.1%}, "
        f"kappa={kap:.3f}, skor Claude buta {sub2['skor_claude'].mean():.3f} -> sesi ini {sub2['skor'].mean():.3f}"
    )
    print(pd.crosstab(sub2["claude_buta"], sub2["penilaian"]))

# 3) 39 jangkar
B1_L = pd.read_csv("evaluasi_manusia/uji_model_besar/buta/lembar.csv", encoding="utf-8-sig")
B1_K = pd.read_csv("evaluasi_manusia/uji_model_besar/buta/kunci.csv", encoding="utf-8-sig")
B1_P = pd.read_csv("evaluasi_manusia/uji_model_besar/buta/penilaian.csv", encoding="utf-8-sig")
B1_D = B1_L.merge(B1_K, on="id").merge(B1_P, on="id")
J1 = B1_D[B1_D["sumber"].astype(str).str.contains("jangkar")].copy()
J1["skor_claude"] = J1["penilaian"].map(SK)
J_all = R[R["sumber"] == "kobart_unit"].merge(
    J1[["chapter", "kalimat", "penilaian", "skor_claude"]].rename(columns={"penilaian": "claude_buta"}),
    on=["chapter", "kalimat"],
).merge(
    G_lama[["chapter", "kalimat", "penilaian", "skor_lama"]].rename(columns={"penilaian": "claude_lama"}),
    on=["chapter", "kalimat"],
)
print(
    f"\n39 jangkar KoBART: lama {J_all['skor_lama'].mean():.3f} -> Claude buta {J_all['skor_claude'].mean():.3f} "
    f"-> sesi ini {J_all['skor'].mean():.3f} (sama vs Claude buta: {(J_all['penilaian'] == J_all['claude_buta']).mean():.1%}, "
    f"vs lama: {(J_all['penilaian'] == J_all['claude_lama']).mean():.1%})"
)

# Contoh ilustratif per metode untuk CATATAN.md
print("\n=== CONTOH KALIMAT PER METODE ===")
for mname in urutan_metode:
    print(f"\n--- {mname} ---")
    sub = R[R["metode"] == mname]
    for pval in ("Benar", "Sebagian salah", "Salah"):
        ex = sub[sub["penilaian"] == pval].head(2)
        for _, rr in ex.iterrows():
            print(f"[{rr['id']}|lolos={rr['lolos']}|{rr['penilaian']}|{rr['jenis']}] {rr['kalimat']} || {rr['catatan']}")
