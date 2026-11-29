"""analisis_buta.py — buka kunci penilaian fakta buta (26 chapter uji) dan bandingkan T5-large vs T5 base vs Metode 2 (KoBART per adegan + cek).
Skor fakta: Benar = 1, Sebagian salah = 0,5, Salah / Tak bermakna = 0. '+ cek' = hanya kalimat yang lolos cek atribusi v2 (cek_atribusi.Penyaring).
Metode 2 memakai penilaian lama (../uji_unit/hasil_gabung.csv); konsistensi penilai diperiksa lewat kalimat jangkar."""
import sys
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sentence_transformers import SentenceTransformer
import cek_atribusi as C

B = "evaluasi_manusia/uji_model_besar/buta/"
SK = {"Benar": 1.0, "Sebagian salah": 0.5, "Salah": 0.0, "Tak bermakna": 0.0}
L = pd.read_csv(B + "lembar.csv", encoding="utf-8-sig"); K = pd.read_csv(B + "kunci.csv", encoding="utf-8-sig")
P = pd.read_csv(B + "penilaian.csv", encoding="utf-8-sig")
D = L.merge(K, on="id").merge(P, on="id"); D["skor"] = D.penilaian.map(SK)
UJI = sorted(D.chapter.unique()); n = len(UJI)
G = pd.read_csv("evaluasi_manusia/uji_unit/hasil_gabung.csv", encoding="utf-8-sig"); G["skor"] = G.penilaian.map(SK)

st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device="cuda"); enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig"); tk = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig"); Pn = C.Penyaring(tk.pembicara.tolist(), enc)


def lolos(kal, c):
    """(lolos saring, kategori cek) per kalimat: terverifikasi / diberi peringatan / tak bisa dicek."""
    lol, al = Pn.saring(list(kal), df[df.chapter == c]); s = set(lol)
    return [(k in s, "tak bisa dicek" if not Pn.klausa(k) else ("terverifikasi" if a == "" else "diberi peringatan")) for k, a in zip(kal, al)]


KB = "KoBART per adegan (penilaian SESI LAMA, tidak sebanding)"
# baris per kalimat per metode (duplikat dihitung untuk setiap metode yang menghasilkannya)
rows = []
for src, nama in (("t5L_teks_806_s0", "T5-large"), ("t5_806_s0", "T5 base")):
    for c in UJI:
        kal = [l[2:].strip() for l in open(f"ringkasan/{src}/{c}.md", encoding="utf-8").read().splitlines() if l.startswith("- ")]
        dd = D[(D.chapter == c) & D.sumber.str.contains(src)].set_index("kalimat")
        for k, (lo, ck) in zip(kal, lolos(kal, c)):
            r = dd.loc[k]; rows.append(dict(metode=nama, chapter=c, kalimat=k, skor=r.skor, penilaian=r.penilaian, jenis=r.jenis, lolos=lo, cek=ck))
for c in UJI:
    g = G[G.chapter == c]
    for (k, s, p, j), (lo, ck) in zip(g[["kalimat", "skor", "penilaian", "jenis"]].values, lolos(g.kalimat.tolist(), c)):
        rows.append(dict(metode=KB, chapter=c, kalimat=k, skor=s, penilaian=p, jenis=j, lolos=lo, cek=ck))
R = pd.DataFrame(rows)
R.to_csv(B + "kalimat_dinilai.csv", index=False, encoding="utf-8-sig")


def ringkas(x):
    return pd.Series({"kalimat_per_ch": len(x) / n, "skor_fakta": x.skor.mean(), "benar_per_ch": (x.penilaian == "Benar").sum() / n,
                      "benar_bukan_salinan_per_ch": ((x.penilaian == "Benar") & (x.jenis != "Salinan dialog")).sum() / n,
                      "salah_pct": x.penilaian.isin(["Salah", "Tak bermakna"]).mean(), "tokoh_tertukar_pct": (x.jenis == "Tokoh tertukar").mean()})


T = pd.concat([R.groupby("metode").apply(ringkas).assign(saring="semua"),
               R[R.lolos].groupby("metode").apply(ringkas).assign(saring="+ cek")]).reset_index()
T.round(3).to_csv(B + "hasil_buta.csv", index=False, encoding="utf-8-sig")
print(T.round(3).to_string(index=False))
print("\nskor fakta menurut hasil cek (apakah cek memisahkan benar/salah?):")
print(R.groupby(["metode", "cek"]).agg(n=("skor", "size"), skor_fakta=("skor", "mean"),
      salah=("penilaian", lambda x: x.isin(["Salah", "Tak bermakna"]).mean())).round(3).to_string())

# konsistensi penilai: jangkar (kalimat KoBART lama yang dinilai ulang secara buta)
J = D[D.sumber.str.contains("jangkar")].copy(); J["id_lama"] = J.sumber.str.extract(r"jangkar:(\S+)")[0].str.rstrip(";")
J = J.merge(G[["id", "penilaian", "skor"]].rename(columns={"id": "id_lama", "penilaian": "lama", "skor": "skor_lama"}), on="id_lama")
print(f"\njangkar: {len(J)} kalimat; kategori sama {(J.penilaian == J.lama).mean():.0%}; skor baru {J.skor.mean():.3f} vs lama {J.skor_lama.mean():.3f}")
print(pd.crosstab(J.lama, J.penilaian))


def per_ch(x, f):
    return np.array([f(x[x.chapter == c]) for c in UJI])


rng = np.random.default_rng(0)
for sar, X in (("semua", R), ("+ cek", R[R.lolos])):
    for a, b in (("T5-large", "T5 base"),):  # KoBART dinilai di sesi lain -> tidak diuji berpasangan
        for nm, f in (("skor_fakta", lambda x: x.skor.mean() if len(x) else np.nan), ("benar_per_ch", lambda x: (x.penilaian == "Benar").sum())):
            A, Bb = per_ch(X[X.metode == a], f), per_ch(X[X.metode == b], f); m = ~np.isnan(A) & ~np.isnan(Bb); d = (A - Bb)[m]
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
            p = wilcoxon(A[m], Bb[m]).pvalue if (d != 0).any() else 1.0
            print(f"[{sar}] {a} - {b} {nm}: {d.mean():+.3f} (95% {np.percentile(bs, 2.5):+.3f} s.d. {np.percentile(bs, 97.5):+.3f}); "
                  f"lebih baik {int((d > 0).sum())}, lebih buruk {int((d < 0).sum())}, n={m.sum()}; Wilcoxon p={p:.3f}")
