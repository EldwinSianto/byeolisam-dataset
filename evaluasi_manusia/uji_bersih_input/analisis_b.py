"""analisis_b.py — buka kunci mini penilaian buta (6 chapter set setel) untuk membandingkan input asli vs bersih_gabung."""
import csv
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

import cek_atribusi as C

BASE = Path("evaluasi_manusia/uji_bersih_input")
B = BASE / "buta_b"
SK = {"Benar": 1.0, "Sebagian salah": 0.5, "Salah": 0.0, "Tak bermakna": 0.0}

L = pd.read_csv(B / "lembar.csv", encoding="utf-8-sig")
K = pd.read_csv(B / "kunci.csv", encoding="utf-8-sig")
P = pd.read_csv(B / "penilaian.csv", encoding="utf-8-sig")
assert len(L) == len(K) == len(P) == 217
assert set(L.id) == set(K.id) == set(P.id)

D = L.merge(K, on="id").merge(P, on="id")
D["jenis"] = D["jenis"].fillna("")
D["catatan"] = D["catatan"].fillna("")
D["skor"] = D["penilaian"].map(SK)
D["sumber_list"] = D["sumber"].astype(str).str.split(";")
CHS = sorted(D["chapter"].unique())
n = len(CHS)

dev = "cuda"
try:
    st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device=dev)
except Exception:
    st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device="cpu")
enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig")
tk = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
Pn = C.Penyaring(tk["pembicara"].tolist(), enc)


def lolos(kal, c):
    lol, al = Pn.saring(list(kal), df[df["chapter"] == c])
    s = set(lol)
    return [(k in s, "tak bisa dicek" if not Pn.klausa(k) else ("terverifikasi" if a == "" else "diberi peringatan")) for k, a in zip(kal, al)]


SRCS = [
    ("kobart_asli", "KoBART", "asli"),
    ("kobart_bersih_gabung", "KoBART", "bersih_gabung"),
    ("t5_large_asli", "T5-large", "asli"),
    ("t5_large_bersih_gabung", "T5-large", "bersih_gabung"),
]

rows = []
for src, mdl, mode in SRCS:
    for c in CHS:
        kal = [
            ln[2:].strip()
            for ln in (BASE / "keluaran" / src / f"{c}.md").read_text(encoding="utf-8").splitlines()
            if ln.startswith("- ")
        ]
        sub = D[(D["chapter"] == c) & D["sumber_list"].apply(lambda xs: src in xs)].set_index("kalimat")
        assert len(sub) == len(kal), (src, c, len(sub), len(kal))
        for no, (k, (lo, ck)) in enumerate(zip(kal, lolos(kal, c)), 1):
            r = sub.loc[k]
            rows.append(
                dict(
                    id=r["id"],
                    sumber=src,
                    model=mdl,
                    mode=mode,
                    chapter=c,
                    no=no,
                    kalimat=k,
                    skor=float(r["skor"]),
                    penilaian=r["penilaian"],
                    jenis=r["jenis"],
                    catatan=r["catatan"],
                    lolos=bool(lo),
                    cek=ck,
                )
            )

R = pd.DataFrame(rows)
R.to_csv(B / "kalimat_dinilai.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)


def ringkas(x):
    ch_sc = x.groupby("chapter")["skor"].mean()
    return pd.Series(
        {
            "n_kalimat": int(len(x)),
            "kalimat_per_ch": len(x) / n,
            "skor_fakta": x["skor"].mean(),
            "skor_fakta_ch": ch_sc.mean(),
            "benar_per_ch": (x["penilaian"] == "Benar").sum() / n,
            "benar_bukan_salinan_per_ch": ((x["penilaian"] == "Benar") & (x["jenis"] != "Salinan dialog")).sum() / n,
            "sebagian_pct": (x["penilaian"] == "Sebagian salah").mean(),
            "salah_pct": x["penilaian"].isin(["Salah", "Tak bermakna"]).mean(),
            "tokoh_tertukar_pct": (x["jenis"] == "Tokoh tertukar").mean(),
            "salinan_dialog_pct": (x["jenis"] == "Salinan dialog").mean(),
            "format_rusak_pct": (x["jenis"] == "Format rusak").mean(),
        }
    )


T = pd.concat(
    [
        R.groupby(["model", "mode"], sort=False).apply(ringkas).assign(saring="semua"),
        R[R["lolos"]].groupby(["model", "mode"], sort=False).apply(ringkas).assign(saring="+ cek"),
    ]
).reset_index()
T.round(4).to_csv(B / "hasil_buta_b.csv", index=False, encoding="utf-8-sig")

print("\n=== HASIL MINI PENILAIAN BUTA (6 CHAPTER SET SETEL) ===")
print(T.round(3).to_string(index=False))

print("\n=== PERBANDINGAN PER CHAPTER (bersih_gabung - asli, n=6) ===")
for mdl in ("KoBART", "T5-large"):
    for sar, X in (("semua", R), ("+ cek", R[R["lolos"]])):
        xa = X[(X["model"] == mdl) & (X["mode"] == "asli")]
        xb = X[(X["model"] == mdl) & (X["mode"] == "bersih_gabung")]
        for nm, fn in (
            ("skor_fakta", lambda x: x["skor"].mean() if len(x) else np.nan),
            ("benar_per_ch", lambda x: float((x["penilaian"] == "Benar").sum())),
            ("benar_non_salinan", lambda x: float(((x["penilaian"] == "Benar") & (x["jenis"] != "Salinan dialog")).sum())),
        ):
            va = np.array([fn(xa[xa["chapter"] == c]) for c in CHS])
            vb = np.array([fn(xb[xb["chapter"] == c]) for c in CHS])
            d = vb - va
            print(
                f"{mdl:8s} [{sar:5s}] {nm:17s}: asli={np.nanmean(va):.3f} -> bersih={np.nanmean(vb):.3f} "
                f"(selisih {np.nanmean(d):+.3f}, menang {int((d>0).sum())}/{len(d)}, kalah {int((d<0).sum())})"
            )

print("\n=== CONTOH KONKRET PASANGAN PER MODEL ===")
for mdl in ("KoBART", "T5-large"):
    print(f"\n--- {mdl} (ch001 & ch016) ---")
    for c in ("ch001", "ch016"):
        print(f"[{c}]")
        for mode in ("asli", "bersih_gabung"):
            sub = R[(R["model"] == mdl) & (R["mode"] == mode) & (R["chapter"] == c)]
            for _, r in sub.head(4).iterrows():
                print(f"  {mode:13s} | lolos={str(r['lolos']):5s} | {r['penilaian']:14s} | {r['jenis']:20s} | {r['kalimat']} :: {r['catatan']}")
