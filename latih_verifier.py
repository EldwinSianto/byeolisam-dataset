"""
latih_verifier.py — melatih verifier.py dari kalimat yang sudah dinilai, melaporkan validasi silang per chapter, menyimpan verifier/verifier.json.

  python latih_verifier.py            # latih + validasi silang + simpan
Ambang tau = kuantil ke-0,40 dari skor out-of-fold (menahan ±60% kalimat KoBART beam).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

import cek_atribusi as C
from verifier import NAMA_FITUR, Verifier

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--buta", action="store_true", help="tambahkan evaluasi_manusia/uji_verifier/penilaian_buta.csv (12 chapter, 135 kalimat)")
ap.add_argument("--out", default="verifier/verifier.json")
ap.add_argument("--tau", type=float, default=None, help="kunci ambang tau secara manual (bila tidak: kuantil OOF)")
ap.add_argument("--oof_csv", default=None)
a = ap.parse_args()
KUANTIL = 0.40
st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device="cuda")
enc = lambda t: st.encode(list(t), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig")
tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
V = Verifier(tokoh.pembicara.tolist(), enc, df, path="verifier/_tidak_ada.json")

K = ["chapter", "kalimat", "penilaian"]
rd = lambda f: pd.read_csv(f"evaluasi_manusia/{f}", encoding="utf-8-sig")
A = rd("pilot_adegan/hasil_gabung.csv"); A = A[A.metode == "kobart_adegan_dasar"][K].assign(src="pilot_ganjil")
B = rd("pilot_adegan_validasi/hasil_gabung.csv"); B = B[B.metode == "kobart_adegan_dasar"][K].assign(src="pilot_genap")
T = rd("uji_unit/hasil_gabung.csv")[K].assign(src="uji_unit")
M = rd("uji_multi/hasil_gabung.csv"); M = M[M.metode.isin(["kobart_unit_multi", "kobart_unit_multi_nama"])][K].assign(src="uji_multi")
P = [A, B, T, M]
if a.buta:
    Q = rd("uji_verifier/penilaian_buta.csv")[K].assign(src="uji_verifier")
    P.append(Q)
X = pd.concat(P, ignore_index=True).drop_duplicates(["chapter", "kalimat"])
X = X[X.penilaian.isin(["Benar", "Sebagian salah", "Salah", "Tak bermakna"])].reset_index(drop=True)
F = np.array([V.fitur(r.chapter, r.kalimat) for r in X.itertuples()], float)
y = (X.penilaian == "Benar").values.astype(int)
g = X.chapter.values
oof = np.zeros(len(y))
for tr, te in GroupKFold(n_splits=6).split(F, y, g):
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
    m = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced").fit((F[tr] - mu) / sd, y[tr])
    oof[te] = m.predict_proba((F[te] - mu) / sd)[:, 1]
cek = ((F[:, NAMA_FITUR.index("n_mis")] == 0) & (F[:, NAMA_FITUR.index("rusak")] == 0)).astype(float)
print(f"n = {len(X)} kalimat; Benar {y.mean():.2f}")
print(f"validasi silang per chapter: AUC verifier {roc_auc_score(y, oof):.3f} (AP {average_precision_score(y, oof):.3f}) vs aturan cek v2 {roc_auc_score(y, cek):.3f}")
mu, sd = F.mean(0), F.std(0) + 1e-6
m = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced").fit((F - mu) / sd, y)
tau = a.tau if a.tau is not None else float(np.quantile(oof, KUANTIL))
if a.oof_csv:
    X.assign(oof=oof).to_csv(a.oof_csv, index=False, encoding="utf-8-sig")
Path("verifier").mkdir(exist_ok=True)
json.dump({"fitur": NAMA_FITUR, "mu": mu.tolist(), "sd": sd.tolist(), "koef": m.coef_[0].tolist(), "intersep": float(m.intercept_[0]),
           "tau": tau, "kuantil_tau": KUANTIL, "n_latih": int(len(X)), "auc_cv": float(roc_auc_score(y, oof))},
          open(a.out, "w", encoding="utf-8"), indent=1)
print("tau =", round(tau, 3), "->", a.out)
