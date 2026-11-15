"""
pemilih.py — pemilih balon penting (langkah 2): memprediksi balon mana yang memuat kejadian yang layak diringkas.

Label: acuan/balon_penting.csv dari penting.py (balon bukti peringkat 1, atau skor >= 3), hanya 77 chapter latih.
Fitur per balon (tanpa model generatif):
  - embedding KR-SBERT balon, dan rata-rata embedding +-2 balon di sekitarnya
  - kemiripan dengan pusat chapter dan pusat unit adegan, bobot kata khas chapter (TF-IDF per chapter)
  - posisi di chapter / di unit, ukuran unit, jenis balon, jenis pembicara, frekuensi pembicara, panjang, tanda baca
Model: regresi logistik (embedding direduksi PCA) dan gradient boosting; dipilih lewat validasi silang per chapter
(GroupKFold 5), bukan lewat set uji.

  python pemilih.py cv      -> skor validasi silang + prediksi out-of-fold (model/pemilih/oof.csv)
  python pemilih.py latih   -> latih pada 77 chapter -> model/pemilih/pemilih.joblib
Dipakai oleh ringkasan.py lewat fungsi Pemilih.skor(df_chapter).
"""
import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AKAR = Path(__file__).resolve().parent
JENIS = ["ucapan", "pikiran", "narasi", "tulisan"]
BUANG_SP = {"SFX", "Komik dalam komik"}
EMB = "snunlp/KR-SBERT-V40K-klueNLI-augSTS"
TOK = "EbanLee/kobart-summary-v3"


class Fitur:
    def __init__(self, d_semua):
        from huggingface_hub import hf_hub_download
        from sklearn.feature_extraction.text import TfidfVectorizer
        from transformers import PreTrainedTokenizerFast
        from padat import _morf
        self._morf = _morf
        self.tok = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(TOK, "tokenizer.json"))
        m = d_semua.teks.astype(str).map(_morf)
        chs = sorted(d_semua.chapter.unique())
        self.cv = TfidfVectorizer(analyzer=lambda x: x, sublinear_tf=True).fit(
            [sum(m[d_semua.chapter == c].tolist(), []) for c in chs])
        self.voc = {w: i for i, w in enumerate(self.cv.get_feature_names_out())}
        self._st = None

    def enc(self, t):
        if self._st is None:
            import torch
            from sentence_transformers import SentenceTransformer
            self._st = SentenceTransformer(EMB, device="cuda" if torch.cuda.is_available() else "cpu")
        return self._st.encode(list(t), batch_size=128, normalize_embeddings=True, show_progress_bar=False)

    def chapter(self, d):
        """d: baris dialog satu chapter. Hasil: (DataFrame balon dalam unit adegan, matriks embedding, fitur numerik)."""
        import adegan
        U = adegan.unit_chapter(d, self.tok)
        rows = []
        for j, u in enumerate(U):
            for k, r in enumerate(u.itertuples()):
                rows.append({"bubble_id": r.bubble_id, "unit": j, "pos_unit": k / max(1, len(u) - 1), "n_unit": len(u),
                             "tipe": r.tipe, "pembicara": str(r.pembicara), "teks": str(r.teks).replace("\n", " ")})
        B = pd.DataFrame(rows)
        n = len(B)
        E = self.enc(B.teks)
        # konteks +-2
        C = np.stack([E[max(0, i - 2):i + 3].mean(0) for i in range(n)])
        pusat = E.mean(0); pusat /= np.linalg.norm(pusat)
        pu = {j: (lambda v: v / np.linalg.norm(v))(E[B.unit.values == j].mean(0)) for j in B.unit.unique()}
        tf = self.cv.transform([sum(B.teks.map(self._morf).tolist(), [])]).toarray()[0]
        frek = B.pembicara.value_counts()
        num = pd.DataFrame({
            "pos_ch": np.arange(n) / max(1, n - 1), "pos_unit": B.pos_unit, "n_unit": np.log1p(B.n_unit),
            "unit_rel": B.unit / max(1, B.unit.max()), "n_unit_ch": np.log1p(len(U)),
            "sim_ch": E @ pusat, "sim_unit": [E[i] @ pu[B.unit[i]] for i in range(n)], "sim_konteks": (E * C).sum(1),
            "khas": [np.mean([tf[self.voc[w]] for w in self._morf(t) if w in self.voc] or [0]) for t in B.teks],
            "khas_maks": [max([tf[self.voc[w]] for w in self._morf(t) if w in self.voc] or [0]) for t in B.teks],
            "panjang": np.log1p(B.teks.str.count(r"[가-힣]")), "tanya": B.teks.str.contains(r"\?").astype(int),
            "seru": B.teks.str.contains("!").astype(int), "tawa": B.teks.str.contains("ㅋ|ㅎㅎ").astype(int),
            "sp_utama": (B.pembicara == "지수원").astype(int),
            "sp_nama": B.pembicara.str.fullmatch(r"[가-힣]{2,4}").astype(int),
            "sp_narasi": (B.pembicara == "Narration").astype(int),
            "sp_takdikenal": B.pembicara.str.match(r"Unknown|anon_|\?|nan").astype(int),
            "sp_frek": B.pembicara.map(frek).values / n,
            "ganti_sp": (B.pembicara != B.pembicara.shift()).astype(int),
            **{f"tipe_{t}": (B.tipe == t).astype(int) for t in JENIS},
        })
        return B, np.hstack([E, C]), num.values.astype(float)


def muat_data():
    os.chdir(AKAR)
    d = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan")
    d["teks"] = d.teks.astype(str).str.replace("\n", " ")
    return d


class Pemilih:
    """Model terlatih + pembuat fitur. skor(d_chapter) -> DataFrame balon (unit adegan) dengan kolom p."""

    def __init__(self, path=AKAR / "model/pemilih/pemilih.joblib", d_semua=None):
        import joblib
        self.m = joblib.load(path)
        self.F = Fitur(d_semua if d_semua is not None else muat_data())

    def skor(self, d):
        B, X, N = self.F.chapter(d)
        B["p"] = prediksi(self.m, X, N)
        return B


def buat_model(jenis):
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    return {"jenis": jenis, "pca": PCA(32, random_state=0), "sc": StandardScaler(),
            "clf": LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000) if jenis == "logreg"
            else HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                min_samples_leaf=40, class_weight="balanced", random_state=0)}


def _gabung(m, X, N, latih=False):
    Z = m["pca"].fit_transform(X) if latih else m["pca"].transform(X)
    A = np.hstack([Z, N])
    return m["sc"].fit_transform(A) if latih else m["sc"].transform(A)


def latih_model(m, X, N, y):
    m["clf"].fit(_gabung(m, X, N, True), y)
    return m


def prediksi(m, X, N):
    return m["clf"].predict_proba(_gabung(m, X, N))[:, 1]


def siapkan_semua():
    """Fitur + label 77 chapter latih (balon dalam unit adegan)."""
    d = muat_data()
    P = pd.read_csv("acuan/balon_penting.csv", encoding="utf-8-sig")
    pos = set(P[(P.peringkat == 1) | (P.skor >= 3)].bubble_id)
    chs = sorted(pd.read_csv("acuan/adegan_penting.csv", encoding="utf-8-sig").chapter.unique())
    F = Fitur(d)
    Bs, Xs, Ns = [], [], []
    for c in chs:
        B, X, N = F.chapter(d[d.chapter == c])
        B["chapter"] = c; B["y"] = B.bubble_id.isin(pos).astype(int)
        Bs.append(B); Xs.append(X); Ns.append(N)
    return pd.concat(Bs, ignore_index=True), np.vstack(Xs), np.vstack(Ns)


def nilai_pilihan(B, kol="p", rasio=0.06):
    """Per chapter ambil balon teratas sebanyak rasio x jumlah balon (min 4); recall & presisi terhadap label."""
    hasil = []
    for c, g in B.groupby("chapter"):
        k = max(4, round(rasio * len(g)))
        top = g.nlargest(k, kol)
        hasil.append({"chapter": c, "k": k, "recall": top.y.sum() / max(1, g.y.sum()), "presisi": top.y.mean()})
    return pd.DataFrame(hasil)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("aksi", choices=["cv", "latih"])
    ap.add_argument("--model", default="logreg", choices=["logreg", "gbm"])
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    B, X, N = siapkan_semua()
    y = B.y.values
    print(f"{B.chapter.nunique()} chapter, {len(B)} balon, positif {y.sum()} ({y.mean():.1%})")
    out = AKAR / "model/pemilih"; out.mkdir(parents=True, exist_ok=True)
    if a.aksi == "cv":
        for jenis in ("logreg", "gbm"):
            p = np.zeros(len(B))
            for tr, te in GroupKFold(5).split(X, y, B.chapter):
                m = latih_model(buat_model(jenis), X[tr], N[tr], y[tr])
                p[te] = prediksi(m, X[te], N[te])
            B[f"p_{jenis}"] = p
            print(f"\n{jenis}: AUC {roc_auc_score(y, p):.3f}")
            for r in (0.04, 0.06, 0.08):
                h = nilai_pilihan(B, f"p_{jenis}", r)
                print(f"  ambil {r:.0%} balon/chapter (rata-rata {h.k.mean():.1f}): recall {h.recall.mean():.2f}, presisi {h.presisi.mean():.2f}")
        # pembanding tanpa pelatihan
        for kol, nama in (("sim_ch", "kemiripan ke pusat chapter"), ("khas", "kata khas chapter")):
            B[kol] = N[:, ["pos_ch", "pos_unit", "n_unit", "unit_rel", "n_unit_ch", "sim_ch", "sim_unit", "sim_konteks",
                           "khas"].index(kol)]
            h = nilai_pilihan(B, kol, 0.06)
            print(f"pembanding {nama}: AUC {roc_auc_score(y, B[kol]):.3f}, recall {h.recall.mean():.2f}, presisi {h.presisi.mean():.2f}")
        B["acak"] = np.random.default_rng(0).random(len(B))
        h = nilai_pilihan(B, "acak", 0.06)
        print(f"pembanding acak: recall {h.recall.mean():.2f}, presisi {h.presisi.mean():.2f}")
        B.drop(columns=["teks"]).to_csv(out / "oof.csv", index=False, encoding="utf-8-sig")
    else:
        import joblib
        m = latih_model(buat_model(a.model), X, N, y)
        joblib.dump(m, out / "pemilih.joblib")
        print("tersimpan", out / "pemilih.joblib", a.model)
