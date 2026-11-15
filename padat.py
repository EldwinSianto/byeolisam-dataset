"""
padat.py — input KoBART yang dipadatkan: satu chapter -> teks dialog <= max_tok token.

Dipakai oleh ringkasan.py (metode kobart_padat, kobart_ft) dan latih_kobart.py, supaya input saat melatih
dan saat meringkas persis sama.

Caranya: tiap baris isi (ucapan/pikiran/narasi/tulisan, bukan SFX) ditulis "Nama: teks". Bila totalnya lebih dari
max_tok token, baris dengan skor TextRank terendah (graf kemiripan TF-IDF morfem di dalam chapter itu sendiri) dibuang
satu per satu sampai muat; urutan baris yang tersisa tidak diubah.
"""
import re

import numpy as np
from kiwipiepy import Kiwi
from sklearn.feature_extraction.text import TfidfVectorizer

BUANG_SP = {"SFX", "Komik dalam komik"}
_KEEP = ("NNG", "NNP", "VV", "VA", "XR", "MAG", "SL")
_kiwi = Kiwi()


def _morf(t):
    return [x.form + ("다" if x.tag in ("VV", "VA") else "") for x in _kiwi.tokenize(t) if x.tag.startswith(_KEEP)]


def nama_kr(sp):
    return sp if re.fullmatch(r"[가-힣]{2,4}", str(sp)) else {"Narration": "내레이션"}.get(sp, "누군가")


def _textrank(S, d=0.85, it=60):
    W = np.clip(S, 0, None).copy(); np.fill_diagonal(W, 0)
    s = W.sum(1, keepdims=True); W = W / np.where(s == 0, 1, s)
    r = np.ones(len(W)) / len(W)
    for _ in range(it):
        r = (1 - d) / len(W) + d * W.T @ r
    return r


def baris_chapter(d):
    """d: baris dialog satu chapter (DataFrame urut baca) -> daftar string "Nama: teks"."""
    d = d[d.tipe.isin(["ucapan", "pikiran", "narasi", "tulisan"]) & ~d.pembicara.isin(BUANG_SP)]
    return [f"{nama_kr(r.pembicara)}: {str(r.teks).replace(chr(10), ' ')}" for r in d.itertuples()]


def padatkan(baris, tok, max_tok=1000, buang=None):
    """baris: daftar "Nama: teks"; tok: tokenizer KoBART; buang: set indeks yang sengaja dibuang (augmentasi)."""
    idx = [i for i in range(len(baris)) if not buang or i not in buang]
    L = {i: len(tok.tokenize(baris[i])) + 1 for i in idx}
    if sum(L.values()) <= max_tok:
        return "\n".join(baris[i] for i in idx)
    mf = [_morf(baris[i].split(": ", 1)[-1]) for i in idx]
    try:
        X = TfidfVectorizer(analyzer=lambda x: x, sublinear_tf=True).fit_transform(mf).toarray()
    except ValueError:  # semua baris tanpa morfem
        X = np.ones((len(idx), 1))
    n = np.linalg.norm(X, axis=1, keepdims=True); X = X / np.where(n == 0, 1, n)
    skor = _textrank(X @ X.T) + np.array([0.0 if m else -1.0 for m in mf])  # baris tanpa morfem dibuang dulu
    total, simpan = sum(L.values()), set(idx)
    for j in np.argsort(skor):
        if total <= max_tok:
            break
        simpan.discard(idx[j]); total -= L[idx[j]]
    return "\n".join(baris[i] for i in idx if i in simpan)
