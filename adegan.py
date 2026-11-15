"""
adegan.py — memecah satu chapter menjadi unit adegan untuk ringkasan per adegan (percobaan fine-tune per adegan).

Dipakai bersama oleh penulisan acuan per adegan, latih_adegan.py, dan peringkasan, supaya unitnya selalu sama.

Aturan (deterministik):
  1. Batas adegan sama dengan ringkasan.py: jeda vertikal >= 2,5% tinggi chapter, atau narasi pendek berisi
     keterangan waktu/tempat ("토요일", "준현의 집.").
  2. Unit dengan < 6 balon digabung ke unit sebelumnya (unit pertama: ke unit sesudahnya).
  3. Unit > 700 token KoBART dipotong di jeda vertikal terbesar dekat tengahnya, berulang sampai muat.
Baris input: "Nama: teks"; pikiran ditandai "Nama(속마음):", tulisan "Nama(글):", narasi "내레이션:".
"""
import re

import numpy as np
import pandas as pd

from padat import BUANG_SP, nama_kr

POLA_WAKTU = re.compile(r"요일|날|시각|시점|아침|점심|저녁|밤|새벽|방과|다음|\d+년|\d+월|\d+일|집|학교|교실|건물|공원|병원|가게|^\(.*\)$")
JEDA, MIN_BALON, MAKS_TOK = 2.5, 6, 700


def baris(r):
    nm = nama_kr(r.pembicara)
    if nm != "내레이션":
        nm += {"pikiran": "(속마음)", "tulisan": "(글)"}.get(r.tipe, "")
    return f"{nm}: {str(r.teks).replace(chr(10), ' ')}"


def _panjang(d, tok):
    return sum(len(tok.tokenize(baris(r))) + 1 for r in d.itertuples())


def _potong(d, tok):
    if len(d) < 2 * MIN_BALON or _panjang(d, tok) <= MAKS_TOK:
        return [d]
    g = d.posisi_persen.diff().fillna(0).values
    tengah = len(d) / 2
    # jeda terbesar, diutamakan yang dekat tengah; kedua sisi minimal MIN_BALON balon
    skor = [g[i] - 0.01 * abs(i - tengah) if MIN_BALON <= i <= len(d) - MIN_BALON else -1e9 for i in range(len(d))]
    i = int(np.argmax(skor))
    return _potong(d.iloc[:i], tok) + _potong(d.iloc[i:], tok)


def unit_chapter(d, tok):
    """d: baris dialog satu chapter (urut baca). Hasil: daftar DataFrame, satu per unit adegan."""
    d = d[d.tipe.isin(["ucapan", "pikiran", "narasi", "tulisan"]) & ~d.pembicara.isin(BUANG_SP)].reset_index(drop=True)
    if d.empty:
        return []
    g = d.posisi_persen.diff().fillna(99).values
    cap = (d.pembicara.eq("Narration") & d.teks.astype(str).str.len().le(20)
           & d.teks.astype(str).str.contains(POLA_WAKTU)).values
    b = (g >= JEDA) | cap
    for i in range(1, len(b)):  # keterangan berturut-turut = satu batas
        if cap[i] and cap[i - 1] and g[i] < JEDA:
            b[i] = False
    sid = np.cumsum(b) - 1
    grup = [d[sid == k] for k in np.unique(sid)]
    gab = []
    for x in grup:
        if gab and len(x) < MIN_BALON:
            gab[-1] = pd.concat([gab[-1], x])
        elif gab and len(gab[-1]) < MIN_BALON:
            gab[-1] = pd.concat([gab[-1], x])
        else:
            gab.append(x)
    hasil = []
    for x in gab:
        hasil += _potong(x, tok)
    return hasil


def teks_unit(u):
    return "\n".join(baris(r) for r in u.itertuples())
