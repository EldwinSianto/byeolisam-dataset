"""
verifier.py — EKSPERIMEN (2026-11-16): verifier terlatih untuk kalimat ringkasan abstraktif (pengganti/pelengkap aturan cek_atribusi.py).

Regresi logistik atas 13 fitur sederhana per kalimat (ketidakcocokan atribusi per klausa, selisih kemiripan balon pembicara-subjek
dengan balon terbaik, kemiripan isi dengan balon chapter, panjang, salinan dialog, dst.). Dilatih pada kalimat yang sudah dinilai
(evaluasi_manusia/: pilot_adegan, pilot_adegan_validasi, uji_unit, uji_multi) dengan target "kalimat Benar".
Validasi silang per chapter (6 lipatan): AUC 0,85 vs 0,66 untuk keputusan biner cek_atribusi v2 (lihat latih_verifier.py).
Model disimpan sebagai JSON kecil (verifier/verifier.json): rata-rata, simpangan baku, koefisien, intersep, ambang tau.
"""
import json
import re
from pathlib import Path

import numpy as np

import cek_atribusi as C

NAMA_FITUR = ["n_klausa", "max_delta", "mean_delta", "min_sim", "mean_sim", "n_mis", "n_ok", "sim_isi_chapter", "hangul", "rasio",
              "mutu", "salin", "rusak"]
TAK_BALON = ("ucapan", "pikiran", "narasi", "tulisan")


def mutu(s):
    p = 0.0
    if re.search(r"[가-힣][.?!]\S", s):
        p -= 0.5
    nama = re.findall(r"[가-힣]{3}(?=은|는|이|가|,|:|\()", s)
    if len(nama) != len(set(nama)) or len(nama) >= 4:
        p -= 0.5
    if re.match(r"^[가-힣 ]{2,6}(\(속마음\))?\s?:", s):
        p -= 0.3
    return p


class Verifier:
    def __init__(self, nama_tokoh, encode, df, path="verifier/verifier.json"):
        self.P = C.Penyaring(nama_tokoh, encode)
        self.encode, self.df = encode, df
        self._b = {}
        self.model = json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None

    def _balon(self, c):
        if c not in self._b:
            b = self.df[(self.df.chapter == c) & self.df.tipe.isin(TAK_BALON)]
            self._b[c] = (b.pembicara.astype(str).tolist(), self.encode(b.teks.astype(str).tolist()))
        return self._b[c]

    def fitur(self, c, s):
        sp, E = self._balon(c)
        whole = (E @ self.encode([s])[0]).max()
        kl = self.P.klausa(s)
        h = len(re.findall(r"[가-힣]", s))
        d, sb, mis, ok = [], [], 0, 0
        for nm, isi in kl:
            sim = E @ self.encode([isi])[0]
            o = np.argsort(-sim)
            best = sim[o[0]]
            idx = [j for j, x in enumerate(sp) if x == nm]
            ssub = sim[idx].max() if idx else 0.0
            d.append(best - ssub)
            sb.append(best)
            if sp[o[0]] not in C.TAK_CEK and best >= C.AMBANG:
                dekat = {sp[j] for j in o[:5] if sim[j] >= best - C.SELISIH}
                mis += nm not in dekat
                ok += nm in dekat
        return [len(kl), max(d) if d else 0, np.mean(d) if d else 0, min(sb) if sb else whole, np.mean(sb) if sb else whole, mis, ok,
                whole, h, h / max(1, len(s)), mutu(s), float(":" in s), float(self.P.rusak(s))]

    def skor(self, c, kalimat):
        """peluang tiap kalimat 'Benar' (0..1)."""
        F = np.array([self.fitur(c, s) for s in kalimat], float).reshape(len(kalimat), -1)
        z = ((F - np.array(self.model["mu"])) / np.array(self.model["sd"])) @ np.array(self.model["koef"]) + self.model["intersep"]
        return 1 / (1 + np.exp(-z))
