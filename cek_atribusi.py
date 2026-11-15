"""
cek_atribusi.py — penyaring kalimat ringkasan abstraktif: buang potongan rusak dan kalimat yang pelakunya tertukar.

Dipakai ringkasan.py (metode kobart_unit_cek). v1 = versi beku yang divalidasi
(evaluasi_manusia/pilot_adegan/cek_atribusi_beku.py; validasi buta di 8 chapter arc 1: kalimat benar yang ikut
ditolak 2/60, kalimat tokoh tertukar yang tertangkap 50/92). v2 (sekarang, Penyaring.halus = True) menambah pemecahan
anak kalimat di sambungan (lihat SAMBUNG); set uji 26 chapter: skor fakta 0,728 -> 0,748, kalimat benar per chapter
tetap 2,73, salah per chapter 0,54 -> 0,46 (evaluasi_manusia/uji_unit/cek_atribusi_v2.csv).

1. rusak    : < 8 huruf Hangul, atau huruf Hangul < 50% isi kalimat, atau kalimat kembar dalam chapter yang sama.
2. atribusi : kalimat dipecah per anak kalimat (koma, titik, '-자'); subjek PERTAMA tiap anak kalimat yang berupa
              nama tokoh ("A는/은/이/가/도 ", "A:") diambil; isi sesudahnya dicocokkan (embedding, cosinus) ke semua
              balon chapter. Kalau balon paling mirip berpembicara narasi/tak dikenal -> tidak bisa dicek (lolos).
              Kalau kemiripan >= AMBANG dan nama subjek bukan pembicara salah satu balon yang hampir sama miripnya
              (top-5, selisih <= 0,05 dari terbaik) -> ditolak.
"""
import re

import numpy as np
import pandas as pd

AMBANG, SELISIH = 0.5, 0.05
ALIAS = {"지수": "지수원", "얼빵이": "지수원", "설효": "설효림", "오노": "오인호", "빡미": "박미진", "섭섭이": "김인섭",
         "레골라스": "송세나", "하랑이": "김하랑", "하랑": "김하랑", "진우": "최진우"}
TAK_CEK = {"Narration", "Unknown", "?", "nan", "SFX"}
BATAS = re.compile(r"(?<=[,.?!])\s+|(?<=자)\s+")
# v2 (2026-11-16): anak kalimat juga dipecah di sambungan "~며 / ~면서 / ~고 했고 / ~는데 / ~하자 / ~묻자"; bagian
# tanpa nama mewarisi subjek bagian sebelumnya. Menangkap "X는 [ucapan X]하며 [ucapan Y]고 했다". Disetel di 292
# kalimat bernilai dari chapter non-uji (arc 1 pilot + uji arc 2-6): tertukar ditolak 18 -> 27, benar ditolak 7 -> 7.
SAMBUNG = re.compile(r"(?<=며)\s+|(?<=면서)\s+|(?<=고 했고)\s+|(?<=고 물었고)\s+|(?<=고 답했고)\s+|(?<=는데)\s+|(?<=하자)\s+|(?<=묻자)\s+")


class Penyaring:
    def __init__(self, nama_tokoh, encode):
        """nama_tokoh: daftar nama pembicara (Hangul); encode(list[str]) -> embedding ternormalisasi (np.ndarray)."""
        nama = sorted({n for n in nama_tokoh if re.fullmatch(r"[가-힣]{2,4}", str(n))}, key=len, reverse=True)
        self.kunci = {**{n: n for n in nama}, **ALIAS}
        self.pola = re.compile("(" + "|".join(sorted(map(re.escape, self.kunci), key=len, reverse=True))
                               + r")(?:\(속마음\))?(?:(?:은|는|이|가|도)(?=\s)|:)")
        self.encode = encode

    halus = True  # False = aturan v1 (versi beku pilot_adegan/cek_atribusi_beku.py)

    def klausa(self, s):
        out = []
        for seg in BATAS.split(s.replace("(속마음)", "")):
            nm = None
            for bg in (SAMBUNG.split(seg) if self.halus else [seg]):
                mm = self.pola.search(bg)
                if mm:
                    nm, isi = self.kunci[mm.group(1)], bg[mm.end():]
                elif nm is not None:
                    isi = bg
                else:
                    continue
                isi = isi.strip(" ,.")
                if len(isi) >= 4:
                    out.append((nm, isi))
        return out

    @staticmethod
    def rusak(s):
        h = len(re.findall(r"[가-힣]", s))
        return h < 8 or h / max(1, len(re.sub(r"\s", "", s))) < 0.5

    def saring(self, kalimat, balon):
        """kalimat: list[str]; balon: DataFrame baris dialog chapter (kolom pembicara, teks).
        Hasil: (yang lolos, list alasan per kalimat: '' = lolos)."""
        b = balon[balon.tipe.isin(["ucapan", "pikiran", "narasi", "tulisan"])]
        sp = b.pembicara.astype(str).tolist()
        E = self.encode(b.teks.astype(str).tolist()) if len(b) else None
        alasan, dilihat = [], set()
        for s in kalimat:
            if self.rusak(s):
                alasan.append("rusak"); continue
            if s in dilihat:
                alasan.append("kembar"); continue
            dilihat.add(s)
            tolak = ""
            for nm, isi in self.klausa(s) if E is not None else []:
                sim = E @ self.encode([isi])[0]
                o = np.argsort(-sim)
                if sp[o[0]] in TAK_CEK or sim[o[0]] < AMBANG:
                    continue
                dekat = {sp[j] for j in o[:5] if sim[j] >= sim[o[0]] - SELISIH}
                if nm not in dekat:
                    tolak = f"atribusi: {nm} -> {sp[o[0]]} ({sim[o[0]]:.2f})"; break
            alasan.append(tolak)
        return [s for s, a in zip(kalimat, alasan) if not a], alasan
