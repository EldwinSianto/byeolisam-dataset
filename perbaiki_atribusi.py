"""
perbaiki_atribusi.py — EKSPERIMEN (2026-11-16): memperbaiki, bukan hanya membuang, kalimat yang pelakunya tertukar.

cek_atribusi.py (v2, beku) menolak kalimat bila nama subjek bukan pembicara balon yang isinya paling mirip. Di sini, untuk kalimat
yang ditolak, subjek yang keliru diganti dengan pembicara balon yang paling mirip (bila ia tokoh bernama, bukan anon/narasi), dan
partikel subjek (은/는, 이/가) disesuaikan dengan nama baru. Aturan dipasang di subkelas supaya cek_atribusi.py tetap beku.

  Perbaiki(...).proses(kalimat, balon) -> daftar (kalimat_hasil, status, detail)
    status: "lolos"   kalimat tidak bermasalah;  "diperbaiki"  subjek diganti;  "dibuang"  rusak/kembar/tak bisa diperbaiki.
Aturan perbaikan (parameter): hanya SATU klausa yang tak cocok, kemiripan >= min_sim, pembicara terbaik adalah tokoh bernama.
"""
import re

import numpy as np

import cek_atribusi as C

SUBJ = ("은", "는", "이", "가")


def _batchim(ch):
    o = ord(ch) - 0xAC00
    return 0 <= o < 11172 and o % 28 != 0


def _partikel(nama, p):
    ada = _batchim(nama[-1])
    return {"은": "은" if ada else "는", "는": "은" if ada else "는", "이": "이" if ada else "가", "가": "이" if ada else "가"}[p]


class Perbaiki(C.Penyaring):
    def __init__(self, nama_tokoh, encode, min_sim=0.7, satu_klausa=True):
        super().__init__(nama_tokoh, encode)
        self.nama_ok = {n for n in self.kunci.values()}
        self.min_sim, self.satu_klausa = min_sim, satu_klausa

    def klausa_p(self, s):
        """seperti klausa(), tetapi juga mengembalikan bentuk tertulis nama (alias) dan posisinya di kalimat bersih."""
        out = []
        bersih = s.replace("(속마음)", "")
        for seg in C.BATAS.split(bersih):
            nm = surf = None
            for bg in (C.SAMBUNG.split(seg) if self.halus else [seg]):
                mm = self.pola.search(bg)
                if mm:
                    nm, surf, isi = self.kunci[mm.group(1)], mm.group(1), bg[mm.end():]
                elif nm is not None:
                    isi, surf = bg, None
                else:
                    continue
                isi = isi.strip(" ,.")
                if len(isi) >= 4:
                    out.append((nm, surf, isi))
        return bersih, out

    def proses(self, kalimat, balon):
        b = balon[balon.tipe.isin(["ucapan", "pikiran", "narasi", "tulisan"])]
        sp = b.pembicara.astype(str).tolist()
        E = self.encode(b.teks.astype(str).tolist()) if len(b) else None
        hasil, dilihat = [], set()
        for s in kalimat:
            if self.rusak(s):
                hasil.append((s, "dibuang", "rusak")); continue
            if s in dilihat:
                hasil.append((s, "dibuang", "kembar")); continue
            dilihat.add(s)
            bersih, kl = self.klausa_p(s)
            salah = []
            for nm, surf, isi in kl if E is not None else []:
                sim = E @ self.encode([isi])[0]
                o = np.argsort(-sim)
                if sp[o[0]] in C.TAK_CEK or sim[o[0]] < C.AMBANG:
                    continue
                dekat = {sp[j] for j in o[:5] if sim[j] >= sim[o[0]] - C.SELISIH}
                if nm not in dekat:
                    salah.append((nm, surf, sp[o[0]], float(sim[o[0]])))
            if not salah:
                hasil.append((s, "lolos", "")); continue
            nm, surf, best, sim = salah[0]
            if (self.satu_klausa and len(salah) > 1) or surf is None or sim < self.min_sim or best not in self.nama_ok \
                    or not re.fullmatch(r"[가-힣]{2,4}", best):
                hasil.append((s, "dibuang", f"atribusi: {nm} -> {best} ({sim:.2f})")); continue
            baru = re.sub(re.escape(surf) + r"(?:\(속마음\))?(은|는|이|가)(?=\s)",
                          lambda m: best + _partikel(best, m.group(1)), bersih, count=1) if surf else bersih
            if baru == bersih:  # bentuk "Nama:" atau tanpa partikel subjek
                baru = bersih.replace(surf, best, 1)
            hasil.append((baru, "diperbaiki", f"{nm} -> {best} ({sim:.2f})"))
        return hasil
