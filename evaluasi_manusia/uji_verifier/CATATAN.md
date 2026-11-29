# Uji verifier terlatih + multi-kandidat di 12 chapter baru (2026-11-16)

Chapter: ch145 ch156 ch158 ch169 ch172 ch176 ch177 ch181 ch189 ch196 ch204 ch207 (acak dari ch145-217, tidak dipakai melatih verifier,
bukan set uji 26 chapter). `verifier.json` dilatih dari 367 kalimat bernilai (pilot_adegan, pilot_adegan_validasi, uji_unit, uji_multi)
dengan `latih_verifier.py`; `ringkas_ver.py` membangkitkan kandidat dan memilih. 135 kalimat gabungan dari tiga metode dinilai BUTA
(urutan diacak per chapter, tanpa label metode) oleh Claude (bukan manusia) -> `penilaian_buta.csv` (kolom di_cek / di_ver / di_ver_multi
= keanggotaan; skor_verifier; skor_fakta). `kandidat.csv` = seluruh kandidat + skor.

| Metode (tau = 0,354) | kalimat/ch | skor fakta | benar/ch | salah % | tertukar % |
|---|---|---|---|---|---|
| kobart_unit_cek (aturan v2) | 5,6 | 0,672 | 2,58 | 11,9 | 20,9 |
| kobart_unit_ver (beam + verifier) | 4,8 | 0,693 | 2,42 | 12,3 | 21,1 |
| kobart_unit_ver_multi (4 kandidat/unit + verifier) | 8,5 | 0,627 | 3,75 | 18,6 | 15,7 |

benar/ch ver_multi vs cek: lebih baik 8, lebih buruk 0, sama 4 chapter (Wilcoxon p = 0,008); skor fakta per chapter tidak berbeda (p = 0,91).
AUC verifier pada kalimat baru (Benar): 0,75 (validasi silang 0,85). Menaikkan ambang pada ver_multi (analisis post-hoc di data yang sama,
jadi optimis): p >= 0,55 -> 6,7 kalimat/ch, skor fakta 0,700, 3,50 benar/ch; p >= 0,65 -> 6,0/ch, 0,701, 3,25/ch; p >= 0,75 -> 4,1/ch, 0,796, 2,67/ch.
Catatan: skor fakta aturan cek di chapter ini (0,672) lebih rendah daripada di 26 chapter uji (0,748): chapter musim 2 lebih sulit / variansi besar.

## Verifier v2 dan ambang yang dikunci (2026-11-16)

`verifier/verifier_v1.json` = verifier di atas (367 kalimat, tau 0,354). `verifier/verifier.json` = **v2**, dilatih ulang dari 502 kalimat
(367 + 135 penilaian buta ini; `python latih_verifier.py --buta --tau 0.60`). Validasi silang per chapter (6 lipatan): AUC 0,818
(aturan cek v2: 0,618). Ambang **tau = 0,60 dikunci** sebelum uji berikutnya, dipilih dari skor out-of-fold pada 135 kalimat kumpulan
multi-kandidat (`oof_v2.csv`; bukan dari skor v1): menahan 55% kalimat, skor fakta 0,764, 45 dari 56 kalimat Benar tetap lolos.
Perbandingan: tau 0,40 -> fakta 0,66 (84% lolos); tau 0,70 -> 0,87 (36% lolos, 37 Benar). Catatan: 135 kalimat itu sudah disaring
oleh v1 (tau 0,354), jadi angka ini sedikit optimis untuk kumpulan kandidat mentah.
Belum diuji pada chapter baru: uji berikutnya harus memakai chapter yang bukan 12 di atas dan bukan set uji 26 chapter.
