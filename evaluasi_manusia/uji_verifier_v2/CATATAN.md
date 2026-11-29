# Uji verifier v2 (502 kalimat, tau 0,60 dikunci) + 8 kandidat per adegan di 12 chapter baru (2026-11-16)

Chapter (acak, seed 20261116, dari 41 chapter ch145+ yang belum pernah dipakai latih/setel/uji/verifier): ch146 ch164 ch165 ch171
ch182 ch184 ch188 ch191 ch203 ch208 ch211 ch216. Kandidat = 1 beam + 7 sampel top-p 0,9 per unit adegan (`ringkas_ver.py --n_sampel 7`);
pilih skor verifier >= 0,60, maksimum 2 kalimat/adegan. 93 kalimat gabungan (cek v2 / ver beam / ver multi) dinilai BUTA oleh Claude
(id acak, tanpa tahu metode/skor), lalu kunci dibuka. Penilaian oleh LLM, bukan manusia: bias diri mungkin ada.

| Metode | Kalimat/ch | Skor fakta | Benar/ch | Salah/Tak bermakna |
|---|---|---|---|---|
| Aturan cek v2 (terpasang) | 4,4 | 0,651 | 2,08 | 17% |
| Verifier v2, beam saja (tau 0,60) | 1,9 | 0,826 | 1,33 | 4% |
| **Verifier v2 + 8 kandidat (tau 0,60)** | 4,6 | **0,764** | **2,92** | 11% |

Selisih multi - cek: Benar/ch +0,83 (bootstrap per chapter 95%: 0,17 s.d. 1,50); skor fakta +0,113 (0,001 s.d. 0,242).
Benar/ch lebih baik di 6 chapter, lebih buruk di 1, sama di 5 (Wilcoxon p = 0,06; skor fakta per chapter p = 0,08; n = 12).
AUC verifier pada kalimat segar: 0,75 (validasi silang: 0,82).

## Peringatan penting
Dari 35 kalimat Benar milik multi-kandidat, 14 (40%) adalah SALINAN dialog (satu ucapan dikutip apa adanya); pada aturan cek hanya 5 dari 25.
Tanpa salinan dialog: 1,75 vs 1,67 kalimat benar/ch, yakni praktis tidak ada kenaikan. Jadi kenaikan "benar" terutama berasal dari
verifier yang lebih menyukai kalimat berupa kutipan, bukan dari ringkasan abstraktif yang lebih baik. Penurunan kalimat salah (17% -> 11%)
tetap nyata, tapi dengan kualitas seperti ini ringkasan abstraktif KoBART tetap jauh dari tingkat "70% Claude".

Berkas: kandidat.csv (semua kandidat + skor), penilaian_buta.csv (id, kalimat, di_*, penilaian, jenis, skor_verifier, skor_fakta).
