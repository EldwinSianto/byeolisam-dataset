# Uji kurva data: apakah menambah ringkasan latih memperbaiki T5? (2026-11-16)
T5 `dudcjs2779/dialogue-summarization-T5`, mode nama, dilatih dengan 35 / 69 / 138 unit adegan (dari acuan/adegan_latih.csv), 2 seed tiap ukuran,
epoch terbaik menurut loss validasi (8 epoch maks). Evaluasi di ch001-ch016 (set setel) memakai cek atribusi v2 sebagai indikator
(BUKAN penilaian fakta). Baris n_unit=0 = KoBART per adegan tanpa fine-tune (kobart_unit).
Hasil: loss validasi turun (1,60 -> 1,55 -> 1,48) tetapi proporsi kalimat lolos cek (dari yang bisa dicek) datar (0,59 / 0,59 / 0,60), di bawah
KoBART 0,73; selisih antar-seed (±0,04) lebih besar daripada tren. Cakupan hanya 4x lipat data dan 2 seed; tidak menutup kemungkinan
efek di skala jauh lebih besar (ratusan-ribuan unit).

## Tambahan: 443 unit latih (seluruh acuan 468 unit; 3 seed) — 2026-11-16
| n_unit | loss val | kalimat/ch | lolos cek dari yang dicek | sim_kal |
|---|---|---|---|---|
| 138 (2 seed) | 1,47-1,49 | 7,6-8,3 | 0,57 / 0,63 | 0,097-0,101 |
| 443 seed 0 / 1 / 2 | 1,429 / 1,436 / 1,429 | 8,4 / 8,4 / 8,3 | 0,625 / 0,681 / 0,613 (rata-rata 0,640) | 0,097 / 0,105 / 0,100 |
| KoBART tanpa fine-tune | - | 7,9 | 0,734 | 0,091 |
Loss validasi terus turun, indikator cek naik tipis (0,60 -> 0,64) tetapi masih di bawah KoBART tanpa fine-tune (0,73); sim_kal tidak berubah
(0,10). Selisih antar-seed (±0,03) sebanding dengan kenaikannya. Lanjutan: 806 unit (kurva806.py, hasil di hasil806.csv, juga di 26 chapter uji).

## 806 unit (781 latih / 25 val) dan LoRA (2026-11-16)
Fine-tune penuh vs LoRA (peft, target semua lapisan linear, alpha = 2r, dropout 0,05, lr 1e-3; fine-tune penuh lr 1e-4), 8 epoch, 3 seed,
epoch terbaik menurut loss val. Indikator cek = cek atribusi v2 (BUKAN fakta). BERTScore = F1 mBERT lapisan 9 vs acuan chapter (bertscore.py).
| Konfigurasi | Parameter dilatih | loss val | Akurasi token latih / val (seed 0) | Lolos cek ch001-016 | Lolos cek 26 uji | BERTScore F1 uji | BERTScore kal uji |
|---|---|---|---|---|---|---|---|
| Fine-tune penuh | 275,6 juta (100%) | 1,383 ± 0,020 | 79,0% / 68,8% | 0,626 ± 0,010 | 0,642 ± 0,009 | 0,733 | 0,047 |
| LoRA r=8 | 3,39 juta (1,2%) | 1,400 ± 0,008 | 76,4% / 68,7% | 0,585 ± 0,037 | 0,620 ± 0,027 | 0,728 | 0,046 |
| LoRA r=16 | 6,78 juta (2,4%) | 1,420 ± 0,006 | 78,7% / 68,5% | 0,615 ± 0,052 | 0,619 ± 0,023 | 0,731 | 0,045 |
| KoBART tanpa fine-tune | 0 | - | - | 0,734 | 0,625 | 0,690 | 0,027 |
LoRA r=8 mempersempit jarak latih-val (10,2 -> 7,7 poin akurasi token), tetapi akurasi val, loss val, indikator cek, dan BERTScore TIDAK lebih
baik daripada fine-tune penuh; semua selisih di dalam variasi antar-seed. Kesimpulan: overfitting sudah dikendalikan early stopping (epoch 2-3);
membatasi parameter tidak menaikkan kualitas. Hibrid pemilih -> peringkas: ../uji_hibrid/hasil.csv.
