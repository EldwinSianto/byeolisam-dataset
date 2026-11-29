# Uji model peringkas lebih besar: T5-large (820 juta parameter) vs T5 base (275 juta) — 2026-11-16

Skrip: `besar.py` (memanggil `latih_t5.py`). Hasil per baris: `hasil.csv`; log latih: `latih_t5L_teks_s{0,1,2}.log`.
Indikator cek = cek atribusi v2 (nama pelaku cocok dengan pembicara di dialog; BUKAN penilaian fakta). BERTScore: `../uji_kurva_data/bertscore.csv`.

## 1. Pemilihan model large (tanpa fine-tune; dipilih di set setel ch001-016, bukan di chapter uji)
| Model | Kalimat/ch (uji) | Lolos dari yang dicek setel / uji | Catatan |
|---|---|---|---|
| T5 base `dudcjs2779/dialogue-summarization-T5` | 12,8 | 0,671 / 0,612 | |
| `lcw99/t5-large-korean-text-summary` | 7,2 | **0,737** / 0,825 | abstraktif, tetapi sering "양 씨/김 씨" (tak bisa dicek) |
| `traintogpb/pko-t5-large-kor-for-colloquial-summarization-finetuned` | 26,4 | 0,596 / 0,632 | menyalin baris dialog apa adanya, bukan meringkas |
Dipilih `lcw99` (indikator setel tertinggi). Kedua model large = keluarga pko-t5-large (tokenizer sama dengan T5 base: pad 0, eos 1).

## 2. Fine-tune 806 unit (781 latih / 25 val, val ch042 ch114 ch163 ch206), 3 seed
Sama dengan T5 base (mode nama, lr 1e-4, batch 4, augmentasi 10%, epoch terbaik menurut loss val), kecuali demi memori GPU 16 GB:
Adafactor (bukan AdamW), micro-batch 1 + akumulasi gradien ke 4, autocast bf16 saat latih, gradient checkpointing, berhenti dini 2 epoch.
Inferensi fp32, beam 4 (sama dengan T5 base). Waktu latih ~20 menit/seed (T5 base ~6 menit); epoch terbaik 2 di semua seed.

| Ukuran | T5 base 806 (3 seed) | T5-large 806 (3 seed) |
|---|---|---|
| Loss val | 1,383 ± 0,020 | **1,330 ± 0,020** |
| Akurasi token latih / val (seed 0, teacher forcing) | 79,0% / 68,8% | 82,6% / **71,1%** |
| Lolos dari yang dicek, ch001-016 | 0,626 ± 0,010 | **0,663 ± 0,023** |
| Lolos dari yang dicek, 26 uji | 0,642 ± 0,009 (0,634-0,651) | **0,693 ± 0,017** (0,675-0,709) |
| Terverifikasi/ch, 26 uji | 4,86 ± 0,45 | 5,21 ± 0,38 |
| sim_kal, 26 uji | 0,152 | 0,154 |
| BERTScore F1, 26 uji | 0,733 | 0,733 |

Per chapter (26 uji, 3 seed digabung): lolos dari yang dicek +0,053 (bootstrap 95%: +0,009 s.d. +0,100), large lebih baik di 17 chapter,
lebih buruk di 9 (Wilcoxon p = 0,053). Terverifikasi/ch +0,35 (bootstrap 95%: -0,12 s.d. +0,81; p = 0,13).

## Kesimpulan bagian 2 (DIREVISI setelah penilaian fakta, lihat bagian 3)
Model lebih besar menaikkan indikator cek di luar variasi antar-seed (semua seed large di atas semua seed base), tetapi penilaian fakta buta
(bagian 3) TIDAK menunjukkan kenaikan kebenaran fakta yang bermakna. Indikator cek ternyata lemah sebagai pengganti fakta untuk T5 hasil
fine-tune (bagian 3, tabel cek).

## 3. Penilaian fakta buta, 26 chapter uji (2026-11-16)
Lembar `buta/lembar.csv`: 496 kalimat diacak per chapter tanpa label metode (221 T5-large s0, 237 T5 base s0, 39 jangkar = kalimat KoBART per
adegan yang sudah dinilai di sesi lama `../uji_unit/`), kunci di `buta/kunci.csv`, penilaian di `buta/penilaian.csv` (dinilai Claude, BUKAN
manusia; dialog chapter dibaca utuh). Analisis: `analisis_buta.py` -> `buta/hasil_buta.csv`, `buta/kalimat_dinilai.csv`.

| Metode (sesi penilaian sama) | Kalimat/ch | Skor fakta | Benar/ch | Salah+tak bermakna | + cek: skor fakta | + cek: Benar/ch |
|---|---|---|---|---|---|---|
| T5-large 806 (seed 0) | 8,5 | 0,455 | 2,00 | 33% | 0,472 | 1,46 |
| T5 base 806 (seed 0) | 9,1 | 0,409 | 1,69 | 37% | 0,472 | 1,58 |
| KoBART per adegan, jangkar (n=39 / 25 lolos cek) | - | 0,436 | - | - | 0,580 | - |

T5-large - T5 base per chapter: skor fakta +0,038 (bootstrap 95%: -0,027 s.d. +0,105; Wilcoxon p = 0,24); Benar/ch +0,31 (p = 0,45);
setelah cek: -0,018 (p = 0,84). Kenaikan indikator cek (sec. 2) TIDAK terlihat sebagai kenaikan kebenaran fakta yang bermakna.

### Pergeseran penilai (penting)
Jangkar yang sama dinilai lebih ketat di sesi ini: skor 0,667 (sesi lama) -> 0,436 (sesi ini); kategori sama hanya 56% (lihat crosstab di
keluaran analisis_buta.py: banyak 'Sebagian salah' lama menjadi 'Salah', 'Benar' menjadi 'Sebagian salah'). Akibatnya skor fakta ANTAR sesi
tidak dapat dibandingkan langsung: Metode 2 = 0,748 (sesi lama) tidak boleh dibandingkan dengan 0,47 di atas. Jangkar juga sampel yang lebih mudah
daripada rata-rata (skor lama jangkar 0,667 / 0,82 lolos cek vs seluruh KoBART 0,615 / 0,748). Jika seluruh kalimat KoBART digeser sebesar
pergeseran jangkar, perkiraannya ~0,38-0,40 tanpa cek dan ~0,51-0,53 dengan cek. Jadi di bawah penilai yang sama, urutan KoBART + cek (Metode 2)
vs T5 + cek (0,47) BELUM TERTENTUKAN, dan KoBART tanpa cek bisa saja di bawah T5-large (0,455). Perlu penilaian ulang semua kalimat Metode 2
di satu sesi buta bersama T5 untuk menentukan pemenang.
Kesimpulan yang sah hanya perbandingan di dalam satu sesi buta; angka mutlak skor fakta bergantung pada sesi penilai LLM.

### Apakah cek atribusi memisahkan kalimat benar dari salah?
| Metode | Terverifikasi: skor / salah | Diberi peringatan: skor / salah | Tak bisa dicek: skor |
|---|---|---|---|
| T5-large | 0,482 / 29% (n=141) | 0,411 / 40% (n=62) | 0,389 (n=18) |
| T5 base | 0,464 / 34% (n=137) | 0,285 / 47% (n=79) | 0,524 (n=21) |
| KoBART per adegan (sesi lama) | 0,763 / 8% (n=95) | 0,342 / 40% (n=57) | 0,661 (n=31) |
Pada KoBART cek memisahkan dengan jelas; pada T5 hasil fine-tune hampir tidak (T5-large 0,48 vs 0,41). T5 fine-tune menulis nama pelaku
yang cocok dengan pembicara tetapi kejadian/hubungannya salah, dan cek hanya memeriksa nama. Akibatnya semua perbandingan T5 hari ini yang
memakai indikator cek (kurva data, LoRA, hibrid T5, model large) mengukur pemakaian nama, bukan kebenaran fakta. Hasil hibrid KoBART
(indikator 0,79) juga belum diverifikasi dengan penilaian fakta.

### Kebocoran kebutaan
- Sebelum menilai, keluaran ch020 dari t5_806_s0 dan t5L_teks_806_s0 sempat ditampilkan berlabel. Uji sensitivitas tanpa ch020:
  T5-large - T5 base +0,033 (p = 0,32), sama dengan semua chapter (+0,038, p = 0,24).
- Kalimat jangkar KoBART dapat dikenali dari gayanya (bentuk lampau, salinan dialog), jadi perkiraan pergeseran penilai tidak sepenuhnya buta.
