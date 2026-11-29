# Evaluasi Peningkatan Ringkasan & Verifikator Non-LLM (`uji_latih_terbaik_v2`)

> **Catatan Metodologi Penting**: Seluruh penilaian kualitatif pada evaluasi buta `buta_bc2/` (240 kalimat unik di `ch001, ch004, ch007, ch010, ch013, ch016`) dilakukan oleh **penilai LLM (bukan manusia)** secara buta total (*blind*) terhadap identitas model, tanpa membuka `buta_bc2/kunci.csv` maupun folder `keluaran/` hingga seluruh 240 kalimat selesai dinilai dan diverifikasi. Semua sistem peringkas dan verifikator di dalam pipeline **tidak menggunakan LLM generatif besar**. Ke-6 chapter evaluasi ini masih termasuk **set setel** (*tuning set* awal); **26 chapter uji resmi** (`evaluasi_manusia/kunci.csv`) belum disentuh agar tidak bocor.

---

## Ringkasan Eksekutif & Putusan Kesiapan Aplikasi

Eksperimen v2 menguji dua peningkatan besar tanpa LLM generatif:
1. **`Manhwa-NLI` (`model/manhwa_nli_s0/`)**: melatih ulang `Huffon/klue-roberta-base-nli` (110M, biner `UNFACTUAL=0 / FACTUAL=1`) menggunakan hard negatives sintetis domain manhwa (`swap`, `neg`, `cross`, `clause_mix`).
2. **`T5-large B+C v2` (`model/t5L_bc_s0/`, 783M)**: melatih ulang `lcw99/t5-large-korean-text-summary` dengan input terbersihkan (`bersih_gabung_v2`), tukar-nama selaras *batchim*, dan 3 tipe negatif kontrastif.

**Hasil Utama Secara Jujur:**
- **`Manhwa-NLI` berhasil jauh melampaui `KLUE-NLI` zero-shot.** Pada keseluruhan 4 model setelah `+ cek` (`N=171`), `ROC-AUC (Benar vs Salah)` naik dari **`0.587`** (`KLUE-NLI 1-p_contra`) menjadi **`0.793`** (`Manhwa-NLI p_fact_full`) dan **`0.798`** (`p_fact_clause_min`). Pada `t5_bc_beam (+ cek)` (`N=42`), lonjakannya **`0.492 -> 0.824`**.
- **Namun, `T5-large B+C v2` (`t5L_bc_beam`, basis berita) TIDAK mengalahkan `T5-base B+C` (`t5_bc_beam`, 275M, basis dialog) secara agregat**, meski **mengalahkan `T5-large lama` (`t5L_lama`)**:
  - `t5L_bc_beam` vs `t5L_lama` (`semua`): `skor_fakta` naik **`0.458 -> 0.517`** (`ch`: **`0.449 -> 0.515`**), `benar/ch` **`2.667 -> 3.333`**, `kejadian_dikarang` turun separuh (**`28.3% -> 13.8%`**), dan di gate `+ cek + manhwa_nli (0.96)` (16 chapter) `zero_ch` turun dari **`5/16` menjadi `0/16`**.
  - `t5L_bc_beam` vs `t5_bc_beam`:
    - `semua`: `0.517` vs `0.524` (`ch`: `0.515` vs `0.510`).
    - `+ cek`: `0.512` vs `0.571` (`benar_pct`: `36.6%` vs `40.5%`, `tokoh_tertukar`: `34.1%` vs `23.8%`).
    - `+ cek + manhwa_nli (0.96)`: `skor_fakta` pooled `0.647` (`ch`: `0.721`, `2.83 kal/ch`, `benar 52.9%`) vs `t5_bc_beam` **`0.739`** (`ch`: `0.641`, `3.83 kal/ch`, `benar 60.9%`, namun `2/16` chapter kosong pada evaluasi 16 chapter termasuk `ch007` kosong di `buta_bc2`).
    - `+ cek + manhwa_nli (0.97)`: keduanya mencapai `skor_fakta` tertinggi **~`0.773–0.775`** (`salah+T <= 10%`), dengan **`t5_bc_beam` unggul cakupan** (**`3.33 kal/ch`**, `benar 65.0%`, `0.789` / `68.4%` jika memakai `p_fact_clause_min`) dibanding `t5L_bc_beam` (**`1.83 kal/ch`**, `benar 63.6%`, `salah+T 9.1%`).
- **Mengapa `T5-base` B+C tetap lebih tangguh daripada `T5-large` B+C?**
  1. `t5_bc_s0` memakai pralatih dialog (`dudcjs2779/dialogue-summarization-T5`), sedangkan `t5L_bc_s0` memakai pralatih ringkasan berita (`lcw99/t5-large-korean-text-summary`) yang kurang terbiasa memetakan pergantian pembicara cepat (tingkat `tokoh_tertukar` tetap `34.1–37.9%`).
  2. `T5-large` cepat *overfit* pada 743 unit latih (`val_loss_gab` terendah sudah tercapai di **epoch 2 = `1.4385`**, lalu memburuk pada epoch 3–4).

### Putusan Kesiapan untuk Aplikasi
- **Mode Ringkasan Chapter Lengkap (`6–8 kalimat/ch` tanpa kurasi ketat)**: **BELUM LAYAK.** Pada `+ cek` dan `+ cek + klue_nli`, `skor_fakta` masih `0.512–0.618` dan `21–34%` kalimat masih `Salah/Tak bermakna`. Khusus chapter dialog cepat seperti `ch004`, semua model terjebak di `0.300–0.333`.
- **Mode Sorotan Presisi Tinggi (`~2–3 kalimat terverifikasi/ch` + fallback berperingatan)**: **SUDAH LAYAK DICOBA SEBAGAI DRAF TERVERIFIKASI** dengan gate `t5_bc_beam + cek + manhwa_nli (>=0.96/0.97)` atau `t5L_bc_beam + cek + manhwa_nli (>=0.97)`:
  - `skor_fakta = 0.773–0.789`, error fatal `Salah + Tak bermakna` turun ke **`9.1%–10.5%`** (dari `53.3%` pada `kobart_asli semua`).
  - Namun aplikasi wajib menangani **fallback** bila 0 kalimat lolos threshold ketat (terjadi pada `ch007` untuk `t5_bc_beam` di `>=0.96`).

---

## 1. Ringkasan Pelatihan Model Baru

### 1.1 `Manhwa-NLI` (`model/manhwa_nli_s0/`, script `latih_manhwa_nli.py`)
- Basis: `Huffon/klue-roberta-base-nli` (`110M`), klasifikasi 2 kelas (`0=UNFACTUAL`, `1=FACTUAL`), `top_k=8`, `max_length=508`.
- Data: **743 unit latih** (`1228` positif, `4817` hard negatives dari `swap`, `neg`, `cross`, `clause_mix`, `P_SWAP_TRAIN=0.6`) dan **63 unit validasi** (`490` pasangan di 12 `VAL_CHS`).

| Epoch | `loss_train` | `val_auc_orig` | `val_auc_swap` | `val_auc_gab` | `val_ap_orig` | `detik` | `saved` |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 0.6076 | 0.8128 | 0.7875 | 0.8001 | 0.5345 | 65.5 | True |
| 2 | 0.5145 | 0.8631 | 0.8396 | 0.8514 | 0.6446 | 62.3 | True |
| 3 | 0.4290 | 0.8660 | 0.8642 | 0.8651 | 0.6728 | 62.1 | True |
| **4** | **0.3323** | **0.8849** | **0.8790** | **0.8820** | **0.7133** | 62.5 | **True** |
| 5 | 0.2711 | 0.8861 | 0.8777 | 0.8819 | 0.7154 | 62.5 | False |
| 6 | 0.2445 | 0.8865 | 0.8756 | 0.8811 | 0.7126 | 62.2 | False |

- **Uji tanpa kebocoran (*zero-leakage*) pada `uji_latih_terbaik/buta_bc/`** (sebelum membuat `buta_bc2/`):
  - `t5_bc_beam (semua, N=62)`: `ROC-AUC (Benar vs Salah)` **`0.873`** (`p_fact_full`) / **`0.801`** (`p_fact_cl_min`), vs `cek_atribusi=0.684`, `KLUE-NLI (1-pc)=0.537`, `KLUE-NLI (pe)=0.576`.
  - `t5_bc_beam (+ cek, N=42)`: `AUC (Benar vs Salah)` **`0.847`** vs `KLUE-NLI (1-pc)=0.524`; pada `tau>=0.97` (`n=20`, `3.33/ch`) mencapai `skor=0.800, benar=70.0%, salah=10.0%, tertukar=10.0%`.

### 1.2 `T5-large B+C v2` (`model/t5L_bc_s0/`, script `latih_t5L_bc.py`)
- Basis: `lcw99/t5-large-korean-text-summary` (`783M`), `Adafactor(lr=5e-5, weight_decay=0.01)`, `MB=1, ACCUM=4, bf16`, `gradient_checkpointing`, `DROPOUT=0.15, LABEL_SMOOTH=0.1, CON_WEIGHT=0.5, CON_MARGIN=0.25, CON_TEMP=2.0, P_SWAP=0.8, AUG=0.05`.
- *Smoke run* memverifikasi puncak VRAM **`9.41 GB`** pada RTX 5060 Ti (`17.07 GB`).
- Data: **743 unit latih** / **63 unit validasi** (`val_orig`: `neg=16, swap=45, unk_corrupt=2`; `val_swap`: `swap=46, neg=15, unk_corrupt=2`).

| Epoch | `loss_latih` | `loss_ce` | `loss_con` | `val_loss_orig` | `val_loss_swap` | `val_loss_gab` | `val_acc_orig` | `val_acc_swap` | `margin_orig` | `margin_swap` | `detik` | `disimpan` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0 | - | - | - | 2.0458 | 2.0682 | 2.0570 | 0.8254 | 0.8730 | 0.1899 | 0.1513 | 0.0 | - |
| 1 | 3.7760 | 3.3793 | 0.7933 | 1.4864 | 1.5092 | 1.4978 | 0.9206 | 0.9365 | 0.3199 | 0.2674 | 421.4 | True |
| **2** | **3.2446** | **2.9310** | **0.6272** | **1.4234** | **1.4536** | **1.4385** | **0.8889** | **0.9048** | **0.5941** | **0.5278** | 423.1 | **True** |
| 3 | 3.0076 | 2.7745 | 0.4661 | 1.4434 | 1.4926 | 1.4680 | 0.9206 | 0.9206 | 1.0585 | 0.9631 | 393.2 | - |
| 4 | 2.8426 | 2.6598 | 0.3656 | 1.5232 | 1.6212 | 1.5722 | 0.9206 | 0.9206 | 1.6014 | 1.6707 | 396.3 | - |

Checkpoint terbaik adalah **Epoch 2** (`early stop` pada Epoch 4).

---

## 2. Evaluasi Otomatis 16 Chapter (`ch001–ch016`, `hasil_otomatis_v2.csv`)

| Metode | Gate Saring | `kal/ch` | `verif/ch` | `lolos_dr_yg_dicek` | `mean_p_fact` | `mean_pc_klue` | `nama_asing` | `rouge1_kal` | `rougeL_kal` | `sim_kal` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kobart_asli` | `semua` | 7.938 | 4.312 | 0.737 | 0.733 | 0.114 | 0.000 | 0.137 | 0.111 | 0.070 |
| `kobart_asli` | `+ cek` | 5.875 | 4.312 | 0.737 | 0.734 | 0.085 | 0.000 | 0.138 | 0.106 | 0.076 |
| `kobart_asli` | `+ cek + klue_nli` | 5.500 | 4.312 | 0.737 | 0.728 | 0.027 | 0.000 | 0.133 | 0.099 | 0.079 |
| `kobart_asli` | `+ cek + manhwa_nli (0.80)` | 4.500 | 4.312 | 0.737 | 0.958 | 0.097 | 0.000 | 0.134 | 0.101 | 0.072 |
| `kobart_asli` | `+ cek + manhwa_nli (0.96)` | 3.500 | 4.312 | 0.737 | 0.971 | 0.123 | 0.000 | 0.121 | 0.089 | 0.072 |
| `t5L_lama` | `semua` | 8.875 | 5.500 | 0.655 | 0.580 | 0.033 | 0.008 | 0.183 | 0.139 | 0.104 |
| `t5L_lama` | `+ cek` | 6.000 | 5.500 | 0.655 | 0.653 | 0.037 | 0.004 | 0.167 | 0.124 | 0.088 |
| `t5L_lama` | `+ cek + klue_nli` | 5.875 | 5.500 | 0.655 | 0.648 | 0.015 | 0.004 | 0.162 | 0.120 | 0.085 |
| `t5L_lama` | `+ cek + manhwa_nli (0.80)` | 3.188 | 5.500 | 0.655 | 0.930 | 0.021 | 0.000 | 0.120 | 0.089 | 0.084 |
| `t5L_lama` | `+ cek + manhwa_nli (0.96)` | 1.312 | 5.500 | 0.655 | 0.972 | 0.008 | 0.000 | 0.063 | 0.051 | 0.056 |
| `t5_bc_beam` | `semua` | 9.125 | 5.000 | 0.622 | 0.684 | 0.092 | 0.000 | 0.162 | 0.111 | 0.093 |
| `t5_bc_beam` | `+ cek` | 5.938 | 5.000 | 0.622 | 0.777 | 0.093 | 0.000 | 0.148 | 0.100 | 0.089 |
| `t5_bc_beam` | `+ cek + klue_nli` | 5.438 | 5.000 | 0.622 | 0.775 | 0.013 | 0.000 | 0.139 | 0.095 | 0.082 |
| `t5_bc_beam` | `+ cek + manhwa_nli (0.80)` | 4.375 | 5.000 | 0.622 | 0.957 | 0.074 | 0.000 | 0.135 | 0.088 | 0.091 |
| `t5_bc_beam` | `+ cek + manhwa_nli (0.96)` | 3.125 | 5.000 | 0.622 | 0.973 | 0.124 | 0.000 | 0.086 | 0.062 | 0.077 |
| `t5L_bc_beam` | `semua` | 8.500 | 5.188 | 0.691 | 0.715 | 0.081 | 0.000 | 0.174 | 0.130 | 0.105 |
| `t5L_bc_beam` | `+ cek` | 6.312 | 5.188 | 0.691 | 0.729 | 0.072 | 0.000 | 0.150 | 0.115 | 0.093 |
| `t5L_bc_beam` | `+ cek + klue_nli` | 5.938 | 5.188 | 0.691 | 0.740 | 0.014 | 0.000 | 0.144 | 0.112 | 0.093 |
| `t5L_bc_beam` | `+ cek + manhwa_nli (0.80)` | 4.438 | 5.188 | 0.691 | 0.950 | 0.058 | 0.000 | 0.144 | 0.108 | 0.092 |
| `t5L_bc_beam` | `+ cek + manhwa_nli (0.96)` | 2.938 | 5.188 | 0.691 | 0.972 | 0.058 | 0.000 | 0.088 | 0.063 | 0.068 |

**Kestabilan cakupan per chapter (16 chapter, dari `hasil_per_ch_v2.csv`)**:
- Pada `+ cek + manhwa_nli (0.80)`: `kobart_asli` menghasilkan `1/16` chapter kosong (`min=0, mean=4.50`), sedangkan `t5L_lama` (`min=1, mean=3.19`), `t5_bc_beam` (`min=1, mean=4.38`), dan `t5L_bc_beam` (`min=2, mean=4.44`) semuanya `0/16` kosong.
- Pada `+ cek + manhwa_nli (0.96)`: **`t5L_bc_beam` menjadi satu-satunya model dengan `0/16` chapter kosong** (`min=1, mean=2.94`), sementara `kobart_asli` `1/16`, `t5_bc_beam` `2/16`, dan `t5L_lama` `5/16` kosong.

---

## 3. Hasil Penilaian Buta `buta_bc2/` (6 Chapter — Penilai LLM Bukan Manusia)

### 3.1 Tabel Utama Semua Model & Gate (`buta_bc2/hasil_buta_bc2.csv`)

| Sumber | Gate Saring | `n` | `kal/ch` | `skor_fakta` | `skor_fakta_ch` | `benar` | `benar/ch` | `benar_bukan_salinan/ch` | `sebagian` | `salah+T` | `tertukar` | `salinan_dialog` | `mean_pf` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kobart_asli` | `semua` | 60 | 10.000 | 0.333 | 0.375 | 20.0% | 2.000 | 1.333 | 26.7% | 53.3% | 16.7% | 45.0% | 0.824 |
| `t5L_lama` | `semua` | 60 | 10.000 | 0.458 | 0.449 | 26.7% | 2.667 | 2.667 | 38.3% | 35.0% | 36.7% | 0.0% | 0.556 |
| `t5_bc_beam` | `semua` | 62 | 10.333 | **0.524** | 0.510 | 33.9% | **3.500** | **3.500** | 37.1% | **29.0%** | 33.9% | 0.0% | 0.682 |
| `t5L_bc_beam` | `semua` | 58 | 9.667 | 0.517 | **0.515** | **34.5%** | 3.333 | 3.333 | 34.5% | 31.0% | 37.9% | 1.7% | 0.754 |
| `kobart_asli` | `+ cek` | 48 | 8.000 | 0.406 | 0.426 | 25.0% | 2.000 | 1.333 | 31.2% | 43.8% | 12.5% | 41.7% | 0.840 |
| `t5L_lama` | `+ cek` | 40 | 6.667 | 0.500 | 0.475 | 37.5% | 2.500 | 2.500 | 25.0% | 37.5% | 32.5% | 0.0% | 0.639 |
| `t5_bc_beam` | `+ cek` | 42 | 7.000 | **0.571** | **0.541** | **40.5%** | **2.833** | **2.833** | 33.3% | **26.2%** | 23.8% | 0.0% | 0.774 |
| `t5L_bc_beam` | `+ cek` | 41 | 6.833 | 0.512 | 0.515 | 36.6% | 2.500 | 2.500 | 29.3% | 34.1% | 34.1% | 0.0% | 0.779 |
| `kobart_asli` | `+ cek + klue_nli` | 47 | 7.833 | 0.415 | 0.442 | 25.5% | 2.000 | 1.333 | 31.9% | 42.6% | 12.8% | 42.6% | 0.837 |
| `t5L_lama` | `+ cek + klue_nli` | 39 | 6.500 | 0.513 | 0.492 | 38.5% | 2.500 | 2.500 | 25.6% | 35.9% | 33.3% | 0.0% | 0.637 |
| `t5_bc_beam` | `+ cek + klue_nli` | 38 | 6.333 | **0.618** | **0.590** | **44.7%** | **2.833** | **2.833** | 34.2% | **21.1%** | 21.1% | 0.0% | 0.765 |
| `t5L_bc_beam` | `+ cek + klue_nli` | 38 | 6.333 | 0.526 | 0.562 | 36.8% | 2.333 | 2.333 | 31.6% | 31.6% | 34.2% | 0.0% | 0.792 |
| `kobart_asli` | `+ cek + manhwa_nli (0.80)` | 40 | 6.667 | 0.462 | 0.534 | 30.0% | 2.000 | 1.333 | 32.5% | 37.5% | 10.0% | 47.5% | 0.961 |
| `t5L_lama` | `+ cek + manhwa_nli (0.80)` | 20 | 3.333 | 0.625 | 0.517 | **55.0%** | 1.833 | 1.833 | 15.0% | 30.0% | 25.0% | 0.0% | 0.926 |
| `t5_bc_beam` | `+ cek + manhwa_nli (0.80)` | 30 | 5.000 | **0.650** | 0.540 | 50.0% | **2.500** | **2.500** | 30.0% | **20.0%** | 20.0% | 0.0% | 0.962 |
| `t5L_bc_beam` | `+ cek + manhwa_nli (0.80)` | 31 | 5.167 | 0.581 | **0.564** | 45.2% | 2.333 | 2.333 | 25.8% | 29.0% | 29.0% | 0.0% | 0.943 |
| `kobart_asli` | `+ cek + manhwa_nli (0.96)` | 33 | 5.500 | 0.515 | 0.553 | 36.4% | 2.000 | 1.333 | 30.3% | 33.3% | 9.1% | 39.4% | 0.971 |
| `t5L_lama` | `+ cek + manhwa_nli (0.96)` | 11 | 1.833 | 0.682 | 0.567 | **63.6%** | 1.167 | 1.167 | 9.1% | 27.3% | 27.3% | 0.0% | 0.972 |
| `t5_bc_beam` | `+ cek + manhwa_nli (0.96)` | 23 | 3.833 | **0.739** | 0.641 | 60.9% | **2.333** | **2.333** | 26.1% | **13.0%** | 13.0% | 0.0% | 0.973 |
| `t5L_bc_beam` | `+ cek + manhwa_nli (0.96)` | 17 | 2.833 | 0.647 | **0.721** | 52.9% | 1.500 | 1.500 | 23.5% | 23.5% | 23.5% | 0.0% | 0.971 |
| `kobart_asli` | `+ cek + manhwa_nli (0.97)` | 25 | 4.167 | 0.580 | 0.593 | 44.0% | 1.833 | 1.167 | 28.0% | 28.0% | 8.0% | 36.0% | 0.973 |
| `t5L_lama` | `+ cek + manhwa_nli (0.97)` | 8 | 1.333 | 0.750 | 0.722 | **75.0%** | 1.000 | 1.000 | 0.0% | 25.0% | 12.5% | 0.0% | 0.974 |
| `t5_bc_beam` | `+ cek + manhwa_nli (0.97)` | 20 | 3.333 | **0.775** | 0.640 | 65.0% | **2.167** | **2.167** | 25.0% | 10.0% | 10.0% | 0.0% | 0.975 |
| `t5L_bc_beam` | `+ cek + manhwa_nli (0.97)` | 11 | 1.833 | 0.773 | **0.771** | 63.6% | 1.167 | 1.167 | 27.3% | **9.1%** | **9.1%** | 0.0% | 0.974 |

### 3.2 Distribusi Penilaian & Jenis Kesalahan (Semua 240 Kalimat Unik)

| Sumber | `Benar` | `Sebagian salah` | `Salah` | `Tak bermakna` | Total | `(Benar non-salinan)` | `Tokoh tertukar` | `Kejadian dikarang` | `Salinan dialog` | `Hubungan/alasan` | `Format rusak` | `Nama tak dikenal` | `Lainnya` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kobart_asli` | 12 | 16 | 13 | 19 | 60 | 8 | 10 | 4 | **27** | 1 | **8** | 2 | 0 |
| `t5L_lama` | 16 | 23 | 21 | 0 | 60 | 16 | 22 | **17** | 0 | 3 | 0 | 2 | 0 |
| `t5_bc_beam` | **21** | 23 | 18 | 0 | 62 | **21** | 21 | 12 | 0 | 4 | 1 | 1 | 2 |
| `t5L_bc_beam` | 20 | 20 | 17 | 1 | 58 | 20 | 22 | 8 | 1 | 2 | 1 | 3 | 1 |
| **Total** | **69** | **82** | **69** | **20** | **240** | **65** | **75** | **41** | **28** | **10** | **10** | **8** | **3** |

Catatan pola kesalahan:
- `kobart_asli` bukan peringkas abstraktif yang baik: `45%` keluarannya adalah `Salinan dialog` mentah dan `31.7%` (`19/60`) `Tak bermakna`.
- Melatih `T5-large` dengan B+C v2 (`t5L_bc_beam`) memangkas `Kejadian dikarang` dari `17/60` (`28.3%`) di `t5L_lama` menjadi hanya `8/58` (`13.8%`), bahkan lebih rendah daripada `t5_bc_beam` (`12/62 = 19.4%`), namun tidak menekan `Tokoh tertukar` (`22/58 = 37.9%` vs `t5_bc_beam` `21/62 = 33.9%`).

### 3.3 Rincian Per Chapter (`ch001..ch016`)

Format: `jumlah_kalimat(mean_skor)`
- **`t5_bc_beam`**
  - `semua`: `ch001:12(0.62)` | `ch004:9(0.33)` | `ch007:7(0.43)` | `ch010:12(0.54)` | `ch013:12(0.58)` | `ch016:10(0.55)`
  - `+cek+m96`: `ch001:7(0.86)` | `ch004:2(0.00)` | `ch007:0(-)` | `ch010:5(0.80)` | `ch013:4(0.75)` | `ch016:5(0.80)`
  - `+cek+m97`: `ch001:7(0.86)` | `ch004:1(0.00)` | `ch007:0(-)` | `ch010:4(0.88)` | `ch013:3(0.67)` | `ch016:5(0.80)`
- **`t5L_bc_beam`**
  - `semua`: `ch001:11(0.55)` | `ch004:9(0.33)` | `ch007:9(0.50)` | `ch010:9(0.50)` | `ch013:11(0.55)` | `ch016:9(0.67)`
  - `+cek+m96`: `ch001:5(0.70)` | `ch004:4(0.25)` | `ch007:2(0.50)` | `ch010:1(1.00)` | `ch013:1(1.00)` | `ch016:4(0.88)`
  - `+cek+m97`: `ch001:4(0.88)` | `ch004:1(0.50)` | `ch007:2(0.50)` | `ch010:1(1.00)` | `ch013:1(1.00)` | `ch016:2(0.75)`
- **`t5L_lama`**
  - `semua`: `ch001:11(0.55)` | `ch004:9(0.33)` | `ch007:8(0.31)` | `ch010:10(0.55)` | `ch013:11(0.45)` | `ch016:11(0.50)`
  - `+cek+m97`: `ch001:3(1.00)` | `ch004:0(-)` | `ch007:0(-)` | `ch010:2(0.50)` | `ch013:0(-)` | `ch016:3(0.67)`
- **`kobart_asli`**
  - `semua`: `ch001:9(0.33)` | `ch004:5(0.30)` | `ch007:5(0.60)` | `ch010:15(0.27)` | `ch013:8(0.50)` | `ch016:18(0.25)`

Mengapa `skor_fakta` vs `skor_fakta_ch` terlihat berbeda antara `t5_bc_beam` dan `t5L_bc_beam` pada `0.96`?
- Di `t5_bc_beam (+cek+m96)`, `ch007` menjadi kosong (`0`), sehingga `ch004` (`2 kal, skor 0.00`) berbobot `1/5` dari rata-rata chapter (`0.641`), padahal secara *pooled* (`23` kalimat) akurasinya **`0.739`**. Sebaliknya di `t5L_bc_beam (+cek+m96)`, `ch010 (1.00)` dan `ch013 (1.00)` masing-masing punya 1 kalimat sehingga rata-rata per-chapter terangkat ke `0.721`, padahal rata-rata pooled-nya **`0.647`**.

### 3.4 Uji Berpasangan per Chapter (`n=6`, Wilcoxon)

- **`t5L_bc_beam` vs `t5_bc_beam`**: tidak berbeda signifikan secara statistik pada `n=6`:
  - `semua`: `skor_fakta` `0.510 -> 0.515 (+0.005, 2M/1S/3K, p=1.000)`, `benar/ch` `3.500 -> 3.333 (-0.167, p=1.000)`.
  - `+ cek`: `skor_fakta` `0.541 -> 0.515 (-0.026, 1M/2S/3K, p=0.625)`, `benar/ch` `2.833 -> 2.500 (-0.333, p=0.844)`.
  - `+ cek + manhwa_nli (0.96)`: `skor_fakta` `0.641 -> 0.721 (+0.124, 4M/0S/1K, p=0.188)` karena `t5_bc_beam` nol di `ch007` dan tertekan di `ch004`, namun `benar/ch` turun `2.333 -> 1.500 (-0.833, p=0.250)`.
- **`t5L_bc_beam` vs `t5L_lama`**: konsisten unggul di semua gate:
  - `semua`: `skor_fakta` `0.449 -> 0.515 (+0.066, 3M/2S/1K, p=0.250)`, `benar/ch` `2.667 -> 3.333 (+0.667, 5M/0S/1K, p=0.219)`.
  - `+ cek + manhwa_nli (0.96)`: `skor_fakta` `0.567 -> 0.721 (+0.198, p=0.625)`, `tokoh_tertukar` turun `0.467 -> 0.200 (-0.327, p=0.250)`.
- **`t5_bc_beam` vs `t5L_lama`**: tetap pasangan paling solid secara konsisten:
  - `+ cek + klue_nli`: `skor_fakta` `0.492 -> 0.590 (+0.099, 6M/0S/0K, p=0.031)`.
  - `+ cek + manhwa_nli (0.96)`: `benar/ch` `1.167 -> 2.333 (+1.167, 4M/2S/0K, p=0.125)`, `tokoh_tertukar` `0.467 -> 0.229 (-0.238)`.

---

## 4. Diagnostik `Manhwa-NLI` vs `KLUE-NLI` pada `buta_bc2/`

### 4.1 Perbandingan ROC-AUC

| Subset Evaluasi | Skor | `AUC(Benar vs Salah)` | `AUC(Benar vs Salah+T)` | `AUC(Benar vs Semua Lainnya)` |
|---|---|---:|---:|---:|
| `Semua 4 metode (semua)` (`N=240`) | `KLUE-NLI (1-p_contra)` | 0.641 | 0.694 | 0.661 |
| `Semua 4 metode (semua)` (`N=240`) | **`Manhwa-NLI p_fact_full`** | **0.781** | **0.752** | **0.736** |
| `Semua 4 metode (semua)` (`N=240`) | `Manhwa-NLI p_fact_cl_min` | 0.780 | 0.747 | **0.739** |
| `Semua 4 metode (+ cek)` (`N=171`) | `KLUE-NLI (1-p_contra)` | 0.587 | 0.635 | 0.631 |
| `Semua 4 metode (+ cek)` (`N=171`) | `KLUE-NLI (p_entail)` | 0.659 | 0.595 | 0.583 |
| `Semua 4 metode (+ cek)` (`N=171`) | **`Manhwa-NLI p_fact_full`** | 0.793 | **0.763** | 0.734 |
| `Semua 4 metode (+ cek)` (`N=171`) | **`Manhwa-NLI p_fact_cl_min`** | **0.798** | 0.762 | **0.739** |
| `t5_bc_beam (+ cek)` (`N=42`) | `KLUE-NLI (1-p_contra)` | 0.492 | 0.492 | 0.567 |
| `t5_bc_beam (+ cek)` (`N=42`) | **`Manhwa-NLI p_fact_full`** | **0.824** | **0.824** | 0.746 |
| `t5_bc_beam (+ cek)` (`N=42`) | `Manhwa-NLI p_fact_cl_min` | 0.813 | 0.813 | **0.765** |
| `t5L_bc_beam (+ cek)` (`N=41`) | `KLUE-NLI (p_entail)` | **0.815** | **0.757** | 0.715 |
| `t5L_bc_beam (+ cek)` (`N=41`) | `Manhwa-NLI p_fact_full` | 0.759 | 0.748 | **0.733** |

Catatan: secara umum `Manhwa-NLI` jauh mengungguli `KLUE-NLI` (`+0.206 AUC` pada `Semua 4 metode + cek`, dan `+0.332 AUC` pada `t5_bc_beam + cek`), hanya pada subset kecil `t5L_bc_beam (+ cek, N=41)` `KLUE-NLI` kebetulan lebih tinggi pada diskriminasi biner `B vs S` meski lebih rendah pada `B vs semua`.

### 4.2 Kurva Precision–Coverage (`+ cek`, 6 chapter)

**Pada `t5_bc_beam (+ cek)`:**
- `p_fact_full >= 0.50`: `n=34 (5.67/ch) | skor=0.603 | benar=44.1% | sebagian=32.4% | salah+T=23.5% | tertukar=20.6%`
- `p_fact_full >= 0.80`: `n=30 (5.00/ch) | skor=0.650 | benar=50.0% | sebagian=30.0% | salah+T=20.0% | tertukar=20.0%`
- `p_fact_full >= 0.95`: `n=25 (4.17/ch) | skor=0.680 | benar=56.0% | sebagian=24.0% | salah+T=20.0% | tertukar=20.0%`
- `p_fact_full >= 0.96`: `n=23 (3.83/ch) | skor=0.739 | benar=60.9% | sebagian=26.1% | salah+T=13.0% | tertukar=13.0%`
- **`p_fact_full >= 0.97`**: `n=20 (3.33/ch) | skor=0.775 | benar=65.0% | sebagian=25.0% | salah+T=10.0% | tertukar=10.0%`
- **`p_fact_cl_min >= 0.97`**: `n=19 (3.17/ch) | skor=0.789 | benar=68.4% | salah+T=10.5% | tertukar=10.5%`

**Pada `t5L_bc_beam (+ cek)`:**
- `p_fact_full >= 0.50`: `n=35 (5.83/ch) | skor=0.557 | benar=40.0% | sebagian=31.4% | salah+T=28.6% | tertukar=31.4%`
- `p_fact_full >= 0.80`: `n=31 (5.17/ch) | skor=0.581 | benar=45.2% | sebagian=25.8% | salah+T=29.0% | tertukar=29.0%`
- `p_fact_full >= 0.90`: `n=27 (4.50/ch) | skor=0.611 | benar=48.1% | sebagian=25.9% | salah+T=25.9% | tertukar=29.6%`
- `p_fact_full >= 0.96`: `n=17 (2.83/ch) | skor=0.647 | benar=52.9% | sebagian=23.5% | salah+T=23.5% | tertukar=23.5%`
- **`p_fact_full >= 0.97`**: `n=11 (1.83/ch) | skor=0.773 | benar=63.6% | sebagian=27.3% | salah+T=9.1% | tertukar=9.1%`
- `p_fact_cl_min >= 0.97`: `n=12 (2.00/ch) | skor=0.750 | benar=58.3% | salah+T=8.3% | tertukar=8.3%`

Catatan kalibrasi: skor `p_fact_full >= 0.98` bernilai `n=0` karena `LABEL_SMOOTH`/kalibrasi softmax RoBERTa memuncaki sekitar `0.970–0.976`. Maka batas operasional presisi tinggi saat ini berada di **`0.96–0.97`**.

---

## 5. Contoh Konkret Berpasangan (`ch001`, `ch004`, `ch016`)

### 5.1 Kasus Berhasil: `Manhwa-NLI` Menolak Halusinasi / Tukar Tokoh yang Lolos `cek` & `KLUE-NLI`
1. `ch001` (`t5L_lama #01`, `Salah | Tokoh tertukar | lolos=True | pf=0.024 | pc=0.00`):
   - Korea: `2006년 3월 어느 날 김인섭이 이준현에게 옷을 사러 남문으로 가자고 한다.`
   - Indonesia: *"Suatu hari di bulan Maret 2006, Kim Inseop mengajak Lee Junhyun ke Nammun untuk membeli baju."*
   - Fakta: yang mengajak ke Nammun adalah teman tak dikenal kepada Kim Inseop, dan Inseop menolak. `KLUE-NLI` memberi `pc=0.00`, sedangkan `Manhwa-NLI` menolak tajam (`pf=0.024`).
2. `ch001` (`t5_bc_beam #10`, `Salah | Tokoh tertukar | lolos=True | pf=0.137 | cl=0.013 | pc=0.00`):
   - Korea: `박동은 조성욱이 다른 학교까지 소문 난 앤데 남친이 없겠냐고 하고, 지수원은 하랑이의 저런 미소를 본 적이 있냐고 묻는다.`
   - Indonesia: *"Park Dong berkata bahwa Jo Seongwook adalah anak yang terkenal sampai sekolah lain masa tidak punya pacar, dan Ji Suwon bertanya apakah pernah melihat senyum Harang seperti itu."*
   - Fakta: yang terkenal imut sampai sekolah lain adalah Kim Harang, bukan Jo Seongwook, dan Ji Suwon membatin. `Manhwa-NLI` (`cl=0.013`) menangkap pembalikan objek ini dengan tepat.
3. `ch016` (`t5L_bc_beam #09`, `Salah | Tokoh tertukar | lolos=True | pf=0.030 | pc=0.00`):
   - Korea: `설효림은 박동과 양진수, 오인호에게 노래방에 가자고 하고, 지수원은 좋은 꿈을 꾼다고 한다.`
   - Indonesia: *"Seol Hyorim mengajak Park Dong, Yang Jinsu, dan Oh Inho pergi ke karaoke, dan Ji Suwon dikatakan bermimpi indah."*
   - Fakta: yang mengajak ke karaoke adalah Yang Jinsu, dan Oh Inho bahkan tidak berada di tempat kejadian. `Manhwa-NLI` langsung menolaknya (`pf=0.030`).

### 5.2 Kasus di Mana `T5-large B+C v2` Mengungguli Baseline (`ch016`)
- Pada `ch016`, `t5L_bc_beam` mencapai `mean_skor=0.667` (vs `t5_bc_beam=0.550`, `t5L_lama=0.500`, `kobart_asli=0.250`):
  - `t5L_bc_beam #01` (`Benar | lolos=True | pf=0.948`):
    - Korea: `지수원이 쓰러지며 뼈를 내주고 점수를 취한다.`
    - Indonesia: *"Ji Suwon terjatuh sambil 'mengorbankan tulang demi meraih poin' (metafora narator karena menyelamatkan Hyorim dan terluka)."*
    - Bandingkan dengan `t5_bc_beam #01` (`Salah | pf=0.731`): `지수원이 그림을 끝내고 일어선다.` (*"Ji Suwon menyelesaikan gambarnya lalu berdiri"* — mengarang peristiwa gambar, diduga salah membaca kredit `글그림 여노`).
  - `t5L_bc_beam #08` (`Benar | lolos=True | pf=0.967`):
    - Korea: `박동은 설효림에게 지수원이 야동을 닮았다고 놀리고, 양진수는 노래방에 가자고 한다.`
    - Indonesia: *"Park Dong mengejek kepada Seol Hyorim bahwa Ji Suwon mirip Yadon/yadong (`야동/야도X` dari teks OCR), dan Yang Jinsu mengajak pergi ke karaoke."*

### 5.3 Sisa Kegagalan (*False Positives*) yang Masih Lolos ke Threshold Ketat
1. **Salah baca pembicara `Unknown` / kata ganti**:
   - `ch001` (`t5L_bc_beam #01`, `Salah | Tokoh tertukar | lolos=True | pf=0.964`):
     - Korea: `2006년 3월 어느 날, 김인섭이 주말에 남문으로 옷을 사러 가자고 한다.`
     - Indonesia: *"Suatu hari di bulan Maret 2006, Kim Inseop mengajak pergi ke Nammun untuk membeli baju di akhir pekan."*
     - Penyebab: dialog berbunyi `Unknown: 야 인섭, 주말에 남문으로 옷 사러 갈건데...`; baik summarizer maupun `Manhwa-NLI` tertipu oleh hadirnya nama `인섭` di awal kalimat panggilan.
2. **Typo OCR masuk mentah menjadi kata/entitas palsu (`ch004` = `0.300–0.333` di semua model)**:
   - `t5L_bc_beam #03` (`Sebagian salah | Nama tidak dikenal | lolos=True | pf=0.730`): `양진수가 박동에게 선생에게 꼰지를 것 같다고 말하고, 박동은 강애를 내버려 두라고 한다.` (*"Yang Jinsu berkata kepada Park Dong sepertinya ia akan mengadu ke guru, dan Park Dong menyuruh membiarkan Gangae."* — `강애` adalah salah ketik OCR untuk `걍 애`).
   - `t5L_bc_beam #09` (`Sebagian salah | Kejadian dikarang | lolos=True | pf=0.968 | cl=0.909`): `이리나는 진경에게 100일에 특별한 것을 해 줄 것이 없냐고 묻고, 김진경은 효림이 그림을 그렸던 개에게 커플을 그려 달라고 부탁한다.` (*"Irina bertanya kepada Jinkyung apakah ada hal spesial untuk hari ke-100, dan Kim Jinkyung meminta si 'anjing' yang dulu digambar Hyorim untuk menggambar pasangan mereka."* — `걔` menjadi `개`, dan saran diganti menjadi permintaan langsung).
3. **Kalimat pengulangan tautologis & jamo terurai**:
   - `t5L_bc_beam #04` (`ch004`, `Tak bermakna | pf=0.950`): `양진수는 사과를 하고 사과한다.` (*"Yang Jinsu meminta maaf dan meminta maaf."* — lolos `0.80`, tersaring di `0.96`).
   - `kobart_asli #02` (`ch004`, `Sebagian salah | Format rusak | pf=0.976`): `양진수는 ᄉᄁ 쌤한테 꼰지를 것 같다며 불안해했다.` (*"Yang Jinsu gelisah bahwa ᄉᄁ sepertinya akan mengadu ke guru."* — lolos `0.97`).

---

## 6. Rekomendasi Langkah Berikutnya (untuk Keputusan Pengguna)

1. **Opsi 1 (Rekomendasi tercepat tanpa latih ulang model utama): Reranking multi-beam gabungan `t5_bc_s0` + `t5L_bc_s0` dengan `cek_atribusi + Manhwa-NLI (p_fact_clause_min)`**.
   - Alih-alih memakai `beam 0` dari satu model saja (`t5_bc_beam` lebih kuat dalam cakupan & dialog, `t5L_bc_beam` lebih rendah halusinasi acara & `0/16` chapter kosong), hasilkan `K=4` kandidat beam per unit dari kedua model, saring dulu dengan `cek_atribusi` + filter tata bahasa (tolak jamo tak utuh & tautologi `X를 하고 X`), lalu pilih/ranking dengan `Manhwa-NLI p_fact_clause_min`. Tujuannya menaikkan cakupan di threshold `>=0.97` tanpa chapter kosong (`0/16`) sambil menjaga presisi di kisaran `0.78+`.
2. **Opsi 2: Normalisasi ringan typo OCR + uji pada 26 chapter uji resmi (`evaluasi_manusia/kunci.csv`)**.
   - Bersihkan typo OCR berulang sebelum masuk summarizer (`강가자 -> 걍 가자`, `강애 -> 걍 애`, `김스 -> 깁스`, `개 -> 걔` berbasis konteks), lalu jalankan evaluasi buta satu kali pada 26 chapter uji resmi untuk mengukur performa generalisasi sejati.
3. **Opsi 3: Penilaian batas arsitektur model non-LLM**.
   - Jika target aplikasi menuntut ringkasan utuh `>= 6–8` kalimat per chapter dengan akurasi faktual `>= 85–90%`, model seq2seq `275M–783M` dengan 743 unit latih masih membentur batas (*Tokoh tertukar* `34–38%` di chapter cepat seperti `ch004`). Untuk target itu, diperlukan penambahan korpus latih beranotasi jauh di atas 58 chapter atau model dialog berukuran jauh lebih besar.
