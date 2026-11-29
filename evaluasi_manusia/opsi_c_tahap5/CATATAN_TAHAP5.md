# Laporan Tahap 5 Opsi C: Peningkatan Murni Model Non-LLM (*On-Policy Mining*, *Ordinal Manhwa-NLI v5*, `T5-v8-Large-DPO`, dan Dekoding 12-Beam MBR)

> [!IMPORTANT]
> **Pengungkapan Transparansi Metodologi:** Seluruh sistem generator (`T5-v8-Large-DPO`), verifikator NLI (`Manhwa-NLI v5` + `v5_super_ens`), penyaring semantik (`PenyaringV5`), dan dekoding MBR 12-beam bersifat **100% Non-LLM** dan **tanpa tambahan aturan veto manual baru**. Namun, penilaian kualitas kalimat pada set uji buta (`VAL_UJI_10`, `buta_opsi_a`, `buta_t2`, dan `buta_t5`) dilakukan oleh **penilai berbasis LLM terisolasi (LLM judge), bukan anotator manusia**.

---

## 1. Ringkasan Eksekutif

Tahap 5 dijalankan untuk mengejar peningkatan performa model yang signifikan secara otomatis penuh (**0 data label manual baru**, **0 rule veto tambahan**) setelah Tahap 4 mendapati bahwa generator besar `T5-v7-Large` (`0.5786` di `rem15`) belum otomatis mengungguli `T5-v6-Base + verifikator kuat` tanpa penyelarasan pasca-latih (*post-training*) dan verifikator NLI yang memahami dialog lintas-unit serta kata kerja berbalas (*converse verbs*).

Empat peningkatan arsitektural utama berhasil dibangun dan diverifikasi di Tahap 5:
1. **Ekspansi Data Otomatis & Penambangan *On-Policy* ([siapkan_data_nli_v5.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/siapkan_data_nli_v5.py))**: membangun `14.858` contoh latih NLI (`0` kebocoran `REM15`/`CADANGAN8`) berbekal **konteks lintas-unit** (`unit k-1 + unit k`, `max_prem_v5=380` token), **+1.449 *hard negative on-policy*** dari `T5-v7-Large` ([kandidat_latih_v7.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/kandidat_latih_v7.json)), **+547 negatif arah berbalas** (`syn_converse_dir`), serta perluasan data nyata historis aman `L4_real` menjadi **1.453 contoh** across `34` chapter aman.
2. **Verifikator Ordinal 3-Kelas *Manhwa-NLI v5* ([latih_manhwa_nli_v5.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/latih_manhwa_nli_v5.py))**: mengunci ansambel lintas-generasi **[v5_super_ens](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/config_terkunci_t5.json)** dengan **`sel_score=0.8605`** (vs `0.8396` pada `v4_ens_3`, `0.7886` pada `v3_rob_focused`, dan `0.7332` pada `v1_unit_asli`). Kemampuan mendeteksi pembalikan arah kata kerja (`val_converse_hard`) melonjak drastis dari `0.6431` (`v4_bge_m3`) menjadi **`0.9405`** pada `v5_bge_m3` dan `0.8873` pada `v5_super_ens`.
3. **Post-Training `T5-v8-Large-DPO` ([latih_t5_v8_dpo.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/latih_t5_v8_dpo.py))**: setelah mendiagnosis dan memperbaiki kegagalan percobaan awal akibat derau dropout tak terkorelasi (`dropout_rate=0.15`) serta bias panjang DPO (`80.7%` pasangan lebih panjang), pelatihan LoRA `r=32` dengan **`dropout_rate=0.0`**, **`seq_mean_logprob`**, dan **796 pasangan panjang-setara (`ratio=1.0042`)** meningkatkan `gen_sel` di `VAL_CHS` dari `0.6186` (`Epoch 0 / T5-v7-Large`) menjadi **`0.6507`** (`Epoch 1`, `lolos_v5_pct: 0.7677 -> 0.8367`, `compound_pct: 0.0101 -> 0.0000`, `exact_subj_match_pct: 0.6162 -> 0.6531`).
4. **Dekoding 12-Beam MBR & Evaluasi Buta Terkalibrasi ([evaluasi_tahap5.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/evaluasi_tahap5.py))**: pada validasi `VAL_CHS` (63 unit), **`T5-v8-Large-DPO + 12-beam MBR (v5_super_ens)`** menaikkan `lolos_v5_pct` hingga **`0.9167`** (`mean_v5_win=0.5722`). Pada set uji buta terkunci `rem15` (`buta_t5`, audit 20 jangkar **lolos dengan `Cohen's Kappa = 0.7753`**, `exact = 85.0%`, `delta_skor = -0.0750`), teramati dua pola kunci:
   - **Jalur Generator Penuh (`T5-v8L-DPO MBR + v5`) melonjak atas Tahap 4 penuh (`T5-v7L + v4`)**: `benar_per_ch` mencapai rekor tertinggi proyek **`3.0667` kalimat Benar/chapter** (`n=83`, `zero_ch=0`, `p_wilcoxon=0.0338` vs `T5-v7L + v4 [no_fb]`), `skor_fakta` naik dari `0.5786` menjadi **`0.6446`** (`tau_std`), **`0.6691`** (`tau_high`), **`0.6964`** (`tau_strict`, **`tokoh_tertukar_pct=0.0714`**, `zero_ch=0`), dan **`0.7262`** / rata-rata per-chapter **`0.7619`** (`v5_and_v1`, `zero_ch=1`).
   - **Jalur Verifikator Murni (`T5-v6 + Manhwa-NLI v5`) tetap mencatat presisi faktual tertinggi**: `T5-v6 + v5(tau_std) [no_fb]` mencapai **`skor_fakta = 0.7373`** (`skor_fakta_ch = 0.7496`, `tokoh_tertukar_pct = 0.1186`, `zero_ch = 0`), dan `T5-v6 + v5(tau_strict)` mencapai **`skor_fakta = 0.8023`** (`benar_pct = 0.7209`, `tokoh_tertukar_pct = 0.0930`, `zero_ch = 3`).

---

## 2. Perbandingan Lintas Tahap di `rem15` (Terkalibrasi `buta_t5`)

Seluruh konfigurasi pada tabel berikut dievaluasi secara seragam menggunakan peta kalibrasi terpadu pada `rem15` (`15` chapter uji terkunci). Data bersumber langsung dari [hasil_akhir_rem15_t5.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/hasil_akhir_rem15_t5.csv) dan [hasil_t5_verif_15ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/hasil_t5_verif_15ch.csv).

| Pipeline / Konfigurasi | Tahap | `n` | `kal/ch` | `zero_ch` | `skor_fakta` (±MoE95%) | `skor_fakta_ch` | `benar/ch` | `benar%` | `salah%` | `tokoh_tertukar%` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Control v3 (+v1+fb2)` | Kontrol | 60 | 4.00 | 0 | 0.6250 (±0.1213) | 0.6515 | 1.8000 | 45.00% | 20.00% | 25.00% |
| `Control v3 (+rag_strict)` | Kontrol Ketat | 25 | 1.67 | 4 | 0.7400 (±0.1412) | 0.7955 *(ch15=0.5833)* | 0.9333 | 56.00% | 8.00% | 8.00% |
| `T5-v6 + v1` | Tahap 2 | 57 | 3.80 | 0 | 0.5965 (±0.1133) | 0.6410 | 2.0000 | 52.63% | 33.33% | 31.58% |
| `T5-v6 + v3` | Tahap 3 Fokus | 53 | 3.53 | 0 | 0.6792 (±0.1025) | 0.6402 | 2.2000 | 62.26% | 26.42% | 24.53% |
| `T5-v6 + v4 [no_fb]` | Tahap 4 Verif | 62 | 4.13 | 0 | 0.7177 (±0.0913) | 0.7280 | 2.6667 | 64.52% | 20.97% | 12.90% |
| **`T5-v6 + v5(tau_std) [no_fb]`** | **Tahap 5 Verif** | **59** | **3.93** | **0** | **0.7373** | **0.7496** | **2.6000** | **66.10%** | **18.64%** | **11.86%** |
| **`T5-v6 + v5(tau_strict)`** | **Tahap 5 Verif Ketat** | **43** | **2.87** | **3** | **0.8023** | **0.8049** | **2.0667** | **72.09%** | **11.63%** | **9.30%** |
| `T5-v7L + v4 + floor` | Tahap 4 Penuh | 70 | 4.67 | 0 | 0.5786 (±0.0931) | 0.5875 | 2.2000 | 47.14% | 31.43% | 17.14% |
| `T5-v7L + v4 [no_fb]` | Tahap 4 Penuh | 69 | 4.60 | 0 | 0.5725 (±0.0895) | 0.5875 | 2.1333 | 46.38% | 31.88% | 17.39% |
| `T5-v8L-DPO beam0 + v5 + floor` | Tahap 5 DPO `beam0` | 68 | 4.53 | 0 | 0.6544 (±0.0975) | 0.6728 | 2.4667 | 54.41% | 23.53% | 16.18% |
| **`T5-v8L-DPO MBR + v5 + floor`** | **Tahap 5 Cakupan** | **83** | **5.53** | **0** | **0.6446 (±0.0774)** | **0.6485** | **3.0667** | **55.42%** | **26.51%** | **13.25%** |
| `T5-v8L-DPO MBR + v5 [no_fb]` | Tahap 5 Cakupan | 83 | 5.53 | 0 | 0.6446 (±0.0774) | 0.6485 | 3.0667 | 55.42% | 26.51% | 13.25% |
| `T5-v8L-DPO MBR + v5 (tau_high)` | Tahap 5 Berimbang | 68 | 4.53 | 0 | 0.6691 (±0.0923) | 0.6600 | 2.6667 | 58.82% | 25.00% | 10.29% |
| **`T5-v8L-DPO MBR + v5 (tau_strict)`** | **Tahap 5 Akurat** | **56** | **3.73** | **0** | **0.6964 (±0.0868)** | **0.6956** | **2.2667** | **60.71%** | **21.43%** | **7.14%** |
| **`T5-v8L-DPO MBR + v5_and_v1`** | **Tahap 5 Presisi** | **42** | **2.80** | **1** | **0.7262 (±0.1082)** | **0.7619** | **1.8667** | **66.67%** | **21.43%** | **9.52%** |

> [!NOTE]
> **Mengapa `T5-v8L-DPO MBR + v5 (tau_std)` meloloskan `83` kalimat (`skor_fakta=0.6446`), sementara `T5-v6 + v5(tau_std)` meloloskan `59` kalimat (`skor_fakta=0.7373`)?**
> Karena DPO + 12-beam MBR meningkatkan keselarasan beam kandidat terhadap NLI v5 (`mean_v5_win` di `VAL_CHS` naik ke `0.5722`), sehingga pada chapter sulit `rem15` banyak kalimat perbatasan (`0.5258–0.5894`) ikut melampaui `tau_std` dan mengangkat hasil panen benar per chapter ke rekor tertinggi **`3.0667`/chapter** (`+0.87/ch` vs `T5-v7L`, `+0.47/ch` vs `T5-v6 + v5`). Saat ambang dinaikkan ke `tau_strict=0.6579`, `T5-v8L-DPO MBR` menyingkirkan kasus abu-abu tersebut menjadi `56` kalimat (`zero_ch=0`) dengan `tokoh_tertukar` turun hingga **`7.14%`** (terendah di antara seluruh pipeline tanpa `zero_ch > 0`).

---

## 3. Langkah 1: Perluasan Data Otomatis & Penambangan *On-Policy*

Skrip [siapkan_data_nli_v5.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/siapkan_data_nli_v5.py) membangun korpus NLI v5 ([data_nli_v5.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/data_nli_v5.json), `8.98 MB`) serta membangkitkan `916` unit kandidat 6-beam `T5-v7-Large` dari `171` chapter latih aman ([kandidat_latih_v7.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/kandidat_latih_v7.json), `2.99 MB`, `314.4s`):
- **Konteks Lintas-Unit**: panjang premis NLI v5 diperluas ke `max_prem_v5=380` token dengan menyisipkan dialog pengait dari unit sebelumnya `unit k-1` (`max_prev_v5=90` token) + penekanan nama tokoh, mengatasi kegagalan referen antar-unit seperti pronomina atau lawan bicara yang tidak disebutkan ulang di unit `k`.
- **Komposisi Data Latih (`train = 14.858`, `0` kebocoran `REM15` / `CADANGAN8`)**:
  - `L1_gold`: `2.323` contoh positif emas.
  - `L2_syn`: `8.418` negatif sintetis terarah: `syn_actor_swap=2.155`, `syn_overgen=1.869`, `syn_self_other=1.249`, `syn_recipient_swap=901`, `syn_unk_to_main=767`, `syn_cross_unit=671`, **`syn_converse_dir=547`** (kelas baru pembalikan kata kerja berbalas seperti memukul vs dipukul, memberi vs menerima), `syn_mode_or_dir=259`.
  - `L3_oof`: `2.664` contoh dari `169` chapter, termasuk **+1.449 *hard negative on-policy*** yang ditambang langsung dari kesalahan beam `T5-v7-Large`.
  - `L4_real`: diperluas ~4x menjadi **`1.453` contoh nyata** lintas `34` chapter aman dengan memetakan ulang berkas historis non-uji aman (`+1.064` contoh baru), setelah menggugurkan `21` konflik ekstrem dan `11` pasangan dengan kemiripan `<0.42`.
- **Set Validasi**: `val_syn = 196 pos + 747 neg` (termasuk `val_chs_hard = 401` yang identik secara komposisi dengan Tahap 4, plus `val_converse_hard = 246`), `val_oof = 67`, dan `val_uji = 126` (`v5 = 95`).

---

## 4. Langkah 2: *Manhwa-NLI v5* & Penguncian `v5_super_ens`

Skrip [latih_manhwa_nli_v5.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/latih_manhwa_nli_v5.py) melatih 2 arsitektur **ordinal 3-kelas (`SALAH=0, SEBAGIAN=1, BENAR=2`)** dengan pengubah label `alpha` dan kalibrasi suhu pada `val_oof + val_uji`, lalu membandingkannya melawan seluruh model v1/v3/v4 di [val_benchmark_t5.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/val_benchmark_t5.csv) dan mengunci pemenangnya di [config_terkunci_t5.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/config_terkunci_t5.json).

### 4.1 Benchmark Validasi Model & Ansambel ([val_benchmark_t5.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/val_benchmark_t5.csv))

| Model / Ansambel | `auc_uji_all_ben_u` | `auc_uji_v5_ns_u` | `auc_uji_v5_ben_u` | `auc_val_chs_hard` | `auc_val_converse_hard` | `sel_score` | Catatan Kalibrasi |
|---|---:|---:|---:|---:|---:|---:|---|
| `v1_unit_asli` | 0.7953 | 0.7111 | 0.7585 | 0.7300 | 0.5556 | 0.7332 | Baseline Tahap 2 |
| `v3_rob_focused` | 0.8500 | 0.6641 | 0.8518 | 0.8499 | 0.5549 | 0.7886 | Tahap 3 (`ep=3, T=1.8028`) |
| `v4_mdeb_2m7` | 0.8305 | 0.7085 | 0.8075 | 0.8799 | 0.6232 | 0.7986 | Tahap 4 (`ep=5, T=3.5054`) |
| `v4_bge_m3` | 0.8744 | 0.7524 | 0.8638 | 0.8958 | 0.6431 | 0.8373 | Tahap 4 (`ep=3, T=2.8491`) |
| `v4_ens_3` | 0.8912 | 0.7362 | 0.8753 | 0.9074 | 0.6318 | 0.8396 | Pemenang Tahap 4 |
| [manhwa_nli_v5_mdeb_2m7](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/model/manhwa_nli_v5_mdeb_2m7) | 0.8742 | 0.7508 | 0.8652 | 0.8688 | 0.8978 | 0.8283 | `ep=3, T=1.8533, alpha=0.0, NLL 0.8633->0.7667` |
| [manhwa_nli_v5_bge_m3](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/model/manhwa_nli_v5_bge_m3) | 0.9089 | 0.7382 | 0.8943 | 0.8894 | **0.9405** | 0.8406 | `ep=4, T=2.1442, alpha=0.6, NLL 0.9490->0.7609` |
| `v5_ens_2` (`0.55*v5_bge + 0.45*v5_mdeb`) | 0.9192 | 0.7633 | **0.9086** | 0.8991 | 0.9359 | 0.8570 | Ansambel v5 murni |
| `v5_ens_4` (`v5 + v4`) | 0.9125 | **0.7654** | 0.9007 | 0.9085 | 0.8977 | 0.8582 | Lintas-generasi v5+v4 |
| **`v5_super_ens`** (`0.35*v5_bge + 0.20*v5_mdeb + 0.25*v4_bge + 0.10*v4_mdeb + 0.10*v3`) | **0.9198** | 0.7628 | 0.9072 | **0.9114** | 0.8873 | **0.8605** | **Pemenang terkunci** |

Ambang `VAL_UJI_10 (v5)` yang terkunci pada `v5_super_ens`:
- `tau_floor = 0.4160` (`n=62/95`, `10/10 ch`, `skor_fakta=0.7097`, `benar=59.68%`)
- `tau_std = 0.5258` (`n=43/95`, `10/10 ch`, `skor_fakta=0.7907`, `benar=72.09%`)
- `tau_high = 0.5894` (`n=33/95`, `10/10 ch`, `skor_fakta=0.8485`, `benar=81.82%`)
- `tau_strict = 0.6579` (`n=27/95`, `10/10 ch`, `skor_fakta=0.9259`, `benar=88.89%`)

### 4.2 Bake-Off `rem15` & Audit 18 False Positive `v1`

Pada subset `t2_lolos_v5` (`n=160` di [auc_v5_tahap5.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/auc_v5_tahap5.csv)), `v5_super_ens` mencatat `ROC-AUC = 0.8020` (`PR-AUC = 0.7238`) untuk target `Benar` dan **`0.7612` (`PR-AUC = 0.7858`)** untuk target `Non-Salah` (mengungguli `v1_unit` `0.6631` sebesar `+0.0981` dan `v3_rob_focused` `0.6625` sebesar `+0.0987`, `p_boot = 0.0064`). Pada `ctrl_v3_102`, `v5_bge_m3` / `v5_ens_4` membedakan `Benar` dengan `ROC-AUC = 0.8337 / 0.8416` (`v5_super_ens = 0.8299`, vs `v4_ens_3 = 0.7900`).

Pada [audit_fp_v1_18_t5.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/audit_fp_v1_18_t5.csv) (`18` kalimat lolos `v1 >= 0.97` yang ternyata salah/sebagian salah), `v5_super_ens` berhasil menolak **`10/18` di `tau_std`** dan **`11/18` di `tau_strict`**:
- `ch189-T04` (`Salah`, `Tokoh tertukar`, `v1_cl=0.9738` vs **`v5_win=0.1162`**): `"설효림은 지수원에게 문자를 보여 줄 필요가 없다고 말한다."` — *Terjemahan: "Seol Hyo-rim mengatakan kepada Ji Su-won bahwa tidak perlu memperlihatkan pesan teks itu."* (Salah: yang berpikir tidak perlu memperlihatkan SMS adalah Ji Su-won, bukan dikatakan oleh Seol Hyo-rim).
- `ch191-T12` (`Salah`, `Tokoh tertukar`, `v1_cl=0.9765` vs **`v5_win=0.1392`**): `"지수원은 자신의 남자친구가 설효림의 남친인 것을 웃긴다."` — *Terjemahan: "Ji Su-won menertawakan fakta bahwa pacarnya adalah pacar Seol Hyo-rim."* (Salah: pihak yang menertawakan adalah Ma Han-gyeol, bukan Ji Su-won).
- `ch171-T03` (`Salah`, `Tokoh tertukar`, `v1_cl=0.9754` vs **`v5_win=0.0893`**): `"김인섭은 자신의 성격이 털털하다고 말한다."` — *Terjemahan: "Kim In-seop mengatakan bahwa sifat dirinya sendiri santai/blak-blakan."* (Salah: yang dibicarakan adalah sifat gadis yang ditaksir Kim In-seop, bukan dirinya sendiri).
- Kasus yang masih terlewat (`tolak=False`): contohnya `ch196-T12` (`v5_win=0.8276`), yaitu jebakan salah ketik OCR pada dialog `"밟아야"` (*menginjak*) yang terbaca `"밝아야"` (*mengungkap/menerangi*) pada `"최진우는 문제를 일으킨 사람들을 직접 밝히면 속이 풀릴 것 같다고 말한다."` (*Terjemahan: "Choi Jin-woo mengatakan perasaannya baru akan lega jika langsung mengungkap orang-orang yang membuat masalah."*).

---

## 5. Langkah 3: Post-Training `T5-v8-Large-DPO` ([latih_t5_v8_dpo.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/latih_t5_v8_dpo.py))

1. **Diagnosis & Perbaikan Kegagalan Percobaan Pertama**:
   - Pada rancangan awal (`lr=5e-5` dan `2.5e-5`, `seq_sum_logprob`, `BETA=0.15`, `SFT_WEIGHT=0.35`, serta tanpa memadamkan `dropout_rate=0.15` pada `model/t5_v7_large_s0/config.json`), dua masalah terjadi sekaligus: (a) policy dan reference `disable_adapter()` memakai mask dropout 15% yang berbeda saat mode latih sehingga `loss_dpo` berderau (`0.9479 > ln(2)`); dan (b) `607/752 (80.7%)` pasangan memakai `gold` panjang (`3.13` kalimat / `91.4` karakter) vs `beam_lose` pendek (`2.24` kalimat / `65.3` karakter) sehingga `seq_sum_logprob` memicu eksploitasi panjang kalimat (`n_sent` meledak dari `99` menjadi `153–199` dan `gen_sel` jatuh ke `0.4837–0.5222`).
   - Revisi diterapkan dengan: (a) menormalkan log-probabilitas per token (`seq_mean_logprob`); (b) mematikan seluruh dropout saat DPO (`cfg_t5.dropout_rate=0.0`, `lora_dropout=0.0`, diverifikasi smoke test step-0 `abs(l_dpo - ln(2)) < 1e-3`, `loss=0.8373`, `peak_vram=4.57 GB`); dan (c) merekonstruksi [dpo_pairs_v8.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/dpo_pairs_v8.json) menjadi **`796` pasangan panjang-setara** (`mean_char W=45.7` vs `L=45.5`, **`ratio=1.0042`**, **`mean_sent W=1.59` vs `L=1.59`**), terdiri atas `250` pasangan *on-policy* (`112` `on_policy_minpair::syn_minpair`, `84` `on_policy_minpair::beam_minpair`, `54` `on_policy_beam_pair::beam_lose`) dan `546` pasangan ringkas sejajar (`454` `gold_concise_minpair::beam_minpair`, `92` `gold_concise_minpair::syn_minpair`).

2. **Progres Pelatihan `T5-v8-Large-DPO` (`lr=1.5e-5, beta=2.5, sft=0.10, ACCUM=8`, [log_latih_t5_v8_dpo.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/log_latih_t5_v8_dpo.csv) & [log_dpo.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/model/t5_v8_large_dpo/log_dpo.json))**:

| Epoch | `loss_tot` | `loss_dpo` | `loss_sft` | `reward_acc` | `n_sent` | `lolos_v5%` | `compound%` | `subj_match%` | `sim_gold` | `rouge_l_f1` | `mean_v5_win` | `gen_sel` | Disimpan |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 (`T5-v7-Large`) | — | — | — | — | 99 | 76.77% | 1.01% | 61.62% | 0.6729 | 0.4836 | 0.5047 | 0.6186 | Baseline |
| **1** | **0.7570** | **0.6676** | **0.8934** | **0.6269** | **98** | **83.67%** | **0.00%** | **65.31%** | **0.6803** | **0.4948** | **0.5219** | **0.6507** | **Ya (Terbaik)** |
| 2 | 0.6766 | 0.5836 | 0.9296 | 0.7513 | 104 | 75.00% | 0.96% | 60.58% | 0.6706 | 0.4745 | 0.5212 | 0.6183 | Tidak |
| 3 | 0.6837 | 0.5875 | 0.9625 | 0.7412 | 105 | 80.95% | 0.95% | 60.00% | 0.6691 | 0.4699 | 0.5153 | 0.6267 | Tidak |

Model LoRA terbaik pada Epoch 1 digabung utuh ke [model/t5_v8_large_dpo](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/model/t5_v8_large_dpo) (dengan pemulihan `dropout_rate=0.15` dan `use_cache=True`).

---

## 6. Langkah 4: Dekoding 12-Beam MBR, Evaluasi Buta `buta_t5`, Uji Statistik, & Bedah `ch173`

### 6.1 Benchmark Generator di `VAL_CHS` (63 Unit, [benchmark_gen_val_chs_t5.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/benchmark_gen_val_chs_t5.csv))

| Generator | Seleksi Beam | `n` | `kal/unit` | `lolos_v5%` | `compound%` | `exact_subj_match%` | `sim_gold` | `rouge_l_f1` | `mean_v4_win` | `mean_v5_win` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T5-v6-Base` | `beam0_6b` | 139 | 2.206 | 69.06% | 2.88% | 56.83% | 0.6231 | 0.4338 | 0.5027 | 0.4577 |
| `T5-v6-Base` | `v4_rerank_6b` | 135 | 2.143 | 74.07% | 2.22% | 57.04% | 0.6119 | 0.4326 | 0.5303 | 0.4823 |
| `T5-v7-Large` | `beam0_6b` | 104 | 1.651 | 72.12% | 0.00% | 56.73% | 0.6578 | 0.4664 | 0.5232 | 0.4807 |
| `T5-v7-Large` | `v4_rerank_6b` | 98 | 1.556 | 76.53% | 1.02% | 62.24% | 0.6691 | 0.4810 | 0.5473 | 0.5061 |
| `T5-v7-Large` | `v5_rerank_6b` | 99 | 1.571 | 76.77% | 1.01% | 61.62% | 0.6729 | 0.4836 | 0.5389 | 0.5047 |
| `T5-v8-Large-DPO` | `beam0_6b` | 97 | 1.540 | 77.32% | 0.00% | 61.86% | 0.6673 | 0.4803 | 0.5419 | 0.4883 |
| `T5-v8-Large-DPO` | `v5_rerank_6b` | 92 | 1.460 | 81.52% | 0.00% | **66.30%** | **0.6815** | **0.4903** | 0.5780 | 0.5280 |
| **`T5-v8-Large-DPO`** | **`mbr_12b_v5`** | **96** | **1.524** | **91.67%** | **1.04%** | **65.62%** | **0.6785** | **0.4701** | **0.6081** | **0.5722** |

Pada `rem15`, seleksi 12-beam MBR `v5_super_ens` memilih kandidat non-beam-0 pada **`53 / 84 (63.1%)`** unit.

### 6.2 Evaluasi Buta Terisolasi `buta_t5` & Kalibrasi 20 Jangkar ([audit_jangkar_t5.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/audit_jangkar_t5.csv))

Lembar penilaian buta [buta_t5/lembar.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/buta_t5/lembar.csv) berisi **`191` kalimat** (`171` kalimat baru + `20` jangkar acak dari `buta_t2`), diterbitkan sebelum [buta_t5/kunci.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/buta_t5/kunci.csv) dibuat, lalu dinilai secara terisolasi lewat [bantu_nilai_t5.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/bantu_nilai_t5.py) oleh dua subagen **LLM judge** paralel (`ch146–ch182` dan `ch184–ch216`) yang hanya membaca `lembar.csv` dan `data/dialog.csv` -> [buta_t5/penilaian.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/buta_t5/penilaian.csv) (`Benar=78`, `Sebagian salah=44`, `Salah=69`) -> digabungkan ke [kalimat_dinilai_t5_15ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/buta_t5/kalimat_dinilai_t5_15ch.csv).
- **Hasil Audit 20 Jangkar vs `buta_t2`**: **`exact = 85.0%`** (`17/20` persis sama), **`Cohen's Kappa = 0.7753`** (lulus `>= 0.50`), `mean_t2 = 0.5250` vs `mean_t5 = 0.4500`, **`delta_skor = -0.0750`** (lulus `|delta| <= 0.15`; 3 selisih justru lebih ketat di `buta_t5`, mis. `ch182-Q02` `"지수원는 남자 집에서..."` [*Ji Su-won membatin soal canggung berada di rumah laki-laki*] dinilai `Salah` alih-alih `Sebagian salah` karena bertukar gender rumah perempuan -> laki-laki).

### 6.3 Uji Statistik Berpasangan Wilcoxon + Bootstrap 5000x + Koreksi Holm

Dari [uji_statistik_akhir_t5.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/uji_statistik_akhir_t5.csv) dan [uji_statistik_t5_verif.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/uji_statistik_t5_verif.csv):
- **`T5-v8L-DPO MBR + v5 [no_fb]` vs `Control v3 (+v1+fb2)`**: `benar_per_ch` naik **`+1.2667/ch`** (`3.0667 vs 1.8000`, menang `10/15` kalah `3/15`, CI `[+0.4667, +2.0667]`, **`p_wilcoxon = 0.0128`**, **`p_holm = 0.0368`**).
- **`T5-v8L-DPO MBR + v5 (tau_strict)` vs `Control v3 (+rag_strict)`**: `benar_per_ch` naik **`+1.3333/ch`** (`2.2667 vs 0.9333`, menang `10/15` kalah `2/15`, CI `[+0.5333, +2.1333]`, **`p_wilcoxon = 0.0123`**, **`p_holm = 0.0368`**) dengan `zero_ch = 0` vs `4`.
- **`T5-v8L-DPO MBR + v5 [no_fb]` vs `T5-v7L + v4 [no_fb] (Tahap 4 penuh)`**: `benar_per_ch` naik **`+0.9333/ch`** (`3.0667 vs 2.1333`, menang `9/15` kalah `2/15`, CI `[+0.2000, +1.6000]`, **`p_wilcoxon = 0.0338`**, `p_holm = 0.0676`); `skor_fakta_ch` naik `+0.0610` (`0.6485 vs 0.5875`).
- **`T5-v8L-DPO MBR + v5 [no_fb]` vs `T5-v6 + v1 (Tahap 2)`**: `benar_per_ch` naik **`+1.0667/ch`** (`p_wilcoxon = 0.0392`, `p_holm = 0.0784`); `tokoh_tertukar_pct` turun `-0.1346` (`0.1467 vs 0.2813`).
- **Verifikator Murni (`T5-v6 + v5(tau_std) [no_fb]`)**: menurunkan `tokoh_tertukar_pct` sebesar `-0.1398` vs `Control v3 (+v1+fb2)` (`0.1170 vs 0.2568`, **`p_wilcoxon = 0.0282`**, `p_holm = 0.0846`) serta menurunkan `salah_pct` (`-0.1188`, `p_wilcoxon = 0.0407`) dan `tokoh_tertukar_pct` (`-0.1347`, `p_wilcoxon = 0.0422`) vs `Tahap 3 Fokus`.

### 6.4 Bedah Kualitatif `ch173` ([perbandingan_ch173_t5.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap5/perbandingan_ch173_t5.csv))

- `T5-v8L-DPO MBR + v5` (Unit 1, `pos=0`, `Benar`, `v5_win=0.6795`):
  - `"설효림은 지수원에게 집에 아빠가 안 계셔서 설민수와 둘이 살고 있다고 설명한다."`
  - *Terjemahan: "Seol Hyo-rim menjelaskan kepada Ji Su-won bahwa di rumah tidak ada ayah sehingga ia tinggal berdua bersama Seol Min-su."* — Fakta, pelaku, penerima, dan alasan sepenuhnya akurat sesuai panel 0–10.
- `T5-v8L-DPO MBR + v5` (Unit 4, `pos=1`, `Benar`, `v5_win=0.5626`):
  - `"아이들은 설민수에게 소리친다."`
  - *Terjemahan: "Anak-anak itu berteriak kepada Seol Min-su."* — Akurat sesuai panel 56, 62, dan 66.
- `T5-v8L-DPO MBR + v5` (Unit 5, `pos=0`, `Benar`, `v5_win=0.6228`):
  - `"설민수 아빠는 설민수에게 앞으로 싸움을 하지 말라고 경고한다."`
  - *Terjemahan: "Ayah Seol Min-su memperingatkan Seol Min-su agar ke depannya tidak berkelahi lagi."* — Akurat sesuai panel 68.
- Perbaikan penting dibanding `T5-v7L + v4`: pada Unit 2 (`pos=0`), `T5-v7L + v4` menghasilkan kalimat salah `"지수원은 설효림의 말을 속으로 떠올린다."` (*"Ji Su-won teringat kembali ucapan Seol Hyo-rim"* — padahal Ji Su-won bereaksi langsung saat mendengarkan, `Salah`), sedangkan kalimat keliru tersebut tidak muncul pada keluaran `T5-v8L-DPO MBR + v5` di `ch173`.
- Sisa kesalahan yang perlu dicatat pada `T5-v8L-DPO MBR + v5` di `ch173`:
  - Unit 3, `pos=1` (`Salah`, `Tokoh tertukar`, `v5_win=0.6017`): `"설효림은 설민수에게 김치볶음밥을 해 달라고 부탁한다."` (*Terjemahan: "Seol Hyo-rim meminta Seol Min-su untuk membuatkan nasi goreng kimchi"* — padahal pada panel 39–40 ia meminta ayahnya, bukan Seol Min-su).
  - Unit 4, `pos=0` (`Salah`, `Kejadian dikarang`, `v5_win=0.5590`): `"설민수는 아이들에게 지도를 쓰지 말라고 말한다."` (*Terjemahan: "Seol Min-su mengatakan kepada anak-anak agar tidak memakai peta/trik curang"* — padahal dialek slang `"지도 쓰라고 해"` berarti menyuruh lawan ikut memakai `"자기도"`, bukan melarang memakai peta).

---

## 7. Kesimpulan & Rekomendasi Mode Operasional

Tahap 5 membuktikan bahwa tanpa satu pun data label manual baru, aturan veto tambahan, maupun LLM di jalur inferensi, perbaikan terpadu **data *on-policy* + konteks lintas-unit + negatif berbalas (`Manhwa-NLI v5`) + DPO ternormalisasi (`T5-v8-Large-DPO`) + 12-beam MBR** menghasilkan lompatan nyata:
1. **Untuk Cakupan Maksimal Tanpa Chapter Kosong (`0` `zero_ch`)**: gunakan **`T5-v8-Large-DPO + 12-beam MBR + v5_super_ens(tau_high / tau_strict)`** — menghasilkan **`2.67` kalimat Benar/chapter** (`skor_fakta=0.6691`, `tokoh_tertukar=10.29%`) di `tau_high`, atau menekan **`tokoh_tertukar` ke titik terendah `7.14%`** (`skor_fakta=0.6964`, `2.27 Benar/ch`, `zero_ch=0`) di `tau_strict`. Jika membutuhkan panen maksimal (`3.07 Benar/ch`), gunakan `tau_std` (`skor_fakta=0.6446`, mengungguli Tahap 4 penuh `+0.93 Benar/ch`).
2. **Untuk Presisi Faktual Tertinggi**: gunakan **`T5-v6 + Manhwa-NLI v5(tau_std) [no_fb]`** (`skor_fakta=0.7373`, `zero_ch=0`, `tokoh_tertukar=11.86%`) atau **`T5-v8L-DPO MBR + v5_and_v1`** (`skor_fakta=0.7262`, macro `0.7619`, `zero_ch=1`), dan **`T5-v6 + v5(tau_strict)`** bila toleran terhadap `3/15` chapter kosong (`skor_fakta=0.8023`, `benar=72.09%`, `tokoh_tertukar=9.30%`).

*(Rujukan utama: [CATATAN_TAHAP4.md](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/CATATAN_TAHAP4.md), seluruh artefak di `evaluasi_manusia/opsi_c_tahap5/`, serta `CADANGAN8` tetap belum pernah disentuh untuk penjagaan evaluasi akhir independen.)*
