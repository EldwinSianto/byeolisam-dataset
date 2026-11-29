# Uji Resep Pelatihan Non-LLM Terbaik (B + C) pada T5 Base + Filter/Reranker KLUE-NLI

Laporan ini mencatat eksperimen implementasi resep pelatihan non-LLM terbaik pada model ringkasan **T5 base 275M** (`dudcjs2779/dialogue-summarization-T5`), yaitu kombinasi pembersihan input (`bersih_gabung`) + pelatihan ulang anti-hafalan & anti-tertukar tokoh (**B + C**) serta pengujian verifier kecil non-LLM `Huffon/klue-roberta-base-nli` (**KLUE-NLI**) sebagai **filter** vs **beam reranker**.

> [!IMPORTANT]
> **Keterangan kejujuran & cakupan evaluasi (`SERAH_TERIMA.md`)**
> 1. Penilaian fakta buta di [buta_bc/](buta_bc/) dilakukan oleh **penilai LLM (bukan manusia)** dalam keadaan buta (sumber kalimat disamarkan dan diacak, kunci baru dibuka lewat [analisis_bc.py](analisis_bc.py) setelah semua 209 kalimat unik selesai dinilai).
> 2. Seluruh eksperimen ini hanya berjalan pada **set setel (`ch001–ch016`)** (16 chapter otomatis, 6 chapter penilaian fakta buta: `ch001, ch004, ch007, ch010, ch013, ch016`). **26 chapter uji resmi** di `evaluasi_manusia/kunci.csv` maupun model utama di `model/t5_806_s0` dan `model/t5L_teks_806_s0` **tidak disentuh**.
> 3. Tidak ada LLM generatif besar yang dipakai sebagai peringkas ataupun komponen model inferensi.

---

## 1. Putusan Singkat (TL;DR)

1. **Resep pelatihan B + C meningkatkan T5 base 275M secara drastis:**
   Pada penilaian fakta buta 6 chapter (**penilai LLM bukan manusia**), `t5_bc_beam` (hasil latih baru dengan `beam 0`, tanpa reranker) melompat jauh dibanding `t5_base_lama` (`model/t5_806_s0`):
   - **Semua kalimat (`semua`)**: skor fakta naik **`0.352 -> 0.500`** (per chapter `0.343 -> 0.487`, menang `5/6` chapter), kalimat salah turun **`52.5% -> 30.6%`**, kesalahan **Tokoh tertukar** turun **`54.1% -> 40.3%`**, dan jumlah kalimat benar bertambah (`2.333 -> 3.167` per ch).
   - **Setelah filter `cek_atribusi` (`+ cek`)**: skor fakta naik **`0.452 -> 0.583`** (menyamai `kobart_asli` `0.583`), **Tokoh tertukar** turun **`47.6% -> 28.6%`**.
   - **Setelah `+ cek + nli` (`p_contra < 0.5`)**: **`t5_bc_beam + cek + nli` mencapai skor fakta tertinggi `0.632`** (per ch `0.617`), dengan tingkat kesalahan fatal terendah (**`18.4%`**, vs `kobart_asli + cek + nli` `29.8%` dan `t5_base_lama + cek + nli` `38.5%`), serta menghasilkan **hampir 2× lebih banyak ringkasan benar yang bukan salinan dialog** (`2.833` vs `1.500` kal/ch pada KoBART).
   - Catatan jujur: pada ukuran sampel `n=6` chapter, sebagian besar selisih antar-metode belum mencapai signifikansi Wilcoxon `p < 0.05` (mis. `t5_bc_beam` vs `t5_base_lama` pada `Tokoh tertukar` `+ cek + nli`: `p = 0.062`, turun di `5/6` chapter), sedangkan keunggulan `t5_bc_rerank` atas `kobart_asli` di `benar_non_salinan` (`semua`) signifikan (`3.167` vs `1.500`, menang `6/6`, `p = 0.031`). KoBART tetap unggul di total kalimat `Benar` mentah (`3.833` vs `2.833` per ch) dan lebih sedikit `Tokoh tertukar` (`17.0%` vs `26.3%` di `+ cek + nli`) terutama karena `43.8%–44.7%` keluarannya adalah `Salinan dialog` langsung.
2. **Temuan penting tentang `KLUE-NLI`: BAGUS sebagai *filter* pasca-generasi, BURUK sebagai *beam reranker*:**
   - Sebagai **filter (`p_contra < 0.5` setelah `cek_atribusi`)**: pada `t5_bc_beam + cek`, membuang **4 kalimat** yang mayoritas salah/tertukar tanpa mengorbankan satu pun kalimat `Benar` (`benar_per_ch` tetap `2.833`), mengangkat skor fakta `0.583 -> 0.632`. Pada gabungan seluruh kalimat T5 yang lolos `+ cek` (`N=131`), bucket `Entail>=0.5` (`n=13`) mencatat akurasi fakta **`0.923`** (`84.6% Benar`, **`0.0% Salah`**), sementara `Contra>=0.5` (`n=10`) hanya **`0.250`** (`60.0% Salah`).
   - Sebagai **beam reranker (`t5_bc_rerank`)**: justru **menurunkan kualitas fakta** dibanding `beam 0` (`+ cek`: `0.583 -> 0.532`; `+ cek + nli`: `0.632 -> 0.545`). Penyebabnya adalah *proxy hacking* terhadap bonus `+0.5 * lolos_cek` di skor reranker: reranker sering memilih beam cadangan (`70.1%` unit di 16 ch) hanya agar variasi kalimatnya kebetulan **lolos heuristik `cek_atribusi`** dan **lolos NLI** padahal faktanya tetap salah/tertukar tokoh.

---

## 2. Resep Pelatihan B + C & Dinamika Epoch 0–7

Skrip pelatihan ada di [latih_bc.py](latih_bc.py) dan checkpoint terbaik disimpan ke `model/t5_bc_s0/`. Komponen yang diterapkan bersama:
1. **Penyelarasan Input (`bersih_gabung`)**: membuang balon suara/onomatope/tanda baca murni (`RE_PURE_NOISE`) dan menggabung balon berurutan dari pembicara + tipe yang sama (kecuali `Unknown`), diterapkan identik saat train, validasi, dan inferensi.
2. **Batchim-matched Entity Swapping (`P_SWAP = 0.8`)**: setiap epoch, nama tokoh pada pasangan *(dialog, ringkasan acuan)* diacak ke tokoh sintetis acak yang **disjoint** dari seluruh daftar tokoh `Byeolisam` dan cocok panjang karakter (2 vs 3 suku kata) serta status *batchim* huruf terakhirnya agar partikel Korea (`은/는`, `이/가`, `을/를`, `과/와`, `에게`) tetap gramatikal dan model tidak bisa menghafal peran tetap tokoh (mis. Suwon = selalu korban/protagonis).
3. **Contrastive Speaker-Swap Hard-Negative Margin Loss (`CON_WEIGHT = 0.5, CON_MARGIN = 0.25, CON_TEMP = 2.0`)**: memaksa log-probabilitas panjang-ternormalisasi pada ringkasan asli lebih tinggi minimal `0.25` dibanding versi ringkasan dengan pasangan tokoh ditukar (`y_swap`, memakai penukar nama dua arah berbasis pola batas kata/partikel di unit bertokoh >= 2).
4. **Pemisahan Validasi & Regularisasi**: `743` unit latih (`aug = 0.05` dari `151` chapter non-terlarang) dan `63` unit validasi pada **12 chapter tersebar** (`ch017, ch041, ch042, ch066, ch094, ch114, ch117, ch142, ch163, ch178, ch206, ch217`) agar distribusi tokoh beragam; `dropout_rate = 0.15`, `label_smoothing = 0.1`, `AdamW(lr=5e-5, weight_decay=0.05)`, *cosine schedule*, dan *early stopping* (`patience = 3`) memantau rata-rata `val_loss_gab = (val_loss_orig + val_loss_swap) / 2` (di mana `val_loss_swap` dievaluasi pada input & label acuan yang tokohnya ditukar secara konsisten).

Hasil pelatihan ([log_latih_bc.csv](log_latih_bc.csv), total 469,6 detik untuk 7 epoch pada GPU CUDA):

| Epoch | `loss_latih` | `loss_ce` | `loss_con` | `val_loss_orig` | `val_loss_swap` | `val_loss_gab` | `val_acc_orig` | `val_acc_swap` | `margin_orig` | `margin_swap` | Disimpan |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0 | — | — | — | 1.9359 | 1.9554 | 1.9456 | 0.7667 | 0.8667 | 0.1128 | 0.1169 | — |
| 1 | 3.9944 | 3.5542 | 0.8803 | 1.6362 | 1.6795 | 1.6578 | 0.9167 | 0.8667 | 0.1698 | 0.1552 | Ya |
| 2 | 3.5462 | 3.1488 | 0.7948 | 1.5326 | 1.5904 | 1.5615 | 0.9000 | 0.8667 | 0.2584 | 0.2177 | Ya |
| 3 | 3.3583 | 3.0058 | 0.7049 | 1.5241 | 1.5788 | 1.5514 | 0.9000 | 0.8833 | 0.3784 | 0.3251 | Ya |
| **4** | **3.2068** | **2.9052** | **0.6032** | **1.5120** | 1.5642 | **1.5381** | **0.9167** | 0.8833 | 0.6190 | 0.5715 | **Ya (Terbaik)** |
| 5 | 3.0990 | 2.8459 | 0.5062 | 1.5353 | **1.5624** | 1.5488 | 0.9000 | 0.8833 | 1.0228 | 0.9057 | Tidak |
| 6 | 3.0176 | 2.7965 | 0.4422 | 1.5762 | 1.5978 | 1.5870 | 0.8833 | **0.9167** | 1.3195 | 1.1834 | Tidak |
| 7 | 2.9637 | 2.7506 | 0.4261 | 1.6097 | 1.6274 | 1.6186 | 0.8333 | 0.8500 | 1.4135 | 1.2417 | Tidak (Stop) |

**Catatan pelatihan:**
- `loss_con` turun mulus dari `0.8803` -> `0.4261` dan akurasi diskriminasi *speaker-swap* validasi naik dari `76.7%` menjadi **`91.7%`** (`val_acc_orig` di Epoch 4) serta tetap kuat saat semua tokoh ditukar (`88.3%` di Epoch 4, `91.7%` di Epoch 6), membuktikan model benar-benar belajar membaca siapa pembicara di input alih-alih menghafal nama `Byeolisam`.
- `val_loss_gab` mencapai minimum pada **Epoch 4 (`1.5381`)** sebelum naik akibat overfitting ringan pada Epoch 5–7, sehingga checkpoint Epoch 4 dipilih otomatis oleh *early stopping*.

---

## 3. Metrik Otomatis 16 Chapter Set Setel (`ch001–ch016`)

Skrip [evaluasi_bc.py](evaluasi_bc.py) mengevaluasi seluruh 16 chapter set setel ([hasil_otomatis_bc.csv](hasil_otomatis_bc.csv)):

| Metode | Saring | `kal/ch` | `verifikasi/ch` | `lolos_dr_yg_dicek` | `mean_p_entail` | `mean_p_contra` | `contra>=0.5` | `nama_asing` | `rouge1_kal` | `rougeL_kal` | `sim_kal` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kobart_asli` | `semua` | 7.938 | 4.313 | 0.737 | 0.275 | 0.114 | 11.4% | 0.000 | 0.137 | 0.111 | 0.070 |
| `t5_base_lama` | `semua` | 9.438 | 4.938 | 0.620 | 0.073 | 0.061 | 5.7% | 0.005 | 0.173 | 0.131 | 0.100 |
| `t5_bc_beam` | `semua` | 9.125 | 5.000 | 0.622 | 0.087 | 0.092 | 7.9% | 0.000 | 0.162 | 0.111 | 0.093 |
| `t5_bc_rerank` | `semua` | 9.313 | 5.563 | 0.689 | 0.117 | 0.059 | 5.1% | 0.000 | 0.159 | 0.110 | 0.091 |
| `kobart_asli` | `+ cek` | 5.875 | 4.313 | 0.737 | 0.289 | 0.085 | 6.5% | 0.000 | 0.138 | 0.106 | 0.076 |
| `t5_base_lama` | `+ cek` | 6.250 | 4.938 | 0.620 | 0.072 | 0.062 | 5.3% | 0.004 | 0.153 | 0.113 | 0.096 |
| `t5_bc_beam` | `+ cek` | 5.938 | 5.000 | 0.622 | 0.064 | 0.093 | 8.8% | 0.000 | 0.148 | 0.101 | 0.089 |
| `t5_bc_rerank` | `+ cek` | 6.625 | 5.563 | 0.689 | 0.092 | 0.072 | 7.0% | 0.000 | 0.142 | 0.099 | 0.089 |
| `kobart_asli` | `+ cek + nli` | 5.500 | 4.313 | 0.737 | 0.307 | 0.027 | 0.0% | 0.000 | 0.133 | 0.099 | 0.079 |
| `t5_base_lama` | `+ cek + nli` | 5.875 | 4.938 | 0.620 | 0.075 | 0.014 | 0.0% | 0.005 | 0.154 | 0.111 | 0.100 |
| `t5_bc_beam` | `+ cek + nli` | 5.438 | 5.000 | 0.622 | 0.068 | 0.013 | 0.0% | 0.000 | 0.139 | 0.095 | 0.083 |
| `t5_bc_rerank` | `+ cek + nli` | 6.250 | 5.563 | 0.689 | 0.094 | 0.010 | 0.0% | 0.000 | 0.134 | 0.095 | 0.081 |

**Peringatan tentang metrik otomatis:**
- Pada metrik otomatis, `t5_bc_beam` bahkan terlihat *lebih rendah* daripada `t5_base_lama` di `rougeL_kal` (`0.111` vs `0.131`), dan `t5_bc_rerank` terlihat lebih unggul di `lolos_dr_yg_dicek` (`0.689` vs `0.622`).
- Namun begitu dinilai faktanya secara buta di bawah, **kedua metrik otomatis itu terbukti menipu**: `t5_bc_beam` justru melonjak tajam di kebenaran fakta atas `t5_base_lama`, sementara `t5_bc_rerank` malah memburuk dibanding `t5_bc_beam` meski skor `cek_atribusi`-nya naik!

---

## 4. Hasil Penilaian Fakta Buta (`buta_bc`, 6 Chapter, Penilai LLM Bukan Manusia)

Sebanyak **209 kalimat unik** (`247` total kemunculan di 4 metode) pada 6 chapter (`ch001, ch004, ch007, ch010, ch013, ch016`) dinilai dalam satu sesi buta. Data lengkap tersimpan di [hasil_buta_bc.csv](buta_bc/hasil_buta_bc.csv) dan [kalimat_dinilai.csv](buta_bc/kalimat_dinilai.csv).

### 4.1 Tabel Utama Kebenaran Fakta (Penilai LLM Bukan Manusia)

| Metode | Saring | `n` | `kal/ch` | `skor_fakta` | `skor_fakta_ch` | `benar/ch` | `benar_non_salinan/ch` | `sebagian` | `salah` | `tokoh_tertukar` | `hub_salah` | `salinan_dialog` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kobart_asli` | `semua` | 60 | 10.000 | 0.467 | 0.443 | **3.833** | 1.500 | 16.7% | 45.0% | **20.0%** | **3.3%** | 35.0% |
| `t5_base_lama` | `semua` | 61 | 10.167 | 0.352 | 0.343 | 2.333 | 2.333 | 24.6% | 52.5% | 54.1% | 13.1% | 0.0% |
| `t5_bc_beam` | `semua` | 62 | 10.333 | **0.500** | **0.487** | 3.167 | **3.167** | 38.7% | **30.6%** | 40.3% | 16.1% | 1.6% |
| `t5_bc_rerank` | `semua` | 64 | 10.667 | 0.492 | 0.476 | 3.167 | **3.167** | 39.1% | 31.3% | 42.2% | 15.6% | 3.1% |
| `kobart_asli` | `+ cek` | 48 | 8.000 | **0.583** | 0.544 | **3.833** | 1.500 | 20.8% | 31.3% | **16.7%** | **4.2%** | 43.8% |
| `t5_base_lama` | `+ cek` | 42 | 7.000 | 0.452 | 0.485 | 2.167 | 2.167 | 28.6% | 40.5% | 47.6% | 7.1% | 0.0% |
| `t5_bc_beam` | `+ cek` | 42 | 7.000 | **0.583** | **0.566** | 2.833 | **2.833** | 35.7% | **23.8%** | 28.6% | 19.0% | 2.4% |
| `t5_bc_rerank` | `+ cek` | 47 | 7.833 | 0.532 | 0.488 | 2.667 | 2.667 | 38.3% | 27.7% | 36.2% | 17.0% | 4.3% |
| `kobart_asli` | `+ cek + nli` | 47 | 7.833 | 0.596 | 0.564 | **3.833** | 1.500 | 21.3% | 29.8% | **17.0%** | **4.3%** | 44.7% |
| `t5_base_lama` | `+ cek + nli` | 39 | 6.500 | 0.462 | 0.496 | 2.000 | 2.000 | 30.8% | 38.5% | 46.2% | 7.7% | 0.0% |
| **`t5_bc_beam`** | **`+ cek + nli`** | **38** | **6.333** | **0.632** | **0.617** | **2.833** | **2.833** | **36.8%** | **18.4%** | **26.3%** | **15.8%** | **2.6%** |
| `t5_bc_rerank` | `+ cek + nli` | 44 | 7.333 | 0.545 | 0.490 | 2.667 | 2.667 | 36.4% | 27.3% | 34.1% | 15.9% | 4.5% |

*(Skor per kalimat: `Benar = 1.0`, `Sebagian salah = 0.5`, `Salah = 0.0`, `Tak bermakna = 0.0`. Kolom `skor_fakta` = rata-rata tertimbang semua kalimat; `skor_fakta_ch` = rata-rata skor chapter dengan bobot sama per chapter; `format_rusak_pct` pada `semua`: `kobart_asli 21.7%`, `t5_base_lama 0.0%`, `t5_bc_beam 1.6%`, `t5_bc_rerank 1.6%`.)*

### 4.2 Sebaran Label & Jenis Kesalahan (`semua`, `N = 247` kemunculan)

| Metode | `Benar` | `Sebagian salah` | `Salah` | `Tak bermakna` | `Tokoh tertukar` | `Hub/alasan salah` | `Kejadian dikarang` | `Salinan dialog` | `Format rusak` | `Nama tdk dikenal` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kobart_asli` (60) | 23 | 10 | 20 | 7 | 12 | 2 | 0 | 21 | 13 | 2 |
| `t5_base_lama` (61) | 14 | 15 | 32 | 0 | 33 | 8 | 1 | 0 | 0 | 0 |
| `t5_bc_beam` (62) | 19 | 24 | 19 | 0 | 25 | 10 | 2 | 1 | 1 | 0 |
| `t5_bc_rerank` (64) | 19 | 25 | 20 | 0 | 27 | 10 | 2 | 2 | 1 | 0 |

Catatan pola kesalahan `t5_bc_beam` vs `t5_base_lama`:
- Sebagian besar perbaikan terjadi karena kalimat yang sebelumnya **`Salah` total (32 -> 19)** bergeser menjadi **`Sebagian salah` (15 -> 24)** atau **`Benar` penuh (14 -> 19)**, serta kasus **`Tokoh tertukar` turun dari 33 menjadi 25**.
- `t5_bc_beam` menghasilkan **`0` nama asing tidak dikenal** dan hanya `1` `Format rusak` & `1` `Salinan dialog`, berbeda jauh dengan `kobart_asli` yang menghasilkan `21` salinan dialog + `13` format rusak (`7` `Tak bermakna`).

### 4.3 Perbandingan Berpasangan per Chapter (`n = 6`, Wilcoxon Dua-Sisi)

| Pasangan | Saring | Metrik | Asal -> Baru | Selisih | Menang / Seri / Kalah | Wilcoxon `p` |
|---|---|---|---:|---:|---:|---:|
| `t5_bc_beam` vs `t5_base_lama` | `semua` | `skor_fakta` | 0.343 -> 0.487 | +0.145 | 5 / 0 / 1 | 0.156 |
| `t5_bc_beam` vs `t5_base_lama` | `semua` | `tokoh_tertukar` | 0.553 -> 0.428 | -0.125 | 4 turun / 0 / 2 naik | 0.156 |
| `t5_bc_beam` vs `t5_base_lama` | `+ cek` | `skor_fakta` | 0.485 -> 0.566 | +0.081 | 5 / 0 / 1 | 0.438 |
| `t5_bc_beam` vs `t5_base_lama` | `+ cek + nli` | `skor_fakta` | 0.496 -> 0.617 | +0.121 | 5 / 0 / 1 | 0.219 |
| `t5_bc_beam` vs `t5_base_lama` | `+ cek + nli` | `tokoh_tertukar` | 0.460 -> 0.292 | -0.168 | 5 turun / 0 / 1 naik | 0.062 |
| `t5_bc_rerank` vs `t5_base_lama` | `+ cek + nli` | `skor_fakta` | 0.496 -> 0.490 | -0.006 | 3 / 1 / 2 | 0.812 |
| `t5_bc_beam` vs `kobart_asli` | `semua` | `benar_non_salinan` | 1.500 -> 3.167 | +1.667 | 5 / 1 / 0 | 0.062 |
| `t5_bc_beam` vs `kobart_asli` | `+ cek + nli` | `skor_fakta` | 0.564 -> 0.617 | +0.053 | 3 / 1 / 2 | 0.625 |
| `t5_bc_beam` vs `kobart_asli` | `+ cek + nli` | `benar_per_ch` | 3.833 -> 2.833 | -1.000 | 1 / 2 / 3 | 0.375 |
| `t5_bc_beam` vs `kobart_asli` | `+ cek + nli` | `benar_non_salinan` | 1.500 -> 2.833 | +1.333 | 4 / 2 / 0 | 0.125 |

*(Pada perbandingan T5 vs `kobart_asli`, hanya `t5_bc_rerank` vs `kobart_asli` pada `benar_non_salinan` kondisi `semua` yang mencapai `p = 0.031`, menang `6/6` chapter.)*

---

## 5. Diagnostik `KLUE-NLI`: Mengapa Berhasil Sebagai *Filter* Tetapi Gagal Sebagai *Reranker*

### 5.1 Daya Pisah `KLUE-NLI` antara Kalimat `Benar` vs `Salah` (Sebagai Filter)

Pada seluruh kalimat T5 (`t5_base_lama` + `t5_bc_beam` + `t5_bc_rerank`) di 6 chapter uji buta:

| Kelompok Uji | `N` | Bucket NLI | `n` | `skor_fakta` | `Benar %` | `Salah %` | Rata-rata Skor NLI per Label |
|---|---:|---|---:|---:|---:|---:|---|
| Semua T5 (`semua`) | 187 | `Entail >= 0.5` | 22 | **0.636** | 54.5% | 27.3% | `Benar` (`n=52`): `pe=0.225, pc=0.031` |
|  |  | `Neutral/Lain` | 152 | 0.441 | 25.7% | 37.5% | `Sebagian` (`n=64`): `pe=0.066, pc=0.049` |
|  |  | `Contra >= 0.5` | 13 | **0.231** | **7.7%** | **61.5%** | `Salah` (`n=71`): `pe=0.081, pc=0.112` |
| **Semua T5 (`+ cek saja`)** | **131** | **`Entail >= 0.5`** | **13** | **0.923** | **84.6%** | **0.0%** | `Benar` (`n=46`): `pe=0.240, pc=0.024` |
|  |  | `Neutral/Lain` | 108 | 0.500 | 31.5% | 31.5% | `Sebagian` (`n=45`): `pe=0.050, pc=0.045` |
|  |  | **`Contra >= 0.5`** | **10** | **0.250** | **10.0%** | **60.0%** | **`Salah` (`n=40`): `pe=0.001, pc=0.153`** |
| Khusus `t5_bc` (`semua`) | 126 | `Entail >= 0.5` | 18 | **0.667** | 55.6% | 22.2% | `Benar` (`n=38`): `pe=0.248, pc=0.015` |
|  |  | `Neutral/Lain` | 99 | 0.490 | 28.3% | 30.3% | `Sebagian` (`n=49`): `pe=0.085, pc=0.061` |
|  |  | `Contra >= 0.5` | 9 | **0.222** | **0.0%** | **55.6%** | `Salah` (`n=39`): `pe=0.103, pc=0.118` |
| `kobart_asli` (`semua`) | 60 | `Entail >= 0.5` | 15 | 0.567 | 53.3% | 40.0% | `Benar` (`n=23`): `pe=0.371, pc=0.021` |
|  |  | `Neutral/Lain` | 39 | 0.500 | 38.5% | 38.5% | `Salah` (`n=20`): `pe=0.208, pc=0.152` |
|  |  | `Contra >= 0.5` | 6 | **0.000** | **0.0%** | **100.0%** | `Tak bermakna` (`n=7`): `pe=0.418, pc=0.394` |

Interpretasi utama:
- **Pada T5 yang sudah disaring `cek_atribusi` (`N=131`), kalimat `Salah` nyaris tidak pernah mendapat skor `Entailment` (`mean p_entail = 0.001`), dan seluruh `13` kalimat di `Entail >= 0.5` memiliki `0.0%` kesalahan fatal.**
- Cutoff `p_contra < 0.5` tidak banyak memangkas jumlah kalimat (`10/131`), tetapi sangat efektif membuang kontradiksi jelas (`60%–100%` `Salah`). Pada `t5_bc_beam`, pembuangan 4 kalimat ber-`p_contra >= 0.5` dari 42 kalimat `+ cek` **tidak membuang satu kalimat `Benar` pun** (`2.833/ch` utuh) dan menaikkan skor fakta `0.583 -> 0.632`.

### 5.2 Mengapa Beam Reranker (`t5_bc_rerank`) Justru Menurunkan Skor?

Dari pelacakan eksak atas top-4 beam di `beams_16ch.json`:
- Di **16 chapter (`87` unit)**: `t5_bc_rerank` mengganti `beam 0` pada **`61/87` unit (`70.1%`)** (distribusi beam terpilih: `{0: 26, 1: 17, 2: 27, 3: 17}`).
- Di **6 chapter uji buta (`37` unit)**: `t5_bc_rerank` mengganti `beam 0` pada **`26/37` unit (`70.3%`)** (distribusi beam terpilih: `{0: 11, 1: 5, 2: 17, 3: 4}`).
- Pada `26` unit 6-ch yang diganti beam-nya: rata-rata skor unit mentah sebelum filter nyaris sama (`beam 0 = 0.471` vs `rerank = 0.481`; rerank menang `3`, seri `20`, kalah `3`).
- **Masalah utamanya muncul saat digabungkan dengan filter `+ cek + nli`:** skor reranker `evaluasi_bc.py` memberi bonus besar `+0.5 * lok` jika lolos `cek_atribusi`. Ini menyebabkan:
  1. Kalimat salah tetap salah, tapi variasi katanya **mengakali heuristik `cek_atribusi`** sehingga lolos ke tahap akhir (`n` lolos `+ cek` naik dari `42` ke `47`, namun ke-5 kalimat tambahannya sebagian besar `Tokoh tertukar` atau `Sebagian salah`), menurunkan skor `+ cek` (`0.583 -> 0.532`) dan `+ cek + nli` (`0.632 -> 0.545`).
  2. Dalam beberapa unit, perubahan kata kerja kecil di beam 2 bahkan merusak status `lolos_cek` pada kalimat `Benar` atau mengubah frasa menjadi kutipan orang pertama (`Salinan dialog`).

---

## 6. Contoh Konkret Korea + Terjemahan Indonesia

### Contoh A — Perbaikan Besar `t5_bc_beam` atas `t5_base_lama`

1. **`ch001` (Adegan Ji Suwon menunggu balasan SMS & memikirkan Kim Harang)**:
   - Dialog: Suwon bertanya-tanya kenapa balasan tidak datang (`왜 답장 안 오지`), sementara di adegan lain Kim Inseop berkata pukulan guru tidak terlalu sakit kepada Junhyeon (`쌈들 매 안 아프다`).
   - `t5_base_lama` (`Salah`, `Hubungan/alasan salah`): `김인섭은 쌈들 매 안 아프다며 답장한다.`
     - *(Terjemahan: "Kim Inseop membalas pesan sambil berkata pukulan guru tidak sakit." — Menggabungkan dua balon terpisah secara ngawur.)*
   - `t5_bc_beam` (`Benar`, `lolos=True, p_entail=0.63`): `지수원은 답장이 없다고 속으로 생각한다.`
     - *(Terjemahan: "Ji Suwon membatin bahwa tidak ada balasan.")*

2. **`ch001` (Adegan Yang Jinsu memukul kepala Ji Suwon & mengajak Park Dong merokok)**:
   - `t5_base_lama` (`Salah`, `Tokoh tertukar`): `지수원이 양진수의 얼굴을 주먹으로 때리고 박동은 미안하다고 한다.`
     - *(Terjemahan: "Ji Suwon memukul wajah Yang Jinsu dengan tinju dan Park Dong meminta maaf." — Pelaku dan korban terbalik total.)*
   - `t5_bc_beam` (`Sebagian salah`, hampir tepat): `양진수가 지수원을 때리고 박동은 어디서 구했는지 물어본다.`
     - *(Terjemahan: "Yang Jinsu memukul Ji Suwon dan Park Dong bertanya dapat dari mana." — Pelaku-korban pukulan benar; hanya kurang menyebut yang ditanyakan adalah rokok.)*

3. **`ch004` (Adegan Park Dong menyuruh Yang Jinsu minta maaf kepada Seol Hyorim)**:
   - `t5_base_lama` (`Salah`, `Tokoh tertukar`): `박동이 사과하고 사과하라고 한다.`
     - *(Terjemahan: "Park Dong meminta maaf lalu menyuruh meminta maaf.")*
   - `t5_bc_beam` (`Benar`, `lolos=True`): `박동이 사과하라고 하고 양진수가 사과한다.`
     - *(Terjemahan: "Park Dong menyuruh meminta maaf dan Yang Jinsu meminta maaf.")*

4. **`ch016` (Adegan kilas balik & kesadaran Suwon setelah gips)**:
   - `t5_base_lama` (`Salah`, `Tokoh tertukar`): `이리나, 김진경, 양진수가 놀리고, 박동과 양진수의 눈에 띄지 말라고 한다.`
     - *(Terjemahan: "Lee Rina, Kim Jingyeong, Yang Jinsu mengejek, dan menyuruh jangan terlihat di hadapan Park Dong dan Yang Jinsu." — Salah total: yang memperingatkan jangan muncul di hadapannya adalah Seol Hyorim dalam mimpi Suwon.)*
   - `t5_bc_beam` (`Benar`, `lolos=True`): `설효림은 자신의 눈에 띄지 말라고 경고한다.`
     - *(Terjemahan: "Seol Hyorim memperingatkan agar jangan muncul di hadapannya.")*

### Contoh B — Mengapa Reranker (`t5_bc_rerank`) Merusak vs `beam 0` dan Mengapa Filter `KLUE-NLI` Membantu

1. **Reranker merusak kalimat `Benar` (`ch016 #08`)**:
   - `t5_bc_beam` (`Benar`): `설효림은 자신의 눈에 띄지 말라고 경고한다.` *(Seol Hyorim memperingatkan agar jangan muncul di hadapannya.)*
   - `t5_bc_rerank` (`Sebagian salah`, `Salinan dialog`): `설효림은 내 눈에 띄지 말라고 경고한다.` *(Seol Hyorim memperingatkan agar jangan muncul di hadapan mataku — mencampur kata ganti orang pertama dari dialog langsung.)*

2. **Reranker mengakali filter (`ch016 #09`, unit sama saat Suwon menelepon / Hyorim memikirkannya)**:
   - `t5_bc_beam` (`Salah`, `Tokoh tertukar`): `설효림은 얼빵이 짠한 모습만 생각나지 않는다며 노래방에 가자고 하고, 오인호는 그만 쓰라고 한다.` (`lolos=False`, **`p_contra=0.83`** — langsung terblokir oleh `cek_atribusi` maupun `KLUE-NLI`!).
   - `t5_bc_rerank` (`Salah`, `Tokoh tertukar`): `설효림은 얼빵이 짠한 모습만 생각나지 않자 노래방에 가자고 하고, 오인호는 그만 쓰라고 한다.` (`lolos=True`, **`p_contra=0.01`** — sama-sama salah tokoh & makna terbalik, tetapi variasi partikelnya lolos `cek_atribusi` dan lolos `KLUE-NLI`, meracuni hasil `+ cek + nli`!).
   - *(Terjemahan keduanya kurang lebih sama keliru: "Karena hanya teringat/tidak terbayang sosok kasihan Si Bego, Seol Hyorim mengajak pergi ke karaoke, dan Oh Inho menyuruh berhenti..." — padahal yang mengajak ke karaoke adalah Yang Jinsu.)*

3. **Filter pasca-generasi `KLUE-NLI` (`p_contra < 0.5`) berhasil membuang kalimat salah di `t5_bc_beam` (`ch004 #01` & `#09`)**:
   - `ch004 #01` (`Salah`, `Tokoh tertukar`, `lolos=True` karena lolos `cek_atribusi`, tetapi **`p_contra = 0.87`**):
     `설효림이 지수원에게 장난을 치고 양진수가 왜 장난이냐고 놀린다.`
     *(Terjemahan: "Seol Hyorim mengerjai Ji Suwon dan Yang Jinsu meledek kenapa itu bercanda." — Dibuang tepat oleh NLI karena dialog asli jelas menunjukkan Yang Jinsu yang mengerjai dan Hyorim yang marah.)*
   - `ch004 #09` (`Salah`, `Tokoh tertukar`, `lolos=True`, **`p_contra = 0.89`**):
     `이리나는 김진경에게 100일 선물로 초파줌스, 곰인형, 그리고 효림의 커플 그려 달라고 부탁하는 것을 제안한다.`
     *(Terjemahan: "Lee Rina mengusulkan kepada Kim Jingyeong hadiah hari ke-100 berupa Chupa Chups, boneka beruang, dan meminta menggambar pasangan Hyorim." — Dibuang tepat oleh NLI karena permen & boneka adalah hadiah White Day kemarin, dan Jingyeong-lah yang mengusulkan minta dilukis.)*

---

## 7. Rekomendasi Jujur untuk Langkah Berikutnya

**Kesimpulan eksperimen set setel:**
1. Resep terbaik yang terbukti paling bersih dan akurat dari eksperimen ini adalah:
   > **Training B+C (`bersih_gabung` + *batchim-matched entity swap* + *contrastive speaker-swap loss* + validasi 12 chapter) + dekoding `beam 0` (TANPA beam reranker) + filter `cek_atribusi` + filter kontradiksi `KLUE-NLI` (`p_contra < 0.5`).**
2. Pada model kecil **275M (T5 base)** pun, resep ini menaikkan skor fakta `+ cek + nli` sebesar **`+0.170` (`0.462 -> 0.632`)** dibanding `T5 base` lama, memotong kesalahan `Tokoh tertukar` secara konsisten (`46.2% -> 26.3%`), dan menyaingi bahkan sedikit melampaui skor fakta rata-rata `kobart_asli + cek + nli` (`0.632` vs `0.596`) tanpa bergantung pada salinan mentah dialog.
3. Keterbatasan yang masih tersisa: rasio `Sebagian salah` (`35%–39%`) dan `Tokoh tertukar` (`26.3%` setelah filter pada 275M) masih cukup tinggi karena kapasitas penalaran model 275M pada adegan berdialog > 3 orang tetap terbatas.

**Pilihan langkah berikutnya (menunggu keputusan pengguna):**
- **Opsi 1 — Uji skala ke `T5-large` + evaluasi buta 26 chapter uji:** menggunakan resep pemenang (**B+C training + `beam 0` + `cek_atribusi` + filter `KLUE-NLI`**, *tanpa* beam reranker) untuk melatih backbone `lcw99/t5-large-korean-text-summary` (yang sama dengan `model/t5L_teks_806_s0`), lalu mengujinya secara buta di 26 chapter uji resmi (`evaluasi_manusia/kunci.csv`) vs `kobart_unit` (`Metode 2`, skor `0.529`). *Layak dicoba karena lonjakan +0.14–0.17 terjadi di T5 base, sehingga model T5-large (`d_model=1024, 24 layer`) berpotensi melampaui `Metode 2` dengan margin lebih tegas, tanpa melanggar batas LLM.*
- **Opsi 2 — Langsung uji `model/t5_bc_s0` (275M) di 26 chapter uji:** membandingkan `t5_bc_beam` (275M, dengan & tanpa `+ cek + nli`) melawan `Metode 2` (`0.529`) secara cepat di 26 chapter uji tanpa biaya/waktu training T5-large.
- **Opsi 3 — Cukup eksperimen model, lanjut ke Tugas 2 `SERAH_TERIMA.md`:** langsung memperbarui `laporan_akhir.ipynb` dan `presentasi_byeolisam.pptx` sesuai temuan jujur yang sudah terkumpul (baik hasil 26 chapter uji di `buta2/` maupun eksperimen perbaikan B+C pada set setel `uji_latih_terbaik/`).
