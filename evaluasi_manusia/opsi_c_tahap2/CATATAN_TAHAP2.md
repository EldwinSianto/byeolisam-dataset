# Laporan Evaluasi Tahap 2 Opsi C — Pelatihan `T5-base` Atomik (`t5_opsi_c_v6_s0`) & Uji Buta Berpasangan `rem15`

> [!NOTE]
> **Transparansi Metodologi & Penilai:**
> 1. Seluruh ringkasan dan verifikasi dijalankan **100% Non-LLM** (`T5-base` + `PenyaringV5` + `Manhwa-NLI v1` + `input_v6.py`; `Manhwa-NLI v2` tidak dipakai pada Tahap 2).
> 2. Penilaian fakta pada uji buta [`buta_t2/lembar.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap2/buta_t2/lembar.csv) (`226` kalimat = `206` kalimat unik Tahap 2 + `20` jangkar kalibrasi Opsi A) dilakukan oleh **penilai LLM (bukan manusia)** secara terbutakan penuh — kunci [`buta_t2/kunci.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap2/buta_t2/kunci.csv) dan [`meta_t2_15ch.json`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap2/meta_t2_15ch.json) baru dibuka setelah [`bantu_nilai_t2.py`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap2/bantu_nilai_t2.py) memastikan `226/226` baris terisi valid.
> 3. Karena sudah dipakai dua kali untuk evaluasi terpasangan (Opsi A dan Tahap 2), **`rem15` (`15` chapter) kini berstatus set pengembangan/regresi berpasangan (*dev/regression paired set*)**. Delapan chapter cadangan bersih (`ch158`, `ch165`, `ch172`, `ch177`, `ch181`, `ch188`, `ch204`, `ch208`) **belum tersentuh sama sekali** untuk evaluasi akhir.
> 4. Pipeline produksi [`paket_memori_nonllm.py`](file:///C:/ManhwaBubbleDataset/manhwa-pipeline/hybrid_rag/paket_memori_nonllm.py) **belum diubah** pada tahap ini karena skor fakta keseluruhan setelah gerbang `v1` baru setara secara statistik dengan kontrol (`0.6410` vs `0.6515`, `p = 0.7978`) — penyaring `Manhwa-NLI` masih perlu dilatih ulang pada keluaran atomik (Tahap 3) sebelum layak dipromosikan ke produksi.

---

## 1. Ringkasan Eksekutif

Tahap 2 melatih ulang `T5-base` (`model/t5_opsi_c_v6_s0`) dari bobot dasar dengan masukan terstruktur [`input_v6.py`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_data/input_v6.py) dan target klausa tunggal [`adegan_latih_atomik.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/acuan/adegan_latih_atomik.csv) (`806` unit, `100.0%` lulus validator Tahap 1).

1. **Masalah kalimat majemuk dan format rusak terselesaikan secara struktural:**
   - Pada audit otomatis `setel` (`16` chapter, `87` unit; [`audit_otomatis_setel.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap2/audit_otomatis_setel.csv)), proporsi kalimat majemuk turun dari **`50.71%`** (`t5_bc_s0_beam0`) menjadi **`2.09%`** (`t5_opsi_c_v6_s0_beam0`), sementara tingkat lolos aturan `PenyaringV5` naik **`59.29% → 76.44%`** dan rataan `v1_cl` naik **`0.6344 → 0.6899`**.
   - Pada uji buta `rem15` (`15` chapter), proporsi kalimat majemuk (`compound_pct`) turun drastis dari **`44.12%`** (`control_v3_rerank`) menjadi **`2.21%–5.26%`** (dan **`0.00%`** pada gerbang `+ v5+v1_unit(0.96)+verif` maupun `+ v5+v1_cl(0.97)+verif`), dengan **`0.00%` `Format rusak`** di semua konfigurasi yang lolos `PenyaringV5`.
2. **Perolehan fakta benar per chapter (`benar_per_ch`) naik `+59.5%`, kesalahan tidak lagi tersembunyi di klausa campuran:**
   - Sebelum penyaringan (`semua`), `v6_atomik_v1rerank` menghasilkan **`3.9333` kalimat `Benar`/chapter** (vs `2.4667` pada `control_v3_rerank`, selisih **`+1.4667`**, `10 menang / 3 kalah / 2 seri`, `p_wilcoxon = 0.0166`), sekaligus menurunkan `Sebagian salah` dari **`35.29%`** menjadi **`13.22%`** (`10.50%` pada `beam0`).
   - Namun karena model membangkitkan hampir dua kali lebih banyak kalimat tunggal (`11.60` vs `6.80` kalimat/chapter), jumlah kalimat `Salah` mandiri di keluaran mentah ikut tinggi (`52.87%` pada `v1rerank semua`), sehingga `skor_fakta` mentah sebelum disaring lebih rendah (`0.4106` vs `0.5406`, `p_wilcoxon = 0.0199`).
3. **Setelah disaring `PenyaringV5 + Manhwa-NLI v1`, kualitas berimbang dengan kontrol dengan kalimat lebih atomik:**
   - Pada gerbang setara `+ v5+v1(0.97)+fb2`, `v6_atomik_v1rerank` (`n = 57`, `3.80` kal/ch, `0` chapter kosong) mencapai `skor_fakta = 0.5965 ± 0.1145` (`macro = 0.6410 ± 0.1306`), **`benar_per_ch = 2.0000` (`52.63%` `Benar`)**, hampir identik secara statistik dengan `control_v3_rerank + v1(0.97)+fb2` (`macro = 0.6515 ± 0.1399`, `1.8000` `Benar/ch` atau `45.00%` `Benar`; selisih macro `-0.0106`, `p_wilcoxon = 0.7978`).
   - Pada `v6_atomik_beam0 + v5+v1(0.96)` (`n = 66`, `4.40` kal/ch, `0` chapter kosong), rataan makro mencapai **`0.6642 ± 0.1426`** dengan **`2.3333` `Benar/ch` (`53.03%`)** dan **`0.00%` `Nama tidak dikenal`**.
4. **Mengapa belum melampaui `+ rag_strict` kontrol (`0.7955` pada `11/15` chapter) dan apa kunci Tahap 3:**
   - `+ rag_strict` kontrol menggunakan gerbang ganda `v1` + `v2e`, yang menyisakan hanya `25` kalimat (`1.67/ch`, **4 chapter kosong**) — sedangkan di Tahap 2 `v2e` sengaja dilepas karena belum dilatih pada data atomik.
   - Setelah `PenyaringV5` membersihkan nama korup dan kesalahan aturan (`41/46 = 89.1%` yang ditolak bernilai `Salah`), kesalahan yang masih tersisa didominasi **`Tokoh tertukar` (`62/99` error atau `38.8%` dari seluruh `160` kalimat `lolos_v5`)**. Verifikator lama **`Manhwa-NLI v1` tidak mampu mendeteksi pertukaran peran ini**: AUC `v1_ch` pada subset `lolos_v5` turun ke **`0.6079`** (Non-Salah), dan **`18/37` (`48.6%`)** kalimat yang lolos `v5 & verif_any & v1_cl >= 0.97` tetap bernilai salah/sebagian salah (`11` di antaranya `Tokoh tertukar`).
   - Oleh karena itu, **Tahap 3 (pelatihan `Manhwa-NLI v3` via *5-fold OOF hard-negative mining* berbasis kesalahan nyata `T5-v6` + pemanfaatan sinyal posisi kalimat & aturan `일행`)** menjadi langkah lanjutan yang tepat sasaran.

---

## 2. Pelatihan Model & Audit Otomatis `setel` (`16` Chapter)

### 2.1 Pelatihan [`latih_t5_v6.py`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap2/latih_t5_v6.py) → `model/t5_opsi_c_v6_s0`
- **Pembagian data:** `743` unit latih dan `63` unit validasi (`VAL_CHS`, `batch = 2 x 2 = 4`, bobot kontrastif `CON_WEIGHT = 0.5`, negatif keras Slot 1 `_actor_neg`, Slot 2 `thought_speech_flip` `35%` + `mood_flip`/`neg`).
- **Hasil pelatihan:** berhenti dini (*early stopping*) pada Epoch 10; bobot terbaik tersimpan pada **Epoch 7**:
  - `val_loss_orig = 1.1786`, `val_loss_swap = 1.2129`, `val_loss_gab = 1.1958` (turun dari `1.7923` pada Epoch 0)
  - `val_acc_orig = 0.9048`, `val_acc_swap = 0.8095`, `val_acc_multi = 0.9234`
  - `margin_orig = 0.5491`, `margin_swap = 0.5325`

### 2.2 Verifikasi `setel` (`16` Chapter, `87` Unit) — [`audit_otomatis_setel.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap2/audit_otomatis_setel.csv)

| Model (`beam0` pada `setel`) | Kalimat | Kal/Unit | Majemuk (`compound`) | Pronomina | Sapaan pendek (`short_alias`) | Lolos `PenyaringV5` | `verif_any` | Rataan `v1_cl` | Rataan `v1_unit` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `t5_bc_s0_beam0` (Tahap 0 / v4) | 140 | 1.6092 | 50.71% | 1.43% | 6.43% | 59.29% | **42.14%** | 0.6344 | **0.7868** |
| **`t5_opsi_c_v6_s0_beam0` (Tahap 2)** | **191** | **2.1954** | **2.09%** | **0.00%** | **2.62%** | **76.44%** | 34.03% | **0.6899** | 0.7599 |

- Kriteria lanjut *sanity check* `setel` (`lolos_v5` meningkat, kalimat majemuk dan sapaan pendek turun tajam, `0` kalimat korup parah) **terpenuhi**.
- Pemeringkatan ulang 6-beam `rem15` (`84` unit di [`kandidat_t2_15ch.json`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap2/kandidat_t2_15ch.json)) memilih beam selain `0` sebanyak **`23/84` unit (`27.4%`)**.

---

## 3. Audit Kalibrasi 20 Jangkar (`buta_t2` vs `buta_opsi_a`)

Uji keselarasan penilai menggunakan `20` kalimat jangkar dari `control_v3_rerank` yang dinilai pada sesi Opsi A (`7 Benar`, `7 Sebagian salah`, `6 Salah` tersebar di `12` chapter; [`audit_jangkar_t2.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap2/audit_jangkar_t2.csv)).

- **Rataan skor Opsi A vs Tahap 2:** **`0.5250`** vs **`0.5250`** (`delta = +0.0000`, jauh di dalam ambang `|delta| <= 0.12`).
- **Kesepakatan persis (*exact match*):** **`18/20` (`90.0%`)**.
- **Cohen's Kappa:** unweighted = **`0.8496`** (ambang `>= 0.50`), linear-weighted = **`0.8857`**, quadratic-weighted = **`0.9228`**.
- **Matriks konfusi** (baris = Opsi A, kolom = Tahap 2):
  - `Benar`: `7 → 7` (`0` bergeser)
  - `Sebagian salah`: `6` tetap, `1` menjadi `Salah` (`ch211-T11 / ch211-A09` — kalimat *"이리나는 박동과 사귀었는지 의문이 들고..."* = *"I-ri-na bertanya-tanya apakah dia pernah berpacaran dengan Park Dong..."*; sebenarnya I-ri-na heran mengapa *mantan pacar Park Dong* mau dengannya, sehingga pada Tahap 2 dinilai mengacaukan subjek utama)
  - `Salah`: `5` tetap, `1` menjadi `Sebagian salah` (`ch189-T07 / ch189-A09` — kalimat *"마한결이 안시후에게 오늘은 왜 도망가냐고 묻자 마한결은 달리기 빨러 간다고 대답한다."* = *"Ma Han-gyeol bertanya kepada An Si-hu mengapa hari ini lari, lalu Ma Han-gyeol menjawab pergi berlari cepat"*; pertanyaan pembuka benar namun frasa penutup keliru)
- **Kesimpulan kalibrasi:** **LOLOS tanpa bias sistematis (`Trigger re-plan = False`)**, sehingga perbandingan lintas sesi antara `v6_atomik_*` dan `control_v3_rerank` sah dan terkalibrasi.

---

## 4. Hasil Evaluasi Berpasangan pada `rem15` (`15` Chapter)

Sumber lengkap: [`hasil_tahap2_15ch.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap2/hasil_tahap2_15ch.csv) dan [`uji_statistik_tahap2.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap2/uji_statistik_tahap2.csv). Catatan: MoE mikro berasal dari *cluster bootstrap* `5,000x` per chapter, MoE makro memakai distribusi *Student-t* (`df = n_nonempty - 1`).

### 4.1 Tabel Utama `rem15`

| Metode | Penyaring | `n` | Kal/Ch (`zero_ch`) | Skor Fakta Mikro (±MoE95) | Skor Fakta Makro (±MoE95) | `Benar/Ch` (`% Benar`) | `Sebagian` | `Salah` | `Tokoh tertukar` | `Nama tdk dikenal` | `Compound` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `control_v3_rerank` | `semua` | 102 | 6.80 (`0`) | 0.5392 ± 0.0809 | 0.5406 ± 0.0898 | 2.47 (`36.27%`) | 35.29% | 28.43% | 30.39% | 5.88% | 44.12% |
| `control_v3_rerank` | `+ v1(0.97)+fb2` | 60 | 4.00 (`0`) | 0.6250 ± 0.1210 | 0.6515 ± 0.1399 | 1.80 (`45.00%`) | 35.00% | 20.00% | 25.00% | **0.00%** | 38.33% |
| `control_v3_rerank` | `+ rag_strict` (`v1+v2e`) | 25 | 1.67 (**`4`**) | **0.7400 ± 0.1391** | **0.7955 ± 0.1551** | 0.93 (`56.00%`) | 36.00% | **8.00%** | **8.00%** | **0.00%** | 32.00% |
| `v6_atomik_beam0` | `semua` | 181 | 12.07 (`0`) | 0.3729 ± 0.0620 | 0.3774 ± 0.0712 | 3.87 (`32.04%`) | 10.50% | 57.46% | 41.99% | 8.84% | **2.21%** |
| `v6_atomik_beam0` | `+ v5` | 135 | 9.00 (`0`) | 0.4667 ± 0.0745 | 0.4799 ± 0.0964 | 3.60 (`40.00%`) | 13.33% | 46.67% | 39.26% | 0.74% | 2.96% |
| `v6_atomik_beam0` | `+ v5+v1(0.96)` | 66 | 4.40 (`0`) | 0.5909 ± 0.1121 | **0.6642 ± 0.1426** | **2.33** (`53.03%`) | 12.12% | 34.85% | 33.33% | **0.00%** | 4.55% |
| `v6_atomik_beam0` | `+ v5+v1(0.97)+fb2` | 54 | 3.60 (`0`) | 0.6019 ± 0.1248 | 0.6337 ± 0.1366 | 1.93 (**`53.70%`**) | 12.96% | 33.33% | 33.33% | **0.00%** | 3.70% |
| `v6_atomik_beam0` | `+ v5+v1_unit(0.96)+verif` | 45 | 3.00 (`1`) | 0.6111 ± 0.1447 | 0.6131 ± 0.1432 | 1.60 (`53.33%`) | 15.56% | 31.11% | 35.56% | 2.22% | **0.00%** |
| `v6_atomik_beam0` | `+ v5+v1_cl(0.97)+verif` | 33 | 2.20 (`2`) | 0.5606 ± 0.1967 | 0.5731 ± 0.2600 | 1.13 (`51.52%`) | 9.09% | 39.39% | 36.36% | **0.00%** | **0.00%** |
| `v6_atomik_v1rerank` | `semua` | 174 | 11.60 (`0`) | 0.4052 ± 0.0619 | 0.4106 ± 0.0710 | **3.93** (`33.91%`) | 13.22% | 52.87% | 42.53% | 8.05% | 2.87% |
| `v6_atomik_v1rerank` | `+ v5` | 137 | 9.13 (`0`) | 0.4818 ± 0.0720 | 0.4973 ± 0.0908 | 3.67 (`40.15%`) | 16.06% | 43.80% | 40.15% | 1.46% | 3.65% |
| `v6_atomik_v1rerank` | `+ v5+v1(0.96)` | 69 | 4.60 (`0`) | 0.5580 ± 0.1068 | 0.6246 ± 0.1341 | 2.27 (`49.28%`) | 13.04% | 37.68% | 33.33% | 1.45% | 5.80% |
| `v6_atomik_v1rerank` | `+ v5+v1(0.97)+fb2` | 57 | 3.80 (`0`) | 0.5965 ± 0.1145 | 0.6410 ± 0.1306 | 2.00 (`52.63%`) | 14.04% | 33.33% | 31.58% | 1.75% | 5.26% |
| `v6_atomik_v1rerank` | `+ v5+v1_unit(0.96)+verif` | 49 | 3.27 (`1`) | 0.6020 ± 0.1400 | 0.6088 ± 0.1444 | 1.67 (`51.02%`) | 18.37% | 30.61% | 36.73% | 2.04% | **0.00%** |
| `v6_atomik_v1rerank` | `+ v5+v1_cl(0.97)+verif` | 34 | 2.27 (`3`) | 0.6029 ± 0.1713 | 0.6639 ± 0.2243 | 1.20 (`52.94%`) | 14.71% | 32.35% | 32.35% | **0.00%** | **0.00%** |

Catatan chapter kosong (`zero_ch`): pada `+ v5+v1_unit(0.96)+verif` hanya `ch169` yang kosong (baik `beam0` maupun `v1rerank`); pada `+ v5+v1_cl(0.97)+verif`, `beam0` kosong di `ch164, ch169` sedangkan `v1rerank` kosong di `ch146, ch164, ch169` (sehingga `skor_fakta_ch15_zero0` turun ke `0.5722`/`0.5683` dan `0.4967`/`0.5311`).

### 4.2 Uji Statistik Berpasangan (`Wilcoxon` + `5,000` Bootstrap + `Holm-Bonferroni`)

| Kelompok | Perbandingan (`A` vs `B`) | Ukuran (`n_ch`) | Rataan `A` | Rataan `B` | Selisih `[95% CI]` | Menang–Kalah–Seri | `p_wilcoxon` | `p_holm` |
| --- | --- | --- | ---: | ---: | ---: | :---: | ---: | ---: |
| `t2_vs_control` | `v6_v1rerank (semua)` vs `ctrl (semua)` | `skor_fakta` (15) | 0.4106 | 0.5406 | `-0.1299 [-0.2122, -0.0419]` | 3–12–0 | 0.0199 | 0.1588 |
| `t2_vs_control` | `v6_v1rerank (semua)` vs `ctrl (semua)` | `benar_per_ch` (15) | **3.9333** | 2.4667 | **`+1.4667 [+0.4667, +2.4000]`** | **10–3–2** | **0.0166** | 0.1498 |
| `t2_vs_control` | `v6_v1rerank (semua)` vs `ctrl (semua)` | `salah_pct` (15) | 0.5253 | 0.2804 | `+0.2449 [+0.1629, +0.3230]` | 14–1–0 | 0.0002 | 0.0016 |
| `t2_vs_control` | `v6_beam0 (semua)` vs `ctrl (semua)` | `skor_fakta` (15) | 0.3774 | 0.5406 | `-0.1632 [-0.2479, -0.0774]` | 2–13–0 | 0.0043 | 0.0385 |
| `t2_vs_control` | `v6_v1rerank (+v5+v1(0.97)+fb2)` vs `ctrl (+v1(0.97)+fb2)` | `skor_fakta` (15) | 0.6410 | 0.6515 | `-0.0106 [-0.1670, +0.1471]` | 6–9–0 | **0.7978** | 1.0000 |
| `t2_vs_control` | `v6_v1rerank (+v5+v1(0.97)+fb2)` vs `ctrl (+v1(0.97)+fb2)` | `benar_per_ch` (15) | 2.0000 | 1.8000 | `+0.2000 [-0.6000, +0.9333]` | 8–4–3 | 0.6593 | 1.0000 |
| `t2_vs_control` | `v6_v1rerank (+v5+v1_unit(0.96)+verif)` vs `ctrl (+rag_strict)` | `benar_per_ch` (15) | **1.6667** | 0.9333 | **`+0.7333 [+0.1333, +1.3333]`** | **9–2–4** | **0.0294** | 0.2058 |
| `t2_vs_control` | `v6_v1rerank (+v5+v1_unit(0.96)+verif)` vs `ctrl (+rag_strict)` | `tokoh_tertukar` (11) | 0.3344 | 0.0530 | `+0.2814 [+0.1061, +0.4556]` | 7–1–3 | 0.0156 | 0.1406 |
| `ablasi_t2` | `v6_v1rerank (semua)` vs `v6_beam0 (semua)` | `skor_fakta` (15) | **0.4106** | 0.3774 | **`+0.0332 [+0.0137, +0.0527]`** | **8–0–7** | **0.0116** | 0.0581 |
| `ablasi_t2` | `v6_v1rerank (+v5)` vs `v6_v1rerank (semua)` | `skor_fakta` (15) | **0.4973** | 0.4106 | **`+0.0867 [+0.0321, +0.1620]`** | **9–2–4** | **0.0076** | **0.0459** |
| `ablasi_t2` | `v6_v1rerank (+v5+v1(0.97)+fb2)` vs `v6_v1rerank (+v5)` | `skor_fakta` (15) | **0.6410** | 0.4973 | **`+0.1436 [+0.0369, +0.2559]`** | **11–4–0** | **0.0287** | 0.1149 |
| `ablasi_t2` | `v6_v1rerank (+v5+v1(0.97)+fb2)` vs `v6_v1rerank (+v5)` | `salah_pct` (15) | **0.2773** | 0.4248 | `-0.1475 [-0.2465, -0.0492]` | 3–10–2 | **0.0131** | 0.0703 |

- **Efek pemeringkatan ulang `v1rerank` vs `beam0`:** pada `206` kalimat unik, kalimat yang *hanya* muncul di `beam0` (`n = 32`) hanya mencatat rataan skor **`0.234`** (`23 Salah`, `3 Sebagian salah`, `6 Benar`), sedangkan penggantinya yang *hanya* muncul di `v1rerank` (`n = 25`) mencapai **`0.420`** (`11 Salah`, `7 Sebagian salah`, `7 Benar`), menghasilkan keunggulan konsisten `8 menang, 0 kalah, 7 seri` (`p_wilcoxon = 0.0116`).
- **Efek `PenyaringV5`:** dari `46` kalimat unik Tahap 2 yang ditolak (`lolos_v5 = False`), **`41/46` (`89.1%`) bernilai `Salah`** dan `1/46` `Sebagian salah` (`rataan skor = 0.098`), dengan hanya `4` *false positive* (`ch164-T16`, `ch171-T10`, `ch191-T02`, `ch203-T09`). Ini menaikkan `skor_fakta` secara signifikan bahkan setelah koreksi Holm (`p_holm = 0.0459`).

---

## 5. Evaluasi Verifikator `Manhwa-NLI v1` pada Output Atomik & Analisis Akar Masalah

Sumber: [`auc_v1_tahap2.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap2/auc_v1_tahap2.csv) dan inspeksi kesalahan terstruktur pada `206` kalimat unik Tahap 2.

### 5.1 Daya Pisah (`ROC-AUC` & `PR-AUC`) `Manhwa-NLI v1`

| Subset (`n`) | Target | Sinyal | `ROC-AUC` | `95% CI` | `PR-AUC` | Rataan Positif | Rataan Negatif |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| `ctrl_v3_102` (`102`) | `Benar` (`37`) | `v1_ch` | 0.6634 | `[0.5507, 0.7751]` | 0.5355 | 0.9634 | 0.8614 |
| `ctrl_v3_102` (`102`) | `Benar` (`37`) | `v1_cl` | 0.7029 | `[0.5949, 0.8076]` | 0.5880 | 0.9639 | 0.8662 |
| `ctrl_v3_102` (`102`) | `Benar` (`37`) | `v1_unit` | 0.5994 | `[0.4896, 0.7106]` | 0.4130 | 0.9713 | 0.8778 |
| `t2_semua_206` (`206`) | `Benar` (`65`) | `v1_ch` / `v1_cl` | 0.6777 | `[0.5998, 0.7515]` | 0.4638 | 0.8179 | 0.6609 |
| `t2_semua_206` (`206`) | `Benar` (`65`) | `v1_unit` | **0.6996** | `[0.6210, 0.7727]` | 0.4824 | 0.8624 | 0.7186 |
| `t2_semua_206` (`206`) | `Benar` (`65`) | **`v1_comb`** | **0.7011** | `[0.6218, 0.7740]` | **0.5107** | 0.8268 | 0.6725 |
| `t2_semua_206` (`206`) | `Non-Salah` (`91`) | `v1_ch` / `v1_cl` | 0.6693 | `[0.5939, 0.7420]` | 0.5641 | 0.8120 | 0.6301 |
| `t2_semua_206` (`206`) | `Non-Salah` (`91`) | `v1_unit` | 0.7040 | `[0.6320, 0.7717]` | 0.5904 | 0.8769 | 0.6746 |
| `t2_semua_206` (`206`) | `Non-Salah` (`91`) | **`v1_comb`** | **0.7065** | `[0.6324, 0.7753]` | **0.6123** | 0.8250 | 0.6390 |
| `t2_lolos_v5` (`160`) | `Benar` (`61`) | `v1_unit` | 0.6744 | `[0.5839, 0.7631]` | 0.5259 | 0.8821 | 0.7978 |
| `t2_lolos_v5` (`160`) | `Non-Salah` (`86`) | `v1_ch` / `v1_cl` | **0.6079** | `[0.5186, 0.7004]` | 0.5971 | 0.8107 | **0.6957** |
| `t2_lolos_v5` (`160`) | `Non-Salah` (`86`) | `v1_unit` | **0.6631** | `[0.5742, 0.7463]` | **0.6412** | 0.8907 | **0.7593** |

- Pada `t2_semua_206`, `v1_comb` secara signifikan mengungguli `v1_ch` untuk target `Non-Salah` (**selisih AUC `+0.0372`**, 95% CI `[+0.0116, +0.0646]`, `p_boot = 0.0028`). Berbeda dari keluaran majemuk `ctrl_v3_102` (di mana `v1_unit` sempat terpuruk ke `0.5994` untuk `Benar`), kalimat atomik justru cocok dinilai pada konteks **unit adegan lokal (`v1_unit = 0.7040`)**, yang tetap mempertahankan keunggulan presisi di atas `0.973` (`v1_comb >= 0.973`: `n = 39`, semua `15/15` chapter terisi, `skor = 0.667`, `Benar = 61.5%`, `Salah = 28.2%`; `v1_unit >= 0.973`: `n = 48`, `15/15` chapter, `skor = 0.646`, `Benar = 60.4%`).
- Namun pada subset yang paling krusial (**`t2_lolos_v5`, `n = 160`**), performa diskriminatif `v1_ch` turun menjadi `0.6079` dan rataan probabilitas negatif masih sangat tinggi (`0.759–0.798`), menjelaskan mengapa ambang tinggi `v1` saja mentok di ~`0.64–0.66`.

### 5.2 Tiga Temuan Akar Masalah Utama

1. **Peluruhan tajam kualitas kalimat berdasarkan posisi urutan dalam unit (`beam0`):**
   - Kalimat ke-1 dalam unit (`pos = 0`, `n = 84`): rataan skor **`0.452`**, `Benar = 38.1%`, `Salah = 47.6%`, `lolos_v5 = 84.5%`.
   - Kalimat ke-2 dalam unit (`pos = 1`, `n = 74`): rataan skor **`0.324`**, `Benar = 29.7%`, `Salah = 64.9%`, `lolos_v5 = 66.2%`.
   - Kalimat ke-3+ dalam unit (`pos = 2+`, `n = 23`): rataan skor **`0.239`**, `Benar = 17.4%`, `Salah = 69.6%`, `lolos_v5 = 65.2%`.
   *Interpretasi:* model cenderung "kehabisan peristiwa valid" pada kalimat ke-2/ke-3 per unit sehingga mulai mengarang atau menukar tokoh demi menyamai panjang acuan.

2. **Over-generalisasi kata `일행` ("rombongan / dkk."):**
   - Pada `206` kalimat unik Tahap 2, kalimat yang mengandung `일행` (`n = 10`) hanya meraih rataan skor **`0.250`**, **`10.0%` `Benar`**, `60.0%` `Salah`, dan **`80.0%` `Tokoh tertukar`** (dibanding `38.5%` rataan skor / `32.7%` `Benar` pada `196` kalimat tanpa `일행`). Saat ragu pada lawan bicara atau pelaku, model sering melarikan atribusi ke `[Tokoh] 일행`.

3. **Titik buta `Manhwa-NLI v1` terhadap `Tokoh tertukar` & konteks lokal sempit:**
   - Pada `160` kalimat `lolos_v5 = True`, komposisinya adalah `61 Benar`, `25 Sebagian salah`, dan `74 Salah`, dengan rincian jenis kesalahan: **`Tokoh tertukar = 62`**, `Hubungan/alasan salah = 23`, `Kejadian dikarang = 12`, `Nama tidak dikenal = 2`.
   - Di atas ambang ketat `lolos_v5 & verif_any & v1_cl >= 0.97` (`total = 37`), hanya `19` yang `Benar`, sedangkan **`18/37` (`48.6%`) masih keliru (`11 Tokoh tertukar`, `5 Hubungan/alasan salah`, `2 Kejadian dikarang`)**. Contoh konkret kegagalan keyakinan tinggi (`v1_cl >= 0.97`):
     - **`ch171-T03`** (`Salah | Tokoh tertukar`, `v1_cl = 0.975`, `v1_unit = 0.975`): *"김인섭은 자신의 성격이 털털하다고 말한다."* (Terjemahan: *"Kim In-seop mengatakan sifat dirinya sendiri santai/apa adanya."*) → Yang disebut bersikap santai adalah **Song Se-na** (gebetannya), bukan Kim In-seop.
     - **`ch189-T10`** (`Salah | Tokoh tertukar`, `v1_cl = 0.971`, `v1_unit = 0.973`): *"안시후는 손제호가 정문에 있다는 전화를 받는다."* (Terjemahan: *"An Si-hu menerima telepon bahwa Son Je-ho ada di gerbang utama."*) → Terbalik total: **An Si-hu menelepon Son Je-ho** untuk memberi tahu anak-anak Gudal ada di gerbang.
     - **`ch191-T05`** (`Salah | Tokoh tertukar`, `v1_cl = 0.974`, `v1_unit = 0.976`): *"성희준은 마한결에게 자신이 잘못 걸렸다고 말한다."* (Terjemahan: *"Seong Hui-jun berkata kepada Ma Han-gyeol bahwa dirinya salah cari masalah."*) → Lawan bicara yang ditegur Seong Hui-jun adalah **An Si-hu**, bukan Ma Han-gyeol.
     - **`ch196-T15`** (`Salah | Tokoh tertukar`, `v1_cl = 0.975`, `v1_unit = 0.976`): *"성희준은 창범이 형을 바꿔 달라고 부탁한다."* (Terjemahan: *"Seong Hui-jun meminta agar disambungkan kepada Kakak Chang-beom."*) → Seong Hui-jun meminta *Lee Chang-beom* agar **dirinya (Seong Hui-jun)** disambungkan bicara dengan Choi Jin-woo.
   - Sebaliknya, pada 3 *false positive* di atas yang konteks lokalnya salah tempat/hubungan (`ch146-T08`: `v1_unit = 0.432`; `ch189-T04`: `v1_unit = 0.107`; `ch211-T15`: `v1_unit = 0.498`), skor **`v1_unit` sudah berhasil menangkap kejanggalannya** walaupun `v1_cl` masih `0.971–0.975`.

---

## 6. Inspeksi Berdampingan `ch173` (Target Pemicu `Gated Story RAG v2`)

Sumber lengkap: [`perbandingan_ch173_t2.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap2/perbandingan_ch173_t2.csv).

- **`control_v3_rerank`:**
  - `semua` (`7` kalimat): `5 Benar`, `1 Sebagian salah`, `1 Salah` (`0.786`). Contoh `ch173-A08` masih menggabungkan 2 kejadian masa kecil dan masa kini dalam 1 kalimat majemuk (`0.964/0.974`).
  - `+ rag_strict` (`3` kalimat: `ch173-A04`, `ch173-A08`, `ch173-A06`): `3/3 Benar` (`1.000`), namun di `4/15` chapter lain gerbang ini kosong.
- **`v6_atomik_v1rerank` (Tahap 2):**
  - `semua` (`10` kalimat): seluruh `10` kalimat berdiri tunggal (atomik), meliputi `4 Benar`, `2 Sebagian salah`, `4 Salah`. `PenyaringV5` langsung membuang `ch173-T12` (*"설효린은 오늘이 진짜 최악이었다고 말한다."* = *"Seol Hyo-rin [nama korup] berkata hari ini benar-benar terburuk."*, `Salah / Nama tidak dikenal`) dan `ch173-T04` (*"지수원은 설민수 편을 드는 것이 이상하다고 말한다."* = *"Ji Su-won berkata aneh untuk memihak Seol Min-su."*, `Salah / Tokoh tertukar`).
  - `+ v5+v1(0.97)+fb2` (`2` kalimat):
    1. `ch173-T06` [`Benar`, `v1_cl = 0.973`, `v1_unit = 0.974`]: *"설효림은 지수원에게 엄마에게 가오를 잡는 게 무슨 애냐고 쏘아붙인다."* (Terjemahan: *"Seol Hyo-rim membentak Ji Su-won dengan menanyakan anak macam apa yang bergaya sok di depan ibunya."*)
    2. `ch173-T08` [`Sebagian salah / Tokoh tertukar`, `v1_cl = 0.965`, `v1_unit = 0.976`]: *"설민수는 초등학교 5학년 때부터 부모님이 매일 집에 있었다고 속으로 회상한다."* (Terjemahan: *"Seol Min-su mengenang dalam hati bahwa sejak kelas 5 SD kedua orang tuanya selalu di rumah setiap hari."* — catatan: yang selalu di rumah hanya **ayahnya**, sedangkan ibunya sibuk bekerja).
  - `+ v5+v1_unit(0.96)+verif` (`3` kalimat): menambahkan `ch173-T11` [`Benar`, `v1_unit = 0.974`]: *"설효림은 지수원에게 설민수가 엄마에게 싸가지없게 굴어서 싸운 일을 이야기한다."* (Terjemahan: *"Seol Hyo-rim menceritakan kepada Ji Su-won soal pertengkarannya karena Seol Min-su bersikap tidak sopan kepada ibunya."*), menaikkan hasil `ch173` dari `2` menjadi `3` kalimat atomik (`2 Benar, 1 Sebagian salah`).
  - `+ v5+v1_cl(0.97)+verif` (`1` kalimat): menyisakan `ch173-T06` saja (`1/1 Benar`), tetapi terlalu ketat secara global (`3` chapter kosong).

---

## 7. Rekomendasi Langkah Berikutnya (Tahap 3)

Model generasi Tahap 2 (`t5_opsi_c_v6_s0`) sudah membuktikan keberhasilan reformulasi input + target atomik (`compound 44.1% → 2.2%–5.3%`, `Benar/ch 2.47 → 3.93`, `Format rusak → 0%`). Bottleneck akurasi sekarang bergeser sepenuhnya ke **ketajaman verifikator dalam membedakan `Tokoh tertukar` pada klausa atomik**.

Langkah yang direkomendasikan untuk **Tahap 3**:
1. **Latih Verifikator `Manhwa-NLI v3` (*5-Fold OOF Hard-Negative Mining* pada Klausa Atomik):**
   - Ambil data atomik `806` unit [`adegan_latih_atomik.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/acuan/adegan_latih_atomik.csv) + hasil pemecahan ke tingkat kalimat tunggal.
   - Jalankan *5-fold cross-validation* `T5-base` (`input_v6` → atomik) atau pencocokan balikan kalimat nyata terhadap dialog premis `input_v6` untuk memanen **negatif keras (*hard negatives*) nyata** (tukar pelaku–lawan bicara, tukar `pikiran` vs `ucapan`, penambahan kata `일행`, serta pengandaian/negasi).
   - Evaluasi apakah `Manhwa-NLI v3` dapat melampaui `ROC-AUC 0.80+` pada subset `lolos_v5` sehingga mampu menggantikan peran gerbang `v1+v2e` tanpa mengosongkan chapter (`zero_ch ≈ 0`).
2. **Eksperimen fitur decoding/post-filter berbiaya nol bersamaan:**
   - Uji prioritas skor atau pembatasan posisi (`pos = 0..1`) dan penalti aturan/pengecekan khusus untuk kata **`일행`** (`80%` `Tokoh tertukar`).
3. **Setelah lolos regresi berpasangan di `rem15`, buka dan uji sekali saja `8` chapter cadangan bersih** menggunakan penilai manusia (atau protokol kalibrasi akhir yang disetujui) sebelum memperbarui [`paket_memori_nonllm.py`](file:///C:/ManhwaBubbleDataset/manhwa-pipeline/hybrid_rag/paket_memori_nonllm.py).
