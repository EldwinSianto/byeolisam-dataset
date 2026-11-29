# Evaluasi Eksperimen Peningkatan `v4`: `Manhwa-NLI v2` + Latih Ulang `T5-base B+C v4` (`K_NEG=2`) + *Two-Way Salvage* (`uji_latih_terbaik_v4`)

> [!IMPORTANT]
> **Keterangan Metodologi (`SERAH_TERIMA.md`):**
> 1. **100% Non-LLM di dalam sistem:** Peringkas (`T5-base 275M`), penapis linguistik (`PenyaringV4`), penyemat (`KR-SBERT 110M`), maupun verifikator NLI (`KLUE-RoBERTa 110M` & `KLUE-RoBERTa-Large 337M`) sama sekali tidak menggunakan LLM generatif besar.
> 2. **Penilai LLM (bukan manusia):** Penilaian fakta buta pada `buta_bc4/` (`75` kalimat unik baru di `ch001, ch004, ch007, ch010, ch013, ch016`, digabung konsisten dengan kalimat identik dari sesi `buta_bc2` & `buta_bc3`) dilakukan oleh **penilai LLM (bukan manusia)** secara buta sebelum `buta_bc4/kunci.csv` dibuka.
> 3. **Zero Leakage:** **26 chapter uji resmi** (`evaluasi_manusia/kunci.csv`) dan model utama `t5_806_s0`, `t5L_teks_806_s0`, `t5_bc_s0`, `t5L_bc_s0`, `manhwa_nli_s0` tetap utuh dan tidak disentuh.

---

## Ringkasan Eksekutif & Putusan Jujur

Eksperimen `v4` menguji tiga peningkatan berbasis data galat `v3`:
1. **`Manhwa-NLI v2`** dengan premis jendela dialog kronologis (`seed_k=5, radius=1, max_lines=12`), 6–7 tipe *hard negatives* (`swap`, `dir_swap`, `mood_flip`, `neg`, `voc_unknown`, `cross`, `clause_mix`), kalibrasi suhu (*temperature scaling* pada `VAL_CHS`), serta uji dua arsitektur (`Huffon/klue-roberta-base-nli` vs `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` -> *fallback* otomatis ke `klue/roberta-large`).
2. **Latih ulang generator `T5-base B+C v4` (`seed 0` & `seed 1`)** selaras format `bersih_gabung_v4` (dengan penjaga dedup) memakai *Multi-Negative Contrastive Margin Loss* (`K_NEG=2`: aktor/arah + modalitas/polaritas).
3. **Peningkatan deterministik pasca-generasi:** `PenyaringV4` (penutupan celah subjek `~라고/다고/냐고/자고 한다/했다` dan subjek `내레이션` yang tidak valid) serta **`salvage_clauses` dua arah** (penyelamatan klausa ke-1 dan ke-2 pada kalimat majemuk).

**Hasilnya jujur dan sangat informatif — sebagian komponen menang, namun generator baru mengalami regresi sehingga `v3` tetap menjadi juara utama:**
1. **`Manhwa-NLI v2` (`v2_ensemble = 0,5 × v2_roberta + 0,5 × klue/roberta-large`) berhasil memisahkan kalimat `Benar` vs `Sebagian salah + Salah`**:
   - Pada *benchmark* *zero-leakage* `buta_bc2 semua 4 metode + cek (N=171)`, `AUC(Benar vs Semua)` melonjak **`0,7347 -> 0,7926` (`+0,058`)** (`auc_all_cl = 0,7963`) sekaligus melampaui `v1` di `AUC(Benar vs Salah)` (**`0,7999` vs `0,7932`**).
   - Dipasangkan dengan generator `t5_bc_s0` lama (`t5_v3_beam0_nli2`), skor fakta mencapai **`0,844`** (`0/6` bab kosong, `75,0% Benar`, `6,2% Salah` di `nli2_ens >= 0,80`) hingga **`0,893`** (`85,7% Benar`, `0% dikarang` di `nli2_ens >= 0,83`, meski `ch004` kosong), sedikit di bawah `v3` pada jumlah kalimat benar absolut (`2,00` vs `2,33–2,50 benar/ch`).
2. **`salvage_clauses` dua arah terbukti efektif:** dari `7` kalimat majemuk yang diselamatkan khusus oleh `t5_v4_beam0_salvage`, **`6/7` (`85,7%`) bernilai `Benar` penuh**, menaikkan skor fakta `t5_v4_beam0 (+v4+ens 0,80)` dari `0,595` (`1,50 benar/ch`) menjadi **`0,648` (`2,33 benar/ch`)**.
3. **Namun generator baru `T5-base B+C v4` (`t5_bc_v4_s0/s1`) lebih buruk pada kebenaran fakta (`0,500 -> 0,456`) walaupun `val_loss` dan `ROUGE` membaik (`val_loss_gab: 1,538 -> 1,487`, `ROUGE-1_kal: 0,174 -> 0,192`)!**
   - Penalti *contrastive* ganda (`K_NEG=2`) yang dilatih lebih panjang (`6–7` epoch vs `4` epoch di `v3`) mendorong model mengambil jalan pintas menggunakan kata ganti samar `"그는 ..."` (*"dia ..."*), sesekali menggabungkan dua nama (`양수원`), dan lebih sering menukar pembicara di adegan ramai (`tokoh_tertukar` mentah naik `35,0% -> 45,6%`).
   - Akibatnya, baik `t5_v4_beam0_salvage` (`0,648` di `ens 0,80`) maupun `t5_v4_ens2_rerank` (`0,638`) kalah dari **`v3` (`t5_bc_v3_beam0`: `0,810–0,882` dan `t5_ens_v3_rerank`: `0,733` dengan `3,33 benar/ch`)**.

**Kesimpulan Keputusan:** Jangan gunakan bobot generator baru `model/t5_bc_v4_s0/s1`. Kunci pemenang **`v3` (`model/t5_bc_s0` + `model/manhwa_nli_s0` / opsi `t5_ens_v3_rerank`)**, dengan memetik 2 perbaikan deterministik dari `v4` (2 baris penjaga dedup input + perluasan regex `PenyaringV4`) sebelum menjalankan **1× uji resmi 26 chapter `evaluasi_manusia/kunci.csv`**.

---

## 1. Adu Backbone & Kalibrasi `Manhwa-NLI v2`

- `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` lolos *smoke test* 1 batch awal (`loss=0,7351`, VRAM `3,33 GB`), tetapi mengalami *NaN loss* (`Non-finite loss di epoch 1 batch 2: nan`) dalam presisi campuran `bf16` (ketidakstabilan numerik *disentangled attention* DeBERTa-v3). Sesuai rencana, skrip [latih_manhwa_nli_v2.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_latih_terbaik_v4/latih_manhwa_nli_v2.py) otomatis melakukan *fallback* ke **`klue/roberta-large`** (`bs=8, accum=2, lr=1e-5`, `9,40 GB` peak VRAM).
- Distribusi data latih `acuan/adegan_latih.csv` (`743` unit latih = `1.228` pos + `4.110` hard neg; `63` unit validasi): `pos=1.327`, `swap=1.195`, `cross=1.226`, `neg=871`, `clause_mix=341`, `mood_flip=238`, `dir_swap=136`, `voc_unknown=103`.

| Model | Backbone | Epoch Terbaik | `val_auc_orig` | `val_auc_swap` | `val_auc_gab` | Suhu `T` | NLL Val (`sebelum -> sesudah`) |
|---|---|---:|---:|---:|---:|---:|---|
| `v1_roberta` *(lama)* | `Huffon/klue-roberta-base-nli` | 4 | 0,8849 | 0,8790 | 0,8820 | 1,000 | — |
| `v2_roberta` | `Huffon/klue-roberta-base-nli` | 5 | **0,8967** | **0,8957** | **0,8962** | 1,922 | `0,4317 -> 0,3455` |
| `v2_mdeberta` *(fallback)* | `klue/roberta-large` | 5 | 0,8956 | 0,8929 | 0,8943 | 2,226 | `0,4676 -> 0,3433` |

### *Benchmark Zero-Leakage* (`eval_nli_v2_benchmark.csv`, kalimat terlabel `ch001–ch016` sebelumnya)

| Dataset & Subset | Model | `n` | `AUC(Benar vs Salah)` | `AUC(Benar vs Semua)` | `AUC(Benar vs Salah)` *(klausa)* | `AUC(Benar vs Semua)` *(klausa)* |
|---|---|---:|---:|---:|---:|---:|
| `buta_bc2` semua 4 metode + cek | `v1_roberta` | 171 | 0,7932 | 0,7347 | 0,7989 | 0,7392 |
| `buta_bc2` semua 4 metode + cek | `v2_roberta` | 171 | 0,7847 | 0,7760 | 0,7726 | 0,7848 |
| `buta_bc2` semua 4 metode + cek | `v2_mdeberta` *(large)* | 171 | 0,7721 | 0,7703 | 0,7788 | 0,7688 |
| `buta_bc2` semua 4 metode + cek | **`v2_ensemble`** | 171 | **0,7999** | **0,7926** | **0,7990** | **0,7963** |
| `buta_bc2` `t5_bc_beam + cek` | `v1_roberta` | 42 | 0,8209 | 0,7494 | 0,8102 | 0,7659 |
| `buta_bc2` `t5_bc_beam + cek` | **`v2_roberta`** | 42 | **0,8824** | 0,7776 | **0,8663** | **0,8271** |
| `buta_bc2` `t5_bc_beam + cek` | **`v2_ensemble`** | 42 | **0,8824** | **0,7929** | **0,8663** | 0,8235 |
| `buta_bc3` semua 3 varian + saring_v3 | `v1_roberta` | 114 | 0,7608 | 0,7826 | 0,7451 | 0,7746 |
| `buta_bc3` semua 3 varian + saring_v3 | **`v2_ensemble`** | 114 | **0,7918** | **0,7923** | **0,7975** | **0,8240** |
| `buta_bc3` `t5_bc_v3_beam0 + saring_v3` | **`v1_roberta`** | 35 | **0,9125** | **0,9167** | **0,8792** | **0,8933** |
| `buta_bc3` `t5_bc_v3_beam0 + saring_v3` | `v2_ensemble` | 35 | 0,8833 | 0,8067 | 0,8500 | 0,8367 |

---

## 2. Pelatihan Ulang `T5-base B+C v4` (`latih_bc_v4.py`)

| Model | Epoch Terbaik | `loss_latih` | `val_loss_orig` | `val_loss_swap` | `val_loss_gab` | `val_acc_orig` | `val_acc_swap` | `val_acc_multi` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `t5_bc_s0` *(v1, K=1)* | 4 / 7 | 3,2068 | 1,5120 | 1,5642 | 1,5381 | 0,9167 | 0,8833 | — |
| `t5_bc_v4_s0` *(K=2)* | 7 / 10 | 2,8905 | 1,4726 | 1,5022 | **1,4874** | 0,9048 | **0,9048** | 0,9472 |
| `t5_bc_v4_s1` *(K=2)* | 6 / 9 | 2,9558 | 1,4760 | 1,5218 | 1,4989 | **0,9206** | 0,8571 | 0,9390 |

Metrik otomatis 16 chapter ([hasil_otomatis_v4.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_latih_terbaik_v4/hasil_otomatis_v4.csv)) sempat terlihat menjanjikan: `t5_v4_beam0 (semua)` menaikkan `rouge1_kal` dari `0,174` ke `0,192` dan `t5_v4_ens2_rerank` mencetak `0/16` bab kosong di semua ambang hingga `0,85`. Namun evaluasi fakta buta di bawah ini sekali lagi membuktikan bahwa metrik permukaan tidak mencerminkan kebenaran isi.

---

## 3. Hasil Penilaian Buta `v4` vs `v3` vs `v2` (`6` Chapter — Penilai LLM Bukan Manusia)

Data lengkap tersedia di [kalimat_dinilai_v4.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_latih_terbaik_v4/buta_bc4/kalimat_dinilai_v4.csv) dan [hasil_perbandingan_v4_vs_v3.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_latih_terbaik_v4/buta_bc4/hasil_perbandingan_v4_vs_v3.csv). Sebanyak `75` kalimat unik baru (`ch001:14`, `ch004:13`, `ch007:9`, `ch010:16`, `ch013:12`, `ch016:11`) dinilai buta (`Benar: 22`, `Sebagian salah: 29`, `Salah: 24`), lalu digabung konsisten dengan `buta_bc2` + `buta_bc3`.

### 3.1 Tabel Utama Perbandingan

| Sumber | Gate Saring | `n` | `kal/ch` | `zero_ch` | `skor_fakta` | `skor_fakta_ch` | `benar` | `benar/ch` | `sebagian` | `salah+T` | `tertukar` | `dikarang` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kobart_asli` *(v2)* | `+ cek` | 48 | 8,000 | 0 | 0,406 | 0,426 | 25,0% | 2,000 | 31,2% | 43,8% | 12,5% | 8,3% |
| `t5_bc_beam` *(v2)* | `+ cek + mnli(0,96)` | 23 | 3,833 | 1 | 0,739 | 0,641 | 60,9% | 2,333 | 26,1% | 13,0% | 13,0% | 8,7% |
| **`t5_bc_v3_beam0`** *(v3)* | `semua` | 60 | 10,000 | 0 | 0,500 | 0,479 | 31,7% | 3,167 | 36,7% | 31,7% | 35,0% | 23,3% |
| **`t5_bc_v3_beam0`** *(v3)* | **`+ saring_v3 + mnli(0,96)`** | **21** | **3,500** | **0** | **0,810** | **0,810** | **71,4%** | **2,500** | 19,0% | **9,5%** | 14,3% | **4,8%** |
| **`t5_bc_v3_beam0`** *(v3)* | **`+ saring_v3 + mnli(0,97)`** | **17** | **2,833** | **0** | **0,882** | **0,854** | **82,4%** | **2,333** | 11,8% | **5,9%** | **5,9%** | 5,9% |
| **`t5_ens_v3_rerank`** *(v3)* | **`+ saring_v3 + mnli(0,97)`** | **30** | **5,000** | **0** | **0,733** | **0,704** | **66,7%** | **3,333** | 13,3% | **20,0%** | **16,7%** | **3,3%** |
| `t5_v3_beam0_nli2` *(v4)* | `+ v4 + nli2_ens(0,80)` | 16 | 2,667 | **0** | 0,844 | 0,785 | 75,0% | 2,000 | 18,8% | 6,2% | 6,2% | 12,5% |
| **`t5_v3_beam0_nli2`** *(v4)* | **`+ v4 + nli2_ens(0,83)`** | 14 | 2,333 | 1 | **0,893** | **0,867** | **85,7%** | 2,000 | 7,1% | 7,1% | 7,1% | **0,0%** |
| `t5_v3_beam0_nli2` *(v4)* | `+ v4 + nli2_rob(0,80)` *(tunggal)* | 21 | 3,500 | 0 | 0,762 | 0,726 | 61,9% | 2,167 | 28,6% | 9,5% | 19,0% | 9,5% |
| `t5_v4_beam0` *(v4)* | `semua` | 57 | 9,500 | 0 | 0,456 | 0,448 | 22,8% | 2,167 | 45,6% | 31,6% | 45,6% | 12,3% |
| `t5_v4_beam0` *(v4)* | `+ v4 + nli2_ens(0,80)` | 21 | 3,500 | 0 | 0,595 | 0,536 | 42,9% | 1,500 | 33,3% | 23,8% | 23,8% | 9,5% |
| `t5_v4_beam0` *(v4)* | `+ v4 + nli2_ens(0,85)` | 10 | 1,667 | 1 | 0,750 | 0,767 | 60,0% | 1,000 | 30,0% | 10,0% | 10,0% | 10,0% |
| `t5_v4_beam0_salvage` *(v4)* | `semua` | 57 | 9,500 | 0 | 0,474 | 0,465 | 28,1% | 2,667 | 38,6% | 33,3% | 40,4% | 12,3% |
| `t5_v4_beam0_salvage` *(v4)* | `+ v4 + nli2_ens(0,80)` | 27 | 4,500 | 0 | 0,648 | 0,564 | 51,9% | 2,333 | 25,9% | 22,2% | 22,2% | 7,4% |
| `t5_v4_beam0_salvage` *(v4)* | `+ v4 + nli2_ens(0,85)` | 12 | 2,000 | 1 | 0,792 | 0,767 | 66,7% | 1,333 | 25,0% | 8,3% | 8,3% | 8,3% |
| `t5_v4_ens2_rerank` *(v4)* | `semua` | 47 | 7,833 | 0 | 0,532 | 0,517 | 36,2% | 2,833 | 34,0% | 29,8% | 29,8% | 12,8% |
| `t5_v4_ens2_rerank` *(v4)* | `+ v4 + nli2_ens(0,80)` | 29 | 4,833 | **0** | 0,638 | 0,600 | 48,3% | 2,333 | 31,0% | 20,7% | 27,6% | 6,9% |
| `t5_v4_ens2_rerank` *(v4)* | `+ v4 + nli2_ens(0,85)` | 16 | 2,667 | **0** | 0,625 | 0,611 | 50,0% | 1,333 | 25,0% | 25,0% | 25,0% | 6,2% |
| `t5_v4_ens2_rerank` *(v4)* | `+ v4 + nli2_rob(0,80)` *(tunggal)* | 32 | 5,333 | **0** | 0,641 | 0,597 | 46,9% | 2,500 | 34,4% | 18,8% | 25,0% | 6,2% |

### 3.2 Rincian Per Chapter & Uji Wilcoxon (`n=6`)

- `v3: t5_bc_v3_beam0 (+v3+m96)`: `ch001:6(0,92)` | `ch004:3(0,17)` | `ch007:1(1,00)` | `ch010:5(0,90)` | `ch013:2(1,00)` | `ch016:4(0,88)`
- `v3: t5_ens_v3_rerank (+v3+m97)`: `ch001:7(1,00)` | `ch004:5(0,50)` | `ch007:3(0,33)` | `ch010:4(1,00)` | `ch013:7(0,64)` | `ch016:4(0,75)`
- `v4: t5_v3_beam0_nli2 (+v4+ens.80)`: `ch001:3(1,00)` | `ch004:1(0,50)` | `ch007:2(0,50)` | `ch010:4(0,88)` | `ch013:3(0,83)` | `ch016:3(1,00)`
- `v4: t5_v4_beam0_salvage (+v4+ens.80)`: `ch001:6(0,83)` | `ch004:4(0,50)` | `ch007:2(0,00)` | `ch010:5(0,80)` | `ch013:4(0,50)` | `ch016:6(0,75)`
- `v4: t5_v4_ens2_rerank (+v4+ens.80)`: `ch001:5(0,80)` | `ch004:3(0,50)` | `ch007:3(0,33)` | `ch010:7(0,71)` | `ch013:5(0,50)` | `ch016:6(0,75)`

Uji Wilcoxon berpasangan (`n=6`):
- `t5_v4_beam0 (semua)` vs `t5_bc_v3_beam0 (semua)`: `skor_fakta` `0,479 -> 0,448` (`-0,031`, M=3/K=3, `p=0,562`), `benar_per_ch` `3,167 -> 2,167` (`-1,000`, M=1/S=1/K=4, `p=0,250`), `tokoh_tertukar` `0,380 -> 0,478` (`+0,098`, naik di 4/6 chapter).
- `t5_v4_beam0_salvage (+v4+ens.80)` vs `v3 t5_bc_v3_beam0 (+v3+m96)`: `skor_fakta` `0,810 -> 0,564` (`-0,246`, M=1/K=5, `p=0,219`).
- `t5_v4_ens2_rerank (+v4+ens.80)` vs `v3 t5_ens_v3_rerank (+v3+m97)`: `skor_fakta` `0,704 -> 0,600` (`-0,105`, M=0/S=3/K=3, `p=0,250`), `benar_per_ch` `3,333 -> 2,333` (`-1,000`, `p=0,312`).

---

## 4. Analisis Akar Masalah & Contoh Konkret (Korea + Terjemahan Indonesia)

### A. Mengapa `salvage_clauses` Dua Arah Terbukti Bermanfaat
Dari 7 kalimat majemuk rusak di `t5_v4_beam0` yang diganti dengan klausa mandiri ber-`pf_comb >= 0,78`, **6 kalimat bernilai `Benar`**:
1. `ch001 #09` (**`Benar`**, `comb=0,817`): `박동은 고백은 직접 만나서 말로 해야 한다고 한다.`
   - *Terjemahan:* "Park Dong berkata bahwa pernyataan cinta harus disampaikan langsung secara lisan." (Dipecah bersih dari kalimat majemuk yang sebelumnya menggabungkan tuduhan salah bahwa Kim Harang mengirim surat.)
2. `ch004 #03` (**`Benar`**, `comb=0,783`): `양진수는 박동에게 선생에게 꼰지를 것 같다고 한다.`
   - *Terjemahan:* "Yang Jinsu berkata kepada Park Dong sepertinya (Ji Suwon) akan mengadu ke guru." (Menyelamatkan klausa ke-1 yang benar, membuang klausa ke-2 yang tertukar pembicaranya.)
3. `ch016 #06` (**`Benar`**, `comb=0,889`): `설효림은 속으로 얼빵이가 짠한 모습만 떠올랐다고 생각한다.`
   - *Terjemahan:* "Seol Hyorim berpikir dalam hati bahwa hanya sosok kasihan si Bego (Ji Suwon) yang terus terbayang."

### B. Mengapa Generator Baru `t5_bc_v4` Mengalami Regresi
1. **Penghindaran Nama Tokoh -> Kata Ganti Samar `"그는"` (`Format rusak`):**
   - `ch010-W01`: `그는 5층 교직원 화장실이 최고라며 담배 냄새가 난다고 말한다.` (*"Dia berkata toilet guru lantai 5 paling bagus dan mencium bau rokok."* — nama `김인섭` menghilang menjadi `"dia"`.)
   - `ch010-W14`: `그는 짱에게 받은 인정이 자신에게 좋은 원동력이 되었다고 생각한다.` (*"Dia berpikir pengakuan dari jjang menjadi dorongan baik..."* — nama `지수원` hilang.)
   - `ch013-W08`: `그는 어젯밤부터 기대했다고 속으로 말한다.` (*"Dia membatin sudah menantikannya sejak semalam."* — nama `지수원` hilang.)
   - Penalti `K_NEG=2` terhadap dua tipe kesalahan tokoh membuat generator lebih memilih subjek pronomina samar `"그는"` daripada menyebut nama spesifik.
2. **Pencampuran Nama & Kesalahan Tokoh Tambahan (`ch001`, `ch007`):**
   - `ch001-W01` (`Sebagian salah`): `양진수가 양수원을 때리고 박동은 어디서 구했는지 묻는다.` (*"Yang Jinsu memukul **Yang Suwon** dan Park Dong bertanya dapat dari mana."* — menggabungkan marga `양` dari `양진수` dengan `수원` dari `지수원`.)
   - `ch007` anjlok ke `0,19`: misalnya `ch007-W01` (`오인호의 집에서 김인섭은 주말에도 그림을 그리는 오인호를 보며...` — *"Di rumah Oh Inho, Kim Inseop melihat **Oh Inho** yang menggambar di akhir pekan..."* padahal yang menggambar adalah Ji Suwon).
3. **Satu Celah Regex kecil di `PenyaringV4` yang Terdeteksi (`ch016-W02`):**
   - `지수원이 몸이 아프다고 하자 내레이션이 뼈를 내주고 점수를 취한다.` (*"Ketika Ji Suwon mengaku sakit, narasi mengorbankan tulang demi meraih poin."*) masih lolos (`lolos_v4=True`) karena regex `RE_NARR_START` hanya memeriksa `^내레이션(?:은|이)` di **awal kalimat**, belum di klausa ke-2. Mengubahnya ke `(?<![가-힣])내레이션(?:은|이)\s+` di mana saja dalam kalimat langsung menutup celah ini.

---

## 5. Rekomendasi Final untuk Langkah Akademik Berikutnya

1. **Pemenang tetap `v3`** (`model/t5_bc_s0` sebagai generator):
   - **Untuk tugas kuliah Text Mining (simpel, ringkas, presisi tinggi):** **`v3: t5_bc_v3_beam0 + Penyaring + Manhwa-NLI v1 (0,96/0,97)`** (`skor_fakta = 0,810–0,882`, `71,4%–82,4% Benar penuh`, `0/6` bab kosong).
   - **Untuk mode cakupan lebih penuh (~5 kalimat/bab):** **`v3: t5_ens_v3_rerank + Penyaring + Manhwa-NLI v1 (0,97)`** (`3,33 benar/ch`, `skor_fakta = 0,733`, `0/16` bab kosong).
2. **Perbaikan deterministik dari `v4` yang layak dipindahkan ke skrip kunci final (tanpa mengganti `t5_bc_s0`):**
   - Penjaga dedup `bersih_gabung` (menghapus baris berulang tanpa mengubah kalimat sehat),
   - Perluasan `RE_SPEECH_SUBJ` (`~라고/다고/냐고/자고 한다/했다`) dan cek `내레이션(?:은|이)` lintas klausa,
   - Opsional `salvage_clauses` dua arah pada kalimat majemuk yang gagal gate utama (karena terbukti `6/7 Benar`!).
3. **Siap masuk ke Uji Resmi 26 Chapter (`evaluasi_manusia/kunci.csv`):** setelah memindahkan perbaikan deterministik tersebut ke paket final, jalankan **1× evaluasi buta resmi pada 26 chapter uji** + **evaluasi manusia mini (~30–50 kalimat oleh pengguna/tim untuk Cohen's kappa)**, lalu perbarui `laporan_akhir.ipynb` & `presentasi_byeolisam.pptx`.
