# Catatan Tahap 3 Opsi C: Verifikator `Manhwa-NLI v3` (*Zero-Leakage* pada `rem15`)

## 1. Ringkasan Eksekutif & Kepatuhan Protokol

- **100% Non-LLM pada latih dan inferensi**: Generator ringkasan (`T5-v6`, [t5_opsi_c_v6_s0](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/model/t5_opsi_c_v6_s0)) maupun seluruh verifikator kandidat (`v3_rob_syn_oof`, `v3_rob_full`, `v3_rob_focused` berbasis `Huffon/klue-roberta-base-nli`, dan `v3_mdeb_focused` berbasis `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`) berjalan **100% tanpa LLM**.
- **Transparansi sumber label evaluasi**: Label kualitas ringkasan pada set validasi `VAL_UJI_10` ([kalimat_dinilai_26ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/buta_resmi/kalimat_dinilai_26ch.csv)) serta set uji buta `rem15` (`15` chapter: [kalimat_dinilai_t2_15ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap2/buta_t2/kalimat_dinilai_t2_15ch.csv) dan [kalimat_dinilai_15ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_opsi_a_15ch/buta_opsi_a/kalimat_dinilai_15ch.csv)) berasal dari **penilaian juri LLM (bukan anotator manusia)**.
- **Zero-leakage & perlindungan 8 chapter cadangan (`CADANGAN8`)**: Penambangan *hard-negative* 5-fold OOF (`oof_t5_v6_806.json`, `mined_oof_pairs.csv`), pembangunan data latih ([data_nli_v3_focused.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap3/data_nli_v3_focused.json)), pelatihan, kalibrasi suhu, dan penguncian ambang (`config_terkunci_t3.json`) **sama sekali tidak menyentuh `rem15` maupun `CADANGAN8`** (`0` irisan chapter). Skrip produksi [paket_memori_nonllm.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/paket_memori_nonllm.py), `hybrid_rag`, serta `8` chapter cadangan bersih juga tidak tersentuh.

---

## 2. Perbaikan Stabilitas `mDeBERTa-v3` & Seleksi Validasi (`VAL_UJI_10` + `VAL_CHS_HARD`)

### Akar Masalah `NaN` pada `mDeBERTa-v3` & Solusi
Checkpoint `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` membawa konfigurasi default `torch.float16` (`config.torch_dtype = float16`), sehingga pemuatan default tanpa penegasan tipe memicu *underflow* / `NaN` pada `AdamW` di langkah optimasi pertama. Setelah fungsi `load_nli_backbone` di [latih_manhwa_nli_v3.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap3/latih_manhwa_nli_v3.py) diperbaiki untuk memuat bobot master `dtype=torch.float32` (`.float().to(DEV)`) dengan `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`, [latih_manhwa_nli_v3_focused.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap3/latih_manhwa_nli_v3_focused.py) melatih `v3_mdeb_focused` (`max_prem_toks=280`, `max_length=340`, `bs=8x2`, `lr=1.5e-5`, `fp32_eval=true`) 5 epoch bersih tanpa `NaN` (`peak_vram=4.08 GB`, `ep_best=3`, suhu `T=2.7066`, `NLL 0.7470 -> 0.6119`).

### Hasil Benchmark Validasi Terkunci ([val_benchmark_t3.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap3/val_benchmark_t3.csv))

| Model | `VAL_UJI_10` (Semua) `NS` | `Benar` | `VAL_UJI_10 (v5)` `NS_u` | `Benar_u` | `VAL_CHS_HARD` (`410`) | `sel_score` (`p_u`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1_unit_asli` (pembanding) | 0.7257 | 0.7953 | 0.7111 | 0.7585 | 0.7388 | 0.7361 |
| `v1_unit_v6` | 0.6587 | 0.7454 | 0.6463 | 0.7084 | 0.7388 | 0.6978 |
| `v3_rob_syn_oof` (`440` tok) | 0.6534 | 0.7903 | 0.6011 | 0.7463 | 0.8217 | 0.7230 |
| `v3_rob_full` (`440` tok) | 0.6741 | 0.8077 | 0.6447 | 0.7662 | 0.8524 | 0.7544 |
| **`v3_rob_focused`** (`260` tok, **winner**) | 0.6277 | 0.8494 | 0.6669 | **0.8516** | 0.8421 | **0.7869** |
| `v3_mdeb_focused` (`280` tok, FP32) | 0.6522 | 0.8464 | 0.6311 | 0.8176 | 0.8502 | 0.7663 |
| **`v3_ens_foc`** (`rob_foc + mdeb_foc`) | 0.6498 | **0.8709** | 0.6573 | **0.8606** | **0.8711** | **0.7963** |
| `v3_ens_all` (`rob_full + mdeb_foc`) | 0.6664 | 0.8423 | 0.6400 | 0.8075 | **0.8739** | 0.7738 |
| `v3_ens_rob` (`rob_full + rob_foc`) | 0.6573 | 0.8470 | 0.6682 | 0.8310 | 0.8673 | 0.7888 |

- Sesuai aturan seleksi terkunci di [config_terkunci_t3.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap3/config_terkunci_t3.json), ensemble dipilih hanya jika unggul `>= +0.010` di `sel_score` atas model tunggal terbaik (`0.7963 - 0.7869 = +0.0094`), sehingga kandidat yang terkunci untuk evaluasi gerbang `rem15` adalah **`v3_rob_focused`** (`T=1.8028`) dengan `tau_std = 0.6283` (`VAL_UJI_10 v5`: `n=40`, `42.11%`, `10/10` chapter, `skor_fakta=0.8000`, `benar_pct=0.7250`) dan `tau_strict = 0.7938` (`n=18`, `8/10` chapter, `skor_fakta=0.9722`, `benar_pct=0.9444`). Semua model terfokus lolos batas re-plan (`replan_triggered = false`).

---

## 3. Bake-off Diskriminasi Verifikator pada `rem15` ([auc_v3_tahap3.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap3/auc_v3_tahap3.csv))

Pada tolok ukur utama kalimat atomik Tahap 2 (`t2_lolos_v5`, `n=160`) dan seluruh pool Tahap 2 (`t2_semua_206`, `n=206`), verifikator baru **`v3_mdeb_focused`** dan **`v3_ens_foc`** menunjukkan lompatan daya pisah nyata atas `v1`:

| Verifikator | `t2_lolos_v5` `Benar` ROC-AUC (`95% CI`) | `PR-AUC` | `t2_lolos_v5` `Non-Salah` ROC-AUC (`95% CI`) | `PR-AUC` | `t2_semua_206` `Benar` / `NS` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v1_ch` / `v1_cl` | 0.6361 (0.5457–0.7250) | 0.4887 | 0.6079 (0.5186–0.7004) | 0.5971 | 0.6777 / 0.6693 |
| `v1_unit` | 0.6744 (0.5839–0.7631) | 0.5259 | 0.6631 (0.5742–0.7463) | 0.6412 | 0.6996 / 0.7040 |
| `v1_comb` | 0.6642 (0.5745–0.7515) | 0.5347 | 0.6515 (0.5639–0.7393) | 0.6406 | 0.7011 / 0.7065 |
| `v3_rob_syn_oof` | 0.6326 (0.5433–0.7184) | 0.4964 | 0.6273 (0.5387–0.7144) | 0.6424 | 0.6717 / 0.6687 |
| `v3_rob_full` | 0.6967 (0.6119–0.7786) | 0.5951 | 0.6505 (0.5632–0.7355) | 0.6956 | 0.7028 / 0.6587 |
| `v3_rob_focused` *(terkunci)* | 0.7197 (0.6377–0.7974) | 0.5484 | 0.6631 (0.5761–0.7509) | 0.6603 | 0.7334 / 0.6774 |
| **`v3_mdeb_focused`** | 0.7630 (0.6850–0.8360) | **0.6439** | **0.7363** (0.6541–0.8142) | **0.7621** | 0.7676 / **0.7428** |
| **`v3_ens_foc`** (`rob_foc+mdeb_foc`) | **0.7657** (0.6894–0.8373) | 0.6244 | 0.7222 (0.6386–0.8022) | 0.7328 | **0.7783** / 0.7373 |

- **Signifikansi bootstrap selisih AUC (`5000x`, `t2_lolos_v5`)**:
  - `v3_ens_foc` mengungguli `v3_rob_focused` secara signifikan pada **`Non-Salah` (`+0.0591`, 95% CI `[+0.0240, +0.0969]`, `p_boot = 0.0008`)** maupun **`Benar` (`+0.0460`, 95% CI `[+0.0082, +0.0847]`, `p_boot = 0.0156`)** (dan di `t2_semua_206` masing-masing `p_boot = 0.0000` dan `0.0084`).
  - `v3_rob_focused` vs `v1_unit`: `+0.0453` (`Benar`, `p_boot = 0.3812`) dan `+0.0000` (`Non-Salah`), sedangkan vs `v1_ch` naik `+0.0836` (`Benar`) dan `+0.0552` (`Non-Salah`).
- **Catatan kalimat majemuk (`ctrl_v3_102`, `n=102`)**: Pada target `Benar`, `v3_mdeb_focused` (`ROC-AUC = 0.7310`, `PR-AUC = 0.6572`) tetap unggul jauh atas `v1_unit` (`0.5994`) dan `v1_cl` (`0.7029`). Pada target `Non-Salah`, `v1_cl` (`0.6937`) unggul atas model atomik `v3_rob_focused` (`0.5902`) karena `ctrl_v3_102` didominasi kalimat majemuk dan `v3` dilatih/diterapkan pada kalimat utuh atomik tanpa pemecahan klausa `v1_cl`.

---

## 4. Perbandingan Berpasangan pada `rem15` ([hasil_tahap3_15ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap3/hasil_tahap3_15ch.csv) & [uji_statistik_tahap3.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap3/uji_statistik_tahap3.csv))

| Tahap / Metode | Saring Terkunci | `n` (`kal/ch`, `zero`) | Skor Fakta Mikro (`±95% CI`) | Skor Fakta Makro /ch | `Benar/ch` (`Benar%`) | `Salah%` | `Tokoh Tertukar%` | `Compound%` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Control v3** (`control_v3_rerank`) | `+ v1(0.97)+fb2` | 60 (4.00, 0) | 0.6250 (±0.1210) | 0.6515 | 1.80 (45.00%) | 20.00% | 25.00% | 38.33% |
| **Control v3 Strict** | `+ rag_strict` | 25 (1.67, 4) | 0.7400 (±0.1391) | 0.7955 | 0.93 (56.00%) | 8.00% | 8.00% | 32.00% |
| **Tahap 2** (`v6_atomik_v1rerank`) | `+ v5+v1(0.97)+fb2` | 57 (3.80, 0) | 0.5965 (±0.1145) | 0.6410 | 2.00 (52.63%) | 33.33% | 31.58% | 5.26% |
| **Tahap 2 `beam0`** | `+ v5+v1(0.97)+fb2` | 54 (3.60, 0) | 0.6019 (±0.1248) | 0.6337 | 1.93 (53.70%) | 33.33% | 33.33% | 3.70% |
| **Tahap 3** (`v6_atomik_v1rerank`) | `+ v5 + v3(tau_std)+fb2` | 58 (3.87, 0) | 0.6638 (±0.0932) | 0.6292 | **2.33** (60.34%) | 27.59% | 24.14% | 3.45% |
| **Tahap 3 Fokus Posisi** | `+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2` | 53 (3.53, 0) | **0.6792** (±0.1019) | 0.6402 | 2.20 (**62.26%**) | 26.42% | 24.53% | 3.77% |
| **Tahap 3 `beam0` Fokus** | `+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2` | 51 (3.40, 0) | 0.6667 (±0.1161) | 0.6357 | 2.07 (60.78%) | 27.45% | **21.57%** | 3.92% |
| **Tahap 3 `v3_and_v1`** | `+ v5 + v3_and_v1` | 28 (1.87, 3) | **0.7321** (±0.1717) | **0.7188** | 1.27 (**67.86%**) | 21.43% | 25.00% | **0.00%** |
| **Tahap 3 Strict** | `+ v5 + pos<=1 + no_ilhaeng + v3(tau_strict)` | 13 (0.87, 8) | 0.6923 (±0.2333) | 0.7024 | 0.53 (61.54%) | 23.08% | 23.08% | **0.00%** |

### Temuan Uji Statistik & Kalibrasi Gerbang
1. **Perbaikan kualitas kalimat lolos standar (`fb2`, `0` chapter kosong)**: Dibandingkan Tahap 2 (`+ v5+v1(0.97)+fb2`) maupun Control (`+ v1(0.97)+fb2`), Tahap 3 (`+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2`) menaikkan proporsi kalimat **Benar** dari **45.00%** (Control) dan **52.63%** (Tahap 2) menjadi **62.26%** (`2.20`–`2.33` kalimat Benar/chapter vs `1.80` Control dan `2.00` Tahap 2), menaikkan skor fakta mikro menjadi **0.6792** (`+0.0827` dari Tahap 2, `+0.0542` dari Control), dan menekan `tokoh_tertukar_pct` dari `31.58%` -> `24.14%–24.53%` (`21.57%` pada `beam0`).
2. **Belum signifikan pada makro per-chapter (`uji_statistik_tahap3.csv`)**: Selisih makro `skor_fakta` antar chapter belum signifikan (`-0.0008`, `p_holm=1.0` vs Tahap 2; `-0.0113`, `p_holm=1.0` vs Control; `benar_per_ch +0.3333` pada `tau_std+fb2` memiliki `p_wilcoxon=0.1655`, `p_holm=0.6292`). Penyebab utamanya dua hal: (a) mekanisme fallback `fb2` tetap memaksa `2` kalimat lolos meski keduanya di bawah `tau_std`, dan (b) `T5-v6` masih sering menukar peran tokoh di kandidat sumber sehingga pembatasan generator (`beam0`/kandidat) ikut membatasi langit-langit skor.
3. **Kenapa `tau_strict = 0.7938` terlalu ketat (`zero_ch=8`)**: Berbeda dengan `VAL_UJI_10` di mana `T=1.8028` masih memberi `18/95` kalimat `>= 0.7938`, di `rem15` rata-rata skor terkalibrasi kalimat `Benar` untuk `v3_rob_focused` berada di `0.6304–0.6391`, sehingga `0.7938` memangkas `rem15` terlalu tajam (`benar_per_ch` turun menjadi `0.53`, `p_holm=0.0256` vs Tahap 2 strict). Sebaliknya kombinasi `v3_and_v1` menjaga `skor_fakta=0.7321`, `67.86%` Benar, `1.27` Benar/ch, `0%` kalimat majemuk, dan hanya `3` chapter kosong (lebih banyak kalimat Benar dibanding `control rag_strict` `0.93/ch`).
4. **Kurva diagnostik post-hoc ([kurva_diagnostik_v3.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap3/kurva_diagnostik_v3.csv))**: Tanpa fallback `fb2`, penyaringan murni `v3_rob_focused` pada pool `v1rerank_v5_pos1_noilh` mencapai puncak di sekitar `thr=0.6320` (`n=48`, `3.20/ch`, `0` chapter kosong, `skor_fakta=0.6979`, `64.58%` Benar).

---

## 5. Audit 18 *High-Confidence False Positives* `v1` & Contoh Kualitatif `ch173`

### Audit 18 FP `v1` Tahap 2 ([audit_fp_v1_18.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap3/audit_fp_v1_18.csv))
Dari `18` kalimat Tahap 2 yang sebelumnya lolos dengan keyakinan tinggi `v1_cl >= 0.97` padahal salah (`skor < 1.0`), model `winner` terkunci `v3_rob_focused` menolak **`10/18` (`55.6%`)** pada `tau_std = 0.6283` dan **`15/18` (`83.3%`)** pada `tau_strict = 0.7938`. Contoh kasusnya (beserta terjemahan Indonesia):
- **`ch171-T03`** (`Salah`, `Tokoh tertukar`): `"김인섭은 자신의 성격이 털털하다고 말한다."` (*"Kim In-seob berkata bahwa sifat dirinya santai/blak-blakan."*) — padahal yang dikatakan memiliki sifat blak-blakan adalah pujaan hatinya (Song Se-na). Skor turun dari `v1_unit=0.9752` -> `v3_rob_focused=0.2396` / `v3_mdeb_focused=0.2106` (**ditolak**).
- **`ch189-T01`** (`Salah`, `Tokoh tertukar`): `"지수원은 설효림에게 언제까지 친구에게 상담만 할 것이냐고 속으로 생각한다."` (*"Ji Su-won membatin pada Seol Hyo-rim sampai kapan ia hanya akan terus curhat pada teman."*) — padahal Ji Su-won menyalahkan dirinya sendiri. Skor turun dari `v1_unit=0.9754` -> `v3_rob_focused=0.1761` (**ditolak**).
- **`ch191-T05`** (`Salah`, `Tokoh tertukar`): `"성희준은 마한결에게 자신이 잘못 걸렸다고 말한다."` (*"Seong Hee-jun berkata pada Ma Han-gyeol bahwa dirinya salah cari lawan."*) — padahal yang dimarahi adalah An Si-hu. Skor turun dari `v1_unit=0.9761` -> `v3_rob_focused=0.5229` / `v3_mdeb_focused=0.2727` (**ditolak**).
- **`ch196-T05`** (`Salah`, `Kejadian dikarang`): `"강혁은 박동에게 다른 학교 학생을 패는 이유를 설명한다."` (*"Kang Hyeok menjelaskan kepada Park Dong alasan memukuli murid sekolah lain."*) — tidak terjadi di dialog. Skor turun dari `v1_unit=0.9700` -> `v3_rob_focused=0.4444` / `v3_mdeb_focused=0.1811` (**ditolak**).

### Contoh `ch173` ([perbandingan_ch173_t3.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap3/perbandingan_ch173_t3.csv))
- **`ch173-T06`** (`Benar`, `1.0`): `"설효림은 지수원에게 엄마에게 가오를 잡는 게 무슨 애냐고 쏘아붙인다."` (*"Seol Hyo-rim membentak Ji Su-won bahwa anak macam apa yang sok gaya di hadapan ibunya."*) — lolos bersih dengan `v3_rob_focused=0.6587`, `v3_mdeb_focused=0.6349`, `v3_ens_foc=0.6468`.
- **`ch173-T10`** (`Salah`, `Tokoh tertukar`): `"설민수는 상대 중학생에게 얍쌥을 그만 쓰라고 말한다."` (*"Seol Min-su menyuruh siswa SMP lawan berhenti memakai trik licik."*) — kenyataannya siswa SMP lawan yang mengatakan itu kepada Seol Min-su. Di sini `v1_unit=0.9742` dan `v3_rob_focused=0.7351` masih kecolongan, sedangkan **`v3_mdeb_focused=0.2927`** dan `v3_ens_foc=0.5139` berhasil menangkap pembalikan peran tersebut.
- **`ch173-T08`** (`Sebagian salah`, `0.5`): `"설민수는 초등학교 5학년 때부터 부모님이 매일 집에 있었다고 속으로 회상한다."` (*"Seol Min-su membatin bahwa sejak kelas 5 SD kedua orang tuanya setiap hari ada di rumah."*) — hanya ayahnya yang selalu di rumah karena ibunya bekerja (`v3_rob_focused=0.8083`, `v3_mdeb_focused=0.7611`), menunjukkan contoh kesalahan halus bertipe `Sebagian` yang masih sulit dipisahkan oleh RoBERTa tunggal.

---

## 6. Kesimpulan & Rekomendasi Langkah Berikutnya

1. **Verifikator `Manhwa-NLI v3` berhasil meningkatkan keandalan verifikasi atomik** di seluruh metrik peringkat (`t2_lolos_v5 Benar ROC-AUC`: `0.6361 v1_ch` / `0.6744 v1_unit` -> `0.7197 v3_rob_focused` -> **`0.7657 v3_ens_foc`**; `Non-Salah PR-AUC`: `0.6412 v1_unit` -> **`0.7621 v3_mdeb_focused`**), mendorong porsi kalimat **Benar** pada mode standar `rem15` naik dari **45.00%** (Control) / **52.63%** (Tahap 2) -> **62.26%** (`0` chapter kosong).
2. **Ensemble `v3_ens_foc` (`v3_rob_focused` + `v3_mdeb_focused`) layak menjadi kandidat utama untuk penguncian berikutnya**: pada `rem15`, `v3_ens_foc` unggul signifikan secara statistik atas `v3_rob_focused` tunggal (`p_boot = 0.0008` pada `Non-Salah` dan `p_boot = 0.0156` pada `Benar`) serta saling melengkapi pada kasus penukaran peran (`ch173-T10`, `audit_fp_v1_18.csv`).
3. **Saran sebelum menyentuh kode produksi ([paket_memori_nonllm.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/paket_memori_nonllm.py))**:
   - Lakukan kalibrasi ambang khusus untuk `v3_ens_foc` / `v3_mdeb_focused` tanpa `rem15` (menggunakan `VAL_UJI_10`), serta uji evaluasi final sekali jalan (*one-shot*) pada **`8` chapter cadangan bersih (`CADANGAN8`)** sekaligus membandingkan efek perbaikan sumber generator (`T5-v6` koreferensi/atribusi penutur & menghilangkan paksaan fallback `fb2` yang meloloskan skor rendah) sebelum mengintegrasikan pembaruan ke [paket_memori_nonllm.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/paket_memori_nonllm.py).
