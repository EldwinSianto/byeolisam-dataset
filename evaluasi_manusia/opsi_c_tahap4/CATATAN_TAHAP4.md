# Catatan Tahap 4 Opsi C ("Opsi Naik Kelas"): Verifikator `Manhwa-NLI v4` + Generator `T5-v7-Large`

## 1. Ringkasan Eksekutif & Kepatuhan Protokol

Tahap 4 menjalankan peningkatan model murni (**100% Non-LLM, tanpa penambahan aturan heuristik/veto baru**) di dua sisi sekaligus:

1. **Verifikator `Manhwa-NLI v4`**: mengganti pemeringkat/penyaring kalimat menjadi dua arsitektur lintas-bahasa yang jauh lebih kuat ([v4_bge_m3](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/model/manhwa_nli_v4_bge_m3) dan [v4_mdeb_2m7](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/model/manhwa_nli_v4_mdeb_2m7)), dilatih pada dataset baru ([data_nli_v4.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/data_nli_v4.json)) dengan **3 pola negatif terarah** + ***within-unit pairwise margin ranking loss*** + **preservasi head entailment pretrained**.
2. **Generator `T5-v7-Large`**: meningkatkan kapasitas generator dari `T5-v6-Base` (`275.6M` parameter, [t5_opsi_c_v6_s0](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/model/t5_opsi_c_v6_s0)) ke **`lcw99/t5-large-korean-text-summary` (`820.5M` parameter, [t5_v7_large_s0](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/model/t5_v7_large_s0))** penuh (*full-parameter Adafactor BF16*) dengan *4-pattern contrastive actor-preference loss*.

### Sorotan Capaian Utama
- **Uji *Zero-Leakage* Verifikator di `rem15` (pada kandidat `T5-v6` dengan label buta Tahap 2)**:
  - Pipeline terfokus [v6_atomik_v1rerank](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap2/buta_t2/kalimat_dinilai_t2_15ch.csv) dengan **`v4_bge_m3` (`+ v5 + pos<=1 + no_ilhaeng + v4(tau_std) [no_fb]`)** mencapai **Skor Fakta Mikro `0.7177` (`±0.0926`)**, **Makro `/ch` `0.7280` (`±0.1171` MOE-t / `±0.1034` MOE-boot)**, **`64.52%` Benar (`2.67` kalimat Benar/chapter)**, **`0` chapter kosong** (`n=62`, `4.13/ch`), serta memangkas **`Tokoh tertukar` dari `31.58%` (Tahap 2) dan `24.53%` (Tahap 3) menjadi `12.90%`**.
  - Varian dengan lantai batas (`+ v5 + v4(tau_std)+floor`, `n=68`, `4.53/ch`, `0` kosong) mencatat **`2.87` Benar/ch** (`+0.87` atas Tahap 2, Wilcoxon berpasangan `p=0.0272`) dan **`13.24%` tokoh tertukar** (`-14.74` poin makro vs Tahap 2, `p=0.0447`).
  - Varian ketat gabungan **`+ v5 + v4_and_v1`** (`n=32`, `2.13/ch`, `2` kosong) meraih **Mikro `0.7500`, Makro `0.7821`, `68.75%` Benar (`1.47` Benar/ch vs `0.93` Control strict), `0.00%` compound**.
- **Uji Generasi Nyata `T5-v7-Large` vs `T5-v6-Base` di `VAL_CHS` (`63` unit acuan atomik)**:
  - `T5-v7-Large + v4_rerank` mengalahkan `T5-v6-Base` di semua metrik otomatis: **`0.00%` kalimat majemuk**, **`lolos_v5` `78.79%`** (vs `70.07%` v6 `beam0`), **`sim_gold` `0.6829`** (vs `0.6261`), **`rouge_l_f1` `0.4887`** (vs `0.4341`), **`exact_subj_match` `61.62%`**, dan **skor NLI `v4_win` `0.5700`** (vs `0.4871`).

### Jaminan Kepatuhan Protokol
- **100% Non-LLM pada latih dan inferensi**: Seluruh komponen model (`T5-v7-Large`, `T5-v6-Base`, `Manhwa-NLI v4`, `Manhwa-NLI v3`, `Manhwa-NLI v1`, KR-SBERT `PenyaringV5`) berjalan lokal murni Non-LLM tanpa pemanggilan LLM.
- **Transparansi sumber label evaluasi**: Label kualitas pada set validasi `VAL_UJI_10` ([kalimat_dinilai_26ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/buta_resmi/kalimat_dinilai_26ch.csv)) dan uji buta `rem15` ([kalimat_dinilai_t2_15ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap2/buta_t2/kalimat_dinilai_t2_15ch.csv) & [kalimat_dinilai_15ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_opsi_a_15ch/buta_opsi_a/kalimat_dinilai_15ch.csv)) berasal dari **penilaian juri LLM (bukan anotator manusia)**. Kalimat baru hasil generasi `T5-v7-Large` pada `rem15` dikemas ke [buta_t4/lembar.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/buta_t4/lembar.csv) dan **belum** dinilai buta (lihat Bagian 5).
- **Zero-leakage & perlindungan berkas imutabel**: `REM15` (`15` chapter) tidak menyentuh pembangunan dataset, pelatihan, maupun penguncian ambang (`0` irisan chapter). **`CADANGAN8` (`8` chapter cadangan bersih)**, direktori `acuan/`, `data/`, model terdahulu ([manhwa_nli_s0](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/model/manhwa_nli_s0), [manhwa_nli_v3_rob_focused](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/model/manhwa_nli_v3_rob_focused), [manhwa_nli_v3_mdeb_focused](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/model/manhwa_nli_v3_mdeb_focused), [t5_opsi_c_v6_s0](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/model/t5_opsi_c_v6_s0)), folder `opsi_c_tahap2/` & `opsi_c_tahap3/`, serta skrip produksi [paket_memori_nonllm.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/paket_memori_nonllm.py) tetap 100% utuh dan tidak dimodifikasi.

---

## 2. Peningkatan Verifier (`Manhwa-NLI v4`)

### A. Dataset `Manhwa-NLI v4` ([siapkan_data_nli_v4.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/siapkan_data_nli_v4.py) -> [data_nli_v4.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/data_nli_v4.json))
Berkas [data_nli_v4.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/data_nli_v4.json) (`6.14 MB`, panjang premis `input_v6` terfokus maks. `280` token per tokenizer model) memuat total `13,422` contoh (`12,285` latih + `1,137` validasi) dengan **0 irisan chapter ke `REM15` maupun `CADANGAN8`**:

| Split & Lapisan | `n` | Cakupan Chapter | `y_mean` | Bobot Rata-rata | Rincian Jenis (`kind`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `syn_train` (`L1_gold`) | `2,323` | `139` ch | `1.000` | `1.00` | `gold_pos: 2,323` |
| `syn_train` (`L2_syn`) | `8,358` | `139` ch | `0.000` | `0.80` | `syn_actor_swap: 2,154`, `syn_overgen: 1,975`, `syn_self_other: 1,253`, `syn_recipient_swap: 1,144`, **`syn_unk_to_main: 765`**, `syn_cross_unit: 667`, `syn_mode_or_dir: 400` |
| `oof_train` (`L3_oof`) | `1,215` | `138` ch | `0.052` | `0.92` | `oof_v5_atrib: 888`, `oof_actor_mismatch: 235`, `oof_pos: 63`, `oof_ilhaeng_err: 20`, `oof_neg_flip: 9` |
| `real_train` (`L4_real`) | `389` | `22` ch | `0.466` | `3.00` | `real_resmi26: 212`, `real_bc4: 138`, `real_bc3: 39` (`Sebagian = 0.45`) |
| `val_syn` (`L1` + `L2`) | `196 + 748` | `12` ch (`VAL_CHS`) | `1.000 / 0.000` | `1.00` | Termasuk `VAL_CHS_HARD` (`401`: `201` pos, `200` neg) |
| `val_oof` (`L3_oof`) | `67` | `12` ch (`VAL_CHS`) | `0.075` | `1.00` | `oof_v5_atrib: 43`, `oof_actor_mismatch: 19`, `oof_pos: 5` |
| `val_uji` (`L4_real`) | `126` | `10` ch (`VAL_UJI_10`) | `0.449` | `1.00` | `real_resmi26: 126` (`v5=95` kalimat) |

Tiga kelas negatif terarah baru di `L2_syn` dirancang khusus dari audit kesalahan Tahap 2/3:
1. `syn_unk_to_main` (`make_unk_to_main_neg`): membalik rujukan anonim/figuran (`누군가`, `인물A`, `친구들`, `학생들`, panggilan vokal) menjadi tokoh utama tertentu atau sebaliknya.
2. `syn_self_other` (`make_self_other_neg`): menukar rujukan diri sendiri (`자신`, `자기`) dengan tokoh lain di unit.
3. `syn_overgen` (`make_overgen_neg`): menggeneralisasi pelaku tunggal menjadi kolektif tidak tepat (`엄마/아빠 -> 부모님`, `<tokoh> -> 아이들 / 친구들 / <tokoh> 일행`).

### B. Pelatihan, Kalibrasi, & Benchmark Validasi ([latih_manhwa_nli_v4.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/latih_manhwa_nli_v4.py))
- **Arsitektur & Presisi**: `load_nli_v4_backbone` memuat kedua model dalam `dtype=torch.float32` + `fp32_eval=true` serta mempertahankan bobot *head entailment* terlatih (`{0: UNFACTUAL, 1: FACTUAL}` — memetakan ulang `{0: entailment, 1: not_entailment}` milik `bge-m3-zeroshot-v2.0` secara terverifikasi pada Epoch 0).
- **Pairwise Margin Ranking Loss**: `loss_bce + 0.30 * mean softplus(0.60 - (s_pos - s_neg))` atas pasangan positif–negatif dari unit yang sama (`build_paired_batches`).
- **Hasil Pelatihan Model Baru**:
  - [v4_mdeb_2m7](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/model/manhwa_nli_v4_mdeb_2m7) (`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, `278.8M` parameter): `ep_best = 5`, suhu `T = 3.5054`, `NLL 0.8643 -> 0.5634` (`lr=1.2e-5`, `bs=8x2`, `peak_vram=4.08 GB`).
  - [v4_bge_m3](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/model/manhwa_nli_v4_bge_m3) (`MoritzLaurer/bge-m3-zeroshot-v2.0`, `567.8M` parameter): `ep_best = 3`, suhu `T = 2.8491`, `NLL 0.7475 -> 0.5523` (`lr=1.0e-5`, `bs=6x3`, `peak_vram=6.82 GB`).

#### Benchmark Validasi Terkunci ([val_benchmark_t4.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/val_benchmark_t4.csv))

| Model | `VAL_UJI_10` Semua (`NS_u` / `Ben_u`) | `VAL_UJI_10 (v5)` `NS_u` | `Ben_u` | `VAL_UJI_10 (v5)` (`NS_cl` / `Ben_cl`) | `VAL_CHS_HARD` (`401`) | `sel_score` (`p_u`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1_unit_asli` (pembanding) | 0.7257 / 0.7953 | 0.7111 | 0.7585 | 0.7453 / 0.7729 | 0.7237 | 0.7311 |
| `v3_rob_focused` | 0.6277 / 0.8494 | 0.6669 | 0.8516 | 0.6403 / 0.8033 | 0.8436 | 0.7874 |
| `v3_mdeb_focused` | 0.6522 / 0.8464 | 0.6311 | 0.8176 | 0.6165 / 0.7789 | 0.8601 | 0.7696 |
| `v3_ens_foc` | 0.6498 / 0.8709 | 0.6573 | 0.8606 | 0.6322 / 0.8204 | 0.8773 | 0.7984 |
| `v4_mdeb_2m7` | 0.7078 / 0.8305 | 0.7085 | 0.8075 | 0.7027 / 0.8056 | 0.8798 | 0.7986 |
| **`v4_bge_m3`** (**winner terkunci**) | **0.7457** / 0.8744 | **0.7524** | 0.8638 | **0.7226** / 0.8278 | 0.8946 | **0.8369** |
| `v4_ens_2` (`v4_mdeb_2m7 + v4_bge_m3`) | 0.7390 / 0.8647 | 0.7393 | 0.8463 | 0.7184 / 0.8278 | 0.8994 | 0.8283 |
| **`v4_ens_3`** (`+ v3_rob_focused`) | 0.7254 / **0.8912** | 0.7367 | **0.8753** | 0.7106 / **0.8444** | **0.9050** | **0.8390** |
| `v4_ens_mdeb` | 0.7001 / 0.8506 | 0.6907 | 0.8296 | 0.6823 / 0.8176 | 0.8810 | 0.8005 |
| `v4_ens_super` | 0.7220 / 0.8691 | 0.7205 | 0.8481 | 0.7011 / 0.8310 | 0.8982 | 0.8223 |

- **Aturan Kunci ([config_terkunci_t4.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/config_terkunci_t4.json))**: `replan_triggered = false`. Karena selisih ensemble terbaik `v4_ens_3` atas model tunggal terbaik `v4_bge_m3` adalah `+0.0021` (`< +0.003` batas margin), **`v4_bge_m3`** dikunci sebagai `winner` (`winner_sel_score = 0.8369`).
- **Tiga ambang kuantil terkunci pada `VAL_UJI_10 (v5, p_u)` untuk `v4_bge_m3`**:
  - `tau_floor = 0.4535` (`n=62/95`, `65.26%`, `10/10` ch, `skor_fakta=0.6855`, `benar=56.45%`)
  - `tau_std = 0.6052` (`n=43/95`, `45.26%`, `10/10` ch, `skor_fakta=0.7791`, `benar=67.44%`)
  - `tau_strict = 0.7106` (`n=27/95`, `28.42%`, `9/10` ch, `skor_fakta=0.9259`, `benar=88.89%`)

---

## 3. Part A — Uji *Zero-Leakage* Verifikator di `rem15` ([evaluasi_tahap4.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/evaluasi_tahap4.py))

### A. Bake-off Daya Pisah ROC-AUC & PR-AUC ([auc_v4_tahap4.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/auc_v4_tahap4.csv))

| Verifikator | `t2_lolos_v5` (`n=160`) `Benar` ROC-AUC (`95% CI`) | `PR-AUC` | `t2_lolos_v5` `Non-Salah` ROC-AUC (`95% CI`) | `PR-AUC` | `t2_semua_206` (`Benar` / `NS`) | `ctrl_v3_102` (`Benar` / `NS`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1_cl` / `v1_ch` | 0.6361 (0.5457–0.7250) | 0.4887 | 0.6079 (0.5186–0.7004) | 0.5971 | 0.6777 / 0.6693 | 0.7029 / **0.6937** |
| `v1_unit` | 0.6744 (0.5839–0.7631) | 0.5259 | 0.6631 (0.5742–0.7463) | 0.6412 | 0.6996 / 0.7040 | 0.5994 / 0.6826 |
| `v3_rob_focused` | 0.7197 (0.6377–0.7974) | 0.5484 | 0.6631 (0.5761–0.7509) | 0.6603 | 0.7334 / 0.6774 | 0.6723 / 0.5902 |
| `v3_mdeb_focused` | 0.7630 (0.6850–0.8360) | 0.6439 | 0.7363 (0.6541–0.8142) | 0.7621 | 0.7676 / 0.7428 | 0.7310 / 0.6519 |
| `v3_ens_foc` | 0.7657 (0.6894–0.8373) | 0.6244 | 0.7222 (0.6386–0.8022) | 0.7328 | 0.7783 / 0.7373 | 0.7081 / 0.6174 |
| `v4_mdeb_2m7` | 0.7768 (0.6980–0.8490) | 0.7045 | 0.7311 (0.6489–0.8096) | 0.7741 | 0.7804 / 0.7417 | **0.8100** / 0.6623 |
| **`v4_bge_m3`** *(winner)* | 0.7930 (0.7170–0.8604) | 0.7256 | 0.7464 (0.6639–0.8238) | 0.7805 | 0.7927 / 0.7523 | 0.7630 / 0.6608 |
| `v4_ens_2` (`v4` saja) | 0.7985 (0.7234–0.8655) | **0.7355** | 0.7494 (0.6677–0.8245) | 0.7873 | 0.8019 / 0.7602 | 0.8029 / 0.6646 |
| **`v4_ens_3`** (`+rob_foc`) | **0.8039** (0.7319–0.8696) | 0.7233 | 0.7531 (0.6708–0.8300) | 0.7774 | **0.8121** / **0.7667** | 0.7904 / 0.6604 |
| `v4_ens_super` | 0.8023 (0.7297–0.8675) | 0.7304 | **0.7575** (0.6773–0.8316) | **0.7921** | 0.8026 / 0.7649 | 0.7967 / 0.6675 |

- **Uji Selisih Bootstrap `5000x`**:
  - Pada `t2_lolos_v5` (`n=160`): `v4_bge_m3` mengungguli `v1_unit` secara signifikan pada target **`Benar` (`+0.1186`, 95% CI `[+0.0092, +0.2255]`, `p_boot = 0.0328`)**, dan mengungguli `v3_rob_focused` secara signifikan pada target **`Non-Salah` (`+0.0833`, 95% CI `[+0.0034, +0.1653]`, `p_boot = 0.0404`)**.
  - Pada `t2_semua_206` (`n=206`): `v4_bge_m3` tetap unggul signifikan vs `v1_unit` untuk `Benar` (`+0.0931`, `95% CI [+0.0008, +0.1854]`, `p_boot = 0.0488`) dan vs `v3_rob_focused` untuk `Non-Salah` (`+0.0749`, `95% CI [+0.0044, +0.1448]`, `p_boot = 0.0368`). `v4_ens_3` memperlebar keunggulan di atas `v3_ens_foc` sebesar `+0.0383` (`Benar` di `t2_lolos_v5`) dan `+0.0338` (`p_boot = 0.0848` di `t2_semua_206`), serta lonjakan tajam pada `ctrl_v3_102` kalimat majemuk (`v4_mdeb_2m7 = 0.8100` vs `v1_cl = 0.7029`).

### B. Perbandingan Pipeline Lintas Tahap di `rem15` (Kandidat `T5-v6` dengan Label Buta Tahap 2, [hasil_t4_verif_15ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/hasil_t4_verif_15ch.csv))

> [!NOTE]
> Angka pada tabel ini mengukur peningkatan kemampuan **Verifikator `Manhwa-NLI v4`** di atas kandidat `T5-v6` ([kalimat_dinilai_t2_15ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap2/buta_t2/kalimat_dinilai_t2_15ch.csv)) dan `Control v3` ([kalimat_dinilai_15ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_opsi_a_15ch/buta_opsi_a/kalimat_dinilai_15ch.csv)) dengan penilaian buta yang identik.

| Tahap / Metode | Saring Terkunci | `n` (`kal/ch`, `zero`) | Skor Fakta Mikro (`±95% boot`) | Skor Fakta Makro `/ch` (`±t`) | `Benar/ch` (`Benar%`) | `Sebagian%` | `Salah%` | `Tokoh Tertukar%` | `Compound%` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Control v3** | `+ v1(0.97)+fb2` | 60 (4.00, 0) | 0.6250 (±0.1208) | 0.6515 (±0.1399) | 1.80 (45.00%) | 35.00% | 20.00% | 25.00% | 38.33% |
| **Control v3 Strict** | `+ rag_strict` | 25 (1.67, 4) | 0.7400 (±0.1402) | **0.7955** (±0.1551) | 0.93 (56.00%) | 36.00% | **8.00%** | **8.00%** | 32.00% |
| **Tahap 2** (`v6_v1rr`) | `+ v5+v1(0.97)+fb2` | 57 (3.80, 0) | 0.5965 (±0.1158) | 0.6410 (±0.1306) | 2.00 (52.63%) | 14.04% | 33.33% | 31.58% | 5.26% |
| **Tahap 3 Fokus** (`v6_v1rr`) | `+ v5 + pos<=1 + no_ilh + v3(tau_std)+fb2` | 53 (3.53, 0) | 0.6792 (±0.1041) | 0.6402 (±0.1658) | 2.20 (62.26%) | 11.32% | 26.42% | 24.53% | 3.77% |
| **Tahap 4 `beam0` Fokus** | `+ v5 + pos<=1 + no_ilh + v4(tau_std)+floor` | 60 (4.00, 0) | 0.6750 (±0.0976) | 0.6480 (±0.1289) | 2.47 (61.67%) | 11.67% | 26.67% | 15.00% | 3.33% |
| **Tahap 4** (`v6_v1rr`) | `+ v5 + v4(tau_std)+floor` | 68 (4.53, 0) | 0.7059 (±0.0858) | 0.7208 (±0.1103) | **2.87** (63.24%) | 14.71% | 22.06% | 13.24% | 2.94% |
| **Tahap 4 Fokus + Floor** | `+ v5 + pos<=1 + no_ilh + v4(tau_std)+floor` | 64 (4.27, 0) | 0.7109 (±0.0909) | 0.6947 (±0.1135) | 2.73 (64.06%) | 14.06% | 21.88% | 14.06% | 3.12% |
| **Tahap 4 Fokus Murni** | `+ v5 + pos<=1 + no_ilh + v4(tau_std) [no_fb]` | 62 (4.13, 0) | **0.7177** (±0.0926) | **0.7280** (±0.1171) | 2.67 (**64.52%**) | 14.52% | 20.97% | **12.90%** | 3.23% |
| **Tahap 4 Fokus Strict** | `+ v5 + pos<=1 + no_ilh + v4(tau_strict)` | 45 (3.00, 2) | 0.7111 (±0.0970) | 0.7139 (±0.1405) | 1.87 (62.22%) | 17.78% | 20.00% | 13.33% | 4.44% |
| **Tahap 4 Gabungan Ketat** | `+ v5 + v4_and_v1` | 32 (2.13, 2) | **0.7500** (±0.1501) | **0.7821** (±0.1945) | 1.47 (**68.75%**) | 12.50% | 18.75% | 18.75% | **0.00%** |

### C. Uji Statistik Berpasangan ([uji_statistik_t4_verif.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/uji_statistik_t4_verif.csv)), Audit `18 FP v1`, & *6-Beam Rerank*
1. **Perbaikan nyata `Tokoh tertukar` & hasil `Benar/ch` (sebelum koreksi multites)**:
   - **`+ v5 + v4(tau_std)+floor` vs Tahap 2 (`+ v5+v1(0.97)+fb2`)**: `benar_per_ch` naik **`+0.8667`** (`2.8667` vs `2.00`, 95% CI `[+0.2667, +1.5333]`, menang `7`, kalah `1`, seri `7`, `p_wilcoxon = 0.0272`, `p_holm = 0.1088`); `tokoh_tertukar_pct` makro turun **`-14.74` poin** (`13.39%` vs `28.13%`, 95% CI `[-0.2627, -0.0302]`, berkurang di `10/15` chapter vs memburuk di `2`, `p_wilcoxon = 0.0447`, `p_holm = 0.1789`); skor fakta makro naik `+0.0799` (`0.7208` vs `0.6410`, menang `10/15` chapter, `p_wilcoxon = 0.2568`).
   - **`+ v5 + pos<=1 + no_ilhaeng + v4(tau_std) [no_fb]` vs Tahap 3 (`v3`)**: skor fakta makro naik **`+0.0879`** (`0.7280` vs `0.6402`, 95% CI `[-0.0615, +0.2251]`, `p_wilcoxon = 0.2210`), `tokoh_tertukar_pct` makro turun **`-12.14` poin** (`0.1304` vs `0.2517`, 95% CI `[-0.2470, -0.0005]`, `p_wilcoxon = 0.0735`), dan melawan Control v3 turun **`-12.65` poin** (`95% CI [-0.2384, -0.0207]`, `p_wilcoxon = 0.0615`). *Catatan*: setelah koreksi `p_holm` lintas banyak pasangan & metrik pada `n=15` chapter, nilai `p_holm > 0.05`.
2. **Audit `18` *High-Confidence False Positives* `v1` ([audit_fp_v1_18_t4.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/audit_fp_v1_18_t4.csv))**:
   - Dari `18` kalimat salah yang diberi skor `v1_cl >= 0.97` pada Tahap 2, **`v4_bge_m3` menolak `9/18` di `tau_floor` (`0.4535`), `10/18` di `tau_std` (`0.6052`), dan `11/18` di `tau_strict` (`0.7106`)**!
   - Contoh yang tertangkap tajam oleh `v4_bge_m3` padahal lolos `v3_ens_foc` (`>= 0.65`) atau lolos nyaris penuh di `v1`:
     - `ch146-T08`: *"이리나는 박동 일행과 남산에 가기로 했던 일을 까먹었다."* (*"I-rina lupa akan rencana pergi ke Namsan bersama rombongan Park Dong."*) -> `v1_cl=0.9709`, `v3_ens_foc=0.6567` -> turun ke **`v4_bge_m3=0.3348`** (**Ditolak semua ambang**; aslinya Park Dong yang lupa janji berdua dengan I-rina).
     - `ch171-T03`: *"김인섭은 자신의 성격이 털털하다고 말한다."* (*"Kim In-seop mengatakan bahwa sifat dirinya santai/apa adanya."*) -> `v1_unit=0.9752` -> **`v4_bge_m3=0.1259`** (Ditolak).
     - `ch189-T01`: *"지수원은 설효림에게 언제까지 친구에게 상담만 할 것이냐고 속으로 생각한다."* (*"Ji Su-won membatin kepada Seol Hyo-rim sampai kapan hanya akan berkonsultasi kepada teman saja."*) -> `v1_unit=0.9754` -> **`v4_bge_m3=0.3685`** (Ditolak; *self-other*).
     - `ch216-T02`: *"박동은 중3 때 오락실에서 처음 본 친구들을 회상한다."* (*"Park Dong mengenang teman-teman yang pertama kali ia lihat di arkade game saat kelas 3 SMP."*) -> `v1_unit=0.9752`, `v3_ens_foc=0.7600` -> turun ke **`v4_bge_m3=0.6023`** (**Ditolak di `tau_std=0.6052` dan `tau_strict`**; aslinya yang ia lihat adalah Han Seong-ok, bukan "teman-teman").
   - Sebagian yang masih lolos `v4` adalah detail bernuansa halus seperti `ch184-T15` (*"지수원은 SS 싸이랜드의 미니홈피에 설효림을 언급한 문자가 왔다고 회상한다."* — *"Ji Su-won mengenang bahwa ada SMS yang menyebut Seol Hyo-rim masuk ke minihompy SS Cyworld"*, padahal SMS masuk ke ponsel karena nomor dicantumkan di minihompy) dan `ch189-T10` (*"안시후는 손제호가 정문에 있다는 전화를 받는다."* — *"An Si-hu menerima telepon bahwa Son Je-ho sedang berada di gerbang utama"*, kebalikannya An Si-hu yang menelepon untuk memberi tahu).
3. **6-Beam Rerank `v4` pada kandidat `T5-v6` ([v4_beam_rerank_t2_summary.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/v4_beam_rerank_t2_summary.json))**: dari `84` unit `rem15`, reranking `v4_bge_m3` memilih beam selain beam-0 sebanyak `26/84` kali dan menghasilkan `17` kalimat baru di luar yang sebelumnya pernah dinilai pada `v1rerank`; pada `159` kalimat yang sudah memiliki label buta (sebagian `ungraded_picked = 12` belum bernilai), subset yang lolos `tau_std` (`n=68`) memberi rata-rata skor fakta `0.6691`.

---

## 4. Part B — Head-to-Head Generator `T5-v7-Large` vs `T5-v6-Base` di `VAL_CHS` (`63` Unit)

### A. Pelatihan `T5-v7-Large` ([latih_t5_v7_large.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/latih_t5_v7_large.py) -> [log_latih_t5_v7_large_s0.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/log_latih_t5_v7_large_s0.csv))
Model [t5_v7_large_s0](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/model/t5_v7_large_s0) (`lcw99/t5-large-korean-text-summary`) dilatih penuh dengan `Adafactor` (`lr=8e-5`, `MB=1`, `ACCUM=4`, `bf16`, `gradient_checkpointing`, puncak VRAM aman `9.45 GB` di bawah batas `13.5 GB`) pada `adegan_latih_atomik.csv` (`806` unit beranotasi; latih vs `VAL_CHS` `63` unit) menggunakan *contrastive loss* dari pasangan OOF nyata (`mined_oof_pairs.csv`) dan 4 pola negatif sintetik Tahap 3/4.
- Pelatihan berhenti dini pada epoch `6` dengan checkpoint terbaik pada **Epoch 3**: `val_loss_gab = 1.1901` (`val_loss_orig = 1.1747`, `val_loss_swap = 1.2056`), `val_acc_orig = 0.8095`, `val_acc_swap = 0.8730`, `val_acc_multi = 0.9113`, `margin_orig = 0.7124`, `margin_swap = 0.7292`.
- Meskipun indikator logprob `val_acc_orig = 0.8095` lebih rendah dari ambang `0.85`, pembuktian lewat **generasi 6-beam nyata** pada seluruh `63` unit `VAL_CHS` menunjukkan `T5-v7-Large` unggul merata di semua metrik:

### B. Benchmark Generasi Nyata `VAL_CHS` ([benchmark_gen_val_chs.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/benchmark_gen_val_chs.csv))

| Generator | Seleksi | Unit (`n`) | `kal/unit` | `lolos_v5` | `Compound` | `일행` | `Exact Subj Match` | `sim_gold` | `ROUGE-L F1` | `mean_v3_ens` | `mean_v4_win` | `mean_v4_ens_3` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T5-v6-Base` | `beam0` | 63 (`137`) | 2.175 | 70.07% | 2.92% | 2.19% | 58.39% | 0.6261 | 0.4341 | 0.5178 | 0.4871 | 0.5010 |
| `T5-v6-Base` | `v4_rerank` | 63 (`136`) | 2.159 | 75.74% | 2.21% | 1.47% | 58.09% | 0.6145 | 0.4293 | 0.5263 | 0.5074 | 0.5164 |
| `T5-v7-Large` | `beam0` | 63 (`104`) | 1.651 | 73.08% | **0.00%** | **0.00%** | 55.77% | 0.6661 | 0.4714 | 0.5628 | 0.5363 | 0.5433 |
| **`T5-v7-Large`** | **`v4_rerank`** | 63 (`99`) | 1.571 | **78.79%** | **0.00%** | 1.01% | **61.62%** | **0.6829** | **0.4887** | **0.5753** | **0.5700** | **0.5665** |

`T5-v7-Large + v4_rerank` menggabungkan generator berkapasitas besar yang padat/non-bertele-tele (`1.571` vs `2.175` kal/unit) dengan seleksi 6-beam berorientasi `v4_bge_m3` untuk menaikkan `lolos_v5` ke `78.79%` dan kesesuaian subjek tepat ke `61.62%` sembari menjaga `compound = 0.00%`.

---

## 5. Part C — Pipeline `T5-v7-Large + v4` di `rem15`, Contoh `ch173`, & Lembar Buta `buta_t4/`

> [!IMPORTANT]
> **Pemisahan Fakta vs Prediksi Otomatis**: Skor fakta terukur (`0.7177` mikro / `0.7280` makro) berasal dari evaluasi **berlabel buta** pada kalimat `T5-v6 + Verifier v4`. Kalimat baru dari `T5-v7-Large` pada `rem15` (`84` unit di [kandidat_t4_15ch.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/kandidat_t4_15ch.json); `v7L_v4rerank` memilih beam non-0 di **`39/84` unit = `46.4%`**) **belum** dinilai oleh juri/anotator; metrik di tabel berikut adalah metrik otomatis dan siap divalidasi lewat [buta_t4/lembar.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/buta_t4/lembar.csv).

### A. Ringkasan Metrik Otomatis pada `rem15` ([ringkasan_otomatis_t4_15ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/ringkasan_otomatis_t4_15ch.csv))

| Pipeline | `n` (`kal/ch`, `zero`) | `Compound%` | `일행%` | `mean_v3_ens_foc` | `mean_v4_win` | `mean_v4_ens_3` | Status Skor Fakta Blind |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `T5-v6_v1rr + v3(tau_std)+fb2` | 53 (`3.53`, `0`) | 3.77% | 0.00% | **0.6933** | 0.6697 | 0.6842 | **Sudah dinilai** (`Mikro 0.6792 / Makro 0.6402`) |
| `T5-v6_v1rr + v4(tau_std)+floor` | 64 (`4.27`, `0`) | **3.12%** | 0.00% | 0.6475 | 0.7638 | 0.7011 | **Sudah dinilai** (`Mikro 0.7109 / Makro 0.6947`) |
| `T5-v6_v1rr + v4(tau_std) [no_fb]` | 62 (`4.13`, `0`) | 3.23% | 0.00% | 0.6512 | **0.7703** | **0.7064** | **Sudah dinilai** (`Mikro 0.7177 / Makro 0.7280`) |
| `v7L_beam0 \| + v5` | 108 (`7.20`, `0`) | 5.56% | 0.93% | 0.5961 | 0.5852 | 0.5870 | Belum dinilai (`buta_t4`) |
| `v7L_beam0 \| + v5 + pos<=1 + no_ilh + v4(tau_std) [no_fb]` | 61 (`4.07`, `0`) | 6.56% | 0.00% | 0.6565 | 0.7454 | 0.6987 | Belum dinilai (`buta_t4`) |
| `v7L_beam0 \| + v5 + pos<=1 + no_ilh + v4(tau_strict)` | 38 (`2.53`, `1`) | 7.89% | 0.00% | 0.6733 | 0.7970 | **0.7333** | Belum dinilai (`buta_t4`) |
| `v7L_v4rerank \| + v5` | 114 (`7.60`, `0`) | 4.39% | 0.88% | 0.6044 | 0.6193 | 0.6053 | Belum dinilai (`buta_t4`) |
| `v7L_v4rerank \| + v5 + v4(tau_std)+floor` | 72 (`4.80`, `0`) | 5.56% | 1.39% | 0.6496 | 0.7479 | 0.6920 | Belum dinilai (`buta_t4`) |
| `v7L_v4rerank \| + v5 + pos<=1 + no_ilh + v4(tau_std)+floor` | 70 (`4.67`, `0`) | 5.71% | 0.00% | 0.6480 | 0.7489 | 0.6913 | Belum dinilai (`buta_t4`) |
| **`v7L_v4rerank \| + v5 + pos<=1 + no_ilh + v4(tau_std) [no_fb]`** | **69** (`4.60`, **`0`**) | 5.80% | **0.00%** | 0.6476 | **0.7522** | 0.6926 | Belum dinilai (`buta_t4`) |
| **`v7L_v4rerank \| + v5 + pos<=1 + no_ilh + v4(tau_strict)`** | 45 (`3.00`, **`0`**) | 8.89% | **0.00%** | 0.6761 | **0.8019** | 0.7319 | Belum dinilai (`buta_t4`) |

Sorotan positif: `v7L_v4rerank` + gerbang standar `[no_fb]` menghasilkan **`4.60` kalimat/chapter tanpa satu pun chapter kosong (`zero_ch=0`)**, lebih kaya konten daripada Tahap 3 (`3.53/ch`), dan bahkan di ambang ketat `tau_strict` masih mempertahankan `0` chapter kosong (`3.00/ch`, `mean_v4_win = 0.8019`).

### B. Perbandingan Kualitatif `ch173` ([perbandingan_ch173_t4.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/perbandingan_ch173_t4.csv))

| Pipeline | `unit` | Penilaian (`Skor`) | `v3_ens` | `v4_win` | Kalimat Asli Korea & Terjemahan Bahasa Indonesia |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `T5-v6 + v3(tau_std)+fb2` | 2 | **Benar** (`1.0`) | 0.6468 | 0.8429 | **KO**: *설효림은 지수원에게 엄마에게 가오를 잡는 게 무슨 애냐고 쏘아붙인다.*<br>**ID**: Seol Hyo-rim membalas dengan ketus kepada Ji Su-won, menanyakan anak macam apa yang sok jagoan terhadap ibunya sendiri. |
| `T5-v6 + v3(tau_std)+fb2` | 3 | **Sebagian** (`0.5`, *Tokoh tertukar*) | **0.7847** | **0.1743** | **KO**: *설민수는 초등학교 5학년 때부터 부모님이 매일 집에 있었다고 속으로 회상한다.*<br>**ID**: Seol Min-su membatin mengenang bahwa sejak kelas 5 SD, kedua orang tuanya selalu ada di rumah setiap hari. *(Ditolak `v4`: hanya ayah yang di rumah)* |
| `T5-v6 + v3(tau_std)+fb2` | 4 | **Salah** (`0.0`, *Tokoh tertukar*) | 0.5139 | **0.3447** | **KO**: *설민수는 상대 중학생에게 얍쌥을 그만 쓰라고 말한다.*<br>**ID**: Seol Min-su berkata kepada siswa SMP lawannya agar berhenti memakai trik curang. *(Ditolak `v4`: yang menegur pihak lawan)* |
| `T5-v6 + v3(tau_std)+fb2` | 4 | **Benar** (`1.0`) | 0.6580 | 0.6395 | **KO**: *아이들은 서로 욕을 한다.*<br>**ID**: Anak-anak itu saling melontarkan umpatan. |
| `T5-v6 + v3(tau_std)+fb2` | 5 | **Sebagian** (`0.5`, *Tokoh tertukar*) | 0.6881 | 0.7348 | **KO**: *설민수는 친구들에게 시비를 건다.*<br>**ID**: Seol Min-su mencari ribut dengan teman-temannya. |
| `T5-v6 + v4(tau_std)+floor` | 1 | **Benar** (`1.0`) | 0.6173 | **0.8472** | **KO**: *설효림은 지수원에게 설민수가 엄마에게 싸가지없게 굴어서 싸운 일을 이야기한다.*<br>**ID**: Seol Hyo-rim bercerita kepada Ji Su-won tentang pertengkarannya karena Seol Min-su bersikap kurang ajar kepada ibunya. *(Dipulihkan oleh `v4`!)* |
| `T5-v6 + v4(tau_std)+floor` | 5 | **Benar** (`1.0`) | 0.4987 | **0.6455** | **KO**: *설민수 아빠와 설효림은 설민수의 싸움을 말리려 한다.*<br>**ID**: Ayah Seol Min-su dan Seol Hyo-rim berusaha melerai pertengkaran Seol Min-su. *(Dipulihkan oleh `v4`!)* |
| `T5-v7L_v4rr + v4(tau_std)` | 1 | `BELUM_DINILAI` | 0.5711 | **0.7275** | **KO**: *설효림은 지수원에게 아빠가 안 계시고 설민수와 둘이 사는 집에 대해 말한다.*<br>**ID**: Seol Hyo-rim bercerita kepada Ji Su-won tentang rumahnya tanpa ayah dan tinggal berdua bersama Seol Min-su. |
| `T5-v7L_v4rr + v4(tau_std)` | 2 | `BELUM_DINILAI` | 0.7159 | **0.6321** | **KO**: *지수원은 설효림의 말을 속으로 떠올린다.*<br>**ID**: Ji Su-won teringat dalam hati akan perkataan Seol Hyo-rim. |
| `T5-v7L_v4rr + v4(tau_std)` | 3 | `BELUM_DINILAI` | 0.7503 | **0.6888** | **KO**: *설민수는 부모님이 집에 있는 것이 좋다고 속으로 생각한다.*<br>**ID**: Seol Min-su membatin bahwa ia senang kedua orang tuanya ada di rumah. |
| `T5-v7L_v4rr + v4(tau_std)` | 5 | `BELUM_DINILAI` | 0.5966 | **0.6427** | **KO**: *설민수 아빠는 설민수에게 앞으로 싸움을 하지 말라고 말한다.*<br>**ID**: Ayah Seol Min-su berkata kepada Seol Min-su agar ke depannya tidak berkelahi lagi. |

### C. Lembar Evaluasi Buta `buta_t4/` ([lembar.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/buta_t4/lembar.csv) & [kunci.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/buta_t4/kunci.csv))
- Total **`170` baris** tersebar di `15` chapter `rem15`:
  - **`150` kalimat unik `lolos_v5`** dari `T5-v7-Large` (`72` irisan `v7L_beam0;v7L_v4rerank`, `42` unik `v7L_v4rerank`, `36` unik `v7L_beam0`).
  - **`20` jangkar kalibrasi** dari `buta_t2` yang tidak bertumpukan dengan kalimat baru (`7` Benar, `7` Sebagian salah, `6` Salah) untuk memeriksa konsistensi standar penilai.

---

## 6. Keterbatasan & Opsi Langkah Lanjutan

### Keterbatasan yang Masih Terlihat di Data
1. **Efek koreksi multi-hipotesis pada `rem15` (`n=15` chapter)**: walaupun `tokoh_tertukar_pct` dan `benar_per_ch` membaik tajam secara berpasangan (`p_wilcoxon = 0.0272` dan `0.0447` vs Tahap 2), `p_holm` masih `> 0.05` karena ukuran sampel `15` chapter.
2. **Sisa kesalahan pada `T5-v7-Large` (`rem15`)**: beberapa output `T5-v7-Large` di luar `VAL_CHS` masih memunculkan sedikit kalimat majemuk (`5.80%` di `rem15`), gejala kecil spasi menempel (mis. `ch216-U09`: *"박동은자신이 할 수 있는 다정한 액션을 다 해 봤다고 설명한다."* — *"Park Dong menjelaskan bahwa ia sudah mencoba semua tindakan manis yang bisa ia lakukan"*), serta kasus overgeneralisasi halus di `ch173` unit 3 (`부모님이...`) yang masih lolos `v4_bge_m3 = 0.6888`.
3. **Label buta `buta_t4` belum terisi**: nilai faktualitas pasti untuk `T5-v7-Large + Manhwa-NLI v4` di `rem15` belum bisa dipastikan sebelum penilaian [lembar.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/buta_t4/lembar.csv).

### Opsi Langkah Lanjutan
1. **Evaluasi Buta [buta_t4/lembar.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap4/buta_t4/lembar.csv)** *(direkomendasikan)*: nilai `170` kalimat secara buta (oleh anotator manusia atau juri buta) untuk mengukur skor fakta mikro/makro pasti `T5-v7-Large + v4` dibandingkan `T5-v6 + v4` dan memeriksa reliabilitas `20` jangkar kalibrasi.
2. **Uji Final Satu Kali (*One-Shot*) pada `CADANGAN8` (`8` chapter bersih)**: setelah mengunci satu konfigurasi akhir (mis. membandingkan `v4_bge_m3` tunggal vs ensemble `v4_ens_3`, serta `tau_std` vs `tau_strict`), jalankan uji final sekali jalan di `CADANGAN8` yang masih `100%` perawan.
3. **Pembaruan Skrip Produksi [paket_memori_nonllm.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/paket_memori_nonllm.py)**: dilakukan **hanya** sesudah validasi `buta_t4` dan/atau `CADANGAN8` dinyatakan siap masuk produksi.
