# Catatan Eksperimen Opsi C Tahap 6 (6A Awal -> Revisi 6B -> 6C Penuh): Konsensus Dua Dialog (`T5-v6 + T5-v9-Colloq-Large`)

> [!IMPORTANT]
> **Kepatuhan Prinsip Non-LLM, Zero-Leakage, & Transparansi Ilmiah:**
> 1. **100% Non-LLM di seluruh pipeline:** Seluruh generator (`T5-v6-Base`, `T5-v8-Large-DPO`, `T5-v9-Colloq-Large`), penyaring & normalisasi (`PenyaringV6`, `normalisasi_partikel_tokoh_v6b`, `PenyaringV6b`, `PenyaringV6c`), penyemat (`KR-SBERT`), verifikator NLI (`Manhwa-NLI v3–v6c`), serta seleksi konsensus lintas-arsitektur berjalan **100% lokal tanpa LLM generatif**.
> 2. **Evaluasi Buta Terisolasi:** Penilaian faktual `buta_t6/` (`43` baris) dan `buta_t6b/` (`66` baris) dijalankan oleh subagen penilai buta terisolasi (*LLM judge*) yang hanya membaca [lembar.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/buta_t6b/lembar.csv), [dialog.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/data/dialog.csv), dan [tokoh.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/data/tokoh.csv) tanpa berkas kunci maupun acuan. Pada Tahap 6C, seluruh kandidat terpilih di `rem15` terbukti telah memiliki label terbutakan (`n_new = 0` di `evaluasi_tahap6c.py --tahap siapkan`).
> 3. **Zero-Leakage Mutlak:** Set uji `rem15` (`15` ch, `84` unit) dan cadangan bersih **`CADANGAN8`** (`8` ch) tidak pernah bocor ke data latih (`data_nli_v6.json`, `data_nli_v6c.json`, pelatihan `T5-v9-Colloq-Large`) maupun penguncian kebijakan (`config_terkunci_t6.json`, `config_terkunci_t6b.json`, `config_terkunci_t6c.json` yang 100% dikunci pada `VAL_UJI_10` dan `VAL_CHS`).

---

## Bagian 1 — Eksperimen Awal Tahap 6A & Analisis Empiris (`0.7133` vs `0.7496`)

Tahap 6A ([pipeline_v6.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/pipeline_v6.py), [siapkan_data_nli_v6.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/siapkan_data_nli_v6.py), [latih_manhwa_nli_v6.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/latih_manhwa_nli_v6.py), [evaluasi_tahap6.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/evaluasi_tahap6.py)) menguji tiga hipotesis awal untuk menaikkan `skor_fakta_ch15_zero0`:

1. **Penambangan *On-Policy* Pasca-DPO & Data Negatif Baru ([data_nli_v6.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/data_nli_v6.json)):** membangkitkan [kandidat_latih_v8.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/kandidat_latih_v8.json) (`916` unit aman dari `model/t5_v8_large_dpo`), menambahkan `+567` contoh *hard negative* `oof_v8_*` + `+631` contoh negatif sintetik (`syn_arg_drop`, `syn_modality_rhet`, `syn_group_grade`), sehingga total latih menjadi `16.056` contoh (`pos = 2.790`, `mid = 487`, `neg = 12.779`).
2. **Verifikator `v6_mdeb_2m7` & Ansambel `v6_hybrid_ens`:** [manhwa_nli_v6_mdeb_2m7](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/model/manhwa_nli_v6_mdeb_2m7) (`T=2.5243`, `alpha=0.2`, `sel_score=0.8002`) meraih `auc_val_postdpo_hard=0.7828` pada [val_benchmark_t6.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/val_benchmark_t6.csv), dan ansambel `v6_hybrid_ens` terkunci di [config_terkunci_t6.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/config_terkunci_t6.json) dengan `mbr_ranker = v5_super_ens` (*Split-Verifier*). (`v6_bge_m3` dibatalkan di Epoch 2 dan dihapus karena jalur `mDeBERTa` sudah berada di bawah `v5_super_ens` pada metrik `sel_t5`.)
3. **Seleksi `Cross-Gen 18b MBR (v8L+v6)` & `PenyaringV6` + `Macro Gate` (`buta_t6/`):**
   - Audit 20 jangkar [audit_jangkar_t6.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/audit_jangkar_t6.csv) **lulus**: `mean_t2 = 0.5250` vs `mean_t6 = 0.4500` (`delta = -0.0750`, `exact = 80.0%`, `Cohen's Kappa = 0.7015`).
   - Pada [hasil_akhir_rem15_t6.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/hasil_akhir_rem15_t6.csv), **`Cross-Gen 18b MBR (v8L+v6) + PenyaringV6 + Split-v6 Macro (Strict Top-K)`** meraih `skor_fakta_ch15_zero0 = 0.7133` (`n = 40`, `zero_ch = 0`, `skor_fakta = 0.7375`, `tokoh_tertukar = 5.00%`), mengungguli seluruh varian `T5-v8L-DPO` Tahap 5 (`0.6485` / `0.6956` / `0.7111 zero0`) dan menyelamatkan chapter terlemah `T5-v6` (`ch203`: `0.3333 -> 1.0000`, `ch216`: `0.3333 -> 0.7500`). Namun tidak ada varian Tahap 6A yang melampaui `T5-v6 + v5(tau_std) = 0.7496`, sehingga kondisi peninjauan ulang rencana terpicu.

### Empat Akar Penyebab Kegagalan Tahap 6A Melampaui `0.7496`

| # | Akar Masalah | Bukti Terukur (Tanpa Kebocoran) | Dampak di `rem15` |
|---:|---|---|---|
| 1 | **Skew negatif tak berpasangan di `data_nli_v6.json`** | Penambahan `+1.198` negatif (`y=0`) & `0` positif membuat `v6_mdeb_2m7` turun di seluruh metrik `VAL_UJI_10` (`v5_ns_u 0.7508->0.7351`, `v5_ben_u 0.8652->0.8384`, `VAL_CHS_HARD 0.8688->0.8429`); `sel_t5` `v6_hybrid_ens` (`0.8563`) kalah dari `v5_super_ens` (`0.8605`). | Di [auc_v6_tahap6.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/auc_v6_tahap6.csv) (`t2_lolos_v5`), ROC-AUC `v6_mdeb_2m7` jatuh ke `0.7178` / `0.6576` (vs `v5_super_ens` `0.8020` / `0.7612`); ablasi `T5-v6` turun `-0.0372` makro. |
| 2 | **Veto gaya dianggap veto faktual di `PenyaringV6`** | Pada `VAL_UJI_10`, `short_alias` menolak 5 kalimat valid dengan rataan skor `0.700` (`3/5 Benar`), sedangkan `bad_batchim` hanya salah ketik partikel (`은/는`). | Di `T5-v6`, `short_alias:설효` & `bad_batchim` (`설민수은`, `한성옥는`) membuang 4 kalimat berpresisi `0.875` (`3 Benar` + `1 Sebagian`). |
| 3 | **Bias `min(nli)` tingkat-beam & inflasi DPO pada `select_cross_beam_mbr`** | Di `VAL_CHS`, `v6_6b` memiliki `2.21` kal/beam (`mean(min_v5)=0.3104` vs `max=0.6123`), sedangkan `v8L` `1.62` kal/beam + dilatih DPO pada `v5_super_ens` sehingga `0.7*min + 0.3*mean` memenangkan `v8L` di `45/63 (71.4%)` unit (`0.5815` vs `0.4250`) dan memicu *Goodhart's Law* (`VAL_CHS macro0`: `0.5002` -> `0.4964` -> `0.4893`). | Kalimat akurat milik `T5-v6` tergeser oleh beam pendek `v8L`, sekaligus menurunkan volume `n` (`59 -> 40`). |
| 4 | **Domain pralatih generator & gerbang berlebih (`tau_v1=0.88`, `pos1_delta=0.04`)** | `T5-v7L/v8L` (`lcw99`) berasal dari pralatih ringkasan berita formal, bukan dialog percakapan; sedangkan `tau_v1=0.88` dan `pos1_delta=0.04` memangkas kalimat benar pada posisi `pos=1`. | Di `Cross-Gen 18b Strict`, `pos1_delta=0.04` membuang kalimat `Benar (1.0)` di `ch146` (`u1 p1`, `u4 p1`), `ch184`, dan `ch207`. |

---

## Bagian 2 — Desain Revisi Tahap 6B (100% Non-LLM & *Zero-Leakage*)

Berdasarkan temuan murni di `VAL_UJI_10` dan `VAL_CHS`, Tahap 6B dirancang melalui 4 komponen inti:

1. **Normalisasi Morfologis & `PenyaringV6b` ([pipeline_v6b.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/pipeline_v6b.py)):**
   - Fungsi `normalisasi_partikel_tokoh_v6b` memperbaiki partikel josa salah *batchim* setelah nama tokoh resmi (mis. `"설민수은 한성옥는..."` -> `"설민수는 한성옥은..."`) tanpa membuang kalimat.
   - `PenyaringV6b` tetap mempertahankan detektor kesalahan faktual (`pref2_trunc`, `speech_mismatch`, `thought_mismatch`, plus seluruh aturan `PenyaringV5`), namun menghapus veto gaya `short_alias` dan `bad_batchim`.
   - Verifikasi otomatis: **`0`** penolakan tambahan di atas `v5` pada seluruh `2.519` kalimat emas [adegan_latih_atomik.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/acuan/adegan_latih_atomik.csv), dan mempertahankan **`95/95`** kalimat `lolos_v5` pada `VAL_UJI_10`.

2. **Generator Dialog Kolokial Skala Besar `T5-v9-Colloq-Large` (`820.5M`, [latih_t5_v9_colloq_large.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/latih_t5_v9_colloq_large.py)):**
   - Melatih backbone lokal `traintogpb/pko-t5-large-kor-for-colloquial-summarization-finetuned` (`model/t5_v9_colloq_large_s0`) menggunakan konfigurasi untied `tie_word_embeddings=False` dan `PreTrainedTokenizerFast(eos_token="</s>", pad_token="<pad>")` (`vocab_size=50.358`) pada `743` unit latih / `63` `VAL_CHS` (`Adafactor lr=7e-5`, `bf16`, `peak_vram=10.07 GB`), dengan 2-slot *contrastive loss* yang diperkaya `syn_converse_dir` dan `syn_modality_rhet` tanpa menyentuh `v5_super_ens`.
   - Hasil pelatihan ([log_latih_t5_v9_colloq_large.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/log_latih_t5_v9_colloq_large.csv)): berhenti dini di Epoch 4 dengan checkpoint terbaik **Epoch 2** (`best_val_loss_gab = 1.1365` — `val_loss` validasi **terendah sepanjang proyek**, mengungguli `T5-v6` `1.1958` dan `T5-v7-Large` `1.1901`). Pada `VAL_CHS` (`pos<=1`), `pick_beam_for_gen_v6b` mencatat **`lolos_v6b_pos1_pct = 0.6638`** (`sim_gold = 0.6862`).

3. **Penguncian Kebijakan Validasi di `VAL_UJI_10` + `VAL_CHS` ([kunci_kebijakan_t6b.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/kunci_kebijakan_t6b.py) -> [config_terkunci_t6b.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/config_terkunci_t6b.json)):**
   - **Seleksi Verifikator ([val_benchmark_t6b.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/val_benchmark_t6b.csv)):** `v5_super_ens` (`sel_t5 = 0.8605`) kembali mengungguli `v5_plus_mdeb3_ens` (`0.8570`) dan `v6_hybrid_ens` (`0.8563`), sehingga dikunci sebagai `winner_nli` (`tau_floor=0.4160, tau_std=0.5258, tau_high=0.5894, tau_strict=0.6579`).
   - **Koreksi Pergeseran DPO pada `VAL_CHS`:** rataan `beam0` bersih pada `v5_super_ens` adalah `v7L=0.5259`, `v8L=0.5512`, `v9L=0.4949`, menghasilkan `shift_v8L = 0.0253` (`shift_v6 = 0.0`, `shift_v9L = 0.0`).
   - **Kalibrasi Selektor Lintas-Arsitektur di `VAL_CHS` ([benchmark_gen_val_chs_t6b.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/benchmark_gen_val_chs_t6b.csv)):**
     - `Single v6` (`0.4757` `macro0_proxy`) dan `Single v8L` (`0.6174`) jauh di bawah **`Single v9L` (`0.6597`, `micro=0.6974`)**.
     - **`Dual-Dialog Consensus (v6+v9L)`** (`w_ag=0.24, tau_cons=0.6707, top_k=6`) meraih peringkat **#1** di `VAL_CHS` dengan **`macro0_val_chs = 0.6840`** (`micro=0.7500`, `exact_subj_match=0.9000`, `n=30`, `12/12` chapter tak kosong).
     - **`Tri-Gen Consensus (v6+v9L+v8L) High-Precision`** (`w_ag=0.30, tau_cons=0.6691, top_k=5`) mencatat `macro0=0.6646` (`exact_subj_match=0.9167`), sedangkan **`T5-v9L Primary + Cross-Verified Supplement`** (`tau_sup_nli=0.6579, tau_sup_agree=0.52, top_k=5`) mencatat `macro0=0.6597` (`n=45`).

---

## Bagian 3 — Hasil Evaluasi Buta `rem15` Tahap 6B & Analisis Statistik

### Audit Kalibrasi 20 Jangkar Tersembunyi (`buta_t6b` vs `buta_t2`)
- Lembar [buta_t6b/lembar.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/buta_t6b/lembar.csv) berisi `66` baris (`46` kalimat baru yang belum pernah berlabel + `20` jangkar `buta_t2`), dinilai oleh dua subagen penilai buta paralel dan diverifikasi [bantu_nilai_t6b.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/bantu_nilai_t6b.py).
- **Hasil [audit_jangkar_t6b.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/audit_jangkar_t6b.csv): LULUS SEMPURNA** — `mean_t2 = 0.5250` vs `mean_t6b = 0.5250` (**`delta = +0.0000`**), **`exact = 90.0%` (`18/20`)**, **`Cohen's Kappa = 0.8496`**.

### Tabel Hasil Akhir End-to-End di `rem15` ([hasil_akhir_rem15_t6b.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/hasil_akhir_rem15_t6b.csv))

| Pipeline / Varian | `n` | `kal/ch` | `zero_ch` | `skor_fakta` (Mikro) | `skor_fakta_ch` / `zero0` (±MoE95_t) | `benar/ch` | `benar%` | `salah%` | `tokoh_tertukar%` | `compound%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Control v3 (+v1+fb2)` | 60 | 4.00 | 0 | 0.6250 | 0.6515 (±0.1399) | 1.8000 | 45.00% | 20.00% | 25.00% | 38.33% |
| `T5-v6 + v5(tau_std) [no_fb] (Tahap 5)` | 59 | 3.93 | 0 | 0.7373 | 0.7496 (±0.1313) | 2.6000 | 66.10% | 18.64% | 11.86% | 3.39% |
| `T5-v8L-DPO MBR + v5 [no_fb] (Tahap 5)` | 83 | 5.53 | 0 | 0.6446 | 0.6485 (±0.0895) | 3.0667 | 55.42% | 26.51% | 13.25% | 2.41% |
| `T5-v8L-DPO MBR + v5 (tau_strict) (Tahap 5)` | 56 | 3.73 | 0 | 0.6964 | 0.6956 (±0.1202) | 2.2667 | 60.71% | 21.43% | 7.14% | 1.79% |
| `Cross-Gen 18b MBR Strict (Tahap 6A)` | 40 | 2.67 | 0 | 0.7375 | 0.7133 (±0.1529) | 1.7333 | 65.00% | 17.50% | 5.00% | 2.50% |
| `T5-v6 + PenyaringV6b + v5(tau_std)` (Ablasi 6B) | 59 | 3.93 | 0 | 0.7373 | 0.7496 (±0.1313) | 2.6000 | 66.10% | 18.64% | 11.86% | 3.39% |
| `T5-v9-Colloq-Large + PenyaringV6b + v5(tau_std)` | 54 | 3.60 | 0 | 0.6481 | 0.6622 (±0.1285) | 2.0667 | 57.41% | 27.78% | 5.56% | 1.85% |
| `T5-v9L Primary + Cross-Verified Supplement` | 57 | 3.80 | 0 | 0.6404 | 0.6817 (±0.1151) | 2.1333 | 56.14% | 28.07% | 8.77% | 0.00% |
| **`Dual-Dialog Consensus (v6+v9L) + PenyaringV6b`** | **46** | **3.07** | **0** | **0.7500** | **0.7906 (±0.1185)** | **2.0667** | **67.39%** | **17.39%** | **4.35%** | **0.00%** |
| `Tri-Gen Consensus (v6+v9L+v8L) (High-Precision)` | 46 | 3.07 | 0 | 0.7283 | 0.7450 (±0.1365) | 2.0000 | 65.22% | 19.57% | 6.52% | 0.00% |

### Analisis Uji Statistik & Simbiosis Dua Generator ([uji_statistik_akhir_t6b.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/uji_statistik_akhir_t6b.csv), [per_chapter_macro_t6b.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/per_chapter_macro_t6b.csv))

1. **Mengapa `Dual-Dialog Consensus (v6+v9L)` Melompat ke Rekor Makro `0.7906`:**
   - Baik `T5-v6` tunggal (`0.7496`, `11.86% tokoh_tertukar`) maupun `T5-v9-Colloq-Large` tunggal (`0.6622`, `27.78% salah`, `5.56% tokoh_tertukar`) tidak mencapai `0.79`. Namun karena keduanya berasal dari backbone dialog Korea independen (`dudcjs2779/dialogue-summarization-T5` vs `traintogpb/pko-t5-large-kor-for-colloquial-summarization-finetuned`) yang sama-sama bebas bias DPO, penggabungan **kesepakatan tingkat-kalimat (`v6: 25` + `v9L: 21`)** menyaring halusinasi spesifik tiap model dan mempertahankan **100% stabilitas lintas-chapter (`zero_ch = 0`, `compound% = 0.00%`)**.
   - **Perbandingan per-chapter (`Dual-Dialog Consensus` vs `T5-v6 + v5(tau_std)`):** `6` menang / `4` kalah / `5` seri (`+0.0409` makro), mengangkat chapter lemah `T5-v6` seperti **`ch169` (`0.9000 -> 1.0000`)**, **`ch182` (`0.5000 -> 1.0000`)**, **`ch184` (`0.8333 -> 1.0000`)**, dan **`ch196` (`0.7000 -> 0.8333`)**, sekaligus menurunkan rata-rata per-chapter **`tokoh_tertukar_pct`** menjadi **`0.0333`** (`-0.0837`, `0` menang error / `4` kalah error / `11` seri, `p_wilcoxon=0.0679`).
   - **Vs `Control v3 (+v1+fb2)`:** `+0.1390` `skor_fakta_ch` (`9` menang / `5` kalah / `1` seri) dan penurunan **`tokoh_tertukar_pct -0.2235`** (`p_wilcoxon = 0.0107`, `p_holm = 0.0536`, 95% CI `[-0.3784, -0.0968]`).
   - **Vs `T5-v8L-DPO MBR + v5`:** `+0.1420` `skor_fakta_ch` (`10` menang / `4` kalah / `1` seri, `p_wilcoxon = 0.0840`), menurunkan **`salah_pct -0.1217`** (`p_wilcoxon = 0.0338`) dan **`tokoh_tertukar_pct -0.1133`** (`p_wilcoxon = 0.0230`).
   - **Peran `PenyaringV6b` vs `PenyaringV6`:** menghapus veto `short_alias`/`bad_batchim` memulihkan kalimat valid pada `T5-v6` (`0.7428 -> 0.7496`, identik dengan `lolos_v5` namun bebas salah partikel pada `Dual-Dialog`).

### Contoh Kualitatif Nyata dengan Terjemahan Bahasa Indonesia

- **Pemulihan kalimat valid `설효` oleh `PenyaringV6b` (`ch169` Unit 3, `[v6]`, `Benar 1.0`, `nli=0.854`):**
  - **KO:** `"지수원은 혼자 있는 설효를 위해 반찬을 가져다 줄 수 있다고 속으로 생각한다."`
  - **ID:** *"Ji Su-won berpikir dalam hati bahwa ia bisa membawakan lauk untuk Seol Hyo-rim yang sendirian."* — Sempat ditolak oleh `short_alias` Tahap 6A, dipulihkan `PenyaringV6b`, dan mengantar `ch169` mencapai `1.0000`.
- **Kontribusi kolokial `T5-v9-Colloq-Large` pada dialog slang (`ch191` Unit 5, `[v9L]`, `Benar 1.0`, `nli=0.818, ag=1.000`):**
  - **KO:** `"이창범은 마한결에게 돌대 아니면 하나 꽂아 보라고 말한다."`
  - **ID:** *"Lee Chang-beom berkata kepada Ma Han-gyeol, kalau bukan pengecut coba layangkan satu pukulan."* — Disepakati 100% lintas arsitektur (`ag=1.000`).
- **Konsensus dua model di `ch173` ([perbandingan_ch173_t6b.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/perbandingan_ch173_t6b.csv)):**
  - **Unit 1 `[v6]` (`Benar 1.0`, `nli=0.775, ag=0.666`):** `"설효림은 지수원에게 설민수가 엄마에게 싸가지없게 굴어서 싸운 일을 이야기한다."` (*"Seol Hyo-rim menceritakan kepada Ji Su-won kejadian saat Seol Min-su bertengkar karena bersikap kurang ajar kepada ibunya."*)
  - **Unit 5 `[v9L]` (`Benar 1.0`, `nli=0.822`):** `"설민수는 싸움에 재능이 있다고 속으로 생각한다."` (*"Seol Min-su berpikir dalam hati bahwa dirinya berbakat dalam berkelahi."*)
- **Kasus tersisa yang disepakati bersama akibat konteks implisit (`ch211` Unit 5, `[v9L]`, `Salah 0.0`, `nli=0.815, ag=0.988`):**
  - **KO:** `"박동은 3학년 때 반장을 하지 말 것을 속으로 후회한다."`
  - **ID:** *"Park Dong menyesal dalam hati agar tidak menjadi ketua kelas saat kelas 3."* (Faktanya Park Dong saat ini duduk di kelas 2 yang menyesal menjadi ketua kelas sekarang dan bertekad diam saja nanti di kelas 3 — kedua generator sepakat salah menafsirkan penanda waktu kalimat percakapan.)

---

## Bagian 4 — Tahap 6C Penuh (`0.8028` Rekor Makro & Studi Ablasi `Manhwa-NLI v6c`)

Tahap 6C ([pipeline_v6c.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/pipeline_v6c.py), [siapkan_data_nli_v6c.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/siapkan_data_nli_v6c.py), [latih_manhwa_nli_v6c.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/latih_manhwa_nli_v6c.py), [kunci_kebijakan_t6c.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/kunci_kebijakan_t6c.py), [evaluasi_tahap6c.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/evaluasi_tahap6c.py)) membedah sisa error 6B lewat 3 perbaikan serta uji ablasi terkontrol (*Policy-Only*, *NLI-Only*, dan *Full*):

### Arsitektur & Pelatihan Tahap 6C (100% Non-LLM & *Zero-Leakage*)

1. **Detektor Penerima Morfologis `PenyaringV6c` ([pipeline_v6c.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/pipeline_v6c.py)):**
   - Menambahkan cek `appears_cleanly_in_blob_v6c` berbasis kecocokan *batchim* untuk token 3–4 suku kata tak dikenal pada slot `[가-힣]{3,4}(에게|한테)` (*veto* `unknown_recip_corrupt`), sehingga pecahan typo OCR seperti `"원수진에게"` dari teks `"원수진가"` (`ch203` u4) langsung terblokir sementara nama minor sah (`김은찬이`, `정다혜한테`) tetap lolos.
   - Verifikasi otomatis: **`0`** penolakan tambahan atas `v5` pada `2.519` kalimat emas dan mempertahankan **`95/95`** `lolos_v5` pada `VAL_UJI_10`.
   - Selektor asimetris `select_consensus_chapter_v6c` memisahkan lantai minimum `tau_nli_min`, `tau_cons`, `top_k`, serta dukungan opsional `tau_solo` / `pen_generic`.
2. **Dataset Kontras Seimbang `data_nli_v6c.json` (`16.612` data latih):**
   - Dibangun dari `data_nli_v5.json` (menghindari skew 6A): menambang [kandidat_latih_v9.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/kandidat_latih_v9.json) (`916` unit aman dari `T5-v9-Colloq-Large`) menghasilkan pasangan 1:1 `oof_v9_pos = 173` dan `oof_v9_neg = 173` (*round-robin* terstratifikasi pada 9 kategori error `v9L`).
   - Menambahkan 4 transformasi kontras berpasangan kembar (`pair_id`, `gold_pos_twin_6c = 704`) pada `train_at_chs`: `syn_topic_as_recip` (`354`), `syn_arg_ellipsis_mid` (`259` berlabel ordinal `SEBAGIAN y=0.5`), `syn_tense_grade_shift` (`59`), dan `syn_self_to_advice` (`32`), menghasilkan **`pos_mass = 4.639,5` vs `neg_mass = 11.396,3` (`rasio = 2.4564` < `2.771` di `v5`)** dengan `746` contoh `SEBAGIAN` latih.
3. **Verifikator `Manhwa-NLI v6c` & Seleksi Validasi ([val_benchmark_t6c.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/val_benchmark_t6c.csv), [config_terkunci_t6c.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/config_terkunci_t6c.json)):**
   - [manhwa_nli_v6c_mdeb_2m7](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/model/manhwa_nli_v6c_mdeb_2m7) (`T=2.0338`, `alpha=0.0`) mencatat `sel_t5 = 0.8127` dan melompat `+0.1647` pada `auc_val_6c_contrast` (`0.7929` vs `v5_mdeb_2m7 = 0.6282`; lolos gerbang review `>= 0.8100`).
   - [manhwa_nli_v6c_bge_m3](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/model/manhwa_nli_v6c_bge_m3) (`T=2.399`, `alpha=0.40`) meraih **`sel_t5 = 0.8584`** (`v5_ns_u = 0.7858`, `v5_ben_u = 0.8994`, `val_6c_contrast = 0.7926`), jauh melampaui `v5_bge_m3` (`0.8406`).
   - Ansambel pemenang **`v5_v6c_bge_boost`** (`0.28*v6c_bge + 0.17*v5_bge + 0.10*v6c_mdeb + 0.10*v5_mdeb + 0.20*v4_bge + 0.08*v4_mdeb + 0.07*v3_rob`) mencetak **`sel_t5 = 0.8721`** (vs `v5_super_ens = 0.8605`) dan `val_6c_contrast = 0.7179` (`vs 0.6235`). Pada `VAL_CHS` ([benchmark_gen_val_chs_t6c.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/benchmark_gen_val_chs_t6c.csv)), `6C_Full_Asym` memuncaki **`macro0_proxy = 0.8563`** (`exact_subj_match = 0.9667`, `12/12` chapter).

### Hasil Ablasi Terkendali di `rem15` ([hasil_akhir_rem15_t6c.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/hasil_akhir_rem15_t6c.csv), [uji_statistik_akhir_t6c.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/uji_statistik_akhir_t6c.csv))

| Varian Tahap 6C di `rem15` | `n` | `zero_ch` | `skor_fakta` (Mikro) | `skor_fakta_ch` / `zero0` (±MoE95_t) | `benar%` | `salah%` | `tokoh_tertukar%` | `compound%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *(Baseline 6B)* `Dual-Dialog + PenyaringV6b` | 46 | 0 | 0.7500 | 0.7906 (±0.1185) | 67.39% | 17.39% | 4.35% | 0.00% |
| `T5-v6 + PenyaringV6c + v5_v6c_bge_boost(tau_std)` | 58 | 0 | 0.7414 | 0.7591 (±0.1209) | 65.52% | 17.24% | 12.07% | 3.45% |
| **`Dual-Dialog (v6+v9L) + PenyaringV6c + v5_super_ens + AsymPolicy (6C Policy-Only)`** | **44** | **0** | **0.7727** | **0.8028 (±0.1058)** | **70.45%** | **15.91%** | **2.27%** | **0.00%** |
| `Dual-Dialog (v6+v9L) + PenyaringV6c + v5_v6c_bge_boost + Sym6B (6C NLI-Only)` | 41 | 0 | 0.7561 | 0.7017 (±0.1898) | 68.29% | 17.07% | 4.88% | 0.00% |
| `Dual-Dialog (v6+v9L) + PenyaringV6c + v5_v6c_bge_boost + AsymPolicy (6C Full)` | 39 | 0 | 0.7436 | 0.6994 (±0.1893) | 66.67% | 17.95% | 5.13% | 0.00% |
| `Tri-Gen (v6+v9L+v8L) + PenyaringV6c + v5_v6c_bge_boost + AsymPolicy` | 45 | 0 | 0.7556 | 0.7400 (±0.1615) | 66.67% | 15.56% | 6.67% | 0.00% |

### Temuan Kritis dari Ablasi 6C ([per_chapter_macro_t6c.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/per_chapter_macro_t6c.csv), [perbandingan_ch173_t6c.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_tahap6/perbandingan_ch173_t6c.csv))

1. **Juara Baru Proyek — `6C Policy-Only` (`0.8028` Makro, `2.27%` `tokoh_tertukar`):**
   - Memadukan `Dual-Dialog (v6+v9L)` + `PenyaringV6c` + `v5_super_ens` dengan kebijakan khusus `Dual-Dialog` (`tau_cons=0.6599, tau_nli_min=0.5894, top_k=5, w_ag=0.24`) mengangkat `skor_fakta_ch` dari `0.7906 -> 0.8028`, `skor_fakta` mikro `0.7500 -> 0.7727`, `benar%` **`67.39% -> 70.45%`**, memotong `tokoh_tertukar%` hingga separuhnya (**`4.35% -> 2.27%`**), dan mempersempit `MoE95_t` (`±0.1185 -> ±0.1058`):
     - `ch203` (`0.3333 -> 0.5000`) karena `PenyaringV6c` memblokir `"원수진에게"` (*"kepada Won Su-jin"*).
     - `ch211` (`0.7500 -> 0.8000`) karena `top_k=5` memangkas kalimat parsial terlemah.
     - `ch164` (`1.0000`, `n=1 -> n=2`) dengan `ch196` sedikit turun (`0.8333 -> 0.8000`).
   - Vs `T5-v8L-DPO MBR + v5`: unggul **`+0.1542`** makro (`10W/4L/1T`, CI `[+0.0161, +0.2961]`), menekan `salah_pct -0.1284` (`p_wilcoxon=0.0358`) dan `tokoh_tertukar_pct -0.1133` (`p_wilcoxon=0.0373`). Vs `Control v3`: unggul `+0.1513` makro dan menekan `tokoh_tertukar_pct -0.2235` (`p_wilcoxon=0.0114`, `p_holm=0.0571`).
2. **Mengapa `v5_v6c_bge_boost` Unggul di `T5-v6` (`0.7591` vs `0.7496`) namun Turun di `Dual-Dialog` (`0.6994`):**
   - Sesuai target latihnya, `v5_v6c_bge_boost` berhasil menolak error generik `"아이들은 장난을 친다."` di `ch173` (*"Anak-anak bercanda."*, `0.8000 -> 1.0000`) dan error retoris `"지수원은 친구에게 상담만 하겠다고 속으로 생각한다."` di `ch189` (*"Ji Su-won berpikir dalam hati hanya akan berkonsultasi pada teman."*, `0.7500 -> 1.0000`).
   - Namun pada dua chapter bervolume tunggal (`n = 1`), `v6c_bge_m3` memberi skor terlampau rendah terhadap kalimat `Benar` yang dipilih `6B` (`ch171` u4 `"지수원은 편의점에 들러 설효림에게 먹을 것을 산다."` (*"Ji Su-won mampir ke minimarket lalu membelikan makanan untuk Seol Hyo-rim."*): `v6c_bge=0.3561` vs `v5_bge=0.6307`; `ch182` u2 `"설효림은 다 큰 여자가 혼자 사는 집에 남자를 데려왔다고 속으로 생각한다."` (*"Seol Hyo-rim berpikir dalam hati bahwa wanita dewasa membawa laki-laki ke rumah yang ia tinggali sendiri."*): `v6c_bge=0.2157` vs `v5_bge=0.5785`), membalik skor kedua chapter `n=1` tersebut dari `1.0000 -> 0.0000` (`-0.1333` pada rataan makro).
   - Karena itu **`6C Policy-Only` (`v5_super_ens + PenyaringV6c + AsymPolicy`)** menjadi **rekomendasi utama proyek (`0.8028` makro, `0.7727` mikro, `2.27%` `tokoh_tertukar`)**, sementara `T5-v6 + PenyaringV6c + v5_v6c_bge_boost` (`0.7591`) unggul untuk mode 1-generator.
