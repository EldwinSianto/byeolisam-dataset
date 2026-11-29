# Laporan Uji Resmi 26 Chapter (`uji_resmi_26ch`) — Pipeline Non-LLM Final (`t5_bc_s0` + `t5L_bc_s0` + `PenyaringFinal` + *Salvage* + Verifikator NLI)

> [!IMPORTANT]
> **Keterangan Metodologi & Transparansi (Wajib Dibaca):**
> 1. **100% Non-LLM di dalam sistem ringkasan:** Seluruh pipeline yang diuji bebas dari LLM generatif besar—hanya memakai model peringkas lokal `T5-base` (`model/t5_bc_s0`) dan `T5-large` (`model/t5L_bc_s0`), penapis deterministik berbasis aturan (`PenyaringFinal`), penyemat `KR-SBERT 110M`, serta verifikator NLI ringan (`Manhwa-NLI v1` `KLUE-RoBERTa 110M`, `Manhwa-NLI v2 RoBERTa 110M`, `KLUE-RoBERTa-Large 337M`, dan pembanding *zero-shot* `Huffon/klue-roberta-base-nli`).
> 2. **Penilaian fakta dilakukan oleh penilai LLM (bukan manusia):** Evaluasi buta pada `buta_resmi/` (`394` kalimat unik = `342` keluaran generatif + `52` kalimat jangkar dari `buta2`) terhadap transkrip dialog berlabel penuh 26 chapter (`data/dialog.csv`, `3.205` baris dialog) dilakukan secara berurutan oleh **penilai LLM (bukan manusia)** sebelum berkas kunci [kunci.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/buta_resmi/kunci.csv) dibuka.
> 3. **Pra-daftar 1× Uji Resmi tanpa *tuning* ulang & *Zero Leakage*:** Seluruh bobot model, *prompt*/input `bersih_gabung_final_lines`, aturan `PenyaringFinal`, logika `salvage_clauses`, bobot *reranking*, dan ambang batas penyaringan (`v1 0,96/0,97`, `v2_ens 0,80/0,83`, *fallback* `min 2 kalimat/ch`) dikunci permanen sebelum menyentuh 26 chapter uji (`ch020..ch210`). Tidak ada penyetelan ambang pasca-pembukaan kunci.

---

## Ringkasan Eksekutif & Putusan Jujur

Pengujian resmi pada **26 chapter uji yang belum pernah dilihat saat pelatihan atau *tuning*** ([hasil_uji_resmi_26ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/hasil_uji_resmi_26ch.csv), [uji_statistik_26ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/uji_statistik_26ch.csv)) memberikan gambaran yang jauh lebih jernih dan realistis dibanding uji pengembangan 6 chapter (`v3`/`v4`):

1. **Kombinasi *ensemble rerank* + verifikator NLI (`t5_ens_final_rerank`) menang telak atas baseline `T5` tunggal maupun `KoBART` tanpa saring:**
   - Dari baseline mentah `t5_bc_final_beam0 (semua)` (`skor_fakta = 0,3750`, `1,58 benar/ch`, `50,0%` tokoh tertukar), pipeline lengkap **`t5_ens_final_rerank + v1(0,96)`** (`5,08 kal/ch`, `0/26` chapter kosong) mencapai **`skor_fakta = 0,5947`** (rata-rata per chapter **`0,5902`**), **`2,46 benar/ch`** (`48,5% Benar`), dan menurunkan `Tokoh tertukar` menjadi **`22,0%`** (`+0,2235` di atas `buta2::T5-large semua`, `p_holm = 0,0019`, menang di `22/26` chapter).
   - Pada mode presisi tinggi dengan *fallback* minimum 2 kalimat per chapter (`0/26` kosong), **`t5_ens_final_rerank + v1(0,97)+fb2`** (`4,08 kal/ch`) mencapai **`skor_fakta = 0,6274`** (ch **`0,6311`**), **`2,15 benar/ch`** (`52,8% Benar`), dan **`19,8%` tokoh tertukar**; sementara **`t5_ens_final_rerank + v2_ens(0,80)+fb2`** (`3,50 kal/ch`) mencatat angka hampir identik **`skor_fakta = 0,6264`** (ch **`0,6263`**), **`1,85 benar/ch`** (`52,7% Benar`), dan **`19,8%` tokoh tertukar**.
2. **Perbandingan jujur terhadap juara `buta2` sebelumnya (`KoBART per adegan + cek`: `0,5294`, `4,58 kal/ch`, `1,62 benar/ch` termasuk `24,4%` salinan dialog):**
   - Pada **jumlah kalimat `Benar` per chapter**, `t5_ens_final_rerank (semua)` (`2,69 benar/ch`, `0%` salinan dialog) **menang signifikan secara statistik** atas `KoBART + cek` (`+1,08 benar/ch`, **`p_holm = 0,0366`**, menang di `16` chapter vs kalah di `1` chapter). Varian tersaring `+ v1(0,96)` (`2,46 benar/ch`, `5,08 kal/ch`) juga unggul nominal (`p_wilcoxon = 0,0244`, `p_holm = 0,1709` non-signifikan pasca-koreksi).
   - Pada **`skor_fakta` rata-rata per chapter**, `t5_ens_final_rerank + v1(0,96)` (`+0,0719`, `16M/9K/1S`) maupun `+ v2_ens(0,80)+fb2` (`+0,1080`, `14M/10K/2S`) unggul secara arah, namun **belum mencapai signifikansi statistik setelah koreksi majemuk** (`p_wilcoxon = 0,1334–0,3001`, CI 95% `[-0,025, +0,240]`), meski perlu dicatat bahwa penilaian sesi ini lebih ketat `-0,0769` pada 52 jangkar kalibrasi (khususnya `-0,1538` pada jangkar KoBART yang menyalin dialog mentah).
3. **Setiap komponen non-LLM menyumbang kenaikan terukur kecuali pergantian `v1 -> v2`:**
   - **Generator dasar saja tidak cukup:** `t5_bc_final_beam0 (semua)` (`0,3750`) hampir identik dengan `buta2::T5 base` (`0,3544`, `p = 0,7775`).
   - **`PenyaringFinal`** menaikkan `beam0` sebesar **`+0,0481`** skor fakta per chapter (`p_holm = 0,0384`, `18M/5K/3S`) dan menekan tokoh tertukar `-8,9%p`.
   - **`salvage_clauses` dua arah** memberi lonjakan signifikan pada `beam0`: **`+0,0410`** (`p_holm = 0,0384`) dan **`+0,62 benar/ch`** (`1,58 -> 2,19`, **`p_holm = 0,0149`**, `11M/0K/15S`), dan bila digabung dengan `+ v2_ens(0,80)+fb2` melesat **`+0,1132`** dibanding `beam0` tersaring (`0,4359 -> 0,5491`, `p_holm = 0,0255`).
   - **`t5_ens_final_rerank` (menggabungkan 6-beam `T5-base` + 4-beam `T5-large` + *salvage* + `PenyaringFinal` + NLI *reranking*)** adalah penyumbang dampak terbesar: **`+0,1581`** skor fakta ch tanpa filter (`p_holm = 0,0034`, `21M/5K`), **`+1,12 benar/ch`** (`p_holm = 0,0085`), dan **`-22,1%p` tokoh tertukar** (`p_holm = 0,0037`).
4. **Mengapa angka uji resmi (`0,595–0,627`) turun dari uji *tuning* 6 chapter `v3`/`v4` (`0,733–0,882`)?**
   - Pada 6 chapter awal (`ch001..ch016`), kalimat lebih pendek dan variasi pembicara lebih sempit, ditambah ambang batas dipilih setelah melihat metrik 6 chapter tersebut. Pada 26 chapter uji yang penuh adegan ramai lintas bab, ~`27%` kalimat lolos tetap mengandung kekeliruan tokoh halus atau pembalikan subjek-objek. Ini menegaskan pentingnya uji buta pra-daftar 26 chapter agar klaim kinerja tetap jujur.

---

## 1. Audit Kalibrasi 52 Jangkar vs `buta2` (`audit_jangkar_buta2.csv`)

Sebelum analisis utama, `52` kalimat jangkar dari `buta2` (`26` dari `kobart_unit` + `26` dari `t5_806_s0`, 2 per chapter) yang disisipkan diam-diam ke dalam `lembar.csv` dicocokkan kembali dengan label `buta2` ([audit_jangkar_buta2.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/audit_jangkar_buta2.csv)).

| Kelompok Jangkar | `n` | Skor `buta2` | Skor `buta_resmi` | `delta_skor` (`resmi - buta2`) | Sama Persis | Selisih `<= 0,5` | `kappa` *(unweighted)* | `kappa` *(linear)* | `kappa` *(quadratic)* | Ambang Pra-Daftar (`\|Δ\|<=0,12 & κ>=0,50`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`semua_52`** | **52** | **0,4038** | **0,3269** | **-0,0769** | **75,0%** | **98,1%** | **0,6038** | **0,6520** | **0,7095** | **LOLOS (`True`)** |
| `anchor_kobart_26` | 26 | 0,5192 | 0,3654 | -0,1538 | 65,4% | 96,2% | 0,4812 | 0,5255 | 0,5795 | Ketat pada salinan mentah |
| `anchor_t5_26` | 26 | 0,2885 | 0,2885 | **0,0000** | **84,6%** | **100,0%** | **0,7333** | **0,7806** | **0,8380** | Nol bias (`0,0000`) |

**Matriks Konfusi 52 Jangkar (baris = `buta2`, kolom = `buta_resmi`):**

| `buta2` \ `buta_resmi` | `Benar` | `Sebagian salah` | `Salah` | Total |
|---|---:|---:|---:|---:|
| `Benar` | **5** | 6 | 1 | 12 |
| `Sebagian salah` | 0 | **15** | 3 | 18 |
| `Salah` | 0 | 3 | **19** | 22 |
| **Total** | 5 | 24 | 23 | **52** |

- **Temuan kunci:** Untuk kalimat bergaya T5 (`anchor_t5_26`), pergeseran skor tepat **`0,0000`** (`κ = 0,7333`). Pergeseran `-0,0769` secara keseluruhan berasal hampir seluruhnya dari **`anchor_kobart_26`**: dari 13 jangkar yang berbeda skor, **6 di antaranya** (`ch040-R01`, `ch050-R14`, `ch063-R08`, `ch102-R12`, `ch130-R12`, `ch185-R04`) adalah keluaran KoBART berformat `Salinan dialog` mentah seperti `양진수: 내 학교생활은 이제 볼 것도 없다.` (*"Yang Jin-soo: kehidupan sekolahku sekarang sudah tidak ada harapan lagi"*) atau `홍애라 : 인기 ᄌᄂ 많으면서 접으라고요.` (*"Hong Ae-ra : katanya populer banget suruh lipat jari"* dengan jamo terpisah). Di `buta2` kalimat-kalimat itu diberi `Benar (Salinan dialog)`, sedangkan rubrik konsisten `buta_resmi` menurunkannya menjadi `Sebagian salah (Format rusak)`. Artinya perbandingan kita melawan `buta2::KoBART (+ cek)` justru **konservatif**.

---

## 2. Tabel Perbandingan Utama 26 Chapter & Uji Statistik

Data lengkap seluruh varian × aturan saring pra-daftar tersedia di [hasil_uji_resmi_26ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/hasil_uji_resmi_26ch.csv), [hasil_otomatis_26ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/hasil_otomatis_26ch.csv), dan [uji_statistik_26ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/uji_statistik_26ch.csv).

### 2.1 Ringkasan Kinerja Pipeline Non-LLM vs Baseline `buta2` (`n_ch = 26`, `0` kebocoran)

| Model / Varian | Penyaring | `n` | `kal/ch` | `zero_ch` | `skor_fakta` (mikro) | `skor_fakta_ch` (makro) | `benar/ch` (`% Benar`) | `% Sebagian` | `% Salah` | `Tokoh tertukar` | `Kejadian dikarang` | `R1_kal` / `Sim_kal` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `buta2::T5 base` | `semua` | 237 | 9,12 | 0 | 0,3544 | 0,3546 | 1,58 (17,3%) | 36,3% | 46,4% | 55,3% | 4,6% | — |
| `buta2::T5 base` | `+ cek` | 158 | 6,08 | 0 | 0,4241 | 0,4264 | 1,42 (23,4%) | 38,0% | 38,6% | 41,1% | 6,3% | — |
| `buta2::T5-large` | `semua` | 221 | 8,50 | 0 | 0,3710 | 0,3668 | 1,62 (19,0%) | 36,2% | 44,8% | 51,6% | 2,7% | — |
| `buta2::KoBART per adegan` | `semua` | 183 | 7,04 | 0 | 0,4044 | 0,4001 | 1,88 (26,8%) | 27,3% | 45,9% | 43,7% | 0,0% *(19,7% sal)* | — |
| **`buta2::KoBART per adegan`** *(juara lama)* | **`+ cek`** | **119** | **4,58** | **0** | **0,5294** | **0,5183** | **1,62 (35,3%)** | **35,3%** | **29,4%** | **31,9%** | **0,0%** *(24,4% sal)* | — |
| `t5_bc_final_beam0` | `semua` | 204 | 7,85 | 0 | 0,3750 | 0,3628 | 1,58 (20,1%) | 34,8% | 45,1% | 50,0% | 12,8% | 0,210 / 0,134 |
| `t5_bc_final_beam0` | `+ saring_final` | 133 | 5,12 | 0 | 0,4361 | 0,4109 | 1,38 (27,1%) | 33,1% | 39,8% | 42,1% | 15,0% | 0,172 / 0,126 |
| `t5_bc_final_beam0` | `+ v1(0,96)+fb2` | 79 | 3,04 | 0 | 0,4937 | 0,4740 | 0,96 (31,6%) | 35,4% | 32,9% | 35,4% | 17,7% | 0,149 / 0,134 |
| `t5_bc_final_beam0` | `+ v2_ens(0,80)+fb2` | 69 | 2,65 | 0 | 0,4638 | 0,4359 | 0,77 (29,0%) | 34,8% | 36,2% | 33,3% | 15,9% | 0,134 / 0,113 |
| `t5_bc_final_salvage` | `semua` | 204 | 7,85 | 0 | 0,4118 | 0,4038 | 2,19 (27,9%) | 26,5% | 45,6% | 43,6% | 12,8% | 0,203 / 0,132 |
| `t5_bc_final_salvage` | `+ saring_final` | 148 | 5,69 | 0 | 0,5000 | 0,4731 | 2,15 (37,8%) | 24,3% | 37,8% | 35,1% | 13,5% | 0,172 / 0,126 |
| `t5_bc_final_salvage` | `+ v1(0,96)+fb2` | 95 | 3,65 | 0 | 0,5842 | 0,5593 | 1,69 (46,3%) | 24,2% | 29,5% | 27,4% | 13,7% | 0,156 / 0,130 |
| `t5_bc_final_salvage` | `+ v1(0,97)+fb2` | 76 | 2,92 | 0 | **0,6316** | **0,6337** | 1,54 (52,6%) | 21,1% | 26,3% | 25,0% | 10,5% | 0,128 / 0,123 |
| `t5_bc_final_salvage` | `+ v2_ens(0,80)+fb2` | 89 | 3,42 | 0 | 0,5843 | 0,5491 | 1,54 (44,9%) | 27,0% | 28,1% | 27,0% | 11,2% | 0,144 / 0,116 |
| **`t5_ens_final_rerank`** | `semua` | 173 | **6,65** | 0 | 0,5173 | 0,5209 | **2,69 (40,5%)** | 22,5% | 37,0% | 28,3% | 13,3% | 0,193 / 0,124 |
| **`t5_ens_final_rerank`** | **`+ v1(0,96)`** | **132** | **5,08** | **0** | **0,5947** | **0,5902** | **2,46 (48,5%)** | **22,0%** | **29,5%** | **22,0%** | **11,4%** | **0,174 / 0,124** |
| **`t5_ens_final_rerank`** | **`+ v1(0,97)+fb2`** | **106** | **4,08** | **0** | **0,6274** | **0,6311** | **2,15 (52,8%)** | **19,8%** | **27,4%** | **19,8%** | **9,4%** | 0,147 / 0,115 |
| **`t5_ens_final_rerank`** | `+ v2_rob(0,80)+fb2` | 110 | 4,23 | 0 | 0,5864 | 0,5771 | 2,08 (49,1%) | 19,1% | 31,8% | 23,6% | 9,1% | 0,152 / 0,111 |
| **`t5_ens_final_rerank`** | **`+ v2_ens(0,80)+fb2`** | **91** | **3,50** | **0** | **0,6264** | **0,6263** | **1,85 (52,7%)** | **19,8%** | **27,5%** | **19,8%** | **7,7%** | 0,140 / 0,116 |

*(Catatan: Varian tanpa `+fb2` pada `v1(0,96/0,97)` dan `v2_ens(0,80/0,83)` di `beam0`/`salvage` memicu 1–6 chapter kosong; lihat berkas CSV lengkap untuk rincian seluruh `42` baris = `36` kombinasi final + `6` baseline `buta2`.)*

### 2.2 Uji Statistik Berpasangan per Chapter (`Wilcoxon` + *Bootstrap* 5.000 + `Holm-Bonferroni`)

| Perbandingan (`A` vs `B`) | Ukuran | Rata `A` -> `B` | Selisih `[CI 95%]` | `M / K / S` | `p_wilcoxon` | `p_holm` |
|---|---|---:|---:|---|---:|---:|
| **`t5_ens_final_rerank (semua)` vs `KoBART (+ cek)`** | `skor_fakta` | 0,5209 vs 0,5183 | `+0,0026 [-0,0985, +0,1033]` | 11/11/4 | 0,8710 | 1,0000 |
| **`t5_ens_final_rerank (semua)` vs `KoBART (+ cek)`** | **`benar/ch`** | **2,69 vs 1,62** | **`+1,0769 [+0,4615, +1,6923]`** | **16/1/9** | **0,0041** | **0,0366** |
| `t5_ens_final_rerank + v1(0,96)` vs `KoBART (+ cek)` | `skor_fakta` | 0,5902 vs 0,5183 | `+0,0719 [-0,0560, +0,1947]` | 16/9/1 | 0,3001 | 1,0000 |
| `t5_ens_final_rerank + v1(0,96)` vs `KoBART (+ cek)` | `benar/ch` | 2,46 vs 1,62 | `+0,8462 [+0,1538, +1,5000]` | 14/3/9 | 0,0244 | 0,1709 |
| `t5_ens_final_rerank + v2_ens(0,80)+fb2` vs `KoBART (+ cek)` | `skor_fakta` | 0,6263 vs 0,5183 | `+0,1080 [-0,0251, +0,2400]` | 14/10/2 | 0,1334 | 0,9341 |
| `t5_ens_final_rerank + v2_ens(0,80)+fb2` vs `KoBART (+ cek)` | `tokoh_tertukar` | 19,8% vs 34,9% *(ch)* | `-15,1%p [-27,8, -3,3]` | 7/19/0 | 0,0260 | 0,2082 |
| **`t5_ens_final_rerank + v1(0,96)` vs `T5-large (semua)`** | **`skor_fakta`** | **0,5902 vs 0,3668** | **`+0,2235 [+0,1441, +0,3043]`** | **22/3/1** | **0,0003** | **0,0019** |
| **`t5_ens_final_rerank + v1(0,96)` vs `KoBART (semua)`** | **`skor_fakta`** | **0,5902 vs 0,4001** | **`+0,1901 [+0,0908, +0,2899]`** | **21/4/1** | **0,0016** | **0,0078** |
| **`beam0 (+ saring_final)` vs `beam0 (semua)`** | **`skor_fakta`** | **0,4109 vs 0,3628** | **`+0,0481 [+0,0199, +0,0749]`** | **18/5/3** | **0,0045** | **0,0384** |
| **`salvage (semua)` vs `beam0 (semua)`** | **`skor_fakta`** | **0,4038 vs 0,3628** | **`+0,0410 [+0,0159, +0,0708]`** | **11/3/12** | **0,0043** | **0,0384** |
| **`salvage (semua)` vs `beam0 (semua)`** | **`benar/ch`** | **2,19 vs 1,58** | **`+0,6154 [+0,3077, +0,9615]`** | **11/0/15** | **0,0025** | **0,0149** |
| **`salvage + v2_ens(0,80)+fb2` vs `beam0 + v2_ens(0,80)+fb2`** | **`skor_fakta`** | **0,5491 vs 0,4359** | **`+0,1132 [+0,0520, +0,1779]`** | **13/2/11** | **0,0025** | **0,0255** |
| **`t5_ens_final_rerank (semua)` vs `beam0 (semua)`** | **`skor_fakta`** | **0,5209 vs 0,3628** | **`+0,1581 [+0,0879, +0,2257]`** | **21/5/0** | **0,0003** | **0,0034** |
| **`t5_ens_final_rerank (semua)` vs `beam0 (semua)`** | **`tokoh_tertukar`** | **28,6% vs 50,8%** *(ch)* | **`-22,1%p [-30,3, -13,4]`** | **4/22/0** | **0,0003** | **0,0037** |
| **`t5_ens_final_rerank + v2_ens(0,80)+fb2` vs `beam0 + v2_ens`** | **`skor_fakta`** | **0,6263 vs 0,4359** | **`+0,1904 [+0,0978, +0,2773]`** | **20/2/4** | **0,0015** | **0,0160** |
| `salvage + v2_ens(0,80)+fb2` vs `salvage + v1(0,96)+fb2` | `skor_fakta` | 0,5491 vs 0,5593 | `-0,0102 [-0,0736, +0,0538]` | 8/9/9 | 0,7222 | 1,0000 |

---

## 3. *Bake-Off* 4 Verifikator NLI (`auc_verifikator_26ch.csv`)

Evaluasi dilakukan pada seluruh **`342` kalimat generatif unik** (`107` *Benar*, `201` *Non-Salah* `skor >= 0,5`) serta subset **`271` kalimat yang lolos `PenyaringFinal`** (`102` *Benar*, `169` *Non-Salah*).

| Verifikator | `generated_342` AUC (`Benar`) `[CI 95%]` | PR-AUC (`Benar`) | AUC (`Non-Salah`) `[CI 95%]` | `generated_lolos_final (n=271)` AUC (`Benar`) | `beam0_204` AUC (`Benar`) | `rerank_173` AUC (`Benar`) |
|---|---:|---:|---:|---:|---:|---:|
| `PenyaringFinal` *(biner 1/0)* | 0,6171 `[0,582, 0,652]` | 0,3734 | 0,5587 `[0,517, 0,604]` | — | 0,6415 | 0,5146 |
| `KLUE-NLI zero-shot (klue_pe)` | 0,5706 `[0,504, 0,638]` | 0,4081 | 0,5548 `[0,492, 0,619]` | 0,5765 | 0,5663 | 0,5924 |
| `KLUE-NLI margin (pe - pc)` | 0,4946 `[0,423, 0,566]` | 0,3752 | 0,4604 `[0,403, 0,521]` | 0,5089 | 0,4873 | 0,5087 |
| **`Manhwa-NLI v1 (v1_cl)`** | **0,7537 `[0,696, 0,810]`** | 0,5380 | **0,6743 `[0,615, 0,729]`** | **0,7308** | 0,6936 | **0,7319** |
| **`Manhwa-NLI v1 (v1_comb)`** | **0,7534 `[0,695, 0,808]`** | 0,5484 | **0,6682 `[0,606, 0,725]`** | **0,7211** | 0,7003 | **0,7175** |
| `Manhwa-NLI v2 RoBERTa (v2r_comb)` | 0,7309 `[0,675, 0,784]` | 0,4996 | 0,6392 `[0,576, 0,699]` | 0,6826 | 0,7051 | 0,6895 |
| `Manhwa-NLI v2 Ensemble (v2e_unit)` | 0,7471 `[0,693, 0,800]` | 0,5545 | 0,6528 `[0,597, 0,712]` | 0,6898 | **0,7654** | 0,6797 |
| **`Manhwa-NLI v2 Ensemble (v2e_comb)`** | **0,7450 `[0,688, 0,800]`** | **0,5560** | 0,6614 `[0,602, 0,722]` | 0,6902 | 0,7260 | 0,6863 |

**Uji Selisih ROC-AUC Berpasangan (*Bootstrap* 5.000 pada `generated_342`):**
- `v1_comb` vs `klue_pe` (*Benar*): **`+0,1829`**, 95% CI `[+0,1042, +0,2591]`, **`p_boot = 0,0000`** (*Non-Salah*: `+0,1134`, `p_boot = 0,0044`).
- `v2e_comb` vs `klue_pe` (*Benar*): **`+0,1744`**, 95% CI `[+0,0928, +0,2501]`, **`p_boot = 0,0000`** (*Non-Salah*: `+0,1066`, `p_boot = 0,0100`).
- **`v2e_comb` vs `v1_comb` (*Benar*):** **`-0,0085`**, 95% CI `[-0,0563, +0,0416]`, **`p_boot = 0,7420`** (*Non-Salah*: `-0,0068`, `p_boot = 0,7772`).
- `v2r_comb` vs `v1_comb` (*Benar*): `-0,0226` (`p_boot = 0,3572`); `v2e_comb` vs `v2r_comb`: `+0,0141` (`p_boot = 0,2948`).

**Jawaban Tegas atas Pertanyaan "`Manhwa-NLI v2` gagal memberikan dampak?":**
- **Benar bahwa `v2` gagal mengungguli `v1` di luar sampel pada 26 chapter uji.** Di data uji nyata (`n = 342`), `v2_ensemble` hanya menyamai `v1` (`ROC-AUC 0,745 vs 0,753`, `p = 0,74`; di *downstream* `0,6264` vs `0,6274` pada `+fb2`), walau sempat unggul sedikit di `PR-AUC` (`0,5560` vs `0,5484`) dan pada `beam0_204` sebelum *reranking* (`v2e_unit = 0,7654`).
- Namun **pelatihan NLI in-domain itu sendiri (`v1` maupun `v2`) tetap terbukti berdampak besar**, melompati model NLI umum `KLUE-NLI zero-shot` sebesar **`+0,18` ROC-AUC (`p < 0,0001`)**. Karena `Manhwa-NLI v1` (`110M`) lebih ringan, sedikit lebih kuat pada kandidat lolos `PenyaringFinal` (`0,7308` vs `0,6902`), dan tidak memerlukan `KLUE-RoBERTa-Large (337M)`, **`Manhwa-NLI v1` tetap menjadi pilihan paling efisien.**

---

## 4. Analisis Galat & Contoh Kalimat Nyata

Dari keseluruhan **`342` kalimat generatif unik** yang dinilai (`107` *Benar*, `94` *Sebagian salah*, `141` *Salah*):
- Distribusi jenis galat di `342` kalimat: **`Tokoh tertukar`: 133 (`38,9%`)**, **`Kejadian dikarang`: 43 (`12,6%`)**, **`Hubungan/alasan salah`: 29 (`8,5%`)**, **`Format rusak`: 17 (`5,0%`)**, **`Nama tidak dikenal`: 13 (`3,8%`)**.
- Pada **`t5_ens_final_rerank (n=173)`**: `70 Benar (40,5%)`, `39 Sebagian salah (22,5%)`, `64 Salah (37,0%)`, dengan `Tokoh tertukar` **`49 (28,3%)`** yang lalu turun ke **`19,8%`** sesudah disaring `+ v1(0,97)+fb2` / `+ v2_ens(0,80)+fb2` (sementara batas `Non-Salah` ROC-AUC `~0,66–0,70` menjelaskan mengapa ~`27%` kalimat masih keliru).

### Contoh `Benar` yang lolos *rerank* + verifikator NLI (`v2e_comb >= 0,80`)
1. **`ch030-R09`** (`v1_ch=0,975`, `v2e=0,870`): `박동은 지금은 다 깐 상태라고 말한다.`
   - *Terjemahan:* **"Park Dong mengatakan bahwa sekarang ia sudah memutus hubungan / mengabaikan sepenuhnya."** — Tepat menangkap maksud `쌩깐 상태` dari Park Dong mengenai Jeong Cheol-gyu.
2. **`ch040-R12`** (`v1_ch=0,969`, `v2e=0,814`): `조우리는 그 오빠가 사람을 걱정되게 하기 때문에 지금이 좋다고 답한다.`
   - *Terjemahan:* **"Jo Woo-ri menjawab bahwa sekarang lebih baik karena kakak laki-laki itu membuat orang khawatir."** — Akurat merangkum jawaban Jo Woo-ri.
3. **`ch050-R10`** (`v1_ch=0,975`, `v2e=0,891`): `지수원은 양진수를 가장 분노하게 만든 것이 자신이 있어야 할 자리를 빼앗은 것이라고 속으로 생각한다.`
   - *Terjemahan:* **"Ji Su-won berpikir dalam hati bahwa hal yang paling membuat Yang Jin-soo marah adalah karena ia merebut posisi yang seharusnya menjadi milik Yang Jin-soo."** — Akurat beserta atribusi monolog batinnya.

### Contoh Galat yang Masih Lolos dengan Skor NLI Tinggi (`>= 0,80` — Batas Alami Encoder NLI)
1. **`ch030-R06`** [`Sebagian salah` | `Tokoh tertukar` | `v1_ch=0,875`, `v2e=0,804`]: `임용진은 박동과 이리나에게 철규가 너무 깝치고 다니지 말라고 한다.`
   - *Terjemahan:* **"Im Yong-jin berkata kepada Park Dong dan Irina agar Cheol-gyu jangan bertingkah kelewat batas."**
   - *Masalah:* Im Yong-jin hanya berbicara kepada Park Dong; Irina tidak ada di adegan itu.
2. **`ch040-R05`** [`Salah` | `Kejadian dikarang` | `v1_ch=0,975`, `v2e=0,836`]: `성희준은 술자리 분위기를 내지 말라고 한다.`
   - *Terjemahan:* **"Seong Hee-jun berkata agar jangan membuat suasana minum-minum."**
   - *Masalah:* Ucapan asli `분위기 □□내지 말고` (*"jangan merusak suasana"*) terbalik menjadi *"jangan membuat suasana"* akibat karakter sensor `□□`.
3. **`ch040-R10`** [`Salah` | `Tokoh tertukar` | `v1_ch=0,969`, `v2e=0,871`]: `지수원은 양진수의 행동이 술기운 때문이라고 속으로 생각한다.`
   - *Terjemahan:* **"Ji Su-won berpikir dalam hati bahwa tindakan Yang Jin-soo disebabkan pengaruh alkohol."**
   - *Masalah:* Yang dianggap berada di bawah pengaruh alkohol adalah tindakan **Ji Su-won sendiri**, bukan Yang Jin-soo. Karena seluruh nama tokoh dan frasa `술기운 때문` hadir persis di dialog sumber, encoder NLI memberi skor tinggi (`0,87–0,97`).
4. **`ch050-R01`** [`Salah` | `Tokoh tertukar` | `v1_ch=0,971`, `v2e=0,882`]: `지수원은 양진수가 사과도 못 받았는데 왜 사과를 하냐고 속으로 생각한다.`
   - *Terjemahan:* **"Ji Su-won berpikir dalam hati mengapa Yang Jin-soo meminta maaf padahal belum menerima permintaan maaf."**
   - *Masalah:* Ji Su-won mempertanyakan *"mengapa **dirinya sendiri** harus minta maaf padahal belum mendapat permintaan maaf"*, bukan Yang Jin-soo.
5. **`ch050-R04`** [`Salah` | `Hubungan/alasan salah` | `v1_ch=0,975`, `v2e=0,847`]: `양진수는 거짓말한 것이 없다며 자퇴하라고 한다.`
   - *Terjemahan:* **"Yang Jin-soo mengatakan tidak ada yang ia bohongi dan menyuruh berhenti sekolah (*drop out*)."**
   - *Masalah:* Dalam dialog asli, **orang tuanya** yang menyuruhnya keluar sekolah, bukan Yang Jin-soo menyuruh orang lain *drop out*.

---

## 5. Rekomendasi Konfigurasi Non-LLM & Langkah Validasi Manusia Mini

1. **Rekomendasi utama (seimbang akurasi + cakupan + ringan):** **`t5_ens_final_rerank + v1(0,96)`**
   - Menjaga **`5,08 kalimat/chapter`** (`0/26` kosong), **`skor_fakta = 0,595`**, **`2,46 kalimat Benar/chapter`** (`48,5% Benar`, `0%` salinan dialog mentah), serta hanya memakai `Manhwa-NLI v1 (110M)` tanpa perlu memuat `KLUE-RoBERTa-Large`.
2. **Rekomendasi mode presisi tinggi:** **`t5_ens_final_rerank + v1(0,97)+fb2`**
   - Mencapai **`skor_fakta = 0,627`** (makro **`0,631`**), **`2,15 benar/ch`** (`52,8% Benar`), dan menekan `Tokoh tertukar` hingga **`19,8%`** dengan **`4,08 kalimat/chapter`** (`0/26` kosong) — melampaui `+ v2_ens(0,80)+fb2` pada jumlah kalimat benar per chapter (`2,15` vs `1,85`) sekaligus jauh lebih hemat komputasi.
3. **Validasi Manusia Mini (`40` Kalimat Terstratifikasi):**
   - Berkas buta siap-nilai untuk penilai manusia telah diekspor di [kandidat_manusia_mini.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/kandidat_manusia_mini.csv) (`40` kalimat mencakup ke-26 chapter uji; komposisi label LLM `13 Benar`, `13 Sebagian salah`, `14 Salah`), bersama berkas kunci terpisah [kandidat_manusia_mini_kunci.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/kandidat_manusia_mini_kunci.csv) untuk menghitung kesepakatan manusia–LLM setelah pengisian selesai.

---

## Daftar Berkas Artefak `uji_resmi_26ch`

- Skrip pipeline final & generator uji resmi: [pipeline_final.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/pipeline_final.py), [bangkitkan_uji_resmi.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/bangkitkan_uji_resmi.py), [bantu_nilai.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/bantu_nilai.py), [analisis_uji_resmi.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/analisis_uji_resmi.py)
- Lembar penilaian buta, kunci, & gabungan lengkap: [lembar.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/buta_resmi/lembar.csv), [kunci.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/buta_resmi/kunci.csv), [penilaian.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/buta_resmi/penilaian.csv), [kalimat_dinilai_26ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/buta_resmi/kalimat_dinilai_26ch.csv)
- Hasil analisis resmi: [audit_jangkar_buta2.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/audit_jangkar_buta2.csv), [hasil_uji_resmi_26ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/hasil_uji_resmi_26ch.csv), [uji_statistik_26ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/uji_statistik_26ch.csv), [auc_verifikator_26ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/auc_verifikator_26ch.csv), [hasil_otomatis_26ch.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/hasil_otomatis_26ch.csv)
- Audit manusia mini (`40` kalimat): [kandidat_manusia_mini.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/kandidat_manusia_mini.csv) & [kandidat_manusia_mini_kunci.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/kandidat_manusia_mini_kunci.csv)
