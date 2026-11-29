# Laporan Uji Resmi Terpasangan Opsi A (100% Non-LLM) pada 15 Chapter Baru (`rem15`)

> [!IMPORTANT]
> **Kesimpulan Utama (Jujur & Terukur):**
> 1. **Reranking gabungan Opsi A (`opsi_a_joint_rerank`) GAGAL di luar sampel (`out-of-sample`)** — bukan hanya tidak meningkatkan akurasi, tetapi justru **turun signifikan** ketika dipasangkan dengan gerbang ketat `+ rag_strict` (`0.5294` mikro / `0.5686` makro vs **`0.7400` mikro / `0.7955` makro** pada `control_v3_rerank + rag_strict`; selisih berpasangan **`-0.1917`**, `95% CI [-0.3000, -0.0924]`, `0` menang vs `8` kalah di `11` chapter non-kosong, `p_wilcoxon = 0.0078`, `p_holm = 0.0469`).
> 2. **`Manhwa-NLI v2` (`v2_roberta` & `v2e`) runtuh pada data baru (`rem15`)** untuk memisahkan kalimat `Non-Salah` dari `Salah`: `v2e_cl` mencatat **ROC-AUC `0.4993`** (setara tebak acak), jauh di bawah `Manhwa-NLI v1` (`v1_unit = 0.6910`, `v1_comb = 0.6549`, selisih `v2e_comb` vs `v1_comb = -0.1598`, `p_boot = 0.0080`).
> 3. **Yang TERBUKTI berhasil keluar sampel dari Opsi A** hanyalah komponen linguistik deterministik [`PenyaringV5`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_opsi_a_15ch/pipeline_v5.py): menolak `8/137` kalimat bermasalah (`0/8 Benar`, `7/8 Salah`, `1/8 Sebagian salah`, `skor = 0.062`) dengan **0 false positive pada kalimat `Benar`**, dan pada `control_v3_rerank` memangkas error `Nama tidak dikenal` dari `5.88%` menjadi **`0.00%`**.
> 4. **Untuk `Story RAG` sementara (jika tetap Non-LLM)**: pertahankan arsitektur `control_v3_rerank` + `PenyaringV5` (JANGAN pakai `opsi_a_joint_rerank`). `control_v3_rerank + v1(0.97)+fb2` bereplikasi sangat stabil (`0.6274` di 26ch → **`0.6250` mikro / `0.6515` makro** di 15ch), sementara penyaringan ketat pasca-generasi `+ rag_strict` pada `control_v3_rerank` mencapai **`0.7400` mikro / `0.7955` makro** (`56.0%` Benar, `8.0%` Salah, `8.0%` Tokoh tertukar), dengan kompromi `4/15` chapter kosong (`1.67 kal/ch`).

---

## 1. Protokol, Integritas Data, & Keterbukaan Metodologi

- **Set uji bersih 100% baru (`rem15`)**: `15` chapter berurutan (`ch146, ch164, ch169, ch171, ch173, ch176, ch182, ch184, ch189, ch191, ch196, ch203, ch207, ch211, ch216`), total **`84` unit adegan**. Terverifikasi `0%` tumpang tindih dengan `acuan/adegan_latih.csv`, `acuan/ringkasan_latih.csv`, `ringkasan/metrik.csv` (`setel` dan `uji`), serta `uji_resmi_26ch` (masih menyisakan `8` chapter cadangan bersih).
- **Desain buta teracak (*blind paired evaluation*)**: Dari dua varian yang dikunci sebelum penilaian (`control_v3_rerank` dan `opsi_a_joint_rerank`), dihasilkan **`137` kalimat unik** di [`buta_opsi_a/lembar.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_opsi_a_15ch/buta_opsi_a/lembar.csv) dan dikunci integritasnya melalui [`bantu_nilai_a.py`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_opsi_a_15ch/bantu_nilai_a.py) (`137/137` valid: `50 Benar`, `44 Sebagian salah`, `43 Salah`) **sebelum** membuka [`buta_opsi_a/kunci.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_opsi_a_15ch/buta_opsi_a/kunci.csv) dan [`meta_15ch_opsi_a.json`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_opsi_a_15ch/meta_15ch_opsi_a.json).
- **Transparansi penilai (penting)**:
  - Pipeline generasi, verifikasi, dan penyaringan kode bersifat **100% Non-LLM** (`t5_bc_s0` 6-beam, `t5L_bc_s0` 4-beam, `PenyaringFinal`, `PenyaringV5`, `cek_atribusi`, `Manhwa-NLI v1`, `Manhwa-NLI v2`).
  - Penilaian akurasi faktual buta pada `137` kalimat dilakukan secara ketat oleh **penilai LLM (bukan penilai manusia)** memakai rubrik identik dengan [`uji_resmi_26ch`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_resmi_26ch/CATATAN.md).
- **Skrip & artefak**:
  - Generator & penyaring: [`pipeline_v5.py`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_opsi_a_15ch/pipeline_v5.py), [`bangkitkan_opsi_a.py`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_opsi_a_15ch/bangkitkan_opsi_a.py)
  - Analisis statistik: [`analisis_opsi_a.py`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_opsi_a_15ch/analisis_opsi_a.py)
  - Data keluaran: [`kalimat_dinilai_15ch.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_opsi_a_15ch/buta_opsi_a/kalimat_dinilai_15ch.csv), [`hasil_opsi_a_15ch.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_opsi_a_15ch/hasil_opsi_a_15ch.csv), [`uji_statistik_opsi_a.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_opsi_a_15ch/uji_statistik_opsi_a.csv), [`auc_verifikator_15ch.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_opsi_a_15ch/auc_verifikator_15ch.csv), [`perbandingan_ch173.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_opsi_a_15ch/perbandingan_ch173.csv).

---

## 2. Tabel Utama 9 Konfigurasi Pre-Registered (`rem15`, n_ch = 15)

Definisi skor fakta: `Benar = 1.0`, `Sebagian salah = 0.5`, `Salah = 0.0`. `Skor Mikro` adalah rata-rata per kalimat lolos beserta 95% MoE *cluster-bootstrap* `5.000x` per chapter; `Skor Makro` adalah rata-rata antar-chapter non-kosong beserta 95% MoE distribusi Student-$t$.

| Varian | Gerbang Saring | n | Kal/ch | Ch=0 | Skor Mikro (MoE 95%) | Skor Makro (MoE $t$) | Ch15 (0=0) | Benar/ch | Benar% | Sebagian% | Salah% | Tokoh Tertukar% | Nama Korup% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `control_v3_rerank` | `semua` | 102 | 6.80 | 0 | 0.5392 (±0.0809) | 0.5406 (±0.0898) | 0.5406 | 2.47 | 36.27% | 35.29% | 28.43% | 30.39% | 5.88% |
| `control_v3_rerank` | `+ v1(0.96)` | 69 | 4.60 | 0 | 0.6014 (±0.1049) | 0.6103 (±0.1261) | 0.6103 | 1.93 | 42.03% | 36.23% | 21.74% | 27.54% | 0.00% |
| `control_v3_rerank` | `+ v1(0.97)+fb2` | 60 | 4.00 | 0 | **0.6250** (±0.1210) | **0.6515** (±0.1399) | 0.6515 | 1.80 | 45.00% | 35.00% | 20.00% | 25.00% | 0.00% |
| `control_v3_rerank` | `+ rag_strict` | 25 | 1.67 | 4 | **0.7400** (±0.1391) | **0.7955** (±0.1551) | 0.5833 | 0.93 | **56.00%** | 36.00% | **8.00%** | **8.00%** | 0.00% |
| `opsi_a_joint_rerank` | `semua` | 94 | 6.27 | 0 | 0.5213 (±0.0673) | 0.5317 (±0.0786) | 0.5317 | 2.33 | 37.23% | 29.79% | 32.98% | 27.66% | 2.13% |
| `opsi_a_joint_rerank` | `+ v1_cl(0.97)+verif+fb2` | 47 | 3.13 | 0 | 0.5426 (±0.1255) | 0.5667 (±0.1666) | 0.5667 | 1.20 | 38.30% | 31.91% | 29.79% | 25.53% | 0.00% |
| `opsi_a_joint_rerank` | `+ double_gate_fb2` | 41 | 2.73 | 0 | 0.5610 (±0.1341) | 0.5928 (±0.1718) | 0.5928 | 1.13 | 41.46% | 29.27% | 29.27% | 19.51% | 0.00% |
| `opsi_a_joint_rerank` | `+ rag_strict` | 34 | 2.27 | 2 | 0.5294 (±0.1241) | 0.5686 (±0.1884) | 0.4928 | 0.80 | 35.29% | 35.29% | 29.41% | 20.59% | 0.00% |
| `opsi_a_joint_rerank` | `+ rag_ultra` | 27 | 1.80 | 2 | 0.5185 (±0.1402) | 0.5353 (±0.2170) | 0.4639 | 0.67 | 37.04% | 29.63% | 33.33% | 25.93% | 0.00% |

Catatan penting:
- **Replikasi stabil pada `control_v3_rerank`**: Pada `uji_resmi_26ch`, `t5_ens_final_rerank + v1(0.97)+fb2` mencatat `0.6274`; pada 15 chapter baru `rem15`, versi kontrol identiknya (`control_v3_rerank + v1(0.97)+fb2`) mencatat **`0.6250` mikro / `0.6515` makro**. Margin error 95% pada `n_ch = 15` berkisar ±0.067–±0.140 (mikro) dan ±0.079–±0.217 (makro).
- **Syarat batas terlewati oleh kontrol, gagal di Opsi A**: `opsi_a_joint_rerank + rag_strict` menyisakan `34` kalimat (di atas ambang re-plan `>= 10`), namun kualitasnya anjlok jauh di bawah kontrol.

---

## 3. Uji Statistik Berpasangan (`uji_statistik_opsi_a.csv`)

Ringkasan perbandingan utama per chapter (`Wilcoxon signed-rank` + bootstrap `5.000x` + koreksi `Holm-Bonferroni`):

| Perbandingan (`A` vs `B`) | Ukuran | $n_{ch}$ | Rata `A` | Rata `B` | Selisih (CI 95%) | Menang/Kalah/Seri (`A`) | $p_{\text{Wilcoxon}}$ | $p_{\text{Holm}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `opsi_a (semua)` vs `ctrl (semua)` | `skor_fakta` | 15 | 0.5317 | 0.5406 | -0.0088 [-0.0629, +0.0469] | 3 / 6 / 6 | 0.4413 | 0.5088 |
| `opsi_a (+v1_cl+verif+fb2)` vs `ctrl (+v1(0.97)+fb2)` | `skor_fakta` | 15 | 0.5667 | 0.6515 | -0.0848 [-0.1980, +0.0414] | 3 / 9 / 3 | 0.1690 | 0.5070 |
| `opsi_a (+double_gate_fb2)` vs `ctrl (+v1(0.97)+fb2)` | `skor_fakta` | 15 | 0.5928 | 0.6515 | -0.0587 [-0.1706, +0.0617] | 4 / 8 / 3 | 0.2544 | 0.5088 |
| `opsi_a (+rag_strict)` vs `ctrl (+rag_strict)` | `skor_fakta` | 11 | 0.6038 | **0.7955** | **-0.1917** [-0.3000, -0.0924] | **0 / 8 / 3** | **0.0078** | **0.0469** |
| `opsi_a (+rag_strict)` vs `ctrl (+rag_strict)` | `salah_pct` | 11 | 0.2303 | **0.0606** | +0.1697 [+0.0636, +0.2879] | 6 / 0 / 5 *(A lebih sering salah)* | 0.0312 | 0.1875 |
| `opsi_a (+rag_ultra)` vs `ctrl (+v1(0.97)+fb2)` | `benar_per_ch` | 15 | 0.6667 | **1.8000** | **-1.1333** [-1.8000, -0.5333] | 1 / 10 / 4 | **0.0075** | **0.0448** |
| `opsi_a (+double_gate_fb2)` vs `opsi_a (semua)` | `tokoh_tertukar_pct` | 15 | 0.1800 | 0.2678 | -0.0878 [-0.1724, -0.0013] | 2 / 9 / 4 *(penurunan)* | 0.0912 | 0.4558 |

> [!WARNING]
> **Kesimpulan statistik:** Tidak ada satu pun konfigurasi `opsi_a_joint_rerank` yang menang signifikan atas `control_v3_rerank`. Sebaliknya, pada gerbang ketat `+ rag_strict`, `opsi_a_joint_rerank` **kalah telak dan signifikan secara statistik** dibanding `control_v3_rerank + rag_strict` (`0` menang, `8` kalah dari `11` chapter berpasangan, $p_{\text{Holm}} = 0.0469$).

---

## 4. Analisis Akar Masalah: Mengapa `opsi_a_joint_rerank` Gagal di Luar Sampel?

Ada **dua sebab empiris** yang terlihat gamblang di [`auc_verifikator_15ch.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_opsi_a_15ch/auc_verifikator_15ch.csv) dan inspeksi kesalahan:

### A. Runtuhnya Generalisasi `Manhwa-NLI v2` (`v2_roberta` & `v2e`) pada `rem15`

Tabel ROC-AUC & PR-AUC pada seluruh **`137` kalimat unik (`semua_137`)**:

| Verifikator | Target `Benar` (50/137): ROC-AUC [95% CI] | PR-AUC | Target `Non-Salah` (94/137): ROC-AUC [95% CI] | PR-AUC |
|---|---:|---:|---:|---:|
| `v1_comb` (v1) | **0.6369** [0.5409, 0.7268] | **0.4832** | 0.6549 [0.5439, 0.7560] | 0.7744 |
| `v1_cl` (v1 klausa) | 0.6330 [0.5377, 0.7257] | 0.4709 | 0.6259 [0.5199, 0.7297] | 0.7581 |
| `v1_unit` (v1 adegan) | 0.6215 [0.5248, 0.7123] | 0.4397 | **0.6910** [0.5892, 0.7830] | **0.8214** |
| `is_single` (1 klausa) | 0.6211 [0.5453, 0.6908] | 0.4337 | 0.4916 [0.4099, 0.5751] | 0.6825 |
| `verif_all` (cek semua klausa) | 0.5809 [0.5084, 0.6512] | 0.4077 | 0.5966 [0.5111, 0.6795] | 0.7312 |
| `joint_cl` (`0.5*v1_cl+0.5*v2e_cl`) | 0.5931 [0.4923, 0.6891] | 0.4676 | 0.5339 [0.4241, 0.6431] | 0.7197 |
| `v2e_cl` (ensemble v2 klausa) | 0.5862 [0.4873, 0.6853] | 0.4608 | **0.4993** [0.3910, 0.6095] | 0.6939 |
| `v2e_comb` (ensemble v2) | 0.5674 [0.4678, 0.6662] | 0.4477 | **0.4951** [0.3844, 0.6045] | 0.6871 |
| `v2r_cl` (v2_roberta) | 0.5385 [0.4386, 0.6377] | 0.3894 | **0.4697** [0.3595, 0.5817] | 0.6498 |
| `lolos_v5` (filter linguistik) | 0.5460 [0.5174, 0.5779] | 0.3876 | 0.5761 [0.5227, 0.6351] | 0.7206 |

- Pada tugas memisahkan `Non-Salah` vs `Salah`, `v2e_cl` (`0.4993`) **kalah signifikan** dari `v1_cl` (`diff = -0.1267`, `p_boot = 0.0220`), dan `v2e_comb` (`0.4951`) **kalah signifikan** dari `v1_comb` (`diff = -0.1598`, `p_boot = 0.0080`).
- Artinya, sinyal kuat `v2e` yang sebelumnya terlihat pada post-hoc `uji_resmi_26ch` sebagian besar merupakan *overfitting* pada 26 chapter lama.

### B. Hukum Goodhart (*Verifier Hacking*) Saat Reranking Agresif

`opsi_a_joint_rerank` mengganti kandidat `beam != 0` pada **`67/84 (79.8%)` unit** (dibanding `57/84 (67.9%)` pada kontrol) lintas 6 beam `t5_base`, 4 beam `t5_large`, dan pecahan *salvage* untuk memaksimalkan `0.50*v1_cl + 0.50*v2e_cl + ...`:
1. Pencarian agresif ini **memanen titik buta (*blind spot*) kedua model NLI**, yaitu kalimat salah dari beam bawah atau pecahan kalimat yang kebetulan memakai nama tokoh & kata kerja yang sama sehingga skor `v1_cl >= 0.97` dan `v2e_cl >= 0.85` padahal subjek/lawan bicara tertukar atau maknanya terbalik. Akibatnya:
   - Pada subset `control_v3` (`n=102`), rata-rata `v2e_cl` untuk kalimat negatif (bukan `Benar`) adalah `0.6588`, dan ROC-AUC `v1_cl` masih `0.7029` (`Benar`) / `0.6937` (`Non-Salah`).
   - Pada subset `opsi_a` (`n=94`), rata-rata `v2e_cl` untuk kalimat negatif melonjak menjadi **`0.7567`** (bahkan `0.7756` pada `Salah`!), sehingga ROC-AUC `v1_cl` jatuh ke `0.5741` dan `v2e_cl` (`Non-Salah`) jatuh ke **`0.4818`**.
2. Karena `v1_cl` dan `v2e_cl` sudah dipakai "menawar" di dalam reranking, memakainya lagi sebagai saringan ketat `+ rag_strict` tidak lagi menyaring error — error ikut lolos massal (`22` dari `34` kalimat `opsi_a + rag_strict` bernilai `< 1.0`). Contoh spesifik yang **hanya dipilih `opsi_a` dan lolos `rag_strict`** (tidak dipilih `control_v3`):
   - `[ch211-A06] Salah (Tokoh tertukar, v1cl=0.974, v2ecl=0.884)`: `"한성옥은 설효림이 2학년 층에 올라온 것이 거짓말이라고 속으로 생각한다."` *(Terjemahan: Han Seong-ok berpikir dalam hati bahwa kedatangan Seol Hyo-rim ke lantai kelas 2 adalah kebohongan — padahal Seol Hyo-rim tidak ada di adegan itu; Han Seong-ok mencemaskan kebohongan dirinya sendiri.)*
   - `[ch196-A01] Salah (Tokoh tertukar, v1cl=0.974, v2ecl=0.822)`: `"안시후는 마한결에게 형에게 갈 필요가 없다고 말한다."` *(Terjemahan: Ahn Si-hu mengatakan kepada Ma Han-gyeol bahwa dia tidak perlu pergi ke kakak itu — padahal lawannya adalah temannya Je-ho, bukan Ma Han-gyeol.)*
   - `[ch189-A08] Salah (Tokoh tertukar, v1cl=0.975, v2ecl=0.869)`: `"지수원은 친구에게 상담만 할 것이 아니라 스스로 해결하라고 한다."` *(Terjemahan: Ji Su-won menyuruh temannya agar tidak hanya berkonsultasi tapi menyelesaikan sendiri — padahal monolog batin memarahi dirinya sendiri.)*
   - `[ch171-A06] Salah (Hubungan salah, v1cl=0.975, v2ecl=0.884)`: `"설효림은 속으로 화장도 다 지웠는데 왜 또 오지 않냐고 생각한다."` *(Terjemahan: Seol Hyo-rim berpikir dalam hati padahal riasan sudah dihapus kenapa tidak datang lagi — padahal aslinya "kenapa datang lagi?"; di `control_v3`, kalimat yang keluar adalah `ch171-A01` yang benar.)*
   - `[ch176-A09] Salah (Format rusak, v1cl=0.976, v2ecl=0.834)`: `"설민수는 몇 년이나 지났다고 밥 같은 소리를 한다."` *(Terjemahan: Seol Min-su sudah bertahun-tahun berlalu masih bicara omong kosong/nasi — idiom rusak.)*
   - `[ch189-A01] Salah (Format rusak, v1cl=0.975, v2ecl=0.851)`: `"마한결은 달리기 빨러 간다고 한다."` *(Terjemahan: Ma Han-gyeol berkata pergi cepat lari — salah baca ungkapan "aku larinya cepat".)*
   - Selain itu, `format_rusak_pct` pada `opsi_a (semua)` hampir dua kali lipat dibanding kontrol (`11.70%` vs `6.86%`, naik hingga `22.22%` pada `rag_ultra`).

Sebaliknya, **`control_v3_rerank` tidak mengejar `v2e_cl` maupun pecahan *salvage* secara membabi buta**. Maka ketika `+ rag_strict` diterapkan murni sebagai *post-filter* di atas `control_v3_rerank`, `25` kalimat yang lolos mencapai **`0.7400` mikro / `0.7955` makro** (`14` `Benar`, `9` `Sebagian salah`, hanya **`2` `Salah`** [`ch196-A11`, `ch211-A07`], `Tokoh tertukar = 8.0%`).

---

## 5. Komponen Opsi A yang Terbukti Valid di Luar Sampel & Temuan Eksploratori

### A. Tangkapan `PenyaringV5` (`0` False Positive pada `Benar`)

Pada seluruh `137` kalimat unik `rem15`, status `lolos_v5=False` menolak `8` kalimat: **`0/8 Benar (0.0%)`**, **`7/8 Salah (87.5%)`**, `1/8 Sebagian salah` (`skor = 0.062`). Khusus pada output `control_v3_rerank` yang sebelumnya lolos `PenyaringFinal`, `PenyaringV5` menangkap **4 error nama korup tambahan (`4/4` akurat `Salah / Nama tidak dikenal`)**:
- `[ch182-A04]` (`lev1_corrupt:설효진`): *"Ji Su-won melihat berada di kamar Seol Hyo-jin..."* (nama asli: Seol Hyo-rim)
- `[ch182-A05]` (`lev1_corrupt:설신효림`): *"...dan Seol Shin-hyo-rim berpikir dalam hati..."* (nama asli: Seol Hyo-rim)
- `[ch182-A07]` (`lev1_corrupt:설효린`): *"...dan Seol Hyo-rin berkata gaya rambut lurus lebih cocok..."* (nama asli: Seol Hyo-rim)
- `[ch203-A01]` (`lev1_corrupt:설효진`): *"Seol Hyo-jin memprotes mengapa mengingat ucapan teman itu..."* (nama asli: Seol Hyo-rim)

Ini menurunkan `Nama tidak dikenal` dari `5.88%` menjadi **`0.00%`** dan menaikkan skor kontrol tanpa saring NLI dari `0.5450` (`lolos_final`) menjadi **`0.5677`** (`lolos_v5`).

### B. Sinyal Struktural Out-of-Sample (`is_single`, `verif_all`, `v1_unit`)

Di antara kalimat `lolos_v5=True` (`n = 129`):
- **Kalimat 1 klausa (`is_single=True`, `n=91`)**: `skor = 0.582`, **`Benar = 46.2%`**, `Tokoh tertukar = 23.1%`.
- **Kalimat majemuk (`is_single=False`, `n=38`)**: `skor = 0.487`, **`Benar = 21.1%`**, **`Tokoh tertukar = 42.1%`**.
- **Atribusi seluruh klausa lolos (`verif=(True, True)`, `n=101`)**: `skor = 0.579`, `Benar = 41.6%`, vs `verif=(False, False)` (`n=23`, `skor = 0.478`, `Benar = 30.4%`).

> [!NOTE]
> **Catatan eksploratori pasca-uji (bukan hasil *pre-registered*)**: Jika di atas `control_v3_rerank` diterapkan kombinasi `lolos_v5 & is_single & v1_cl >= 0.97 & verif_any`, hasilnya pada `rem15` adalah **`n = 31` (`2.07 kal/ch`), `2/15` chapter kosong, `skor_fakta = 0.7903`, `Benar = 67.7%`, `Salah = 9.7%`, `Tokoh tertukar = 12.9%`**. Karena ditemukan setelah membuka hasil, angka ini **harus diperlakukan sebagai hipotesis** (perlu diuji ulang pada `8` chapter cadangan jika ingin diklaim resmi).

---

## 6. Perbandingan Langsung pada Chapter Pemicu Story RAG v2 (`ch173`)

Berikut perbandingan kalimat yang masuk pada `ch173` (chapter tempat *Gated Story RAG v2* tercatat terpicu `5/132` kali dalam audit [`paket_memori_nonllm.py`](file:///C:/ManhwaBubbleDataset/manhwa-pipeline/hybrid_rag/paket_memori_nonllm.py)):

1. **`control_v3_rerank | + v1(0.97)+fb2` (`2` kalimat, `2/2` Benar)**:
   - `[ch173-A04]` *(Benar, v1cl=0.976, v2ecl=0.844)*: `"설효림은 애들에게 가봐야 되는 거 아니냐고 한다."` *(Seol Hyo-rim berkata bukankah mereka harus pergi menemui teman-teman.)*
   - `[ch173-A06]` *(Benar, v1cl=0.973, v2ecl=0.852)*: `"설민수는 안 뒤질 것이라고 말한다."` *(Seol Min-su berkata dia tidak akan mati.)*
2. **`control_v3_rerank | + rag_strict` (`3` kalimat, `3/3` Benar)**: menambahkan `[ch173-A08]` *(Benar, v1cl=0.974, v2ecl=0.850)*: *"Seol Min-su khawatir tentang ayahnya yang hanya di rumah sejak SD kelas 5, dan Seol Hyo-rim meminta ayahnya membuatkan nasi goreng kimchi."*
3. **`opsi_a_joint_rerank | semua` (`5` kalimat, `4 Benar`, `1 Salah`)**:
   - Memasukkan `[ch173-A01]` *(**Salah** / Hubungan salah, `v1cl=0.968, v2ecl=0.852`)*: `"아이들이 이효리를 고르라고 한다."` *(Anak-anak menyuruh memilih Lee Hyori — pecahan kalimat konteks salah)*. Untungnya `[ch173-A01]` masih tertolak di gerbang `rag_strict` karena `verif_any=False` dan `v1_cl < 0.97`, sehingga `opsi_a + rag_strict` hanya menyisakan `1` kalimat (`[ch173-A03]` Benar: kekhawatiran Seol Min-su soal ayah sejak kelas 5 SD).

---

## 7. Rekomendasi Teknis & Arah Selanjutnya

1. **Jangan terapkan `opsi_a_joint_rerank` ataupun `Manhwa-NLI v2` dalam reranking produksi (`Story RAG`)**. Keduanya menurunkan akurasi keluar sampel dibanding kontrol yang lebih sederhana (`control_v3_rerank`).
2. **Bagian Opsi A yang layak dipromosikan secara aman (tanpa mengubah skor klaim)**:
   - Tambahkan **`PenyaringV5`** di atas alur `control_v3_rerank` (memblokir korup nama seperti `설효진/설신효림/설효린` dengan `0` *false positive*).
   - Untuk **`Story RAG` ketat**, pertahankan gerbang `lolos_v5 & verif_any & v1_cl >= 0.97` + filter sekunder (misalnya `control_v3_rerank + rag_strict` untuk presisi `0.740` mikro / `0.7955` makro, dengan *fallback* eksplisit memakai dialog mentah jika suatu chapter kosong agar tidak menyuntikkan fakta palsu ke terjemahan).
3. **Alasan masuk akal untuk lanjut ke Opsi C (perbaikan data/model pelabelan tokoh) atau jalur LLM terkurung (Opsi B)**:
   - Evaluasi `15` chapter baru ini membuktikan bahwa **batas atas (*ceiling*) NLI Non-LLM ada di sekitar ROC-AUC `0.63–0.69`**, sementara generator `T5-base / T5-large` masih menghasilkan `~25%–30%` kesalahan **Tokoh tertukar** pada dialog Korea tanpa subjek eksplisit dan kalimat majemuk (`42.1%` tokoh tertukar di kalimat 2+ klausa).
   - Tanpa perbaikan representasi pembicara–lawan bicara pada data latih (`Opsi C`), mengutak-atik bobot reranking NLI hanya memicu *Goodhart's Law* tanpa menembus batas akurasi faktual ~`0.63` (pada cakup 100% chapter) atau ~`0.74–0.79` (jika merelakan ~13%–27% chapter kosong).
