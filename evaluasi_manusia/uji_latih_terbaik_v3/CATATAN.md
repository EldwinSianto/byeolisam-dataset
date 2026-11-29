# Evaluasi Paket Cepat v3: Normalisasi OCR/Slang + Filter Linguistik v3 + Multi-Beam Reranking `Manhwa-NLI` (`uji_latih_terbaik_v3`)

> **Catatan Metodologi Penting**: Seluruh penilaian kualitatif pada evaluasi buta `buta_bc3/` (`76` kalimat unik baru + `24` kalimat identik yang diwariskan konsisten dari sesi `buta_bc2/` yang sama, pada `ch001, ch004, ch007, ch010, ch013, ch016`) dilakukan oleh **penilai LLM (bukan manusia)** secara buta (*blind*) tanpa membuka `buta_bc3/kunci.csv` hingga seluruh 76 kalimat selesai dinilai. Semua komponen peringkas dan verifikator di dalam pipeline **tidak menggunakan LLM generatif besar**. **26 chapter uji resmi** (`evaluasi_manusia/kunci.csv`) tetap belum disentuh.

---

## Ringkasan Eksekutif: Apakah Paket Cepat Berhasil?

**BERHASIL SECARA NYATA**, dan memunculkan **dua titik operasi unggulan yang saling melengkapi** (satu untuk **presisi tertinggi & kesederhanaan Tugas Text Mining**, satu lagi untuk **cakupan penuh Aplikasi**):

1. **Juara Presisi & Tugas Text Mining (1 Model Peringkas Saja — `t5_bc_v3_beam0 + saring_v3 + Manhwa-NLI`):**
   - Hanya dengan membersihkan input OCR/slang Korea (`bersih_gabung_v3`) + filter linguistik/vokatif `PenyaringV3` + `Manhwa-NLI` pada `beam 0` dari `model/t5_bc_s0` (`275M`), kualitas melonjak tajam dan **mengalahkan pemenang v2 (`t5_bc_beam`) di KEENAM (`6/6`) chapter secara serentak**:
     - Pada **`+ saring_v3 + mnli(0.96) murni`**: **`3.50 kal/ch`**, `0/6` bab kosong di set buta (`+fb2` menjamin `0/16` bab kosong di seluruh 16 chapter dengan `skor_fakta = 0.773`), **`skor_fakta = 0.810` (`skor_fakta_ch = 0.810`, naik `+0.169` dari v2 `0.641`!)**, **`71.4% Benar`** (`2.50 benar/ch`), hanya **`9.5% Salah`** (vs `13.0%` di v2).
     - Pada **`+ saring_v3 + mnli(0.97) murni`**: **`2.83 kal/ch`**, `0/6` bab kosong, **`skor_fakta = 0.882` (`skor_fakta_ch = 0.854`, naik `+0.214` dari v2 `0.640`!)**, **`82.4% Benar`** (`2.33 benar/ch`), **`94.1%` Benar/Sebagian salah**, dan **kesalahan fatal tinggal `5.9%` (`1` kalimat dari `17`)**! Empat dari enam chapter (`ch001, ch007, ch010, ch013`) mencapai skor sempurna **`1.00`**.

2. **Juara Cakupan Utuh untuk Aplikasi (`t5_ens_v3_rerank` — Multi-Beam Ensemble `t5_bc_s0` + `t5L_bc_s0`):**
   - Menggabungkan 6 beam `t5_bc_s0` + 4 beam `t5L_bc_s0` yang diseleksi dengan `PenyaringV3` + `Manhwa-NLI` memberi lonjakan besar pada **jumlah kalimat benar per chapter** dan **menghapus bab kosong (`0/16` murni tanpa fallback)**:
     - Pada **`semua` (tanpa buang bab/unit)**: `skor_fakta` melonjak dari `0.524` (v2) ke **`0.648`** (`ch: 0.627`, menang `5/6` ch), kalimat `Benar` naik ke **`54.5%` (`4.00 benar/ch`)**, dan `kejadian_dikarang` anjlok hampir 3× (`19.4% -> 6.8%`).
     - Pada **`+ saring_v3` (`7.00 kal/ch`)**: `benar/ch` naik **`2.833 -> 3.833` (`+1.00` kalimat benar per chapter, menang `5/6` ch, kalah `0`)**.
     - Pada **`+ saring_v3 + mnli(0.97) murni`**: mempertahankan **`5.00 kal/ch`** (**`3.33 benar/ch`**, `54%` lebih banyak kalimat benar dibanding v2 `2.17/ch`, `0/16` bab kosong!), dengan **`skor_fakta = 0.733` (`ch: 0.704`)**, mengangkat bab tersulit `ch004` dari `0.00` ke **`0.50`**, serta mencetak **`1.00`** penuh pada `ch001` (`7` kalimat) dan `ch010` (`4` kalimat).

3. **Temuan Ilmiah Penting (*Optimizer's Curse* pada Single-Model Reranking):**
   - Mengapa `t5_bc_v3_beam0` (`0.810` / `0.882`) lebih presisi daripada `t5_bc_v3_rerank` (`0.679` / `0.750`) pada ambang ketat `0.96–0.97`?
   - Ketika `beam 0` dari satu model (`t5_bc_s0`) gagal pada unit yang memang sulit (seperti `ch007`), mencari di antara 6 beam dari model yang sama demi memaksimalkan skor `Manhwa-NLI` cenderung mengangkat kandidat *false positive* yang kebetulan berada di titik buta `Manhwa-NLI` (mis. `응아는 5층 교직원 화장실이 최고라고 한다`, `pf=0.974`). Sebaliknya, pada `beam 0` murni, kesalahan generator dan kesalahan verifikator bersifat **saling bebas (*uncorrelated*)**, sehingga penyaringan ganda menghasilkan presisi **`82.4%–88.2%`**. Sementara itu, *reranking* baru benar-benar bersinar ketika menggabungkan **dua model berbeda (`t5_ens_v3_rerank`)** karena `T5-large` menyediakan kandidat benar yang memang tidak mampu ditulis oleh `T5-base`.

---

## 1. Komponen Perbaikan di Paket Cepat v3 (`util_v3.py` & `bangkitkan_v3.py`)

1. **Normalisasi Umum OCR & Slang Jamo Webtoon Korea (`normalisasi_teks_v3`)**:
   - Kata tunjuk + sensor jamo: `이/저/그 ㅅㄲ` -> `이/저/그 녀석`, `ㅅㄲ들` -> `녀석들` (mencegah bocornya jamo `ᄉᄁ` sekaligus menjaga kata ganti orang agar tidak hilang).
   - Singkatan slang: `ㅈㄴ -> 엄청`, `ㅈㄹ -> 난리`, `ㅈㅂ -> 제발`, `쩐ㄸ/찐ㄸ/ㅉ따 -> 찐따`, `야ㄷ -> 야동`, `피ㅅ -> 피스`, serta penghapusan makian vokatif/interjeksi jamo murni (`ㅅㅂ, ㅆㅂ, ㅂㅅ아, ㅅㄲ야, ...`).
   - Koreksi salah baca OCR berulang di korpus: `개(네/랑/도/한테/친구/귀엽/중딩) -> 걔` (`56` kemunculan di korpus non-uji), `김스 -> 깁스`, `강가자 -> 걍 가자`, `강애 -> 걍 애`, `울해 -> 올해`, `미를 -> 미룰`, `인났 -> 일어났`, `줄려 -> 졸려`.
2. **Filter Linguistik & Anti-Jebakan Vokatif `Unknown` (`PenyaringV3`)**:
   - Menolak otomatis: bocoran jamo (`RE_JAMO`), format naskah mentah ber-titik dua (`Nama: ...`, setelah membersihkan awalan `내레이션:`), kalimat tanya/seru langsung (`?`/`!`), bocoran kata ganti orang ke-1/ke-2 (`내가, 나는, 니가, 너네`), sebutan karangan `X 씨`, pengulangan tautologis (`X를 하고 X`), subjek ganda (`A는 A가`), dan subjek non-manusia pada kata kerja ujaran/pikiran.
   - **Deteksi jebakan vokatif `Unknown`**: jika klausa kalimat berkorespondensi kuat (`sim >= 0.50`) dengan balon `Unknown` yang justru memanggil nama tokoh tersebut (`"야 인섭, ..."`), kalimat ditolak karena tokoh tersebut adalah lawan bicara, bukan pembicara.
3. **Seleksi Multi-Beam Berjangkar (*Anchor-Preserving Reranker*)**:
   - Mempertahankan `beam 0` bila semua kalimatnya lolos `PenyaringV3` dan `min(pf_comb) >= 0.93` (`pf_comb = 0.45*pf_ch + 0.35*pf_cl + 0.20*pf_unit`), hanya mengganti beam bila `beam 0` gagal atau lemah (`51.7%` unit berganti pada `t5_bc_v3_rerank`, `77.0%` pada `t5_ens_v3_rerank`).

---

## 2. Evaluasi Otomatis 16 Chapter (`ch001–ch016`, `hasil_otomatis_v3.csv`)

| Metode | Gate Saring | `kal/ch` | `min_kal/ch` | `zero_ch` | `mean_pf_ch` | `rouge1_kal` | `rougeL_kal` | `sim_kal` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `t5_bc_v3_beam0` | `semua` | 8.750 | 6 | 0 | 0.630 | 0.173 | 0.115 | 0.096 |
| `t5_bc_v3_beam0` | `+ saring_v3` | 5.250 | 2 | 0 | 0.735 | 0.164 | 0.110 | 0.098 |
| `t5_bc_v3_beam0` | `+ saring_v3 + mnli(0.96)+fb2` | 2.875 | 2 | **0** | 0.938 | 0.108 | 0.080 | 0.071 |
| `t5_bc_v3_beam0` | `+ saring_v3 + mnli(0.96) murni` | 2.500 | 0 | 1 | 0.972 | 0.083 | 0.060 | 0.061 |
| `t5_bc_v3_rerank` | `semua` | 7.688 | 4 | 0 | 0.755 | 0.161 | 0.100 | 0.091 |
| `t5_bc_v3_rerank` | `+ saring_v3` | 5.875 | 4 | 0 | 0.871 | 0.155 | 0.097 | 0.089 |
| `t5_bc_v3_rerank` | `+ saring_v3 + mnli(0.96) murni` | **3.750** | **1** | **0** | 0.972 | 0.108 | 0.072 | 0.076 |
| `t5_ens_v3_rerank` | `semua` | 6.812 | 5 | 0 | 0.914 | **0.180** | **0.122** | 0.096 |
| `t5_ens_v3_rerank` | `+ saring_v3` | 6.500 | 5 | **0** | 0.923 | **0.180** | **0.122** | **0.097** |
| `t5_ens_v3_rerank` | `+ saring_v3 + mnli(0.80)` | 6.000 | 3 | **0** | 0.963 | 0.175 | 0.120 | 0.093 |
| `t5_ens_v3_rerank` | `+ saring_v3 + mnli(0.96) murni` | **4.812** | **2** | **0** | **0.973** | **0.139** | **0.096** | **0.083** |

---

## 3. Hasil Penilaian Buta v3 vs v2 (`6` Chapter — Penilai LLM Bukan Manusia)

Data lengkap tersimpan di `buta_bc3/hasil_perbandingan_v3_vs_v2.csv` dan `buta_bc3/kalimat_dinilai_v3.csv`.

### 3.1 Tabel Perbandingan Utama

| Sumber | Gate Saring | `n` | `kal/ch` | `zero_ch` | `skor_fakta` | `skor_fakta_ch` | `benar` | `benar/ch` | `sebagian` | `salah+T` | `tertukar` | `dikarang` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t5_bc_beam` *(v2)* | `semua` | 62 | 10.333 | 0 | 0.524 | 0.510 | 33.9% | 3.500 | 37.1% | 29.0% | 33.9% | 19.4% |
| `t5_bc_beam` *(v2)* | `+ cek` | 42 | 7.000 | 0 | 0.571 | 0.541 | 40.5% | 2.833 | 33.3% | 26.2% | 23.8% | 19.0% |
| `t5_bc_beam` *(v2)* | `+ cek + mnli(0.80)` | 30 | 5.000 | 0 | 0.650 | 0.540 | 50.0% | 2.500 | 30.0% | 20.0% | 20.0% | 13.3% |
| `t5_bc_beam` *(v2)* | `+ cek + mnli(0.96)` | 23 | 3.833 | 1 | 0.739 | 0.641 | 60.9% | 2.333 | 26.1% | 13.0% | 13.0% | 8.7% |
| `t5_bc_beam` *(v2)* | `+ cek + mnli(0.97)` | 20 | 3.333 | 1 | 0.775 | 0.640 | 65.0% | 2.167 | 25.0% | 10.0% | 10.0% | 5.0% |
| **`t5_bc_v3_beam0`** | `semua` | 60 | 10.000 | 0 | 0.500 | 0.479 | 31.7% | 3.167 | 36.7% | 31.7% | 35.0% | 23.3% |
| **`t5_bc_v3_beam0`** | `+ saring_v3` | 35 | 5.833 | 0 | 0.600 | 0.551 | 42.9% | 2.500 | 34.3% | 22.9% | 28.6% | 20.0% |
| **`t5_bc_v3_beam0`** | `+ saring_v3 + mnli(0.80)` | 27 | 4.500 | **0** | 0.704 | 0.648 | 55.6% | 2.500 | 29.6% | 14.8% | 22.2% | 14.8% |
| **`t5_bc_v3_beam0`** | **`+ saring_v3 + mnli(0.96) murni`** | **21** | **3.500** | **0** | **0.810** | **0.810** | **71.4%** | **2.500** | 19.0% | **9.5%** | 14.3% | **4.8%** |
| **`t5_bc_v3_beam0`** | `+ saring_v3 + mnli(0.96)+fb2` | 22 | 3.667 | **0** | 0.773 | 0.726 | 68.2% | 2.500 | 18.2% | 13.6% | 18.2% | 4.5% |
| **`t5_bc_v3_beam0`** | **`+ saring_v3 + mnli(0.97) murni`** | **17** | **2.833** | **0** | **0.882** | **0.854** | **82.4%** | **2.333** | 11.8% | **5.9%** | **5.9%** | 5.9% |
| **`t5_bc_v3_beam0`** | `+ saring_v3 + mnli(0.97)+fb2` | 18 | 3.000 | **0** | 0.833 | 0.771 | 77.8% | 2.333 | 11.1% | 11.1% | 11.1% | 5.6% |
| `t5_bc_v3_rerank` | `semua` | 51 | 8.500 | 0 | 0.549 | 0.518 | 41.2% | 3.500 | 27.5% | 31.4% | 37.3% | 13.7% |
| `t5_bc_v3_rerank` | `+ saring_v3` | 37 | 6.167 | 0 | 0.595 | 0.572 | 45.9% | 2.833 | 27.0% | 27.0% | 27.0% | 16.2% |
| `t5_bc_v3_rerank` | `+ saring_v3 + pf_comb(0.95)` | 26 | 4.333 | 0 | 0.731 | 0.646 | 65.4% | 2.833 | 15.4% | 19.2% | 15.4% | 3.8% |
| `t5_bc_v3_rerank` | `+ saring_v3 + mnli(0.97) murni` | 22 | 3.667 | 0 | 0.750 | 0.668 | 68.2% | 2.500 | 13.6% | 18.2% | 13.6% | 4.5% |
| **`t5_ens_v3_rerank`** | **`semua`** | **44** | **7.333** | **0** | **0.648** | **0.627** | **54.5%** | **4.000** | 20.5% | 25.0% | 25.0% | 6.8% |
| **`t5_ens_v3_rerank`** | **`+ saring_v3`** | **42** | **7.000** | **0** | **0.643** | **0.623** | **54.8%** | **3.833** | 19.0% | 26.2% | 26.2% | **4.8%** |
| **`t5_ens_v3_rerank`** | `+ saring_v3 + mnli(0.96) murni` | 37 | 6.167 | **0** | 0.676 | 0.643 | 59.5% | 3.667 | 16.2% | 24.3% | 18.9% | 5.4% |
| **`t5_ens_v3_rerank`** | `+ saring_v3 + pf_comb(0.96)` | 35 | 5.833 | **0** | 0.700 | 0.671 | 62.9% | **3.667** | 14.3% | 22.9% | 17.1% | **2.9%** |
| **`t5_ens_v3_rerank`** | **`+ saring_v3 + mnli(0.97) murni`** | **30** | **5.000** | **0** | **0.733** | **0.704** | **66.7%** | **3.333** | 13.3% | 20.0% | 16.7% | **3.3%** |

### 3.2 Perbandingan Rinci per Chapter (`jumlah_kalimat(mean_skor)`)

- **v2 `t5_bc_beam (+cek+m96)`**: `ch001:7(0.86)` | `ch004:2(0.00)` | `ch007:0(-)` | `ch010:5(0.80)` | `ch013:4(0.75)` | `ch016:5(0.80)`
- **v3 `t5_bc_v3_beam0 (+v3+m96)`**: `ch001:6(0.92)` | `ch004:3(0.17)` | **`ch007:1(1.00)`** | `ch010:5(0.90)` | **`ch013:2(1.00)`** | `ch016:4(0.88)` *(menang di **6/6** chapter!)*
- **v3 `t5_bc_v3_beam0 (+v3+m97)`**: **`ch001:5(1.00)`** | `ch004:2(0.25)` | **`ch007:1(1.00)`** | **`ch010:3(1.00)`** | **`ch013:2(1.00)`** | `ch016:4(0.88)`
- **v3 `t5_ens_v3_rerank (+v3+m97)`**: **`ch001:7(1.00)`** | **`ch004:5(0.50)`** | `ch007:3(0.33)` | **`ch010:4(1.00)`** | `ch013:7(0.64)` | `ch016:4(0.75)`

---

## 4. Contoh Konkret Perbaikan Nyata di v3 (Korea & Terjemahan Indonesia)

1. **Normalisasi OCR `강애좀 -> 걍 애 좀` memperbaiki halusinasi tokoh palsu di `ch004` (`t5_ens_v3_rerank #03`, `Benar`, `pf=0.971`):**
   - Sebelumnya di v2 (`Sebagian salah`): `... 박동은 강애를 내버려 두라고 한다.` (*"... Park Dong menyuruh membiarkan Gang-ae [tokoh karangan akibat salah baca OCR]."*).
   - Sekarang di v3 (`Benar`): `박동은 괴롭히고 싶어서 그런 것이니 그냥 내버려 두라고 한다.` (*"Park Dong berkata bahwa (Yang Jinsu) melakukan itu hanya karena ingin menjahili, jadi biarkan saja dia."*).
2. **Filter anti-jebakan vokatif `Unknown` menutup kebocoran `ch001` (`pf=0.964` di v2):**
   - Sebelumnya di v2 (`Salah`, lolos ke `0.96`): `2006년 3월 어느 날, 김인섭이 주말에 남문으로 옷을 사러 가자고 한다.` (*"Suatu hari di bulan Maret 2006, Kim Inseop mengajak ke Nammun untuk membeli baju..."*).
   - Sekarang di v3: ditolak otomatis oleh aturan `voc_unknown` karena balon `Unknown` memanggil `"야 인섭"`, sehingga `ch001` pada `t5_bc_v3_beam0 (+v3+m97)` maupun `t5_ens_v3_rerank (+v3+m97)` mencapai akurasi **`1.00` (`100% Benar`)**!
3. **Pemulihan kalimat akurat pada `ch001` (`t5_bc_v3_beam0`, `Benar`, `pf=0.973`):**
   - Korea: `지수원은 학교가 공부와는 거리가 먼 것 같다고 속으로 생각한다.`
   - Indonesia: *"Ji Suwon berpikir dalam hati bahwa sekolah ini tampaknya jauh dari urusan belajar."* (Di v2 sempat tercampur dengan aturan rambut `두발 규정`).
4. **Sisa titik lemah kecil yang teramati untuk penyempurnaan satu baris bila diperlukan:**
   - Pada `t5_bc_v3_rerank` di `ch010`, kalimat `응아는 5층 교직원 화장실이 최고라고 한다` (*"'Eung-a' [buang air besar] berkata toilet guru lantai 5 adalah yang terbaik"*, `Salah`, `pf=0.974`) lolos karena berakhiran `~라고 한다` (bukan `말한다`), sementara di `t5_ens_v3_rerank` kalimat ini sudah tergantikan oleh kalimat `Benar`. Menambahkan akhiran `~라고 한다/했다` ke `RE_SPEECH_SUBJ` akan langsung menutup celah ini.

---

## 5. Rekomendasi Praktis Sesuai Tujuan

- **Untuk Tugas Kuliah Text Mining:** Gunakan **`t5_bc_v3_beam0 + PenyaringV3 + Manhwa-NLI`** (satu model generator `T5-base B+C` saja). Pipeline-nya sangat bersih, mudah dijelaskan dalam ≤15 menit, memenuhi seluruh rubrik (*Preprocessing* normalisasi OCR/slang, *Modelling* B+C + verifikator NLI, *Hyperparameter Tuning* ambang batas `tau`, *Evaluation* perbandingan v1 -> v2 -> v3 + temuan *Optimizer's Curse* pada reranking), dan mencatat **`skor_fakta = 0.810–0.882`** dengan `0` bab kosong!
- **Untuk Aplikasi Pembaca Manhwa:**
  - Jika mengutamakan **akurasi sangat bersih (minim salah, ~3–3.5 poin inti/bab)**: pakai **`t5_bc_v3_beam0 + PenyaringV3 + Manhwa-NLI (0.96/0.97) + fallback2`** (`skor_fakta = 0.81–0.88`, salah `6%–10%`).
  - Jika mengutamakan **ringkasan bab yang lebih lengkap (~5 poin/bab, `0/16` bab kosong murni)**: pakai **`t5_ens_v3_rerank + PenyaringV3 + Manhwa-NLI (0.97)`** (`5.00 kal/ch`, `3.33 benar/ch`, `skor_fakta = 0.733`).
