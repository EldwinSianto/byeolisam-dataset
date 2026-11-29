# Penilaian Fakta Ulang dalam Satu Sesi Buta (`buta2`): Metode 2 (KoBART per adegan + cek) vs T5-large vs T5 base — 2026-11-24

Laporan ini merupakan hasil **Tugas berikutnya nomor 1** pada `SERAH_TERIMA.md`: penilaian fakta ulang secara buta untuk menentukan pemenang antara **Metode 2** (`kobart_unit` + cek atribusi v2), **T5-large** (`t5L_teks_806_s0`), dan **T5 base** (`t5_806_s0`) di **26 chapter set uji** (`evaluasi_manusia/kunci.csv`).

> [!IMPORTANT]
> Penilai pada sesi ini adalah **penilai LLM (bukan manusia)** (Gemini dalam satu sesi tunggal). Seluruh kalimat dinilai secara buta sebelum `kunci.csv` dibuka, berdasarkan dialog dan label pembicara utuh di `data/dialog.csv`.

## 1. Desain Eksperimen dan Jaminan Kebutaan

- **Sumber kalimat** (26 chapter uji: `ch020, ch030, ch040, ch050, ch058, ch063, ch068, ch073, ch076, ch080, ch084, ch087, ch092, ch102, ch112, ch122, ch130, ch135, ch139, ch143, ch150, ch160, ch170, ch185, ch195, ch210`):
  - `ringkasan/kobart_unit/`: 183 kalimat (semua kondisi tanpa saring), menyisakan **119 kalimat** setelah cek atribusi v2 (`cek_atribusi.Penyaring`, yaitu **Metode 2**).
  - `ringkasan/t5L_teks_806_s0/`: 221 kalimat (159 lolos cek).
  - `ringkasan/t5_806_s0/`: 237 kalimat (158 lolos cek).
  - Total baris mentah = 641 kalimat; terdapat **1 kalimat kembar lintas metode** (`ch195-B03` yang muncul di `t5L_teks_806_s0` dan `t5_806_s0`), sehingga lembar acak berisi **640 kalimat unik**.
- **Pengacakan & pemisahan kunci**: Skrip `buat_buta2.py` mengacak seluruh kalimat per chapter (`random.Random(20261124)`), memberi ID `chNNN-Bxx` ke `buta2/lembar.csv`, dan menyimpan pemetaan ke `buta2/kunci.csv`.
- **Protokol penilaian**:
  - Penilaian dilakukan berurutan dari `ch020` hingga `ch210` dalam satu sesi memakai `alat/lihat_buta.py` dan `alat/catat_buta.py` (`BUTA_DIR=evaluasi_manusia/uji_model_besar/buta2`).
  - Bobot skor fakta: **Benar (`B`) = 1,0**, **Sebagian salah (`S`) = 0,5**, **Salah (`X`) = 0,0**, **Tak bermakna (`T`) = 0,0**.
  - Kategori jenis kesalahan / sifat kalimat: `Tokoh tertukar`, `Salinan dialog`, `Hubungan/alasan salah`, `Kejadian dikarang`, `Nama tidak dikenal`, `Format rusak`, `Lainnya` (kosong untuk kalimat `Benar` yang bukan salinan dialog).
  - Kelengkapan `640/640` diverifikasi lebih dahulu sebelum `buta2/kunci.csv` dibuka oleh `analisis_buta2.py`.
- **Keterbatasan kebutaan gaya**: Meskipun label metode dihilangkan dan ID diacak, perbedaan gaya permukaan tetap dapat terasa (KoBART cenderung berakhiran bentuk lampau `-했다` dan sering menyalin kalimat dialog hampir mentah; T5 cenderung berakhiran kini `-한다/-묻는다`). Meski demikian, penilaian tetap diterapkan dengan standar yang seragam langsung terhadap isi dialog `data/dialog.csv`.

---

## 2. Hasil Utama (Satu Sesi Buta yang Sama)

Skrip: `analisis_buta2.py` -> keluaran di `hasil_buta.csv`, `kalimat_dinilai.csv`, dan `uji_statistik.csv`.

| Kondisi | Metode | Kalimat (`n`) | Kalimat / ch | Skor fakta (mikro) | Skor fakta (rata-rata ch) | Benar / ch | Benar non-salinan / ch | Benar % | Sebagian salah % | Salah + Tak bermakna % | Tokoh tertukar % | Salinan dialog % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **semua** | KoBART per adegan | 183 | 7,04 | **0,404** | **0,400** | **1,885** | 0,731 | 26,8% | 27,3% | 45,9% | 43,7% | 19,7% |
| **semua** | T5-large (`t5L_teks_806_s0`) | 221 | 8,50 | 0,371 | 0,367 | 1,615 | **1,615** | 19,0% | 36,2% | 44,8% | 51,6% | 0,0% |
| **semua** | T5 base (`t5_806_s0`) | 237 | 9,12 | 0,354 | 0,355 | 1,577 | 1,577 | 17,3% | 36,3% | 46,4% | 55,3% | 0,0% |
| **+ cek** | **Metode 2** (KoBART + cek) | 119 | 4,58 | **0,529** | **0,518** | **1,615** | 0,692 | 35,3% | 35,3% | **29,4%** | **31,9%** | 24,4% |
| **+ cek** | T5-large + cek | 159 | 6,12 | 0,406 | 0,392 | 1,269 | 1,269 | 20,8% | 39,6% | 39,6% | 47,2% | 0,0% |
| **+ cek** | T5 base + cek | 158 | 6,08 | 0,424 | 0,426 | 1,423 | **1,423** | 23,4% | 38,0% | 38,6% | 41,1% | 0,0% |

Catatan penting mengenai metrik:
1. **Skor fakta (kualitas per kalimat)**: **Metode 2 (KoBART per adegan + cek) paling tinggi**, mencapai **0,529** (mikro) / **0,518** (makro per chapter), jauh di atas T5-large (`0,371` semua / `0,406` + cek) maupun T5 base (`0,354` semua / `0,424` + cek).
2. **Jumlah kalimat `Benar/ch` (kuantitas absolut)**:
   - Di antara tiga model kondisi `+ cek`, Metode 2 menghasilkan `1,615` kalimat benar/ch (42 kalimat dari 119), masih tertinggi dibanding T5 base + cek (`1,423`) dan T5-large + cek (`1,269`).
   - Namun jika Metode 2 (`4,58` kal/ch, `1,615` benar/ch) dibandingkan melawan **T5 tanpa cek** (`8,50`–`9,12` kal/ch), jumlah `Benar/ch` mereka **praktis imbang** (`1,615` vs `1,615` untuk T5-large dan `1,577` untuk T5 base), karena penyaring cek memangkas panjang ringkasan KoBART (~35% kalimat dibuang).
3. **Kalimat `Benar` non-salinan (`Benar` dan bukan `Salinan dialog`)**:
   - Namun di sisi lain, sekitar **61,2% dari kalimat benar KoBART `semua` (30 dari 49)** dan **57,1% pada Metode 2 `+ cek` (24 dari 42)** adalah salinan/kutipan dialog nyaris mentah (total `Salinan dialog`: 36 di `semua` dan 29 di `+ cek`).
   - Akibatnya, jumlah kalimat benar yang betul-betul berbentuk parafrasa ringkasan (`Benar` non-salinan) pada **Metode 2 hanya `0,692`/ch** (18 kalimat di 26 chapter), sedangkan **T5-large (semua) mencapai `1,615`/ch** (42 kalimat) dan **T5 base (semua) `1,577`/ch** (41 kalimat) — **lebih dari dua kali lipat** dan signifikan secara statistik.

---

## 3. Uji Statistik Berpasangan per Chapter (`n = 26` chapter)

Uji Wilcoxon signed-rank dua sisi berpasangan per chapter, interval kepercayaan bootstrap 95% (5.000 ulangan), dan koreksi Holm-Bonferroni (`p_holm` untuk keluarga 3 perbandingan dalam tiap kelompok & metrik). Seluruh 26 chapter memiliki minimal 2 kalimat yang lolos pada `+ cek` (`n = 26` lengkap untuk semua uji).

### A. Dalam kondisi `+ cek` (membandingkan ketiga sistem tersaring)

| Perbandingan (`A - B`) | Ukuran | Rata A | Rata B | Selisih | 95% Bootstrap CI | Menang / Kalah / Seri | Wilcoxon `p` | `p_holm` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Metode 2 (KoBART + cek) vs T5-large + cek** | `skor_fakta` | 0,518 | 0,392 | **+0,127** | +0,030 s.d. +0,227 | 19 / 5 / 2 | **0,016** | **0,047** |
| Metode 2 (KoBART + cek) vs T5 base + cek | `skor_fakta` | 0,518 | 0,426 | +0,092 | -0,006 s.d. +0,196 | 13 / 10 / 3 | 0,107 | 0,214 |
| T5-large + cek vs T5 base + cek | `skor_fakta` | 0,392 | 0,426 | -0,035 | -0,116 s.d. +0,042 | 10 / 13 / 3 | 0,584 | 0,584 |
| Metode 2 (KoBART + cek) vs T5-large + cek | `benar_per_ch` | 1,615 | 1,269 | +0,346 | -0,115 s.d. +0,808 | 10 / 5 / 11 | 0,171 | 0,514 |
| Metode 2 (KoBART + cek) vs T5 base + cek | `benar_per_ch` | 1,615 | 1,423 | +0,192 | -0,462 s.d. +0,885 | 10 / 11 / 5 | 0,734 | 1.000 |
| **Metode 2 (KoBART + cek) vs T5-large + cek** | `benar_non_salinan/ch` | 0,692 | 1,269 | **-0,577** | -0,923 s.d. -0,231 | 3 / 13 / 10 | **0,007** | **0,021** |
| **Metode 2 (KoBART + cek) vs T5 base + cek** | `benar_non_salinan/ch` | 0,692 | 1,423 | **-0,731** | -1,308 s.d. -0,192 | 4 / 13 / 9 | **0,018** | **0,035** |

### B. Perbandingan silang utama: Metode 2 (`KoBART + cek`) vs T5 utuh (`semua`)

Karena cek atribusi tidak efektif untuk T5 (temuan `SERAH_TERIMA.md`), perbandingan sistem produksi paling adil adalah **Metode 2 (KoBART + cek)** melawan **T5 tanpa cek (`semua`)**:

| Perbandingan (`Metode 2 - T5 semua`) | Ukuran | Rata Metode 2 | Rata T5 | Selisih | 95% Bootstrap CI | Menang / Kalah / Seri | Wilcoxon `p` | `p_holm` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Metode 2 vs T5-large (semua)** | `skor_fakta` | **0,518** | 0,367 | **+0,152** | +0,050 s.d. +0,250 | 19 / 6 / 1 | **0,0063** | **0,011** |
| **Metode 2 vs T5 base (semua)** | `skor_fakta` | **0,518** | 0,355 | **+0,164** | +0,056 s.d. +0,266 | 20 / 5 / 1 | **0,0056** | **0,011** |
| Metode 2 vs T5-large (semua) | `benar_per_ch` | 1,615 | 1,615 | 0,000 | -0,577 s.d. +0,577 | 9 / 10 / 7 | 0,951 | 1,000 |
| Metode 2 vs T5 base (semua) | `benar_per_ch` | 1,615 | 1,577 | +0,038 | -0,615 s.d. +0,731 | 9 / 11 / 6 | 0,893 | 1,000 |
| **Metode 2 vs T5-large (semua)** | `benar_non_salinan/ch` | 0,692 | **1,615** | **-0,923** | -1,346 s.d. -0,500 | 2 / 16 / 8 | **0,0010** | **0,002** |
| **Metode 2 vs T5 base (semua)** | `benar_non_salinan/ch` | 0,692 | **1,577** | **-0,885** | -1,463 s.d. -0,346 | 4 / 14 / 8 | **0,0079** | **0,008** |

### C. Dalam kondisi `semua` (tanpa cek)

- **KoBART (semua) vs T5-large (semua)**: selisih `skor_fakta` `+0,033` (95% CI `-0,047` s.d. `+0,114`, menang 11/13/2, Wilcoxon `p = 0,530`); `benar_per_ch` `+0,269` (`p = 0,493`); `benar_non_salinan/ch` `-0,885` (`p = 0,0015`, `p_holm = 0,0044`).
- **KoBART (semua) vs T5 base (semua)**: selisih `skor_fakta` `+0,046` (95% CI `-0,037` s.d. `+0,135`, menang 16/9/1, `p = 0,270`); `benar_per_ch` `+0,308` (`p = 0,731`); `benar_non_salinan/ch` `-0,846` (`p = 0,010`, `p_holm = 0,020`).
- **T5-large vs T5 base (`semua`)**: selisih `skor_fakta` hanya `+0,012` (95% CI `-0,065` s.d. `+0,084`, menang 14/11/1, `p = 0,657`); `benar_per_ch` `+0,038` (`p = 0,790`). **Keduanya setara secara fakta.**

---

## 4. Efektivitas Cek Atribusi (`cek_atribusi.Penyaring`) dalam Satu Sesi yang Sama

| Metode | Terverifikasi (`n` / skor / benar / salah) | Diberi peringatan (`n` / skor / benar / salah) | Tak bisa dicek (`n` / skor / benar / salah) |
|---|---|---|---|
| **KoBART per adegan** | `n=95` / **0,537** / 36,8% / 29,5% | `n=57` / **0,158** / 8,8% / 77,2% | `n=31` / **0,452** / 29,0% / 38,7% |
| **T5-large** | `n=141` / **0,401** / 19,9% / 39,7% | `n=62` / **0,282** / 14,5% / 58,1% | `n=18` / **0,444** / 27,8% / 38,9% |
| **T5 base** | `n=137` / **0,412** / 23,4% / 40,9% | `n=79` / **0,215** / 5,1% / 62,0% | `n=21` / **0,500** / 23,8% / 23,8% |

Temuan di sesi buta tunggal ini memperhalus temuan sebelumnya:
- Pada **KoBART**, cek atribusi memisahkan kalimat dengan sangat tajam (`0,537` vs `0,158`, selisih `+0,379`; kalimat yang diberi peringatan 77,2% memang salah). Karena itu penyaring menaikkan skor fakta KoBART secara dramatis dari `0,404` -> `0,529` (+0,125).
- Pada **T5-large** dan **T5 base**, cek atribusi ternyata masih membuang kalimat yang jelas salah (`0,401` vs `0,282` pada T5-large; `0,412` vs `0,215` pada T5 base), tetapi pemisahannya jauh lebih lemah daripada KoBART (kalimat berlabel `terverifikasi` di T5 masih ~40% salah total dan hanya ~20–23% benar, sehingga skor akhirnya hanya naik tipis ke `0,406`–`0,424`). Alasannya tetap sama: kalimat T5 yang lolos cek nama masih sering salah di **hubungan antar-klausa/kejadian** (`Hubungan/alasan salah`: 33 kalimat di T5-large `+ cek`, 37 di T5 base `+ cek`) maupun **tokoh tertukar di klausa tanpa pola subjek baku** (75 dan 65 kalimat).

---

## 5. Jenis Kesalahan & Contoh Kalimat (beserta Terjemahan Indonesia)

Distribusi jenis pada seluruh kalimat (`semua` -> `+ cek`):
- **KoBART per adegan** (`183` -> `119`): `Tokoh tertukar` 80 -> 38 (31,9%); `Salinan dialog` 36 -> 29 (24,4%); `Hubungan/alasan salah` 23 -> 19; `Format rusak` 20 -> 10; `Nama tidak dikenal` 4 -> 4; `Kejadian dikarang` 0; `Lainnya` 1; `Benar non-salinan` 19 -> 18.
- **T5-large** (`221` -> `159`): `Tokoh tertukar` 114 -> 75 (47,2%); `Hubungan/alasan salah` 44 -> 33; `Lainnya` 10 -> 10; `Kejadian dikarang` 6 -> 5; `Nama tidak dikenal` 5 -> 3; `Format rusak` 0; `Salinan dialog` 0; `Benar non-salinan` 42 -> 33.
- **T5 base** (`237` -> `158`): `Tokoh tertukar` 131 -> 65 (41,1%); `Hubungan/alasan salah` 44 -> 37; `Kejadian dikarang` 11 -> 10; `Lainnya` 7 -> 7; `Nama tidak dikenal` 2 -> 1; `Format rusak` 1 -> 1; `Salinan dialog` 0; `Benar non-salinan` 41 -> 37.

### Contoh konkret dari sesi `buta2`

1. **KoBART per adegan — `Benar` tetapi `Salinan dialog`** (`ch020-B25`, lolos cek):
   - Korea: `김인섭은 니 아가리에서 나는 술 냄새는 어떻게 설명할래?`
   - Terjemahan: *"Kim Inseop berkata bagaimana kamu menjelaskan bau alkohol yang keluar dari mulutmu?"*
   - Catatan: Mengutip langsung baris dialog Kim Inseop di p66 dengan menambahkan nama subjek di depan.
2. **KoBART per adegan — `Benar` non-salinan** (`ch040-B12`, lolos cek):
   - Korea: `성희준은 니들은 왜 부탁하지도 않은 자리를 만들어서 일을 키우냐며 니가 틀린 말을 했단 건 아니라고 했다.`
   - Terjemahan: *"Sung Huijun berkata kenapa kalian membuat pertemuan yang tidak diminta lalu memperbesar masalah, dan ia berkata bukan berarti kamu bicara salah."*
   - Catatan: Sesuai p43 & p50.
3. **KoBART per adegan — `Sebagian salah` (`Format rusak`)** (`ch020-B11`, lolos cek):
   - Korea: `오인호에게 카난한을 외쳤다.`
   - Terjemahan: *"Meneriakkan 'kananhan' kepada Oh Inho."*
   - Catatan: Subjek hilang dan maknanya terbalik; di p2–3 Oh Inho sendiri yang menyanyikan lirik lagu itu (typo `카난한`).
4. **T5-large — `Benar` (parafrasa rapi, tetapi ditolak cek)** (`ch020-B15`, `lolos=False`):
   - Korea: `양진수가 지수원에게 설효림을 좋아한다고 말하고, 조우리가 왜 전화를 숨겼는지 묻자 성희준은 친구라고 답한다.`
   - Terjemahan: *"Yang Jinsu mengatakan kepada Ji Suwon bahwa ia menyukai Seol Hyorim, dan ketika Jo Uri bertanya kenapa menyembunyikan telepon, Sung Huijun menjawab mereka hanya teman."*
   - Catatan: Merangkum dua kejadian di p0–13 dengan tepat.
5. **T5-large — `Salah` (`Tokoh tertukar`)** (`ch020-B27`, `lolos=False`):
   - Korea: `박동은 설효림에게 고백하겠다고 하고, 양진수는 화를 내며 도망친다.`
   - Terjemahan: *"Park Dong berkata akan menyatakan cinta kepada Seol Hyorim, dan Yang Jinsu marah lalu melarikan diri."*
   - Catatan: Di p35, Yang Jinsu-lah yang ingin menyatakan cinta dan Park Dong menyangkal; tidak ada kejadian Jinsu marah lalu kabur.
6. **T5 base — `Benar`** (`ch030-B20`, lolos cek):
   - Korea: `지수원은 박동이 친구라 하지 않았느냐고 묻고, 박동은 지금은 다 깐 상태라고 답한다.`
   - Terjemahan: *"Ji Suwon bertanya bukankah Park Dong dulu bilang mereka berteman, dan Park Dong menjawab sekarang mereka sudah memutus kontak sepenuhnya."*
   - Catatan: Sesuai p9–10 tentang Jung Cheolgyu.
7. **T5 base — `Salah` (`Tokoh tertukar`)** (`ch020-B07`, `lolos=False`):
   - Korea: `성희준은 약속이 있어서 먼저 가겠다고 한다.`
   - Terjemahan: *"Sung Huijun berkata ada janji jadi ia akan pulang duluan."*
   - Catatan: Di p39, yang pergi lebih dulu karena ingat janji adalah Ji Suwon, bukan Sung Huijun.

---

## 6. Konsistensi Retrospektif Antar Penilai / Sesi LLM

Setelah kunci dibuka, hasil sesi buta tunggal ini dibandingkan dengan penilaian LLM sebelumnya (Claude di sesi lama `../uji_unit/` untuk `kobart_unit`, dan Claude di sesi `../buta/` untuk T5 serta 39 kalimat jangkar):

| Metode (sampel sama) | `n` | Skor sesi sebelumnya (Claude) | Skor sesi ini (`buta2`) | Kategori sama (%) | Cohen's kappa |
|---|---:|---:|---:|---:|---:|
| KoBART semua (`uji_unit` lama) | 183 | 0,615 | **0,404** (-0,211) | 55,2% | 0,374 |
| Metode 2 / KoBART + cek (`uji_unit` lama) | 119 | 0,748 | **0,529** (-0,219) | 55,5% | 0,323 |
| 39 jangkar KoBART (`lama -> Claude buta -> buta2`) | 39 | 0,667 -> 0,436 | **0,397** (-0,039 vs buta1) | 71,8% (vs buta1) | — |
| T5-large (`buta` Claude) | 221 | 0,455 | **0,371** (-0,084) | 66,1% | 0,480 |
| T5 base (`buta` Claude) | 237 | 0,409 | **0,354** (-0,055) | 73,8% | 0,589 |

Dua pengamatan penting:
1. **Penilai sesi `buta2` lebih ketat secara seragam terhadap semua metode** dibanding kedua sesi Claude sebelumnya. Hal ini terutama menurunkan angka KoBART dari sesi lama (`0,748` -> `0,529`, selisih `-0,219`, sangat dekat dengan pergeseran jangkar yang sebelumnya terjadi dari sesi lama ke `buta` yakni `0,667 -> 0,436`, selisih `-0,231`).
2. **Peringkat relatif dari estimasi pergeseran jangkar di `../CATATAN.md` terbukti akurat**: sebelumnya diperkirakan bahwa jika semua kalimat KoBART dinilai di sesi penilai ketat yang sama, skor KoBART + cek berada di kisaran `~0,51–0,53` dan KoBART tanpa cek `~0,38–0,40`. Di penilaian utuh satu sesi ini hasilnya persis **0,529** (atau **0,518** rata-rata per chapter) dengan cek dan **0,404** tanpa cek!

---

## 7. Kesimpulan Jujur: Mana yang Paling Benar Isinya?

1. **Untuk kebenaran fakta per kalimat (kualitas/presisi ringkasan), pemenangnya adalah `Metode 2` (`KoBART per adegan + cek`)**:
   - Di dalam satu sesi buta yang sama, **Metode 2 mencapai skor fakta `0,529` (rata-rata antar chapter `0,518`)**, mengungguli **T5-large (`0,371` semua; `0,406` + cek)** dan **T5 base (`0,354` semua; `0,424` + cek)**.
   - Keunggulan skor fakta Metode 2 melawan T5 tanpa cek **signifikan secara statistik** pada uji Wilcoxon berpasangan 26 chapter: **+0,152** vs T5-large (`95% CI: +0,050 s.d. +0,250`, menang 19 dari 26 chapter, `p = 0,0063`, `p_holm = 0,011`) dan **+0,164** vs T5 base (`95% CI: +0,056 s.d. +0,266`, menang 20 dari 26 chapter, `p = 0,0056`, `p_holm = 0,011`). Melawan T5 + cek, Metode 2 signifikan di atas T5-large + cek (`+0,127`, `p = 0,016`, `p_holm = 0,047`) dan unggul tidak signifikan atas T5 base + cek (`+0,092`, `p = 0,107`).
   - Angka lama `0,748` ("3 dari 4 benar") terbukti memang bias antar sesi penilai lama; di bawah penilai sesi ini skor Metode 2 adalah **`0,529`** (35,3% Benar penuh, 35,3% Sebagian salah, 29,4% Salah).

2. **Tanpa cek atribusi (`semua`), ketiga model sama lemahnya**:
   - KoBART tanpa cek (`0,404`), T5-large (`0,371`), dan T5 base (`0,354`) tidak berbeda signifikan satu sama lain (`p >= 0,27`), dengan tingkat kesalahan total 44,8%–46,4% dan `Tokoh tertukar` 43,7%–55,3%.

3. **Trade-off penting yang wajib dilaporkan jujur (kuantitas vs salinan dialog)**:
   - Keunggulan kualitas Metode 2 dibayar dengan dua kompromi nyata: (a) ringkasan menjadi lebih pendek (`4,58` kalimat/ch vs `8,50` pada T5-large dan `9,12` pada T5 base), sehingga **jumlah kalimat `Benar/ch` absolut menjadi imbang** (`1,615` vs `1,615` dan `1,577`, `p >= 0,89`); dan (b) lebih dari separuh kalimat benar Metode 2 adalah **`Salinan dialog` nyaris mentah** (`24,4%` dari total kalimat lolos cek, atau `24/42` = 57,1% dari kalimat benar).
   - Jika yang dihitung khusus kalimat **benar yang benar-benar merangkum/parafrasa (`Benar` bukan `Salinan dialog`)**, maka **T5-large (`1,615`/ch) dan T5 base (`1,577`/ch) mengungguli Metode 2 (`0,692`/ch)** secara signifikan (`p = 0,001`–`0,008`).

4. **T5-large vs T5 base**: Tidak ada perbedaan bermakna di antara keduanya (`0,371` vs `0,354`, `p = 0,657`; `+ cek`: `0,392` vs `0,426`, `p = 0,584`). T5-large tidak memberikan perbaikan kebenaran fakta yang nyata dibanding T5 base pada data latih 806 unit.
