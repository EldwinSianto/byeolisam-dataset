# Uji Pembersihan & Penggabungan Input (Opsi B, *Zero-Training*) pada Set Setel `ch001`–`ch016` — 2026-11-24

Eksperimen ini menguji apakah **Opsi B** (membuang balon *noise* non-leksikal + menggabungkan balon berurutan dari pembicara & tipe yang sama) **tanpa melatih ulang model sama sekali** langsung memperbaiki keluaran ringkasan KoBART dan T5. Seluruh pengujian dijalankan di **16 chapter set setel (`ch001`–`ch016`)** tanpa menyentuh `adegan.py`, `model/`, maupun 26 chapter uji.

---

## 1. Perlakuan yang Diuji (`uji_b.py`)

Batas unit adegan (`adegan.unit_chapter`) dibuat **100% identik** antar kondisi; yang diubah hanya pemformatan teks di dalam unit:
1. **`asli`**: keluaran persis `adegan.teks_unit(u)` (1 balon = 1 baris).
2. **`bersih_gabung`**:
   - Membuang balon yang murni tanda baca/elipsis/tawa jamo (`ㅋㅋㅋ`, `..….`, `!?`, dll.), sambil **mempertahankan kata pendek bermakna** (`응?`, `야.`, `안돼..`, dll.).
   - Menggabungkan balon berurutan dengan `(pembicara, tipe)` yang sama **kecuali `Unknown`** (agar dialog antar-figuran tidak tercampur menjadi satu pembicara).
3. **`bersih_ketat`**: sama seperti `bersih_gabung`, ditambah membuang balon suara/tawa suku kata murni (`으악`, `크흠`, `하암`, dll.) serta menghapus rentetan `[ㅋㅎㅠㅜ]{2,}` dan tanda baca berulang di dalam teks balon.

### Dampak pada Ukuran Input (`ch001`–`ch016`, `statistik_input.csv`)

| Kondisi | Balon awal | Baris akhir | Baris / ch | Token KoBART | Token / ch | Dibuang | Digabung | Penurunan baris | Penurunan token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `asli` | 2.030 | 2.030 | 126,88 | 25.739 | 1.608,69 | 0 | 0 | 0,0% | 0,0% |
| `bersih_gabung` | 2.030 | 1.248 | 78,00 | 21.633 | 1.352,06 | 37 | 745 | **-38,52%** | **-15,95%** |
| `bersih_ketat` | 2.030 | 1.235 | 77,19 | 20.665 | 1.291,56 | 53 | 742 | **-39,16%** | **-19,71%** |

---

## 2. Contoh Perubahan Input (`ch001` unit 2)

- **Sebelum (`asli`)** — 1 tokoh terpecah menjadi banyak baris pendek:
  ```text
  지수원(속마음): 울해 신설된 학교,
  지수원(속마음): 상지 고등학교.
  지수원(속마음): 집이랑 가까워서 지원하게 된 이 학교는
  지수원(속마음): 아무리 봐도 공부와는
  ...
  지수원: 와닥-!!
  지수원: ㅋㅋㅋ
  양진수: 반삭샷!!
  지수원: !!?
  지수원: 아...뭐야 진짜...
  양진수: 어 ㅅㅂ 너무 세게 때렸네 ㅋㅋㅋㅋ
  양진수: ㅋㅋㅋ 미안 수원
  ```
  *(Terjemahan: Batin Ji Suwon terpotong 4 baris tentang SMA Sangji; kemudian balon suara/tawa `"ㅋㅋㅋ"` dan `"!!?"` berdiri sendiri, dan permintaan maaf Yang Jinsu terpecah 2 baris.)*

- **Sesudah (`bersih_gabung`)** — rapi menjadi giliran utuh, balon `"ㅋㅋㅋ"` & `"!!?"` terbuang:
  ```text
  지수원(속마음): 울해 신설된 학교, 상지 고등학교. 집이랑 가까워서 지원하게 된 이 학교는 아무리 봐도 공부와는
  ...
  지수원: 와닥-!!
  양진수: 반삭샷!!
  지수원: 아...뭐야 진짜...
  양진수: 어 ㅅㅂ 너무 세게 때렸네 ㅋㅋㅋㅋ ㅋㅋㅋ 미안 수원
  ```
  *(Terjemahan: Monolog batin Suwon menyatu menjadi satu kalimat panjang yang utuh, balon tawa/tanda baca kosong hilang, dan ucapan Jinsu menyatu menjadi satu giliran bicara.)*

---

## 3. Hasil Metrik Otomatis di 16 Chapter Set Setel (`hasil_otomatis.csv`)

*Catatan: `lolos_dr_yg_dicek` hanya mengukur kecocokan nama pelaku via `cek_atribusi`, BUKAN kebenaran fakta (lihat bagian 4).*

| Model | Mode | Saring | Kal/ch | Terverifikasi/ch | Lolos cek | Ditolak rusak/ch | Proxy salinan | ROUGE-L kal | `sim_kal` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| KoBART | `asli` | `semua` | 7,94 | 4,31 | **0,737** | 0,75 | 21,8% | 0,111 | 0,070 |
| KoBART | `bersih_gabung` | `semua` | 8,56 | 3,75 | 0,677 | 0,94 | 23,9% | **0,123** | **0,077** |
| KoBART | `bersih_ketat` | `semua` | 8,06 | 3,06 | 0,613 | 1,00 | 21,9% | 0,111 | 0,071 |
| KoBART | `asli` | `+ cek` | 5,88 | 4,31 | 0,737 | — | 27,6% | 0,106 | 0,076 |
| KoBART | `bersih_gabung` | `+ cek` | 6,06 | 3,75 | 0,677 | — | 34,2% | **0,110** | **0,080** |
| KoBART | `bersih_ketat` | `+ cek` | 5,38 | 3,06 | 0,613 | — | 27,6% | 0,097 | 0,074 |
| T5 base | `asli` | `semua` | 9,44 | 4,94 | 0,620 | 0,25 | 0,0% | 0,131 | 0,100 |
| T5 base | `bersih_gabung` | `semua` | 8,94 | **5,25** | **0,683** | 0,25 | 0,6% | **0,140** | 0,104 |
| T5 base | `bersih_ketat` | `semua` | 8,94 | 4,94 | 0,635 | 0,25 | 1,1% | 0,132 | **0,107** |
| T5-large | `asli` | `semua` | 8,88 | 5,50 | 0,655 | 0,00 | 0,0% | **0,139** | **0,104** |
| T5-large | `bersih_gabung` | `semua` | 8,63 | **5,69** | **0,702** | 0,00 | 0,7% | 0,129 | 0,090 |
| T5-large | `bersih_ketat` | `semua` | 8,38 | 5,00 | 0,667 | 0,00 | 0,8% | **0,139** | 0,098 |

Pada uji Wilcoxon berpasangan (`n = 16`), **tidak ada satu pun selisih otomatis yang signifikan secara statistik** (`p >= 0,074` untuk seluruh pasangan `bersih_gabung`/`bersih_ketat` vs `asli`; `bersih_ketat` pada KoBART justru hampir merosot signifikan pada `terverifikasi/ch`: `-1,250`, `p = 0,051`). Karena lebih aman dan lebih baik dari `bersih_ketat`, varian **`bersih_gabung`** dipilih untuk diuji fakta secara buta.

---

## 4. Mini Penilaian Fakta Buta (`buta_b/`, 6 Chapter Set Setel)

Untuk mengukur kebenaran isi sebenarnya, dilakukan penilaian fakta buta pada `ch001, ch004, ch007, ch010, ch013, ch016` (`217` kalimat unik dari `230` baris mentah gabungan `kobart_asli`, `kobart_bersih_gabung`, `t5_large_asli`, `t5_large_bersih_gabung`).

> [!IMPORTANT]
> Penilai adalah **penilai LLM (bukan manusia)** dalam satu sesi buta tunggal; kunci `buta_b/kunci.csv` dibuka oleh `analisis_b.py` setelah seluruh `217` kalimat selesai dinilai.

| Model | Mode | Saring | `n` | Kal/ch | Skor fakta (mikro / makro ch) | Benar / ch | Benar non-salinan / ch | Salah + Tak bermakna | Tokoh tertukar | Salinan dialog | Format rusak |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **KoBART** | `asli` | `semua` | 60 | 10,00 | **0,458** / **0,438** | **3,667** | 1,500 | 45,0% | **20,0%** | 35,0% | 21,7% |
| **KoBART** | `bersih_gabung` | `semua` | 53 | 8,83 | 0,425 / 0,394 | 3,167 | **1,667** | 50,9% | 32,1% | **24,5%** | **13,2%** |
| **KoBART** | `asli` | `+ cek` | 48 | 8,00 | **0,573** / **0,535** | **3,667** | 1,500 | 31,2% | **16,7%** | 43,8% | 10,4% |
| **KoBART** | `bersih_gabung` | `+ cek` | 40 | 6,67 | 0,562 / **0,535** | 3,167 | **1,667** | 35,0% | 20,0% | **32,5%** | **7,5%** |
| **T5-large** | `asli` | `semua` | 60 | 10,00 | **0,375** / **0,377** | **2,500** | **2,500** | 50,0% | 48,3% | 0,0% | 0,0% |
| **T5-large** | `bersih_gabung` | `semua` | 57 | 9,50 | 0,351 / 0,341 | 2,000 | 2,000 | 50,9% | 47,4% | 0,0% | 0,0% |
| **T5-large** | `asli` | `+ cek` | 40 | 6,67 | **0,450** / **0,435** | **2,167** | **2,167** | 42,5% | **35,0%** | 0,0% | 0,0% |
| **T5-large** | `bersih_gabung` | `+ cek` | 40 | 6,67 | 0,388 / 0,354 | 1,500 | 1,500 | 45,0% | 37,5% | 0,0% | 0,0% |

---

## 5. Contoh Nyata Sebelum vs Sesudah B (Korea + Terjemahan Indonesia)

### A. Contoh saat `bersih_gabung` memperbaiki KoBART (`ch016`)
- **`asli`** (`Sebagian salah`, `Format rusak`):
  - Korea: `지수원은 니가 위험해 보여서 나도 모르게 했다.`
  - Terjemahan: *"Ji Suwon berkata karena kamu kelihatan berbahaya, aku melakukannya tanpa sadar."* (Kalimat terpotong dan rancu tanpa kata kerja inti "menolong/ikut campur".)
- **`bersih_gabung`** (`Benar` non-salinan):
  - Korea: `설효림이 김스를 언제 풀지 묻자 지수원은 두 달 정도 걸린다고 답했다.`
  - Terjemahan: *"Ketika Seol Hyorim bertanya kapan gipsnya dibuka, Ji Suwon menjawab butuh waktu sekitar dua bulan."* (Merangkum dua giliran bicara secara utuh dan benar.)

### B. Contoh saat `bersih_gabung` tetap salah atribusi atau merugikan T5-large
- **KoBART `ch001` (`asli` vs `bersih_gabung`, sama-sama `Salah` pada bagian balon `누군가`)**:
  - `asli` (`Nama tidak dikenal`): `김 씨는 야 인섭이 주말에 남문으로 옷 사러 갈건데 같이 갈래?` (*"Tuan Kim berkata hei Inseop mau pergi beli baju ke Nammun akhir pekan, mau ikut?"* — padahal yang bicara adalah `누군가`/Unknown).
  - `bersih_gabung` (`Tokoh tertukar`): `지수원은 야 인섭이 주말에 남문으로 옷 사러 갈건데 같이 갈래?` (*"Ji Suwon berkata..."* — menempelkan nama Ji Suwon ke ucapan Unknown).
- **T5-large `ch001` (`asli` vs `bersih_gabung`, regresi karena *train-test mismatch*)**:
  - `asli` (`Benar`): `지수원은 답장이 오지 않는 이유를 궁금해한다.` (*"Ji Suwon penasaran kenapa balasan tidak kunjung datang."*)
  - `bersih_gabung` (`Sebagian salah`): `지수원은 답장이 오지 않는다.` (*"Ji Suwon tidak mendapat balasan."* — kalimat terlalu pendek/kabur, kehilangan konteks membatin dan menunggu balasan).
  - `bersih_gabung` di unit berikutnya (`Salah`, `Kejadian dikarang`): `지수원이 박동에게 담배를 건네고 박동은 화를 낸다.` (*"Ji Suwon menyodorkan rokok ke Park Dong dan Park Dong marah."* — di dialog p23–24, Yang Jinsu yang mengajak Park Dong merokok).

---

## 6. Kesimpulan Jujur & Implikasi

1. **Pada KoBART (tanpa fine-tune)**:
   - `bersih_gabung` **berhasil memperbaiki bentuk keluaran**: memangkas baris input `-38,5%`, menurunkan `Format rusak` dari **21,7% → 13,2%** (`10,4% → 7,5%` setelah cek), dan mengurangi ketergantungan pada salinan dialog mentah (**35,0% → 24,5%**) sambil sedikit menaikkan `Benar non-salinan/ch` (`1,500 → 1,667`).
   - Namun **skor fakta tidak ikut naik**: `Tokoh tertukar` justru naik dari `20,0% → 32,1%` di kondisi `semua`, dan di `+ cek` skor fakta tetap **sama (`0,535` vs `0,535` makro ch; `0,573` vs `0,562` mikro)**.
2. **Pada T5-large yang sudah di-fine-tune (`t5L_teks_806_s0`)**:
   - Menerapkan Opsi B **hanya saat inferensi** tanpa melatih ulang justru **menurunkan kebenaran fakta** (`+ cek`: `0,450 → 0,388`, `Benar/ch`: `2,167 → 1,500`). Penyebabnya jelas: model dilatih di format input `asli` (belum digabung dan masih penuh tanda baca mentah), sehingga pembersihan mendadak menimbulkan *train-test mismatch*.
   - Selain itu, eksperimen ini sekali lagi mengonfirmasi bahwa kenaikan indikator `cek_atribusi` (`0,655 → 0,702` untuk T5-large) **menipu**: di penilaian fakta buta nilainya justru turun.
3. **Artinya untuk gabungan B + C**:
   - **B saja (tanpa training ulang) tidak cukup untuk memecahkan masalah salah tokoh**, dan berbahaya jika diterapkan ke model yang terlatih di data kotor.
   - Pembersihan `bersih_gabung` **baru tepat dipakai sejak tahap pelatihan (digabung dengan Opsi C)**: data latih manhwa harus dibersihkan lebih dulu dengan `bersih_gabung` agar format gilirannya cocok dengan *DialogSum-KO* / *AI-Hub*, lalu dilatih ulang dengan *entity swapping* + regularisasi.
