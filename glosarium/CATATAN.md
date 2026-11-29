# Glosarium Karakter & Peta Sikap Terarah Otomatis (`glosarium_karakter.py`)

Modul ini memperluas fitur profil tokoh awal ([profil_karakter.py](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/profil_karakter.py)) menjadi **glosarium karakter & analisis sikap terarah (`Tokoh A -> Tokoh B`)** berbahasa Indonesia yang dijalankan **100% tanpa LLM generatif besar**.

---

## 1. Metodologi Text Mining (Non-LLM)

1. **Resolusi Target Terarah (`A -> B`) pada `ucapan`, `tulisan`, dan `pikiran`:**
   - Dari `27.563` baris [data/dialog.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/data/dialog.csv), nama penuh, nama depan tak ambigu, dan julukan karakter (`설효 -> 설효림`, `얼빵이 -> 지수원`, `오노 -> 오인호`, `빡미 -> 박미진`, `진우 -> 최진우`, dll.) didaftarkan sebagai token `NNP` di `Kiwi`.
   - Target `B` ditentukan oleh penyebutan nama/panggilan eksplisit yang unik di dalam balon, atau jika tidak disebut, dari pembicara tokoh bernama pada panel berdekatan (`|panel_j - panel_i| <= 1`).
2. **Ekstraksi Profil, Panggilan Khas (*Vocative*), & Rekomendasi Register Bahasa:**
   - Menghitung gaya bicara relatif masing-masing pembicara (*baseline* sopan, ragu `...`, tawa `ㅋ/ㅎ`, seru `!`, makian, porsi batin) dan kata khas berbasis *Fightin' Words* (Monroe dkk., 2008) dilengkapi glosa bahasa Indonesia.
   - Mengekstrak kata sapaan di posisi vokatif (`형, 오빠, 선배, 형님, 야, 너, 니, 얼빵이, 야동, ㅅㄲ, ~아/야`) dan asimetri kesopanan (`sopan A->B` vs `sopan B->A`) untuk merekomendasikan register terjemahan Indonesia (*Hormat*, *Santai Sopan*, *Santai Akrab*, *Kasar/Ketus*).
3. **Klasifikasi Sikap Multi-Sinyal + Evolusi Per Arc (Bebas *Spoiler*):**
   - Menggabungkan **(a) delta stilometrik terhadap rata-rata pembicara itu sendiri** (`delta_ragu`, `delta_maki`, `delta_tawa`), **(b) leksikon ucapan vs batin (`pikiran`) terpisah**, dan **(c) skor kontras NLI lokal** (`snunlp/KR-SBERT-V40K-klueNLI-augSTS` untuk memilih 5 balon representatif substantif + `Huffon/klue-roberta-base-nli` pada 6 hipotesis sikap, terpusat agar terbebas dari bias kejenuhan probabilitas).
   - Membagi interaksi per arc dari [arc.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/arc.csv) + `시즌 2 / Musim 2` (`ch145..ch217`) dengan metadata `sampai_chapter` sehingga aplikasi pembaca bisa menyaring glosarium tanpa membocorkan cerita ke depan (*anti-spoiler*).

---

## 2. Ringkasan Hasil Ekstraksi (`23.4` Detik)

- **36 tokoh bernama** (`>= 30` teks): tersimpan di [glosarium_tokoh.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/glosarium/glosarium_tokoh.csv).
- **204 relasi terarah (`A -> B`)** (`>= 12` teks): tersimpan di [sikap_relasi.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/glosarium/sikap_relasi.csv).
  - Distribusi sikap: `Teman Biasa / Netral` (49), `Akrab & Suka Bercanda` (40), `Ketus / Bermusuhan` (26), `Tertekan / Kesal Diam-diam` (16), `Sungkan / Waspada` (15), `Ketus tapi Peduli (Tsundere / Campur)` (11), `Peduli / Mendukung` (10), `Hormat tapi Sungkan / Terintimidasi` (10), `Suka Menggoda / Menekan Kasar` (8), `Menyukai / Hangat` (8), `Gugup / Mengagumi (Suka)` (7), `Sopan & Peduli` (3), `Hormat / Formal` (1).
- **266 entri dinamika per arc** (**66 pasangan** terdeteksi mengalami perubahan sikap antar-arc): tersimpan di [evolusi_sikap.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/glosarium/evolusi_sikap.csv).
- **Struktur siap pakai aplikasi** ([glosarium_aplikasi.json](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/glosarium/glosarium_aplikasi.json)) + **36 kartu Markdown** di folder `glosarium/kartu/` dengan indeks [README.md](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/glosarium/README.md).

---

## 3. Contoh Nyata Hasil & Keterbatasan Jujur (Korea + Terjemahan Indonesia)

### 3.1 Pasangan Kunci yang Berhasil Ditangkap Tepat
- **Ji Suwon -> Seol Hyorim (`1.029` teks: `804` ucap / `225` batin):** **`Gugup / Mengagumi (Suka)`** (`ragu=40%`, `maki=0%`, kata khas batin `예쁘다` [cantik] `12×`).
- **Seol Hyorim -> Ji Suwon (`902` teks):** keseluruhan **`Teman Biasa / Netral`** dengan panggilan khas `얼빵이 [si bengong/polos] (33×)`, namun di [evolusi_sikap.csv](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/glosarium/evolusi_sikap.csv) terlihat jelas evolusi alurnya:
  - *Arc 1 (`ch001..ch016`)*: **`Ketus / Bermusuhan`** — contoh `[ch006, ucapan]`: `깝치는 애들보다 그 수원인가 뭔가가 더 싫어.` (*"Dibanding anak-anak yang banyak tingkah itu, aku lebih membenci si Suwon atau siapa itu."*)
  - *Arc 2 (`ch017..ch055`)* & *Arc 4 (`ch075..ch088`)*: berubah menjadi **`Akrab & Suka Bercanda`** — contoh `[ch035, ucapan]`: `얼빵이, 일로 와봐!` (*"Si bengong, coba sini deh!"*)
  - *Musim 2 (`ch145..ch217`)*: **`Teman Biasa / Netral`** — contoh `[ch148, ucapan]`: `그냥 와, 사줄게.` (*"Datang saja, nanti aku traktir."*)
- **Yang Jinsu -> Seol Hyorim (`93` teks):** **`Gugup / Mengagumi (Suka)`** (makian Yang Jinsu turun separuh ke `7.8%` dari rata-rata pribadinya `16.5%`, sementara ragu naik `+3.2%`).
- **Ji Suwon -> Yang Jinsu (`149` teks):** **`Ketus / Bermusuhan`** (`ragu=45% (+7%)`, makian `+2.1%` di atas baseline Ji Suwon yang sangat halus).
- **An Sihu -> Ji Suwon (`36` teks):** **`Hormat tapi Sungkan / Terintimidasi`** (`sopan=33.3%`, memanggil `형` [abang] `3×`, berbanding `Ji Suwon -> An Sihu` yang `sopan=4.3%`).
- **Park Dong -> Ji Suwon (`568` teks):** **`Ketus tapi Peduli (Tsundere / Campur)`** (kata kasar `17.1%` namun tetap saling menolong).

### 3.2 Keterbatasan Otomatis yang Teramati (Untuk Diperhatikan di Aplikasi & Laporan)
1. **Topik pembicaraan pihak ketiga di dalam dialog:** pada pasangan `Yang Jinsu -> Ji Suwon` (`92` teks, makian `18.1%`, tawa `19.3%`), sistem masih menggolongkannya ke `Menyukai / Hangat` karena beberapa baris batin/ucapan membahas *kesukaan Suwon terhadap Hyorim* (`좋아하...`) sehingga memicu fitur leksikon `suka_pk`.
2. **Kejenuhan `KLUE-NLI` zero-shot:** pada dialog komik pendek, `KLUE-NLI` mentah sering menghasilkan skor tinggi untuk hampir semua hipotesis secara bersamaan (karena itu di `glosarium_karakter.py` skornya harus dinormalkan per pasangan menggunakan nilai terpusat terhadap rata-rata 6 hipotesis).
3. **Target balon berturut-turut:** apabila 2–3 tokoh mengobrol dalam satu panel tanpa menyebut nama, atribusi berbasis panel berdekatan sesekali bisa menempelkan ucapan umum ke lawan bicara yang salah (catatan keterbatasan yang sama seperti di `profil_karakter.py`).
