# Dataset Dialog Manhwa *Byeolisam* (ch001–ch217)

Transkripsi teks (bahasa Korea) dari 216 chapter webtoon *별이삼샵* (ch001–ch217, tanpa ch200), dengan label **siapa yang berbicara** dan **jenis teksnya**.
Dibuat untuk proyek kuliah text mining & profil karakter.

> ⚠️ **Hak cipta.** Teks dialog adalah milik penulis/penerbit *Byeolisam*. Dataset ini hanya untuk keperluan akademik
> dan **tidak boleh dipublikasikan** (repo harus tetap *private*, jangan diunggah ulang ke tempat publik).

## Isi

| File | Isi |
|---|---|
| `data/dialog.csv` | **Dataset utama.** 27.563 teks, satu baris per teks, sudah urut baca |
| `data/tokoh.csv` | Daftar 68 pembicara: romanisasi nama, jenis, jumlah teks per tipe, rentang chapter |
| `data/dibuang.csv` | 4.824 teks yang dikeluarkan + alasannya (duplikat, kredit penerjemah/penulis, belum dilabel) |
| `panels/chNNN/panel_PPP.jpg` | Gambar webtoon (16.822 potongan, ±1600 px tinggi, urut atas → bawah) untuk mengecek teks |
| `profil_karakter.py` → `profil/` | Kartu profil otomatis per tokoh (kemunculan, gaya bicara, kata khas, lawan bicara, honorifik, ucapan vs pikiran) + `gaya_bicara.csv`, `relasi.csv`, `honorifik.csv` |
| `ringkasan.py` → `ringkasan/` | Ringkasan otomatis per chapter dan per arc (ekstraktif TextRank/MMR/embedding + abstraktif KoBART, termasuk `kobart_unit_cek`) dan metriknya (`ringkasan/metrik.csv`, `uji_statistik.csv`); `--dari_berkas` menghitung ulang metrik dari ringkasan yang ada |
| `acuan/ringkasan_acuan.csv` | Ringkasan acuan (bahasa Korea + terjemahan Indonesia) untuk 42 chapter (seluruh arc 1 + 4 chapter per arc musim 1 lainnya + 6 chapter musim 2), dan keenam arc musim 1 (arc 1 dari acuan chapter-nya; arc 2–6 dari dialog seluruh chapter arc itu), ditulis Claude dari dialog berlabel; dipakai untuk ROUGE/`sim_acuan` |
| `acuan/peristiwa_inti_arc.csv` | 7–9 peristiwa inti tiap arc 2–6 (Korea + Indonesia, rentang chapter) untuk menilai apakah ringkasan arc menangkap jalan cerita |
| `evaluasi_manusia/uji_arc2/` … `uji_arc6/`, `rekap_arc.csv` | Penilaian fakta ringkasan arc 2–6 (versi pemilih vs TextRank) dan rekapnya |
| `latih_kobart.py`, `padat.py` | Fine-tune KoBART pada acuan latih; pemadatan input dialog ≤ 1000 token |
| `penilaian_manusia.py` → `evaluasi_manusia/` | Lembar penilaian manusia (Excel) untuk kebenaran fakta ringkasan di set uji, penghitung hasilnya, dan hasil penilaian oleh LLM (Claude) |
| `acuan/cek_namuwiki.csv` | Pencocokan 43 ringkasan acuan dengan uraian tokoh di namu.wiki (sesuai / sesuai sebagian / tidak dibahas) |
| `adegan.py` | Memecah chapter menjadi unit adegan (rata-rata 5,4 per chapter, ≤ ±700 token) untuk ringkasan per adegan |
| `cek_atribusi.py` | Penyaring kalimat abstraktif: buang potongan rusak dan kalimat yang pelakunya tertukar (dipakai `kobart_unit_cek`) |
| `latih_adegan.py`, `acuan/adegan_latih.csv` | Percobaan fine-tune KoBART per adegan: 806 unit acuan dari 151 chapter (163 unit di 31 chapter + 305 unit di 57 chapter, `acuan/rencana_adegan_300.txt`, + 338 unit di 63 chapter, `acuan/rencana_adegan_338.txt`; dipakai juga oleh `latih_t5.py`; ditulis Claude, dengan nomor balon bukti; tidak beririsan dengan 26 chapter uji dan ch001–016) |
| `penting.py` → `acuan/*penting*.csv` | Label "penting" dari acuan: tiap anak kalimat acuan diselaraskan ke unit adegan dan ke balon buktinya (77 chapter latih saja) |
| `pemilih.py` | Pemilih balon penting (KR-SBERT + regresi logistik, validasi silang per chapter; model di `model/pemilih/`, tidak di-commit): dipakai untuk memilih kalimat ringkasan arc `kobart_unit_cek` (di arc 2–6 tidak lebih baik dari TextRank), tidak untuk membuang balon |
| `arc.csv` | Batas arc musim 1 (dari namu.wiki 별이삼샵/회차) |
| `analisis.ipynb` | Notebook awal: kemunculan tokoh, bicara vs. berpikir, gaya bicara, kata khas, siapa bicara dengan siapa, pencarian teks, `lihat()` untuk menampilkan gambar |

## Mulai

```bash
python -m venv .venv
```
```bash
.venv\Scripts\activate
```
```bash
pip install -r requirements.txt
```
```bash
jupyter lab analisis.ipynb
```

Atau buka `data/dialog.csv` langsung di Excel / Google Sheets (encoding UTF-8).

**Mengecek teks ke gambarnya:** di notebook, `lihat("ch006_panel_037_02")` menampilkan panelnya dengan kotak merah pada
teks itu dan label pembicara untuk teks lain di panel yang sama. Tanpa notebook: buka file di kolom `gambar`, lalu cari
kotak di koordinat kolom `kotak`.

## Ringkasan otomatis

```bash
python ringkasan.py --ch ch001-ch016
```

Tanpa LLM generatif besar; model yang dipakai transformer kecil dari Hugging Face (diunduh otomatis saat pertama jalan):

- **Ekstraktif** (memilih kalimat asli): `textrank`, `mmr`, `mmr_kw` (TF-IDF morfem Kiwi + kata kunci khas chapter),
  `emb` (kemiripan dari `jhgan/ko-sroberta-multitask`). Baseline: `awal`, `acak`.
- **Abstraktif**: `kobart` = `EbanLee/kobart-summary-v3` (KoBART ~124M), bertingkat: dialog chapter ditulis
  `Nama: teks` per baris, dipotong per ±400 token, tiap potongan jadi satu kalimat; ringkasan arc = ringkasan dari
  ringkasan chapter. Dipilih dari 4 kandidat yang dicoba pada ch001: `gogamza/kobart-summarization` dan
  `digit82/kobart-summarization` (berita) mengarang nama/tempat, `alaggung/bart-r3f` (dialog chat) terlalu umum
  ("남자친구가 여자친구에게…"); EbanLee paling sesuai bila nama pembicara ikut di input.
- **Metrik tanpa acuan**: `js` (Jensen-Shannon sebaran morfem), `cakupan` (TF-IDF), `cak_emb` (embedding evaluasi
  `snunlp/KR-SBERT-V40K-klueNLI-augSTS`, sengaja beda dari model pemilih), `ulang`, `nama_asing`. Metrik ini berbasis
  kemiripan kata, jadi menguntungkan metode ekstraktif; ringkasan abstraktif perlu dinilai manusia juga.
- **Metrik dengan acuan** (bila chapter/arc ada di `acuan/ringkasan_acuan.csv`): `rouge1/2/L` (morfem isi Kiwi) dan
  `sim_acuan` (F1 kemiripan embedding per kalimat). Acuan dibuat dengan bantuan LLM (Claude), bukan oleh penulis
  komik; tidak dipakai untuk melatih atau menyetel model.
- **Set setel vs set uji**: arc 1 (ch001–ch016) dipakai saat mengembangkan metode (`set=setel` di `metrik.csv`);
  kesimpulan diambil dari 26 chapter acuan lainnya (`set=uji`).
- **Uji statistik**: `ringkasan/uji_statistik.csv` = Wilcoxon signed-rank berpasangan per chapter untuk tiap pasangan
  metode di set uji, p dikoreksi Holm (`nyata` = p_holm < 0,05). Hitung ulang saja: `python ringkasan.py --statistik`.
- **Metrik terkalibrasi** (`rouge1_kal`, `rougeL_kal`, `sim_kal`): skor terhadap acuan chapter itu dikurangi rata-rata
  skor terhadap acuan semua chapter lain. Diperlukan karena acuan vs acuan chapter lain saja sudah mendapat
  `sim_acuan` ≈ 0,5: embedding lebih banyak menangkap gaya (narasi vs dialog) daripada isi. Setelah dikalibrasi,
  keunggulan KoBART dasar menyusut: masih berbeda nyata dari mmr/mmr_kw pada `sim_kal` tetapi tipis (p_holm ≈ 0,04),
  dan tidak berbeda nyata dari textrank maupun pada `rouge1_kal`; sebagian besar keunggulan mentahnya dari gaya bahasa.
- **Ablasi** (`ringkasan/ablasi_setel.csv`, hanya set setel): input KoBART dipotong per adegan (`kobart_adegan`),
  penanda pikiran `Nama(속마음):` (`kobart_tag`), dan ekstraktif per potongan adegan (`mmr_adegan`). Tidak ada yang
  konsisten lebih baik dari versi dasar (ROUGE naik sedikit, kemiripan makna turun; `mmr_adegan` lebih buruk), jadi
  hasil utama tetap memakai `kobart` dan `mmr_kw`. Batas atas ekstraktif ("oracle" yang melihat acuan, 6 balon):
  `rouge1_kal` ≈ 0,31 dan `sim_kal` ≈ 0,16 di set uji — jauh di atas semua metode.
- **Fine-tune KoBART** (`latih_kobart.py` → `model/kobart_ft/`, tidak di-commit karena ~500 MB): 61 ringkasan acuan
  latih (`acuan/ringkasan_latih.csv`, ditulis Claude, chapter di luar set uji dan tidak bertetangga dengannya),
  validasi arc 1, epoch terbaik 4 dari 12. Input = `padat.py` (dialog satu chapter dipadatkan TextRank ≤ 1000 token).
  Metode `kobart_ft` vs `kobart_padat` (model dasar pada input yang sama) di `ringkasan.py`. Set uji: `rouge1_kal`
  0,176 dan `sim_kal` 0,135, berbeda nyata dari semua metode ekstraktif dan dari `kobart_padat`, tetapi tidak dari
  `kobart` dasar setelah kalibrasi. Karena acuan latih dan acuan evaluasi sama-sama ditulis Claude, skor ini bisa ikut
  naik karena gaya yang mirip. Penilaian fakta (di bawah) menunjukkan justru `kobart_ft` paling sering salah fakta.
- **Penilaian manusia** (`penilaian_manusia.py`): `python penilaian_manusia.py buat` membuat
  `evaluasi_manusia/lembar_penilaian.xlsx` untuk 26 chapter set uji. Ringkasan A/B = `kobart_ft` dan `kobart`
  (urutan diacak seimbang per chapter, kunci di `evaluasi_manusia/kunci.csv`), tiap kalimat dinilai Benar / Sebagian
  salah / Salah / Tak bermakna / Tidak yakin; C = `mmr_kw` (kutipan). Ketiganya dinilai cakupan, keterbacaan (1–5), dan
  peringkat. Terjemahan Indonesia (`evaluasi_manusia/terjemahan_id.csv`) ditulis Claude secara harfiah tanpa
  membetulkan kesalahan model. Setelah diisi: `python penilaian_manusia.py hitung` (skor fakta per metode, Wilcoxon +
  Holm; dua lembar dari dua penilai → Cohen's kappa).
- **Penilaian oleh LLM** (bukan manusia): Claude menilai lembar yang sama dari balon asli `data/dialog.csv` tanpa membuka
  kunci (`evaluasi_manusia/penilaian_llm_claude.csv`, catatan alasan + nomor panel per kalimat; diisi ke salinan
  `lembar_llm_claude.xlsx` dengan `python penilaian_manusia.py isi --dari … --ke …`; hasil di
  `evaluasi_manusia/hasil_*_lembar_llm_claude.csv`). Hasilnya berbalik dari metrik otomatis: skor fakta `kobart_ft`
  0,24 vs `kobart` 0,56 (kalimat benar seluruhnya 5% vs 29%, salah 57,5% vs 16%; p_holm ≈ 0,0005); peringkat 1 paling
  sering `mmr_kw` (17/26), `kobart` 9, `kobart_ft` 0; kesalahan dominan kedua model abstraktif = tokoh tertukar.
  Fine-tune pada acuan Claude meniru gaya acuan tetapi memperbanyak kalimat yang dikarang. Batasan: satu penilai, penilai
  sama dengan penulis acuan, dan gaya kalimat bisa membocorkan model (blinding sebagian).
- **Pengecekan acuan dengan namu.wiki** (`acuan/cek_namuwiki.csv`): 43 acuan dicocokkan dengan bagian 작중 행적
  halaman tokoh namu.wiki (sumber independen buatan manusia, CC BY-NC-SA 2.0 KR). 39 sesuai, 2 sesuai setelah
  dibetulkan (ch040: ucapan cabul dimulai Jung Cheolgyu lalu ditimpali Jinsu, acuan semula hanya menyebut Jinsu;
  ch130: Won Suji satu klub seni, bukan teman sekelas), 2 tidak dibahas; tidak ada yang bertentangan. namu.wiki tidak
  merinci tiap chapter, jadi ini memeriksa alur besar, bukan setiap kalimat. Setelah kedua acuan dibetulkan
  (backup acuan lama di `acuan/backup_ringkasan_acuan_sebelum_ch040_ch130_*.csv`), metrik dihitung ulang dengan
  `python ringkasan.py --ch ch001-ch217 --metode awal,acak,textrank,mmr,mmr_kw,emb,kobart,kobart_padat,kobart_ft --dari_berkas`
  (membaca ringkasan yang ada, tanpa meringkas ulang); rata-rata set uji bergeser ≤ 0,002 dan kesimpulan tidak berubah.
- **Ringkasan per adegan + cek atribusi (metode terbaik saat ini)**: `kobart_unit` = KoBART dasar meringkas tiap unit
  adegan (`adegan.py`); `kobart_unit_cek` = itu + `cek_atribusi.py` (sekarang v2, butir 9; butir 2–8 di bawah memakai v1). Cek atribusi: subjek pertama tiap anak kalimat
  ("A는 …", "A: …") dibandingkan dengan pembicara balon yang isinya paling mirip (KR-SBERT, ambang 0,5); beda → ditolak.
  Urutan percobaan (semua dinilai fakta oleh LLM, lihat `evaluasi_manusia/`):
  1. *Fine-tune per adegan* (`latih_adegan.py`, 138 unit latih, epoch terbaik 3), penilaian buta 8 chapter arc 1
     (`pilot_adegan/`): skor fakta `kobart_ft` 0,19, `kobart_adegan_ft` 0,36, KoBART dasar per adegan 0,64, `kobart`
     0,69 → fine-tune pada acuan sedikit merusak fakta; jangan dipakai.
  2. *Cek atribusi*: aturan disetel di 8 chapter arc 1 (ganjil), dibekukan (`pilot_adegan/cek_atribusi_beku.py`), lalu
     divalidasi buta di 8 chapter lain (`pilot_adegan_validasi/`): kalimat benar yang ikut ditolak 2/60, kalimat tokoh
     tertukar yang tertangkap 50/92. Aturan "tolak tokoh yang tidak ada di adegan" hanya menangkap 1/69 kalimat salah.
  3. *Set uji, 26 chapter* (`uji_unit/`, kalimat `kobart_unit` dinilai tanpa melihat keputusan penyaring): skor fakta
     `kobart_unit_cek` 0,73 (57% benar, 10% salah) vs `kobart_unit` 0,62 vs `kobart` 0,55 vs `kobart_ft` 0,24;
     `kobart_unit_cek` > `kobart` di 19/26 chapter (Wilcoxon p = 0,007). Kalimat benar per chapter: 2,7 (`kobart` 1,2).
     Kalimat benar yang ikut ditolak 9/80 (6 oleh saring "rusak" pada salinan dialog sangat pendek, 3 oleh atribusi).
     Metrik otomatis kembali terbalik: `sim_kal` `kobart_unit_cek` 0,081 < `kobart` 0,105 < `kobart_ft` 0,135
     (angka butir ini untuk v1; dengan v2 lihat butir 9).
  4. *Ringkasan arc* `kobart_unit_cek` (`ringkasan/kobart_unit_cek/arc_*.md`): bukan lagi KoBART yang meringkas ulang
     ringkasan chapter (hasilnya butir panjang yang kacau), melainkan ekstraktif: satu kalimat yang lolos cek per
     chapter, urut cerita. Versi pertama memilih menurut sentralitas TextRank di arc dikurangi penalti mutu (kalimat
     tersambung tanpa spasi, nama berulang, salinan dialog, terlalu pendek/panjang): arc 1 skor fakta ≈ 0,63, `rouge1`
     0,217, `sim_acuan` 0,517; tidak satu pun dari 6 peristiwa inti tertangkap utuh (3 sebagian; penolakan Hyorim,
     Suwon menjadi terkenal, dan cedera di Latte World hilang), 10 dari 16 kalimat membahas detail di luar acuan.
     **Versi terpasang** memakai skor pemilih balon (butir 5) sebagai pengganti TextRank: skor kalimat = rata-rata
     berbobot peluang pemilih pada 3 balon yang paling mirip isinya (chapter latih pemilih memakai prediksi out-of-fold,
     chapter lain model final). Arc 1: skor fakta 0,80 (dari 0,63; 15 kalimat dinilai), `rouge1` 0,306 (dari 0,217),
     `sim_acuan` 0,536, peristiwa inti tetap 0 dari 6 utuh. Pemilih lebih memilih kalimat dari narasi/pikiran ("Suwon pendek dan pemalu") yang jarang salah pelaku,
     tetapi kalimat tentang peristiwa intinya memang hampir tidak ada di kandidat. Versi ini dipilih dari 5 varian yang
     dicoba di arc 1 yang sama, jadi angkanya terlalu optimis; di arc 2–6, yang tidak dipakai memilih, keunggulannya hilang (butir 8).
  5. *Pemilih isi* (`penting.py`, `pemilih.py`): penyelarasan acuan → adegan cocok 80% dengan penyelarasan lewat
     ringkasan per adegan (presisi 92%), balon bukti peringkat 1 tepat 18/19 pada sampel yang dibaca. Label tingkat
     adegan kurang berguna (69% adegan "penting", hampir hanya mengikuti ukuran adegan), jadi pemilih bekerja per balon.
     Batas atas (KoBART hanya diberi balon bukti dari acuan, 77 chapter latih): poin acuan tertangkap 23% → 32%, kalimat
     relevan 23% → 43%. Pemilih terlatih (validasi silang, AUC 0,80, presisi 0,35 pada 6% balon teratas vs acak 0,10)
     justru menurunkan cakupan menjadi 13–18% (kalah dari `kobart_unit` di 31–41 dari 77 chapter, p ≤ 0,016), meski
     kalimat relevan naik sedikit (26–29%). Karena itu pemilih tidak dipakai untuk membuang balon, hanya untuk
     mengurutkan kalimat ringkasan arc (butir 4).
  6. *Ketahanan terhadap label otomatis* (`ringkasan.py --data`, `evaluasi_manusia/uji_otomatis/`): 13 chapter set uji
     yang punya prediksi pembicara model VLM 32B dari repo pipeline (akurasi pembicara 72%, jenis balon 97,5%).
     `kobart_unit_cek` dijalankan dengan pembicara otomatis, dan dengan otomatis penuh (pembicara + jenis balon + teks
     OCR mentah); 68 kalimat baru dinilai buta terhadap balon berlabel manual. Skor fakta: label manual 0,73 → pembicara
     otomatis 0,49 → otomatis penuh 0,56; kalimat tokoh tertukar 23% → 54% / 48%; lebih buruk di 10/13 chapter
     (p = 0,03 / 0,09). Penyebab utamanya label pembicara, dan cek atribusi ikut tidak berguna karena membandingkan
     dengan label yang salah; teks OCR mentah hampir tidak berpengaruh. Untuk komik baru, label pembicara perlu dicek
     manusia sebelum diringkas.
  7. *Banyak kandidat + saringan nama* (`kobart_unit_multi`, `kobart_unit_multi_nama`, `evaluasi_manusia/uji_multi/`;
     aturan ditetapkan di ch001–ch003 sebelum set uji dilihat): 4 kandidat per adegan (kandidat 1 = keluaran
     `kobart_unit`, kandidat 2–4 sampling top-p 0,9 dengan seed tetap), dipakai kandidat dengan masalah paling sedikit
     (kalimat ditolak cek atribusi; varian `_nama` juga membuang kalimat yang menyebut tokoh di luar adegan atau nama
     rusak seperti "지원", "김 씨"). Melarang nama itu langsung saat decoding (`bad_words_ids`) terlalu lambat (366 detik
     untuk 3 chapter), jadi diganti saringan. Set uji 26 chapter, 57 kalimat baru dinilai buta: skor fakta 0,60 dan 0,58
     vs `kobart_unit_cek` 0,73 (lebih buruk di 21–22/26 chapter, p ≤ 0,0001); kalimat benar per chapter tetap ≈ 2,7,
     kalimat salah per chapter naik 0,5 → 1,6–1,7; kalimat dari kandidat sampling skor faktanya 0,23–0,26. Sebabnya,
     cek atribusi hanya menangkap subjek bernama yang tertukar, sedangkan kalimat rusak lolos sebagai "tak bisa dicek",
     sehingga memilih kandidat menurut cek ini justru memilih kandidat yang lolos dari titik butanya. Cek atribusi
     berguna untuk membuang kalimat, bukan untuk memilih di antara keluaran. Tidak dipakai.
  8. *Uji arc 2–6* (`evaluasi_manusia/uji_arc2/` … `uji_arc6/`, rekap `evaluasi_manusia/rekap_arc.csv`): acuan arc
     ditulis dari dialog berlabel seluruh chapter tiap arc (128 chapter; catatan per chapter dulu, lalu dipadatkan
     menjadi 8 kalimat) + 7–9 peristiwa inti per arc. Arc-arc ini tidak dipakai saat memilih cara menyusun arc, jadi ini
     uji yang adil untuk versi pemilih. Versi TextRank+mutu dibuat ulang dari kalimat `kobart_unit_cek` yang sama
     (`arc_textrank.md` di tiap folder); 165 kalimat baru dinilai, 31 memakai penilaian lama.

     | Arc (chapter) | Pemilih (v1) | TextRank | Poin acuan tertangkap (P / T) | `rouge1` `kobart_unit_cek` (v1) |
     |---|---|---|---|---|
     | 2 양진수와의 갈등 (39) | 0,68 | 0,63 | 50% / 50% | 0,290 |
     | 3 이리나 결별 (19) | 0,58 | 0,68 | 12% / 12% | 0,300 |
     | 4 여름방학 (14) | 0,61 | 0,64 | 0% / 8% | 0,236 |
     | 5 최기량 등장 (39) | 0,72 | 0,73 | 47% / 40% | 0,241 |
     | 6 원수지 등장 (17) | 0,62 | 0,62 | 54% / 69% | 0,357 |
     | **Gabungan (128)** | **0,660** | **0,668** | | |

     (Angka tabel ini dihitung dengan cek atribusi v1; arc yang sama dengan v2 ada di butir 9.)

     Per chapter pemilih lebih baik di 22, lebih buruk di 23, sama di 83 (Wilcoxon p = 0,82); kalimat benar 47% vs 46%,
     salah 15% vs 13%, tokoh tertukar 23% vs 25%. Kenaikan di arc 1 (0,63 → 0,80) ternyata hanya hasil penyetelan di arc
     itu: di arc lain pemilih sama saja dengan TextRank. Tidak satu pun peristiwa inti arc 2–6 tertangkap utuh oleh
     kedua versi (sebagian, menurut penilai: kira-kira separuh hingga tiga perempat); momen kunci seperti Rina melihat
     perselingkuhan, Hyorim menolak Jinsu, atau Hyorim menerima pengakuan Suwon (ch143) tidak muncul sebagai kalimat.
     `rouge1` arc `kobart_ft` lebih tinggi (0,29–0,44) tetapi kalimat arc-nya belum dinilai faktanya (di tingkat chapter
     skor faktanya 0,24). Kesimpulan: versi pemilih tetap terpasang karena tidak lebih buruk, tetapi tidak boleh diklaim
     sebagai perbaikan; batasnya ada pada kandidat kalimat (potongan dialog per adegan), bukan pada cara memilihnya.
     Juga diperbaiki: `--dari_berkas` dulu ikut menghitung label `[chXXX]` di awal kalimat arc sebagai teks (arc 1
     `rouge1` terbaca 0,259, seharusnya 0,306).
  9. *Cek atribusi v2* (`cek_atribusi.py`, `Penyaring.halus = True`; `evaluasi_manusia/uji_unit/cek_atribusi_v2.csv`,
     `evaluasi_manusia/uji_arc_v2/`): anak kalimat juga dipecah di sambungan "~며 / ~면서 / ~고 했고 / ~는데 / ~하자 /
     ~묻자", dan bagian tanpa nama mewarisi subjek bagian sebelumnya, sehingga "X는 [ucapan X]라며 [ucapan Y]라고 했다"
     tertangkap. Aturan disetel di 292 kalimat bernilai dari chapter non-uji (arc 1 pilot + uji arc 2–6; kalimat salah
     karena tokoh tertukar yang ditolak 18 → 27, kalimat benar yang ditolak 7 → 7), dibekukan, lalu diuji satu kali di
     26 chapter uji. Satu-satunya bukti independen:

     | Set uji 26 chapter | v1 | v2 |
     |---|---|---|
     | Kalimat lolos | 125 | 119 |
     | Skor fakta | 0,728 | 0,748 |
     | Kalimat benar per chapter | 2,73 | 2,73 |
     | Kalimat salah per chapter | 0,54 | 0,46 |
     | Kalimat lolos dengan tokoh tertukar | 25,6% | 22,7% |

     Ketujuh kalimat yang ditolak tambahan tidak ada yang benar utuh (5 sebagian salah, 2 salah); satu kalimat berbalik
     arah (ch076, "Suwon membeli kacamata", sebagian salah: ditolak v1, lolos v2). Per chapter v2 lebih baik di 6,
     lebih buruk di 1, sama di 19 (Wilcoxon p = 0,078): **belum nyata pada tingkat 0,05**. Keluaran KoBART tidak berubah
     (1.056 kalimat `kobart_unit_cek` yang baru semuanya ada di `kobart_unit`); metrik otomatis hampir sama (`sim_kal`
     0,0814 → 0,0807, `rouge1_kal` 0,1236 → 0,1213, `sim_acuan` 0,4779 → 0,4717).
     Ringkasan arc ikut berubah di arc 2, 4, dan 5 (1–4 kalimat tiap arc; 1 kalimat baru dinilai, sebagian salah).
     Skor fakta gabungan arc 2–6: pemilih v2 0,680 vs pemilih v1 0,660 (6 lebih baik / 1 lebih buruk / 121 sama,
     p = 0,125) vs TextRank 0,668 (23 / 21 / 84, p = 0,73). Per arc v2: 0,705 / 0,579 / 0,643 / 0,744 / 0,618; `rouge1`
     arc 2, 4, 5: 0,283 / 0,250 / 0,237. **Perbandingan arc ini tidak independen** karena kalimat arc 2–6 ikut
     dalam set penyetelan; anggap sebagai pemeriksaan konsistensi, bukan bukti. Poin acuan tertangkap belum dihitung ulang.
     Tidak dikerjakan: kalimat tindakan ("X가 가출했다") yang dicocokkan ke pembicara lain (tidak ada kasus penolakan
     keliru di data penyetelan) dan pelonggaran saring "rusak" (kalimat benar yang ditolak hanyalah seruan pendek
     seperti "크윽!!"; menyetelnya berarti melihat set uji untuk kedua kalinya). Keduanya untuk versi beku berikutnya.
     Catatan: `ringkasan/uji_statistik.csv` dihitung ulang; baris selain `kobart_unit_cek` hanya berubah di kolom
     `p_holm` (koreksi ikut berubah), dan tiga baris membandingkan `kobart_unit_cek` v2 dengan `kobart_unit_multi*`
     (dibuat dengan v1, tidak dibuat ulang karena hasil negatif) yang kini tampak nyata di `rougeL` / `rouge1_kal`.

GPU NVIDIA: pasang torch versi CUDA dulu, mis. `pip install torch --index-url https://download.pytorch.org/whl/cu128`.

## Kolom `data/dialog.csv`

| Kolom | Arti |
|---|---|
| `urutan` | Nomor urut baca global (1 … 27563), lintas chapter |
| `chapter` | `ch001` … `ch217` (ch200, chapter spesial QnA, tidak termasuk) |
| `panel` | Indeks potongan gambar dalam chapter (gambar webtoon dipotong per ±1600 px, atas → bawah) |
| `urut_panel` | Urutan teks di dalam potongan itu |
| `bubble_id` | ID unik teks, `chNNN_panel_PPP_BB` |
| `jenis_kotak` | `dialog_bubble` (balon bicara, 22.475) atau `narration_box` (kotak narasi/pikiran, 5.088) |
| `pembicara` | Nama tokoh (Hangul), `anon_cNNN`, `Unknown`, `Narration`, atau `SFX` — lihat di bawah |
| `pembicara_romawi` | Nama pembicara dalam huruf Latin (지수원 → Ji Suwon) |
| `tipe` | Jenis teks — lihat di bawah |
| `teks` | **Teks final** (sudah dikoreksi bila ada koreksi OCR), satu baris |
| `layar` | `1` = teks yang tampil di layar HP/komputer (chat, komentar, notifikasi); 61 baris |
| `gambar` | File panel tempat teks berada, mis. `panels/ch006/panel_002.jpg` |
| `kotak` | Letak teks di gambar itu: `x1,y1,x2,y2` (piksel) |
| `posisi_persen` | Posisi teks dalam chapter (0 = awal, 100 = akhir) — berguna kalau mencocokkan dengan webtoon resmi |
| `teks_ocr_asli` | Teks hasil OCR sebelum dikoreksi |
| `teks_dikoreksi` | `1` = teks OCR sudah diperbaiki (4.184 baris) |
| `teks_ragu` | `1` = koreksi teks masih ragu karena gambar kurang jelas (48 baris) |
| `catatan` | Catatan anotator |

### Nilai `pembicara`
- **Nama Hangul**: 52 tokoh bernama (lihat `data/tokoh.csv`).
- **`anon_cNNN`**: tokoh tanpa nama tapi wajahnya konsisten di beberapa chapter, jadi bisa dianalisis sebagai satu orang.
- **`Unknown`**: figuran / pembicara yang tidak bisa ditentukan.
- **`Narration`**: narator, keterangan, teks sistem.
- **`SFX`**: efek suara yang tertulis di balon.
- **`Komik dalam komik`**: tokoh fiksi di dalam komik yang digambar tokoh cerita (ch009, ch010, ch017). Bukan pembicara sungguhan — keluarkan dari analisis tokoh.

### Nilai `tipe`
| Tipe | Arti | Jumlah |
|---|---|---|
| `ucapan` | Diucapkan dengan suara | 21.540 |
| `pikiran` | Monolog batin tokoh | 4.486 |
| `narasi` | Narasi / keterangan | 1.324 |
| `tulisan` | Teks yang **ditulis** tokoh: pesan chat, surat, komentar | 158 |
| `efek_suara` | Efek suara | 40 |
| `ingatan` | Kutipan ucapan masa lalu yang terngiang. Pembicara = **orang yang dulu mengucapkannya** | 15 |

Untuk profil gaya bicara biasanya pakai `tipe` `ucapan` + `tulisan`; untuk sisi batin pakai `pikiran`.

## Bagaimana data dibuat

1. Deteksi bubble & OCR otomatis (Magi + model OCR Korea).
2. **Pembicara dan tipe dilabel manual** untuk semua chapter ch001–ch217, dibantu foto referensi wajah tiap tokoh dan saran pembicara dari model/Claude; semua label diperiksa dan disimpan manual.
3. Koreksi OCR untuk teks berskor OCR < 0,85 (dicek terhadap gambar).
4. Urutan baca dibakukan atas → bawah, kiri → kanan.
5. Pembersihan (dicek visual): balon yang terbelah batas potongan gambar digabung, deteksi dobel dibuang, kredit/judul/antarmuka messenger dibuang (alasan per baris di `data/dibuang.csv`). Balon yang diucapkan dua tokoh bersamaan dicatat sebagai dua baris (`bubble_id` berakhiran `#2` untuk tokoh kedua).

## Keterbatasan

- **Urutan bubble yang sejajar** (setinggi sama, berdampingan) mengikuti aturan *kiri dulu*; kasus ketika penulis
  meletakkan jawaban di kiri belum dicek satu per satu. Tidak berpengaruh untuk analisis per tokoh, tapi perlu hati-hati
  untuk analisis giliran bicara (siapa menjawab siapa).
- Teks dengan skor OCR ≥ 0,85 tidak dicek ulang; kemungkinan masih ada salah ketik kecil.
- 12 kotak narasi yang mungkin berupa ingatan dibiarkan sebagai `ucapan` karena ragu.
- Slang/singkatan internet (ㅅㅂ, ㅋㅋ, 붕신, 새꺄) sengaja dipertahankan apa adanya. Tokenizer Korea (kiwipiepy)
  kadang memecah slang menjadi potongan aneh (붕신 → 붕 + 신), jadi hasil "kata khas" perlu dibaca dengan hati-hati.
- ch200 (chapter spesial QnA, bukan cerita) tidak termasuk.
- Sumber: versi beku `dataset_beku/v2026-11-07b` di repo pipeline (MANIFEST berisi SHA-256 tiap file).
