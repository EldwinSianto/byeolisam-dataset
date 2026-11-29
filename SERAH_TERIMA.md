# Serah terima proyek (dari Claude Code, 2026-11-24)

## Konteks
- Proyek: dataset atribusi pembicara webtoon Korea 별이삼샵 + ringkasan bertingkat (per adegan / chapter / arc) untuk tugas
  "Project AOL Text Mining". Luaran: `laporan_akhir.ipynb`, dataset, `presentasi_byeolisam.pptx` (≤15 menit, dua pembicara),
  zip `NIM1_NIM2_Grup.zip` (tanpa `panels/` dan `model/`). Rubrik: Data Collection 10, Preprocessing & EDA 20, Modelling 35
  (dua metode + tuning ≥1 hyperparameter), Evaluation 25, Conclusion 10.
- Pengguna berbahasa Indonesia dan TIDAK bisa membaca Korea: jelaskan dalam bahasa Indonesia, terjemahkan contoh Korea.
- Windows; Python proyek: `.venv/Scripts/python.exe` (python sistem tidak punya pandas). Jalankan dari folder repo ini.

## ATURAN KERAS
1. Peringkas TIDAK boleh memakai LLM generatif besar (pengguna pernah marah soal ini). Yang boleh: transformer kecil seperti KoBART,
   T5 (base 275 juta dan large 820 juta sudah disetujui), KR-SBERT. Jangan menawarkan LLM/API sebagai peringkas.
2. LLM hanya boleh sebagai pelabel atau penilai (acuan ringkasan, penilaian fakta), dan selalu disebut "bukan manusia" di laporan.
3. Jangan commit atau push tanpa diminta. Repo GitHub saat ini publik dan berisi gambar panel; keputusan soal hak cipta masih di tangan pengguna.
4. Jangan menghapus `model/t5L_teks_806_s0` dan `model/t5_806_s0`.

## Status hasil (rincian di file CATATAN.md masing-masing)
- `acuan/adegan_latih.csv`: 806 unit acuan per adegan dari 151 chapter, ditulis Claude. Tidak beririsan dengan ch001–016 (set setel),
  26 chapter uji (`evaluasi_manusia/kunci.csv`), dan ch173.
- T5 base fine-tune 806 unit (3 seed): indikator cek di 26 uji 0,64, setara KoBART tanpa fine-tune (0,625). Tambahan data, LoRA
  (r=8/16), dan hibrid pemilih→T5 tidak menaikkan hasil. Lihat `evaluasi_manusia/uji_kurva_data/CATATAN.md` dan `evaluasi_manusia/uji_hibrid/`.
- BERTScore: `evaluasi_manusia/uji_kurva_data/bertscore.csv` (T5 0,733 vs KoBART 0,690; mengukur kemiripan, bukan fakta).
- T5-large `lcw99/t5-large-korean-text-summary` fine-tune 806 unit (3 seed): indikator cek 0,693 vs base 0,642. Tetapi pada
  penilaian fakta buta 26 chapter: 0,455 vs 0,409 (p = 0,24, tidak signifikan). Lihat `evaluasi_manusia/uji_model_besar/CATATAN.md`.
- TEMUAN PENTING 1: cek atribusi hampir tidak memisahkan kalimat benar dari salah pada T5 hasil fine-tune (0,48 vs 0,41), padahal
  pada KoBART pemisahannya jelas (0,76 vs 0,34). Jadi indikator cek tidak layak dipakai untuk menilai T5.
- TEMUAN PENTING 2: penilai LLM bergeser antar sesi. Kalimat jangkar yang sama mendapat 0,667 di sesi lama dan 0,436 di sesi baru.
  Akibatnya skor fakta antar sesi tidak bisa dibandingkan, termasuk angka Metode 2 = 0,75 ("3 dari 4 benar") di notebook dan slide.

## Tugas berikutnya (urut prioritas)
1. **Penilaian fakta ulang dalam SATU sesi buta**, untuk menentukan pemenang antara Metode 2 (KoBART per adegan + cek),
   T5-large, dan T5 base. Penilai baru berarti sesi baru, jadi SEMUA metode harus dinilai ulang dalam sesi yang sama.
   - Sumber kalimat: `ringkasan/kobart_unit/`, `ringkasan/t5L_teks_806_s0/`, `ringkasan/t5_806_s0/` (26 chapter di `evaluasi_manusia/kunci.csv`).
   - Contoh pembuatan lembar dan kunci ada di `evaluasi_manusia/uji_model_besar/buta/`: acak per chapter, id `chNNN-Bxx`, kunci terpisah,
     dan kunci jangan dibuka sebelum selesai. Buat folder baru, misalnya `evaluasi_manusia/uji_model_besar/buta2/`.
   - Alat bantu (set `BUTA_DIR=evaluasi_manusia/uji_model_besar/buta2`):
     - `.venv/Scripts/python.exe evaluasi_manusia/uji_model_besar/alat/lihat_buta.py ch020` → mencetak dialog dan kalimat
     - `catat_buta.py` membaca stdin `id|B/S/X/T|jenis|catatan` (B Benar = 1, S Sebagian salah = 0,5, X Salah = 0, T Tak bermakna = 0).
   - Kategori jenis: Tokoh tertukar, Salinan dialog, Hubungan/alasan salah, Kejadian dikarang, Nama tidak dikenal, Format rusak, Lainnya.
   - Nilai terhadap dialog dan label pembicara di `data/dialog.csv`, dan baca dialog chapter secara utuh.
   - Analisis: sesuaikan `evaluasi_manusia/uji_model_besar/analisis_buta.py`. Laporkan skor fakta dan Benar/ch, masing-masing
     "semua" dan "+ cek". Uji per chapter dengan Wilcoxon dan bootstrap.
2. **Perbarui `laporan_akhir.ipynb`** (bagian 4.7b, kesimpulan, keterbatasan) dan `presentasi_byeolisam.pptx`. Masukkan hasil 806 unit,
   LoRA, hibrid, BERTScore, dan T5-large; catatan pergeseran penilai pada angka 0,75; dan temuan bahwa cek tidak cocok untuk T5.
   Notebook harus dieksekusi tanpa error.
3. Placeholder [ISI] (nama/NIM, grup, dosen, sumber gambar, alat OCR, dan lain-lain) hanya bisa diisi pengguna. Buat zip
   `NIM1_NIM2_Grup.zip` tanpa `panels/` dan `model/`. Commit hanya bila pengguna minta.
