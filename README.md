# Byeolisam-shop (`별이삼샵`) — Starter Kit Summarization (Versi Terbaru & Bersih)

Branch khusus `starter-summarization` ini hanya berisi dataset inti terbaru beserta skrip pemformat input & daftar partisi data agar kamu bisa langsung fokus melatih dan menguji model *summarization* tanpa terganggu riwayat eksperimen lama.

*(Seluruh riwayat eksperimen lengkap, verifikator NLI, filter lanjutan, dan laporan Tahap 1–6C tersimpan utuh di branch `main`.)*

---

## 1. Cara Clone Branch Ini Saja

```bash
git clone -b starter-summarization --single-branch https://github.com/EldwinSianto/byeolisam-dataset.git
cd byeolisam-dataset
pip install pandas numpy
```

*(Opsional: pasang `transformers` jika ingin memotong chapter uji baru memakai `unit_chapter(df_ch, tok)` tepat 700 token T5/KoBART seperti di pipeline acuan.)*

---

## 2. Isi Branch

| Berkas | Isi & Peran |
|---|---|
| `data/dialog.csv` | **Input mentah (`27.563` baris balon)** dari `ch001–ch217`, urut baca (`urutan`), lengkap dengan `chapter`, `panel`, `bubble_id`, `pembicara`, `tipe`, `teks` *(sudah bersih/dikoreksi)*. |
| `data/tokoh.csv` | Daftar **`68` tokoh resmi** (`pembicara`, `pembicara_romawi`, statistik jumlah dialog & rentang chapter). |
| `acuan/adegan_latih_atomik.csv` | **Target ringkasan latih/validasi (`806` unit dari `151` chapter):** kolom `ringkasan_ko` berisi target **atomik** (kalimat tunggal per fakta), sedangkan kolom `ringkasan_lama` tetap menyimpan versi **non-atomik** asli untuk perbandingan. |
| `splits.json` | Partisi chapter resmi (`train_at_chs`, `val_chs`, `setel_16`, `train_uji_16`, `val_uji_10`, `rem15`, `cadangan8`). |
| `input_v6.py` | Skrip *standalone* deterministik untuk memuat pasangan `(input_v6, target_atomik, target_lama)` sekaligus memformat dialog chapter uji baru. |
| `.gitignore` | Mengecualikan `.venv/`, cache Python, dan folder model/checkpoint agar repo tetap bersih. |

---

## 3. Memuat Dataset Latih & Validasi dengan Cepat

Jalankan uji cepat mandiri:

```bash
python input_v6.py
```

Atau langsung muat di skrip pelatihanmu:

```python
from input_v6 import muat_dataset_latih

ds = muat_dataset_latih()
train_df = ds[ds["split"] == "train"]  # 743 unit (139 chapter)
val_df = ds[ds["split"] == "val"]      # 63 unit (12 chapter)

# Kolom yang tersedia:
# chapter, unit, split, n_balon, input_v6, target_atomik, target_lama
```

### Catatan Format `input_v6`
Fungsi `format_unit_v6` di `input_v6.py` otomatis merapikan dialog per unit dari `data/dialog.csv`:
- Menambahkan header tokoh aktif di awal unit: `[등장: tokoh1, tokoh2, ...]` (*tokoh yang muncul di adegan*).
- Menandai jenis balon untuk tokoh bernama: `ucapan` tanpa tag, `pikiran` dengan `(속마음)` (*pikiran dalam hati*), `narasi` dengan `(내레이션)` (*narasi*), dan `tulisan` dengan `(글)` (*tulisan/teks*).
- Memetakan `X's mom/dad` menjadi `X 엄마/아빠` (*ibu/ayah X*) serta `anon_cNNN` menjadi `인물A`, `인물B`, dst.
- Menyisipkan pemisah `---` saat lonjakan panel `>= 3`, serta menandai lawan bicara eksplisit `A→B:` (*A berbicara kepada B*) bila terdeteksi jelas.

---

## 4. Partisi Data & Aturan *Zero-Leakage* (`splits.json`)

| Split | Jumlah Chapter | Peran |
|---|---:|---|
| `train_at_chs` | 139 | Data latih (`743` unit di `acuan/adegan_latih_atomik.csv`) |
| `val_chs` | 12 | Data validasi (`63` unit di `acuan/adegan_latih_atomik.csv`) |
| `setel_16` | 16 | *Sanity check* awal (`ch001–ch016`) |
| `train_uji_16` | 16 | Partisi uji historis pra-Opsi C |
| `val_uji_10` | 10 | Validasi verifikator |
| **`rem15`** | **15** | **Set uji benchmark utama — JANGAN dipakai saat *training* maupun *tuning*** |
| **`cadangan8`** | **8** | **Hold-out akhir sekali pakai — JANGAN disentuh selama eksperimen** |

---

## 5. Memformat Chapter Uji Baru (Mis. `rem15` atau Chapter Baru)

```python
import pandas as pd
from transformers import AutoTokenizer
from input_v6 import unit_chapter, format_unit_v6

df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan")
tok = AutoTokenizer.from_pretrained("dudcjs2779/dialogue-summarization-T5")

ch_df = df[df["chapter"] == "ch173"]
for i, u in enumerate(unit_chapter(ch_df, tok), start=1):
    teks_input = format_unit_v6(u)
    print(f"=== Unit {i} ===\n{teks_input}\n")
```

*(Jika `tok` tidak diisi / `unit_chapter(ch_df)`, fungsi tetap berjalan offline memakai estimasi panjang karakter.)*
