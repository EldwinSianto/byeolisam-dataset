# Laporan Tahap 1 (Opsi C): Perbaikan Representasi Masukan (`input_v6`) & Dekomposisi Data Latih Atomik (`adegan_latih_atomik.csv`)

> [!IMPORTANT]
> **Ringkasan Hasil Tahap 1:**
> 1. **Perbaikan representasi masukan deterministik ([`input_v6.py`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_data/input_v6.py), 100% Non-LLM)** berhasil mengatasi hilangnya tag `(내레이션)` untuk narasi tokoh bernama, memetakan label keluarga (`X 엄마/아빠`) dan figuran (`인물A/B`), memberi pemisah lompatan panel (`---`), header `[등장: ...]`, serta estimasi lawan bicara (`A→B:`), dengan **`0` unit kosong** dan **`0` unit melebihi 1.000 token T5** baik di `806` unit latih (`maks = 850`) maupun `87` unit `setel` (`maks = 797`).
> 2. **Dekomposisi atomik `806` unit latih ([`adegan_latih_atomik.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/acuan/adegan_latih_atomik.csv))** mencapai **100% lulus (`806/806`, `0` gagal)** terhadap seluruh aturan [`validasi_atomik.py`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_data/validasi_atomik.py): kalimat majemuk (`compound_v5_pct`) turun dari **`79,156%` → `0,993%`**, pronomina (`그는/그녀는`) **`5,087%` → `0,000%`**, nama singkat/julukan **`2,978%` → `0,000%`**, dan jumlah fakta meningkat hampir 2× (`1.327` → **`2.519` kalimat tunggal**, rata-rata `1,65` → **`3,13` kalimat/unit**).
> 3. **Audit kesetiaan faktual 30 sampel terstratifikasi** (`10` `narasi_tokoh`, `10` `Unknown`/lompatan panel, `10` majemuk panjang) mencatat **`30/30 (100%)` setia terhadap dialog asli tanpa halusinasi baru**, sekaligus memperbaiki beberapa kekeliruan `ucapan` vs `(속마음)`/`(내레이션)` pada ringkasan lama.

---

## 1. Statistik Praproses Masukan `input_v6.py` (100% Deterministik)

Fitur yang ditambahkan di [`input_v6.py`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_data/input_v6.py):
- **Tag `(내레이션)`**: memperbaiki bug lama di [`util_v4.py`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/uji_latih_terbaik_v4/util_v4.py#L90) di mana balon `tipe == "narasi"` milik tokoh bernama tercetak polos seperti `ucapan` biasa.
- **Label keluarga & anon konsisten**: `X's mom/dad` → `X 엄마/아빠`; `anon_cNNN` → `인물A`, `인물B`, dst. per unit.
- **Batas panel (`---`)**: disisipkan otomatis bila jarak `panel` antar-balon berurutan `>= 3` (juga mencegah penggabungan balon lintas lompatan adegan).
- **Header aktif & alias**: `[등장: tokoh(alias), ...]` di baris pertama bila ada tokoh bernama.
- **Tanda lawan bicara presisi tinggi (`A→B:`)**: hanya pada balon `ucapan` tokoh bernama lewat vokatif eksplisit unik (Aturan 1) atau ping-pong 2 tokoh bersih maksimal 4 giliran dalam satu sub-panel (Aturan 2).

| Dataset | Chapter | Total Unit | Unit Kosong | Median Token T5 | P95 Token T5 | Maks Token T5 | `> 1.000` Token | `(내레이션)` | Gap `---` | Bertanda `→` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adegan_latih` (`train+val`) | 151 | 806 | **0** | 297.0 | 708.0 | **850** | **0 (0.00%)** | 78 unit (9.7%) | 158 unit (19.6%) | 618 unit (76.7%, 3.306 baris) |
| `setel` (tahan uji) | 16 | 87 | **0** | 304.0 | 673.3 | **797** | **0 (0.00%)** | 0 unit (0.0%) | 15 unit (17.2%) | 62 unit (71.3%) |

Selain itu, normalisasi keluarga terdeteksi pada `10` unit latih dan pemetaan figuran `인물A/B` pada `14` unit latih. Semua `806` unit di [`adegan_latih.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/acuan/adegan_latih.csv) terverifikasi muat utuh di bawah batas `2.200` karakter (`0` unit perlu pemotongan tengah saat batching).

---

## 2. Perbandingan *Before vs After*: `adegan_latih.csv` → `adegan_latih_atomik.csv`

Proses kurasi berjalan paralel (`33` batch @ `24–25` unit dengan `model="flash"`), dilanjutkan validasi terstruktur lewat [`validasi_atomik.py`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_data/validasi_atomik.py):
- **Audit data lama (`--audit-asli`)**: hanya **`69/806 (8,6%)`** unit yang lulus aturan atomik (`737` gagal: `506 compound_conn`, `408 comma`, `313 compound_subj2`, `170 no_explicit_subj`, `135 hago_conn`, `42 pronoun`, `26 short_alias`, `16 conj`, `2 len`, `1 thought_mismatch`, `1 jamo`).
- **Hasil Fase 1 (dekomposisi awal 33/33 batch)**: **`795/806 (98,6%)`** unit langsung lulus seluruh aturan yang diperhalus; hanya `11` unit tersisa (`10 no_explicit_subj`, `1 compound_subj2`).
- **Hasil Fase 2 (1 putaran perbaikan terarah pada `11` unit)**: **`806/806 (100,0%)` LULUS**, `0` gagal (`--cek acuan/adegan_latih_atomik.csv` exit code 0).

| Metrik Korpus Latih (151 chapter, 806 unit) | `adegan_latih.csv` (Lama) | `adegan_latih_atomik.csv` (Baru) |
|---|---:|---:|
| Jumlah total unit | 806 | 806 |
| Total kalimat target | 1.327 | **2.519** |
| Rata-rata kalimat / unit (min–maks) | 1.65 (1–3) | **3.13** (1–4) |
| Distribusi jumlah kalimat `{1, 2, 3, 4}` | — | `{1: 16, 2: 174, 3: 309, 4: 307}` |
| Lolos penuh `validasi_atomik.py` | 69 / 806 (8.6%) | **806 / 806 (100.0%)** |
| Pola majemuk `RE_COMPOUND` (`\|`, `,`, `하고 `, `하자 `, `며 `) | 79.156% | **0.993%** *(hanya pola progresif/ingin `-하고 있다/싶다`)* |
| Pronomina samar (`그는/그녀는/그가/그녀가/...`) | 5.087% | **0.000%** |
| Nama singkat / julukan (`설효/효림/인섭/수원/...`) | 2.978% | **0.000%** |
| Panjang token target T5 (median / P95 / maks) | 52.0 / 74.0 / 97 | 64.0 / 91.0 / **103** *(batas `<= 124`)* |

> [!NOTE]
> Kolom `ringkasan_ko` di [`adegan_latih_atomik.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/acuan/adegan_latih_atomik.csv) sudah memakai versi atomik tervalidasi agar langsung kompatibel dengan pipeline latih T5, sedangkan versi asli dipertahankan di kolom `ringkasan_lama`. Kebocoran ke set terlarang (`ch001–ch016`, `ch173`, `uji` 26ch, `rem15`, dan `cadangan8`) terverifikasi **0%**.

---

## 3. Hasil Audit Kesetiaan Faktual `30` Sampel Terstratifikasi

Sampel diekspor secara deterministik (`seed=20261126`) ke `audit30.txt`:
- `10` unit `narasi_tokoh` (`ch106#6`, `ch174#1`, `ch174#2`, `ch140#6`, `ch178#4`, `ch197#7`, `ch206#6`, `ch053#2`, `ch149#6`, `ch128#3`)
- `10` unit `Unknown` atau lompatan panel `>= 3` (`ch045#3`, `ch088#3`, `ch027#5`, `ch098#1`, `ch149#1`, `ch215#1`, `ch124#3`, `ch199#4`, `ch198#7`, `ch095#3`)
- `10` unit majemuk panjang `n_balon >= 30` (`ch156#2`, `ch089#5`, `ch190#4`, `ch048#3`, `ch103#3`, `ch089#4`, `ch118#1`, `ch054#5`, `ch085#2`, `ch024#2`)

**Hasil audit manual terhadap `[DIALOG_V6]` & `[LAMA]`**: **`30/30 (100%)` setia tanpa halusinasi atau pertukaran pelaku baru.** Contoh perbaikan nyata yang ikut membetulkan ambiguitas/kesalahan sumber lama:
1. **`ch174#2` (`narasi_tokoh`)**:
   - *Lama*: `"설민수는 사고를 치면 복수하는 느낌이 들었다고 말하며 설효림만은 지켜야 한다고 생각한다."` *(Seol Min-su **berkata** bahwa kalau bikin ulah rasanya seperti balas dendam, sambil berpikir hanya Seol Hyo-rim yang harus ia jaga.)*
   - *Atomik*: `"설민수는 사고를 치면 복수하는 느낌이 들어 속이 시원했다고 회상한다. 설민수는 같은 처지인 설효림만은 지켜야 한다고 생각한다."` *(Diperbaiki menjadi **mengenang dalam narasi (`회상한다`)** sesuai tag `설민수(내레이션)` pada dialog asli.)*
2. **`ch106#6` (`narasi_tokoh`)**:
   - *Lama*: `"최기량은 설효림이 인기가 많다고 속으로 생각하고..."` *(Choi Gi-ryang berpikir dalam hati...)*
   - *Atomik*: `"최기량은 설효림이 역시 인기가 많다고 혼잣말한다. 여학생들은 최기량을 설효림의 남자친구라고 수군거린다. 설효림은 홍애라가 하필 지금 나타난 것을 속으로 불만스러워한다."` *(Diperbaiki: pada dialog, baris Choi Gi-ryang memang ucapan gumamannya (`혼잣말한다`), bukan `(속마음)`.)*
3. **`ch054#5` (`long_compound`)**:
   - *Lama*: `"박동이 담배를 피운 사람에게 화를 내고..."` *(Park Dong memarahi orang yang merokok...)*
   - *Atomik*: `"박동은 담배를 피운 이대규에게 화를 낸다. 이리나는 설효림에게 노래를 부르라고 부추긴다. 지수원은 노래를 부르는 설효림의 부끄러운 모습이 귀엽다고 속으로 생각한다. 지수원은 설효림의 노래가 하나도 들리지 않는다고 속으로 느낀다."` *(Subjek kabur "orang yang merokok" terselesaikan tepat menjadi Lee Dae-gyu berdasarkan tag `박동→이대규:` di `dialog_v6`, dan reaksi Ji Su-won ditandai tegas `(속으로 생각한다/느낀다)` sesuai `(속마음)`.)*
4. **`ch178#4` (catatan penamaan kecil, tetap faktual)**: memakai label kanonik `설민수 엄마` (*ibunya Seol Min-su*, sesuai `data/tokoh.csv` di mana ibu Seol Min-su & Seol Hyo-rim memakai ID `"설민수's mom"`).

---

## 4. Berkas Tahap 1 & Kesiapan Tahap 2

- Kode & skrip Tahap 1 di [`evaluasi_manusia/opsi_c_data/`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_data):
  - [`input_v6.py`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_data/input_v6.py)
  - [`validasi_atomik.py`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_data/validasi_atomik.py)
  - [`siapkan_batch_atomik.py`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_data/siapkan_batch_atomik.py)
  - [`gabung_atomik.py`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_data/gabung_atomik.py)
  - [`LAPORAN_TAHAP1.md`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/evaluasi_manusia/opsi_c_data/LAPORAN_TAHAP1.md)
- Dataset baru siap pakai: [`acuan/adegan_latih_atomik.csv`](file:///C:/ManhwaBubbleDataset/byeolisam-dataset/acuan/adegan_latih_atomik.csv).
- **Siap lanjut ke Tahap 2**: melatih ulang model generator T5 (`t5_v6_atomik`) dengan pasangan `(input_v6, adegan_latih_atomik.csv)` (termasuk validasi pada `16` chapter `setel` dan uji perbandingan melawan baseline `control_v3` pada `uji_resmi_26ch`/`rem15` sebagai *dev set*, sambil tetap menjaga `8` chapter cadangan bersih atau bab baru terpisah), lalu **Tahap 3** (*5-fold OOF hard-negative mining* untuk `Manhwa-NLI v3`).
