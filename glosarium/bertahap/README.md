# Glosarium Bertahap Per Chapter *(Zero-Hardcode, Relasi Sosial & Anti-Spoiler)*

Dihasilkan otomatis pada **`216` chapter (`ch001..ch217`)** menggunakan [glosarium_bertahap.py](../../glosarium_bertahap.py) **100% tanpa LLM generatif besar** dan **tanpa daftar alias/tokoh bawaan komik**.

## 1. Berkas Utama
- [relasi_sosial_dua_arah.csv](relasi_sosial_dua_arah.csv) — peta status relasi sosial dua arah (`A <-> B`: *Orang Tua-Anak, Kakak-Adik Kandung, Berpacaran, Mantan Pacar, Gebetan, Senior-Junior, Sahabat Dekat, Rival*) beserta riwayat perubahannya.
- [linimasa_chapter.csv](linimasa_chapter.csv) — linimasa per chapter (tokoh debut, julukan yang terkunci, serta perubahan relasi sosial dan sikap).
- [riwayat_sikap_bertahap.csv](riwayat_sikap_bertahap.csv) — log lengkap setiap pembaruan sikap & register `(A -> B)` menggunakan jendela bergeser (*sliding window*) `20` chapter / `15` balon terakhir.
- [julukan_otomatis_bertahap.csv](julukan_otomatis_bertahap.csv) — daftar julukan terverifikasi otomatis oleh **4 gerbang** beserta chapter penguncian kausalnya.
- `contoh_snapshot/` — contoh hasil akhir *snapshot* bebas spoiler per titik baca:
  - [snapshot_ch005.md](contoh_snapshot/snapshot_ch005.md)
  - [snapshot_ch016.md](contoh_snapshot/snapshot_ch016.md)
  - [snapshot_ch055.md](contoh_snapshot/snapshot_ch055.md)
  - [snapshot_ch074.md](contoh_snapshot/snapshot_ch074.md)
  - [snapshot_ch127.md](contoh_snapshot/snapshot_ch127.md)
  - [snapshot_ch144.md](contoh_snapshot/snapshot_ch144.md)
  - [snapshot_ch217.md](contoh_snapshot/snapshot_ch217.md)

## 2. Contoh Relasi Sosial Kunci yang Terdeteksi Otomatis (Nol Hardcode)
| Pasangan (`A <-> B`) | Total Teks | Status Akhir | Riwayat Perubahan Kausal |
|---|---:|---|---|
| **Ji Suwon <-> Seol Hyorim** | 1911 | **Berpacaran (Pasangan)** | Rival / Konflik (ch003) -> Teman / Kenalan Sebaya (ch004) -> Rival / Konflik (ch011) -> Sahabat Dekat (ch024) -> Gebetan / Cinta Sepihak (Ji Suwon -> Seol Hyorim) (ch082) -> Berpacaran (Pasangan) (ch144) |
| **Park Dong <-> Lee Rina** | 1301 | **Berpacaran (Pasangan)** | Teman / Kenalan Sebaya (ch005) -> Sahabat Dekat (ch021) -> Rival / Konflik (ch024) -> Sahabat Dekat (ch056) -> Rival / Konflik (ch062) -> Teman / Kenalan Sebaya (ch064) -> Sahabat Dekat (ch073) -> Berpacaran (Pasangan) (ch127) |
| **Park Dong <-> Ji Suwon** | 1101 | **Sahabat Dekat** | Rival / Konflik (ch001) -> Sahabat Dekat (ch026) -> Rival / Konflik (ch080) -> Teman / Kenalan Sebaya (ch083) -> Sahabat Dekat (ch088) -> Rival / Konflik (ch158) -> Teman / Kenalan Sebaya (ch159) -> Rival / Konflik (ch160) -> Sahabat Dekat (ch178) |
| **Lee Rina <-> Seol Hyorim** | 799 | **Sahabat Dekat** | Teman / Kenalan Sebaya (ch005) -> Sahabat Dekat (ch015) |
| **Park Dong <-> Yang Jinsu** | 446 | **Rival / Konflik** | Rival / Konflik (ch004) -> Teman / Kenalan Sebaya (ch007) -> Rival / Konflik (ch008) -> Sahabat Dekat (ch010) -> Rival / Konflik (ch017) -> Sahabat Dekat (ch018) -> Rival / Konflik (ch044) |
| **Kim Inseop <-> Ji Suwon** | 439 | **Sahabat Dekat** | Teman / Kenalan Sebaya (ch002) -> Sahabat Dekat (ch003) -> Rival / Konflik (ch020) -> Teman / Kenalan Sebaya (ch052) -> Sahabat Dekat (ch063) -> Rival / Konflik (ch153) -> Teman / Kenalan Sebaya (ch154) -> Rival / Konflik (ch171) -> Sahabat Dekat (ch183) |
| **Choi Giryang <-> Seol Hyorim** | 432 | **Gebetan / Cinta Sepihak (Choi Giryang -> Seol Hyorim)** | Teman / Kenalan Sebaya (ch093) -> Gebetan / Cinta Sepihak (Choi Giryang -> Seol Hyorim) (ch094) |
| **Kim Inseop <-> Park Mijin** | 420 | **Sahabat Dekat** | Rival / Konflik (ch155) -> Teman / Kenalan Sebaya (ch163) -> Sahabat Dekat (ch185) -> Rival / Konflik (ch187) -> Teman / Kenalan Sebaya (ch188) -> Sahabat Dekat (ch206) |
| **Park Dong <-> Seol Hyorim** | 420 | **Sahabat Dekat** | Teman / Kenalan Sebaya (ch012) -> Sahabat Dekat (ch016) -> Rival / Konflik (ch024) -> Sahabat Dekat (ch025) -> Rival / Konflik (ch044) -> Sahabat Dekat (ch053) -> Rival / Konflik (ch112) -> Sahabat Dekat (ch121) -> Rival / Konflik (ch149) -> Teman / Kenalan Sebaya (ch151) -> Rival / Konflik (ch156) -> Sahabat Dekat (ch157) |
| **Seol Hyorim <-> Seol Minsu** | 309 | **Kakak-Adik Kandung (Seol Minsu [Kakak] - Seol Hyorim [Adik])** | Rival / Konflik (ch012) -> Teman / Kenalan Sebaya (ch021) -> Sahabat Dekat (ch053) -> Rival / Konflik (ch075) -> Teman / Kenalan Sebaya (ch085) -> Sahabat Dekat (ch118) -> Kakak-Adik Kandung (Seol Minsu [Kakak] - Seol Hyorim [Adik]) (ch125) |
| **Kim Gwangun <-> Ha Ian** | 156 | **Senior - Junior (Kim Gwangun [Senior] - Ha Ian [Junior])** | Teman / Kenalan Sebaya (ch058) -> Sahabat Dekat (ch061) -> Senior - Junior (Kim Gwangun [Senior] - Ha Ian [Junior]) (ch065) |
| **Kim Gwangun <-> Lee Rina** | 152 | **Mantan Pacar** | Teman / Kenalan Sebaya (ch056) -> Berpacaran (Pasangan) (ch057) -> Mantan Pacar (ch074) |
| **Hong Aera <-> Choi Giryang** | 147 | **Senior - Junior (Choi Giryang [Senior] - Hong Aera [Junior])** | Senior - Junior (Choi Giryang [Senior] - Hong Aera [Junior]) (ch101) |
| **Seol Minsu's mom <-> Seol Hyorim** | 121 | **Orang Tua - Anak** | Orang Tua - Anak (ch168) |
| **Seol Minsu <-> Seol Minsu's mom** | 96 | **Orang Tua - Anak** | Orang Tua - Anak (ch169) |
| **Sung Huijun <-> Lee Changbeom** | 88 | **Senior - Junior (Lee Changbeom [Senior] - Sung Huijun [Junior])** | Senior - Junior (Lee Changbeom [Senior] - Sung Huijun [Junior]) (ch046) |
| **Lee Changbeom <-> Ma Hangyeol** | 80 | **Senior - Junior (Lee Changbeom [Senior] - Ma Hangyeol [Junior])** | Senior - Junior (Lee Changbeom [Senior] - Ma Hangyeol [Junior]) (ch191) |
| **Park Dong <-> Kim Gwangun** | 74 | **Senior - Junior (Kim Gwangun [Senior] - Park Dong [Junior])** | Rival / Konflik (ch069) -> Senior - Junior (Kim Gwangun [Senior] - Park Dong [Junior]) (ch070) |

## 3. Julukan Otomatis yang Berhasil Diverifikasi (Nol Kamus Manual)
| Julukan | Target | Muncul Pertama | Sah Terkunci | Kemurnian | Jamo | Orang ke-3 | Kategori Akhir |
|---|---|---|---:|---:|---:|---:|---|
| **양진** | Yang Jinsu (양진수) | `ch017` | `ch029` | 0.71 (`5/7`) | 1.00 | 10× | Julukan Umum |
| **얼빵이** | Ji Suwon (지수원) | `ch033` | `ch036` | 0.75 (`3/4`) | 0.17 | 19× | Panggilan Khusus dari Seol Hyorim |
| **오노** | Oh Inho (오인호) | `ch011` | `ch078` | 0.83 (`5/6`) | 0.67 | 13× | Julukan Umum |
| **설효** | Seol Hyorim (설효림) | `ch003` | `ch148` | 0.74 (`14/19`) | 1.00 | 80× | Julukan Umum |
| **빡미** | Park Mijin (박미진) | `ch130` | `ch158` | 1.00 (`5/5`) | 1.00 | 5× | Julukan Umum |
| **지수** | Ji Suwon (지수원) | `ch129` | `ch164` | 0.71 (`5/7`) | 1.00 | 4× | Julukan Umum |
| **진경쓰** | Kim Jingyeong (김진경) | `ch012` | `ch168` | 1.00 (`5/5`) | 1.00 | 0× | Julukan Umum |

## 4. Contoh Evolusi Relasi & Sikap Lintas Snapshot
| Titik Baca | Seol Hyorim -> Ji Suwon | Park Dong -> Lee Rina |
|---|---|---|
| `ch005` | Belum cukup interaksi | Belum cukup interaksi |
| `ch016` | [Rival / Konflik] **Ketus / Bermusuhan** (`21` teks, panggilan: 야 [hei / eh (informal sebaya)] (2×)) | [Teman / Kenalan Sebaya] **Akrab & Suka Bercanda** (`10` teks, panggilan: 야 [hei / eh (informal sebaya)] (2×)) |
| `ch055` | [Sahabat Dekat] **Akrab & Suka Bercanda** (`102` teks, panggilan: 너 [kamu (informal)] (8×); 야 [hei / eh (informal sebaya)] (6×); 얼빵이 [julukan terdeteksi] (5×); 니 [lo / kau (kasar informal)] (3×)) | [Rival / Konflik] **Ketus / Bermusuhan** (`32` teks, panggilan: 야 [hei / eh (informal sebaya)] (4×); 리나아/야 [panggilan akrab] (4×); 너 [kamu (informal)] (2×)) |
| `ch074` | [Sahabat Dekat] **Teman Biasa / Netral** (`112` teks, panggilan: 너 [kamu (informal)] (9×); 야 [hei / eh (informal sebaya)] (8×); 얼빵이 [julukan terdeteksi] (5×); 니 [lo / kau (kasar informal)] (3×)) | [Sahabat Dekat] **Teman Biasa / Netral** (`127` teks, panggilan: 야 [hei / eh (informal sebaya)] (10×); 니 [lo / kau (kasar informal)] (5×); 리나아/야 [panggilan akrab] (5×); 너 [kamu (informal)] (2×)) |
| `ch127` | [Gebetan / Cinta Sepihak (Ji Suwon -> Seol Hyorim)] **Teman Biasa / Netral** (`368` teks, panggilan: 너 [kamu (informal)] (30×); 야 [hei / eh (informal sebaya)] (20×); 얼빵이 [julukan terdeteksi] (13×); 니 [lo / kau (kasar informal)] (11×)) | [Berpacaran (Pasangan)] **Gugup / Mengagumi (Suka)** (`414` teks, panggilan: 야 [hei / eh (informal sebaya)] (23×); 니 [lo / kau (kasar informal)] (20×); 너 [kamu (informal)] (13×); 리나아/야 [panggilan akrab] (8×)) |
| `ch144` | [Berpacaran (Pasangan)] **Sungkan / Waspada** (`520` teks, panggilan: 너 [kamu (informal)] (36×); 야 [hei / eh (informal sebaya)] (28×); 얼빵이 [julukan terdeteksi] (18×); 니 [lo / kau (kasar informal)] (16×)) | [Berpacaran (Pasangan)] **Menyukai / Hangat** (`451` teks, panggilan: 야 [hei / eh (informal sebaya)] (26×); 니 [lo / kau (kasar informal)] (21×); 너 [kamu (informal)] (13×); 리나아/야 [panggilan akrab] (8×)) |
| `ch217` | [Berpacaran (Pasangan)] **Akrab & Suka Bercanda** (`891` teks, panggilan: 너 [kamu (informal)] (62×); 야 [hei / eh (informal sebaya)] (39×); 얼빵이 [julukan terdeteksi] (22×); 니 [lo / kau (kasar informal)] (20×)) | [Berpacaran (Pasangan)] **Teman Biasa / Netral** (`690` teks, panggilan: 야 [hei / eh (informal sebaya)] (36×); 너 [kamu (informal)] (24×); 니 [lo / kau (kasar informal)] (24×); 리나아/야 [panggilan akrab] (9×)) |

## 5. Pemakaian untuk Batas Baca Tertentu / Komik Baru
```bash
python glosarium_bertahap.py --sampai ch035
python glosarium_bertahap.py --dialog data_komik_baru.csv --out hasil_baru --sampai ch020
```