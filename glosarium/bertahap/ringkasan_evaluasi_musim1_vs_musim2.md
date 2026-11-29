# Evaluasi Uji Pisah Musim (`Musim 1` Tokoh Lama vs `Musim 2` Tokoh Baru)

Tujuan berkas ini adalah menguji konsistensi aturan deteksi relasi sosial & glosarium **tanpa kamus bawaan**:
- **Kelompok Musim 1 (`<= ch144`):** **`122` pasangan** di mana kedua tokoh sudah muncul pada Musim 1.
- **Kelompok Musim 2 (`>= ch145`, simulasi tokoh baru tak terlihat):** **`35` pasangan** yang melibatkan tokoh yang baru debut pada Musim 2 (`An Sihu`, `Ma Hangyeol`, `Woo Beomjun`, `Han Seongok`, `Song Sena`, `Kwon Hyeokju`, `Kim Daseul`, `Lim Jiae`, `Jo Yeongsu`, dll.).

## 1. Perbandingan Distribusi Kategori Relasi (`Musim 1` vs `Musim 2`)
| Kategori Relasi | Musim 1 (Jumlah & %) | Musim 2 Tokoh Baru (Jumlah & %) |
|---|---:|---:|
| Berpacaran (Pasangan) | 2 (1.6%) | 0 (0.0%) |
| Gebetan / Pendekatan | 2 (1.6%) | 0 (0.0%) |
| Kakak-Adik Kandung | 1 (0.8%) | 0 (0.0%) |
| Keluarga (Orang Tua - Anak) | 1 (0.8%) | 3 (8.6%) |
| Mantan Pacar | 1 (0.8%) | 0 (0.0%) |
| Rival / Konflik | 12 (9.8%) | 6 (17.1%) |
| Sahabat Dekat | 32 (26.2%) | 4 (11.4%) |
| Senior - Junior | 14 (11.5%) | 9 (25.7%) |
| Teman / Kenalan Sebaya | 57 (46.7%) | 13 (37.1%) |

## 2. Uji Ekuivalensi Kausal Anti-Spoiler (`ch001..ch035` Penuh vs `--sampai ch035`)
- **Kesamaan identik `linimasa_chapter.csv` (`35` baris awal):** `100% IDENTIK`
- **Kesamaan baris `riwayat_sikap_bertahap.csv` (`<= ch035`):** `494/494` pasangan-chapter cocok tepat (100.0%)
- **Kesamaan label `sikap_terkini`:** `494/494` (100.0%)
- **Kesamaan label `status_relasi_sosial`:** `494/494` (100.0%)

## 3. Seluruh Pasangan Tokoh Baru Musim 2 (`35` Pasangan)
| Tokoh 1 (Debut) | Tokoh 2 (Debut) | Teks | Status Relasi Akhir | Sikap `1 -> 2` | Sikap `2 -> 1` |
|---|---|---:|---|---|---|
| **Seol Minsu's mom** (`ch168`) | **Seol Hyorim** (`ch001`) | 121 | **Orang Tua - Anak** | Akrab & Suka Bercanda | Ketus tapi Peduli (Tsundere / Campur) |
| **Ma Hangyeol** (`ch180`) | **Woo Beomjun** (`ch183`) | 109 | **Sahabat Dekat** | Sungkan / Waspada | Ketus tapi Peduli (Tsundere / Campur) |
| **Seol Minsu** (`ch012`) | **Seol Minsu's mom** (`ch168`) | 96 | **Orang Tua - Anak** | Ketus / Bermusuhan | Akrab & Suka Bercanda |
| **Lee Changbeom** (`ch046`) | **Ma Hangyeol** (`ch180`) | 80 | **Senior - Junior (Lee Changbeom [Senior] - Ma Hangyeol [Junior])** | Teman Biasa / Netral | Hormat tapi Sungkan / Terintimidasi |
| **Ji Suwon** (`ch001`) | **Ma Hangyeol** (`ch180`) | 80 | **Rival / Konflik** | Ketus / Bermusuhan | Tertekan / Kesal Diam-diam |
| **Kwon Hyeokju** (`ch209`) | **Park Mijin** (`ch068`) | 77 | **Sahabat Dekat** | Akrab & Suka Bercanda | Akrab & Suka Bercanda |
| **Park Mijin** (`ch068`) | **Song Sena** (`ch158`) | 70 | **Sahabat Dekat** | Akrab & Suka Bercanda | Akrab & Suka Bercanda |
| **Kim Inseop** (`ch001`) | **Song Sena** (`ch158`) | 69 | **Sahabat Dekat** | Menyukai / Hangat | Akrab & Suka Bercanda |
| **An Sihu** (`ch148`) | **Ji Suwon** (`ch001`) | 61 | **Senior - Junior (Ji Suwon [Senior] - An Sihu [Junior])** | Hormat / Formal | Ketus tapi Peduli (Tsundere / Campur) |
| **Park Dong** (`ch001`) | **Han Seongok** (`ch208`) | 59 | **Teman / Kenalan Sebaya** | Teman Biasa / Netral | Teman Biasa / Netral |
| **Sung Huijun** (`ch019`) | **Ma Hangyeol** (`ch180`) | 47 | **Senior - Junior (Sung Huijun [Senior] - Ma Hangyeol [Junior])** | Ketus / Bermusuhan | Tertekan / Kesal Diam-diam |
| **An Sihu** (`ch148`) | **Ma Hangyeol** (`ch180`) | 46 | **Senior - Junior (Ma Hangyeol [Senior] - An Sihu [Junior])** | Hormat tapi Sungkan / Terintimidasi | Sungkan / Waspada |
| **Kim Daseul** (`ch196`) | **Lee Changbeom** (`ch046`) | 43 | **Teman / Kenalan Sebaya** | Teman Biasa / Netral | Teman Biasa / Netral |
| **An Sihu** (`ch148`) | **Park Dong** (`ch001`) | 35 | **Senior - Junior (Park Dong [Senior] - An Sihu [Junior])** | Hormat tapi Sungkan / Terintimidasi | Ketus / Bermusuhan |
| **Ma Hangyeol** (`ch180`) | **Lim Yongjin** (`ch006`) | 34 | **Rival / Konflik** | Ketus / Bermusuhan | Ketus / Bermusuhan |
| **An Sihu** (`ch148`) | **Jung Hyeonseong** (`ch148`) | 34 | **Rival / Konflik** | Suka Menggoda / Menekan Kasar | Ketus / Bermusuhan |
| **Sung Huijun** (`ch019`) | **Woo Beomjun** (`ch183`) | 32 | **Teman / Kenalan Sebaya** | Teman Biasa / Netral | Akrab & Suka Bercanda |
| **An Sihu** (`ch148`) | **Lim Yongjin** (`ch006`) | 20 | **Senior - Junior (Lim Yongjin [Senior] - An Sihu [Junior])** | Hormat tapi Sungkan / Terintimidasi | Ketus tapi Peduli (Tsundere / Campur) |
| **Hwang Gyu** (`ch148`) | **An Sihu** (`ch148`) | 17 | **Rival / Konflik** | Ketus / Bermusuhan | Ketus / Bermusuhan |
| **Lim Yongjin** (`ch006`) | **Jung Hyeonseong** (`ch148`) | 17 | **Senior - Junior (Lim Yongjin [Senior] - Jung Hyeonseong [Junior])** | Teman Biasa / Netral | Hormat / Formal |
| **Kwon Hyeokju** (`ch209`) | **Kim Inseop** (`ch001`) | 16 | **Teman / Kenalan Sebaya** | Akrab & Suka Bercanda | Akrab & Suka Bercanda |
| **Eunjeong** (`ch214`) | **Kim Saerim** (`ch214`) | 15 | **Teman / Kenalan Sebaya** | Peduli / Mendukung | Teman Biasa / Netral |
| **An Sihu** (`ch148`) | **Kang Hyeok** (`ch006`) | 14 | **Rival / Konflik** | Hormat tapi Sungkan / Terintimidasi | Ketus / Bermusuhan |
| **Song Sena** (`ch158`) | **Kim Jingyeong** (`ch004`) | 14 | **Teman / Kenalan Sebaya** | Teman Biasa / Netral | Teman Biasa / Netral |
| **Ma Hangyeol** (`ch180`) | **Seol Hyorim** (`ch001`) | 13 | **Teman / Kenalan Sebaya** | Menyukai / Hangat | Teman Biasa / Netral |
| **Ji Suwon** (`ch001`) | **Woo Beomjun** (`ch183`) | 13 | **Rival / Konflik** | Teman Biasa / Netral | Ketus / Bermusuhan |
| **Lim Jiae** (`ch214`) | **Lee Rina** (`ch004`) | 13 | **Senior - Junior (Lee Rina [Senior] - Lim Jiae [Junior])** | Hormat / Formal | Hormat tapi Sungkan / Terintimidasi |
| **Ma Hangyeol** (`ch180`) | **Park Dong** (`ch001`) | 12 | **Teman / Kenalan Sebaya** | Akrab & Suka Bercanda | Hormat / Formal |
| **Han Seongok** (`ch208`) | **Kim Saerim** (`ch214`) | 11 | **Teman / Kenalan Sebaya** | Peduli / Mendukung | Teman Biasa / Netral |
| **Jo Yeongsu** (`ch214`) | **Lee Rina** (`ch004`) | 11 | **Senior - Junior (Lee Rina [Senior] - Jo Yeongsu [Junior])** | Hormat & Hangat (Junior ke Senior) | Hormat tapi Sungkan / Terintimidasi |
| **Seol Minsu** (`ch012`) | **Seol Minsu's dad** (`ch173`) | 10 | **Orang Tua - Anak** | Teman Biasa / Netral | - |
| **Jung Hyeonseong** (`ch148`) | **Hwang Gyu** (`ch148`) | 10 | **Teman / Kenalan Sebaya** | Teman Biasa / Netral | Akrab & Suka Bercanda |
| **Kang Hyeok** (`ch006`) | **Bae Sangeon** (`ch160`) | 8 | **Teman / Kenalan Sebaya** | Suka Menggoda / Menekan Kasar | Teman Biasa / Netral |
| **Kang Hyeok** (`ch006`) | **Jung Hyeonseong** (`ch148`) | 8 | **Teman / Kenalan Sebaya** | Akrab & Suka Bercanda | Akrab & Suka Bercanda |
| **Kim Inseop** (`ch001`) | **An Sihu** (`ch148`) | 8 | **Teman / Kenalan Sebaya** | Ketus tapi Peduli (Tsundere / Campur) | Hormat tapi Sungkan / Terintimidasi |

## 4. 25 Pasangan Teratas Tokoh Musim 1
| Tokoh 1 (Debut) | Tokoh 2 (Debut) | Teks | Status Relasi Akhir | Sikap `1 -> 2` | Sikap `2 -> 1` |
|---|---|---:|---|---|---|
| **Ji Suwon** (`ch001`) | **Seol Hyorim** (`ch001`) | 1911 | **Berpacaran (Pasangan)** | Peduli / Mendukung | Akrab & Suka Bercanda |
| **Park Dong** (`ch001`) | **Lee Rina** (`ch004`) | 1301 | **Berpacaran (Pasangan)** | Teman Biasa / Netral | Peduli / Mendukung |
| **Park Dong** (`ch001`) | **Ji Suwon** (`ch001`) | 1101 | **Sahabat Dekat** | Teman Biasa / Netral | Menyukai / Hangat |
| **Lee Rina** (`ch004`) | **Seol Hyorim** (`ch001`) | 799 | **Sahabat Dekat** | Teman Biasa / Netral | Ketus / Bermusuhan |
| **Park Dong** (`ch001`) | **Yang Jinsu** (`ch001`) | 446 | **Rival / Konflik** | Ketus / Bermusuhan | Ketus / Bermusuhan |
| **Kim Inseop** (`ch001`) | **Ji Suwon** (`ch001`) | 439 | **Sahabat Dekat** | Teman Biasa / Netral | Akrab & Suka Bercanda |
| **Choi Giryang** (`ch065`) | **Seol Hyorim** (`ch001`) | 432 | **Gebetan / Cinta Sepihak (Choi Giryang -> Seol Hyorim)** | Sungkan / Waspada | Ketus / Bermusuhan |
| **Kim Inseop** (`ch001`) | **Park Mijin** (`ch068`) | 420 | **Sahabat Dekat** | Akrab & Suka Bercanda | Teman Biasa / Netral |
| **Park Dong** (`ch001`) | **Seol Hyorim** (`ch001`) | 420 | **Sahabat Dekat** | Teman Biasa / Netral | Ketus / Bermusuhan |
| **Ji Suwon** (`ch001`) | **Lee Rina** (`ch004`) | 333 | **Sahabat Dekat** | Akrab & Suka Bercanda | Akrab & Suka Bercanda |
| **Seol Hyorim** (`ch001`) | **Seol Minsu** (`ch012`) | 309 | **Kakak-Adik Kandung (Seol Minsu [Kakak] - Seol Hyorim [Adik])** | Ketus / Bermusuhan | Peduli / Mendukung |
| **Seol Hyorim** (`ch001`) | **Kim Jingyeong** (`ch004`) | 275 | **Sahabat Dekat** | Akrab & Suka Bercanda | Teman Biasa / Netral |
| **Lee Rina** (`ch004`) | **Kim Jingyeong** (`ch004`) | 249 | **Sahabat Dekat** | Teman Biasa / Netral | Akrab & Suka Bercanda |
| **Ji Suwon** (`ch001`) | **Yang Jinsu** (`ch001`) | 245 | **Sahabat Dekat** | Teman Biasa / Netral | Akrab & Suka Bercanda |
| **Park Dong** (`ch001`) | **Kim Inseop** (`ch001`) | 230 | **Sahabat Dekat** | Teman Biasa / Netral | Akrab & Suka Bercanda |
| **Park Dong** (`ch001`) | **Lee Daegyu** (`ch012`) | 227 | **Sahabat Dekat** | Suka Menggoda / Menekan Kasar | Teman Biasa / Netral |
| **Ji Suwon** (`ch001`) | **Lee Junhyeon** (`ch001`) | 206 | **Sahabat Dekat** | Sopan & Peduli | Teman Biasa / Netral |
| **Won Suji** (`ch127`) | **Ji Suwon** (`ch001`) | 204 | **Sahabat Dekat** | Teman Biasa / Netral | Akrab & Suka Bercanda |
| **Park Dong** (`ch001`) | **Sung Huijun** (`ch019`) | 192 | **Sahabat Dekat** | Akrab & Suka Bercanda | Suka Menggoda / Menekan Kasar |
| **Park Mijin** (`ch068`) | **Seol Hyorim** (`ch001`) | 181 | **Sahabat Dekat** | Akrab & Suka Bercanda | Ketus / Bermusuhan |
| **Kim Gwangun** (`ch056`) | **Ha Ian** (`ch057`) | 156 | **Senior - Junior (Kim Gwangun [Senior] - Ha Ian [Junior])** | Akrab & Suka Bercanda | Hormat tapi Sungkan / Terintimidasi |
| **Seol Hyorim** (`ch001`) | **Yang Jinsu** (`ch001`) | 155 | **Sahabat Dekat** | Suka Menggoda / Menekan Kasar | Gugup / Mengagumi (Suka) |
| **Lee Junhyeon** (`ch001`) | **Kim Inseop** (`ch001`) | 154 | **Rival / Konflik** | Ketus / Bermusuhan | Ketus / Bermusuhan |
| **Kim Gwangun** (`ch056`) | **Lee Rina** (`ch004`) | 152 | **Mantan Pacar** | Gugup / Mengagumi (Suka) | Gugup / Mengagumi (Suka) |
| **Hong Aera** (`ch057`) | **Choi Giryang** (`ch065`) | 147 | **Senior - Junior (Choi Giryang [Senior] - Hong Aera [Junior])** | Teman Biasa / Netral | Menyukai / Hangat |

## 5. Cara Mengisi Lembar Audit Manual
Buka [lembar_evaluasi_musim1_vs_musim2.csv](lembar_evaluasi_musim1_vs_musim2.csv) (`74` baris), lalu isi kolom `penilaian_manusia` dengan:
- `B` = Benar
- `T` = Jenis relasi benar tapi terlalu lambat / sempat keliru
- `S` = Salah