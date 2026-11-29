# Uji kelayakan: mengenali jenis peristiwa per adegan (2026-11-16)

Tujuan: apakah classifier kecil bisa mengenali peristiwa (berkelahi, pengakuan/penolakan, jadian) per unit adegan sebagai dasar
ringkasan "ekstraksi peristiwa + templat". 143 adegan dari 28 chapter musim 1 (14 dipilih karena memuat peristiwa inti, 14 acak),
dilabeli oleh Claude dari dialog (BUKAN buta, bukan manusia): C pengakuan 6, R penolakan 2, F berkelahi 20, B putus 1, P jadian 12, N 102.
Evaluasi leave-one-chapter-out. `label_adegan.csv` = label; `hasil.csv` = AP/AUC/presisi@k per kelas dan metode;
`uji_kelayakan.py` = skrip (butuh `sample.csv` unit adegan yang dibuat dari `adegan.unit_chapter`, ch017–ch144; tidak disertakan).
Kesimpulan: pada skala ini classifier tidak lebih baik dari kata kunci; hanya "berkelahi" yang terdeteksi cukup (AP 0,61, presisi@k 0,55).
Di 14 chapter acak (70 adegan) tidak ada satu pun adegan pengakuan/penolakan/putus: peristiwa-peristiwa ini langka (±1 per 100 adegan).
