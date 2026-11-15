"""
penilaian_manusia.py — lembar penilaian manusia untuk ringkasan chapter set uji, lalu menghitung hasilnya.

  python penilaian_manusia.py buat                 # evaluasi_manusia/lembar_penilaian.xlsx + kunci.csv
  python penilaian_manusia.py hitung               # baca lembar yang sudah diisi -> evaluasi_manusia/hasil_*.csv
  python penilaian_manusia.py hitung --lembar a.xlsx b.xlsx   # dua penilai: hasil per penilai + kesepakatan (kappa)
  python penilaian_manusia.py isi --dari nilai.csv --ke salinan.xlsx   # isi salinan lembar dari CSV (mis. penilaian LLM)

Yang dinilai, per chapter set uji (26 chapter; ringkasan/metrik.csv kolom set == "uji"):
  A, B  dua ringkasan abstraktif, kobart_ft (fine-tune) dan kobart (dasar). Urutannya diacak per chapter (seed tetap)
        supaya penilai tidak tahu mana yang hasil fine-tune. Tiap kalimat dicek: Benar / Sebagian salah / Salah /
        Tak bermakna / Tidak yakin.
  C     mmr_kw (ekstraktif: kutipan balon asli). Bentuknya jelas berbeda sehingga tidak disamarkan, dan isinya kutipan
        sehingga tidak dicek per kalimat; hanya dinilai keseluruhan.
  Semua (A, B, C): Cakupan 1-5, Keterbacaan 1-5, Peringkat 1-3 (1 = paling membantu memahami chapter).
Terjemahan Indonesia: evaluasi_manusia/terjemahan_id.csv, ditulis Claude secara harfiah; kesalahan model sengaja tidak
dibetulkan. Kunci A/B: evaluasi_manusia/kunci.csv (jangan dibuka penilai sebelum selesai).
Petunjuk panel: 3 balon chapter itu yang embedding-nya paling mirip dengan kalimat (jhgan/ko-sroberta-multitask).
"""
import argparse, csv, math, os, random, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
os.chdir(Path(__file__).resolve().parent)  # semua path relatif terhadap folder repo, dari mana pun dijalankan
D = Path("evaluasi_manusia")
LEMBAR, KUNCI, TERJ = D / "lembar_penilaian.xlsx", D / "kunci.csv", D / "terjemahan_id.csv"
ABS, EKS = ("kobart_ft", "kobart"), "mmr_kw"
NILAI = ["Benar", "Sebagian salah", "Salah", "Tak bermakna", "Tidak yakin"]
JENIS = ["Tokoh tertukar", "Kejadian dikarang", "Hubungan/alasan salah", "Nama tidak dikenal", "Salinan dialog", "Lainnya"]
BOBOT = {"Benar": 1.0, "Sebagian salah": 0.5, "Salah": 0.0, "Tak bermakna": 0.0}  # "Tidak yakin" tidak dihitung
SEED = 20261107


def butir(metode, c):
    """daftar butir ringkasan dari ringkasan/<metode>/<c>.md (baris lanjutan digabung ke butir sebelumnya)."""
    out = []
    for ln in (Path("ringkasan") / metode / f"{c}.md").read_text(encoding="utf-8").splitlines()[1:]:
        if ln.startswith("- "):
            out.append(ln[2:])
        elif ln.strip() and out:
            out[-1] += "\n" + ln
    return out


def chapter_uji():
    M = pd.read_csv("ringkasan/metrik.csv", encoding="utf-8-sig")
    return sorted(M[(M.tingkat == "chapter") & (M.set == "uji")].nama.unique())


def nama_id(sp):
    if sp == "Unknown":
        return "Tak diketahui"
    if sp == "Narration":
        return "Narasi"
    m = re.fullmatch(r"(.+)'s (mom|dad)", sp)
    return (("Ibu " if m.group(2) == "mom" else "Ayah ") + m.group(1)) if m else sp


# ------------------------------------------------------------------ buat
def buat(a):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation
    from sentence_transformers import SentenceTransformer

    if LEMBAR.exists() and not a.timpa:
        sys.exit(f"{LEMBAR} sudah ada (mungkin sudah diisi). Pakai --timpa kalau memang ingin membuat ulang.")
    chs = chapter_uji()
    T = {(r["chapter"], r["metode"], int(r["no"])): r["teks_id"] for r in csv.DictReader(open(TERJ, encoding="utf-8-sig"))}
    ACU = {r["nama"]: r["ringkasan_id"] for r in csv.DictReader(open("acuan/ringkasan_acuan.csv", encoding="utf-8-sig"))}
    df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan")
    df = df[df.tipe.isin(["ucapan", "pikiran", "narasi", "tulisan"]) & ~df.pembicara.isin(["SFX", "Komik dalam komik"])]
    df["teks"] = df.teks.astype(str)
    st = SentenceTransformer("jhgan/ko-sroberta-multitask")
    rng = random.Random(SEED)
    # seimbang: kobart_ft menjadi A di separuh chapter dan B di separuh lainnya, chapter mana yang diacak
    pertama = [ABS[i % 2] for i in range(len(chs))]; rng.shuffle(pertama)

    F = lambda **k: Font(name="Arial", size=k.pop("size", 10), **k)
    WRAP = Alignment(wrap_text=True, vertical="top")
    KUNING = PatternFill("solid", fgColor="FFF2CC")
    ABU = PatternFill("solid", fgColor="F2F2F2")
    KEPALA = PatternFill("solid", fgColor="D9E1F2")
    garis = Side(style="thin", color="BFBFBF"); KOTAK = Border(left=garis, right=garis, top=garis, bottom=garis)
    LEBAR = {"A": 4, "B": 10, "C": 5, "D": 62, "E": 44, "F": 12, "G": 16, "H": 22, "I": 30}

    def tinggi(*pasangan):
        """perkiraan tinggi baris dari (teks, lebar kolom, faktor lebar huruf) - Hangul kira-kira 1,8x huruf Latin."""
        n = 1
        for t, w, f in pasangan:
            n = max(n, sum(max(1, math.ceil(len(b) * f / max(w - 1, 1))) for b in str(t or "").split("\n")))
        return 13.5 * n + 3

    def tulis(ws, r, c, v, font=None, fill=None, link=None, border=True):
        cell = ws.cell(row=r, column=c, value=v)
        cell.font = font or F(); cell.alignment = WRAP
        if fill:
            cell.fill = fill
        if border:
            cell.border = KOTAK
        if link:
            cell.hyperlink = link; cell.font = F(color="0563C1", underline="single")
        return cell

    wb = Workbook()
    P = wb.active; P.title = "Petunjuk"
    petunjuk(P, F, WRAP, KUNING, KEPALA, KOTAK, tulis)
    kunci, n_kal = [], 0
    for c, p1 in zip(chs, pertama):
        peta = {"A": p1, "B": ABS[1] if p1 == ABS[0] else ABS[0], "C": EKS}
        kunci.append({"chapter": c, **peta})
        d = df[df.chapter == c].reset_index(drop=True)
        E = st.encode(d.teks.tolist(), normalize_embeddings=True, show_progress_bar=False)
        n_panel = len(list((Path("panels") / c).glob("*.jpg")))

        ws = wb.create_sheet(c)
        for k, w in LEBAR.items():
            ws.column_dimensions[k].width = w
        ws.column_dimensions["A"].hidden = True
        tulis(ws, 1, 2, f"{c} — lembar penilaian", F(size=14, bold=True), border=False)
        tulis(ws, 2, 2, f"Buka panel chapter ini: folder panels\\{c} ({n_panel} gambar)", border=False,
              link=f"..\\panels\\{c}")
        ws.merge_cells("B2:E2")
        tulis(ws, 3, 2, "Ringkasan acuan (bantuan membaca; ditulis Claude, bisa juga salah — cek panel bila ragu):",
              F(bold=True), border=False)
        ws.merge_cells("B3:I3")
        tulis(ws, 4, 2, ACU.get(c, "(tidak ada acuan)"), F(italic=True), fill=ABU)
        ws.merge_cells("B4:I4"); ws.row_dimensions[4].height = tinggi((ACU.get(c, ""), 195, 1.0))

        r = 6
        tulis(ws, r, 2, "Bagian 1 — Cek fakta tiap kalimat Ringkasan A dan B (isi kolom kuning)", F(size=11, bold=True), border=False)
        r += 1
        for j, h in enumerate(["Ringkasan", "No", "Kalimat (terjemahan Indonesia)", "Kalimat asli (Korea)",
                               "Petunjuk panel", "Penilaian", "Jenis kesalahan (opsional)", "Catatan (opsional)"], start=2):
            tulis(ws, r, j, h, F(bold=True), fill=KEPALA)
        dv_n = DataValidation(type="list", formula1='"' + ",".join(NILAI) + '"', allow_blank=True,
                              errorTitle="Pilihan tidak dikenal", error="Pilih salah satu dari daftar.")
        dv_j = DataValidation(type="list", formula1='"' + ",".join(JENIS) + '"', allow_blank=True,
                              errorTitle="Pilihan tidak dikenal", error="Pilih salah satu dari daftar.")
        dv_s = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True, error="Isi angka 1 sampai 5.")
        dv_p = DataValidation(type="list", formula1='"1,2,3"', allow_blank=True, error="Isi angka 1, 2, atau 3.")
        for dv in (dv_n, dv_j, dv_s, dv_p):
            ws.add_data_validation(dv)
        for huruf in ("A", "B"):
            m = peta[huruf]; isi = butir(m, c)
            Q = st.encode(isi, normalize_embeddings=True, show_progress_bar=False)
            for i, (ko, q) in enumerate(zip(isi, Q), 1):
                if (c, m, i) not in T:
                    sys.exit(f"terjemahan tidak ada: {c} {m} {i}")
                r += 1; n_kal += 1
                top = np.argsort(-(E @ q))[:3]
                pn = sorted({int(re.search(r"panel_(\d+)", d.bubble_id[t]).group(1)) for t in top})
                band = ABU if huruf == "B" else None
                ws.cell(row=r, column=1, value=f"K|{c}|{huruf}|{i}")
                tulis(ws, r, 2, huruf, F(bold=True), fill=band); tulis(ws, r, 3, i, fill=band)
                tulis(ws, r, 4, T[(c, m, i)], fill=band); tulis(ws, r, 5, ko, F(size=9, color="595959"), fill=band)
                tulis(ws, r, 6, ", ".join(map(str, pn)), link=f"..\\panels\\{c}\\panel_{pn[0]:03d}.jpg")
                for j in (7, 8, 9):
                    tulis(ws, r, j, None, fill=KUNING)
                dv_n.add(f"G{r}"); dv_j.add(f"H{r}")
                ws.row_dimensions[r].height = tinggi((T[(c, m, i)], LEBAR["D"], 1.0), (ko, LEBAR["E"] * 1.1, 1.8))
            n_abs = len(isi)
            if n_abs != sum(1 for k in T if k[:2] == (c, m)):
                sys.exit(f"jumlah kalimat {c} {m} ({n_abs}) tidak sama dengan terjemahan")

        r += 2
        tulis(ws, r, 2, "Bagian 2 — Ringkasan C: kutipan balon asli yang dipilih komputer (tidak perlu dicek per kalimat)",
              F(size=11, bold=True), border=False)
        r += 1
        for j, h in enumerate(["Ringkasan", "No", "Kutipan (terjemahan Indonesia)", "Kutipan asli (Korea)", "Panel"], start=2):
            tulis(ws, r, j, h, F(bold=True), fill=KEPALA)
        for i, b in enumerate(butir(EKS, c), 1):
            mm = re.match(r"\*\*(.+?)\*\* \((\w+)\): (.*?)\s+`(\S+)`\s*$", b, re.S)
            sp, tipe, ko, bid = mm.groups()
            pnl = int(re.search(r"panel_(\d+)", bid).group(1))
            r += 1
            ws.cell(row=r, column=1, value=f"Q|{c}|C|{i}")
            label = f"{nama_id(sp)} ({tipe}): {T[(c, EKS, i)]}"
            tulis(ws, r, 2, "C", F(bold=True)); tulis(ws, r, 3, i); tulis(ws, r, 4, label)
            tulis(ws, r, 5, ko, F(size=9, color="595959"))
            tulis(ws, r, 6, f"panel {pnl}", link=f"..\\panels\\{c}\\panel_{pnl:03d}.jpg")
            ws.row_dimensions[r].height = tinggi((label, LEBAR["D"], 1.0), (ko, LEBAR["E"] * 1.1, 1.8))

        r += 2
        tulis(ws, r, 2, "Bagian 3 — Nilai keseluruhan (isi setelah membaca A, B, dan C; lihat Petunjuk untuk arti angka)",
              F(size=11, bold=True), border=False)
        r += 1
        for j, h in [(2, "Ringkasan"), (4, "Komentar singkat (opsional)"), (7, "Cakupan (1–5)"),
                     (8, "Keterbacaan (1–5)"), (9, "Peringkat (1–3)")]:
            tulis(ws, r, j, h, F(bold=True), fill=KEPALA)
        for huruf in ("A", "B", "C"):
            r += 1
            ws.cell(row=r, column=1, value=f"S|{c}|{huruf}")
            tulis(ws, r, 2, huruf, F(bold=True))
            for j in (4, 7, 8, 9):
                tulis(ws, r, j, None, fill=KUNING)
            ws.merge_cells(start_row=r, start_column=4, end_row=r, end_column=6)
            dv_s.add(f"G{r}"); dv_s.add(f"H{r}"); dv_p.add(f"I{r}")
            ws.row_dimensions[r].height = 30
        ws.sheet_view.zoomScale = 100

    D.mkdir(exist_ok=True)
    wb.save(LEMBAR)
    pd.DataFrame(kunci).to_csv(KUNCI, index=False, encoding="utf-8-sig")
    print(f"{LEMBAR}: {len(chs)} chapter, {n_kal} kalimat abstraktif (A/B) untuk dicek; kunci -> {KUNCI}")


def petunjuk(P, F, WRAP, KUNING, KEPALA, KOTAK, tulis):
    P.column_dimensions["A"].width = 3
    for k, w in {"B": 10, "C": 5, "D": 62, "E": 16, "F": 22, "G": 46}.items():
        P.column_dimensions[k].width = w
    teks = [
        ("Lembar penilaian manusia — ringkasan otomatis Byeolisam (26 chapter set uji)", F(size=14, bold=True)),
        ("Tujuan: memeriksa apakah isi ringkasan otomatis BENAR sesuai cerita, dan seberapa membantu ringkasan itu. "
         "Skor otomatis (ROUGE, kemiripan embedding) tidak bisa membedakan kalimat yang benar dari kalimat yang terdengar "
         "benar tetapi salah fakta; penilaian ini mengisi kekurangan itu.", None),
        ("Isi setiap lembar chapter (tab ch020 sampai ch210)", F(size=11, bold=True)),
        ("• Ringkasan A dan B: dua ringkasan buatan dua model yang berbeda. Urutannya DIACAK per chapter, jadi A di satu "
         "chapter bisa model yang berbeda dengan A di chapter lain. Jangan menebak model mana; nilai apa adanya.", None),
        ("• Ringkasan C: kutipan balon asli yang dipilih komputer (bukan kalimat buatan). Tidak perlu dicek per kalimat.", None),
        ("• Ringkasan acuan di bagian atas hanya bantuan membaca. Acuan itu ditulis Claude dan juga bisa salah; kalau "
         "acuan bertentangan dengan panel, yang benar adalah panel (tulis di Catatan).", None),
        ("Cara mengisi — HANYA sel berwarna kuning", F(size=11, bold=True)),
        ("1. Baca ringkasan acuan supaya tahu garis besar chapter.", None),
        ("2. Bagian 1: untuk setiap kalimat A dan B, pilih Penilaian dari daftar (klik sel kuning, lalu panah kecil). "
         "Kalau ragu, klik angka di kolom 'Petunjuk panel' untuk membuka panel yang paling mirip menurut komputer "
         "(bisa meleset), atau buka seluruh folder panel lewat tautan di baris 2.", None),
        ("3. Bagian 2: baca kutipan C.", None),
        ("4. Bagian 3: beri nilai keseluruhan untuk A, B, dan C.", None),
        ("5. Simpan (Ctrl+S) dengan nama file yang sama. Tidak harus selesai sekaligus; kerjakan per chapter.", None),
        ("Jangan membuka file lain di folder evaluasi_manusia (kunci.csv, terjemahan_id.csv) sampai selesai, karena "
         "file itu memberi tahu model mana A dan B.", F(bold=True, color="C00000")),
        ("Arti Penilaian (Bagian 1)", F(size=11, bold=True)),
        ("• Benar — seluruh isi kalimat sesuai chapter: siapa, melakukan/berkata apa, kepada siapa.", None),
        ("• Sebagian salah — sebagian benar, tetapi minimal satu detail salah (mis. yang berbicara tertukar).", None),
        ("• Salah — inti kalimat tidak terjadi, terbalik, atau dikarang.", None),
        ("• Tak bermakna — kalimat rusak atau tidak bisa dipahami, sehingga tidak bisa dinilai benar atau salah.", None),
        ("• Tidak yakin — kamu tidak bisa memastikan (mis. tidak menemukannya di panel). Kalimat ini tidak dihitung.", None),
        ("Kalimat yang hanya menyalin dialog ('Nama: ...'): nilai Benar bila pembicara dan isinya benar, lalu pilih "
         "jenis 'Salinan dialog'. Kata dalam kurung seperti (dia), (seseorang) menandai subjek/objek yang tidak disebut "
         "di kalimat Korea; nilai hanya bagian yang disebut, jangan anggap salah karena tidak jelas siapa.", None),
        ("Jenis kesalahan (opsional, untuk Sebagian salah / Salah): Tokoh tertukar · Kejadian dikarang · Hubungan/alasan "
         "salah (mis. sebab-akibat atau siapa suka siapa) · Nama tidak dikenal (nama yang tidak ada di cerita) · "
         "Salinan dialog · Lainnya.", None),
        ("Arti angka (Bagian 3)", F(size=11, bold=True)),
        ("• Cakupan: 5 = hampir semua kejadian penting chapter tersampaikan dengan benar · 4 = sebagian besar · "
         "3 = kira-kira setengah · 2 = sedikit · 1 = hampir tidak ada. Informasi yang salah tidak dihitung sebagai tercakup.", None),
        ("• Keterbacaan: 5 = runtut dan jelas · 3 = bisa diikuti tetapi melompat-lompat atau ada kalimat janggal · "
         "1 = membingungkan. Nilai ini terlepas dari benar/salahnya isi.", None),
        ("• Peringkat: 1 = paling membantu memahami chapter, 3 = paling tidak membantu. Usahakan tidak ada peringkat kembar.", None),
        ("Tentang terjemahan", F(size=11, bold=True)),
        ("Kalimat diterjemahkan Claude secara harfiah. Kesalahan model (nama salah, kalimat rusak, pengulangan) sengaja "
         "TIDAK dibetulkan. Teks dalam [ct: ...] adalah catatan penerjemah. Nama panggilan dibiarkan apa adanya "
         "(mis. Seolhyo, Jisyun, Ono, Eolppang). Kalau terjemahan terasa meragukan, tulis di Catatan.", None),
        ("Setelah selesai: jalankan  python penilaian_manusia.py hitung  (atau minta Claude) untuk membuka kunci dan "
         "menghitung hasil. Minimal ~10 chapter supaya uji statistik berarti; ke-26 chapter lebih baik.", None),
    ]
    r = 1
    for t, f in teks:
        tulis(P, r, 2, t, f, border=False); P.merge_cells(start_row=r, start_column=2, end_row=r, end_column=7)
        P.row_dimensions[r].height = 13.5 * max(1, math.ceil(len(t) / 150)) + (8 if f is not None else 3)
        r += 1
    r += 1
    tulis(P, r, 2, "Contoh pengisian (kalimat dari ch012 — chapter yang TIDAK ikut dinilai)", F(size=11, bold=True), border=False)
    P.merge_cells(start_row=r, start_column=2, end_row=r, end_column=7)
    r += 1
    for j, h in enumerate(["Ringkasan", "No", "Kalimat (terjemahan Indonesia)", "Penilaian", "Jenis kesalahan", "Catatan"], start=2):
        tulis(P, r, j, h, F(bold=True), fill=KEPALA)
    contoh = [
        ("A", 1, "Seol Minsu memberi Seol Hyorim uang saku untuk ke Latte World, tetapi mengancam akan menghabisi cowok "
         "yang ikut.", "Benar", "", "panel 1–9"),
        ("A", 2, "Ketika Seol Hyorim memutuskan pergi ke Latte World, Seol Minsu memberi uang saku sambil bilang uangnya "
         "kurang untuk main, dan Seol Hyorim menjawab ibu juga menyuruhnya pergi.", "Sebagian salah", "Tokoh tertukar",
         "yang bilang 'kurang untuk main' Hyorim sendiri, bukan Minsu (panel 5)"),
        ("A", 3, "Ji Suwon menyarankan memakai mantel duffle, dan Lee Junhyeon bilang 'seolah pernah ngobrol dengan cewek'.",
         "Salah", "Tokoh tertukar", "Junhyeon yang menyuruh Suwon berhenti memakai mantel duffle; kalimat soal cewek "
         "diucapkan Suwon (panel 33–35)"),
    ]
    for row in contoh:
        r += 1
        for j, v in enumerate(row, start=2):
            tulis(P, r, j, v, fill=KUNING if j >= 5 else None)
        P.row_dimensions[r].height = 13.5 * max(math.ceil(len(row[2]) / 60), math.ceil(len(row[5]) / 44), 1) + 3
    r += 2
    for j, h in enumerate(["Ringkasan", "", "Komentar singkat", "Cakupan", "Keterbacaan", "Peringkat"], start=2):
        tulis(P, r, j, h, F(bold=True), fill=KEPALA)
    r += 1
    for j, v in enumerate(["A", "", "kejadian utama ada, tapi pembicara sering tertukar", 3, 2, 2], start=2):
        tulis(P, r, j, v, fill=KUNING if j >= 4 else None)


# ------------------------------------------------------------------ hitung
def baca(path):
    from openpyxl import load_workbook
    wb = load_workbook(path, data_only=True)
    K, S = [], []
    teks = lambda v: str(v).strip() if v not in (None, "") else ""

    def angka(v):
        try:
            return float(str(v).strip().replace(",", "."))
        except ValueError:
            return np.nan

    for ws in wb.worksheets:
        for row in ws.iter_rows(min_col=1, max_col=9, values_only=True):
            key = row[0]
            if not isinstance(key, str) or "|" not in key:
                continue
            p = key.split("|")
            if p[0] == "K":
                K.append({"chapter": p[1], "ringkasan": p[2], "no": int(p[3]), "nilai": teks(row[6]),
                          "jenis": teks(row[7]), "catatan": teks(row[8])})
            elif p[0] == "S":
                S.append({"chapter": p[1], "ringkasan": p[2], "komentar": teks(row[3]), "cakupan": angka(row[6]),
                          "keterbacaan": angka(row[7]), "peringkat": angka(row[8])})
    return pd.DataFrame(K), pd.DataFrame(S)


def wilcoxon_holm(baris):
    from scipy.stats import wilcoxon
    for b in baris:
        d = b.pop("_x") - b.pop("_y")
        b["p"] = wilcoxon(d).pvalue if len(d) >= 5 and (d != 0).any() else np.nan
    sah = sorted([b for b in baris if not np.isnan(b["p"])], key=lambda b: b["p"])
    maks = 0.0
    for r, b in enumerate(sah):
        maks = max(maks, min(1.0, (len(sah) - r) * b["p"])); b["p_holm"] = maks
    for b in baris:
        b.setdefault("p_holm", np.nan); b["nyata"] = bool(b["p_holm"] < 0.05)
    return pd.DataFrame(baris)


def hitung(a):
    kunci = pd.read_csv(KUNCI, encoding="utf-8-sig").set_index("chapter")
    semua = []
    for path in a.lembar:
        K, S = baca(path)
        if K.empty:
            sys.exit(f"{path}: tidak ada baris penilaian (kolom A tersembunyi berisi kunci baris; jangan dihapus)")
        K["metode"] = [kunci.loc[c, h] for c, h in zip(K.chapter, K.ringkasan)]
        S["metode"] = [kunci.loc[c, h] for c, h in zip(S.chapter, S.ringkasan)]
        aneh = K[(K.nilai != "") & ~K.nilai.isin(NILAI)]
        if len(aneh):
            print(f"peringatan: {len(aneh)} isian Penilaian tidak dikenal, diabaikan:", aneh.nilai.unique()[:5])
        K.loc[~K.nilai.isin(NILAI), "nilai"] = ""
        terisi = K.nilai != ""
        lengkap_k = K.groupby("chapter").nilai.apply(lambda s: (s != "").all())
        lengkap_s = S.groupby("chapter")[["cakupan", "keterbacaan", "peringkat"]].apply(lambda x: x.notna().all().all())
        lengkap = sorted(set(lengkap_k[lengkap_k].index) & set(lengkap_s[lengkap_s].index))
        print(f"\n== {path} ==\nkalimat dinilai {terisi.sum()}/{len(K)}; chapter lengkap {len(lengkap)}/{K.chapter.nunique()}")
        tag = Path(path).stem
        K.assign(penilai=tag).to_csv(D / f"hasil_kalimat_{tag}.csv", index=False, encoding="utf-8-sig")
        if not lengkap:
            print("(belum ada chapter yang lengkap; hasil dihitung setelah minimal satu chapter terisi penuh)")
            semua.append((tag, K)); continue
        Kl, Sl = K[K.chapter.isin(lengkap)], S[S.chapter.isin(lengkap)]

        # proporsi label per metode (kalimat 'Tidak yakin' tidak dihitung)
        dihitung = Kl[Kl.nilai.isin(BOBOT)]
        prop = pd.crosstab(dihitung.metode, dihitung.nilai, normalize="index").reindex(columns=list(BOBOT), fill_value=0)
        prop["n_kalimat"] = dihitung.groupby("metode").size()
        prop["tidak_yakin"] = Kl[Kl.nilai == "Tidak yakin"].groupby("metode").size().reindex(prop.index, fill_value=0)
        # skor fakta per chapter: rata-rata bobot (Benar 1, Sebagian 0,5, Salah/Tak bermakna 0)
        fak = dihitung.assign(b=dihitung.nilai.map(BOBOT)).groupby(["chapter", "metode"]).b.mean().unstack()
        sk = Sl.pivot_table(index="chapter", columns="metode", values=["cakupan", "keterbacaan", "peringkat"])
        ring = pd.DataFrame({
            "skor_fakta": fak.mean(),
            "cakupan": sk["cakupan"].mean(), "keterbacaan": sk["keterbacaan"].mean(), "peringkat": sk["peringkat"].mean(),
            "peringkat_1": (sk["peringkat"] == 1).sum()}).reindex(list(ABS) + [EKS])
        print("\nproporsi label kalimat (set chapter lengkap):"); print(prop.round(3).to_string())
        print("\nrata-rata per metode (skor_fakta 0-1; cakupan/keterbacaan 1-5; peringkat 1 = terbaik):")
        print(ring.round(3).to_string())

        uji = []
        f = fak.dropna(subset=list(ABS))
        uji.append({"ukuran": "skor_fakta", "a": ABS[0], "b": ABS[1], "n": len(f), "rata_a": f[ABS[0]].mean(),
                    "rata_b": f[ABS[1]].mean(), "_x": f[ABS[0]].values, "_y": f[ABS[1]].values})
        for v in ("cakupan", "keterbacaan", "peringkat"):
            for x, y in ((ABS[0], ABS[1]), (ABS[0], EKS), (ABS[1], EKS)):
                w = sk[v][[x, y]].dropna()
                uji.append({"ukuran": v, "a": x, "b": y, "n": len(w), "rata_a": w[x].mean(), "rata_b": w[y].mean(),
                            "_x": w[x].values, "_y": w[y].values})
        U = wilcoxon_holm(uji)
        print("\nuji Wilcoxon berpasangan per chapter (koreksi Holm; peringkat: lebih kecil = lebih baik):")
        print(U.round(4).to_string(index=False))
        prop.round(4).to_csv(D / f"hasil_label_{tag}.csv", encoding="utf-8-sig")
        ring.round(4).to_csv(D / f"hasil_ringkas_{tag}.csv", encoding="utf-8-sig")
        U.round(4).to_csv(D / f"hasil_uji_{tag}.csv", index=False, encoding="utf-8-sig")
        semua.append((tag, K))

    if len(semua) == 2:
        from sklearn.metrics import cohen_kappa_score
        (t1, k1), (t2, k2) = semua
        g = k1.merge(k2, on=["chapter", "ringkasan", "no"], suffixes=("_1", "_2"))
        g = g[g.nilai_1.isin(BOBOT) & g.nilai_2.isin(BOBOT)]
        if len(g):
            kap = cohen_kappa_score(g.nilai_1, g.nilai_2)
            print(f"\nkesepakatan {t1} vs {t2}: {len(g)} kalimat, setuju {(g.nilai_1 == g.nilai_2).mean():.1%}, "
                  f"Cohen's kappa {kap:.3f}")


# ------------------------------------------------------------------ isi (penilaian dari CSV, mis. penilaian oleh LLM)
def isi(a):
    """Salin lembar kosong lalu isi sel kuning dari CSV (kolom: kunci, penilaian, jenis, catatan, cakupan,
    keterbacaan, peringkat, komentar). Lembar asli penilai manusia tidak disentuh."""
    from openpyxl import load_workbook
    ke = Path(a.ke)
    if ke.resolve() == LEMBAR.resolve():
        sys.exit("--ke tidak boleh lembar_penilaian.xlsx (itu lembar penilai manusia)")
    R = {r["kunci"]: r for r in csv.DictReader(open(a.dari, encoding="utf-8-sig"))}
    wb = load_workbook(LEMBAR)
    n = 0
    for ws in wb.worksheets:
        for r in range(1, ws.max_row + 1):
            k = ws.cell(r, 1).value
            if not isinstance(k, str) or k not in R:
                continue
            x = R[k]
            if k[0] == "K":
                vals = {7: x["penilaian"], 8: x["jenis"] or None, 9: x["catatan"] or None}
            else:
                vals = {4: x["komentar"] or None, 7: int(x["cakupan"]), 8: int(x["keterbacaan"]), 9: int(x["peringkat"])}
            for c, v in vals.items():
                ws.cell(r, c).value = v
            n += 1
    wb.save(ke)
    print(f"{ke}: {n} baris diisi dari {a.dari} ({len(R)} baris di CSV)")


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = ap.add_subparsers(dest="perintah", required=True)
b_ = sub.add_parser("buat"); b_.add_argument("--timpa", action="store_true", help="timpa lembar yang sudah ada")
h_ = sub.add_parser("hitung"); h_.add_argument("--lembar", nargs="+", default=[str(LEMBAR)])
i_ = sub.add_parser("isi", help="isi salinan lembar dari CSV penilaian")
i_.add_argument("--dari", required=True); i_.add_argument("--ke", required=True)
a = ap.parse_args()
{"buat": buat, "hitung": hitung, "isi": isi}[a.perintah](a)
