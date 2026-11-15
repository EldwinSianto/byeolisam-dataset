# Uji cek atribusi pada 193 kalimat pilot yang sudah dinilai buta.
# Tiap kalimat dipecah per klausa bersubjek nama tokoh ("A는/은/이/가/도 ...", "A: ..."); isi klausa dicocokkan
# (embedding) ke balon chapter; kalau pembicara balon paling mirip bukan A -> klausa "tidak cocok".
import os, re, sys
os.chdir("C:/ManhwaBubbleDataset/byeolisam-dataset")
import numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer
sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 220)

g = pd.read_csv("evaluasi_manusia/pilot_adegan/hasil_gabung.csv", encoding="utf-8-sig")
d = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan")
d = d[d.tipe.isin(["ucapan", "pikiran", "narasi", "tulisan"])]
tok = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
NAMA = sorted({n for n in tok.pembicara.astype(str) if re.fullmatch(r"[가-힣]{2,4}", n)}, key=len, reverse=True)
ALIAS = {"지수": "지수원", "얼빵이": "지수원", "설효": "설효림", "오노": "오인호", "빡미": "박미진", "섭섭이": "김인섭",
         "레골라스": "송세나", "하랑이": "김하랑", "하랑": "김하랑", "진우": "최진우"}
KUNCI = {**{n: n for n in NAMA}, **ALIAS}
pola = re.compile("(" + "|".join(sorted(map(re.escape, KUNCI), key=len, reverse=True)) + r")(?:\(속마음\))?(?:(?:은|는|이|가|도)(?=\s)|:)")
BATAS = re.compile(r"(?<=[,.?!])\s+|(?<=자)\s+")
TAK_CEK = {"Narration", "Unknown", "?", "nan", "SFX"}

m = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device="cuda")
E_CH = {}
for c in g.chapter.unique():
    b = d[d.chapter == c]
    E_CH[c] = (b.pembicara.astype(str).tolist(), m.encode(b.teks.astype(str).tolist(), normalize_embeddings=True))


def klausa(s):
    """subjek PERTAMA tiap anak kalimat (dipisah koma/titik/'-자'); nama berikutnya di anak kalimat yang sama
    dianggap isi (kutipan / anak kalimat sematan)."""
    out = []
    for seg in BATAS.split(s.replace("(속마음)", "")):
        mm = pola.search(seg)
        if mm:
            isi = seg[mm.end():].strip(" ,.")
            if len(isi) >= 4:
                out.append((KUNCI[mm.group(1)], isi))
    return out


rows = []
for r in g.itertuples():
    sp, E = E_CH[r.chapter]
    kl = klausa(r.kalimat)
    hasil = []
    for nm, isi in kl:
        q = m.encode([isi], normalize_embeddings=True)[0]
        s = E @ q; o = np.argsort(-s)
        best = float(s[o[0]])
        dekat = {sp[j] for j in o[:5] if s[j] >= best - 0.05}
        if sp[o[0]] in TAK_CEK:
            best = 0.0  # cocok ke narasi / balon tanpa nama: atribusi tidak bisa dicek
        hasil.append((nm, best, sp[o[0]], nm in dekat))
    rows.append({"id": r.id, "metode": r.metode, "penilaian": r.penilaian, "jenis": r.jenis, "kalimat": r.kalimat,
                 "n_klausa": len(hasil), "klausa": hasil})
R = pd.DataFrame(rows)
print("kalimat dengan klausa bernama:", (R.n_klausa > 0).sum(), "/", len(R))


def nilai(T):
    def keputusan(h):
        if not h:
            return "tak bisa dicek"
        uji = [x for x in h if x[1] >= T]
        if not uji:
            return "tak bisa dicek"
        return "tolak" if any(not x[3] for x in uji) else "lolos"
    return R.klausa.map(keputusan)


for T in (0.4, 0.5, 0.6):
    R["kep"] = nilai(T)
    t = pd.crosstab(R.kep, R.penilaian); print(f"\n== ambang kemiripan {T} =="); print(t.to_string())
    tol = R[R.kep == "tolak"]
    print(f"tolak: {len(tol)} kalimat, di antaranya Benar {(tol.penilaian == 'Benar').sum()}; "
          f"tokoh tertukar tertangkap {(tol.jenis == 'Tokoh tertukar').sum()} / {(R.jenis == 'Tokoh tertukar').sum()}")
    sisa = R[R.kep != "tolak"]
    W = {"Benar": 1, "Sebagian salah": .5, "Salah": 0, "Tak bermakna": 0}
    print("skor fakta per metode: sebelum -> sesudah menolak")
    for mt in ["kobart_adegan_dasar", "kobart", "kobart_adegan_ft", "kobart_ft"]:
        a = R[R.metode == mt].penilaian.map(W); b = sisa[sisa.metode == mt].penilaian.map(W)
        print(f"  {mt:20s} {a.mean():.2f} ({len(a)} kal) -> {b.mean():.2f} ({len(b)} kal, benar {(sisa[sisa.metode == mt].penilaian == 'Benar').sum()})")
R["kep"] = nilai(0.5)
R.assign(klausa=R.klausa.map(lambda h: " ; ".join(f"{n}~{p}({s:.2f}){'✓' if ok else '✗'}" for n, s, p, ok in h))).to_csv(
    "evaluasi_manusia/pilot_adegan/cek_atribusi.csv", index=False, encoding="utf-8-sig")
print("\ncontoh ditolak (ambang 0,5):")
for r in R[R.kep == "tolak"].head(12).itertuples():
    print(f"[{r.penilaian}] {r.kalimat[:70]} || " + " ; ".join(f"{n}->{p}({s:.2f})" for n, s, p, ok in r.klausa if not ok))
print("\ncontoh Benar yang ditolak:")
for r in R[(R.kep == "tolak") & (R.penilaian == "Benar")].itertuples():
    print(f"{r.kalimat[:80]} || " + " ; ".join(f"{n}->{p}({s:.2f})" for n, s, p, ok in r.klausa if not ok))
