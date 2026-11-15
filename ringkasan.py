"""
ringkasan.py — ringkasan otomatis per chapter dan per arc dari data/dialog.csv (tanpa LLM generatif besar).

  python ringkasan.py --ch ch001-ch016                          # semua metode
  python ringkasan.py --ch ch001-ch016 --metode emb,kobart
  python ringkasan.py --ch ch001-ch016 --metode mmr --k 8

Metode ekstraktif (memilih kalimat asli, tidak menulis kalimat baru):
  awal      baseline: k kalimat pertama chapter
  acak      baseline: k kalimat acak (seed tetap)
  textrank  graf kemiripan antar-kalimat (TF-IDF morfem Kiwi), skor PageRank, ambil k teratas
  mmr       TextRank + Maximal Marginal Relevance: penting tapi tidak saling mengulang
  mmr_kw    seperti mmr, relevansi = 0,5 TextRank + 0,5 skor kata kunci khas chapter (TF-IDF tingkat chapter)
  emb       seperti mmr_kw, tetapi kemiripan antar-kalimat dari sentence embedding Korea (--emb), bukan TF-IDF
Metode abstraktif (menulis kalimat baru):
  kobart    KoBART (transformer kecil ~124M, --kobart) bertingkat: dialog chapter dipotong per ~--max_in token
            ("Nama: teks" per baris), tiap potongan diringkas jadi satu kalimat; arc = ringkasan dari ringkasan chapter.
  kobart_tag     seperti kobart, tetapi jenis teks ditandai: "Nama(속마음): ..." (pikiran), "Nama(글): ..." (tulisan)
  kobart_adegan  seperti kobart_tag, tetapi input dipotong PER ADEGAN (lihat di bawah), bukan per jumlah token
Input padat (padat.py: baris "Nama: teks" satu chapter, dipadatkan TextRank sampai <= 1000 token, satu ringkasan utuh):
  kobart_padat   KoBART dasar (--kobart) tanpa pelatihan tambahan, pada input padat
  kobart_ft      KoBART hasil fine-tune (--kobart_ft, latih_kobart.py: 61 acuan latih, validasi arc 1) pada input padat
Per unit adegan (adegan.py):
  kobart_unit      KoBART dasar meringkas tiap unit adegan (max 128 token keluaran)
  kobart_unit_cek  kobart_unit + cek_atribusi.py (buang potongan rusak dan kalimat yang pelakunya tertukar); arc =
                   satu kalimat per chapter dengan skor pemilih balon (pemilih.py, model/pemilih/) dikurangi penalti mutu
  kobart_unit_multi       percobaan (TIDAK lebih baik): 4 kandidat per unit (1 beam + 3 sampling), dipakai kandidat
                          dengan kalimat ditolak cek paling sedikit
  kobart_unit_multi_nama  seperti di atas + buang kalimat yang menyebut tokoh di luar unit / nama rusak
Varian ekstraktif per adegan (ablasi; ketiga varian ini TIDAK lebih baik di set setel, jadi tidak dipakai di hasil utama):
  mmr_adegan  unit yang dipilih = jendela --w balon berurutan dalam satu adegan (bukan balon tunggal), dinilai seperti
              mmr_kw; unit yang tumpang tindih tidak boleh dipilih bersama; total balon = k seperti metode lain.
Adegan: batas dipasang bila jarak vertikal ke balon sebelumnya >= --jeda % tinggi chapter, atau pada narasi pendek
  berisi waktu/tempat (mis. "토요일", "준현의 집.", "(라떼월드 가는 날)"); adegan < --min_adegan balon digabung ke sebelumnya.
Kata sangat umum (STOP: 80 morfem tersering + kata fungsi) dibuang sebelum menghitung kemiripan TF-IDF.
Arc ekstraktif: kandidat = gabungan ringkasan chapter dalam arc (batas arc dari arc.csv), lalu dipilih lagi.

Metrik tanpa ringkasan acuan (dihitung terhadap teks chapter/arc):
  js         Jensen-Shannon divergence sebaran morfem ringkasan vs sumber (kecil = lebih mewakili)
  cakupan    rata-rata kemiripan maksimum (TF-IDF) tiap kalimat sumber ke ringkasan (besar = lebih tercakup)
  cak_emb    sama, tetapi dengan embedding evaluasi (--emb_eval, model berbeda dari --emb agar tidak memihak)
  ulang      rata-rata kemiripan embedding evaluasi antar-kalimat ringkasan (kecil = sedikit pengulangan)
  nama_asing proporsi nama tokoh di ringkasan yang tidak muncul di sumber (indikasi halusinasi; 0 = baik)
Dengan ringkasan acuan (acuan/ringkasan_acuan.csv, bila ada untuk chapter/arc itu):
  rouge1/2/L ROUGE F1 pada morfem isi Kiwi;  sim_acuan  F1 kemiripan embedding evaluasi per kalimat
  *_lain     rata-rata skor yang sama terhadap acuan semua chapter LAIN (batas bawah: gaya sama, isi beda)
  *_kal      terkalibrasi = skor chapter sama - *_lain (kecocokan isi; 0 = tidak lebih baik dari chapter acak)
             Perlu karena sim_acuan acuan-vs-acuan chapter lain saja sudah ~0,5 (embedding banyak menangkap gaya).

Pembagian set (kolom `set` di metrik.csv, hanya chapter yang punya acuan):
  setel  chapter yang dipakai saat mengembangkan/menyetel metode (--setel, default arc 1 ch001-ch016)
  uji    chapter acuan lainnya; kesimpulan akhir hanya dari set ini
Uji statistik (ringkasan/uji_statistik.csv): Wilcoxon signed-rank berpasangan per chapter untuk setiap pasangan
metode pada set uji, per metrik acuan; p dikoreksi Holm untuk banyak perbandingan dalam satu metrik.
  python ringkasan.py --statistik      # hanya menghitung ulang uji dari ringkasan/metrik.csv yang sudah ada

Keluaran: ringkasan/<metode>/chNNN.md, ringkasan/<metode>/arc_*.md, ringkasan/metrik.csv, ringkasan/uji_statistik.csv
"""
import argparse, csv, random, re, time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from kiwipiepy import Kiwi
from sklearn.feature_extraction.text import TfidfVectorizer

ap = argparse.ArgumentParser()
ap.add_argument("--ch", default="ch001-ch016", help="rentang chapter, mis. ch001-ch016")
ap.add_argument("--metode", default="awal,acak,textrank,mmr,mmr_kw,emb,kobart",
                help="varian ablasi (kobart_tag, kobart_adegan, mmr_adegan) bisa ditambahkan; lihat ringkasan/ablasi_setel.csv")
ap.add_argument("--k", type=int, default=0, help="jumlah kalimat per chapter (0 = otomatis ~8%%, min 6, maks 12)")
ap.add_argument("--k_arc", type=int, default=15)
ap.add_argument("--lam", type=float, default=0.7, help="bobot relevansi pada MMR")
ap.add_argument("--emb", default="jhgan/ko-sroberta-multitask", help="embedding untuk memilih kalimat (metode emb)")
ap.add_argument("--emb_eval", default="snunlp/KR-SBERT-V40K-klueNLI-augSTS", help="embedding untuk metrik")
ap.add_argument("--kobart", default="EbanLee/kobart-summary-v3", help="KoBART ringkasan (dipilih dari 4 kandidat, lihat README)")
ap.add_argument("--kobart_ft", default="model/kobart_ft", help="folder KoBART hasil latih_kobart.py (metode kobart_ft)")
ap.add_argument("--max_in", type=int, default=400, help="panjang maksimum satu potongan input KoBART (token)")
ap.add_argument("--out", default="ringkasan")
ap.add_argument("--data", default="data/dialog.csv", help="tabel balon (mis. versi berlabel otomatis untuk uji ketahanan)")
ap.add_argument("--jeda", type=float, default=2.5, help="jarak vertikal (%% tinggi chapter) yang dianggap ganti adegan")
ap.add_argument("--min_adegan", type=int, default=3, help="adegan lebih kecil dari ini digabung ke adegan sebelumnya")
ap.add_argument("--w", type=int, default=3, help="ukuran jendela balon untuk mmr_adegan")
ap.add_argument("--kb_adegan", default="kemas", choices=["kemas", "satu"],
                help="kobart_adegan: kemas = beberapa adegan utuh digabung sampai --max_in; satu = satu adegan satu kalimat")
ap.add_argument("--kb_tag", type=int, default=1, help="kobart_adegan: 1 = tandai (속마음)/(글), 0 = tanpa tanda")
ap.add_argument("--setel", default="ch001-ch016", help="rentang chapter set penyetelan; acuan lain = set uji")
ap.add_argument("--statistik", action="store_true", help="hanya uji statistik dari metrik.csv yang ada")
ap.add_argument("--dari_berkas", action="store_true",
                help="tidak meringkas ulang: baca ringkasan/<metode>/*.md yang ada lalu hitung metrik saja (mis. setelah acuan dibetulkan)")
a = ap.parse_args()
OUT = Path(a.out)
METRIK_ACUAN = ["rouge1", "rouge2", "rougeL", "sim_acuan", "rouge1_kal", "rougeL_kal", "sim_kal"]


def uji_statistik(M):
    """Wilcoxon berpasangan (per chapter) antar-metode pada set uji, koreksi Holm per metrik."""
    from itertools import combinations
    from scipy.stats import wilcoxon
    U = M[(M.tingkat == "chapter") & (M.get("set") == "uji")]
    if U.empty:
        print("(tidak ada chapter set uji yang punya acuan)"); return
    baris_ = []
    for v in [m for m in METRIK_ACUAN if m in U]:
        W = U.pivot(index="nama", columns="metode", values=v).dropna()
        hasil_v = []
        for x, y in combinations(W.columns, 2):
            d = W[x] - W[y]
            p = wilcoxon(W[x], W[y]).pvalue if (d != 0).any() else 1.0
            hasil_v.append({"metrik": v, "a": x, "b": y, "n": len(d), "rata_a": W[x].mean(), "rata_b": W[y].mean(),
                            "selisih": d.mean(), "a_menang": int((d > 0).sum()), "b_menang": int((d < 0).sum()), "p": p})
        # koreksi Holm
        urut = sorted(range(len(hasil_v)), key=lambda i: hasil_v[i]["p"]); m_ = len(hasil_v); maks = 0
        for r, i in enumerate(urut):
            maks = max(maks, min(1.0, (m_ - r) * hasil_v[i]["p"])); hasil_v[i]["p_holm"] = maks
        baris_ += hasil_v
    if not baris_:
        print("(uji statistik dilewati: butuh minimal dua metode)"); return
    S = pd.DataFrame(baris_)
    S["nyata"] = S.p_holm < 0.05
    S.round(4).to_csv(OUT / "uji_statistik.csv", index=False, encoding="utf-8-sig")
    n = U.nama.nunique()
    print(f"\n== Set uji: {n} chapter (set setel {a.setel} tidak dihitung) ==")
    print(U.groupby("metode", sort=False)[[m for m in METRIK_ACUAN if m in U]].mean().round(3).to_string())
    for v in S.metrik.unique():
        T = S[S.metrik == v]
        print(f"\n{v}: pasangan yang berbeda nyata (Wilcoxon, Holm p<0,05)")
        for r in T[T.nyata].itertuples():
            lebih, kurang = (r.a, r.b) if r.selisih > 0 else (r.b, r.a)
            print(f"  {lebih:8s} > {kurang:8s}  selisih {abs(r.selisih):.3f}  menang {max(r.a_menang, r.b_menang)}/{r.n}  p_holm={r.p_holm:.4f}")
        sama = T[~T.nyata]
        print("  tidak berbeda nyata:", ", ".join(f"{r.a}~{r.b}" for r in sama.itertuples()) or "-")


if a.statistik:
    uji_statistik(pd.read_csv(OUT / "metrik.csv", encoding="utf-8-sig"))
    raise SystemExit
df = pd.read_csv(a.data, encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
df["teks"] = df.teks.astype(str).str.replace("\n", " ")
df["gi"] = df.index
tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
ROM = dict(zip(tokoh.pembicara, tokoh.pembicara_romawi))
lo, _, hi = a.ch.partition("-")
hi = hi or lo
dev = None

# ---------- kandidat kalimat ----------
BUANG_SP = {"SFX", "Komik dalam komik"}
norm = lambda t: re.sub(r"[\s.,!?~…;:\-'\"ㅋㅎㅠㅜ]", "", t)
kiwi = Kiwi()
KEEP = ("NNG", "NNP", "VV", "VA", "XR", "MAG", "SL")


def morf(t):
    return [tok.form + ("다" if tok.tag in ("VV", "VA") else "") for tok in kiwi.tokenize(t) if tok.tag.startswith(KEEP)]


df["isi"] = df.tipe.isin(["ucapan", "pikiran", "narasi", "tulisan"]) & ~df.pembicara.isin(BUANG_SP)
df["kandidat"] = df.isi & (df.teks.map(lambda t: len(norm(t))) >= 6)
df["morf"] = df.teks.map(morf)
_frek = Counter(w for m in df.morf for w in m)
STOP = {w for w, _ in _frek.most_common(80)} | {"하다", "되다", "있다", "없다", "같다", "보다", "가다", "오다", "개", "걔", "얘",
                                               "그냥", "진짜", "좀", "너무", "이제", "그렇다", "이렇다", "아니다", "알다", "모르다"}
saring = lambda m: [w for w in m if w not in STOP]
df["morf"] = df.morf.map(saring)
df.loc[df.morf.map(len) < 2, "kandidat"] = False
# kata kunci khas tiap chapter: TF-IDF dengan satu chapter = satu dokumen
_cv = TfidfVectorizer(analyzer=lambda x: x, sublinear_tf=True, min_df=1)
_chs = sorted(df.chapter.unique())
_K = _cv.fit_transform([sum(df.morf[df.chapter == c], []) for c in _chs])
_voc = _cv.get_feature_names_out()
KW = {c: dict(zip(_voc, _K[i].toarray()[0])) for i, c in enumerate(_chs)}
# IDF dari seluruh dataset (satu baris = satu dokumen)
vec = TfidfVectorizer(analyzer=lambda x: x, sublinear_tf=True, min_df=2)
vec.fit(df.morf)

# nama tokoh (lengkap dan nama depan) untuk metrik nama_asing
NAMA = {}
for s in tokoh[tokoh.jenis == "tokoh bernama"].pembicara:
    if re.fullmatch(r"[가-힣]{2,4}", s):
        NAMA[s] = s
        if len(s) == 3:
            NAMA[s[1:]] = s
POLA_NAMA = re.compile("|".join(sorted(NAMA, key=len, reverse=True)))


_CACHE_E = {}


def embed_cache(model, teks):
    """embed() dengan cache per teks (cek atribusi dipanggil berkali-kali untuk balon chapter yang sama)."""
    teks = list(teks)
    baru = [t for t in dict.fromkeys(teks) if (model, t) not in _CACHE_E]
    if baru:
        for t, e in zip(baru, embed(model, baru)):
            _CACHE_E[(model, t)] = e
    return np.stack([_CACHE_E[(model, t)] for t in teks]) if teks else np.zeros((0, 768))


def unit(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(n == 0, 1, n)


def tfidf(morfs):
    return unit(vec.transform(list(morfs)).toarray())


# ---------- embedding (sentence-transformers), dimuat bila perlu ----------
_ST = {}


def embed(model, teks):
    global dev
    if model not in _ST:
        import torch
        from sentence_transformers import SentenceTransformer
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _ST[model] = SentenceTransformer(model, device=dev)
    return _ST[model].encode(list(teks), batch_size=128, normalize_embeddings=True, show_progress_bar=False)


def textrank(S, d=0.85, it=60):
    W = np.clip(S, 0, None).copy(); np.fill_diagonal(W, 0)
    s = W.sum(1, keepdims=True); W = W / np.where(s == 0, 1, s)
    r = np.ones(len(W)) / len(W)
    for _ in range(it):
        r = (1 - d) / len(W) + d * W.T @ r
    return r


E_SEL = None


def pilih(rows, k, metode, seed=0):
    if len(rows) <= k:
        return list(range(len(rows)))
    if metode == "awal":
        return list(range(k))
    if metode == "acak":
        return sorted(random.Random(seed).sample(range(len(rows)), k))
    X = E_SEL[rows.gi.values] if metode == "emb" else tfidf(rows.morf)
    S = X @ X.T
    tr = textrank(S)
    if metode == "textrank":
        return sorted(np.argsort(-tr)[:k].tolist())
    rel = (tr - tr.min()) / (np.ptp(tr) or 1)
    if metode in ("mmr_kw", "emb"):
        kw = np.array([sum(KW[r.chapter].get(w, 0) for w in set(r.morf)) for r in rows.itertuples()])
        rel = 0.5 * rel + 0.5 * (kw - kw.min()) / (np.ptp(kw) or 1)
    sel = [int(np.argmax(rel))]
    while len(sel) < k:
        red = S[:, sel].max(1)
        sc = a.lam * rel - (1 - a.lam) * red
        sc[sel] = -1e9
        sel.append(int(np.argmax(sc)))
    return sorted(sel)


# ---------- adegan ----------
POLA_WAKTU = re.compile(r"요일|날|시각|시점|아침|점심|저녁|밤|새벽|방과|다음|\d+년|\d+월|\d+일|집|학교|교실|건물|공원|병원|가게|^\(.*\)$")


def tandai_adegan():
    """kolom df.adegan: nomor adegan dalam chapter (untuk baris isi)."""
    df["adegan"] = -1
    for c, d in df[df.isi].groupby("chapter"):
        g = d.posisi_persen.diff().fillna(99).values
        cap = (d.pembicara.eq("Narration") & d.teks.str.len().le(20) & d.teks.str.contains(POLA_WAKTU)).values
        b = (g >= a.jeda) | cap
        for i in range(1, len(b)):  # keterangan berturut-turut ("2006년." "3월의 어느 날.") = satu batas
            if cap[i] and cap[i - 1] and g[i] < a.jeda:
                b[i] = False
        sid = np.cumsum(b) - 1
        ukuran = Counter(sid); peta, cur = {}, -1
        for x in sorted(ukuran):
            if cur < 0 or ukuran[x] >= a.min_adegan:
                cur += 1
            peta[x] = cur
        df.loc[d.index, "adegan"] = [peta[x] for x in sid]


def pilih_adegan(rows, k, w):
    """mmr_adegan: pilih jendela w balon berurutan dalam satu adegan; kembalikan (posisi balon, daftar unit)."""
    U = []
    for _, g in rows.groupby("adegan", sort=True):
        idx = list(g.index)
        U += [idx] if len(idx) <= w else [idx[i:i + w] for i in range(len(idx) - w + 1)]
    if sum(map(len, U)) <= k:
        return list(range(len(rows))), U
    mf = [sum((rows.morf[i] for i in u), []) for u in U]
    X = tfidf(mf); S = X @ X.T
    tr = textrank(S); rel = (tr - tr.min()) / (np.ptp(tr) or 1)
    kw = np.array([sum(KW[rows.chapter.iloc[0]].get(t, 0) for t in set(m)) for m in mf])
    rel = 0.5 * rel + 0.5 * (kw - kw.min()) / (np.ptp(kw) or 1)
    pil, dipakai = [], set()
    while len(dipakai) < k:
        sc = a.lam * rel - (1 - a.lam) * (S[:, pil].max(1) if pil else 0)
        for j, u in enumerate(U):
            if dipakai & set(u) or len(dipakai) + len(u) > k + w - 1:
                sc[j] = -1e9
        j = int(np.argmax(sc))
        if sc[j] <= -1e9:
            break
        pil.append(j); dipakai |= set(U[j])
    return sorted(dipakai), [U[j] for j in sorted(pil, key=lambda j: U[j][0])]


# ---------- KoBART abstraktif ----------
_KB = {}


def _muat(model):
    """(tokenizer, model) KoBART, dimuat sekali per nama model / folder."""
    import torch
    if model not in _KB:
        from huggingface_hub import hf_hub_download
        from transformers import PreTrainedTokenizerFast, BartForConditionalGeneration
        # tokenizer.json dimuat langsung: AutoTokenizer di transformers 5 salah mengenali tokenizer KoBART (jadi byte-level)
        tj = Path(model) / "tokenizer.json"
        tok = PreTrainedTokenizerFast(tokenizer_file=str(tj) if tj.exists() else hf_hub_download(model, "tokenizer.json"))
        mdl = BartForConditionalGeneration.from_pretrained(model).to("cuda" if torch.cuda.is_available() else "cpu").eval()
        _KB[model] = (tok, mdl)
    return _KB[model]


def kobart(potongan, model=None, max_len=96):
    """potongan: daftar string input; keluaran: satu ringkasan per potongan (model default = --kobart)."""
    import torch
    tok, mdl = _muat(model or a.kobart)
    bos, eos, pad = mdl.config.bos_token_id, mdl.config.eos_token_id, mdl.config.pad_token_id
    out = []
    for i in range(0, len(potongan), 8):
        ids = [[bos] + tok(p)["input_ids"][:1020] + [eos] for p in potongan[i:i + 8]]
        n = max(map(len, ids))
        x = torch.tensor([s + [pad] * (n - len(s)) for s in ids], device=mdl.device)
        m = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in ids], device=mdl.device)
        with torch.no_grad():
            g = mdl.generate(input_ids=x, attention_mask=m, num_beams=4, max_length=max_len, no_repeat_ngram_size=3,
                             early_stopping=True)
        out += [t.strip() for t in tok.batch_decode(g, skip_special_tokens=True)]
    return out


def kobart_kandidat(teks, n=4, max_len=128):
    """n kandidat ringkasan untuk satu input: kandidat 1 = keluaran kobart() biasa (beam 4, sama dengan kobart_unit),
    kandidat 2..n = sampling top-p 0,9 (seed 0 per input, jadi bisa diulang)."""
    import torch
    tok, mdl = _muat(a.kobart)
    out = kobart([teks], max_len=max_len)
    ids = torch.tensor([[mdl.config.bos_token_id] + tok(teks)["input_ids"][:1020] + [mdl.config.eos_token_id]],
                       device=mdl.device)
    torch.manual_seed(0)
    with torch.no_grad():
        g = mdl.generate(input_ids=ids, do_sample=True, top_p=0.9, num_return_sequences=n - 1, max_length=max_len,
                         no_repeat_ngram_size=3)
    return out + [t.strip() for t in tok.batch_decode(g, skip_special_tokens=True)]


KORUP = ["지원", "김 씨", "박 씨", "이 씨", "최 씨", "양 씨", "설 씨", "정 씨"]  # nama rusak yang pernah muncul
_NAMA_U = {}


def pola_nama_asing(u):
    """Regex nama tokoh yang TIDAK ada di unit adegan u (bukan pembicaranya dan tidak disebut di teksnya; bentuk nama
    lengkap, nama depan, alias) + nama rusak (KORUP) yang tidak tertulis di unit. None bila tidak ada."""
    if not _NAMA_U:
        from cek_atribusi import ALIAS
        penuh = {x for x in tokoh.pembicara.astype(str) if re.fullmatch(r"[가-힣]{2,4}", x)}
        bentuk = {x: x for x in penuh}
        bentuk.update({x[1:]: x for x in penuh if len(x) == 3})
        bentuk.update({k: v for k, v in ALIAS.items() if v in penuh})
        _NAMA_U["bentuk"] = bentuk
    isi = " ".join(u.teks.astype(str))
    ada = set(u.pembicara.astype(str)) | {v for k, v in _NAMA_U["bentuk"].items() if k in isi}
    dilarang = [k for k, v in _NAMA_U["bentuk"].items() if v not in ada and k not in isi]
    dilarang += [k for k in KORUP if k not in isi]
    if not dilarang:
        return None
    return re.compile(r"(?<![가-힣])(?:" + "|".join(sorted(map(re.escape, dilarang), key=len, reverse=True)) + r")"
                      r"(?:이|가|은|는|을|를|에게|의|도|와|과|랑|한테|\(속마음\))?(?![가-힣])")


def potong(baris_list):
    tok = _muat(a.kobart)[0]
    hasil, cur, n = [], [], 0
    for b in baris_list:
        l = len(tok.tokenize(b)) + 1
        if cur and n + l > a.max_in:
            hasil.append("\n".join(cur)); cur, n = [], 0
        cur.append(b); n += l
    if cur:
        hasil.append("\n".join(cur))
    return hasil


def nama_kr(sp):
    return sp if re.fullmatch(r"[가-힣]{2,4}", str(sp)) else {"Narration": "내레이션"}.get(sp, "누군가")


def baris_kb(r, tag):
    nm = nama_kr(r.pembicara)
    if tag and nm != "내레이션":
        nm += {"pikiran": "(속마음)", "tulisan": "(글)"}.get(r.tipe, "")
    return f"{nm}: {r.teks}"


def potong_adegan(src):
    """potongan input KoBART yang tidak memotong adegan (adegan > --max_in tetap dipotong per token)."""
    tok = _muat(a.kobart)[0]
    grup = [[baris_kb(r, a.kb_tag) for r in g.itertuples()] for _, g in src.groupby("adegan", sort=True)]
    hasil, cur, n = [], [], 0
    for gr in grup:
        L = sum(len(tok.tokenize(b)) + 1 for b in gr)
        if L > a.max_in:  # adegan terlalu panjang: gabung dengan sisa sebelumnya lalu potong per token
            hasil += potong(cur + gr); cur, n = [], 0
            continue
        if a.kb_adegan == "satu":
            hasil.append("\n".join(gr))
            continue
        if cur and n + L > a.max_in:
            hasil.append("\n".join(cur)); cur, n = [], 0
        cur += gr; n += L
    if cur:
        hasil.append("\n".join(cur))
    return hasil


# ---------- metrik ----------
def metrik(semua, teks, kunci=None):
    """semua: baris sumber (kandidat); teks: daftar kalimat ringkasan; kunci: nama di acuan/ringkasan_acuan.csv."""
    mr = [saring(morf(t)) for t in teks]
    ca = Counter(w for m in semua.morf for w in m); cs = Counter(w for m in mr for w in m)
    V = sorted(set(ca) | set(cs)); p = np.array([ca[w] for w in V], float); q = np.array([cs[w] for w in V], float)
    p /= p.sum(); q = q / q.sum() if q.sum() else q; m = (p + q) / 2
    kl = lambda x, y: float(np.sum(x[x > 0] * np.log2(x[x > 0] / y[x > 0])))
    js = (kl(p, m) + kl(q, m)) / 2
    cak = float((tfidf(semua.morf) @ tfidf(mr).T).max(1).mean())
    Ea = E_EVAL[semua.gi.values]; Es = embed(a.emb_eval, teks)
    cak_e = float((Ea @ Es.T).max(1).mean())
    Ss = Es @ Es.T; n = len(Ss)
    ul = float((Ss.sum() - np.trace(Ss)) / (n * (n - 1))) if n > 1 else 0.0
    sumber = " ".join(semua.teks) + " " + " ".join(semua.pembicara.astype(str))
    nm = [NAMA[x] for t in teks for x in POLA_NAMA.findall(t)]
    asing = sum(1 for x in nm if x not in sumber and x[1:] not in sumber) / len(nm) if nm else 0.0
    out = dict(js=round(js, 4), cakupan=round(cak, 4), cak_emb=round(cak_e, 4), ulang=round(ul, 4),
               nama_asing=round(asing, 3))
    if kunci in ACUAN:
        out.update(banding_acuan(teks, kunci))
    return out


# ---------- perbandingan dengan ringkasan acuan (acuan/ringkasan_acuan.csv) ----------
ACUAN = {}
if Path("acuan/ringkasan_acuan.csv").exists():
    ACUAN = {r["nama"]: r["ringkasan_ko"] for r in csv.DictReader(open("acuan/ringkasan_acuan.csv", encoding="utf-8-sig"))}


def _f(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def _lcs(x, y):
    d = [0] * (len(y) + 1)
    for a_ in x:
        prev = 0
        for j, b_ in enumerate(y):
            cur = d[j + 1]
            d[j + 1] = prev + 1 if a_ == b_ else max(d[j + 1], d[j])
            prev = cur
    return d[-1]


_KA = {}


def _kal_acuan(nama):
    """kalimat, morfem, dan embedding sebuah ringkasan acuan (di-cache)."""
    if nama not in _KA:
        t = ACUAN[nama]
        ka = [k for k in re.split(r"(?<=[.!?])\s+",t) if k.strip()]
        _KA[nama] = (morf(t), embed(a.emb_eval, ka))
    return _KA[nama]


def _skor(s, Es, nama):
    """ROUGE-1/2/L dan sim_acuan ringkasan (morfem s, embedding Es) terhadap acuan `nama`."""
    r, Ea = _kal_acuan(nama)
    out = {}
    for n in (1, 2):
        cs_ = Counter(zip(*[s[i:] for i in range(n)])); cr = Counter(zip(*[r[i:] for i in range(n)]))
        ov = sum((cs_ & cr).values())
        out[f"rouge{n}"] = _f(ov / max(sum(cs_.values()), 1), ov / max(sum(cr.values()), 1))
    l = _lcs(s, r)
    out["rougeL"] = _f(l / max(len(s), 1), l / max(len(r), 1))
    S = Es @ Ea.T
    out["sim_acuan"] = _f(float(S.max(1).mean()), float(S.max(0).mean()))
    return out


def banding_acuan(teks, kunci):
    """ROUGE-1/2/L (F1) pada morfem isi (Kiwi, tanpa STOP agar nama tokoh tetap dihitung) dan
    sim_acuan: F1 kemiripan embedding per kalimat (tiap kalimat acuan <-> kalimat ringkasan terdekat, dan sebaliknya).
    Terkalibrasi (*_kal, hanya tingkat chapter): skor terhadap acuan chapter itu dikurangi rata-rata skor terhadap
    acuan semua chapter LAIN. Ini membuang bagian skor yang datang dari gaya bahasa (narasi vs dialog) dan kata umum,
    sehingga yang tersisa adalah kecocokan isi khusus chapter itu (0 = tidak lebih cocok daripada chapter acak)."""
    s, Es = morf(" ".join(teks)), embed(a.emb_eval, teks)
    sama = _skor(s, Es, kunci)
    out = {k: round(v, 4) for k, v in sama.items()}
    if re.fullmatch(r"ch\d{3}", kunci):
        lain = [_skor(s, Es, n) for n in ACUAN if n != kunci and re.fullmatch(r"ch\d{3}", n)]
        for k in ("rouge1", "rougeL", "sim_acuan"):
            nl = "sim" if k == "sim_acuan" else k
            out[f"{nl}_lain"] = round(float(np.mean([x[k] for x in lain])), 4)
            out[f"{nl}_kal"] = round(sama[k] - out[f"{nl}_lain"], 4)
    return out


def mutu_kalimat(s):
    """penalti mutu kalimat abstraktif untuk ringkasan arc (0 = baik, makin negatif makin buruk)."""
    p = 0.0
    if re.search(r"[가-힣][.?!]\S", s):  # beberapa kalimat tersambung tanpa spasi
        p -= 0.5
    nama = re.findall(r"[가-힣]{3}(?=은|는|이|가|,|:|\()", s)
    if len(nama) != len(set(nama)) or len(nama) >= 4:  # nama berulang / daftar nama
        p -= 0.5
    if re.match(r"^[가-힣 ]{2,6}(\(속마음\))?\s?:", s):  # salinan dialog "Nama: ..."
        p -= 0.3
    h = len(re.findall(r"[가-힣]", s))
    if h < 12:
        p -= 0.3
    elif h > 90:
        p -= 0.2
    return p


_PEMILIH = {}


def skor_pemilih(c, kalimat, E):
    """Skor 'penting' tiap kalimat ringkasan chapter c: rata-rata berbobot (softmax kemiripan / 0,05) peluang pemilih
    pada 3 balon yang isinya paling mirip. Chapter latih pemilih memakai prediksi out-of-fold (model/pemilih/oof.csv),
    jadi label chapter itu sendiri tidak ikut menilainya; chapter lain memakai model final (model/pemilih/pemilih.joblib)."""
    if not len(kalimat):
        return []
    if not _PEMILIH:
        from pemilih import Pemilih
        oof = Path("model/pemilih/oof.csv")
        _PEMILIH["oof"] = pd.read_csv(oof, encoding="utf-8-sig") if oof.exists() else pd.DataFrame(columns=["chapter"])
        _PEMILIH["m"] = Pemilih(d_semua=df)
    O = _PEMILIH["oof"]
    if c in set(O.chapter):
        B = O[O.chapter == c][["bubble_id", "p_logreg"]].rename(columns={"p_logreg": "p"})
        B["teks"] = B.bubble_id.map(df.set_index("bubble_id").teks)
    else:
        B = _PEMILIH["m"].skor(df[df.chapter == c].sort_values("urutan"))
    Eb = embed(a.emb_eval, B.teks.astype(str).tolist())
    pv = B.p.values
    out = []
    for e in E:
        sim = Eb @ e
        o = np.argsort(-sim)[:3]
        w = np.exp(sim[o] / 0.05); w /= w.sum()
        out.append(float(w @ pv[o]))
    return out


def baca_md(p):
    """butir ringkasan dari berkas .md yang ditulis skrip ini (kebalikan dari baris() / '- kalimat')."""
    out = []
    for l in p.read_text(encoding="utf-8").splitlines()[2:]:
        if l.startswith("- "):
            out.append(l[2:])
        elif out and l.strip():
            out[-1] += "\n" + l  # teks balon yang memuat baris baru
    pola = re.compile(r"(?:\[ch\d{3}\] )?\*\*.+?\*\* \(\w+\): (.*?)\s+`\S+`\s*$", re.S)
    # arc dari kalimat KoBART ditulis "- [chXXX] kalimat": label chapter bukan bagian ringkasan
    return [m.group(1) if (m := pola.fullmatch(b)) else re.sub(r"^\[ch\d{3}\] ", "", b) for b in out]


def baris(r, ch=False):
    sp = ROM.get(r.pembicara, r.pembicara)
    return f"- {f'[{r.chapter}] ' if ch else ''}**{sp}** ({r.tipe}): {r.teks}  `{r.bubble_id}`"


arc = [r for r in csv.DictReader(open("arc.csv", encoding="utf-8-sig"))] if Path("arc.csv").exists() else []
chs = [c for c in sorted(df.chapter.unique()) if lo <= c <= hi]
metodes = a.metode.split(",")
pakai = df[df.chapter.isin(chs) & df.kandidat]
E_EVAL = np.zeros((len(df), 1), np.float32)
_e = embed(a.emb_eval, pakai.teks); E_EVAL = np.zeros((len(df), _e.shape[1]), np.float32); E_EVAL[pakai.gi.values] = _e
if "emb" in metodes:
    _e = embed(a.emb, pakai.teks); E_SEL = np.zeros((len(df), _e.shape[1]), np.float32); E_SEL[pakai.gi.values] = _e

tandai_adegan()
_UNIT, _SARING, _DITOLAK = {}, [None], []
_DITOLAK_M = {}
hasil = []
for metode in metodes:
    t0 = time.time()
    D = OUT / metode; D.mkdir(parents=True, exist_ok=True)
    per_ch = {}
    for c in chs:
        semua = df[(df.chapter == c) & df.kandidat].reset_index(drop=True)
        if a.dari_berkas:
            teks = baca_md(D / f"{c}.md")
            hasil.append({"tingkat": "chapter", "nama": c, "metode": metode, "k": len(teks), **metrik(semua, teks, c)})
            continue
        if metode in ("kobart_padat", "kobart_ft"):
            from padat import baris_chapter, padatkan
            mod = a.kobart if metode == "kobart_padat" else a.kobart_ft
            inp = padatkan(baris_chapter(df[df.chapter == c]), _muat(mod)[0], 1000)
            ring = kobart([inp], mod, max_len=320)[0]
            teks = [k for k in re.split(r"(?<=[.!?])\s+",ring) if k.strip()] or [ring]; per_ch[c] = teks
            isi = "\n".join(f"- {t}" for t in teks)
            judul = f"{len(teks)} kalimat, satu ringkasan dari input padat {len(inp.splitlines())} baris"
        elif metode in ("kobart_unit", "kobart_unit_cek"):
            # KoBART dasar per unit adegan (adegan.py), 1-2 kalimat per unit; _cek = + cek_atribusi.py
            if c not in _UNIT:
                import adegan
                U = adegan.unit_chapter(df[df.chapter == c].sort_values("urutan"), _muat(a.kobart)[0])
                hasil_u = kobart([adegan.teks_unit(u) for u in U], max_len=128)
                _UNIT[c] = ([k for t in hasil_u for k in re.split(r"(?<=[.!?])\s+", t) if k.strip()], len(U))
            teks, n_u = _UNIT[c]
            judul = f"{len(teks)} kalimat dari {n_u} unit adegan"
            if metode == "kobart_unit_cek":
                if _SARING[0] is None:
                    from cek_atribusi import Penyaring
                    _SARING[0] = Penyaring(tokoh.pembicara.tolist(), lambda t: embed(a.emb_eval, t))
                teks, alasan = _SARING[0].saring(teks, df[df.chapter == c])
                _DITOLAK.extend({"chapter": c, "kalimat": k, "alasan": al} for k, al in zip(_UNIT[c][0], alasan) if al)
                judul = f"{len(teks)} dari {len(_UNIT[c][0])} kalimat lolos cek, {n_u} unit adegan"
            teks = teks or ["(tidak ada kalimat yang lolos)"]
            per_ch[c] = teks
            isi = "\n".join(f"- {t}" for t in teks)
        elif metode in ("kobart_unit_multi", "kobart_unit_multi_nama"):
            # 4 kandidat per unit adegan (1 beam = kobart_unit, 3 sampling); dipilih kandidat dengan masalah paling
            # sedikit (kalimat ditolak atribusi + kalimat bernama asing), seri -> kandidat lebih awal (jadi kandidat
            # sampling hanya dipakai bila keluaran biasa bermasalah dan ada kandidat yang lebih bersih);
            # _nama = kalimat yang menyebut tokoh di luar adegan / nama rusak dibuang (cara 2)
            import adegan
            if _SARING[0] is None:
                from cek_atribusi import Penyaring
                _SARING[0] = Penyaring(tokoh.pembicara.tolist(), lambda t: embed_cache(a.emb_eval, t))
            bc = df[df.chapter == c]
            U = adegan.unit_chapter(bc.sort_values("urutan"), _muat(a.kobart)[0])
            pilih_k = []
            for u in U:
                kand = kobart_kandidat(adegan.teks_unit(u), 4)
                asing = pola_nama_asing(u) if metode == "kobart_unit_multi_nama" else None
                terbaik = None
                for j, kd in enumerate(kand):
                    s = [k for k in re.split(r"(?<=[.!?])\s+", kd) if k.strip()]
                    if asing is not None:  # cara 2: kalimat yang menyebut nama di luar adegan dibuang
                        n_asing = sum(bool(asing.search(k)) for k in s)
                        s = [k for k in s if not asing.search(k)]
                    else:
                        n_asing = 0
                    lolos, al = _SARING[0].saring(s, bc)
                    nilai = -(sum(x.startswith("atribusi") for x in al) + n_asing)  # makin sedikit masalah makin baik
                    if terbaik is None or nilai > terbaik[0]:
                        terbaik = (nilai, s, al)
                pilih_k += terbaik[1]
            teks, alasan = _SARING[0].saring(pilih_k, bc)  # ulang di tingkat chapter: buang kalimat kembar antar unit
            _DITOLAK_M.setdefault(metode, []).extend(
                {"chapter": c, "kalimat": k, "alasan": al} for k, al in zip(pilih_k, alasan) if al)
            judul = f"{len(teks)} dari {len(pilih_k)} kalimat lolos cek, {len(U)} unit adegan, 4 kandidat per unit"
            teks = teks or ["(tidak ada kalimat yang lolos)"]
            per_ch[c] = teks
            isi = "\n".join(f"- {t}" for t in teks)
        elif metode.startswith("kobart"):
            src = df[(df.chapter == c) & df.isi]
            pot = (potong_adegan(src) if metode == "kobart_adegan"
                   else potong([baris_kb(r, metode == "kobart_tag") for r in src.itertuples()]))
            teks = kobart(pot); per_ch[c] = teks
            isi = "\n".join(f"- {t}" for t in teks)
            judul = f"{len(teks)} kalimat dari {len(pot)} potongan dialog ({len(src)} baris)"
        elif metode == "mmr_adegan":
            k = a.k or max(6, min(12, round(0.08 * len(semua))))
            idx, U = pilih_adegan(semua, k, a.w)
            pil = semua.iloc[idx]; per_ch[c] = pil; teks = pil.teks.tolist()
            isi = "\n\n".join("\n".join(baris(r) for r in semua.iloc[u].itertuples()) for u in U)
            judul = f"{len(pil)} dari {len(semua)} kalimat, {len(U)} potongan adegan"
        else:
            k = a.k or max(6, min(12, round(0.08 * len(semua))))
            pil = semua.iloc[pilih(semua, k, metode, seed=int(c[2:]))]; per_ch[c] = pil
            teks = pil.teks.tolist(); isi = "\n".join(baris(r) for r in pil.itertuples())
            judul = f"{len(pil)} dari {len(semua)} kalimat"
        hasil.append({"tingkat": "chapter", "nama": c, "metode": metode, "k": len(teks), **metrik(semua, teks, c)})
        (D / f"{c}.md").write_text(f"# {c} — {metode} ({judul})\n\n{isi}\n", encoding="utf-8")
    for ar in arc:
        cs = [c for c in chs if ar["dari"] <= c <= ar["sampai"]]
        if len(cs) < 2:
            continue
        semua = df[df.chapter.isin(cs) & df.kandidat].reset_index(drop=True)
        if a.dari_berkas:
            f = D / f"arc_{ar['dari']}-{ar['sampai']}.md"
            if f.exists():
                teks = baca_md(f)
                hasil.append({"tingkat": "arc", "nama": ar["arc"], "metode": metode, "k": len(teks),
                              **metrik(semua, teks, f"{ar['arc']} ({ar['dari']}-{ar['sampai']})")})
            continue
        if metode in ("kobart_unit_cek", "kobart_unit_multi", "kobart_unit_multi_nama"):
            # tingkat 2 tanpa menulis ulang: SATU kalimat per chapter dari kalimat yang sudah lolos cek, yaitu yang
            # skor pemilih balonnya (pemilih.py) tertinggi dikurangi penalti mutu, urut sesuai cerita.
            # (Versi sebelumnya memakai sentralitas TextRank: skor fakta arc 1 0,63 -> 0,80 dengan pemilih.)
            kal = [(c, s) for c in cs for s in per_ch[c] if not s.startswith("(tidak ada")]
            E = embed(a.emb_eval, [s for _, s in kal])
            p = np.array([v for c in cs for v in skor_pemilih(c, [s for cc, s in kal if cc == c],
                                                                 E[[i for i, k in enumerate(kal) if k[0] == c]])])
            rel = (p - p.min()) / (np.ptp(p) or 1)
            mutu = np.array([mutu_kalimat(s) for _, s in kal])
            skor = rel + mutu
            pil = sorted(max((i for i in range(len(kal)) if kal[i][0] == c), key=lambda i: skor[i])
                         for c in cs if any(k[0] == c for k in kal))
            teks = [kal[i][1] for i in pil]
            isi = "\n".join(f"- [{kal[i][0]}] " + kal[i][1].replace("\n", " ") for i in pil)
        elif metode.startswith("kobart"):
            # tingkat 2: ringkasan chapter digabung, dipotong lagi, diringkas lagi
            pot = potong([f"[{c}] " + " ".join(per_ch[c]) for c in cs])
            teks = kobart(pot)
            isi = "\n".join(f"- {t}" for t in teks)
        else:
            kand = pd.concat([per_ch[c] for c in cs]).sort_values("urutan").reset_index(drop=True)
            pil = kand.iloc[pilih(kand, a.k_arc, "mmr_kw" if metode == "mmr_adegan" else metode, seed=1)]
            teks = pil.teks.tolist(); isi = "\n".join(baris(r, ch=True) for r in pil.itertuples())
        hasil.append({"tingkat": "arc", "nama": ar["arc"], "metode": metode, "k": len(teks),
                      **metrik(semua, teks, f"{ar['arc']} ({ar['dari']}-{ar['sampai']})")})
        (D / f"arc_{ar['dari']}-{ar['sampai']}.md").write_text(
            f"# Arc {ar['arc']} ({ar['dari']}–{ar['sampai']}) — {metode}\n\n{isi}\n", encoding="utf-8")
    print(f"{metode}: {time.time() - t0:.1f} dtk", flush=True)

if _DITOLAK:
    pd.DataFrame(_DITOLAK).to_csv(OUT / "kobart_unit_cek" / "ditolak.csv", index=False, encoding="utf-8-sig")
for m_, rows_ in _DITOLAK_M.items():
    pd.DataFrame(rows_).to_csv(OUT / m_ / "ditolak.csv", index=False, encoding="utf-8-sig")
M = pd.DataFrame(hasil)
if (OUT / "metrik.csv").exists():  # metode yang tidak dijalankan ulang tetap disimpan
    _L = pd.read_csv(OUT / "metrik.csv", encoding="utf-8-sig")
    M = pd.concat([_L[~_L.metode.isin(metodes)].drop(columns="set", errors="ignore"), M], ignore_index=True)
_lo, _, _hi = a.setel.partition("-")
_ada = M.rouge1.notna() if "rouge1" in M else pd.Series(False, index=M.index)
M["set"] = np.where(~_ada | (M.tingkat != "chapter"), "", np.where(M.nama.between(_lo, _hi or _lo), "setel", "uji"))
M.to_csv(OUT / "metrik.csv", index=False, encoding="utf-8-sig")
kol = [k for k in ["k", "js", "cakupan", "cak_emb", "ulang", "nama_asing", "rouge1", "rouge2", "rougeL", "sim_acuan", "rouge1_kal", "sim_kal"] if k in M]
print(M.groupby(["tingkat", "metode"], sort=False)[kol].mean().round(3).to_string())
uji_statistik(M)
