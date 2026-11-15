"""
penting.py — label "adegan penting" untuk melatih pemilih isi (langkah 1 rencana pemilihan detail).

Ide: ringkasan chapter buatan Claude (acuan) menyebut kejadian yang penting. Setiap anak kalimat acuan diselaraskan
ke unit adegan (adegan.py) yang paling cocok isinya; unit yang terpakai = penting, sisanya = tidak penting.

Hanya chapter LATIH yang dipakai: acuan/ringkasan_latih.csv (61) + set setel ch001-ch016. Chapter set uji
(acuan lain di ringkasan_acuan.csv) dan ch173 tidak pernah disentuh.

Skor anak kalimat s terhadap unit u (dinormalisasi z per anak kalimat, lalu dijumlah):
  emb  rata-rata 2 kemiripan tertinggi (KR-SBERT) antara s dan balon-balon u
  lex  bobot IDF morfem isi s yang muncul di u (termasuk nama pembicara u) / bobot seluruh morfem s
Penyelarasan monoton (urutan acuan mengikuti urutan cerita) dengan pemrograman dinamis; mundur boleh tapi dikenai
penalti, karena acuan kadang menyebut latar belakang sesudahnya.

  python penting.py label     -> acuan/adegan_penting.csv  (+ acuan/penyelarasan_penting.csv: anak kalimat -> unit;
                                 acuan/balon_penting.csv: balon bukti tiap anak kalimat di unit terpilih)
  python penting.py cek       -> kecocokan dengan penyelarasan dari ringkasan per adegan (acuan/adegan_latih.csv)
"""
import argparse
import os
import re
import sys
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
import numpy as np
import pandas as pd

import adegan
from padat import _morf

ap = argparse.ArgumentParser()
ap.add_argument("aksi", choices=["label", "cek"])
ap.add_argument("--emb", default="snunlp/KR-SBERT-V40K-klueNLI-augSTS")
ap.add_argument("--tok", default="EbanLee/kobart-summary-v3")
ap.add_argument("--mundur", type=float, default=1.0, help="penalti (satuan z) bila anak kalimat mundur ke unit sebelumnya")
ap.add_argument("--n_bukti", type=int, default=3, help="balon bukti per anak kalimat")
a = ap.parse_args()
N_BUKTI = a.n_bukti
sys.stdout.reconfigure(encoding="utf-8")

UJI = {"ch173"}
_ac = pd.read_csv("acuan/ringkasan_acuan.csv", encoding="utf-8-sig")
_ac = _ac[_ac.tingkat == "chapter"]
UJI |= set(_ac.nama[~_ac.nama.between("ch001", "ch016")])
REF = {r.nama: r.ringkasan_ko for r in _ac[_ac.nama.between("ch001", "ch016")].itertuples()}
REF.update({r.nama: r.ringkasan_ko for r in pd.read_csv("acuan/ringkasan_latih.csv", encoding="utf-8-sig").itertuples()})
assert not set(REF) & UJI, "chapter uji ikut terpakai!"

PECAH = re.compile(r"(?<=[.!?])\s+|(?<=[고며서데만면])\s*,\s+|(?<=면서)\s+|(?<=지만)\s+|(?<=는데)\s+")


def anak_kalimat(t):
    out = []
    for s in PECAH.split(str(t)):
        s = s.strip(" ,")
        if len(re.findall(r"[가-힣]", s)) >= 10:
            out.append(s)
        elif out and s:
            out[-1] += " " + s
    return out


_ST = {}


def enc(t):
    if not _ST:
        import torch
        from sentence_transformers import SentenceTransformer
        _ST[0] = SentenceTransformer(a.emb, device="cuda" if torch.cuda.is_available() else "cpu")
    return _ST[0].encode(list(t), batch_size=128, normalize_embeddings=True, show_progress_bar=False)


def z(x):
    return (x - x.mean()) / (x.std() or 1)


def selaraskan(S):
    """S: skor [anak kalimat x unit]. Hasil: unit terpilih per anak kalimat (DP, maju bebas, mundur dipenalti)."""
    n, m = S.shape
    V = S[0].copy(); B = np.zeros((n, m), int)
    for i in range(1, n):
        # dari unit j' ke j: penalti bila j < j'
        T = V[:, None] - a.mundur * (np.arange(m)[None, :] < np.arange(m)[:, None])
        B[i] = T.argmax(0); V = T.max(0) + S[i]
    j = [int(V.argmax())]
    for i in range(n - 1, 0, -1):
        j.append(int(B[i, j[-1]]))
    return j[::-1]


def siapkan():
    from huggingface_hub import hf_hub_download
    from transformers import PreTrainedTokenizerFast
    # sama dengan ringkasan.py: AutoTokenizer di transformers 5 salah mengenali tokenizer KoBART
    tok = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(a.tok, "tokenizer.json"))
    d = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan")
    d["teks"] = d.teks.astype(str).str.replace("\n", " ")
    from sklearn.feature_extraction.text import TfidfVectorizer
    semua = d.teks.map(_morf)
    idf = TfidfVectorizer(analyzer=lambda x: x, min_df=1).fit(semua)
    IDF = dict(zip(idf.get_feature_names_out(), idf.idf_))
    return tok, d, IDF


def skor_chapter(c, U, IDF):
    kal = anak_kalimat(REF[c])
    Ek = enc(kal)
    emb = np.zeros((len(kal), len(U))); lex = np.zeros_like(emb)
    Mk = [set(_morf(s)) for s in kal]
    per_balon = []  # per unit: (kemiripan [anak kalimat x balon], lex [anak kalimat x balon])
    for j, u in enumerate(U):
        Eb = enc(u.teks.tolist())
        s = Ek @ Eb.T
        emb[:, j] = np.sort(s, 1)[:, -2:].mean(1) if s.shape[1] > 1 else s[:, 0]
        mb = [set(_morf(t)) | {str(p)} for t, p in zip(u.teks, u.pembicara)]
        mu = set().union(*mb)
        lb = np.zeros_like(s)
        for i, mk in enumerate(Mk):
            tot = sum(IDF.get(w, 5) for w in mk) or 1
            lex[i, j] = sum(IDF.get(w, 5) for w in mk & mu) / tot
            lb[i] = [sum(IDF.get(w, 5) for w in mk & m) / tot for m in mb]
        per_balon.append((s, lb))
    S = np.array([z(emb[i]) + z(lex[i]) for i in range(len(kal))])
    return kal, S, emb, lex, per_balon


if a.aksi == "label":
    tok, d, IDF = siapkan()
    unit_rows, sel_rows, balon_rows = [], [], []
    for c in sorted(REF):
        U = adegan.unit_chapter(d[d.chapter == c], tok)
        kal, S, emb, lex, PB = skor_chapter(c, U, IDF)
        pil = selaraskan(S)
        bebas = S.argmax(1)
        for i, (s, j) in enumerate(zip(kal, pil)):
            o = np.argsort(-S[i])
            sel_rows.append({"chapter": c, "no": i + 1, "anak_kalimat": s, "unit": j + 1, "unit_bebas": int(bebas[i]) + 1,
                             "skor": round(S[i, j], 2), "selisih_kedua": round(S[i, o[0]] - S[i, o[1]], 2) if len(o) > 1 else 9,
                             "emb": round(emb[i, j], 3), "lex": round(lex[i, j], 3)})
            # balon bukti: di unit terpilih, balon dengan skor gabungan (z kemiripan + z lex) tertinggi
            sb, lb = PB[j]
            g = z(sb[i]) + z(lb[i])
            for r_, k_ in enumerate(np.argsort(-g)[:N_BUKTI]):
                balon_rows.append({"chapter": c, "unit": j + 1, "no": i + 1, "peringkat": r_ + 1,
                                   "bubble_id": U[j].bubble_id.iloc[k_], "skor": round(float(g[k_]), 2),
                                   "pembicara": U[j].pembicara.iloc[k_], "teks": U[j].teks.iloc[k_]})
        for j, u in enumerate(U):
            k = [i + 1 for i, p in enumerate(pil) if p == j]
            unit_rows.append({"chapter": c, "unit": j + 1, "balon_awal": u.bubble_id.iloc[0],
                              "balon_akhir": u.bubble_id.iloc[-1], "n_balon": len(u),
                              "posisi": round((j + 0.5) / len(U), 3), "n_anak_kalimat": len(k), "penting": int(bool(k)),
                              "anak_kalimat": ",".join(map(str, k))})
        print(c, f"{len(U)} unit, {len(kal)} anak kalimat, penting {sum(r['penting'] for r in unit_rows if r['chapter'] == c)}")
    P = pd.DataFrame(unit_rows); A = pd.DataFrame(sel_rows)
    P.to_csv("acuan/adegan_penting.csv", index=False, encoding="utf-8-sig")
    A.to_csv("acuan/penyelarasan_penting.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(balon_rows).to_csv("acuan/balon_penting.csv", index=False, encoding="utf-8-sig")
    print(f"\n{P.chapter.nunique()} chapter, {len(P)} unit, penting {P.penting.sum()} ({P.penting.mean():.0%}); "
          f"{len(A)} anak kalimat, DP = argmax bebas: {(A.unit == A.unit_bebas).mean():.0%}")

if a.aksi == "cek":
    # pembanding: selaraskan anak kalimat acuan chapter ke RINGKASAN PER ADEGAN (teks naratif vs naratif, lebih andal)
    L = pd.read_csv("acuan/adegan_latih.csv", encoding="utf-8-sig")
    A = pd.read_csv("acuan/penyelarasan_penting.csv", encoding="utf-8-sig")
    P = pd.read_csv("acuan/adegan_penting.csv", encoding="utf-8-sig")
    hasil = []
    for c, g in L.groupby("chapter"):
        pc = P[P.chapter == c]
        if len(pc) != len(g) or (pc.balon_awal.values != g.balon_awal.values).any():
            print(c, "unit tidak sama, dilewati"); continue
        a_c = A[A.chapter == c].sort_values("no")
        Eu = enc(g.ringkasan_ko.tolist()); Ek = enc(a_c.anak_kalimat.tolist())
        S = Ek @ Eu.T
        for (r, s) in zip(a_c.itertuples(), S):
            o = np.argsort(-s)
            hasil.append({"chapter": c, "no": r.no, "unit_balon": r.unit, "unit_ringkasan": int(o[0]) + 1,
                          "yakin": float(s[o[0]] - s[o[1]]) if len(o) > 1 else 1.0, "anak_kalimat": r.anak_kalimat})
    H = pd.DataFrame(hasil)
    H["sama"] = H.unit_balon == H.unit_ringkasan
    H["dekat"] = (H.unit_balon - H.unit_ringkasan).abs() <= 1
    print(f"{H.chapter.nunique()} chapter, {len(H)} anak kalimat: sama {H.sama.mean():.0%}, selisih <=1 unit {H.dekat.mean():.0%}")
    y = H[H.yakin >= 0.1]
    print(f"  bila pembanding yakin (selisih >= 0,1; {len(y)} anak kalimat): sama {y.sama.mean():.0%}")
    # kecocokan pada tingkat label unit (penting / tidak)
    lab_b, lab_r = set(zip(H.chapter, H.unit_balon)), set(zip(H.chapter, H.unit_ringkasan))
    semua = set(zip(P[P.chapter.isin(H.chapter)].chapter, P[P.chapter.isin(H.chapter)].unit))
    tp = len(lab_b & lab_r); fp = len(lab_b - lab_r); fn = len(lab_r - lab_b); tn = len(semua) - tp - fp - fn
    print(f"  label unit: setuju {(tp + tn) / len(semua):.0%} dari {len(semua)} unit; presisi {tp / (tp + fp):.0%}, recall {tp / (tp + fn):.0%}")
    H.to_csv("acuan/cek_penyelarasan_penting.csv", index=False, encoding="utf-8-sig")
