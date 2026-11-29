"""
ringkas_ver.py — EKSPERIMEN (2026-11-16): ringkasan per adegan KoBART + pemilihan kalimat oleh verifier terlatih (verifier.py).

  python ringkas_ver.py --ch ch145,ch156,...            # tulis ringkasan/kobart_unit_ver/ dan ringkasan/kobart_unit_ver_multi/
Metode:
  kobart_unit_ver        kalimat keluaran beam KoBART per unit adegan (= kobart_unit), dipertahankan bila skor verifier >= tau
  kobart_unit_ver_multi  kandidat: beam + 3 sampling top-p 0,9 (seed 0) per unit; buang rusak/kembar/hampir-kembar (cos > 0,92);
                         dipertahankan bila skor >= tau, maksimum 2 kalimat per unit (skor tertinggi), urut cerita
Pembanding: kobart_unit_cek (aturan cek atribusi v2). Semua kalimat kandidat + skor + keanggotaan disimpan di
evaluasi_manusia/uji_verifier/kandidat.csv untuk penilaian buta.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer
from transformers import BartForConditionalGeneration, PreTrainedTokenizerFast

import adegan
from verifier import Verifier

ap = argparse.ArgumentParser()
ap.add_argument("--ch", required=True)
ap.add_argument("--out_csv", default="evaluasi_manusia/uji_verifier/kandidat.csv")
ap.add_argument("--n_sampel", type=int, default=3, help="jumlah kandidat sampling top-p per unit (kandidat total = 1 beam + n_sampel)")
ap.add_argument("--sufiks", default="", help="akhiran nama folder keluaran, mis. _v2n8")
a = ap.parse_args()
chs = a.ch.split(",")
dev = "cuda" if torch.cuda.is_available() else "cpu"
KB = "EbanLee/kobart-summary-v3"
tok = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(KB, "tokenizer.json"))
mdl = BartForConditionalGeneration.from_pretrained(KB).to(dev).eval()
bos, eos, pad = mdl.config.bos_token_id, mdl.config.eos_token_id, mdl.config.pad_token_id
st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device=dev)
enc = lambda t: st.encode(list(t), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig")
tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
V = Verifier(tokoh.pembicara.tolist(), enc, df)
TAU = V.model["tau"]
split = lambda t: [k for k in re.split(r"(?<=[.!?])\s+", t) if k.strip()]


def kandidat(teks, n_sampel=a.n_sampel, max_len=128):
    ids = torch.tensor([[bos] + tok(teks)["input_ids"][:1020] + [eos]], device=dev)
    with torch.no_grad():
        g = mdl.generate(input_ids=ids, num_beams=4, max_length=max_len, no_repeat_ngram_size=3, early_stopping=True)
        out = [tok.decode(g[0], skip_special_tokens=True).strip()]
        torch.manual_seed(0)
        g = mdl.generate(input_ids=ids, do_sample=True, top_p=0.9, num_return_sequences=n_sampel, max_length=max_len,
                         no_repeat_ngram_size=3)
    return out + [t.strip() for t in tok.batch_decode(g, skip_special_tokens=True)]


NM = ("kobart_unit_ver" + a.sufiks, "kobart_unit_ver_multi" + a.sufiks)
for nama in NM:
    Path("ringkasan", nama).mkdir(parents=True, exist_ok=True)
rows = []
for c in chs:
    bc = df[df.chapter == c].sort_values("urutan")
    U = adegan.unit_chapter(bc, tok)
    pool = []  # (unit, cand, kalimat)
    for i, u in enumerate(U):
        for j, t in enumerate(kandidat(adegan.teks_unit(u))):
            pool += [(i, j, k) for k in split(t)]
    kal = [p[2] for p in pool]
    sk = V.skor(c, kal) if kal else np.array([])
    cek = [l[2:] for l in Path(f"ringkasan/kobart_unit_cek/{c}.md").read_text(encoding="utf-8").splitlines() if l.startswith("- ")]
    # ---- ver (beam saja): buang rusak/kembar, ambil p >= tau
    v1, lihat = [], set()
    for (i, j, k), p in zip(pool, sk):
        if j == 0 and not V.P.rusak(k) and k not in lihat and p >= TAU:
            v1.append(k); lihat.add(k)
    # ---- ver_multi: semua kandidat; buang rusak/kembar/hampir kembar; p >= tau; maks 2 per unit
    ok = [t for t in range(len(pool)) if not V.P.rusak(pool[t][2])]
    E = enc([pool[t][2] for t in ok]) if ok else np.zeros((0, 768))
    kept, v2_idx = [], []
    for r in sorted(range(len(ok)), key=lambda r: -sk[ok[r]]):
        t = ok[r]
        if sk[t] < TAU or any(E[r] @ E[q] > 0.92 or pool[t][2] == pool[ok[q]][2] for q in kept):
            continue
        if sum(pool[ok[q]][0] == pool[t][0] for q in kept) >= 2:
            continue
        kept.append(r); v2_idx.append(t)
    v2 = [pool[t][2] for t in sorted(v2_idx, key=lambda t: (pool[t][0], pool[t][1]))]
    for nama, lst in ((NM[0], v1), (NM[1], v2)):
        Path("ringkasan", nama, f"{c}.md").write_text(f"# {c} — {nama} ({len(lst)} kalimat dari {len(U)} unit adegan)\n\n"
                                                    + "\n".join(f"- {k}" for k in lst) + "\n", encoding="utf-8")
    v1s, v2s = set(v1), set(pool[t][2] for t in v2_idx)
    for (i, j, k), p in zip(pool, sk):
        rows.append(dict(chapter=c, unit=i, cand=j, kalimat=k, skor=round(float(p), 4), di_cek=k in cek, di_ver=(j == 0 and k in v1s),
                         di_ver_multi=k in v2s))
    print(c, f"unit {len(U)} | cek {len(cek)} | ver {len(v1)} | ver_multi {len(v2)}", flush=True)
Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(a.out_csv, index=False, encoding="utf-8-sig")
print("tersimpan:", a.out_csv, f"(tau {TAU:.3f})")
