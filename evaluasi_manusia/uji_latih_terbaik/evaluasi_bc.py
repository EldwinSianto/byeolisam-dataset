"""evaluasi_bc.py — Evaluasi model T5 base hasil training baru (model/t5_bc_s0) di set setel ch001-ch016.

Menghasilkan:
  - keluaran/t5_bc_beam/chNNN.md   (beam terbaik ke-0, input bersih_gabung)
  - keluaran/t5_bc_rerank/chNNN.md (pemilihan top-4 beam memakai KR-SBERT + cek_atribusi + KLUE-NLI)
  - hasil_otomatis_bc.csv & hasil_per_ch_bc.csv (membandingkan kobart_asli, t5_base_lama, t5_bc_beam, t5_bc_rerank
    pada kondisi semua, + cek, dan + cek + nli)
"""
import csv
import gc
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from kiwipiepy import Kiwi
from scipy.stats import wilcoxon
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerFast

import adegan
import cek_atribusi as C

BASE = Path("evaluasi_manusia/uji_latih_terbaik")
KEL = BASE / "keluaran"
KEL.mkdir(parents=True, exist_ok=True)
OUT_DIR = Path("model/t5_bc_s0")
NLI_MODEL = "Huffon/klue-roberta-base-nli"
KB_MODEL = "EbanLee/kobart-summary-v3"
CHS = [f"ch{i:03d}" for i in range(1, 17)]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EOS, PAD = 1, 0

RE_PURE_NOISE = re.compile(r"[\s.,!?~…;:\-'\"·•()\[\]<>♡♥☆★ㅋㅎㅠㅜㅡ_+=/*#@$%^&|\\zZ]+")
SPLIT = lambda t: [k for k in re.split(r"(?<=[.!?])\s+", t) if k.strip()]


def is_pure_noise(teks):
    return len(RE_PURE_NOISE.sub("", str(teks).strip())) == 0


def bersih_gabung_lines(u):
    rows = []
    for r in u.itertuples():
        t = re.sub(r"\s+", " ", str(r.teks).replace("\n", " ")).strip()
        if is_pure_noise(t):
            continue
        nm = adegan.nama_kr(r.pembicara)
        tag = "" if nm == "내레이션" else {"pikiran": "(속마음)", "tulisan": "(글)"}.get(r.tipe, "")
        key = (r.pembicara, r.tipe)
        if rows and rows[-1][0] == key and r.pembicara != "Unknown":
            rows[-1][2] += " " + t
        else:
            rows.append([key, nm + tag, t])
    if not rows:
        return adegan.teks_unit(u).splitlines()
    return [f"{lbl}: {isi}" for _, lbl, isi in rows]


df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
df["teks"] = df["teks"].astype(str).str.replace("\n", " ")
tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")

tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(KB_MODEL, "tokenizer.json"))
tok_t5 = PreTrainedTokenizerFast(
    tokenizer_file=str(OUT_DIR / "tokenizer.json"), eos_token="</s>", pad_token="<pad>", unk_token="<unk>"
)

# 1. Generate top-4 beam per unit pada ch001-ch016 (cache ke beams_16ch.json)
BEAMS_CACHE = BASE / "beams_16ch.json"
if BEAMS_CACHE.exists():
    print("Memuat cache beams_16ch.json...", flush=True)
    units_data = json.loads(BEAMS_CACHE.read_text(encoding="utf-8"))
else:
    print("Memuat model/t5_bc_s0 dan membangkitkan top-4 beam...", flush=True)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(OUT_DIR).to(DEV).eval()

    units_data = {}
    for c in CHS:
        U = adegan.unit_chapter(df[df["chapter"] == c], tok_seg)
        c_units = []
        for u in U:
            lines = bersih_gabung_lines(u)
            x_txt = "\n".join(lines)
            ids = torch.tensor([[i for i in tok_t5(x_txt)["input_ids"] if i != EOS][:999] + [EOS]], device=DEV)
            with torch.no_grad():
                g = mdl.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    num_beams=4,
                    num_return_sequences=4,
                    max_length=128,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
            beams = []
            for dec in g:
                r = tok_t5.decode(dec, skip_special_tokens=False).replace("<pad>", "").replace("</s>", "").strip()
                r = re.sub(r"#Person\d+#", "", r).strip()
                beams.append(SPLIT(r))
            c_units.append([lines, beams])
        units_data[c] = c_units

    BEAMS_CACHE.write_text(json.dumps(units_data, ensure_ascii=False), encoding="utf-8")
    del mdl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# 2. Muat verifier kecil non-LLM: KR-SBERT + cek_atribusi + KLUE-NLI
print("Memuat KR-SBERT & KLUE-NLI (Huffon/klue-roberta-base-nli)...", flush=True)
st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device=DEV)
enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
Pn = C.Penyaring(tokoh["pembicara"].tolist(), enc)

nli_tok = AutoTokenizer.from_pretrained(NLI_MODEL)
nli_mdl = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).to(DEV).eval()
# Verifikasi indeks label: 0=ENTAILMENT, 1=NEUTRAL, 2=CONTRADICTION
assert nli_mdl.config.id2label[0].upper().startswith("ENTAIL") and nli_mdl.config.id2label[2].upper().startswith("CONTRA")


def nli_scores(sents, line_pool, E_pool):
    """Kembalikan list (p_entail, p_neutral, p_contra) per kalimat terhadap top-3 baris terdekat di line_pool."""
    if not sents or not line_pool:
        return [(0.0, 1.0, 0.0) for _ in sents]
    Es = enc(sents)
    prems = []
    for e in Es:
        sim = E_pool @ e
        top_idx = sorted(np.argsort(-sim)[:3].tolist())
        prems.append("\n".join(line_pool[j] for j in top_idx))
    out = []
    for i in range(0, len(sents), 16):
        inp = nli_tok(
            prems[i : i + 16],
            sents[i : i + 16],
            padding=True,
            truncation=True,
            max_length=508,
            return_token_type_ids=False,
            return_tensors="pt",
        ).to(DEV)
        with torch.no_grad():
            probs = torch.softmax(nli_mdl(**inp).logits, dim=-1).cpu().numpy()
        for p in probs:
            out.append((float(p[0]), float(p[1]), float(p[2])))
    return out


# 3. Tulis keluaran t5_bc_beam & t5_bc_rerank
(KEL / "t5_bc_beam").mkdir(parents=True, exist_ok=True)
(KEL / "t5_bc_rerank").mkdir(parents=True, exist_ok=True)

for c in CHS:
    d_ch = df[df["chapter"] == c]
    kal_beam0 = []
    kal_rerank = []
    for lines, beams in units_data[c]:
        kal_beam0.extend(beams[0])
        E_u = enc(lines)
        best_sc = -1e9
        best_sents = beams[0]
        for b_idx, sents in enumerate(beams):
            if not sents:
                sc = -10.0
            else:
                lol, al = Pn.saring(sents, d_ch)
                lol_set = set(lol)
                nli = nli_scores(sents, lines, E_u)
                sc_list = []
                for s, a, (pe, _, pc) in zip(sents, al, nli):
                    rus = 1.0 if a in ("rusak", "kembar") else 0.0
                    lok = 1.0 if (s in lol_set) else 0.0
                    sc_list.append((pe - pc) + 0.5 * lok - 0.5 * rus)
                sc = float(np.mean(sc_list))
            if sc > best_sc + 1e-9:
                best_sc = sc
                best_sents = sents
        kal_rerank.extend(best_sents)
    (KEL / "t5_bc_beam" / f"{c}.md").write_text(
        f"# {c} — t5_bc_beam ({len(kal_beam0)} kalimat dari {len(units_data[c])} unit adegan)\n\n"
        + "\n".join(f"- {k}" for k in kal_beam0)
        + "\n",
        encoding="utf-8",
    )
    (KEL / "t5_bc_rerank" / f"{c}.md").write_text(
        f"# {c} — t5_bc_rerank ({len(kal_rerank)} kalimat dari {len(units_data[c])} unit adegan)\n\n"
        + "\n".join(f"- {k}" for k in kal_rerank)
        + "\n",
        encoding="utf-8",
    )


# 4. Evaluasi otomatis semua 4 metode (kobart_asli, t5_base_lama, t5_bc_beam, t5_bc_rerank)
kiwi = Kiwi()
KEEP = ("NNG", "NNP", "VV", "VA", "XR", "MAG", "SL")


def morf(t):
    return [tok.form + ("다" if tok.tag in ("VV", "VA") else "") for tok in kiwi.tokenize(t) if tok.tag.startswith(KEEP)]


ACUAN = {r["nama"]: r["ringkasan_ko"] for r in csv.DictReader(open("acuan/ringkasan_acuan.csv", encoding="utf-8-sig"))}
ACUAN_CH = sorted([k for k in ACUAN if re.fullmatch(r"ch\d{3}", k)])
_KA = {nm: (morf(ACUAN[nm]), enc(SPLIT(ACUAN[nm]))) for nm in ACUAN_CH}

NAMA = {}
for s in tokoh[tokoh["jenis"] == "tokoh bernama"]["pembicara"]:
    if re.fullmatch(r"[가-힣]{2,4}", str(s)):
        NAMA[s] = s
        if len(s) == 3:
            NAMA[s[1:]] = s
POLA_NAMA = re.compile("|".join(sorted(NAMA, key=len, reverse=True)))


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


def skor_acuan(s_morf, Es, nama_ref):
    r_morf, Ea = _KA[nama_ref]
    cs_, cr = Counter(s_morf), Counter(r_morf)
    ov = sum((cs_ & cr).values())
    r1 = _f(ov / max(sum(cs_.values()), 1), ov / max(sum(cr.values()), 1))
    l = _lcs(s_morf, r_morf)
    rl = _f(l / max(len(s_morf), 1), l / max(len(r_morf), 1))
    sa = _f(float((Es @ Ea.T).max(1).mean()), float((Es @ Ea.T).max(0).mean())) if len(Es) else 0.0
    return r1, rl, sa


def hitung_kalibrasi(kal, c):
    if not kal:
        return dict(rouge1=0.0, rougeL=0.0, sim_acuan=0.0, rouge1_kal=0.0, rougeL_kal=0.0, sim_kal=0.0)
    s_morf = morf(" ".join(kal))
    Es = enc(kal)
    r1, rl, sa = skor_acuan(s_morf, Es, c)
    lain = [skor_acuan(s_morf, Es, oc) for oc in ACUAN_CH if oc != c]
    return dict(
        rouge1=r1,
        rougeL=rl,
        sim_acuan=sa,
        rouge1_kal=r1 - float(np.mean([x[0] for x in lain])),
        rougeL_kal=rl - float(np.mean([x[1] for x in lain])),
        sim_kal=sa - float(np.mean([x[2] for x in lain])),
    )


def hitung_nama_asing(kal, d_ch):
    sumber = " ".join(d_ch["teks"].astype(str)) + " " + " ".join(d_ch["pembicara"].astype(str))
    nm = [NAMA[x] for t in kal for x in POLA_NAMA.findall(t)]
    return sum(1 for x in nm if x not in sumber and x[1:] not in sumber) / len(nm) if nm else 0.0


METODE_DIRS = [
    ("kobart_asli", Path("evaluasi_manusia/uji_bersih_input/keluaran/kobart_asli")),
    ("t5_base_lama", Path("evaluasi_manusia/uji_bersih_input/keluaran/t5_base_asli")),
    ("t5_bc_beam", KEL / "t5_bc_beam"),
    ("t5_bc_rerank", KEL / "t5_bc_rerank"),
]

per_ch_rows = []
for mname, mdir in METODE_DIRS:
    for c in CHS:
        kal = [ln[2:].strip() for ln in (mdir / f"{c}.md").read_text(encoding="utf-8").splitlines() if ln.startswith("- ")]
        d_ch = df[df["chapter"] == c]
        ch_lines = [ln for lines, _ in units_data[c] for ln in lines]
        E_ch = enc(ch_lines)
        nli = nli_scores(kal, ch_lines, E_ch)
        lol, al = Pn.saring(kal, d_ch)
        lol_set = set(lol)
        chk = sum(1 for k in kal if Pn.klausa(k))
        ver = sum(1 for k, a in zip(kal, al) if Pn.klausa(k) and a == "")

        kal_cek = [k for k in kal if k in lol_set]
        kal_cek_nli = [k for k, (_, _, pc) in zip(kal, nli) if k in lol_set and pc < 0.5]

        for sar_nm, subset in (("semua", kal), ("+ cek", kal_cek), ("+ cek + nli", kal_cek_nli)):
            idx_sub = [i for i, k in enumerate(kal) if k in set(subset)] if sar_nm != "semua" else list(range(len(kal)))
            # Pertahankan urutan dan jumlah persis subset
            if sar_nm == "semua":
                nli_sub = nli
            elif sar_nm == "+ cek":
                nli_sub = [nv for k, nv in zip(kal, nli) if k in lol_set]
            else:
                nli_sub = [nv for k, nv in zip(kal, nli) if k in lol_set and nv[2] < 0.5]
            met = hitung_kalibrasi(subset, c)
            per_ch_rows.append(
                dict(
                    metode=mname,
                    saring=sar_nm,
                    chapter=c,
                    n_kalimat=len(subset),
                    terverifikasi=ver,
                    bisa_dicek=chk,
                    lolos_dr_yg_dicek=(ver / chk) if chk else np.nan,
                    mean_p_entail=float(np.mean([x[0] for x in nli_sub])) if nli_sub else np.nan,
                    mean_p_contra=float(np.mean([x[2] for x in nli_sub])) if nli_sub else np.nan,
                    contra_gt50_pct=float(np.mean([x[2] >= 0.5 for x in nli_sub])) if nli_sub else np.nan,
                    nama_asing=hitung_nama_asing(subset, d_ch),
                    **met,
                )
            )

P_df = pd.DataFrame(per_ch_rows)
P_df.round(4).to_csv(BASE / "hasil_per_ch_bc.csv", index=False, encoding="utf-8-sig")

S_df = (
    P_df.groupby(["metode", "saring"], sort=False)
    .agg(
        kalimat_per_ch=("n_kalimat", "mean"),
        terverifikasi_per_ch=("terverifikasi", "mean"),
        lolos_dr_yg_dicek=("lolos_dr_yg_dicek", "mean"),
        mean_p_entail=("mean_p_entail", "mean"),
        mean_p_contra=("mean_p_contra", "mean"),
        contra_gt50_pct=("contra_gt50_pct", "mean"),
        nama_asing=("nama_asing", "mean"),
        rouge1_kal=("rouge1_kal", "mean"),
        rougeL_kal=("rougeL_kal", "mean"),
        sim_kal=("sim_kal", "mean"),
    )
    .reset_index()
)
S_df.round(4).to_csv(BASE / "hasil_otomatis_bc.csv", index=False, encoding="utf-8-sig")

print("\n=== HASIL OTOMATIS ch001-ch016 (t5_bc vs baseline) ===")
print(S_df.round(3).to_string(index=False))

print("\n=== UJI WILCOXON PER CHAPTER (n=16) ===")
for m_new in ("t5_bc_beam", "t5_bc_rerank"):
    for m_ref in ("t5_base_lama", "kobart_asli"):
        for sar in ("semua", "+ cek", "+ cek + nli"):
            a_df = P_df[(P_df["metode"] == m_new) & (P_df["saring"] == sar)].set_index("chapter").loc[CHS]
            b_df = P_df[(P_df["metode"] == m_ref) & (P_df["saring"] == sar)].set_index("chapter").loc[CHS]
            for metric in ("lolos_dr_yg_dicek", "mean_p_contra", "rougeL_kal", "sim_kal"):
                if sar != "semua" and metric == "lolos_dr_yg_dicek":
                    continue
                d = (a_df[metric] - b_df[metric]).dropna()
                p = float(wilcoxon(a_df.loc[d.index, metric], b_df.loc[d.index, metric]).pvalue) if (d != 0).any() else 1.0
                print(f"{m_new:12s} - {m_ref:12s} [{sar:11s}] {metric:17s}: {d.mean():+.4f} (menang {int((d>0).sum())}/{len(d)}, p={p:.3f})")
