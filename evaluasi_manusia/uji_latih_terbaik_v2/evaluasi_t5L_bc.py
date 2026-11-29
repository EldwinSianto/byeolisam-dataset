"""evaluasi_t5L_bc.py — Step 3: bangkitkan t5L_bc_beam (ch001-ch016) dan hitung metrik otomatis vs baseline."""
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from kiwipiepy import Kiwi
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerFast

import adegan
import cek_atribusi as C
from bersih_dan_entitas import KB_MODEL, NLI_BASE_MODEL, SPLIT, bersih_gabung_v2_lines, make_premise, split_clauses

BASE = Path("evaluasi_manusia/uji_latih_terbaik_v2")
KEL = BASE / "keluaran/t5L_bc_beam"
KEL.mkdir(parents=True, exist_ok=True)
MOD_T5L = Path("model/t5L_bc_s0")
MOD_MNLI = Path("model/manhwa_nli_s0")
CHS = [f"ch{i:03d}" for i in range(1, 17)]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EOS, PAD = 1, 0
TAU_STD = 0.80
TAU_APP = 0.96

df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
df["teks"] = df["teks"].astype(str).str.replace("\n", " ")
tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(KB_MODEL, "tokenizer.json"))

CACHE = BASE / "ch16_t5L_lines.json"
ch_lines_map = {}

# 1. Generate t5L_bc_beam pada ch001-ch016
need_gen = any(not (KEL / f"{c}.md").exists() for c in CHS) or not CACHE.exists()
if need_gen:
    print("Memuat model/t5L_bc_s0 dan membangkitkan beam 0 (ch001-ch016)...", flush=True)
    tok_t5 = PreTrainedTokenizerFast(
        tokenizer_file=str(MOD_T5L / "tokenizer.json"), eos_token="</s>", pad_token="<pad>", unk_token="<unk>"
    )
    mdl = AutoModelForSeq2SeqLM.from_pretrained(MOD_T5L).to(DEV).eval()
    mdl.config.use_cache = True

    for c in CHS:
        U = adegan.unit_chapter(df[df["chapter"] == c], tok_seg)
        ch_lines = []
        kal = []
        for u in U:
            lines = bersih_gabung_v2_lines(u)
            ch_lines.extend(lines)
            x_txt = "\n".join(lines)
            ids = torch.tensor([[i for i in tok_t5(x_txt)["input_ids"] if i != EOS][:999] + [EOS]], device=DEV)
            with torch.no_grad():
                g = mdl.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    num_beams=4,
                    num_return_sequences=1,
                    max_length=128,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
            r = tok_t5.decode(g[0], skip_special_tokens=False).replace("<pad>", "").replace("</s>", "").strip()
            r = re.sub(r"#Person\d+#", "", r).strip()
            kal.extend(SPLIT(r))
        ch_lines_map[c] = ch_lines
        (KEL / f"{c}.md").write_text(
            f"# {c} — t5L_bc_beam ({len(kal)} kalimat dari {len(U)} unit adegan)\n\n" + "\n".join(f"- {k}" for k in kal) + "\n",
            encoding="utf-8",
        )
        print(f"  {c}: {len(U)} unit -> {len(kal)} kalimat", flush=True)

    CACHE.write_text(json.dumps(ch_lines_map, ensure_ascii=False), encoding="utf-8")
    del mdl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
else:
    ch_lines_map = json.loads(CACHE.read_text(encoding="utf-8"))

# 2. Muat verifier non-LLM: KR-SBERT + cek_atribusi + KLUE-NLI + Manhwa-NLI
print("Memuat KR-SBERT, KLUE-NLI, & Manhwa-NLI...", flush=True)
st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device=DEV)
enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
Pn = C.Penyaring(tokoh["pembicara"].tolist(), enc)

klue_tok = AutoTokenizer.from_pretrained(NLI_BASE_MODEL, local_files_only=True)
klue_mdl = AutoModelForSequenceClassification.from_pretrained(NLI_BASE_MODEL, local_files_only=True).to(DEV).eval()
mnli_tok = AutoTokenizer.from_pretrained(MOD_MNLI)
mnli_mdl = AutoModelForSequenceClassification.from_pretrained(MOD_MNLI).to(DEV).eval()


def score_nli(sents, line_pool, E_pool):
    if not sents:
        return [], [], []
    prems3 = [make_premise(s, line_pool, E_pool, enc, top_k=3) for s in sents]
    prems8 = [make_premise(s, line_pool, E_pool, enc, top_k=8) for s in sents]

    pe_kl, pc_kl = [], []
    for i in range(0, len(sents), 16):
        inp = klue_tok(
            prems3[i : i + 16], sents[i : i + 16], padding=True, truncation=True, max_length=508, return_token_type_ids=False, return_tensors="pt"
        ).to(DEV)
        with torch.no_grad():
            pr = torch.softmax(klue_mdl(**inp).logits, dim=-1).cpu().numpy()
        pe_kl.extend(pr[:, 0].tolist())
        pc_kl.extend(pr[:, 2].tolist())

    pf_mn = []
    for i in range(0, len(sents), 16):
        inp = mnli_tok(
            prems8[i : i + 16], sents[i : i + 16], padding=True, truncation=True, max_length=508, return_token_type_ids=False, return_tensors="pt"
        ).to(DEV)
        with torch.no_grad():
            pr = torch.softmax(mnli_mdl(**inp).logits, dim=-1).cpu().numpy()
        pf_mn.extend(pr[:, 1].tolist())
    return pe_kl, pc_kl, pf_mn


# 3. Evaluasi otomatis semua 4 metode
kiwi = Kiwi()
KEEP = ("NNG", "NNP", "VV", "VA", "XR", "MAG", "SL")
morf = lambda t: [tok.form + ("다" if tok.tag in ("VV", "VA") else "") for tok in kiwi.tokenize(t) if tok.tag.startswith(KEEP)]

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
_f = lambda p, r: 2 * p * r / (p + r) if p + r else 0.0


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
        return dict(rouge1_kal=0.0, rougeL_kal=0.0, sim_kal=0.0)
    s_morf = morf(" ".join(kal))
    Es = enc(kal)
    r1, rl, sa = skor_acuan(s_morf, Es, c)
    lain = [skor_acuan(s_morf, Es, oc) for oc in ACUAN_CH if oc != c]
    return dict(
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
    ("t5L_lama", Path("evaluasi_manusia/uji_bersih_input/keluaran/t5_large_asli")),
    ("t5_bc_beam", Path("evaluasi_manusia/uji_latih_terbaik/keluaran/t5_bc_beam")),
    ("t5L_bc_beam", KEL),
]

ch_emb = {c: enc(ch_lines_map[c]) for c in CHS}
rows = []
for mname, mdir in METODE_DIRS:
    for c in CHS:
        kal = [ln[2:].strip() for ln in (mdir / f"{c}.md").read_text(encoding="utf-8").splitlines() if ln.startswith("- ")]
        d_ch = df[df["chapter"] == c]
        pe_kl, pc_kl, pf_mn = score_nli(kal, ch_lines_map[c], ch_emb[c])
        lol, al = Pn.saring(kal, d_ch)
        lol_set = set(lol)
        chk = sum(1 for k in kal if Pn.klausa(k))
        ver = sum(1 for k, a in zip(kal, al) if Pn.klausa(k) and a == "")

        masks = [
            ("semua", [True] * len(kal)),
            ("+ cek", [k in lol_set for k in kal]),
            ("+ cek + klue_nli", [k in lol_set and pc < 0.5 for k, pc in zip(kal, pc_kl)]),
            (f"+ cek + manhwa_nli ({TAU_STD:.2f})", [k in lol_set and pf >= TAU_STD for k, pf in zip(kal, pf_mn)]),
            (f"+ cek + manhwa_nli ({TAU_APP:.2f})", [k in lol_set and pf >= TAU_APP for k, pf in zip(kal, pf_mn)]),
        ]
        for sar_nm, mk in masks:
            sub = [k for k, m in zip(kal, mk) if m]
            pf_sub = [v for v, m in zip(pf_mn, mk) if m]
            pc_sub = [v for v, m in zip(pc_kl, mk) if m]
            met = hitung_kalibrasi(sub, c)
            rows.append(
                dict(
                    metode=mname,
                    saring=sar_nm,
                    chapter=c,
                    n_kalimat=len(sub),
                    terverifikasi=ver,
                    bisa_dicek=chk,
                    lolos_dr_yg_dicek=(ver / chk) if chk else np.nan,
                    mean_p_fact=float(np.mean(pf_sub)) if pf_sub else np.nan,
                    mean_p_contra_klue=float(np.mean(pc_sub)) if pc_sub else np.nan,
                    nama_asing=hitung_nama_asing(sub, d_ch),
                    **met,
                )
            )

P_df = pd.DataFrame(rows)
P_df.round(4).to_csv(BASE / "hasil_per_ch_v2.csv", index=False, encoding="utf-8-sig")

S_df = (
    P_df.groupby(["metode", "saring"], sort=False)
    .agg(
        kalimat_per_ch=("n_kalimat", "mean"),
        terverifikasi_per_ch=("terverifikasi", "mean"),
        lolos_dr_yg_dicek=("lolos_dr_yg_dicek", "mean"),
        mean_p_fact=("mean_p_fact", "mean"),
        mean_p_contra_klue=("mean_p_contra_klue", "mean"),
        nama_asing=("nama_asing", "mean"),
        rouge1_kal=("rouge1_kal", "mean"),
        rougeL_kal=("rougeL_kal", "mean"),
        sim_kal=("sim_kal", "mean"),
    )
    .reset_index()
)
S_df.round(4).to_csv(BASE / "hasil_otomatis_v2.csv", index=False, encoding="utf-8-sig")

print("\n=== HASIL OTOMATIS ch001-ch016 (T5-large B+C v2 vs Baseline) ===")
print(S_df.round(3).to_string(index=False))
