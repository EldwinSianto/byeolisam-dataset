"""bangkitkan_v3.py — Bangkitkan kandidat multi-beam v3 (ch001-ch016), reranking Manhwa-NLI, evaluasi otomatis, & lembar buta_bc3."""
import csv
import gc
import json
import os
import random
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
from util_v3 import (
    KB_MODEL,
    NLI_BASE_MODEL,
    SPLIT,
    PenyaringV3,
    batch_manhwa_nli,
    bersih_gabung_v3_lines,
    bersihkan_kalimat_keluaran,
    make_premise,
    salvage_second_clause,
    split_clauses,
)

BASE = Path("evaluasi_manusia/uji_latih_terbaik_v3")
KEL = BASE / "keluaran"
KEL.mkdir(parents=True, exist_ok=True)
BUTA3 = BASE / "buta_bc3"
BUTA3.mkdir(parents=True, exist_ok=True)

MOD_T5B = Path("model/t5_bc_s0")
MOD_T5L = Path("model/t5L_bc_s0")
MOD_MNLI = Path("model/manhwa_nli_s0")
CHS = [f"ch{i:03d}" for i in range(1, 17)]
BLIND_CHS = ["ch001", "ch004", "ch007", "ch010", "ch013", "ch016"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EOS = 1

df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
df["teks"] = df["teks"].astype(str).str.replace("\n", " ")
tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(KB_MODEL, "tokenizer.json"))

CACHE_BEAMS = BASE / "kandidat_16ch_v3.json"

# 1. Bangkitkan 6-beam T5-base B+C + 4-beam T5-large B+C pada input bersih_gabung_v3
if not CACHE_BEAMS.exists():
    units_v3 = {c: [] for c in CHS}
    for c in CHS:
        U = adegan.unit_chapter(df[df["chapter"] == c], tok_seg)
        for u in U:
            units_v3[c].append({"lines": bersih_gabung_v3_lines(u), "beams_t5b": [], "beams_t5L": []})

    print("1a) Memuat model/t5_bc_s0 (6-beam per unit, ch001-ch016)...", flush=True)
    tok_b = PreTrainedTokenizerFast(
        tokenizer_file=str(MOD_T5B / "tokenizer.json"), eos_token="</s>", pad_token="<pad>", unk_token="<unk>"
    )
    mdl_b = AutoModelForSeq2SeqLM.from_pretrained(MOD_T5B).to(DEV).eval()
    mdl_b.config.use_cache = True
    for c in CHS:
        for item in units_v3[c]:
            x_txt = "\n".join(item["lines"])
            ids = torch.tensor([[i for i in tok_b(x_txt)["input_ids"] if i != EOS][:999] + [EOS]], device=DEV)
            with torch.no_grad():
                g = mdl_b.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    num_beams=6,
                    num_return_sequences=6,
                    max_length=128,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
            for dec in g:
                r = tok_b.decode(dec, skip_special_tokens=False).replace("<pad>", "").replace("</s>", "").strip()
                sents = [bersihkan_kalimat_keluaran(s) for s in SPLIT(r) if bersihkan_kalimat_keluaran(s)]
                item["beams_t5b"].append(sents)
        print(f"  t5_bc_s0 selesai {c} ({len(units_v3[c])} unit)", flush=True)
    del mdl_b
    gc.collect()
    torch.cuda.empty_cache()

    print("1b) Memuat model/t5L_bc_s0 (4-beam per unit, ch001-ch016)...", flush=True)
    tok_L = PreTrainedTokenizerFast(
        tokenizer_file=str(MOD_T5L / "tokenizer.json"), eos_token="</s>", pad_token="<pad>", unk_token="<unk>"
    )
    mdl_L = AutoModelForSeq2SeqLM.from_pretrained(MOD_T5L, torch_dtype=torch.bfloat16).to(DEV).eval()
    mdl_L.config.use_cache = True
    for c in CHS:
        for item in units_v3[c]:
            x_txt = "\n".join(item["lines"])
            ids = torch.tensor([[i for i in tok_L(x_txt)["input_ids"] if i != EOS][:999] + [EOS]], device=DEV)
            with torch.no_grad():
                g = mdl_L.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    num_beams=4,
                    num_return_sequences=4,
                    max_length=128,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
            for dec in g:
                r = tok_L.decode(dec, skip_special_tokens=False).replace("<pad>", "").replace("</s>", "").strip()
                sents = [bersihkan_kalimat_keluaran(s) for s in SPLIT(r) if bersihkan_kalimat_keluaran(s)]
                item["beams_t5L"].append(sents)
        print(f"  t5L_bc_s0 selesai {c} ({len(units_v3[c])} unit)", flush=True)
    del mdl_L
    gc.collect()
    torch.cuda.empty_cache()

    CACHE_BEAMS.write_text(json.dumps(units_v3, ensure_ascii=False), encoding="utf-8")
else:
    print("Memuat cache kandidat_16ch_v3.json...", flush=True)
    units_v3 = json.loads(CACHE_BEAMS.read_text(encoding="utf-8"))

# 2. Skor semua kandidat unik dengan PenyaringV3 + Manhwa-NLI (chapter + klausa + unit-lokal)
print("2) Memuat KR-SBERT, PenyaringV3, dan Manhwa-NLI...", flush=True)
st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device=DEV)
enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
pv3 = PenyaringV3(tokoh["pembicara"].tolist(), enc)

mnli_tok = AutoTokenizer.from_pretrained(MOD_MNLI)
mnli_mdl = AutoModelForSequenceClassification.from_pretrained(MOD_MNLI).to(DEV).eval()


def score_chapter_units(c: str):
    d_ch = df[df["chapter"] == c]
    ch_ctx = pv3.prepare_chapter(d_ch)
    ch_lines = [ln for u in units_v3[c] for ln in u["lines"]]
    E_ch = enc(ch_lines)

    scored_units = []
    for u_idx, u in enumerate(units_v3[c]):
        u_lines = u["lines"]
        E_u = enc(u_lines)

        # Kumpulkan kandidat grup kalimat: (source_tag, rank_idx, sents_list)
        raw_groups = []
        for bi, sents in enumerate(u["beams_t5b"]):
            if sents:
                raw_groups.append(("t5b", bi, sents))
        for bi, sents in enumerate(u["beams_t5L"]):
            if sents:
                raw_groups.append(("t5L", bi, sents))

        # Salvage klausa ke-2 jika kalimat majemuk punya klausa ke-2 mandiri
        salvaged_b, salvaged_all = [], []
        for tag, bi, sents in raw_groups:
            for s in sents:
                c2 = salvage_second_clause(s, pv3.known_names)
                if c2:
                    if tag == "t5b":
                        salvaged_b.append(("t5b_cl2", bi + 6, [c2]))
                    salvaged_all.append((f"{tag}_cl2", bi + 6, [c2]))
        raw_groups.extend(salvaged_all)

        # Skor per kalimat unik dalam unit ini
        uniq_sents = sorted({s for _, _, sents in raw_groups for s in sents})
        prems_ch = [make_premise(s, ch_lines, E_ch, enc, top_k=8) for s in uniq_sents]
        prems_u = [make_premise(s, u_lines, E_u, enc, top_k=8) for s in uniq_sents]
        pf_ch_list = batch_manhwa_nli(prems_ch, uniq_sents, mnli_tok, mnli_mdl, DEV)
        pf_u_list = batch_manhwa_nli(prems_u, uniq_sents, mnli_tok, mnli_mdl, DEV)

        all_cl, cl_spans = [], []
        for s in uniq_sents:
            cs = split_clauses(s)
            a = len(all_cl)
            all_cl.extend(cs)
            cl_spans.append((a, len(all_cl)))
        prems_cl = [make_premise(cl, ch_lines, E_ch, enc, top_k=8) for cl in all_cl]
        pf_cl_raw = batch_manhwa_nli(prems_cl, all_cl, mnli_tok, mnli_mdl, DEV)
        pf_cl_list = [float(min(pf_cl_raw[a:b])) for a, b in cl_spans]

        sent_info = {}
        for s, pfc, pfu, pfcl in zip(uniq_sents, pf_ch_list, pf_u_list, pf_cl_list):
            lo, al, ver = pv3.cek_satu(s, ch_ctx)
            pf_comb = 0.45 * pfc + 0.35 * pfcl + 0.20 * pfu
            sent_info[s] = dict(
                lolos_v3=lo,
                alasan=al,
                verif=ver,
                pf_ch=pfc,
                pf_cl=pfcl,
                pf_unit=pfu,
                pf_comb=pf_comb,
            )
        scored_units.append((u, raw_groups, sent_info))
    return ch_lines, E_ch, ch_ctx, scored_units


def pilih_untuk_chapter(scored_units, allow_t5L: bool):
    """Pilih kandidat terbaik per unit dengan bias jangkar beam-0 anti-proxy-hacking."""
    seen = set()
    chosen_all = []
    n_switched = 0

    for u, raw_groups, sent_info in scored_units:
        b0 = u["beams_t5b"][0] if u["beams_t5b"] else []
        # Cek apakah beam-0 sudah bersih, unik, dan sangat meyakinkan
        b0_ok = (
            len(b0) > 0
            and all(sent_info[s]["lolos_v3"] and s not in seen for s in b0)
            and min(sent_info[s]["pf_comb"] for s in b0) >= 0.93
        )
        if b0_ok:
            pick = b0
        else:
            best_sc = -1e9
            pick = None
            for tag, r_idx, sents in raw_groups:
                if not allow_t5L and not tag.startswith("t5b"):
                    continue
                sents_dedup = [s for s in sents if s not in seen]
                if not sents_dedup:
                    continue
                if not all(sent_info[s]["lolos_v3"] for s in sents_dedup):
                    continue
                pfc_min = min(sent_info[s]["pf_comb"] for s in sents_dedup)
                ver_bonus = 0.03 if any(sent_info[s]["verif"] for s in sents_dedup) else 0.0
                # Sedikit preferensi pada t5_bc_s0 dibanding t5L jika skor imbang
                src_pen = 0.01 if tag.startswith("t5L") else 0.0
                sc = pfc_min + ver_bonus - 0.008 * r_idx - src_pen
                if sc > best_sc:
                    best_sc = sc
                    pick = sents_dedup
            if pick is None:
                pick = [s for s in b0 if s not in seen]
            elif pick != b0:
                n_switched += 1

        for s in pick:
            seen.add(s)
            chosen_all.append((s, sent_info[s]))
    return chosen_all, n_switched


VARIANTS = ["t5_bc_v3_beam0", "t5_bc_v3_rerank", "t5_ens_v3_rerank"]
for v in VARIANTS:
    (KEL / v).mkdir(parents=True, exist_ok=True)

ch_lines_v3_map = {}
meta_v3 = {v: {} for v in VARIANTS}
sw_single, sw_ens, tot_u = 0, 0, 0

print("3) Menjalankan seleksi kandidat v3 pada ch001-ch016...", flush=True)
for c in CHS:
    ch_lines, E_ch, ch_ctx, scored_units = score_chapter_units(c)
    ch_lines_v3_map[c] = ch_lines
    tot_u += len(scored_units)

    # a) beam 0 murni (input bersih_gabung_v3)
    seen0, out0 = set(), []
    for u, _, sent_info in scored_units:
        b0 = u["beams_t5b"][0] if u["beams_t5b"] else []
        for s in b0:
            if s not in seen0:
                seen0.add(s)
                out0.append((s, sent_info[s]))

    # b) single-model multi-beam rerank (t5_bc_s0 saja)
    out_single, sw1 = pilih_untuk_chapter(scored_units, allow_t5L=False)
    sw_single += sw1

    # c) ensemble multi-beam rerank (t5_bc_s0 + t5L_bc_s0)
    out_ens, sw2 = pilih_untuk_chapter(scored_units, allow_t5L=True)
    sw_ens += sw2

    for vname, out_list in [
        ("t5_bc_v3_beam0", out0),
        ("t5_bc_v3_rerank", out_single),
        ("t5_ens_v3_rerank", out_ens),
    ]:
        sents_only = [s for s, _ in out_list]
        (KEL / vname / f"{c}.md").write_text(
            f"# {c} — {vname} ({len(sents_only)} kalimat dari {len(scored_units)} unit)\n\n"
            + "\n".join(f"- {s}" for s in sents_only)
            + "\n",
            encoding="utf-8",
        )
        meta_v3[vname][c] = [{"kalimat": s, **info} for s, info in out_list]

print(
    f"Frekuensi ganti beam!=0 pada 16 ch ({tot_u} unit): "
    f"t5_bc_v3_rerank={sw_single}/{tot_u} ({sw_single/tot_u:.1%}), "
    f"t5_ens_v3_rerank={sw_ens}/{tot_u} ({sw_ens/tot_u:.1%})",
    flush=True,
)
(BASE / "meta_16ch_v3.json").write_text(json.dumps(meta_v3, ensure_ascii=False), encoding="utf-8")
(BASE / "ch16_v3_lines.json").write_text(json.dumps(ch_lines_v3_map, ensure_ascii=False), encoding="utf-8")

# 4. Evaluasi metrik otomatis 16 chapter (termasuk fallback anti-kosong min 2 kalimat)
kiwi = Kiwi()
KEEP = ("NNG", "NNP", "VV", "VA", "XR", "MAG", "SL")
morf = lambda t: [tok.form + ("다" if tok.tag in ("VV", "VA") else "") for tok in kiwi.tokenize(t) if tok.tag.startswith(KEEP)]
ACUAN = {r["nama"]: r["ringkasan_ko"] for r in csv.DictReader(open("acuan/ringkasan_acuan.csv", encoding="utf-8-sig"))}
ACUAN_CH = sorted([k for k in ACUAN if re.fullmatch(r"ch\d{3}", k)])
_KA = {nm: (morf(ACUAN[nm]), enc(SPLIT(ACUAN[nm]))) for nm in ACUAN_CH}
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


def apply_gate_with_fallback(items: list[dict], tau: float | None, min_keep: int = 0) -> list[dict]:
    valid = [x for x in items if x["lolos_v3"]]
    if tau is None:
        kept = valid
    else:
        kept = [x for x in valid if x["pf_ch"] >= tau]
    if len(kept) < min_keep and len(valid) > len(kept):
        # Ambil tambahan kalimat lolos_v3 dengan pf_comb tertinggi sambil menjaga urutan kronologis
        top_set = {
            x["kalimat"]
            for x in sorted(valid, key=lambda z: z["pf_comb"], reverse=True)[:min_keep]
        }
        kept = [x for x in valid if (x in kept) or (x["kalimat"] in top_set)]
    return kept


rows_auto = []
for vname in VARIANTS:
    for c in CHS:
        items = meta_v3[vname][c]
        gates = [
            ("semua", items),
            ("+ saring_v3", apply_gate_with_fallback(items, None, 0)),
            ("+ saring_v3 + mnli(0.80)", apply_gate_with_fallback(items, 0.80, 2)),
            ("+ saring_v3 + mnli(0.95)+fb2", apply_gate_with_fallback(items, 0.95, 2)),
            ("+ saring_v3 + mnli(0.96)+fb2", apply_gate_with_fallback(items, 0.96, 2)),
            ("+ saring_v3 + mnli(0.96) murni", apply_gate_with_fallback(items, 0.96, 0)),
        ]
        for gname, sub in gates:
            kal = [x["kalimat"] for x in sub]
            met = hitung_kalibrasi(kal, c)
            rows_auto.append(
                dict(
                    metode=vname,
                    saring=gname,
                    chapter=c,
                    n_kalimat=len(kal),
                    mean_pf_ch=float(np.mean([x["pf_ch"] for x in sub])) if sub else np.nan,
                    mean_pf_comb=float(np.mean([x["pf_comb"] for x in sub])) if sub else np.nan,
                    **met,
                )
            )

df_auto = pd.DataFrame(rows_auto)
df_auto.round(4).to_csv(BASE / "hasil_per_ch_v3.csv", index=False, encoding="utf-8-sig")
sum_auto = (
    df_auto.groupby(["metode", "saring"], sort=False)
    .agg(
        kalimat_per_ch=("n_kalimat", "mean"),
        min_kal_ch=("n_kalimat", "min"),
        zero_ch=("n_kalimat", lambda s: int((s == 0).sum())),
        mean_pf_ch=("mean_pf_ch", "mean"),
        mean_pf_comb=("mean_pf_comb", "mean"),
        rouge1_kal=("rouge1_kal", "mean"),
        rougeL_kal=("rougeL_kal", "mean"),
        sim_kal=("sim_kal", "mean"),
    )
    .reset_index()
)
sum_auto.round(4).to_csv(BASE / "hasil_otomatis_v3.csv", index=False, encoding="utf-8-sig")
print("\n=== HASIL OTOMATIS 16 CHAPTER (v3) ===")
print(sum_auto.round(3).to_string(index=False), flush=True)

# 5. Bangun lembar buta_bc3 HANYA untuk kalimat unik BARU yang belum ada di buta_bc2 (sesi yang sama)
prev_l = pd.read_csv("evaluasi_manusia/uji_latih_terbaik_v2/buta_bc2/lembar.csv", encoding="utf-8-sig")
prev_p = pd.read_csv("evaluasi_manusia/uji_latih_terbaik_v2/buta_bc2/penilaian.csv", encoding="utf-8-sig")
prev_merged = prev_l.merge(prev_p, on="id")
known_grades = {(r.chapter, r.kalimat): (r.penilaian, r.jenis, r.catatan) for r in prev_merged.itertuples()}

rng = random.Random(202603)
lembar_rows, kunci_rows = [], []
reused_cnt = 0

for c in BLIND_CHS:
    pool_map = {}
    for vname in VARIANTS:
        for x in meta_v3[vname][c]:
            s = x["kalimat"]
            pool_map.setdefault(s, []).append(vname)
    new_sents = []
    for s, srcs in pool_map.items():
        if (c, s) in known_grades:
            reused_cnt += 1
        else:
            new_sents.append((s, srcs))
    rng.shuffle(new_sents)
    for idx, (s, srcs) in enumerate(new_sents, 1):
        cid = f"{c}-V{idx:02d}"
        lembar_rows.append(dict(id=cid, chapter=c, kalimat=s))
        kunci_rows.append(dict(id=cid, sumber=";".join(sorted(set(srcs)))))

pd.DataFrame(lembar_rows).to_csv(BUTA3 / "lembar.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
pd.DataFrame(kunci_rows).to_csv(BUTA3 / "kunci.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
print(
    f"\nDibuat buta_bc3/lembar.csv: {len(lembar_rows)} kalimat unik BARU di 6 chapter "
    f"(+{reused_cnt} kalimat identik diwariskan konsisten dari sesi buta_bc2).",
    flush=True,
)
for c in BLIND_CHS:
    n_c = sum(1 for r in lembar_rows if r["chapter"] == c)
    print(f"  {c}: {n_c} kalimat baru untuk dinilai buta", flush=True)
