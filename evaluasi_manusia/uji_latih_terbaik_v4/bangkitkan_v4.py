"""bangkitkan_v4.py — Bangkitkan kandidat v4 (16 ch), skor PenyaringV4 + Manhwa-NLI v2, evaluasi otomatis, & lembar buta_bc4."""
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
import util_v4 as U4

BASE = Path("evaluasi_manusia/uji_latih_terbaik_v4")
KEL = BASE / "keluaran"
KEL.mkdir(parents=True, exist_ok=True)
BUTA4 = BASE / "buta_bc4"
BUTA4.mkdir(parents=True, exist_ok=True)

MOD_V3 = Path("model/t5_bc_s0")
MOD_V4_S0 = Path("model/t5_bc_v4_s0")
MOD_V4_S1 = Path("model/t5_bc_v4_s1")
CHS = [f"ch{i:03d}" for i in range(1, 17)]
BLIND_CHS = ["ch001", "ch004", "ch007", "ch010", "ch013", "ch016"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EOS = 1

df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
df["teks"] = df["teks"].astype(str).str.replace("\n", " ")
tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(U4.KB_MODEL, "tokenizer.json"))

CACHE_BEAMS = BASE / "kandidat_16ch_v4.json"


def generate_for_model(mod_dir: Path, units_v4: dict, field: str, num_beams: int, num_ret: int):
    print(f"Memuat {mod_dir} (beams={num_beams}, ret={num_ret})...", flush=True)
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(mod_dir / "tokenizer.json"),
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    mdl = AutoModelForSeq2SeqLM.from_pretrained(mod_dir).to(DEV).eval()
    mdl.config.use_cache = True
    for c in CHS:
        for item in units_v4[c]:
            x_txt = "\n".join(item["lines"])
            ids = torch.tensor([[i for i in tok(x_txt)["input_ids"] if i != EOS][:999] + [EOS]], device=DEV)
            with torch.no_grad():
                g = mdl.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    num_beams=num_beams,
                    num_return_sequences=num_ret,
                    max_length=128,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
            for dec in g:
                r = tok.decode(dec, skip_special_tokens=False).replace("<pad>", "").replace("</s>", "").strip()
                sents = [U4.bersihkan_kalimat_keluaran(s) for s in U4.SPLIT(r) if U4.bersihkan_kalimat_keluaran(s)]
                item[field].append(sents)
        print(f"  {mod_dir.name} selesai {c} ({len(units_v4[c])} unit)", flush=True)
    del mdl
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()


if not CACHE_BEAMS.exists():
    units_v4 = {c: [] for c in CHS}
    for c in CHS:
        U = adegan.unit_chapter(df[df["chapter"] == c], tok_seg)
        for u in U:
            units_v4[c].append({"lines": U4.bersih_gabung_v4_lines(u), "b0_v3": [], "beams_s0": [], "beams_s1": []})

    generate_for_model(MOD_V3, units_v4, "b0_v3", num_beams=6, num_ret=1)
    generate_for_model(MOD_V4_S0, units_v4, "beams_s0", num_beams=6, num_ret=6)
    generate_for_model(MOD_V4_S1, units_v4, "beams_s1", num_beams=4, num_ret=4)
    CACHE_BEAMS.write_text(json.dumps(units_v4, ensure_ascii=False), encoding="utf-8")
else:
    print("Memuat cache kandidat_16ch_v4.json...", flush=True)
    units_v4 = json.loads(CACHE_BEAMS.read_text(encoding="utf-8"))

# 2. Precompute premi & skor PenyaringV4 + Manhwa-NLI v2 (v2_roberta + v2_mdeberta -> v2_ensemble)
print("2) Memuat KR-SBERT & PenyaringV4...", flush=True)
st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device=DEV)
enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
pv4 = U4.PenyaringV4(tokoh["pembicara"].tolist(), enc)

ch_data = {}
print("Menyiapkan konteks chapter, kandidat salvage, & premis jendela...", flush=True)
for c in CHS:
    d_ch = df[df["chapter"] == c]
    ch_ctx = pv4.prepare_chapter(d_ch)
    ch_lines = [ln for u in units_v4[c] for ln in u["lines"]]
    E_ch = enc(ch_lines)

    uniq_set = set()
    unit_entries = []
    for u in units_v4[c]:
        u_lines = u["lines"]
        E_u = enc(u_lines)
        salvage_map = {}
        raw_pool = list(u["b0_v3"]) + list(u["beams_s0"]) + list(u["beams_s1"])
        for sents in raw_pool:
            for s in sents:
                uniq_set.add(s)
                if s not in salvage_map:
                    sc_list = U4.salvage_clauses(s, pv4.known_names)
                    salvage_map[s] = sc_list
                    for sc in sc_list:
                        uniq_set.add(sc)
        unit_entries.append((u, E_u, salvage_map))

    # Bangun premis & filter per unit
    per_unit_uniq = []
    for u, E_u, salvage_map in unit_entries:
        u_lines = u["lines"]
        raw_pool = list(u["b0_v3"]) + list(u["beams_s0"]) + list(u["beams_s1"])
        u_sents = sorted({s for sents in raw_pool for s in sents} | {sc for lst in salvage_map.values() for sc in lst})
        prems_ch = [U4.make_premise_window(s, ch_lines, E_ch, enc, seed_k=5, radius=1, max_lines=12) for s in u_sents]
        prems_u = [U4.make_premise_window(s, u_lines, E_u, enc, seed_k=5, radius=1, max_lines=12) for s in u_sents]
        all_cl, spans = [], []
        for s in u_sents:
            cs = U4.split_clauses(s)
            a = len(all_cl)
            all_cl.extend(cs)
            spans.append((a, len(all_cl)))
        prems_cl = [U4.make_premise_window(cl, ch_lines, E_ch, enc, seed_k=5, radius=1, max_lines=12) for cl in all_cl]
        filt_res = {s: pv4.cek_satu(s, ch_ctx) for s in u_sents}
        per_unit_uniq.append(dict(u=u, salvage_map=salvage_map, u_sents=u_sents, prems_ch=prems_ch, prems_u=prems_u, all_cl=all_cl, prems_cl=prems_cl, spans=spans, filt_res=filt_res))
    ch_data[c] = per_unit_uniq

# Lepaskan SentenceTransformer sebentar? Tidak masalah VRAM (~0.5 GB), tetap efisien untuk skor NLI
winner_cfg = json.loads((BASE / "nli_v2_winner.json").read_text(encoding="utf-8"))
model_scores = {}  # mkey -> ch -> unit_idx -> sent -> (p_ch, p_cl, p_unit)

for mkey in ("v2_roberta", "v2_mdeberta"):
    minfo = winner_cfg["models"][mkey]
    mdir = Path(minfo["dir"])
    temp = float(minfo["temperature"])
    mlen = int(minfo["max_length"])
    print(f"Skoring NLI {mkey} ({mdir}, T={temp}, max_len={mlen})...", flush=True)
    ntok = AutoTokenizer.from_pretrained(mdir)
    nmdl = AutoModelForSequenceClassification.from_pretrained(mdir).to(DEV).eval()
    model_scores[mkey] = {}
    for c in CHS:
        model_scores[mkey][c] = []
        for uinfo in ch_data[c]:
            u_sents = uinfo["u_sents"]
            if not u_sents:
                model_scores[mkey][c].append({})
                continue
            pch, _ = U4.batch_nli_probs(uinfo["prems_ch"], u_sents, ntok, nmdl, DEV, bs=32, max_length=mlen, temperature=temp)
            pu, _ = U4.batch_nli_probs(uinfo["prems_u"], u_sents, ntok, nmdl, DEV, bs=32, max_length=mlen, temperature=temp)
            pcl_raw, _ = U4.batch_nli_probs(uinfo["prems_cl"], uinfo["all_cl"], ntok, nmdl, DEV, bs=32, max_length=mlen, temperature=temp)
            pcl = [float(min(pcl_raw[a:b])) for a, b in uinfo["spans"]]
            smap = {s: (pch[j], pcl[j], pu[j]) for j, s in enumerate(u_sents)}
            model_scores[mkey][c].append(smap)
    del nmdl
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()

# Gabung info per kalimat per unit & bangun 4 varian keluaran
VARIANTS = ["t5_v3_beam0_nli2", "t5_v4_beam0", "t5_v4_beam0_salvage", "t5_v4_ens2_rerank"]
for v in VARIANTS:
    (KEL / v).mkdir(parents=True, exist_ok=True)

meta_v4 = {v: {} for v in VARIANTS}
sw_ens, tot_u, salv_cnt = 0, 0, 0

for c in CHS:
    tot_u += len(ch_data[c])
    seen_map = {v: set() for v in VARIANTS}
    out_map = {v: [] for v in VARIANTS}

    for ui, uinfo in enumerate(ch_data[c]):
        u = uinfo["u"]
        salvage_map = uinfo["salvage_map"]
        r_map = model_scores["v2_roberta"][c][ui]
        d_map = model_scores["v2_mdeberta"][c][ui]

        sent_info = {}
        for s in uinfo["u_sents"]:
            lo, al, ver = uinfo["filt_res"][s]
            rch, rcl, runit = r_map[s]
            dch, dcl, dunit = d_map[s]
            pf_ch = 0.5 * (rch + dch)
            pf_cl = 0.5 * (rcl + dcl)
            pf_unit = 0.5 * (runit + dunit)
            pf_comb = 0.45 * pf_ch + 0.45 * pf_cl + 0.10 * pf_unit
            pf_rob_comb = 0.45 * rch + 0.45 * rcl + 0.10 * runit
            sent_info[s] = dict(
                lolos_v4=bool(lo),
                alasan=al,
                verif=bool(ver),
                pf_ch=float(pf_ch),
                pf_cl=float(pf_cl),
                pf_unit=float(pf_unit),
                pf_comb=float(pf_comb),
                pf_rob_ch=float(rch),
                pf_rob_cl=float(rcl),
                pf_rob_unit=float(runit),
                pf_rob_comb=float(pf_rob_comb),
            )

        # Varian 1: t5_v3_beam0_nli2 (ablasi murni NLI v2 + filter v4 pada model lama)
        for s in (u["b0_v3"][0] if u["b0_v3"] else []):
            if s not in seen_map["t5_v3_beam0_nli2"]:
                seen_map["t5_v3_beam0_nli2"].add(s)
                out_map["t5_v3_beam0_nli2"].append((s, sent_info[s]))

        # Varian 2: t5_v4_beam0 (s0 beam 0 murni)
        b0 = u["beams_s0"][0] if u["beams_s0"] else []
        for s in b0:
            if s not in seen_map["t5_v4_beam0"]:
                seen_map["t5_v4_beam0"].add(s)
                out_map["t5_v4_beam0"].append((s, sent_info[s]))

        # Varian 3: t5_v4_beam0_salvage
        seen_sv = seen_map["t5_v4_beam0_salvage"]
        for s in b0:
            if s in seen_sv:
                continue
            info_s = sent_info[s]
            if info_s["lolos_v4"] and info_s["pf_cl"] >= 0.75:
                seen_sv.add(s)
                out_map["t5_v4_beam0_salvage"].append((s, info_s))
            else:
                cands_sc = [
                    sc
                    for sc in salvage_map.get(s, [])
                    if sc not in seen_sv and sent_info[sc]["lolos_v4"] and sent_info[sc]["pf_comb"] >= 0.78
                ]
                if cands_sc:
                    salv_cnt += 1
                    for sc in cands_sc:
                        seen_sv.add(sc)
                        out_map["t5_v4_beam0_salvage"].append((sc, sent_info[sc]))
                else:
                    seen_sv.add(s)
                    out_map["t5_v4_beam0_salvage"].append((s, info_s))

        # Varian 4: t5_v4_ens2_rerank
        seen_e = seen_map["t5_v4_ens2_rerank"]
        b0_ok = (
            len(b0) > 0
            and all(sent_info[s]["lolos_v4"] and s not in seen_e for s in b0)
            and min(sent_info[s]["pf_comb"] for s in b0) >= 0.82
        )
        if b0_ok:
            pick = b0
        else:
            cand_groups = []
            for bi, sents in enumerate(u["beams_s0"][:4]):
                if sents:
                    cand_groups.append((False, bi, sents))
                    for s in sents:
                        for sc in salvage_map.get(s, []):
                            cand_groups.append((False, bi + 4, [sc]))
            for bi, sents in enumerate(u["beams_s1"][:4]):
                if sents:
                    cand_groups.append((True, bi, sents))
                    for s in sents:
                        for sc in salvage_map.get(s, []):
                            cand_groups.append((True, bi + 4, [sc]))

            best_sc = -1e9
            pick = None
            for is_s1, r_idx, sents in cand_groups:
                sents_dedup = [s for s in sents if s not in seen_e]
                if not sents_dedup or not all(sent_info[s]["lolos_v4"] for s in sents_dedup):
                    continue
                pfc_min = min(sent_info[s]["pf_comb"] for s in sents_dedup)
                ver_bonus = 0.03 if any(sent_info[s]["verif"] for s in sents_dedup) else 0.0
                s1_pen = 0.005 if is_s1 else 0.0
                sc = pfc_min + ver_bonus - 0.008 * r_idx - s1_pen
                if sc > best_sc:
                    best_sc = sc
                    pick = sents_dedup
            if pick is None:
                pick = [s for s in b0 if s not in seen_e]
            elif pick != b0:
                sw_ens += 1

        for s in pick:
            seen_e.add(s)
            out_map["t5_v4_ens2_rerank"].append((s, sent_info[s]))

    for vname in VARIANTS:
        out_list = out_map[vname]
        sents_only = [s for s, _ in out_list]
        (KEL / vname / f"{c}.md").write_text(
            f"# {c} — {vname} ({len(sents_only)} kalimat dari {len(ch_data[c])} unit)\n\n"
            + "\n".join(f"- {s}" for s in sents_only)
            + "\n",
            encoding="utf-8",
        )
        meta_v4[vname][c] = [{"kalimat": s, **info} for s, info in out_list]

print(f"Salvage aktif pada t5_v4_beam0_salvage: {salv_cnt} kalimat; Ganti beam!=0 di t5_v4_ens2_rerank: {sw_ens}/{tot_u} ({sw_ens/tot_u:.1%})", flush=True)
(BASE / "meta_16ch_v4.json").write_text(json.dumps(meta_v4, ensure_ascii=False), encoding="utf-8")

# 3. Evaluasi metrik otomatis 16 chapter
kiwi = Kiwi()
KEEP = ("NNG", "NNP", "VV", "VA", "XR", "MAG", "SL")
morf = lambda t: [tok.form + ("다" if tok.tag in ("VV", "VA") else "") for tok in kiwi.tokenize(t) if tok.tag.startswith(KEEP)]
ACUAN = {r["nama"]: r["ringkasan_ko"] for r in csv.DictReader(open("acuan/ringkasan_acuan.csv", encoding="utf-8-sig"))}
ACUAN_CH = sorted([k for k in ACUAN if re.fullmatch(r"ch\d{3}", k)])
_KA = {nm: (morf(ACUAN[nm]), enc(U4.SPLIT(ACUAN[nm]))) for nm in ACUAN_CH}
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


def apply_gate_v4(items: list[dict], tau: float | None, min_keep: int = 0, col: str = "pf_comb") -> list[dict]:
    valid = [x for x in items if x["lolos_v4"]]
    kept = valid if tau is None else [x for x in valid if x[col] >= tau]
    if len(kept) < min_keep and len(valid) > len(kept):
        top_set = {x["kalimat"] for x in sorted(valid, key=lambda z: z[col], reverse=True)[:min_keep]}
        kept = [x for x in valid if (x in kept) or (x["kalimat"] in top_set)]
    return kept


rows_auto = []
TAUS = [0.60, 0.70, 0.75, 0.80, 0.83, 0.85, 0.88]
for vname in VARIANTS:
    for c in CHS:
        items = meta_v4[vname][c]
        gates = [("semua", items), ("+ saring_v4", apply_gate_v4(items, None, 0))]
        for tau in TAUS:
            gates.append((f"+ saring_v4 + nli2({tau:.2f})", apply_gate_v4(items, tau, 0)))
            gates.append((f"+ saring_v4 + nli2({tau:.2f})+fb2", apply_gate_v4(items, tau, 2)))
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
df_auto.round(4).to_csv(BASE / "hasil_per_ch_v4.csv", index=False, encoding="utf-8-sig")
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
sum_auto.round(4).to_csv(BASE / "hasil_otomatis_v4.csv", index=False, encoding="utf-8-sig")
print("\n=== RINGKASAN OTOMATIS 16 CHAPTER (v4, SUBSET UTAMA) ===")
print(sum_auto[sum_auto["saring"].isin(["semua", "+ saring_v4", "+ saring_v4 + nli2(0.75)", "+ saring_v4 + nli2(0.80)", "+ saring_v4 + nli2(0.80)+fb2", "+ saring_v4 + nli2(0.83)", "+ saring_v4 + nli2(0.85)", "+ saring_v4 + nli2(0.85)+fb2"])].round(3).to_string(index=False), flush=True)

# 4. Bangun buta_bc4 HANYA untuk kalimat unik BARU yang belum pernah dinilai di buta_bc2 maupun buta_bc3
known_pairs = set()
for lp in [
    Path("evaluasi_manusia/uji_latih_terbaik_v2/buta_bc2/lembar.csv"),
    Path("evaluasi_manusia/uji_latih_terbaik_v3/buta_bc3/lembar.csv"),
]:
    if lp.exists():
        ldf = pd.read_csv(lp, encoding="utf-8-sig")
        for r in ldf.itertuples():
            known_pairs.add((r.chapter, r.kalimat))

rng = random.Random(202604)
lembar_rows, kunci_rows = [], []
reused_cnt = 0

for c in BLIND_CHS:
    pool_map = {}
    for vname in VARIANTS:
        for x in meta_v4[vname][c]:
            pool_map.setdefault(x["kalimat"], []).append(vname)
    new_sents = []
    for s, srcs in pool_map.items():
        if (c, s) in known_pairs:
            reused_cnt += 1
        else:
            new_sents.append((s, srcs))
    rng.shuffle(new_sents)
    for idx, (s, srcs) in enumerate(new_sents, 1):
        cid = f"{c}-W{idx:02d}"
        lembar_rows.append(dict(id=cid, chapter=c, kalimat=s))
        kunci_rows.append(dict(id=cid, sumber=";".join(sorted(set(srcs)))))

pd.DataFrame(lembar_rows).to_csv(BUTA4 / "lembar.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
pd.DataFrame(kunci_rows).to_csv(BUTA4 / "kunci.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
print(
    f"\nDibuat buta_bc4/lembar.csv: {len(lembar_rows)} kalimat unik BARU di 6 chapter "
    f"(+{reused_cnt} kemunculan identik diwariskan dari buta_bc2/buta_bc3).",
    flush=True,
)
for c in BLIND_CHS:
    n_c = sum(1 for r in lembar_rows if r["chapter"] == c)
    print(f"  {c}: {n_c} kalimat baru", flush=True)
