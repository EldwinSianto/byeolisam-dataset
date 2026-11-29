"""bangkitkan_uji_resmi.py — Inferensi terkunci, skoring 4 verifikator, metrik otomatis, & lembar buta 26 chapter uji."""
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
import pipeline_final as PF

BASE = Path("evaluasi_manusia/uji_resmi_26ch")
KEL = BASE / "keluaran"
KEL.mkdir(parents=True, exist_ok=True)
BUTA = BASE / "buta_resmi"
BUTA.mkdir(parents=True, exist_ok=True)

MOD_T5B = Path("model/t5_bc_s0")
MOD_T5L = Path("model/t5L_bc_s0")
MOD_V1 = Path("model/manhwa_nli_s0")
MOD_V2R = Path("model/manhwa_nli_v2_roberta")
MOD_V2L = Path("model/manhwa_nli_v2_mdeberta")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EOS = 1

# 1. Verifikasi ketat 26 chapter uji resmi & bebas kebocoran data latih
metrik_df = pd.read_csv("ringkasan/metrik.csv", encoding="utf-8-sig")
UJI = sorted(metrik_df[metrik_df["set"] == "uji"]["nama"].unique().tolist())
b2_df = pd.read_csv("evaluasi_manusia/uji_model_besar/buta2/kalimat_dinilai.csv", encoding="utf-8-sig")
assert len(UJI) == 26, len(UJI)
assert UJI == sorted(b2_df["chapter"].unique().tolist()), "Daftar chapter uji tidak cocok dengan buta2!"

lat_df = pd.read_csv("acuan/adegan_latih.csv", encoding="utf-8-sig")
assert not (set(UJI) & set(lat_df["chapter"])), "BAHAYA: chapter uji ada di adegan_latih.csv!"
print(f"26 chapter uji resmi terverifikasi bebas kebocoran: {UJI[0]} .. {UJI[-1]}", flush=True)

df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
df["teks"] = df["teks"].astype(str).str.replace("\n", " ")
tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(PF.KB_MODEL, "tokenizer.json"))

CACHE_BEAMS = BASE / "kandidat_26ch.json"


def generate_beams(mod_dir: Path, units_map: dict, field: str, num_beams: int, num_ret: int, bf16: bool = False):
    print(f"Memuat {mod_dir} (beams={num_beams}, ret={num_ret})...", flush=True)
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(mod_dir / "tokenizer.json"),
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    kw = {"dtype": torch.bfloat16} if bf16 else {}
    mdl = AutoModelForSeq2SeqLM.from_pretrained(mod_dir, **kw).to(DEV).eval()
    mdl.config.use_cache = True
    for c in UJI:
        for item in units_map[c]:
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
                sents = [PF.bersihkan_kalimat_keluaran(s) for s in PF.SPLIT(r) if PF.bersihkan_kalimat_keluaran(s)]
                item[field].append(sents)
        print(f"  {mod_dir.name} selesai {c} ({len(units_map[c])} unit)", flush=True)
    del mdl
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()


if not CACHE_BEAMS.exists():
    units_map = {c: [] for c in UJI}
    for c in UJI:
        U = adegan.unit_chapter(df[df["chapter"] == c], tok_seg)
        assert len(U) > 0, f"Chapter {c} menghasilkan 0 unit!"
        for u in U:
            units_map[c].append({"lines": PF.bersih_gabung_final_lines(u), "beams_t5b": [], "beams_t5L": []})

    generate_beams(MOD_T5B, units_map, "beams_t5b", num_beams=6, num_ret=6, bf16=False)
    generate_beams(MOD_T5L, units_map, "beams_t5L", num_beams=4, num_ret=4, bf16=True)
    CACHE_BEAMS.write_text(json.dumps(units_map, ensure_ascii=False), encoding="utf-8")
else:
    print("Memuat cache kandidat_26ch.json...", flush=True)
    units_map = json.loads(CACHE_BEAMS.read_text(encoding="utf-8"))

# Kumpulkan 52 kalimat jangkar dari buta2 (1 kobart_unit lolos==True + 1 t5_806_s0 per chapter)
rng_anc = random.Random(202626)
anchors_by_ch = {}
for c in UJI:
    pool_kb = sorted(b2_df[(b2_df["chapter"] == c) & (b2_df["sumber"] == "kobart_unit") & (b2_df["lolos"] == True)]["kalimat"].unique().tolist())
    pool_t5 = sorted(b2_df[(b2_df["chapter"] == c) & (b2_df["sumber"] == "t5_806_s0")]["kalimat"].unique().tolist())
    assert pool_kb and pool_t5, f"Jangkar kosong di {c}"
    anchors_by_ch[c] = [(rng_anc.choice(pool_kb), "anchor_kobart"), (rng_anc.choice(pool_t5), "anchor_t5")]

# 2. PenyaringFinal & bangun premis untuk semua kandidat unit + salvage
print("2) Memuat KR-SBERT & PenyaringFinal...", flush=True)
st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device=DEV)
enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
pf = PF.PenyaringFinal(tokoh["pembicara"].tolist(), enc)

ch_data = {}
ch_anchor_ctx = {}
print("Menyiapkan premis top-8 (v1/KLUE) & jendela (v2)...", flush=True)
for c in UJI:
    d_ch = df[df["chapter"] == c]
    ch_ctx = pf.prepare_chapter(d_ch)
    ch_lines = [ln for u in units_map[c] for ln in u["lines"]]
    E_ch = enc(ch_lines)

    per_unit = []
    for u in units_map[c]:
        u_lines = u["lines"]
        E_u = enc(u_lines)
        salvage_map = {}
        raw_pool = list(u["beams_t5b"]) + list(u["beams_t5L"])
        for sents in raw_pool:
            for s in sents:
                if s not in salvage_map:
                    salvage_map[s] = PF.salvage_clauses(s, pf.known_names)
        u_sents = sorted({s for sents in raw_pool for s in sents} | {sc for lst in salvage_map.values() for sc in lst})
        all_cl, spans = [], []
        for s in u_sents:
            cs = PF.split_clauses(s)
            a = len(all_cl)
            all_cl.extend(cs)
            spans.append((a, len(all_cl)))

        prems_top8_ch = [PF.make_premise_top8(s, ch_lines, E_ch, enc, top_k=8) for s in u_sents]
        prems_top8_u = [PF.make_premise_top8(s, u_lines, E_u, enc, top_k=8) for s in u_sents]
        prems_top8_cl = [PF.make_premise_top8(cl, ch_lines, E_ch, enc, top_k=8) for cl in all_cl]

        prems_win_ch = [PF.make_premise_window(s, ch_lines, E_ch, enc, seed_k=5, radius=1, max_lines=12) for s in u_sents]
        prems_win_u = [PF.make_premise_window(s, u_lines, E_u, enc, seed_k=5, radius=1, max_lines=12) for s in u_sents]
        prems_win_cl = [PF.make_premise_window(cl, ch_lines, E_ch, enc, seed_k=5, radius=1, max_lines=12) for cl in all_cl]

        filt_res = {s: pf.cek_satu(s, ch_ctx) for s in u_sents}
        per_unit.append(
            dict(
                u=u, salvage_map=salvage_map, u_sents=u_sents, all_cl=all_cl, spans=spans, filt_res=filt_res,
                p8_ch=prems_top8_ch, p8_u=prems_top8_u, p8_cl=prems_top8_cl,
                pw_ch=prems_win_ch, pw_u=prems_win_u, pw_cl=prems_win_cl,
            )
        )
    ch_data[c] = per_unit

    anc_sents = sorted({s for s, _ in anchors_by_ch[c]})
    a_cl, a_spans = [], []
    for s in anc_sents:
        cs = PF.split_clauses(s)
        a = len(a_cl)
        a_cl.extend(cs)
        a_spans.append((a, len(a_cl)))
    ch_anchor_ctx[c] = dict(
        sents=anc_sents,
        all_cl=a_cl,
        spans=a_spans,
        filt={s: pf.cek_satu(s, ch_ctx) for s in anc_sents},
        p8_ch=[PF.make_premise_top8(s, ch_lines, E_ch, enc, top_k=8) for s in anc_sents],
        p8_cl=[PF.make_premise_top8(cl, ch_lines, E_ch, enc, top_k=8) for cl in a_cl],
        pw_ch=[PF.make_premise_window(s, ch_lines, E_ch, enc, seed_k=5, radius=1, max_lines=12) for s in anc_sents],
        pw_cl=[PF.make_premise_window(cl, ch_lines, E_ch, enc, seed_k=5, radius=1, max_lines=12) for cl in a_cl],
    )


def score_nli_binary(mkey: str, mdir_or_id, temp: float, max_len: int, use_win: bool):
    print(f"Skoring {mkey} ({mdir_or_id}, T={temp})...", flush=True)
    tok = AutoTokenizer.from_pretrained(mdir_or_id)
    mdl = AutoModelForSequenceClassification.from_pretrained(mdir_or_id).to(DEV).eval()
    unit_res = {}
    anc_res = {}
    for c in UJI:
        unit_res[c] = []
        for ui in ch_data[c]:
            sents = ui["u_sents"]
            if not sents:
                unit_res[c].append({})
                continue
            p_ch_in = ui["pw_ch"] if use_win else ui["p8_ch"]
            p_u_in = ui["pw_u"] if use_win else ui["p8_u"]
            p_cl_in = ui["pw_cl"] if use_win else ui["p8_cl"]
            sc_ch, _ = PF.batch_nli_probs(p_ch_in, sents, tok, mdl, DEV, bs=32, max_length=max_len, temperature=temp)
            sc_u, _ = PF.batch_nli_probs(p_u_in, sents, tok, mdl, DEV, bs=32, max_length=max_len, temperature=temp)
            sc_cl_raw, _ = PF.batch_nli_probs(p_cl_in, ui["all_cl"], tok, mdl, DEV, bs=32, max_length=max_len, temperature=temp)
            sc_cl = [float(min(sc_cl_raw[a:b])) for a, b in ui["spans"]]
            unit_res[c].append({s: (sc_ch[j], sc_cl[j], sc_u[j]) for j, s in enumerate(sents)})

        ac = ch_anchor_ctx[c]
        asents = ac["sents"]
        ap_ch = ac["pw_ch"] if use_win else ac["p8_ch"]
        ap_cl = ac["pw_cl"] if use_win else ac["p8_cl"]
        ach, _ = PF.batch_nli_probs(ap_ch, asents, tok, mdl, DEV, bs=32, max_length=max_len, temperature=temp)
        acl_raw, _ = PF.batch_nli_probs(ap_cl, ac["all_cl"], tok, mdl, DEV, bs=32, max_length=max_len, temperature=temp)
        acl = [float(min(acl_raw[a:b])) for a, b in ac["spans"]]
        anc_res[c] = {s: (ach[j], acl[j], ach[j]) for j, s in enumerate(asents)}

    del mdl
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return unit_res, anc_res


# KLUE-NLI zero-shot
print(f"Skoring KLUE-NLI zero-shot ({PF.NLI_ROBERTA_MODEL})...", flush=True)
ktok = AutoTokenizer.from_pretrained(PF.NLI_ROBERTA_MODEL)
kmdl = AutoModelForSequenceClassification.from_pretrained(PF.NLI_ROBERTA_MODEL).to(DEV).eval()
klue_unit, klue_anc = {}, {}
for c in UJI:
    klue_unit[c] = []
    for ui in ch_data[c]:
        sents = ui["u_sents"]
        pe, pc = PF.batch_klue_zero_shot(ui["p8_ch"], sents, ktok, kmdl, DEV, bs=32)
        klue_unit[c].append({s: (pe[j], pc[j]) for j, s in enumerate(sents)})
    ac = ch_anchor_ctx[c]
    ape, apc = PF.batch_klue_zero_shot(ac["p8_ch"], ac["sents"], ktok, kmdl, DEV, bs=32)
    klue_anc[c] = {s: (ape[j], apc[j]) for j, s in enumerate(ac["sents"])}
del kmdl
gc.collect()
if DEV == "cuda":
    torch.cuda.empty_cache()

v1_unit, v1_anc = score_nli_binary("v1", MOD_V1, 1.0, 508, False)
v2r_unit, v2r_anc = score_nli_binary("v2_roberta", MOD_V2R, PF.load_nli_temperature(MOD_V2R), 508, True)
v2l_mlen = int(json.loads((MOD_V2L / "calibration.json").read_text(encoding="utf-8")).get("max_length", 508))
v2l_unit, v2l_anc = score_nli_binary("v2_large", MOD_V2L, PF.load_nli_temperature(MOD_V2L), v2l_mlen, True)

# 3. Bangun 3 varian terkunci + metadata skor lengkap
VARIANTS = ["t5_bc_final_beam0", "t5_bc_final_salvage", "t5_ens_final_rerank"]
for v in VARIANTS:
    (KEL / v).mkdir(parents=True, exist_ok=True)

meta_26ch = {v: {} for v in VARIANTS}
salv_cnt, sw_ens, tot_u = 0, 0, 0

for c in UJI:
    tot_u += len(ch_data[c])
    seen_map = {v: set() for v in VARIANTS}
    out_map = {v: [] for v in VARIANTS}

    for ui_idx, ui in enumerate(ch_data[c]):
        u = ui["u"]
        salvage_map = ui["salvage_map"]
        km = klue_unit[c][ui_idx]
        v1m = v1_unit[c][ui_idx]
        v2rm = v2r_unit[c][ui_idx]
        v2lm = v2l_unit[c][ui_idx]

        sent_info = {}
        for s in ui["u_sents"]:
            lo, al, ver = ui["filt_res"][s]
            pe, pc = km[s]
            s1_ch, s1_cl, s1_u = v1m[s]
            v1_comb = 0.45 * s1_ch + 0.35 * s1_cl + 0.20 * s1_u
            r_ch, r_cl, r_u = v2rm[s]
            v2r_comb = 0.45 * r_ch + 0.45 * r_cl + 0.10 * r_u
            l_ch, l_cl, l_u = v2lm[s]
            e_ch, e_cl, e_u = 0.5 * (r_ch + l_ch), 0.5 * (r_cl + l_cl), 0.5 * (r_u + l_u)
            v2e_comb = 0.45 * e_ch + 0.45 * e_cl + 0.10 * e_u
            sent_info[s] = dict(
                lolos_final=bool(lo),
                alasan=al,
                verif=bool(ver),
                klue_pe=float(pe),
                klue_pc=float(pc),
                v1_ch=float(s1_ch),
                v1_cl=float(s1_cl),
                v1_unit=float(s1_u),
                v1_comb=float(v1_comb),
                v2r_ch=float(r_ch),
                v2r_cl=float(r_cl),
                v2r_unit=float(r_u),
                v2r_comb=float(v2r_comb),
                v2e_ch=float(e_ch),
                v2e_cl=float(e_cl),
                v2e_unit=float(e_u),
                v2e_comb=float(v2e_comb),
            )

        b0 = u["beams_t5b"][0] if u["beams_t5b"] else []

        # Varian 1: t5_bc_final_beam0
        for s in b0:
            if s not in seen_map["t5_bc_final_beam0"]:
                seen_map["t5_bc_final_beam0"].add(s)
                out_map["t5_bc_final_beam0"].append((s, sent_info[s]))

        # Varian 2: t5_bc_final_salvage
        seen_sv = seen_map["t5_bc_final_salvage"]
        for s in b0:
            if s in seen_sv:
                continue
            ins = sent_info[s]
            if ins["lolos_final"] and ins["v2e_cl"] >= 0.75:
                seen_sv.add(s)
                out_map["t5_bc_final_salvage"].append((s, ins))
            else:
                cands_sc = [
                    sc
                    for sc in salvage_map.get(s, [])
                    if sc not in seen_sv and sent_info[sc]["lolos_final"] and sent_info[sc]["v2e_comb"] >= 0.78
                ]
                if cands_sc:
                    salv_cnt += 1
                    for sc in cands_sc:
                        seen_sv.add(sc)
                        out_map["t5_bc_final_salvage"].append((sc, sent_info[sc]))
                else:
                    seen_sv.add(s)
                    out_map["t5_bc_final_salvage"].append((s, ins))

        # Varian 3: t5_ens_final_rerank (persis v3: anchor v1_comb >= 0.93)
        seen_e = seen_map["t5_ens_final_rerank"]
        b0_ok = (
            len(b0) > 0
            and all(sent_info[s]["lolos_final"] and s not in seen_e for s in b0)
            and min(sent_info[s]["v1_comb"] for s in b0) >= 0.93
        )
        if b0_ok:
            pick = b0
        else:
            cand_groups = []
            for bi, sents in enumerate(u["beams_t5b"]):
                if sents:
                    cand_groups.append((False, bi, sents))
                    for s in sents:
                        for sc in salvage_map.get(s, []):
                            cand_groups.append((False, bi + 6, [sc]))
            for bi, sents in enumerate(u["beams_t5L"]):
                if sents:
                    cand_groups.append((True, bi, sents))
                    for s in sents:
                        for sc in salvage_map.get(s, []):
                            cand_groups.append((True, bi + 6, [sc]))

            best_sc = -1e9
            pick = None
            for is_t5l, r_idx, sents in cand_groups:
                sents_dedup = [s for s in sents if s not in seen_e]
                if not sents_dedup or not all(sent_info[s]["lolos_final"] for s in sents_dedup):
                    continue
                v1m_val = min(sent_info[s]["v1_comb"] for s in sents_dedup)
                ver_bonus = 0.03 if any(sent_info[s]["verif"] for s in sents_dedup) else 0.0
                src_pen = 0.01 if is_t5l else 0.0
                sc = v1m_val + ver_bonus - 0.008 * r_idx - src_pen
                if sc > best_sc:
                    best_sc = sc
                    pick = sents_dedup
            if pick is None:
                pick = [s for s in b0 if s not in seen_e]
            elif pick != b0:
                sw_ens += 1

        for s in pick:
            seen_e.add(s)
            out_map["t5_ens_final_rerank"].append((s, sent_info[s]))

    for vname in VARIANTS:
        out_list = out_map[vname]
        sents_only = [s for s, _ in out_list]
        (KEL / vname / f"{c}.md").write_text(
            f"# {c} — {vname} ({len(sents_only)} kalimat dari {len(ch_data[c])} unit)\n\n"
            + "\n".join(f"- {s}" for s in sents_only)
            + "\n",
            encoding="utf-8",
        )
        meta_26ch[vname][c] = [{"kalimat": s, **info} for s, info in out_list]

# Simpan pula metadata jangkar agar tidak perlu reload GPU saat analisis nanti
anchor_meta = {}
for c in UJI:
    anchor_meta[c] = {}
    for s, kind in anchors_by_ch[c]:
        lo, al, ver = ch_anchor_ctx[c]["filt"][s]
        pe, pc = klue_anc[c][s]
        s1_ch, s1_cl, _ = v1_anc[c][s]
        r_ch, r_cl, _ = v2r_anc[c][s]
        l_ch, l_cl, _ = v2l_anc[c][s]
        e_ch, e_cl = 0.5 * (r_ch + l_ch), 0.5 * (r_cl + l_cl)
        anchor_meta[c][s] = dict(
            kind=kind, lolos_final=bool(lo), alasan=al, verif=bool(ver),
            klue_pe=float(pe), klue_pc=float(pc),
            v1_ch=float(s1_ch), v1_cl=float(s1_cl), v1_comb=float(0.55 * s1_ch + 0.45 * s1_cl),
            v2r_ch=float(r_ch), v2r_cl=float(r_cl), v2r_comb=float(0.5 * r_ch + 0.5 * r_cl),
            v2e_ch=float(e_ch), v2e_cl=float(e_cl), v2e_comb=float(0.5 * e_ch + 0.5 * e_cl),
        )

print(f"Salvage aktif: {salv_cnt} kalimat; Rerank ganti beam!=0: {sw_ens}/{tot_u} ({sw_ens/tot_u:.1%})", flush=True)
(BASE / "meta_26ch_final.json").write_text(json.dumps({"variants": meta_26ch, "anchors": anchor_meta}, ensure_ascii=False), encoding="utf-8")

# 4. Metrik otomatis terkalibrasi pada 26 chapter uji
kiwi = Kiwi()
KEEP = ("NNG", "NNP", "VV", "VA", "XR", "MAG", "SL")
morf = lambda t: [tok.form + ("다" if tok.tag in ("VV", "VA") else "") for tok in kiwi.tokenize(t) if tok.tag.startswith(KEEP)]
ACUAN = {r["nama"]: r["ringkasan_ko"] for r in csv.DictReader(open("acuan/ringkasan_acuan.csv", encoding="utf-8-sig"))}
ACUAN_CH = sorted([k for k in ACUAN if re.fullmatch(r"ch\d{3}", k)])
_KA = {nm: (morf(ACUAN[nm]), enc(PF.SPLIT(ACUAN[nm]))) for nm in ACUAN_CH}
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


def apply_gate(items: list[dict], tau: float | None, min_keep: int = 0, col: str = "v1_ch", fb_col: str | None = None) -> list[dict]:
    valid = [x for x in items if x["lolos_final"]]
    kept = valid if tau is None else [x for x in valid if x[col] >= tau]
    if len(kept) < min_keep and len(valid) > len(kept):
        sc_col = fb_col or col
        top_set = {x["kalimat"] for x in sorted(valid, key=lambda z: z[sc_col], reverse=True)[:min_keep]}
        kept = [x for x in valid if (x in kept) or (x["kalimat"] in top_set)]
    return kept


rows_auto = []
for vname in VARIANTS:
    for c in UJI:
        items = meta_26ch[vname][c]
        gates = [
            ("semua", items),
            ("+ saring_final", apply_gate(items, None, 0)),
            ("+ v1(0.96)", apply_gate(items, 0.96, 0, "v1_ch")),
            ("+ v1(0.96)+fb2", apply_gate(items, 0.96, 2, "v1_ch", "v1_comb")),
            ("+ v1(0.97)", apply_gate(items, 0.97, 0, "v1_ch")),
            ("+ v1(0.97)+fb2", apply_gate(items, 0.97, 2, "v1_ch", "v1_comb")),
            ("+ v2_rob(0.80)", apply_gate(items, 0.80, 0, "v2r_comb")),
            ("+ v2_rob(0.80)+fb2", apply_gate(items, 0.80, 2, "v2r_comb")),
            ("+ v2_ens(0.80)", apply_gate(items, 0.80, 0, "v2e_comb")),
            ("+ v2_ens(0.80)+fb2", apply_gate(items, 0.80, 2, "v2e_comb")),
            ("+ v2_ens(0.83)", apply_gate(items, 0.83, 0, "v2e_comb")),
            ("+ v2_ens(0.83)+fb2", apply_gate(items, 0.83, 2, "v2e_comb")),
        ]
        for gname, sub in gates:
            kal = [x["kalimat"] for x in sub]
            met = hitung_kalibrasi(kal, c)
            rows_auto.append(dict(metode=vname, saring=gname, chapter=c, n_kalimat=len(kal), **met))

df_auto = pd.DataFrame(rows_auto)
df_auto.round(4).to_csv(BASE / "hasil_per_ch_26ch.csv", index=False, encoding="utf-8-sig")
sum_auto = (
    df_auto.groupby(["metode", "saring"], sort=False)
    .agg(
        kalimat_per_ch=("n_kalimat", "mean"),
        min_kal_ch=("n_kalimat", "min"),
        zero_ch=("n_kalimat", lambda s: int((s == 0).sum())),
        rouge1_kal=("rouge1_kal", "mean"),
        rougeL_kal=("rougeL_kal", "mean"),
        sim_kal=("sim_kal", "mean"),
    )
    .reset_index()
)
sum_auto.round(4).to_csv(BASE / "hasil_otomatis_26ch.csv", index=False, encoding="utf-8-sig")
print("\n=== METRIK OTOMATIS 26 CHAPTER UJI ===")
print(sum_auto.round(3).to_string(index=False), flush=True)

# 5. Bangun lembar buta resmi + 52 jangkar kalibrasi
rng_shuf = random.Random(20261126)
lembar_rows, kunci_rows = [], []

for c in UJI:
    pool_map = {}
    anchor_flag = {}
    for vname in VARIANTS:
        for x in meta_26ch[vname][c]:
            pool_map.setdefault(x["kalimat"], set()).add(vname)
            anchor_flag.setdefault(x["kalimat"], 0)
    for s, kind in anchors_by_ch[c]:
        pool_map.setdefault(s, set()).add(kind)
        anchor_flag[s] = 1

    items_ch = list(pool_map.items())
    rng_shuf.shuffle(items_ch)
    for idx, (s, srcs) in enumerate(items_ch, 1):
        cid = f"{c}-R{idx:02d}"
        lembar_rows.append(dict(id=cid, chapter=c, kalimat=s))
        kunci_rows.append(dict(id=cid, chapter=c, sumber=";".join(sorted(srcs)), is_anchor=anchor_flag[s]))

pd.DataFrame(lembar_rows).to_csv(BUTA / "lembar.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
pd.DataFrame(kunci_rows).to_csv(BUTA / "kunci.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
print(f"\nDibuat buta_resmi/lembar.csv: {len(lembar_rows)} kalimat unik (termasuk <=52 jangkar) di 26 chapter uji.", flush=True)
