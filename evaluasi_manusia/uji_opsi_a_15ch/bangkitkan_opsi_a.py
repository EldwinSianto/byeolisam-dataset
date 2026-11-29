"""bangkitkan_opsi_a.py — Inferensi, skoring 3 model NLI, 2 varian rerank terkunci, & lembar buta pada 15 chapter sisa (rem15)."""
import csv
import gc
import json
import os
import random
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerFast

import adegan
import pipeline_v5 as P5

BASE = Path("evaluasi_manusia/uji_opsi_a_15ch")
KEL = BASE / "keluaran"
KEL.mkdir(parents=True, exist_ok=True)
BUTA = BASE / "buta_opsi_a"
BUTA.mkdir(parents=True, exist_ok=True)
SCRATCH = Path(r"C:\Users\user\.gemini\antigravity\brain\699d5335-6e37-4910-a949-4b79a6aa9446\scratch")
SCRATCH.mkdir(parents=True, exist_ok=True)

MOD_T5B = Path("model/t5_bc_s0")
MOD_T5L = Path("model/t5L_bc_s0")
MOD_V1 = Path("model/manhwa_nli_s0")
MOD_V2R = Path("model/manhwa_nli_v2_roberta")
MOD_V2L = Path("model/manhwa_nli_v2_mdeberta")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EOS = 1

# 1. Verifikasi ketat 15 chapter sisa (rem15): 0% overlap dengan semua data latih & set uji sebelumnya
df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
df["teks"] = df["teks"].astype(str).str.replace("\n", " ")

lat_chs = set(pd.read_csv("acuan/adegan_latih.csv", encoding="utf-8-sig")["chapter"].unique())
rlat_chs = set(pd.read_csv("acuan/ringkasan_latih.csv", encoding="utf-8-sig")["nama"].unique())
met_df = pd.read_csv("ringkasan/metrik.csv", encoding="utf-8-sig")
setel_chs = set(met_df[met_df["set"] == "setel"]["nama"].unique())
uji_chs = set(met_df[met_df["set"] == "uji"]["nama"].unique())

EXPECTED_REM15 = [
    "ch146", "ch164", "ch169", "ch171", "ch173",
    "ch176", "ch182", "ch184", "ch189", "ch191",
    "ch196", "ch203", "ch207", "ch211", "ch216",
]
REM15 = sorted(set(df["chapter"].unique()) - lat_chs - rlat_chs - setel_chs - uji_chs)
assert REM15 == EXPECTED_REM15, f"Daftar rem15 tidak cocok: {REM15}"
assert not (set(REM15) & (lat_chs | rlat_chs | setel_chs | uji_chs))
print(f"15 chapter uji baru (rem15) terverifikasi bebas kebocoran: {REM15}", flush=True)

tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(P5.KB_MODEL, "tokenizer.json"))
CACHE_BEAMS = BASE / "kandidat_15ch.json"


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
    for c in REM15:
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
                sents = [P5.bersihkan_kalimat_keluaran(s) for s in P5.SPLIT(r) if P5.bersihkan_kalimat_keluaran(s)]
                item[field].append(sents)
        print(f"  {mod_dir.name} selesai {c} ({len(units_map[c])} unit)", flush=True)
    del mdl
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()


if not CACHE_BEAMS.exists():
    units_map = {c: [] for c in REM15}
    for c in REM15:
        U = adegan.unit_chapter(df[df["chapter"] == c], tok_seg)
        assert len(U) > 0, f"Chapter {c} menghasilkan 0 unit!"
        for u in U:
            units_map[c].append({"lines": P5.bersih_gabung_final_lines(u), "beams_t5b": [], "beams_t5L": []})

    generate_beams(MOD_T5B, units_map, "beams_t5b", num_beams=6, num_ret=6, bf16=False)
    generate_beams(MOD_T5L, units_map, "beams_t5L", num_beams=4, num_ret=4, bf16=True)
    CACHE_BEAMS.write_text(json.dumps(units_map, ensure_ascii=False), encoding="utf-8")
else:
    print("Memuat cache kandidat_15ch.json...", flush=True)
    units_map = json.loads(CACHE_BEAMS.read_text(encoding="utf-8"))

# 2. PenyaringFinal + PenyaringV5 & bangun premis top-8 (v1) + jendela (v2)
print("2) Memuat KR-SBERT & PenyaringV5...", flush=True)
st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device=DEV, local_files_only=True)
enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
pv5 = P5.PenyaringV5(tokoh["pembicara"].tolist(), enc)

ch_data = {}
print("Menyiapkan premis top-8 (v1) & jendela (v2)...", flush=True)
for c in REM15:
    d_ch = df[df["chapter"] == c]
    ch_ctx = pv5.prepare_chapter(d_ch)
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
                    salvage_map[s] = P5.salvage_clauses(s, pv5.known_names)
        u_sents = sorted({s for sents in raw_pool for s in sents} | {sc for lst in salvage_map.values() for sc in lst})
        all_cl, spans = [], []
        for s in u_sents:
            cs = P5.split_clauses(s)
            a = len(all_cl)
            all_cl.extend(cs)
            spans.append((a, len(all_cl)))

        prems_top8_ch = [P5.make_premise_top8(s, ch_lines, E_ch, enc, top_k=8) for s in u_sents]
        prems_top8_u = [P5.make_premise_top8(s, u_lines, E_u, enc, top_k=8) for s in u_sents]
        prems_top8_cl = [P5.make_premise_top8(cl, ch_lines, E_ch, enc, top_k=8) for cl in all_cl]

        prems_win_ch = [P5.make_premise_window(s, ch_lines, E_ch, enc, seed_k=5, radius=1, max_lines=12) for s in u_sents]
        prems_win_u = [P5.make_premise_window(s, u_lines, E_u, enc, seed_k=5, radius=1, max_lines=12) for s in u_sents]
        prems_win_cl = [P5.make_premise_window(cl, ch_lines, E_ch, enc, seed_k=5, radius=1, max_lines=12) for cl in all_cl]

        filt_final = {s: P5.PenyaringFinal.cek_satu(pv5, s, ch_ctx) for s in u_sents}
        filt_v5 = {s: pv5.cek_satu_v5(s, ch_ctx) for s in u_sents}
        per_unit.append(
            dict(
                u=u, salvage_map=salvage_map, u_sents=u_sents, all_cl=all_cl, spans=spans,
                filt_final=filt_final, filt_v5=filt_v5,
                p8_ch=prems_top8_ch, p8_u=prems_top8_u, p8_cl=prems_top8_cl,
                pw_ch=prems_win_ch, pw_u=prems_win_u, pw_cl=prems_win_cl,
            )
        )
    ch_data[c] = per_unit


def score_nli_binary(mkey: str, mdir_or_id, temp: float, max_len: int, use_win: bool):
    print(f"Skoring {mkey} ({mdir_or_id}, T={temp})...", flush=True)
    tok = AutoTokenizer.from_pretrained(mdir_or_id)
    mdl = AutoModelForSequenceClassification.from_pretrained(mdir_or_id).to(DEV).eval()
    unit_res = {}
    for c in REM15:
        unit_res[c] = []
        for ui in ch_data[c]:
            sents = ui["u_sents"]
            if not sents:
                unit_res[c].append({})
                continue
            p_ch_in = ui["pw_ch"] if use_win else ui["p8_ch"]
            p_u_in = ui["pw_u"] if use_win else ui["p8_u"]
            p_cl_in = ui["pw_cl"] if use_win else ui["p8_cl"]
            sc_ch, _ = P5.batch_nli_probs(p_ch_in, sents, tok, mdl, DEV, bs=32, max_length=max_len, temperature=temp)
            sc_u, _ = P5.batch_nli_probs(p_u_in, sents, tok, mdl, DEV, bs=32, max_length=max_len, temperature=temp)
            sc_cl_raw, _ = P5.batch_nli_probs(p_cl_in, ui["all_cl"], tok, mdl, DEV, bs=32, max_length=max_len, temperature=temp)
            sc_cl = [float(min(sc_cl_raw[a:b])) for a, b in ui["spans"]]
            unit_res[c].append({s: (sc_ch[j], sc_cl[j], sc_u[j]) for j, s in enumerate(sents)})
    del mdl
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return unit_res


v1_unit = score_nli_binary("v1", MOD_V1, 1.0, 508, False)
v2r_unit = score_nli_binary("v2_roberta", MOD_V2R, P5.load_nli_temperature(MOD_V2R), 508, True)
v2l_mlen = int(json.loads((MOD_V2L / "calibration.json").read_text(encoding="utf-8")).get("max_length", 508))
v2l_unit = score_nli_binary("v2_large", MOD_V2L, P5.load_nli_temperature(MOD_V2L), v2l_mlen, True)

# 3. Bangun 2 varian terkunci (control_v3_rerank vs opsi_a_joint_rerank)
VARIANTS = ["control_v3_rerank", "opsi_a_joint_rerank"]
for v in VARIANTS:
    (KEL / v).mkdir(parents=True, exist_ok=True)

meta_15ch = {v: {} for v in VARIANTS}
sw_ctrl, sw_opa, tot_u = 0, 0, 0

for c in REM15:
    tot_u += len(ch_data[c])
    seen_map = {v: set() for v in VARIANTS}
    out_map = {v: [] for v in VARIANTS}

    for ui_idx, ui in enumerate(ch_data[c]):
        u = ui["u"]
        salvage_map = ui["salvage_map"]
        v1m = v1_unit[c][ui_idx]
        v2rm = v2r_unit[c][ui_idx]
        v2lm = v2l_unit[c][ui_idx]

        sent_info = {}
        for s in ui["u_sents"]:
            lo_f, al_f, ver_f = ui["filt_final"][s]
            lo_5, al_5, va_5, vall_5 = ui["filt_v5"][s]
            s1_ch, s1_cl, s1_u = v1m[s]
            v1_comb = 0.45 * s1_ch + 0.35 * s1_cl + 0.20 * s1_u
            r_ch, r_cl, r_u = v2rm[s]
            v2r_comb = 0.45 * r_ch + 0.45 * r_cl + 0.10 * r_u
            l_ch, l_cl, l_u = v2lm[s]
            e_ch, e_cl, e_u = 0.5 * (r_ch + l_ch), 0.5 * (r_cl + l_cl), 0.5 * (r_u + l_u)
            v2e_comb = 0.45 * e_ch + 0.45 * e_cl + 0.10 * e_u
            sent_info[s] = dict(
                lolos_final=bool(lo_f),
                alasan_final=al_f,
                lolos_v5=bool(lo_5),
                alasan_v5=al_5,
                verif_any=bool(va_5 if lo_5 else ver_f),
                verif_all=bool(vall_5),
                is_single=not bool(P5.RE_COMPOUND.search(s)),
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

        # Varian 1 (Kontrol): control_v3_rerank (persis t5_ens_final_rerank)
        seen_c = seen_map["control_v3_rerank"]
        b0_ok_c = (
            len(b0) > 0
            and all(sent_info[s]["lolos_final"] and s not in seen_c for s in b0)
            and min(sent_info[s]["v1_comb"] for s in b0) >= 0.93
        )
        if b0_ok_c:
            pick_c = b0
        else:
            cand_c = []
            for bi, sents in enumerate(u["beams_t5b"]):
                if sents:
                    cand_c.append((False, bi, sents))
                    for s in sents:
                        for sc in salvage_map.get(s, []):
                            cand_c.append((False, bi + 6, [sc]))
            for bi, sents in enumerate(u["beams_t5L"]):
                if sents:
                    cand_c.append((True, bi, sents))
                    for s in sents:
                        for sc in salvage_map.get(s, []):
                            cand_c.append((True, bi + 6, [sc]))
            best_sc, pick_c = -1e9, None
            for is_t5l, r_idx, sents in cand_c:
                sents_d = [s for s in sents if s not in seen_c]
                if not sents_d or not all(sent_info[s]["lolos_final"] for s in sents_d):
                    continue
                v1m_val = min(sent_info[s]["v1_comb"] for s in sents_d)
                ver_bonus = 0.03 if any(sent_info[s]["verif_any"] for s in sents_d) else 0.0
                src_pen = 0.01 if is_t5l else 0.0
                sc = v1m_val + ver_bonus - 0.008 * r_idx - src_pen
                if sc > best_sc:
                    best_sc, pick_c = sc, sents_d
            if pick_c is None:
                pick_c = [s for s in b0 if s not in seen_c]
            elif pick_c != b0:
                sw_ctrl += 1
        for s in pick_c:
            seen_c.add(s)
            out_map["control_v3_rerank"].append((s, sent_info[s]))

        # Varian 2 (Opsi A): opsi_a_joint_rerank
        seen_o = seen_map["opsi_a_joint_rerank"]
        b0_ok_o = (
            len(b0) > 0
            and all(sent_info[s]["lolos_v5"] and sent_info[s]["verif_any"] and s not in seen_o for s in b0)
            and min(sent_info[s]["v1_cl"] for s in b0) >= 0.96
            and min(sent_info[s]["v2e_cl"] for s in b0) >= 0.80
        )
        if b0_ok_o:
            pick_o = b0
        else:
            cand_o = []
            for bi, sents in enumerate(u["beams_t5b"]):
                if sents:
                    cand_o.append((False, bi, sents))
                    for s in sents:
                        for sc in salvage_map.get(s, []):
                            cand_o.append((False, bi + 4, [sc]))
            for bi, sents in enumerate(u["beams_t5L"]):
                if sents:
                    cand_o.append((True, bi, sents))
                    for s in sents:
                        for sc in salvage_map.get(s, []):
                            cand_o.append((True, bi + 4, [sc]))
            best_sc, pick_o = -1e9, None
            for is_t5l, r_idx, sents in cand_o:
                sents_d = [s for s in sents if s not in seen_o]
                if not sents_d or not all(sent_info[s]["lolos_v5"] for s in sents_d):
                    continue
                v1m = min(sent_info[s]["v1_cl"] for s in sents_d)
                v2m = min(sent_info[s]["v2e_cl"] for s in sents_d)
                all_va = 1.0 if all(sent_info[s]["verif_all"] for s in sents_d) else 0.0
                any_va = 1.0 if any(sent_info[s]["verif_any"] for s in sents_d) else 0.0
                all_sg = 1.0 if all(sent_info[s]["is_single"] for s in sents_d) else 0.0
                src_pen = 0.008 if is_t5l else 0.0
                sc = 0.50 * v1m + 0.50 * v2m + 0.08 * all_va + 0.04 * any_va + 0.015 * all_sg - 0.006 * r_idx - src_pen
                if sc > best_sc:
                    best_sc, pick_o = sc, sents_d
            if pick_o is None:
                pick_o = [s for s in b0 if s not in seen_o]
            elif pick_o != b0:
                sw_opa += 1
        for s in pick_o:
            seen_o.add(s)
            out_map["opsi_a_joint_rerank"].append((s, sent_info[s]))

    for vname in VARIANTS:
        out_list = out_map[vname]
        sents_only = [s for s, _ in out_list]
        (KEL / vname / f"{c}.md").write_text(
            f"# {c} — {vname} ({len(sents_only)} kalimat dari {len(ch_data[c])} unit)\n\n"
            + "\n".join(f"- {s}" for s in sents_only)
            + "\n",
            encoding="utf-8",
        )
        meta_15ch[vname][c] = [{"kalimat": s, **info} for s, info in out_list]

print(f"Rerank ganti beam!=0 — control_v3: {sw_ctrl}/{tot_u} ({sw_ctrl/tot_u:.1%}); opsi_a: {sw_opa}/{tot_u} ({sw_opa/tot_u:.1%})", flush=True)
(BASE / "meta_15ch_opsi_a.json").write_text(json.dumps({"variants": meta_15ch}, ensure_ascii=False), encoding="utf-8")

# 4. Bangun lembar buta teracak & ekspor 5 batch scratch oa1..oa5
rng_shuf = random.Random(20261127)
lembar_rows, kunci_rows = [], []
for c in REM15:
    pool_map = {}
    for vname in VARIANTS:
        for x in meta_15ch[vname][c]:
            pool_map.setdefault(x["kalimat"], set()).add(vname)
    items_ch = list(pool_map.items())
    rng_shuf.shuffle(items_ch)
    for idx, (s, srcs) in enumerate(items_ch, 1):
        cid = f"{c}-A{idx:02d}"
        lembar_rows.append(dict(id=cid, chapter=c, kalimat=s))
        kunci_rows.append(dict(id=cid, chapter=c, sumber=";".join(sorted(srcs))))

lem_df = pd.DataFrame(lembar_rows)
lem_df.to_csv(BUTA / "lembar.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
pd.DataFrame(kunci_rows).to_csv(BUTA / "kunci.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
print(f"Dibuat buta_opsi_a/lembar.csv: {len(lem_df)} kalimat unik di {len(REM15)} chapter baru.", flush=True)

for bi in range(5):
    chs_b = REM15[bi * 3 : (bi + 1) * 3]
    lines = []
    for c in chs_b:
        lines.append(f"================ {c} =================")
        sub_d = df[df["chapter"] == c]
        for i, r in enumerate(sub_d.itertuples()):
            lines.append(f"{i:03d} [{r.panel}] {r.pembicara} ({r.tipe}): {r.teks}")
        lines.append(f"--- LEMBAR BUTA {c} ---")
        for r in lem_df[lem_df["chapter"] == c].itertuples():
            lines.append(f"{r.id} | {r.kalimat}")
    out_txt = SCRATCH / f"oa{bi + 1}.txt"
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Ekspor scratch {out_txt.name}: {chs_b}, total baris={len(lines)}", flush=True)
