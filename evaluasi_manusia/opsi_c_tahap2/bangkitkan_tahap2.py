"""bangkitkan_tahap2.py — Audit otomatis setel (16ch), inferensi 6-beam & NLI v1 pada rem15 (15ch), & lembar buta terkalibrasi (buta_t2)."""
import csv
import gc
import importlib.util
import json
import os
import random
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerFast

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_P5 = _load_mod("_bt2_p5", ROOT / "evaluasi_manusia/uji_opsi_a_15ch/pipeline_v5.py")
_IV6 = _load_mod("_bt2_iv6", ROOT / "evaluasi_manusia/opsi_c_data/input_v6.py")
_VA = _load_mod("_bt2_va", ROOT / "evaluasi_manusia/opsi_c_data/validasi_atomik.py")
_U4 = _IV6._U4

BASE = Path("evaluasi_manusia/opsi_c_tahap2")
KEL = BASE / "keluaran"
BUTA = BASE / "buta_t2"
KEL.mkdir(parents=True, exist_ok=True)
BUTA.mkdir(parents=True, exist_ok=True)
SCRATCH = Path(r"C:\Users\user\.gemini\antigravity\brain\699d5335-6e37-4910-a949-4b79a6aa9446\scratch\opsi_c_t2")
SCRATCH.mkdir(parents=True, exist_ok=True)

MOD_V6 = Path("model/t5_opsi_c_v6_s0")
MOD_T5B = Path("model/t5_bc_s0")
MOD_V1 = Path("model/manhwa_nli_s0")
ST_NAME = "snunlp/KR-SBERT-V40K-klueNLI-augSTS"

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EOS = 1
EXPECTED_REM15 = [
    "ch146", "ch164", "ch169", "ch171", "ch173",
    "ch176", "ch182", "ch184", "ch189", "ch191",
    "ch196", "ch203", "ch207", "ch211", "ch216",
]
CADANGAN8 = {"ch158", "ch165", "ch172", "ch177", "ch181", "ch188", "ch204", "ch208"}


def verify_splits():
    df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df["teks"] = df["teks"].astype(str).str.replace("\n", " ")
    lat_chs = set(pd.read_csv("acuan/adegan_latih.csv", encoding="utf-8-sig")["chapter"].unique())
    lat_at_chs = set(pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")["chapter"].unique())
    rlat_chs = set(pd.read_csv("acuan/ringkasan_latih.csv", encoding="utf-8-sig")["nama"].unique())
    met_df = pd.read_csv("ringkasan/metrik.csv", encoding="utf-8-sig")
    setel_chs = sorted(met_df[met_df["set"] == "setel"]["nama"].unique().tolist())
    uji_chs = set(met_df[met_df["set"] == "uji"]["nama"].unique())

    assert lat_chs == lat_at_chs
    assert not (lat_at_chs & (set(setel_chs) | uji_chs | set(EXPECTED_REM15) | CADANGAN8))
    rem15 = sorted(set(df["chapter"].unique()) - lat_chs - rlat_chs - set(setel_chs) - uji_chs)
    assert rem15 == EXPECTED_REM15, rem15
    assert not (set(rem15) & CADANGAN8)
    return df, setel_chs, rem15


def run_generate_texts(mod_dir: Path, inputs: list[str], num_beams: int, num_ret: int, max_length: int = 144) -> list[list[list[str]]]:
    print(f"Inferensi {mod_dir} (n={len(inputs)}, beams={num_beams}, ret={num_ret}, max_len={max_length})...", flush=True)
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(mod_dir / "tokenizer.json"),
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    mdl = AutoModelForSeq2SeqLM.from_pretrained(mod_dir).to(DEV).eval()
    mdl.config.use_cache = True
    out = []
    for idx, x_txt in enumerate(inputs):
        ids = torch.tensor([[i for i in tok(x_txt)["input_ids"] if i != EOS][:999] + [EOS]], device=DEV)
        with torch.no_grad():
            g = mdl.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                num_beams=num_beams,
                num_return_sequences=num_ret,
                max_length=max_length,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
        beams = []
        for dec in g:
            r = tok.decode(dec, skip_special_tokens=False).replace("<pad>", "").replace("</s>", "").strip()
            sents = [_P5.bersihkan_kalimat_keluaran(s) for s in _P5.SPLIT(r) if _P5.bersihkan_kalimat_keluaran(s)]
            beams.append(sents)
        out.append(beams)
    del mdl
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return out


def score_sentences_v1(df: pd.DataFrame, unit_records: list[dict], pv5, enc, tok_v1, mdl_v1) -> None:
    """Isi field sent_info pada tiap dict dalam unit_records memakai PenyaringV5 & Manhwa-NLI v1 (premis bersih_gabung_final)."""
    by_ch: dict[str, list[dict]] = {}
    for ur in unit_records:
        by_ch.setdefault(ur["chapter"], []).append(ur)

    for c, ulist in by_ch.items():
        ch_ctx = pv5.prepare_chapter(df[df["chapter"] == c])
        ch_lines = [ln for ur in ulist for ln in ur["lines_v1"]]
        E_ch = enc(ch_lines) if ch_lines else None

        for ur in ulist:
            u_lines = ur["lines_v1"]
            E_u = enc(u_lines) if u_lines else None
            u_sents = sorted({s for beam in ur["beams"] for s in beam})
            if not u_sents:
                ur["sent_info"] = {}
                continue

            all_cl, spans = [], []
            for s in u_sents:
                cs = _P5.split_clauses(s)
                a = len(all_cl)
                all_cl.extend(cs)
                spans.append((a, len(all_cl)))

            p8_ch = [_P5.make_premise_top8(s, ch_lines, E_ch, enc, top_k=8) for s in u_sents]
            p8_u = [_P5.make_premise_top8(s, u_lines, E_u, enc, top_k=8) for s in u_sents]
            p8_cl = [_P5.make_premise_top8(cl, ch_lines, E_ch, enc, top_k=8) for cl in all_cl]

            sc_ch, _ = _P5.batch_nli_probs(p8_ch, u_sents, tok_v1, mdl_v1, DEV, bs=32, max_length=508, temperature=1.0)
            sc_u, _ = _P5.batch_nli_probs(p8_u, u_sents, tok_v1, mdl_v1, DEV, bs=32, max_length=508, temperature=1.0)
            sc_cl_raw, _ = _P5.batch_nli_probs(p8_cl, all_cl, tok_v1, mdl_v1, DEV, bs=32, max_length=508, temperature=1.0)
            sc_cl = [float(min(sc_cl_raw[a:b])) for a, b in spans]

            info = {}
            for j, s in enumerate(u_sents):
                lo5, al5, va5, vall5 = pv5.cek_satu_v5(s, ch_ctx)
                v1_comb = 0.45 * sc_ch[j] + 0.35 * sc_cl[j] + 0.20 * sc_u[j]
                info[s] = {
                    "lolos_v5": bool(lo5),
                    "alasan_v5": al5,
                    "verif_any": bool(va5),
                    "verif_all": bool(vall5),
                    "is_single": not bool(_P5.RE_COMPOUND.search(s)),
                    "v1_ch": float(sc_ch[j]),
                    "v1_cl": float(sc_cl[j]),
                    "v1_unit": float(sc_u[j]),
                    "v1_comb": float(v1_comb),
                }
            ur["sent_info"] = info


def audit_setel(df: pd.DataFrame, setel_chs: list[str], tok_seg, pv5, enc, tok_v1, mdl_v1):
    print("\n=== 1) AUDIT OTOMATIS PADA SETEL (16 ch, 87 unit) ===", flush=True)
    raw_units = []
    for c in setel_chs:
        U = adegan.unit_chapter(df[df["chapter"] == c], tok_seg)
        for idx, u in enumerate(U, 1):
            raw_units.append(
                {
                    "chapter": c,
                    "unit": idx,
                    "x_v6": _IV6.format_unit_v6(u, include_header=True),
                    "x_v4": _P5.bersih_gabung_final(u),
                    "lines_v1": _P5.bersih_gabung_final_lines(u),
                }
            )

    beams_v6 = run_generate_texts(MOD_V6, [r["x_v6"] for r in raw_units], num_beams=6, num_ret=1, max_length=144)
    beams_ctrl = run_generate_texts(MOD_T5B, [r["x_v4"] for r in raw_units], num_beams=6, num_ret=1, max_length=144)

    rows_cmp = []
    metrics_v6 = None
    for m_name, gen_beams in [("t5_opsi_c_v6_s0_beam0", beams_v6), ("t5_bc_s0_beam0", beams_ctrl)]:
        recs = []
        for r, bm in zip(raw_units, gen_beams):
            recs.append({"chapter": r["chapter"], "unit": r["unit"], "lines_v1": r["lines_v1"], "beams": bm})
        score_sentences_v1(df, recs, pv5, enc, tok_v1, mdl_v1)

        all_sents = []
        n_units = len(recs)
        for ur in recs:
            b0 = ur["beams"][0] if ur["beams"] else []
            for s in b0:
                all_sents.append((s, ur["sent_info"][s]))

        n_kal = len(all_sents)
        cmp_pct = float(np.mean([bool(_P5.RE_COMPOUND.search(s)) for s, _ in all_sents]))
        pron_pct = float(np.mean([bool(_VA.RE_PRONOUN.search(s)) for s, _ in all_sents]))
        alias_pct = float(
            np.mean([bool(_VA.RE_SHORT_ALIAS.search(s.replace("수원역", "역사앞").replace("기량껏", "최선껏"))) for s, _ in all_sents])
        )
        v5_pct = float(np.mean([inf["lolos_v5"] for _, inf in all_sents]))
        va_pct = float(np.mean([inf["verif_any"] for _, inf in all_sents]))
        vall_pct = float(np.mean([inf["verif_all"] for _, inf in all_sents]))
        v1_cl_m = float(np.mean([inf["v1_cl"] for _, inf in all_sents]))
        v1_u_m = float(np.mean([inf["v1_unit"] for _, inf in all_sents]))
        kpu = n_kal / float(n_units)
        row = {
            "model": m_name,
            "n_unit": n_units,
            "n_kal": n_kal,
            "kal_per_unit": kpu,
            "compound_pct": cmp_pct,
            "pronoun_pct": pron_pct,
            "short_alias_pct": alias_pct,
            "lolos_v5_pct": v5_pct,
            "verif_any_pct": va_pct,
            "verif_all_pct": vall_pct,
            "rata_v1_cl": v1_cl_m,
            "rata_v1_unit": v1_u_m,
        }
        rows_cmp.append(row)
        if m_name == "t5_opsi_c_v6_s0_beam0":
            metrics_v6 = row

    df_setel = pd.DataFrame(rows_cmp)
    df_setel.round(4).to_csv(BASE / "audit_otomatis_setel.csv", index=False, encoding="utf-8-sig")
    print(df_setel.round(4).to_string(index=False), flush=True)

    # Cek re-plan pada setel
    if (
        metrics_v6["lolos_v5_pct"] < 0.70
        or metrics_v6["compound_pct"] > 0.20
        or metrics_v6["kal_per_unit"] < 1.0
        or metrics_v6["kal_per_unit"] > 6.0
    ):
        print(f"RE-PLAN TRIGGERED ON SETEL: {metrics_v6}", flush=True)
        sys.exit(3)


def main():
    df, setel_chs, rem15 = verify_splits()
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_P5.KB_MODEL, "tokenizer.json"))
    tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")

    print("Memuat KR-SBERT & Manhwa-NLI v1...", flush=True)
    st = SentenceTransformer(ST_NAME, device=DEV, local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    pv5 = _P5.PenyaringV5(tokoh["pembicara"].tolist(), enc)
    tok_v1 = AutoTokenizer.from_pretrained(MOD_V1)
    mdl_v1 = AutoModelForSequenceClassification.from_pretrained(MOD_V1).to(DEV).eval()

    # Langkah 2.1: Audit otomatis setel
    audit_setel(df, setel_chs, tok_seg, pv5, enc, tok_v1, mdl_v1)

    # Langkah 2.2: Inferensi 6-beam di rem15
    cache_p = BASE / "kandidat_t2_15ch.json"
    if not cache_p.exists():
        rem_units = []
        for c in rem15:
            U = adegan.unit_chapter(df[df["chapter"] == c], tok_seg)
            assert len(U) > 0, c
            for idx, u in enumerate(U, 1):
                rem_units.append(
                    {
                        "chapter": c,
                        "unit": idx,
                        "x_v6": _IV6.format_unit_v6(u, include_header=True),
                        "lines_v1": _P5.bersih_gabung_final_lines(u),
                    }
                )
        beams_6 = run_generate_texts(MOD_V6, [r["x_v6"] for r in rem_units], num_beams=6, num_ret=6, max_length=144)
        for r, bm in zip(rem_units, beams_6):
            r["beams"] = bm
        cache_p.write_text(json.dumps(rem_units, ensure_ascii=False), encoding="utf-8")
    else:
        print("Memuat cache kandidat_t2_15ch.json...", flush=True)
        rem_units = json.loads(cache_p.read_text(encoding="utf-8"))

    score_sentences_v1(df, rem_units, pv5, enc, tok_v1, mdl_v1)

    del mdl_v1, st
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()

    VARIANTS = ["v6_atomik_beam0", "v6_atomik_v1rerank"]
    for v in VARIANTS:
        (KEL / v).mkdir(parents=True, exist_ok=True)
    meta_t2 = {v: {c: [] for c in rem15} for v in VARIANTS}

    by_ch: dict[str, list[dict]] = {c: [] for c in rem15}
    for ur in rem_units:
        by_ch[ur["chapter"]].append(ur)

    sw_cnt, tot_u = 0, 0
    for c in rem15:
        seen_b0, seen_rr = set(), set()
        out_b0, out_rr = [], []
        tot_u += len(by_ch[c])
        for ur in by_ch[c]:
            info = ur["sent_info"]
            b0 = ur["beams"][0] if ur["beams"] else []
            b0_d = [s for s in b0 if _U4._norm_cmp(s) not in seen_b0]
            for s in b0_d:
                seen_b0.add(_U4._norm_cmp(s))
                out_b0.append({"kalimat": s, **info[s]})

            b0_rr = [s for s in b0 if _U4._norm_cmp(s) not in seen_rr]
            b0_ok = (
                len(b0_rr) > 0
                and all(info[s]["lolos_v5"] and info[s]["verif_any"] for s in b0_rr)
                and min(info[s]["v1_cl"] for s in b0_rr) >= 0.96
            )
            if b0_ok:
                pick = b0_rr
            else:
                best_sc, pick = -1e9, None
                for bi, sents in enumerate(ur["beams"]):
                    sd = [s for s in sents if _U4._norm_cmp(s) not in seen_rr]
                    if not sd or not all(info[s]["lolos_v5"] for s in sd):
                        continue
                    v1u_m = min(info[s]["v1_unit"] for s in sd)
                    v1c_m = min(info[s]["v1_cl"] for s in sd)
                    all_va = 1.0 if all(info[s]["verif_all"] for s in sd) else 0.0
                    sc = 0.50 * v1u_m + 0.50 * v1c_m + 0.05 * all_va - 0.01 * bi
                    if sc > best_sc:
                        best_sc, pick = sc, sd
                if pick is None:
                    pick = b0_rr
                elif pick != b0_rr:
                    sw_cnt += 1
            for s in pick:
                seen_rr.add(_U4._norm_cmp(s))
                out_rr.append({"kalimat": s, **info[s]})

        meta_t2["v6_atomik_beam0"][c] = out_b0
        meta_t2["v6_atomik_v1rerank"][c] = out_rr
        for vname, lst in [("v6_atomik_beam0", out_b0), ("v6_atomik_v1rerank", out_rr)]:
            (KEL / vname / f"{c}.md").write_text(
                f"# {c} — {vname} ({len(lst)} kalimat dari {len(by_ch[c])} unit)\n\n"
                + "\n".join(f"- {x['kalimat']}" for x in lst)
                + "\n",
                encoding="utf-8",
            )

    print(f"Rerank v6_atomik_v1rerank ganti beam!=0: {sw_cnt}/{tot_u} ({sw_cnt/tot_u:.1%})", flush=True)
    (BASE / "meta_t2_15ch.json").write_text(json.dumps({"variants": meta_t2}, ensure_ascii=False), encoding="utf-8")

    # Langkah 2.3: Bangun lembar buta terkalibrasi (+ 20 jangkar dari kalimat_dinilai_15ch in_control==1)
    oa_df = pd.read_csv("evaluasi_manusia/uji_opsi_a_15ch/buta_opsi_a/kalimat_dinilai_15ch.csv", encoding="utf-8-sig")
    ctrl_pool = oa_df[oa_df["in_control"] == 1].copy()

    gen_pool_keys = {(c, x["kalimat"]) for vname in VARIANTS for c in rem15 for x in meta_t2[vname][c]}
    ctrl_cand = ctrl_pool[~ctrl_pool.apply(lambda r: (r["chapter"], r["kalimat"]) in gen_pool_keys, axis=1)].copy()

    rng_a = np.random.default_rng(20261128)
    selected_anc = []
    used_ch_v = {"Benar": set(), "Sebagian salah": set(), "Salah": set()}
    for verd, need_total in [("Benar", 7), ("Sebagian salah", 7), ("Salah", 6)]:
        sub = ctrl_cand[(ctrl_cand["penilaian"] == verd) & (~ctrl_cand["id"].isin(selected_anc))].copy()
        sub = sub.sample(frac=1.0, random_state=int(rng_a.integers(0, 10**6)))
        picks = []
        for _, rr in sub.iterrows():
            if rr["chapter"] not in used_ch_v[verd]:
                picks.append(rr)
                used_ch_v[verd].add(rr["chapter"])
                if len(picks) == need_total:
                    break
        if len(picks) < need_total:
            picked_ids = {p["id"] for p in picks}
            for _, rr in sub.iterrows():
                if rr["id"] not in picked_ids:
                    picks.append(rr)
                    if len(picks) == need_total:
                        break
        selected_anc.extend(p["id"] for p in picks)

    anc_df = ctrl_pool[ctrl_pool["id"].isin(selected_anc)].copy()
    assert len(anc_df) == 20, len(anc_df)
    print(f"Dipilih 20 jangkar kalibrasi: {anc_df['penilaian'].value_counts().to_dict()} lintas {anc_df['chapter'].nunique()} ch.", flush=True)

    anc_by_ch: dict[str, list[tuple[str, str]]] = {c: [] for c in rem15}
    for _, rr in anc_df.iterrows():
        anc_by_ch[rr["chapter"]].append((rr["kalimat"], f"anchor::{rr['id']}"))

    rng_shuf = random.Random(20261128)
    lembar_rows, kunci_rows = [], []
    for c in rem15:
        pool_map: dict[str, tuple[int, set[str]]] = {}
        for vname in VARIANTS:
            for x in meta_t2[vname][c]:
                if x["kalimat"] not in pool_map:
                    pool_map[x["kalimat"]] = (0, set())
                pool_map[x["kalimat"]][1].add(vname)
        for kal, tag in anc_by_ch[c]:
            assert kal not in pool_map
            pool_map[kal] = (1, {tag})

        items_ch = list(pool_map.items())
        rng_shuf.shuffle(items_ch)
        for idx, (kal, (is_anc, srcs)) in enumerate(items_ch, 1):
            cid = f"{c}-T{idx:02d}"
            lembar_rows.append(dict(id=cid, chapter=c, kalimat=kal))
            kunci_rows.append(dict(id=cid, chapter=c, is_anchor=is_anc, sumber=";".join(sorted(srcs))))

    lem_df = pd.DataFrame(lembar_rows)
    lem_df.to_csv(BUTA / "lembar.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    pd.DataFrame(kunci_rows).to_csv(BUTA / "kunci.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    n_gen_uniq = int(sum(1 - r["is_anchor"] for r in kunci_rows))
    print(f"Dibuat buta_t2/lembar.csv: {len(lem_df)} baris ({n_gen_uniq} unik Tahap 2 + 20 jangkar).", flush=True)

    for bi in range(5):
        chs_b = rem15[bi * 3 : (bi + 1) * 3]
        lines = []
        for c in chs_b:
            lines.append(f"================ {c} =================")
            sub_d = df[df["chapter"] == c]
            for i, r in enumerate(sub_d.itertuples()):
                lines.append(f"{i:03d} [{r.panel}] {r.pembicara} ({r.tipe}): {r.teks}")
            lines.append(f"--- LEMBAR BUTA {c} ---")
            for r in lem_df[lem_df["chapter"] == c].itertuples():
                lines.append(f"{r.id} | {r.kalimat}")
        out_txt = SCRATCH / f"t2_{bi + 1}.txt"
        out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Ekspor scratch {out_txt.name}: {chs_b}, total baris={len(lines)}", flush=True)


if __name__ == "__main__":
    main()
