"""evaluasi_tahap4.py — Tahap 4 Langkah 4:
Part A: Bake-off zero-leakage Manhwa-NLI v4 vs v3 vs v1 & 6-beam rerank di rem15 (206 T5-v6 + 102 Control v3)
Part B: Head-to-head generator T5-v7-Large vs T5-v6-Base di VAL_CHS (63 unit acuan atomik)
Part C: Generasi 6-beam T5-v7-Large + v4 di rem15, metrik otomatis, perbandingan ch173, & lembar buta buta_t4/
"""
import csv
import gc
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from scipy.stats import t as student_t, wilcoxon
from sentence_transformers import SentenceTransformer
from sklearn.metrics import average_precision_score
from transformers import AutoModelForSeq2SeqLM, PreTrainedTokenizerFast

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_EV3 = _load_mod("_t4e_ev3", ROOT / "evaluasi_manusia/opsi_c_tahap3/evaluasi_tahap3.py")
_LM4 = _load_mod("_t4e_lm4", Path(__file__).resolve().parent / "latih_manhwa_nli_v4.py")
_SD4 = _LM4._SD4
_SD3 = _LM4._SD3
_FOC3 = _LM4._FOC3
_M3 = _SD4._M3
_IV6 = _SD4._IV6
_P5 = _SD4._P5
_U4 = _SD4._U4

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap4")
OUT_DIR.mkdir(parents=True, exist_ok=True)
BUTA4 = OUT_DIR / "buta_t4"
BUTA4.mkdir(parents=True, exist_ok=True)
T3_BASE = Path("evaluasi_manusia/opsi_c_tahap3")
T2_BASE = Path("evaluasi_manusia/opsi_c_tahap2")
OA_BASE = Path("evaluasi_manusia/uji_opsi_a_15ch")

MOD_V6 = Path("model/t5_opsi_c_v6_s0")
MOD_V7L = Path("model/t5_v7_large_s0")
ST_NAME = _SD4.ST_NAME
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EOS = 1


def char_rouge_l_f1(pred: str, ref: str) -> float:
    a = _U4._norm_cmp(pred)
    b = _U4._norm_cmp(ref)
    if not a or not b:
        return 0.0
    m, n = len(a), len(b)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        ai = a[i - 1]
        for j in range(1, n + 1):
            if ai == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    lcs = prev[n]
    if lcs == 0:
        return 0.0
    p = lcs / m
    r = lcs / n
    return float(2.0 * p * r / (p + r))


def run_generate_beams(mod_dir: Path, inputs: list[str], num_beams: int = 6, num_ret: int = 6, max_length: int = 144) -> list[list[list[str]]]:
    print(f"Generasi {mod_dir} (n={len(inputs)}, beams={num_beams}, ret={num_ret})...", flush=True)
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(mod_dir / "tokenizer.json"),
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    mdl = AutoModelForSeq2SeqLM.from_pretrained(mod_dir, dtype=torch.float32).to(DEV).eval()
    mdl.config.use_cache = True
    out = []
    for x_txt in inputs:
        ids = torch.tensor([[i for i in tok(x_txt)["input_ids"] if i != EOS][:999] + [EOS]], device=DEV)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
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


def score_records_unified(
    records: list[tuple[list[str], str]],
    models_cfg: dict,
    ensembles_cfg: dict,
    enc,
) -> dict[str, np.ndarray]:
    """Skor seluruh (u_lines, kalimat) sekali jalan untuk keempat model + semua ensemble v3/v4."""
    model_dirs = {
        "v4_mdeb_2m7": Path("model/manhwa_nli_v4_mdeb_2m7"),
        "v4_bge_m3": Path("model/manhwa_nli_v4_bge_m3"),
        "v3_rob_focused": Path("model/manhwa_nli_v3_rob_focused"),
        "v3_mdeb_focused": Path("model/manhwa_nli_v3_mdeb_focused"),
    }
    emb_cache: dict[tuple[str, ...], np.ndarray] = {}
    scores: dict[str, np.ndarray] = {}

    for m_nm, m_dir in model_dirs.items():
        cal = models_cfg[m_nm]
        max_len = int(cal["max_length"])
        max_prem = int(cal["max_prem_toks"])
        temp = max(1e-3, float(cal["temperature"]))
        fp32_ev = bool(cal.get("fp32_eval", True))
        tok, mdl = _LM4.load_nli_v4_backbone(str(m_dir), grad_ckpt=False)
        mdl.eval()
        mt = (getattr(mdl.config, "model_type", "") or "").lower()

        prems, hyps = [], []
        for u_lines, hyp in records:
            uk = tuple(u_lines)
            if uk not in emb_cache:
                emb_cache[uk] = enc(u_lines)
            prems.append(_SD3.build_v6_premise(u_lines, hyp, enc, tok, max_prem, line_embs=emb_cache[uk]))
            hyps.append(hyp)

        probs = []
        with torch.no_grad():
            for i in range(0, len(hyps), 16):
                inp = _U4.tokenize_nli_pairs(tok, prems[i : i + 16], hyps[i : i + 16], max_length=max_len, model_type=mt).to(DEV)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda" and not fp32_ev)):
                    lg = mdl(**inp).logits.float()
                probs.append(torch.softmax(lg / temp, dim=-1)[:, 1].cpu().numpy())
        scores[m_nm] = np.concatenate(probs, axis=0).astype(float) if probs else np.empty(0, dtype=float)
        del mdl
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()

    for ens_nm, members in ensembles_cfg.items():
        scores[ens_nm] = sum(scores[m] for m in members) / float(len(members))
    return scores


def main():
    t_start = time.time()
    cfg4 = json.loads((OUT_DIR / "config_terkunci_t4.json").read_text(encoding="utf-8"))
    assert not cfg4.get("replan_triggered", False), "Re-plan aktif di Tahap 4! Hentikan."
    cfg3 = json.loads((T3_BASE / "config_terkunci_t3.json").read_text(encoding="utf-8"))

    v4_win = str(cfg4["winner"])
    tau4_floor = float(cfg4["tau_floor"])
    tau4_std = float(cfg4["tau_std"])
    tau4_strict = float(cfg4["tau_strict"])
    v3_win_nm = str(cfg3["winner"])
    tau3_std = float(cfg3["tau_std"])
    print(f"Konfigurasi terkunci Tahap 4: winner={v4_win} | floor={tau4_floor:.4f}, std={tau4_std:.4f}, strict={tau4_strict:.4f}", flush=True)

    # Muat data dialog & cek integritas split
    df_dialog = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df_dialog["teks"] = df_dialog["teks"].astype(str).str.replace("\n", " ")
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_U4.KB_MODEL, "tokenizer.json"))
    tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")

    REM15 = sorted(_SD4.REM15)
    CADANGAN8 = set(_SD4.CADANGAN8)
    VAL_CHS = sorted(_SD4.VAL_CHS)
    assert not (set(REM15) & CADANGAN8) and not (set(VAL_CHS) & CADANGAN8)

    # Muat blind eval Tahap 2 (206 T2 + 102 Control v3) & kandidat_t2_15ch.json
    df_t2 = pd.read_csv(T2_BASE / "buta_t2/kalimat_dinilai_t2_15ch.csv", dtype=str, encoding="utf-8-sig").fillna("")
    for col in ["in_beam0", "in_v1rerank", "skor", "v1_ch", "v1_cl", "v1_unit", "v1_comb"]:
        df_t2[col] = df_t2[col].astype(float)
    for col in ["in_beam0", "in_v1rerank"]:
        df_t2[col] = df_t2[col].astype(int)
    for col in ["lolos_v5", "verif_any", "verif_all", "is_single", "is_compound"]:
        df_t2[col] = df_t2[col].astype(str).str.lower().isin({"true", "1"})

    df_oa = pd.read_csv(OA_BASE / "buta_opsi_a/kalimat_dinilai_15ch.csv", dtype=str, encoding="utf-8-sig").fillna("")
    for col in ["in_control", "skor", "v1_ch", "v1_cl", "v1_unit", "v1_comb", "v2e_cl"]:
        df_oa[col] = df_oa[col].astype(float)
    for col in ["lolos_final", "lolos_v5", "verif_any", "verif_all", "is_single"]:
        df_oa[col] = df_oa[col].astype(str).str.lower().isin({"true", "1"})

    assert sorted(df_t2["chapter"].unique().tolist()) == REM15 and len(df_t2) == 206
    kand_t2 = json.loads((T2_BASE / "kandidat_t2_15ch.json").read_text(encoding="utf-8"))
    meta_t2 = json.loads((T2_BASE / "meta_t2_15ch.json").read_text(encoding="utf-8"))
    kand_oa = json.loads((OA_BASE / "kandidat_15ch.json").read_text(encoding="utf-8"))
    meta_oa = json.loads((OA_BASE / "meta_15ch_opsi_a.json").read_text(encoding="utf-8"))

    # --- Persiapkan rekaman Part A (T2 206 + Ctrl 102 + seluruh beam kandidat_t2) ---
    unit_pos_map = _EV3.map_t2_items_to_units_and_pos(kand_t2, meta_t2, REM15)
    t2_units, t2_pos_b0, t2_pos_vr = [], [], []
    t2_records: list[tuple[list[str], str]] = []
    for _, r in df_t2.iterrows():
        c, kal = str(r["chapter"]), str(r["kalimat"])
        info_b0 = unit_pos_map.get(("v6_atomik_beam0", c, kal))
        info_vr = unit_pos_map.get(("v6_atomik_v1rerank", c, kal))
        ref_info = info_vr or info_b0
        assert ref_info is not None
        t2_records.append((ref_info["u_lines"], kal))
        t2_units.append(int(ref_info["unit"]))
        t2_pos_b0.append(int(info_b0["pos"]) if info_b0 else -1)
        t2_pos_vr.append(int(info_vr["pos"]) if info_vr else -1)
    df_t2["unit"] = t2_units
    df_t2["pos_beam0"] = t2_pos_b0
    df_t2["pos_v1rerank"] = t2_pos_vr
    df_t2["has_ilhaeng"] = df_t2["kalimat"].str.contains("일행", regex=False)

    df_ctrl = df_oa[df_oa["in_control"] == 1].copy().reset_index(drop=True)
    assert len(df_ctrl) == 102
    ctrl_u_map = _EV3.map_ctrl_to_v6_units(kand_oa, df_ctrl, df_dialog, tok_seg)
    ctrl_records = [(ctrl_u_map[(str(r["chapter"]), str(r["kalimat"]))], str(r["kalimat"])) for _, r in df_ctrl.iterrows()]

    # --- Persiapkan Part B (VAL_CHS 63 unit) & generasi 6-beam v6 vs v7-Large ---
    R_at = pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")
    val_chs_units = []
    for c, g in R_at.groupby("chapter", sort=False):
        if c not in set(VAL_CHS):
            continue
        U = adegan.unit_chapter(df_dialog[df_dialog["chapter"] == c], tok_seg)
        for r in g.itertuples():
            u = U[int(r.unit) - 1]
            ulines = _IV6.format_unit_v6_lines(u, include_header=True)
            val_chs_units.append({"chapter": c, "unit": int(r.unit), "x_v6": "\n".join(ulines), "u_lines": ulines, "gold": _IV6.SPLIT(str(r.ringkasan_ko))})
    assert len(val_chs_units) == 63

    val_b_v6 = run_generate_beams(MOD_V6, [u["x_v6"] for u in val_chs_units], num_beams=6, num_ret=6)
    val_b_v7 = run_generate_beams(MOD_V7L, [u["x_v6"] for u in val_chs_units], num_beams=6, num_ret=6)

    # --- Persiapkan Part C: generasi 6-beam T5-v7-Large pada rem15 ---
    kand4_p = OUT_DIR / "kandidat_t4_15ch.json"
    if not kand4_p.exists():
        rem_units4 = []
        for c in REM15:
            U = adegan.unit_chapter(df_dialog[df_dialog["chapter"] == c], tok_seg)
            for idx, u in enumerate(U, 1):
                ulines = _IV6.format_unit_v6_lines(u, include_header=True)
                rem_units4.append({"chapter": c, "unit": idx, "u_lines": ulines, "x_v6": "\n".join(ulines)})
        beams4 = run_generate_beams(MOD_V7L, [r["x_v6"] for r in rem_units4], num_beams=6, num_ret=6)
        for r, bm in zip(rem_units4, beams4):
            r["beams"] = bm
        kand4_p.write_text(json.dumps(rem_units4, ensure_ascii=False), encoding="utf-8")
    else:
        print("Memuat cache kandidat_t4_15ch.json...", flush=True)
        rem_units4 = json.loads(kand4_p.read_text(encoding="utf-8"))
        for r in rem_units4:
            if "u_lines" not in r:
                r["u_lines"] = r["x_v6"].splitlines()

    # Kumpulkan SEMUA pasangan unik (tuple(u_lines), kalimat) agar NLI dimuat cuma 1 kali!
    uniq_records: list[tuple[list[str], str]] = []
    rec_idx_map: dict[tuple[tuple[str, ...], str], int] = {}

    def _reg_rec(ulines: list[str], kal: str) -> int:
        k = (tuple(ulines), kal)
        if k not in rec_idx_map:
            rec_idx_map[k] = len(uniq_records)
            uniq_records.append((ulines, kal))
        return rec_idx_map[k]

    for ul, kal in t2_records + ctrl_records:
        _reg_rec(ul, kal)
    for ur in kand_t2:
        ul = ur["x_v6"].splitlines()
        for bm in ur["beams"]:
            for s in bm:
                _reg_rec(ul, s)
    for ui, u_rec in enumerate(val_chs_units):
        ul = u_rec["u_lines"]
        for bm in val_b_v6[ui] + val_b_v7[ui]:
            for s in bm:
                _reg_rec(ul, s)
    for ur in rem_units4:
        ul = ur["u_lines"]
        for bm in ur["beams"]:
            for s in bm:
                _reg_rec(ul, s)

    print(f"\n=== SKORING TERPADU 4 MODEL NLI PADA {len(uniq_records)} PASANGAN UNIK (Parts A+B+C) ===", flush=True)
    st = SentenceTransformer(ST_NAME, device=DEV, local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    pv5 = _P5.PenyaringV5(tokoh["pembicara"].tolist(), enc)
    all_scores = score_records_unified(uniq_records, cfg4["models"], cfg4["ensembles"], enc)

    def _sc(model_key: str, ul: list[str], kal: str) -> float:
        return float(all_scores[model_key][rec_idx_map[(tuple(ul), kal)]])

    # =========================================================================
    # PART A — Evaluasi Zero-Leakage Verifikator v4 pada rem15 (T5-v6 & Ctrl v3)
    # =========================================================================
    score_keys_all = list(cfg4["models"].keys()) + list(cfg4["ensembles"].keys())
    for k_sc in score_keys_all:
        df_t2[k_sc] = [_sc(k_sc, ul, kal) for ul, kal in t2_records]
        df_ctrl[k_sc] = [_sc(k_sc, ul, kal) for ul, kal in ctrl_records]
    df_t2["v4_win"] = df_t2[v4_win]
    df_ctrl["v4_win"] = df_ctrl[v4_win]
    df_t2["v3_win"] = df_t2[v3_win_nm]
    df_ctrl["v3_win"] = df_ctrl[v3_win_nm]

    df_t2.to_csv(OUT_DIR / "kalimat_dinilai_t4_verif_15ch.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    df_ctrl.to_csv(OUT_DIR / "ctrl_dinilai_t4_verif_15ch.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

    for dsub in (df_t2, df_ctrl):
        dsub["y_benar"] = (dsub["penilaian"] == "Benar").astype(int)
        dsub["y_non_salah"] = (dsub["skor"] >= 0.5).astype(int)
        for cb in ("lolos_v5", "verif_any"):
            dsub[f"{cb}_num"] = dsub[cb].astype(float)

    VERIF_COLS = [
        "lolos_v5_num", "verif_any_num", "v1_ch", "v1_cl", "v1_unit", "v1_comb",
        "v3_rob_focused", "v3_mdeb_focused", "v3_ens_foc",
        "v4_mdeb_2m7", "v4_bge_m3", "v4_ens_2", "v4_ens_3", "v4_ens_mdeb", "v4_ens_super",
    ]
    rng_auc = np.random.default_rng(42)
    auc_rows = []
    for sname, sdf in [
        ("t2_semua_206", df_t2),
        ("t2_lolos_v5", df_t2[df_t2["lolos_v5"]]),
        ("t2_beam0", df_t2[df_t2["in_beam0"] == 1]),
        ("t2_v1rerank", df_t2[df_t2["in_v1rerank"] == 1]),
        ("ctrl_v3_102", df_ctrl),
    ]:
        bs_idx = rng_auc.integers(0, len(sdf), size=(5000, len(sdf)))
        for tcol, tname in [("y_benar", "Benar (vs Sebagian/Salah)"), ("y_non_salah", "Non-Salah (skor>=0.5 vs Salah)")]:
            y = sdf[tcol].astype(int).values
            for vcol in VERIF_COLS:
                sc = sdf[vcol].astype(float).values
                auc = _EV3.fast_auc(y, sc)
                ap = float(average_precision_score(y, sc))
                aucs_b = [a for idx in bs_idx if not np.isnan(a := _EV3.fast_auc(y[idx], sc[idx]))]
                auc_rows.append(
                    {
                        "subset": sname, "n": len(sdf), "pos": int(y.sum()), "target": tname, "verifikator": vcol,
                        "roc_auc": float(auc), "ci_bawah": float(np.percentile(aucs_b, 2.5)), "ci_atas": float(np.percentile(aucs_b, 97.5)),
                        "pr_auc": ap, "rata_pos": float(sc[y == 1].mean()) if (y == 1).any() else np.nan,
                        "rata_neg": float(sc[y == 0].mean()) if (y == 0).any() else np.nan,
                    }
                )
    df_auc = pd.DataFrame(auc_rows)
    df_auc.round(4).to_csv(OUT_DIR / "auc_v4_tahap4.csv", index=False, encoding="utf-8-sig")
    print("\n=== PART A: BAKE-OFF ROC-AUC v4 vs v3 vs v1 (t2_lolos_v5 & t2_semua_206) ===", flush=True)
    print(df_auc[df_auc["subset"].isin(["t2_lolos_v5", "t2_semua_206"])].round(4).to_string(index=False), flush=True)

    print("\n=== UJI SELISIH ROC-AUC v4 (bootstrap 5000) ===", flush=True)
    for sname, sdf in [("t2_lolos_v5", df_t2[df_t2["lolos_v5"]]), ("t2_semua_206", df_t2)]:
        bs_idx = np.random.default_rng(123).integers(0, len(sdf), size=(5000, len(sdf)))
        print(f"-- Subset {sname} (n={len(sdf)}) --")
        for tcol, tname in [("y_non_salah", "Non-Salah"), ("y_benar", "Benar")]:
            y = sdf[tcol].values
            for va, vb in [
                (v4_win, "v1_unit"),
                (v4_win, "v3_rob_focused"),
                (v4_win, "v3_mdeb_focused"),
                (v4_win, "v3_ens_foc"),
                ("v4_ens_3", v4_win),
                ("v4_ens_3", "v3_ens_foc"),
            ]:
                sa, sb = sdf[va].values, sdf[vb].values
                obs = _EV3.fast_auc(y, sa) - _EV3.fast_auc(y, sb)
                diffs = np.array([_EV3.fast_auc(y[idx], sa[idx]) - _EV3.fast_auc(y[idx], sb[idx]) for idx in bs_idx])
                diffs = diffs[~np.isnan(diffs)]
                p_two = 2.0 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean()))
                print(f"  [{tname:9s}] {va} vs {vb}: diff={obs:+.4f}, 95% CI [{np.percentile(diffs,2.5):+.4f}, {np.percentile(diffs,97.5):+.4f}], p_boot={p_two:.4f}")

    # Tabel Gerbang rem15 (Control v3 vs T2 v1 vs T3 v3 vs T4 v4)
    t2_lookup = df_t2.set_index(["chapter", "kalimat"]).to_dict("index")
    ctrl_lookup = df_ctrl.set_index(["chapter", "kalimat"]).to_dict("index")
    oa_lookup = df_oa.set_index(["chapter", "kalimat"]).to_dict("index")

    def enriched_items(vname: str, c: str) -> list[dict]:
        if vname == "control_v3_rerank":
            return [{**x, **ctrl_lookup.get((c, x["kalimat"]), oa_lookup[(c, x["kalimat"])]), "chapter": c, "pos": 0, "has_ilhaeng": "일행" in x["kalimat"]} for x in meta_oa["variants"][vname][c]]
        pos_key = "pos_beam0" if vname == "v6_atomik_beam0" else "pos_v1rerank"
        return [{**x, **t2_lookup[(c, x["kalimat"])], "chapter": c, "pos": int(t2_lookup[(c, x["kalimat"])][pos_key])} for x in meta_t2["variants"][vname][c]]

    def select_cfg(vname: str, gname: str, items: list[dict]) -> list[dict]:
        if vname == "control_v3_rerank":
            if gname == "semua":
                return list(items)
            valid = [x for x in items if x["lolos_final"]]
            if gname == "+ v1(0.97)+fb2":
                kept = [x for x in valid if x["v1_ch"] >= 0.97]
                if len(kept) < 2 and len(valid) > len(kept):
                    top_set = {x["kalimat"] for x in sorted(valid, key=lambda z: z["v1_comb"], reverse=True)[:2]}
                    kept = [x for x in valid if (x in kept) or (x["kalimat"] in top_set)]
                return kept
            if gname == "+ rag_strict":
                return [x for x in valid if x["verif_any"] and x["v1_cl"] >= 0.97 and x["v2e_cl"] >= 0.80]
        else:
            if gname == "semua":
                return list(items)
            valid_v5 = [x for x in items if x["lolos_v5"]]
            if gname == "+ v5":
                return valid_v5
            if gname == "+ v5+v1(0.97)+fb2":
                kept = [x for x in valid_v5 if x["v1_ch"] >= 0.97]
                if len(kept) < 2 and len(valid_v5) > len(kept):
                    top_set = {x["kalimat"] for x in sorted(valid_v5, key=lambda z: z["v1_comb"], reverse=True)[:2]}
                    kept = [x for x in valid_v5 if (x in kept) or (x["kalimat"] in top_set)]
                return kept
            if gname == "+ v5+v1_unit(0.96)+verif":
                return [x for x in valid_v5 if x["verif_any"] and x["v1_unit"] >= 0.96]
            if gname == "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2":
                pool = [x for x in valid_v5 if x["pos"] <= 1 and not x["has_ilhaeng"]]
                kept = [x for x in pool if x["v3_win"] >= tau3_std]
                if len(kept) < 2 and len(pool) > len(kept):
                    top_set = {x["kalimat"] for x in sorted(pool, key=lambda z: z["v3_win"], reverse=True)[:2]}
                    kept = [x for x in pool if (x in kept) or (x["kalimat"] in top_set)]
                return kept
            if gname == "+ v5 + v4(tau_std)+floor":
                kept = [x for x in valid_v5 if x["v4_win"] >= tau4_std]
                if len(kept) < 2:
                    fb_pool = [x for x in valid_v5 if x["v4_win"] >= tau4_floor]
                    top_set = {x["kalimat"] for x in sorted(fb_pool, key=lambda z: z["v4_win"], reverse=True)[:2]}
                    kept = [x for x in valid_v5 if (x in kept) or (x["kalimat"] in top_set)]
                return kept
            if gname == "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std)+floor":
                pool = [x for x in valid_v5 if x["pos"] <= 1 and not x["has_ilhaeng"]]
                kept = [x for x in pool if x["v4_win"] >= tau4_std]
                if len(kept) < 2:
                    fb_pool = [x for x in pool if x["v4_win"] >= tau4_floor]
                    top_set = {x["kalimat"] for x in sorted(fb_pool, key=lambda z: z["v4_win"], reverse=True)[:2]}
                    kept = [x for x in pool if (x in kept) or (x["kalimat"] in top_set)]
                return kept
            if gname == "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std) [no_fb]":
                return [x for x in valid_v5 if x["pos"] <= 1 and not x["has_ilhaeng"] and x["v4_win"] >= tau4_std]
            if gname == "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std)+fb2":
                pool = [x for x in valid_v5 if x["pos"] <= 1 and not x["has_ilhaeng"]]
                kept = [x for x in pool if x["v4_win"] >= tau4_std]
                if len(kept) < 2 and len(pool) > len(kept):
                    top_set = {x["kalimat"] for x in sorted(pool, key=lambda z: z["v4_win"], reverse=True)[:2]}
                    kept = [x for x in pool if (x in kept) or (x["kalimat"] in top_set)]
                return kept
            if gname == "+ v5 + pos<=1 + no_ilhaeng + v4(tau_strict)":
                return [x for x in valid_v5 if x["pos"] <= 1 and not x["has_ilhaeng"] and x["v4_win"] >= tau4_strict]
            if gname == "+ v5 + v4_and_v1":
                return [x for x in valid_v5 if x["v4_win"] >= tau4_std and x["v1_unit"] >= 0.95 and x["verif_any"]]
        raise ValueError((vname, gname))

    CONFIGS = [
        ("control_v3_rerank", "semua"),
        ("control_v3_rerank", "+ v1(0.97)+fb2"),
        ("control_v3_rerank", "+ rag_strict"),
        ("v6_atomik_beam0", "+ v5+v1(0.97)+fb2"),
        ("v6_atomik_beam0", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std)+floor"),
        ("v6_atomik_beam0", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std)+fb2"),
        ("v6_atomik_v1rerank", "semua"),
        ("v6_atomik_v1rerank", "+ v5"),
        ("v6_atomik_v1rerank", "+ v5+v1(0.97)+fb2"),
        ("v6_atomik_v1rerank", "+ v5+v1_unit(0.96)+verif"),
        ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2"),
        ("v6_atomik_v1rerank", "+ v5 + v4(tau_std)+floor"),
        ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std)+floor"),
        ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std) [no_fb]"),
        ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std)+fb2"),
        ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_strict)"),
        ("v6_atomik_v1rerank", "+ v5 + v4_and_v1"),
    ]

    rng_moe = np.random.default_rng(20261130)
    BOOT_CH_IDX = rng_moe.integers(0, len(REM15), size=(5000, len(REM15)))

    def cluster_boot_moe(df_cfg: pd.DataFrame) -> dict:
        by_ch_sum = np.zeros(len(REM15), dtype=float)
        by_ch_n = np.zeros(len(REM15), dtype=float)
        by_ch_mean = np.full(len(REM15), np.nan, dtype=float)
        for i, c in enumerate(REM15):
            sub = df_cfg[df_cfg["chapter"] == c] if not df_cfg.empty else df_cfg
            if len(sub) > 0:
                by_ch_sum[i] = float(sub["skor"].sum())
                by_ch_n[i] = float(len(sub))
                by_ch_mean[i] = by_ch_sum[i] / by_ch_n[i]
        k_ne = int((~np.isnan(by_ch_mean)).sum())
        moe_t = float(student_t.ppf(0.975, df=k_ne - 1)) * float(np.nanstd(by_ch_mean, ddof=1)) / np.sqrt(k_ne) if k_ne >= 2 else np.nan
        sums_b = by_ch_sum[BOOT_CH_IDX].sum(axis=1)
        ns_b = by_ch_n[BOOT_CH_IDX].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            micro_b = np.where(ns_b > 0, sums_b / ns_b, np.nan)
            macro_b = np.nanmean(by_ch_mean[BOOT_CH_IDX], axis=1)
        mi_ok = micro_b[~np.isnan(micro_b)]
        ma_ok = macro_b[~np.isnan(macro_b)]
        return {
            "moe95_micro_boot": float((np.percentile(mi_ok, 97.5) - np.percentile(mi_ok, 2.5)) / 2.0),
            "moe95_macro_t": moe_t,
            "moe95_macro_boot": float((np.percentile(ma_ok, 97.5) - np.percentile(ma_ok, 2.5)) / 2.0),
        }

    cfg_cache, main_rows = {}, []
    for vname, gname in CONFIGS:
        rows_c = [
            {
                "chapter": c, "kalimat": x["kalimat"], "penilaian": x["penilaian"],
                "skor": float(x["skor"]), "jenis": x["jenis"], "compound": _EV3.is_compound_sent(x["kalimat"]),
            }
            for c in REM15 for x in select_cfg(vname, gname, enriched_items(vname, c))
        ]
        df_c = pd.DataFrame(rows_c)
        cfg_cache[(vname, gname)] = df_c
        n = len(df_c)
        ch_counts = df_c.groupby("chapter").size().reindex(REM15, fill_value=0) if n else pd.Series(0, index=REM15)
        zero_ch = int((ch_counts == 0).sum())
        if n == 0:
            main_rows.append(dict(metode=vname, saring=gname, n=0, kal_per_ch=0.0, zero_ch=15, nonempty_ch=0))
            continue
        ch_scores = df_c.groupby("chapter")["skor"].mean()
        moe = cluster_boot_moe(df_c)
        main_rows.append(
            {
                "metode": vname, "saring": gname, "n": n, "kal_per_ch": float(n / 15.0),
                "zero_ch": zero_ch, "nonempty_ch": 15 - zero_ch,
                "skor_fakta": float(df_c["skor"].mean()), "skor_fakta_ch": float(ch_scores.mean()),
                "skor_fakta_ch15_zero0": float(ch_scores.reindex(REM15, fill_value=0.0).mean()), **moe,
                "benar_per_ch": float((df_c["penilaian"] == "Benar").sum() / 15.0),
                "benar_pct": float((df_c["penilaian"] == "Benar").mean()),
                "sebagian_pct": float((df_c["penilaian"] == "Sebagian salah").mean()),
                "salah_pct": float(df_c["penilaian"].isin(["Salah", "Tak bermakna"]).mean()),
                "tokoh_tertukar_pct": float((df_c["jenis"] == "Tokoh tertukar").mean()),
                "compound_pct": float(df_c["compound"].mean()),
            }
        )
    df_main = pd.DataFrame(main_rows)
    df_main.round(4).to_csv(OUT_DIR / "hasil_t4_verif_15ch.csv", index=False, encoding="utf-8-sig")
    print("\n=== TABEL UTAMA rem15 TAHAP 4 (GERBANG TERKUNCI v4 PADA T5-v6) ===", flush=True)
    cols_sh = ["metode", "saring", "n", "kal_per_ch", "zero_ch", "skor_fakta", "moe95_micro_boot", "skor_fakta_ch", "moe95_macro_t", "benar_per_ch", "benar_pct", "salah_pct", "tokoh_tertukar_pct"]
    print(df_main[cols_sh].round(4).to_string(index=False), flush=True)

    # Uji statistik berpasangan v4 vs Control v3, Tahap 2 v1, Tahap 3 v3
    per_ch_vec = lambda sub, fn: np.array([fn(sub[sub["chapter"] == c]) if not sub.empty else np.nan for c in REM15], dtype=float)
    METRICS_STAT = [
        ("skor_fakta", lambda x: float(x["skor"].mean()) if len(x) else np.nan),
        ("benar_per_ch", lambda x: float((x["penilaian"] == "Benar").sum())),
        ("salah_pct", lambda x: float((x["penilaian"] == "Salah").mean()) if len(x) else np.nan),
        ("tokoh_tertukar_pct", lambda x: float((x["jenis"] == "Tokoh tertukar").mean()) if len(x) else np.nan),
    ]
    COMPARISONS = [
        ("t4_vs_control", ("v6_atomik_v1rerank", "+ v5 + v4(tau_std)+floor"), ("control_v3_rerank", "+ v1(0.97)+fb2")),
        ("t4_vs_control", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std)+floor"), ("control_v3_rerank", "+ v1(0.97)+fb2")),
        ("t4_vs_control", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std)+fb2"), ("control_v3_rerank", "+ v1(0.97)+fb2")),
        ("t4_vs_control", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std) [no_fb]"), ("control_v3_rerank", "+ v1(0.97)+fb2")),
        ("t4_vs_control", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_strict)"), ("control_v3_rerank", "+ rag_strict")),
        ("t4_vs_control", ("v6_atomik_v1rerank", "+ v5 + v4_and_v1"), ("control_v3_rerank", "+ rag_strict")),
        ("t4_vs_t2", ("v6_atomik_v1rerank", "+ v5 + v4(tau_std)+floor"), ("v6_atomik_v1rerank", "+ v5+v1(0.97)+fb2")),
        ("t4_vs_t2", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std)+floor"), ("v6_atomik_v1rerank", "+ v5+v1(0.97)+fb2")),
        ("t4_vs_t2", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std)+fb2"), ("v6_atomik_v1rerank", "+ v5+v1(0.97)+fb2")),
        ("t4_vs_t2", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std) [no_fb]"), ("v6_atomik_v1rerank", "+ v5+v1(0.97)+fb2")),
        ("t4_vs_t3", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std)+floor"), ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2")),
        ("t4_vs_t3", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std)+fb2"), ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2")),
        ("t4_vs_t3", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std) [no_fb]"), ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2")),
    ]
    rng_stat = np.random.default_rng(20261130)
    stat_rows = []
    for kel, ka, kb in COMPARISONS:
        da, db = cfg_cache[ka], cfg_cache[kb]
        for nm, fn in METRICS_STAT:
            A, B = per_ch_vec(da, fn), per_ch_vec(db, fn)
            m = ~np.isnan(A) & ~np.isnan(B)
            d = (A - B)[m]
            if len(d) == 0:
                continue
            bs = np.array([d[rng_stat.integers(0, len(d), len(d))].mean() for _ in range(5000)])
            p = float(wilcoxon(A[m], B[m]).pvalue) if len(d) >= 5 and (d != 0).any() else 1.0
            stat_rows.append(
                {
                    "kelompok": kel, "metode_a": ka[0], "saring_a": ka[1], "metode_b": kb[0], "saring_b": kb[1],
                    "ukuran": nm, "n_ch": int(m.sum()), "rata_a": float(A[m].mean()), "rata_b": float(B[m].mean()),
                    "selisih": float(d.mean()), "ci_bawah": float(np.percentile(bs, 2.5)), "ci_atas": float(np.percentile(bs, 97.5)),
                    "menang_a": int((d > 0).sum()), "kalah_a": int((d < 0).sum()), "seri": int((d == 0).sum()), "p_wilcoxon": p,
                }
            )
    df_stat = pd.DataFrame(stat_rows)
    df_stat["p_holm"] = np.nan
    for _, idx in df_stat.groupby(["kelompok", "ukuran"]).groups.items():
        sub = df_stat.loc[idx].dropna(subset=["p_wilcoxon"]).sort_values("p_wilcoxon")
        m_g, maks = len(sub), 0.0
        for r, i in enumerate(sub.index):
            maks = max(maks, min(1.0, (m_g - r) * float(df_stat.loc[i, "p_wilcoxon"])))
            df_stat.loc[i, "p_holm"] = maks
    df_stat.round(4).to_csv(OUT_DIR / "uji_statistik_t4_verif.csv", index=False, encoding="utf-8-sig")

    # Audit 18 FP v1 Tahap 2
    hc_fp = df_t2[df_t2["lolos_v5"] & df_t2["verif_any"] & (df_t2["v1_cl"] >= 0.97) & (df_t2["skor"] < 1.0)].copy()
    hc_fp["tolak_v4_std"] = hc_fp["v4_win"] < tau4_std
    hc_fp["tolak_v4_strict"] = hc_fp["v4_win"] < tau4_strict
    hc_fp["tolak_v4_floor"] = hc_fp["v4_win"] < tau4_floor
    hc_fp[["id", "chapter", "penilaian", "jenis", "v1_cl", "v1_unit", "v3_rob_focused", "v3_mdeb_focused", "v3_ens_foc", "v4_mdeb_2m7", "v4_bge_m3", "v4_ens_3", "tolak_v4_floor", "tolak_v4_std", "tolak_v4_strict", "kalimat", "catatan"]].round(4).to_csv(
        OUT_DIR / "audit_fp_v1_18_t4.csv", index=False, encoding="utf-8-sig"
    )
    print(f"\n=== AUDIT 18 FP v1 DENGAN v4 ({v4_win}): tolak floor={int(hc_fp['tolak_v4_floor'].sum())}/18 | std={int(hc_fp['tolak_v4_std'].sum())}/18 | strict={int(hc_fp['tolak_v4_strict'].sum())}/18 ===", flush=True)

    # Analisis 6-beam rerank v4 pada kandidat_t2_15ch.json
    ch_ctx_rem = {c: pv5.prepare_chapter(df_dialog[df_dialog["chapter"] == c]) for c in REM15}
    sw_vs_b0, sw_vs_vr, graded_all, graded_std, ungraded_n = 0, 0, [], [], 0
    v1rr_by_ch = {c: {x["kalimat"] for x in meta_t2["variants"]["v6_atomik_v1rerank"][c]} for c in REM15}
    by_ch_k2 = {c: [] for c in REM15}
    for ur in kand_t2:
        by_ch_k2[ur["chapter"]].append(ur)
    for c in REM15:
        seen_rr = set()
        for ur in by_ch_k2[c]:
            ul = ur["x_v6"].splitlines()
            b0 = [s for s in (ur["beams"][0] if ur["beams"] else []) if _U4._norm_cmp(s) not in seen_rr]
            best_sc, pick, best_bi = -1e9, b0, 0
            for bi, bm in enumerate(ur["beams"]):
                sd = [s for s in bm if _U4._norm_cmp(s) not in seen_rr]
                if not sd:
                    continue
                if not all(pv5.cek_satu_v5(s, ch_ctx_rem[c])[0] for s in sd):
                    continue
                sc = min(_sc(v4_win, ul, s) for s in sd) - 0.005 * bi
                if sc > best_sc:
                    best_sc, pick, best_bi = sc, sd, bi
            if best_bi != 0:
                sw_vs_b0 += 1
            for s in pick:
                seen_rr.add(_U4._norm_cmp(s))
                if s not in v1rr_by_ch[c]:
                    sw_vs_vr += 1
                row_g = t2_lookup.get((c, s))
                if row_g is not None:
                    sc4 = _sc(v4_win, ul, s)
                    graded_all.append(float(row_g["skor"]))
                    if sc4 >= tau4_std:
                        graded_std.append(float(row_g["skor"]))
                else:
                    ungraded_n += 1
    rerank_sum = {
        "total_units": len(kand_t2), "switched_vs_beam0": sw_vs_b0, "new_sents_vs_v1rerank": sw_vs_vr,
        "graded_picked": len(graded_all), "ungraded_picked": ungraded_n,
        "graded_mean_skor_all": round(float(np.mean(graded_all)), 4) if graded_all else None,
        "graded_mean_skor_tau_std": round(float(np.mean(graded_std)), 4) if graded_std else None,
        "graded_std_n": len(graded_std),
    }
    (OUT_DIR / "v4_beam_rerank_t2_summary.json").write_text(json.dumps(rerank_sum, indent=2), encoding="utf-8")
    print(f"Beam rerank v4 di kandidat_t2: {rerank_sum}", flush=True)

    # =========================================================================
    # PART B — Benchmark Generator VAL_CHS (63 Unit Acuan Atomik)
    # =========================================================================
    ch_ctx_val = {c: pv5.prepare_chapter(df_dialog[df_dialog["chapter"] == c]) for c in VAL_CHS}
    gen_rows = []
    for m_label, bset in [("T5-v6-Base", val_b_v6), ("T5-v7-Large", val_b_v7)]:
        for rr_mode in ("beam0", "v4_rerank"):
            tot_s, v5_ok, comp_n, ilh_n, subj_m = 0, 0, 0, 0, 0
            sims_g, rou_g, v3s, v4s, v4e3s = [], [], [], [], []
            for ui, u_rec in enumerate(val_chs_units):
                c, ul, gold = u_rec["chapter"], u_rec["u_lines"], u_rec["gold"]
                eg = enc(gold)
                g_subjs = [_M3.parse_sent_sig(g)["subj"] for g in gold]
                bms = bset[ui]
                if rr_mode == "beam0":
                    pick = bms[0] if bms else []
                else:
                    best_sc, pick = -1e9, (bms[0] if bms else [])
                    for bi, bm in enumerate(bms):
                        if not bm or not all(pv5.cek_satu_v5(s, ch_ctx_val[c])[0] for s in bm):
                            continue
                        sc = min(_sc(v4_win, ul, s) for s in bm) - 0.005 * bi
                        if sc > best_sc:
                            best_sc, pick = sc, bm
                for s in pick:
                    tot_s += 1
                    if pv5.cek_satu_v5(s, ch_ctx_val[c])[0]:
                        v5_ok += 1
                    if _EV3.is_compound_sent(s):
                        comp_n += 1
                    if "일행" in s:
                        ilh_n += 1
                    es = enc([s])[0]
                    ss_v = eg @ es
                    j = int(np.argmax(ss_v))
                    sims_g.append(float(ss_v[j]))
                    rou_g.append(char_rouge_l_f1(s, gold[j]))
                    if g_subjs[j] and _M3.parse_sent_sig(s)["subj"] == g_subjs[j]:
                        subj_m += 1
                    v3s.append(_sc("v3_ens_foc", ul, s))
                    v4s.append(_sc(v4_win, ul, s))
                    v4e3s.append(_sc("v4_ens_3", ul, s))
            gen_rows.append(
                {
                    "generator": m_label, "seleksi": rr_mode, "units": len(val_chs_units), "n": tot_s,
                    "kal_per_unit": round(tot_s / len(val_chs_units), 3),
                    "lolos_v5_pct": round(v5_ok / max(1, tot_s), 4),
                    "compound_pct": round(comp_n / max(1, tot_s), 4),
                    "has_ilhaeng_pct": round(ilh_n / max(1, tot_s), 4),
                    "exact_subj_match_pct": round(subj_m / max(1, tot_s), 4),
                    "sim_gold": round(float(np.mean(sims_g)), 4),
                    "rouge_l_f1": round(float(np.mean(rou_g)), 4),
                    "mean_v3_ens_foc": round(float(np.mean(v3s)), 4),
                    "mean_v4_win": round(float(np.mean(v4s)), 4),
                    "mean_v4_ens_3": round(float(np.mean(v4e3s)), 4),
                }
            )
    df_gen = pd.DataFrame(gen_rows)
    df_gen.to_csv(OUT_DIR / "benchmark_gen_val_chs.csv", index=False, encoding="utf-8-sig")
    print("\n=== PART B: BENCHMARK GENERATOR VAL_CHS (63 UNIT ACUAN ATOMIK) ===", flush=True)
    print(df_gen.to_string(index=False), flush=True)

    # =========================================================================
    # PART C — Generasi T5-v7-Large + v4 pada rem15 & Lembar Buta buta_t4/
    # =========================================================================
    by_ch4 = {c: [] for c in REM15}
    for ur in rem_units4:
        by_ch4[ur["chapter"]].append(ur)

    v7_variants = {"v7L_beam0": {c: [] for c in REM15}, "v7L_v4rerank": {c: [] for c in REM15}}
    sw_v7_cnt, tot_u4 = 0, 0
    for c in REM15:
        seen_b0, seen_rr = set(), set()
        for ur in by_ch4[c]:
            tot_u4 += 1
            ul = ur["u_lines"]
            b0 = [s for s in (ur["beams"][0] if ur["beams"] else []) if _U4._norm_cmp(s) not in seen_b0]
            for pi, s in enumerate(b0):
                seen_b0.add(_U4._norm_cmp(s))
                lo5, _, va5, _ = pv5.cek_satu_v5(s, ch_ctx_rem[c])
                v7_variants["v7L_beam0"][c].append(
                    {
                        "chapter": c, "unit": ur["unit"], "pos": pi, "kalimat": s, "has_ilhaeng": "일행" in s,
                        "lolos_v5": bool(lo5), "verif_any": bool(va5),
                        "compound": _EV3.is_compound_sent(s),
                        "v3_ens_foc": _sc("v3_ens_foc", ul, s), "v4_win": _sc(v4_win, ul, s),
                        "v4_ens_3": _sc("v4_ens_3", ul, s), "v4_mdeb_2m7": _sc("v4_mdeb_2m7", ul, s),
                    }
                )

            b0_rr = [s for s in (ur["beams"][0] if ur["beams"] else []) if _U4._norm_cmp(s) not in seen_rr]
            best_sc, pick = -1e9, b0_rr
            for bi, bm in enumerate(ur["beams"]):
                sd = [s for s in bm if _U4._norm_cmp(s) not in seen_rr]
                if not sd or not all(pv5.cek_satu_v5(s, ch_ctx_rem[c])[0] for s in sd):
                    continue
                sc = min(_sc(v4_win, ul, s) for s in sd) - 0.005 * bi
                if sc > best_sc:
                    best_sc, pick = sc, sd
            if pick != b0_rr:
                sw_v7_cnt += 1
            for pi, s in enumerate(pick):
                seen_rr.add(_U4._norm_cmp(s))
                lo5, _, va5, _ = pv5.cek_satu_v5(s, ch_ctx_rem[c])
                v7_variants["v7L_v4rerank"][c].append(
                    {
                        "chapter": c, "unit": ur["unit"], "pos": pi, "kalimat": s, "has_ilhaeng": "일행" in s,
                        "lolos_v5": bool(lo5), "verif_any": bool(va5),
                        "compound": _EV3.is_compound_sent(s),
                        "v3_ens_foc": _sc("v3_ens_foc", ul, s), "v4_win": _sc(v4_win, ul, s),
                        "v4_ens_3": _sc("v4_ens_3", ul, s), "v4_mdeb_2m7": _sc("v4_mdeb_2m7", ul, s),
                    }
                )
    print(f"\nRerank v7L_v4rerank ganti beam!=0: {sw_v7_cnt}/{tot_u4} ({sw_v7_cnt/max(1,tot_u4):.1%})", flush=True)

    def _select_v7_gate(items: list[dict], gname: str) -> list[dict]:
        valid = [x for x in items if x["lolos_v5"]]
        if gname == "+ v5":
            return valid
        if gname == "+ v5 + v4(tau_std)+floor":
            kept = [x for x in valid if x["v4_win"] >= tau4_std]
            if len(kept) < 2:
                fb = [x for x in valid if x["v4_win"] >= tau4_floor]
                ts = {x["kalimat"] for x in sorted(fb, key=lambda z: z["v4_win"], reverse=True)[:2]}
                kept = [x for x in valid if (x in kept) or (x["kalimat"] in ts)]
            return kept
        if gname == "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std)+floor":
            pool = [x for x in valid if x["pos"] <= 1 and not x["has_ilhaeng"]]
            kept = [x for x in pool if x["v4_win"] >= tau4_std]
            if len(kept) < 2:
                fb = [x for x in pool if x["v4_win"] >= tau4_floor]
                ts = {x["kalimat"] for x in sorted(fb, key=lambda z: z["v4_win"], reverse=True)[:2]}
                kept = [x for x in pool if (x in kept) or (x["kalimat"] in ts)]
            return kept
        if gname == "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std) [no_fb]":
            return [x for x in valid if x["pos"] <= 1 and not x["has_ilhaeng"] and x["v4_win"] >= tau4_std]
        if gname == "+ v5 + pos<=1 + no_ilhaeng + v4(tau_strict)":
            return [x for x in valid if x["pos"] <= 1 and not x["has_ilhaeng"] and x["v4_win"] >= tau4_strict]
        raise ValueError(gname)

    auto_rows = []
    # Sertakan pembanding otomatis T5-v6 + v3 / v4 dengan metrik otomatis identik
    for nm_src, fn_get in [
        ("T5-v6_v1rr + v3(tau_std)+fb2", lambda c: select_cfg("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2", enriched_items("v6_atomik_v1rerank", c))),
        ("T5-v6_v1rr + v4(tau_std)+floor", lambda c: select_cfg("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std)+floor", enriched_items("v6_atomik_v1rerank", c))),
        ("T5-v6_v1rr + v4(tau_std) [no_fb]", lambda c: select_cfg("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std) [no_fb]", enriched_items("v6_atomik_v1rerank", c))),
    ]:
        items_all = [x for c in REM15 for x in fn_get(c)]
        ch_c = {c: sum(1 for x in items_all if x["chapter"] == c) for c in REM15}
        auto_rows.append(
            {
                "pipeline": nm_src, "n": len(items_all), "kal_per_ch": round(len(items_all) / 15.0, 2),
                "zero_ch": sum(1 for v in ch_c.values() if v == 0),
                "compound_pct": round(float(np.mean([_EV3.is_compound_sent(x["kalimat"]) for x in items_all])), 4) if items_all else 0.0,
                "has_ilhaeng_pct": round(float(np.mean([bool(x["has_ilhaeng"]) for x in items_all])), 4) if items_all else 0.0,
                "mean_v3_ens_foc": round(float(np.mean([x["v3_ens_foc"] for x in items_all])), 4) if items_all else 0.0,
                "mean_v4_win": round(float(np.mean([x["v4_win"] for x in items_all])), 4) if items_all else 0.0,
                "mean_v4_ens_3": round(float(np.mean([x["v4_ens_3"] for x in items_all])), 4) if items_all else 0.0,
            }
        )

    for v7_nm in ("v7L_beam0", "v7L_v4rerank"):
        for gname in [
            "+ v5",
            "+ v5 + v4(tau_std)+floor",
            "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std)+floor",
            "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std) [no_fb]",
            "+ v5 + pos<=1 + no_ilhaeng + v4(tau_strict)",
        ]:
            items_all = [x for c in REM15 for x in _select_v7_gate(v7_variants[v7_nm][c], gname)]
            ch_c = {c: sum(1 for x in items_all if x["chapter"] == c) for c in REM15}
            auto_rows.append(
                {
                    "pipeline": f"{v7_nm} | {gname}", "n": len(items_all), "kal_per_ch": round(len(items_all) / 15.0, 2),
                    "zero_ch": sum(1 for v in ch_c.values() if v == 0),
                    "compound_pct": round(float(np.mean([x["compound"] for x in items_all])), 4) if items_all else 0.0,
                    "has_ilhaeng_pct": round(float(np.mean([x["has_ilhaeng"] for x in items_all])), 4) if items_all else 0.0,
                    "mean_v3_ens_foc": round(float(np.mean([x["v3_ens_foc"] for x in items_all])), 4) if items_all else 0.0,
                    "mean_v4_win": round(float(np.mean([x["v4_win"] for x in items_all])), 4) if items_all else 0.0,
                    "mean_v4_ens_3": round(float(np.mean([x["v4_ens_3"] for x in items_all])), 4) if items_all else 0.0,
                }
            )
    df_auto = pd.DataFrame(auto_rows)
    df_auto.to_csv(OUT_DIR / "ringkasan_otomatis_t4_15ch.csv", index=False, encoding="utf-8-sig")
    print("\n=== PART C: RINGKASAN OTOMATIS rem15 T5-v7-Large + v4 ===", flush=True)
    print(df_auto.to_string(index=False), flush=True)

    # Perbandingan ch173 berdampingan (Control v3 vs T5-v6 v3/v4 vs T5-v7-Large v4)
    rows_173 = []
    for lbl_m, lst in [
        ("T5-v6 + v3(tau_std)+fb2", select_cfg("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2", enriched_items("v6_atomik_v1rerank", "ch173"))),
        ("T5-v6 + v4(tau_std)+floor", select_cfg("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std)+floor", enriched_items("v6_atomik_v1rerank", "ch173"))),
        ("T5-v7L_v4rr + v4(tau_std)+floor", _select_v7_gate(v7_variants["v7L_v4rerank"]["ch173"], "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std)+floor")),
        ("T5-v7L_v4rr + v4(tau_std) [no_fb]", _select_v7_gate(v7_variants["v7L_v4rerank"]["ch173"], "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std) [no_fb]")),
    ]:
        for x in lst:
            rows_173.append(
                {
                    "pipeline": lbl_m, "unit": x.get("unit", -1), "pos": x.get("pos", 0),
                    "penilaian": x.get("penilaian", "BELUM_DINILAI"), "skor": x.get("skor", ""),
                    "jenis": x.get("jenis", ""), "v3_ens_foc": round(float(x["v3_ens_foc"]), 4),
                    "v4_win": round(float(x["v4_win"]), 4), "v4_ens_3": round(float(x["v4_ens_3"]), 4),
                    "kalimat": x["kalimat"], "catatan": x.get("catatan", ""),
                }
            )
    pd.DataFrame(rows_173).to_csv(OUT_DIR / "perbandingan_ch173_t4.csv", index=False, encoding="utf-8-sig")

    # Bangun lembar evaluasi buta buta_t4/lembar.csv + kunci.csv (T5-v7-Large lolos_v5 + 20 jangkar kalibrasi buta_t2)
    rng_a = np.random.default_rng(20261130)
    sel_anc, used_v = [], {"Benar": set(), "Sebagian salah": set(), "Salah": set()}
    new_v7_texts = {(c, x["kalimat"]) for vnm in ("v7L_beam0", "v7L_v4rerank") for c in REM15 for x in v7_variants[vnm][c] if x["lolos_v5"]}
    anc_cand = df_t2[~df_t2.apply(lambda r: (r["chapter"], r["kalimat"]) in new_v7_texts, axis=1)].copy()
    for verd, need_n in [("Benar", 7), ("Sebagian salah", 7), ("Salah", 6)]:
        sub = anc_cand[(anc_cand["penilaian"] == verd) & (~anc_cand["id"].isin(sel_anc))].sample(frac=1.0, random_state=int(rng_a.integers(0, 10**6)))
        picks = []
        for _, rr in sub.iterrows():
            if rr["chapter"] not in used_v[verd]:
                picks.append(rr)
                used_v[verd].add(rr["chapter"])
                if len(picks) == need_n:
                    break
        if len(picks) < need_n:
            p_ids = {p["id"] for p in picks}
            for _, rr in sub.iterrows():
                if rr["id"] not in p_ids:
                    picks.append(rr)
                    if len(picks) == need_n:
                        break
        sel_anc.extend(p["id"] for p in picks)
    anc_df = df_t2[df_t2["id"].isin(sel_anc)].copy()
    assert len(anc_df) == 20
    anc_by_ch = {c: [] for c in REM15}
    for _, rr in anc_df.iterrows():
        anc_by_ch[rr["chapter"]].append((rr["kalimat"], f"anchor::{rr['id']}"))

    rng_sh = random.Random(20261130)
    lembar_rows, kunci_rows = [], []
    for c in REM15:
        pmap: dict[str, tuple[int, set[str]]] = {}
        for vnm in ("v7L_beam0", "v7L_v4rerank"):
            for x in v7_variants[vnm][c]:
                if not x["lolos_v5"]:
                    continue
                if x["kalimat"] not in pmap:
                    pmap[x["kalimat"]] = (0, set())
                pmap[x["kalimat"]][1].add(vnm)
        for kal, tag in anc_by_ch[c]:
            pmap[kal] = (1, {tag})
        items_ch = list(pmap.items())
        rng_sh.shuffle(items_ch)
        for idx, (kal, (is_anc, srcs)) in enumerate(items_ch, 1):
            cid = f"{c}-U{idx:02d}"
            lembar_rows.append(dict(id=cid, chapter=c, kalimat=kal))
            kunci_rows.append(dict(id=cid, chapter=c, is_anchor=is_anc, sumber=";".join(sorted(srcs))))

    pd.DataFrame(lembar_rows).to_csv(BUTA4 / "lembar.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    pd.DataFrame(kunci_rows).to_csv(BUTA4 / "kunci.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    print(f"Tersimpan buta_t4/lembar.csv ({len(lembar_rows)} baris = {len(lembar_rows)-20} unik v7L + 20 jangkar) | total {time.time()-t_start:.1f}s.", flush=True)

    del st
    gc.collect()


if __name__ == "__main__":
    main()
