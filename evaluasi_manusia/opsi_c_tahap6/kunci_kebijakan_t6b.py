"""kunci_kebijakan_t6b.py — Tahap 6B Langkah 3:
Kunci 100% kebijakan verifikator, pergeseran DPO, dan konsensus lintas-arsitektur MURNI pada VAL_UJI_10 + VAL_CHS (0% REM15/CADANGAN8):
1. Evaluasi v5_super_ens vs v5_plus_mdeb3_ens (+v3_mdeb_focused 0.08) vs v6_hybrid_ens -> val_benchmark_t6b.csv.
2. Skor seluruh kandidat VAL_CHS (v6, v7L, v8L, v9L) ternormalisasi -> val_chs_scores_t6b.json.
3. Hitung pergeseran DPO empiris v8L vs v7L pada VAL_CHS beam0.
4. Grid search konsensus tingkat-chapter (consensus_balanced & consensus_high_prec) di VAL_CHS -> config_terkunci_t6b.json.
"""
import gc
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer
import torch
from transformers import PreTrainedTokenizerFast

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_PV6B = _load_mod("_t6bk_pv6b", Path(__file__).resolve().parent / "pipeline_v6b.py")
_LM6 = _load_mod("_t6bk_lm6", Path(__file__).resolve().parent / "latih_manhwa_nli_v6.py")
_LM5 = _LM6._LM5
_SD5 = _LM6._SD5
_SD3 = _LM6._SD3
_LM4 = _LM6._LM4
_FOC3 = _LM6._FOC3
_LM3 = _LM6._LM3
_M3 = _PV6B._M3
_EV3 = _PV6B._EV3
_IV6 = _PV6B._IV6
_U4 = _PV6B._U4

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap6")
T5_DIR = Path("evaluasi_manusia/opsi_c_tahap5")
T3_DIR = Path("evaluasi_manusia/opsi_c_tahap3")

MOD_V6_MDEB = Path("model/manhwa_nli_v6_mdeb_2m7")
MOD_V5_MDEB = _LM5.MOD_V5_MDEB
MOD_V5_BGE = _LM5.MOD_V5_BGE
MOD_V4_MDEB = _LM5.MOD_V4_MDEB
MOD_V4_BGE = _LM5.MOD_V4_BGE
MOD_V3_ROB = _LM5.MOD_V3_ROB
MOD_V3_MDEB = Path("model/manhwa_nli_v3_mdeb_focused")
MOD_V1 = _LM5.MOD_V1

ST_NAME = _LM5.ST_NAME
DEV = _LM5.DEV
SEED = 0


def _score_val_chs_v6b(
    val_chs_units: list[dict],
    val_beams_t5: dict,
    val_beams_v9: list,
    units_map: dict[str, list[str]],
    cals: dict,
    ensembles: dict,
    enc,
) -> dict[str, dict[str, float]]:
    """Skor seluruh kandidat unik ternormalisasi VAL_CHS pada seluruh model dasar & ensemble."""
    out_p = OUT_DIR / "val_chs_scores_t6b.json"
    lut: dict[str, dict[str, float]] = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}

    for cache_p in (T5_DIR / "scores_cache_t5.json", OUT_DIR / "val_chs_scores_t6.json", OUT_DIR / "scores_cache_t6.json"):
        if cache_p.exists():
            sub_c = json.loads(cache_p.read_text(encoding="utf-8"))
            for k, v in sub_c.items():
                if k not in lut:
                    lut[k] = dict(v)
                else:
                    merged = dict(v)
                    merged.update(lut[k])
                    lut[k] = merged

    uniq: list[tuple[str, int, str]] = []
    seen = set()

    def _reg(c: str, uno: int, raw_s: str):
        sn = _PV6B.normalisasi_partikel_tokoh_v6b(raw_s)
        if not sn:
            return
        k = (str(c), int(uno), sn)
        if k not in seen:
            seen.add(k)
            uniq.append(k)

    for ui, ur in enumerate(val_chs_units):
        c, uno = str(ur["chapter"]), int(ur["unit"])
        for pk in ("v6_6b", "v7L_6b", "v8L_12b"):
            for bm in val_beams_t5[pk][ui]:
                for s in bm:
                    _reg(c, uno, s)
        for bm in val_beams_v9[ui]:
            for s in bm:
                _reg(c, uno, s)

    emb_cache: dict[str, np.ndarray] = {}
    model_specs = [
        ("v5_mdeb_2m7", MOD_V5_MDEB, cals["v5_mdeb_2m7"], True),
        ("v5_bge_m3", MOD_V5_BGE, cals["v5_bge_m3"], True),
        ("v6_mdeb_2m7", MOD_V6_MDEB, cals["v6_mdeb_2m7"], True),
        ("v4_mdeb_2m7", MOD_V4_MDEB, cals["v4_mdeb_2m7"], False),
        ("v4_bge_m3", MOD_V4_BGE, cals["v4_bge_m3"], False),
        ("v3_rob_focused", MOD_V3_ROB, cals["v3_rob_focused"], False),
        ("v3_mdeb_focused", MOD_V3_MDEB, cals["v3_mdeb_focused"], False),
        ("v1_unit_m", MOD_V1, {"max_length": 320, "max_prem_toks": 260, "temperature": 1.0}, False),
    ]

    for m_nm, m_dir, cal, is_ord3 in model_specs:
        miss = [k for k in uniq if m_nm not in lut.get(f"{k[0]}||{k[1]}||{k[2]}", {})]
        if not miss:
            continue
        print(f"  [VAL_CHS NLI] Menyekor {len(miss)} kalimat dengan {m_nm}...", flush=True)
        max_len = int(cal["max_length"])
        max_prem = int(cal["max_prem_toks"])
        temp = max(1e-3, float(cal["temperature"]))
        tok, mdl = (_LM5.load_nli_v5_3class_backbone(str(m_dir), grad_ckpt=False) if is_ord3 else _LM4.load_nli_v4_backbone(str(m_dir), grad_ckpt=False))
        mdl.eval()
        prems, hyps = [], []
        for c, uno, kal in miss:
            if is_ord3:
                pr = _SD5.build_cross_unit_v6_premise(units_map, c, int(uno), kal, enc, tok, max_prem_toks=max_prem, emb_cache=emb_cache)
            else:
                uk = f"{c}::u{int(uno)}"
                ul = units_map[uk]
                if uk not in emb_cache:
                    emb_cache[uk] = enc(ul)
                pr = _SD3.build_v6_premise(ul, kal, enc, tok, max_prem, line_embs=emb_cache[uk])
            prems.append(pr)
            hyps.append(kal)
        if is_ord3:
            lg = _LM5.predict_v5_logits_raw(mdl, tok, prems, hyps, bs=16, max_length=max_len, use_bf16=False)
            arr = _LM5.v5_logits_to_score(lg, temp=temp, alpha=float(cal.get("alpha", 0.0)))
        else:
            lg = _FOC3.predict_logits_raw(mdl, tok, prems, hyps, bs=16, max_length=max_len, use_bf16=False)
            arr = torch.softmax(lg / temp, dim=-1)[:, 1].numpy().astype(float)
        for (c, uno, kal), val in zip(miss, arr):
            lut.setdefault(f"{c}||{uno}||{kal}", {})[m_nm] = round(float(val), 6)
        del mdl
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()

    for c, uno, kal in uniq:
        row = lut[f"{c}||{uno}||{kal}"]
        for enm, w_list in ensembles.items():
            agg = sum(float(w) * float(row[m]) for m, w in w_list)
            w_sum = sum(float(w) for _, w in w_list)
            row[enm] = round(agg / max(1e-9, w_sum), 6)

    out_p.write_text(json.dumps(lut, ensure_ascii=False), encoding="utf-8")
    return lut


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    d_p = OUT_DIR / "data_nli_v6.json"
    vb_t5_p = T5_DIR / "val_chs_beams_t5.json"
    vb_v9_p = OUT_DIR / "val_chs_beams_v9_t6b.json"
    assert d_p.exists() and vb_t5_p.exists() and vb_v9_p.exists()

    payload = json.loads(d_p.read_text(encoding="utf-8"))
    units_map: dict[str, list[str]] = payload["units"]
    all_ex: list[dict] = payload["examples"]
    sp_meta = payload["splits"]
    assert not ({ex["chapter"] for ex in all_ex} & (set(sp_meta["rem15"]) | set(sp_meta["cadangan8"])))

    by_sp: dict[str, list[dict]] = {}
    for ex in all_ex:
        by_sp.setdefault(ex["split"], []).append(ex)

    val_uji_ex = by_sp["val_uji"]
    val_hard_ex = [
        ex for ex in (by_sp["val_syn"] + by_sp["val_oof"])
        if ex["kind"] in ("gold_pos", "oof_pos", "oof_actor_mismatch", "syn_actor_swap")
    ]
    val_conv_ex = [ex for ex in by_sp["val_syn"] if ex["kind"] in ("gold_pos", "syn_converse_dir")]

    st = SentenceTransformer(ST_NAME, device=DEV, local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
    pv6b = _PV6B.PenyaringV6b(tokoh["pembicara"].tolist(), enc)

    df_dlg = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df_dlg["teks"] = df_dlg["teks"].astype(str).str.replace("\n", " ")
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_U4.KB_MODEL, "tokenizer.json", local_files_only=True))

    val_chs = sorted(sp_meta["val_chs"])
    val_uji_chs = sorted(sp_meta["val_uji_10"])
    assert not (set(val_chs) & (set(sp_meta["rem15"]) | set(sp_meta["cadangan8"])))
    assert not (set(val_uji_chs) & (set(sp_meta["rem15"]) | set(sp_meta["cadangan8"])))

    ch_ctx_all, unit_dfs_all = {}, {}
    for c in sorted(set(val_chs) | set(val_uji_chs)):
        d_ch = df_dlg[df_dlg["chapter"] == c]
        ch_ctx_all[c] = pv6b.prepare_chapter(d_ch)
        for ui, u_df in enumerate(adegan.unit_chapter(d_ch, tok_seg), 1):
            unit_dfs_all[(c, ui)] = u_df

    # Tandai lolos_v6b pada VAL_UJI_10
    v5_m = np.array([bool(ex.get("lolos_v5", True)) for ex in val_uji_ex])
    v6b_flags = [pv6b.cek_satu_v6b(ex["kalimat"], ch_ctx_all[ex["chapter"]], u_df=unit_dfs_all[(ex["chapter"], int(ex["unit"]))])[0] for ex in val_uji_ex]
    v6b_m = np.array(v6b_flags)
    print(f"VAL_UJI_10: total={len(val_uji_ex)}, lolos_v5={int(v5_m.sum())}, lolos_v6b={int(v6b_m.sum())}", flush=True)

    cal_rob3 = json.loads((MOD_V3_ROB / "calibration.json").read_text(encoding="utf-8"))
    cal_mdeb3 = json.loads((MOD_V3_MDEB / "calibration.json").read_text(encoding="utf-8"))
    cal_v4_mdeb = json.loads((MOD_V4_MDEB / "calibration.json").read_text(encoding="utf-8"))
    cal_v4_bge = json.loads((MOD_V4_BGE / "calibration.json").read_text(encoding="utf-8"))
    cal_v5_mdeb = json.loads((MOD_V5_MDEB / "calibration.json").read_text(encoding="utf-8"))
    cal_v5_bge = json.loads((MOD_V5_BGE / "calibration.json").read_text(encoding="utf-8"))
    cal_v6_mdeb = json.loads((MOD_V6_MDEB / "calibration.json").read_text(encoding="utf-8"))

    # 1. Benchmark Verifikator tanpa bias sintetik (sel_t5)
    y_ns = np.array([1 if float(ex["skor"]) >= 0.5 else 0 for ex in val_uji_ex])
    y_ben = np.array([1 if ex["penilaian"] == "Benar" else 0 for ex in val_uji_ex])
    y_hard = np.array([1 if float(ex["y"]) >= 0.5 else 0 for ex in val_hard_ex])
    y_conv = np.array([1 if float(ex["y"]) >= 0.5 else 0 for ex in val_conv_ex])

    res_map: dict[str, dict] = {}
    emb_single_cache: dict[str, np.ndarray] = {}

    def _eval_single(m_dir: Path, max_prem: int, max_len: int, temp: float):
        tok, mdl = _LM4.load_nli_v4_backbone(str(m_dir), grad_ckpt=False)
        ck = _FOC3.build_clause_eval_cache(val_uji_ex, units_map, enc, tok, max_prem)
        hp, cvp = [], []
        for lst_ex, dst in [(val_hard_ex, hp), (val_conv_ex, cvp)]:
            for ex in lst_ex:
                uk = ex["unit_key"]
                if uk not in emb_single_cache:
                    emb_single_cache[uk] = enc(units_map[uk])
                pr = _SD3.build_v6_premise(units_map[uk], ex["kalimat"], enc, tok, max_prem, line_embs=emb_single_cache[uk])
                dst.append((pr, ex["kalimat"], float(ex["y"]), 1.0, ex["split"], ex))
        ev = _FOC3.eval_scores_with_clauses(mdl, tok, val_uji_ex, ck, val_hard_ex, hp, max_len, False, temperature=temp)
        lg_cv = _FOC3.predict_logits_raw(mdl, tok, [x[0] for x in cvp], [x[1] for x in cvp], 16, max_len, False)
        p_cv = torch.softmax(lg_cv / max(1e-3, temp), dim=-1)[:, 1].numpy()
        ev["auc_val_converse_hard"] = _LM3.safe_auc(y_conv, p_cv)
        ev["p_cv"] = p_cv
        ev["auc_uji_v6b_ns_u"] = _LM3.safe_auc(y_ns[v6b_m], ev["p_u"][v6b_m])
        ev["auc_uji_v6b_ben_u"] = _LM3.safe_auc(y_ben[v6b_m], ev["p_u"][v6b_m])
        ev["sel_t5"] = (float(ev["auc_uji_v5_ns_u"]) + float(ev["auc_uji_v5_ben_u"]) + float(ev["auc_val_chs_hard"])) / 3.0
        del mdl
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()
        return ev

    res_map["v3_rob_focused"] = _eval_single(MOD_V3_ROB, 260, 320, float(cal_rob3["temperature"]))
    res_map["v3_mdeb_focused"] = _eval_single(MOD_V3_MDEB, 280, 340, float(cal_mdeb3["temperature"]))
    res_map["v4_mdeb_2m7"] = _eval_single(MOD_V4_MDEB, 280, 340, float(cal_v4_mdeb["temperature"]))
    res_map["v4_bge_m3"] = _eval_single(MOD_V4_BGE, 280, 340, float(cal_v4_bge["temperature"]))

    for m_nm, m_dir, cal in [
        ("v5_mdeb_2m7", MOD_V5_MDEB, cal_v5_mdeb),
        ("v5_bge_m3", MOD_V5_BGE, cal_v5_bge),
        ("v6_mdeb_2m7", MOD_V6_MDEB, cal_v6_mdeb),
    ]:
        tok, mdl = _LM5.load_nli_v5_3class_backbone(str(m_dir), grad_ckpt=False)
        ck = _LM5.build_v5_clause_eval_cache(val_uji_ex, units_map, enc, tok, _SD5.MAX_PREM_V5)
        hp, cvp = [], []
        for lst_ex, dst in [(val_hard_ex, hp), (val_conv_ex, cvp)]:
            for ex in lst_ex:
                pr = _SD5.build_cross_unit_v6_premise(units_map, ex["chapter"], int(ex["unit"]), ex["kalimat"], enc, tok, _SD5.MAX_PREM_V5, emb_cache=emb_single_cache)
                dst.append((pr, ex["kalimat"], float(ex["y"]), 1.0, ex["split"], ex))
        u_prems, u_hyps, _, _, _ = ck
        lg_u = _LM5.predict_v5_logits_raw(mdl, tok, u_prems, u_hyps, bs=12, max_length=int(cal["max_length"]), use_bf16=False)
        lg_h = _LM5.predict_v5_logits_raw(mdl, tok, [x[0] for x in hp], [x[1] for x in hp], bs=12, max_length=int(cal["max_length"]), use_bf16=False)
        lg_cv = _LM5.predict_v5_logits_raw(mdl, tok, [x[0] for x in cvp], [x[1] for x in cvp], bs=12, max_length=int(cal["max_length"]), use_bf16=False)
        temp, alph = float(cal["temperature"]), float(cal["alpha"])
        p_u = _LM5.v5_logits_to_score(lg_u, temp=temp, alpha=alph)
        p_h = _LM5.v5_logits_to_score(lg_h, temp=temp, alpha=alph)
        p_cv = _LM5.v5_logits_to_score(lg_cv, temp=temp, alpha=alph)
        a_ns = _LM3.safe_auc(y_ns[v5_m], p_u[v5_m])
        a_bn = _LM3.safe_auc(y_ben[v5_m], p_u[v5_m])
        a_hd = _LM3.safe_auc(y_hard, p_h)
        res_map[m_nm] = {
            "auc_uji_v5_ns_u": a_ns, "auc_uji_v5_ben_u": a_bn,
            "auc_uji_v6b_ns_u": _LM3.safe_auc(y_ns[v6b_m], p_u[v6b_m]),
            "auc_uji_v6b_ben_u": _LM3.safe_auc(y_ben[v6b_m], p_u[v6b_m]),
            "auc_val_chs_hard": a_hd, "auc_val_converse_hard": _LM3.safe_auc(y_conv, p_cv),
            "sel_t5": (a_ns + a_bn + a_hd) / 3.0,
            "p_u": p_u, "p_h": p_h, "p_cv": p_cv,
        }
        del mdl
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()

    v5_base_w = [("v5_bge_m3", 0.35), ("v5_mdeb_2m7", 0.20), ("v4_bge_m3", 0.25), ("v4_mdeb_2m7", 0.10), ("v3_rob_focused", 0.10)]
    ens_specs = {
        "v5_super_ens": v5_base_w,
        "v5_plus_mdeb3_ens": [(m, round(0.92 * w, 6)) for m, w in v5_base_w] + [("v3_mdeb_focused", 0.08)],
        "v6_hybrid_ens": [("v6_mdeb_2m7", 0.28), ("v5_bge_m3", 0.28), ("v4_bge_m3", 0.24), ("v4_mdeb_2m7", 0.10), ("v3_rob_focused", 0.10)],
    }
    for enm, w_list in ens_specs.items():
        p_u = sum(w * res_map[m]["p_u"] for m, w in w_list)
        p_h = sum(w * res_map[m]["p_h"] for m, w in w_list)
        p_cv = sum(w * res_map[m]["p_cv"] for m, w in w_list)
        a_ns = _LM3.safe_auc(y_ns[v5_m], p_u[v5_m])
        a_bn = _LM3.safe_auc(y_ben[v5_m], p_u[v5_m])
        a_hd = _LM3.safe_auc(y_hard, p_h)
        res_map[enm] = {
            "auc_uji_v5_ns_u": a_ns, "auc_uji_v5_ben_u": a_bn,
            "auc_uji_v6b_ns_u": _LM3.safe_auc(y_ns[v6b_m], p_u[v6b_m]),
            "auc_uji_v6b_ben_u": _LM3.safe_auc(y_ben[v6b_m], p_u[v6b_m]),
            "auc_val_chs_hard": a_hd, "auc_val_converse_hard": _LM3.safe_auc(y_conv, p_cv),
            "sel_t5": (a_ns + a_bn + a_hd) / 3.0,
            "p_u": p_u, "p_h": p_h, "p_cv": p_cv,
        }

    bench_order = [
        "v3_rob_focused", "v3_mdeb_focused", "v4_mdeb_2m7", "v4_bge_m3",
        "v5_mdeb_2m7", "v5_bge_m3", "v6_mdeb_2m7",
        "v6_hybrid_ens", "v5_super_ens", "v5_plus_mdeb3_ens",
    ]
    bench_rows = [
        {
            "model": m,
            "auc_uji_v5_ns_u": round(float(res_map[m]["auc_uji_v5_ns_u"]), 4),
            "auc_uji_v5_ben_u": round(float(res_map[m]["auc_uji_v5_ben_u"]), 4),
            "auc_uji_v6b_ns_u": round(float(res_map[m]["auc_uji_v6b_ns_u"]), 4),
            "auc_uji_v6b_ben_u": round(float(res_map[m]["auc_uji_v6b_ben_u"]), 4),
            "auc_val_chs_hard": round(float(res_map[m]["auc_val_chs_hard"]), 4),
            "auc_val_converse_hard": round(float(res_map[m]["auc_val_converse_hard"]), 4),
            "sel_t5": round(float(res_map[m]["sel_t5"]), 4),
        }
        for m in bench_order
    ]
    df_b = pd.DataFrame(bench_rows)
    df_b.to_csv(OUT_DIR / "val_benchmark_t6b.csv", index=False, encoding="utf-8-sig")
    print("\n=== BENCHMARK VERIFIKATOR TAHAP 6B (TANPA BIAS SINTETIK) ===", flush=True)
    print(df_b.to_string(index=False), flush=True)

    sel_v5 = float(res_map["v5_super_ens"]["sel_t5"])
    sel_plus = float(res_map["v5_plus_mdeb3_ens"]["sel_t5"])
    winner_nli = "v5_plus_mdeb3_ens" if sel_plus >= sel_v5 + 0.0020 else "v5_super_ens"
    winner_sel_t5 = float(res_map[winner_nli]["sel_t5"])
    print(f"Kunci winner_nli = {winner_nli} (sel_t5={winner_sel_t5:.4f}; v5_super={sel_v5:.4f}, v5_plus_mdeb3={sel_plus:.4f})", flush=True)

    sc_win_v6b = res_map[winner_nli]["p_u"][v6b_m]
    tau_floor = float(np.quantile(sc_win_v6b, 0.35))
    tau_std = float(np.quantile(sc_win_v6b, 0.55))
    tau_high = float(np.quantile(sc_win_v6b, 0.65))
    tau_strict = float(np.quantile(sc_win_v6b, 0.72))

    # 2. Skor VAL_CHS & estimasi pergeseran DPO (v8L vs v7L)
    R_at = pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")
    val_chs_units = [
        {"chapter": str(c), "unit": int(r.unit), "gold": _PV6B.SPLIT(str(r.ringkasan_ko))}
        for c, g in R_at.groupby("chapter", sort=False)
        if c in set(val_chs)
        for r in g.itertuples()
    ]
    assert len(val_chs_units) == 63
    vb_t5 = json.loads(vb_t5_p.read_text(encoding="utf-8"))
    vb_v9 = json.loads(vb_v9_p.read_text(encoding="utf-8"))["v9L_6b"]
    cals_all = {
        "v5_mdeb_2m7": cal_v5_mdeb, "v5_bge_m3": cal_v5_bge, "v6_mdeb_2m7": cal_v6_mdeb,
        "v4_mdeb_2m7": cal_v4_mdeb, "v4_bge_m3": cal_v4_bge,
        "v3_rob_focused": cal_rob3, "v3_mdeb_focused": cal_mdeb3,
    }
    val_sc_lut = _score_val_chs_v6b(val_chs_units, vb_t5, vb_v9, units_map, cals_all, ens_specs, enc)

    def _mean_b0_clean(pk: str, beams_list: list) -> float:
        vals = []
        for ui, ur in enumerate(val_chs_units):
            c, uno = ur["chapter"], int(ur["unit"])
            u_df = unit_dfs_all[(c, uno)]
            seen_u = set()
            for pos, raw_s in enumerate(beams_list[ui][0] if beams_list[ui] else []):
                if pos > 1:
                    break
                sn = _PV6B.normalisasi_partikel_tokoh_v6b(raw_s)
                if not sn or sn in seen_u:
                    continue
                seen_u.add(sn)
                if pv6b.cek_satu_v6b(sn, ch_ctx_all[c], u_df=u_df)[0]:
                    vals.append(float(val_sc_lut[f"{c}||{uno}||{sn}"][winner_nli]))
        return float(np.mean(vals))

    mean_v7_b0 = _mean_b0_clean("v7L_6b", vb_t5["v7L_6b"])
    mean_v8_b0 = _mean_b0_clean("v8L_12b", vb_t5["v8L_12b"])
    mean_v9_b0 = _mean_b0_clean("v9L_6b", vb_v9)
    shift_v8L = round(float(np.clip(mean_v8_b0 - mean_v7_b0, 0.02, 0.08)), 4)
    gen_shifts = {"v6": 0.0, "v7L": 0.0, "v9L": 0.0, "v8L": shift_v8L}
    print(f"[VAL_CHS beam0 mean {winner_nli}] v7L={mean_v7_b0:.4f}, v8L={mean_v8_b0:.4f}, v9L={mean_v9_b0:.4f} -> shift_v8L={shift_v8L:.4f}", flush=True)

    # Precompute embedding lookup & gold signatures untuk grid search cepat di VAL_CHS
    all_val_txts = set()
    for ui, ur in enumerate(val_chs_units):
        all_val_txts.update(ur["gold"])
        for pk in ("v6_6b", "v8L_12b"):
            for bm in vb_t5[pk][ui]:
                for raw_s in bm:
                    sn = _PV6B.normalisasi_partikel_tokoh_v6b(raw_s)
                    if sn:
                        all_val_txts.add(sn)
        for bm in vb_v9[ui]:
            for raw_s in bm:
                sn = _PV6B.normalisasi_partikel_tokoh_v6b(raw_s)
                if sn:
                    all_val_txts.add(sn)
    t_list = sorted(all_val_txts)
    E_arr = enc(t_list)
    E_LUT = {t: E_arr[i] for i, t in enumerate(t_list)}
    gold_by_cu = {
        (ur["chapter"], int(ur["unit"])): (
            np.stack([E_LUT[g] for g in ur["gold"]]),
            [_M3.parse_sent_sig(g) for g in ur["gold"]],
        )
        for ur in val_chs_units
    }

    unit_entries_by_ch = {c: [] for c in val_chs}
    for ui, ur in enumerate(val_chs_units):
        c, uno = ur["chapter"], int(ur["unit"])
        unit_entries_by_ch[c].append(
            {
                "unit": uno,
                "u_df": unit_dfs_all[(c, uno)],
                "beams_by_gen": {"v6": vb_t5["v6_6b"][ui], "v9L": vb_v9[ui], "v8L": vb_t5["v8L_12b"][ui]},
            }
        )

    ext_dual, ext_tri = {}, {}
    for c in val_chs:
        ext_dual[c] = _PV6B.extract_unit_candidates_v6b(c, unit_entries_by_ch[c], ["v6", "v9L"], val_sc_lut, winner_nli, pv6b, ch_ctx_all[c], unit_dfs_all)
        ext_tri[c] = _PV6B.extract_unit_candidates_v6b(c, unit_entries_by_ch[c], ["v6", "v9L", "v8L"], val_sc_lut, winner_nli, pv6b, ch_ctx_all[c], unit_dfs_all)

    def _eval_val_chs_grid(ext_map: dict, gen_keys: list[str], w_ag: float, tau_cons: float, top_k: int) -> dict:
        pol = {"w_ag": w_ag, "tau_cons": tau_cons, "tau_floor": tau_floor, "top_k": top_k, "rescue_top1": True}
        ch_sc = []
        tot_n, ne = 0, 0
        all_f = []
        for c in val_chs:
            cands, pools, fb = ext_map[c]
            kept = _PV6B.select_consensus_chapter_v6b(cands, pools, gen_keys, gen_shifts, pol, E_LUT, fallback_cands=fb)
            tot_n += len(kept)
            if kept:
                ne += 1
                ch_vals = []
                for x in kept:
                    eg, gsigs = gold_by_cu[(c, int(x["unit"]))]
                    ss = eg @ E_LUT[x["kalimat"]]
                    jg = int(np.argmax(ss))
                    ps = x["_sig"]
                    subj_ok = bool(ps.get("subj") and ps["subj"] == gsigs[jg].get("subj"))
                    rec_g, rec_s = gsigs[jg].get("recip", ""), ps.get("recip", "")
                    rec_ok = (not rec_s) or (not rec_g) or (rec_s == rec_g)
                    fp = 1.0 if (ss[jg] >= 0.66 and subj_ok and rec_ok) else (0.5 if (ss[jg] >= 0.56 and subj_ok) else 0.0)
                    ch_vals.append(fp)
                    all_f.append(fp)
                ch_sc.append(float(np.mean(ch_vals)))
            else:
                ch_sc.append(0.0)
        return {
            "macro0_val_chs": round(float(np.mean(ch_sc)), 4),
            "micro_val_chs": round(float(np.mean(all_f)) if all_f else 0.0, 4),
            "min_ch_val_chs": round(float(min(ch_sc)), 4),
            "ch_nonempty": int(ne),
            "n": int(tot_n),
        }

    # 3. Grid search murni di VAL_CHS (w_ag, q -> tau_cons, top_k)
    cand_grids = []
    for w_ag in (0.18, 0.24, 0.30):
        # Hitung distribusi s_comp kandidat bersih Tri-Gen di VAL_CHS untuk menentukan kuantil tau_cons
        tmp_pol = {"w_ag": w_ag, "tau_cons": 0.0, "tau_floor": -1.0, "top_k": 99, "rescue_top1": False}
        s_comps = []
        for c in val_chs:
            cands, pools, _ = ext_tri[c]
            for it in _PV6B.select_consensus_chapter_v6b(cands, pools, ["v6", "v9L", "v8L"], gen_shifts, tmp_pol, E_LUT):
                s_comps.append(float(it["s_comp"]))
        # Gunakan semua kandidat sebelum dedup agar kuantil bersih mewakili seluruh distribusi s_comp kandidat VAL_CHS
        s_comps_all = []
        for c in val_chs:
            cands, pools, _ = ext_tri[c]
            for x in cands:
                uno, g, sn = int(x["unit"]), x["gen"], x["kalimat"]
                s_adj = float(x["s_nli"]) - float(gen_shifts.get(g, 0.0))
                es = E_LUT[sn]
                sig_s = _M3.parse_sent_sig(sn)
                ags = []
                for go in ("v6", "v9L", "v8L"):
                    if go != g and pools.get(uno, {}).get(go):
                        pl = pools[uno][go]
                        sims = np.stack([E_LUT[t] for t in pl]) @ es
                        k = int(np.argmax(sims))
                        ags.append(_PV6B._sent_agreement_factor(sig_s, _M3.parse_sent_sig(pl[k])) * float(sims[k]))
                s_ag = float(np.mean(ags)) if ags else s_adj
                s_comps_all.append((1.0 - w_ag) * s_adj + w_ag * s_ag)

        for q in (0.45, 0.52, 0.60, 0.68, 0.75):
            tau_c = round(float(np.quantile(s_comps_all, q)), 4)
            for top_k in (5, 6):
                m_dual = _eval_val_chs_grid(ext_dual, ["v6", "v9L"], w_ag, tau_c, top_k)
                m_tri = _eval_val_chs_grid(ext_tri, ["v6", "v9L", "v8L"], w_ag, tau_c, top_k)
                cand_grids.append(
                    {
                        "w_ag": w_ag, "q": q, "tau_cons": tau_c, "top_k": top_k,
                        "dual": m_dual, "tri": m_tri,
                        "avg_macro0": round(0.5 * (m_dual["macro0_val_chs"] + m_tri["macro0_val_chs"]), 4),
                    }
                )

    bal_feas = [
        g for g in cand_grids
        if g["tri"]["ch_nonempty"] == 12 and g["dual"]["ch_nonempty"] == 12 and 40 <= g["tri"]["n"] <= 58
    ]
    if not bal_feas:
        bal_feas = [g for g in cand_grids if g["tri"]["ch_nonempty"] == 12]
    bal_pick = max(
        bal_feas,
        key=lambda g: (
            g["avg_macro0"],
            -abs(g["tri"]["n"] - 48) * 0.0001,
            g["tri"]["min_ch_val_chs"],
            g["tri"]["micro_val_chs"],
        ),
    )

    hp_feas = [
        g for g in cand_grids
        if g["tri"]["ch_nonempty"] == 12
        and g["tau_cons"] >= bal_pick["tau_cons"] + 0.02
        and 32 <= g["tri"]["n"] <= 46
    ]
    if not hp_feas:
        hp_feas = [g for g in cand_grids if g["tri"]["ch_nonempty"] == 12 and g["tau_cons"] >= bal_pick["tau_cons"] + 0.01]
    if not hp_feas:
        hp_feas = [g for g in cand_grids if g["tri"]["ch_nonempty"] == 12]
    hp_pick = max(
        hp_feas,
        key=lambda g: (
            g["tri"]["macro0_val_chs"],
            g["tri"]["micro_val_chs"],
            g["tri"]["min_ch_val_chs"],
            -abs(g["tri"]["n"] - 39) * 0.0001,
        ),
    )

    consensus_balanced = {
        "w_ag": bal_pick["w_ag"], "q_ref": bal_pick["q"], "tau_cons": bal_pick["tau_cons"],
        "tau_floor": round(tau_floor, 4), "top_k": bal_pick["top_k"], "rescue_top1": True,
        "val_chs_dual": bal_pick["dual"], "val_chs_tri": bal_pick["tri"],
    }
    consensus_high_prec = {
        "w_ag": hp_pick["w_ag"], "q_ref": hp_pick["q"], "tau_cons": hp_pick["tau_cons"],
        "tau_floor": round(tau_floor, 4), "top_k": hp_pick["top_k"], "rescue_top1": True,
        "val_chs_tri": hp_pick["tri"],
    }

    # 4. Kalibrasi v9L-Primary + Cross-Verified Supplement murni pada VAL_CHS (ext_tri)
    hyb_cands = []
    for tau_sup_nli in (round(tau_high, 4), round(tau_strict, 4)):
        for tau_sup_agree in (0.52, 0.58, 0.64):
            for top_k_h in (5, 6):
                pol_h = {
                    "w_ag": 0.24,
                    "tau_std": round(tau_std, 4),
                    "tau_sup_nli": tau_sup_nli,
                    "tau_sup_agree": tau_sup_agree,
                    "top_k": top_k_h,
                    "rescue_top1": True,
                }
                ch_sc_h, all_f_h = [], []
                tot_n_h, ne_h = 0, 0
                for c in val_chs:
                    cands, pools, fb = ext_tri[c]
                    kept = _PV6B.select_v9_primary_hybrid_v6b(cands, pools, gen_shifts, pol_h, E_LUT, fallback_cands=fb)
                    tot_n_h += len(kept)
                    if kept:
                        ne_h += 1
                        ch_vals = []
                        for x in kept:
                            eg, gsigs = gold_by_cu[(c, int(x["unit"]))]
                            ss = eg @ E_LUT[x["kalimat"]]
                            jg = int(np.argmax(ss))
                            ps = x["_sig"]
                            subj_ok = bool(ps.get("subj") and ps["subj"] == gsigs[jg].get("subj"))
                            rec_g, rec_s = gsigs[jg].get("recip", ""), ps.get("recip", "")
                            rec_ok = (not rec_s) or (not rec_g) or (rec_s == rec_g)
                            fp = 1.0 if (ss[jg] >= 0.66 and subj_ok and rec_ok) else (0.5 if (ss[jg] >= 0.56 and subj_ok) else 0.0)
                            ch_vals.append(fp)
                            all_f_h.append(fp)
                        ch_sc_h.append(float(np.mean(ch_vals)))
                    else:
                        ch_sc_h.append(0.0)
                hyb_cands.append(
                    {
                        **pol_h,
                        "macro0_val_chs": round(float(np.mean(ch_sc_h)), 4),
                        "micro_val_chs": round(float(np.mean(all_f_h)) if all_f_h else 0.0, 4),
                        "min_ch_val_chs": round(float(min(ch_sc_h)), 4),
                        "ch_nonempty": int(ne_h),
                        "n": int(tot_n_h),
                    }
                )
    hyb_feas = [h for h in hyb_cands if h["ch_nonempty"] == 12]
    v9_primary_hybrid = max(
        hyb_feas,
        key=lambda h: (h["macro0_val_chs"], h["micro_val_chs"], h["min_ch_val_chs"], h["tau_sup_nli"], h["tau_sup_agree"], -h["top_k"]),
    )

    print(f"\n[VAL_CHS Kunci consensus_balanced] {consensus_balanced}", flush=True)
    print(f"[VAL_CHS Kunci consensus_high_prec] {consensus_high_prec}", flush=True)
    print(f"[VAL_CHS Kunci v9_primary_hybrid] {v9_primary_hybrid}", flush=True)

    locked = {
        "replan_triggered": False,
        "score_mode": "p_u",
        "winner_nli": winner_nli,
        "winner_sel_t5": round(winner_sel_t5, 4),
        "tau_floor": round(tau_floor, 4),
        "tau_std": round(tau_std, 4),
        "tau_high": round(tau_high, 4),
        "tau_strict": round(tau_strict, 4),
        "val_chs_mean_b0": {"v7L": round(mean_v7_b0, 4), "v8L": round(mean_v8_b0, 4), "v9L": round(mean_v9_b0, 4)},
        "gen_shifts": gen_shifts,
        "consensus_balanced": consensus_balanced,
        "consensus_high_prec": consensus_high_prec,
        "v9_primary_hybrid": v9_primary_hybrid,
        "models": {
            "v5_mdeb_2m7": cal_v5_mdeb, "v5_bge_m3": cal_v5_bge, "v6_mdeb_2m7": cal_v6_mdeb,
            "v4_mdeb_2m7": cal_v4_mdeb, "v4_bge_m3": cal_v4_bge,
            "v3_rob_focused": cal_rob3, "v3_mdeb_focused": cal_mdeb3,
        },
        "ensembles": {k: [[m, round(float(w), 6)] for m, w in v] for k, v in ens_specs.items()},
    }
    (OUT_DIR / "config_terkunci_t6b.json").write_text(json.dumps(locked, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nTersimpan {OUT_DIR / 'config_terkunci_t6b.json'}!", flush=True)

    del st
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
