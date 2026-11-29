"""evaluasi_tahap6.py — Tahap 6 Langkah 4:
--tahap siapkan    : Part A (bake-off v6 di rem15 + T5-v6 Macro) + Part B (VAL_CHS 63 unit: MBR Split-v6 & Cross-18b)
                     + Part C awal (rem15 varian Tahap 6 & bangun HANYA buta_t6/lembar.csv tanpa kunci.csv bila ada kalimat baru)
--tahap finalisasi : Verifikasi 20 jangkar -> kunci.csv + kalimat_dinilai_t6_15ch.csv + audit_jangkar_t6.csv
                     + hasil_akhir_rem15_t6.csv + per_chapter_macro_t6.csv + uji_statistik_akhir_t6.csv + perbandingan_ch173_t6.csv
"""
import argparse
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
from huggingface_hub import hf_hub_download
from scipy.stats import t as student_t, wilcoxon
from sentence_transformers import SentenceTransformer
from sklearn.metrics import average_precision_score, cohen_kappa_score
import torch
from transformers import PreTrainedTokenizerFast

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_LM6 = _load_mod("_t6e_lm6", Path(__file__).resolve().parent / "latih_manhwa_nli_v6.py")
_PV6 = _LM6._PV6
_LM5 = _LM6._LM5
_SD5 = _LM6._SD5
_LM4 = _LM6._LM4
_SD3 = _SD5._SD3
_FOC3 = _LM6._FOC3
_M3 = _LM6._M3
_IV6 = _PV6._IV6
_U4 = _PV6._U4
_EV3 = _PV6._EV3
_EV4 = _load_mod("_t6e_ev4", ROOT / "evaluasi_manusia/opsi_c_tahap4/evaluasi_tahap4.py")
_EV5 = _load_mod("_t6e_ev5", ROOT / "evaluasi_manusia/opsi_c_tahap5/evaluasi_tahap5.py")

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap6")
OUT_DIR.mkdir(parents=True, exist_ok=True)
BUTA6 = OUT_DIR / "buta_t6"
BUTA6.mkdir(parents=True, exist_ok=True)

T5_BASE = Path("evaluasi_manusia/opsi_c_tahap5")
T4_BASE = Path("evaluasi_manusia/opsi_c_tahap4")
T3_BASE = Path("evaluasi_manusia/opsi_c_tahap3")
T2_BASE = Path("evaluasi_manusia/opsi_c_tahap2")
OA_BASE = Path("evaluasi_manusia/uji_opsi_a_15ch")

ST_NAME = _LM6.ST_NAME
DEV = _LM6.DEV
SKOR_MAP = {"Benar": 1.0, "Sebagian salah": 0.5, "Salah": 0.0, "Tak bermakna": 0.0}
REM15 = sorted(_SD5.REM15)
VAL_CHS = sorted(_SD5.VAL_CHS)


def load_existing_grade_map() -> tuple[dict[tuple[str, str], dict], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_t2_raw, df_oa, df_ctrl_raw = _EV5.load_t2_and_ctrl()
    df_t5_raw = pd.read_csv(T5_BASE / "buta_t5/kalimat_dinilai_t5_15ch.csv", dtype=str, encoding="utf-8-sig").fillna("")
    df_t5_raw["skor"] = df_t5_raw["skor"].astype(float)

    grade_map: dict[tuple[str, str], dict] = {}
    for _, r in df_oa.iterrows():
        grade_map[(str(r["chapter"]), str(r["kalimat"]))] = {
            "penilaian": str(r["penilaian"]), "skor": float(r["skor"]), "jenis": str(r["jenis"]), "catatan": str(r["catatan"])
        }
    for _, r in df_t2_raw.iterrows():
        grade_map[(str(r["chapter"]), str(r["kalimat"]))] = {
            "penilaian": str(r["penilaian"]), "skor": float(r["skor"]), "jenis": str(r["jenis"]), "catatan": str(r["catatan"])
        }
    for _, r in df_t5_raw[df_t5_raw["is_anchor"].astype(str) == "0"].iterrows():
        grade_map[(str(r["chapter"]), str(r["kalimat"]))] = {
            "penilaian": str(r["penilaian"]), "skor": float(r["skor"]), "jenis": str(r["jenis"]), "catatan": str(r["catatan"])
        }
    return grade_map, df_t2_raw, df_oa, df_ctrl_raw


def score_all_records_t6(
    uniq_records: list[tuple[str, int, str]],
    units_map: dict[str, list[str]],
    cfg6: dict,
    cfg5: dict,
    enc,
) -> dict[str, dict[str, float]]:
    """Skor seluruh (chapter, unit, kalimat) dengan model v6 + lengkapi model v1..v5 yang belum ada di scores_cache_t5.json."""
    sc_p6 = OUT_DIR / "scores_cache_t6.json"
    t5_lut = json.loads((T5_BASE / "scores_cache_t5.json").read_text(encoding="utf-8"))
    out_lut: dict[str, dict[str, float]] = json.loads(sc_p6.read_text(encoding="utf-8")) if sc_p6.exists() else {}
    for k, v in t5_lut.items():
        if k not in out_lut:
            out_lut[k] = dict(v)
        else:
            merged = dict(v)
            merged.update(out_lut[k])
            out_lut[k] = merged

    base_specs = [
        ("v5_mdeb_2m7", Path("model/manhwa_nli_v5_mdeb_2m7"), cfg6["models"]["v5_mdeb_2m7"], True),
        ("v5_bge_m3", Path("model/manhwa_nli_v5_bge_m3"), cfg6["models"]["v5_bge_m3"], True),
        ("v4_mdeb_2m7", Path("model/manhwa_nli_v4_mdeb_2m7"), cfg6["models"]["v4_mdeb_2m7"], False),
        ("v4_bge_m3", Path("model/manhwa_nli_v4_bge_m3"), cfg6["models"]["v4_bge_m3"], False),
        ("v3_rob_focused", Path("model/manhwa_nli_v3_rob_focused"), cfg6["models"]["v3_rob_focused"], False),
        ("v1_unit_m", Path("model/manhwa_nli_s0"), {"max_length": 320, "max_prem_toks": 260, "temperature": 1.0}, False),
    ]
    v6_specs = [
        ("v6_mdeb_2m7", Path("model/manhwa_nli_v6_mdeb_2m7"), cfg6["models"]["v6_mdeb_2m7"], True),
    ]

    emb_cache: dict[str, np.ndarray] = {}

    def _run_model(m_nm: str, m_dir: Path, cal: dict, is_ord3: bool, targets: list[tuple[str, int, str]]):
        if not targets:
            return
        print(f"  Menyekor {len(targets)} pasangan dengan {m_nm}...", flush=True)
        max_len = int(cal["max_length"])
        max_prem = int(cal["max_prem_toks"])
        temp = max(1e-3, float(cal["temperature"]))
        tok, mdl = (_LM5.load_nli_v5_3class_backbone(str(m_dir), grad_ckpt=False) if is_ord3 else _LM4.load_nli_v4_backbone(str(m_dir), grad_ckpt=False))
        mdl.eval()
        prems, hyps = [], []
        for c, uno, kal in targets:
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
        for (c, uno, kal), val in zip(targets, arr):
            key_s = f"{c}||{uno}||{kal}"
            out_lut.setdefault(key_s, {})[m_nm] = round(float(val), 6)
        del mdl
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()

    for m_nm, m_dir, cal, is_ord3 in base_specs:
        miss = [r for r in uniq_records if m_nm not in out_lut.get(f"{r[0]}||{r[1]}||{r[2]}", {})]
        _run_model(m_nm, m_dir, cal, is_ord3, miss)
    for m_nm, m_dir, cal, is_ord3 in v6_specs:
        miss = [r for r in uniq_records if m_nm not in out_lut.get(f"{r[0]}||{r[1]}||{r[2]}", {})]
        _run_model(m_nm, m_dir, cal, is_ord3, miss)

    all_ensembles = dict(cfg5["ensembles"])
    all_ensembles.update(cfg6["ensembles"])
    for c, uno, kal in uniq_records:
        key_s = f"{c}||{uno}||{kal}"
        row = out_lut[key_s]
        for enm, w_list in all_ensembles.items():
            agg = sum(float(w) * float(row[m]) for m, w in w_list)
            w_sum = sum(float(w) for _, w in w_list)
            row[enm] = round(agg / max(1e-9, w_sum), 6)

    sc_p6.write_text(json.dumps(out_lut, ensure_ascii=False), encoding="utf-8")
    return out_lut


def build_lembar_kunci_deterministic(
    df_t2: pd.DataFrame,
    grade_map: dict[tuple[str, str], dict],
    variants_rem15: dict,
) -> tuple[list[dict], list[dict]]:
    cand_new_by_ch: dict[str, dict[str, set[str]]] = {c: {} for c in REM15}
    all_t6_keys: set[tuple[str, str]] = set()
    for vnm in ("v8L_mbr12_v6", "cross18_mbr_v6"):
        for c in REM15:
            for x in variants_rem15[vnm][c]:
                all_t6_keys.add((c, x["kalimat"]))
                if x["lolos_v6"] and (c, x["kalimat"]) not in grade_map:
                    cand_new_by_ch[c].setdefault(x["kalimat"], set()).add(vnm)

    n_new = sum(len(v) for v in cand_new_by_ch.values())
    if n_new == 0:
        return [], []

    # 20 jangkar kalibrasi buta_t2 (7 Benar, 7 Sebagian salah, 6 Salah) terstratifikasi & tak bertumpukan
    rng_a = np.random.default_rng(20261206)
    sel_anc, used_v = [], {"Benar": set(), "Sebagian salah": set(), "Salah": set()}
    anc_cand = df_t2[~df_t2.apply(lambda r: (str(r["chapter"]), str(r["kalimat"])) in all_t6_keys, axis=1)].copy()
    for verd, need_n in [("Benar", 7), ("Sebagian salah", 7), ("Salah", 6)]:
        sub = anc_cand[(anc_cand["penilaian"] == verd) & (~anc_cand["id"].isin(sel_anc))].sample(
            frac=1.0, random_state=int(rng_a.integers(0, 10**6))
        )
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

    rng_sh = random.Random(20261206)
    lembar_rows, kunci_rows = [], []
    for c in REM15:
        pmap: dict[str, tuple[int, set[str]]] = {kal: (0, set(srcs)) for kal, srcs in cand_new_by_ch[c].items()}
        for kal, tag in anc_by_ch[c]:
            pmap[kal] = (1, {tag})
        items_ch = list(pmap.items())
        rng_sh.shuffle(items_ch)
        for idx, (kal, (is_anc, srcs)) in enumerate(items_ch, 1):
            cid = f"{c}-Q{idx:02d}"
            lembar_rows.append({"id": cid, "chapter": c, "kalimat": kal})
            kunci_rows.append({"id": cid, "chapter": c, "is_anchor": is_anc, "sumber": ";".join(sorted(srcs))})
    return lembar_rows, kunci_rows


def _compute_macro_rows(
    items: list[dict],
    cfg6: dict,
    mode_key: str,
    tau_key: str,
    gate_col: str = "v6_win",
    tau_floor_key: str = "tau_floor",
) -> list[dict]:
    pol = cfg6[mode_key]
    g_cfg = {
        "w_main": float(pol["w_main"]), "w_v1": float(pol["w_v1"]),
        "bonus_va": float(pol["bonus_va"]), "pen_no_va": float(pol["pen_no_va"]),
        "pos1_pen": float(pol["pos1_pen"]), "pos1_delta": float(pol["pos1_delta"]),
        "tau_gate": float(cfg6[tau_key]), "tau_floor": float(cfg6[tau_floor_key]),
        "tau_v1": float(pol["tau_v1"]), "require_verif_any": False, "top_k": int(pol["top_k"]),
        "gate_col": gate_col, "v1_col": "v1_unit", "rescue_top1": bool(pol["rescue_top1"]),
    }
    return _PV6.select_chapter_macro_gate(items, g_cfg)


def cmd_siapkan():
    t0 = time.time()
    cfg6 = json.loads((OUT_DIR / "config_terkunci_t6.json").read_text(encoding="utf-8"))
    assert not cfg6.get("replan_triggered", False)
    cfg5 = json.loads((T5_BASE / "config_terkunci_t5.json").read_text(encoding="utf-8"))
    cfg4 = json.loads((T4_BASE / "config_terkunci_t4.json").read_text(encoding="utf-8"))
    cfg3 = json.loads((T3_BASE / "config_terkunci_t3.json").read_text(encoding="utf-8"))

    v6_win = str(cfg6["winner"])
    v5_win = str(cfg5["winner"])
    v4_win = str(cfg4["winner"])
    mbr_ranker = str(cfg6["mbr_ranker"])
    print(f"Konfigurasi T6: winner={v6_win}, mbr_ranker={mbr_ranker}, tau_std={cfg6['tau_std']:.4f}, tau_mbr_high={cfg6['tau_mbr_high']:.4f}, tau_mbr_strict={cfg6['tau_mbr_strict']:.4f}", flush=True)

    df_dialog = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df_dialog["teks"] = df_dialog["teks"].astype(str).str.replace("\n", " ")
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_U4.KB_MODEL, "tokenizer.json"))
    tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")

    st = SentenceTransformer(ST_NAME, device=DEV, local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    pv6 = _PV6.PenyaringV6(tokoh["pembicara"].tolist(), enc)

    units_map: dict[str, list[str]] = {}
    unit_dfs_all: dict[tuple[str, int], pd.DataFrame] = {}
    ch_ctx_all: dict[str, dict] = {}
    for c in sorted(set(REM15) | set(VAL_CHS)):
        d_ch = df_dialog[df_dialog["chapter"] == c]
        ch_ctx_all[c] = pv6.prepare_chapter(d_ch)
        U = adegan.unit_chapter(d_ch, tok_seg)
        for ui, u_df in enumerate(U, 1):
            units_map[f"{c}::u{ui}"] = _IV6.format_unit_v6_lines(u_df, include_header=True)
            unit_dfs_all[(c, ui)] = u_df

    grade_map, df_t2_raw, df_oa, df_ctrl_raw = load_existing_grade_map()
    kand_t2 = json.loads((T2_BASE / "kandidat_t2_15ch.json").read_text(encoding="utf-8"))
    meta_t2 = json.loads((T2_BASE / "meta_t2_15ch.json").read_text(encoding="utf-8"))
    kand_oa = json.loads((OA_BASE / "kandidat_15ch.json").read_text(encoding="utf-8"))
    kand_t4 = json.loads((T4_BASE / "kandidat_t4_15ch.json").read_text(encoding="utf-8"))
    kand_t5 = json.loads((T5_BASE / "kandidat_t5_15ch.json").read_text(encoding="utf-8"))
    var_t5 = json.loads((T5_BASE / "variants_rem15_t5.json").read_text(encoding="utf-8"))

    R_at = pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")
    val_chs_units = [
        {"chapter": str(c), "unit": int(r.unit), "gold": _IV6.SPLIT(str(r.ringkasan_ko))}
        for c, g in R_at.groupby("chapter", sort=False)
        if c in set(VAL_CHS)
        for r in g.itertuples()
    ]
    val_beams = json.loads((T5_BASE / "val_chs_beams_t5.json").read_text(encoding="utf-8"))

    # Daftarkan seluruh pasangan unik untuk skoring v6
    uniq_records: list[tuple[str, int, str]] = []
    seen_recs: set[tuple[str, int, str]] = set()

    def _reg(c: str, uno: int, kal: str):
        k = (str(c), int(uno), str(kal))
        if k not in seen_recs:
            seen_recs.add(k)
            uniq_records.append(k)

    unit_pos_map = _EV3.map_t2_items_to_units_and_pos(kand_t2, meta_t2, REM15)
    for _, r in df_t2_raw.iterrows():
        c, kal = str(r["chapter"]), str(r["kalimat"])
        ref_i = unit_pos_map.get(("v6_atomik_v1rerank", c, kal)) or unit_pos_map.get(("v6_atomik_beam0", c, kal))
        _reg(c, int(ref_i["unit"]), kal)
    ctrl_u_map = _EV5.map_ctrl_to_units_and_pos(kand_oa, df_ctrl_raw, df_dialog, tok_seg)
    for _, r in df_ctrl_raw.iterrows():
        c, kal = str(r["chapter"]), str(r["kalimat"])
        _reg(c, ctrl_u_map[(c, kal)][1], kal)
    for ui, ur in enumerate(val_chs_units):
        for pk in ("v6_6b", "v8L_12b"):
            for bm in val_beams[pk][ui]:
                for s in bm:
                    _reg(ur["chapter"], ur["unit"], s)
    for ur in kand_t2 + kand_t4 + kand_t5:
        for bm in ur["beams"]:
            for s in bm:
                _reg(ur["chapter"], int(ur["unit"]), s)

    print(f"\n=== SKORING TERPADU MODEL v6 PADA {len(uniq_records)} PASANGAN UNIK ===", flush=True)
    sc_lut = score_all_records_t6(uniq_records, units_map, cfg6, cfg5, enc)

    # ================= PART A: Bake-off Verifier v6 pada rem15 (206 T2 + 102 Ctrl) =================
    df_t2, df_ctrl = _EV5.build_common_helpers_and_enriched(
        df_t2_raw, df_oa, df_ctrl_raw, kand_t2, meta_t2, kand_oa, {}, df_dialog, tok_seg, sc_lut, cfg4, cfg5
    )
    for col in ["v6_mdeb_2m7", "v6_orth_ens", "v6_hybrid_ens", "v6_super_ens"]:
        df_t2[col] = [sc_lut[f"{r['chapter']}||{int(r['unit'])}||{r['kalimat']}"][col] for _, r in df_t2.iterrows()]
        df_ctrl[col] = [sc_lut[f"{r['chapter']}||{int(r['unit'])}||{r['kalimat']}"][col] for _, r in df_ctrl.iterrows()]
    df_t2["v6_win"] = df_t2[v6_win]
    df_ctrl["v6_win"] = df_ctrl[v6_win]

    lo6_l, al6_l, va6_l = [], [], []
    for _, r in df_t2.iterrows():
        c, uno = str(r["chapter"]), int(r["unit"])
        lo6, al6, va6, _ = pv6.cek_satu_v6(str(r["kalimat"]), ch_ctx_all[c], u_df=unit_dfs_all[(c, uno)])
        lo6_l.append(bool(lo6))
        al6_l.append(al6)
        va6_l.append(bool(va6))
    df_t2["lolos_v6"] = lo6_l
    df_t2["alasan_v6"] = al6_l
    df_t2["verif_any_v6"] = va6_l
    df_t2.to_csv(OUT_DIR / "kalimat_dinilai_t6_verif_15ch.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

    ver_cols = ["v1_unit", "v3_rob_focused", "v4_bge_m3", "v5_super_ens", "v6_mdeb_2m7", "v6_orth_ens", "v6_hybrid_ens", "v6_super_ens"]
    auc_rows = []
    for sub_nm, sdf in [("t2_semua_206", df_t2), ("t2_lolos_v5", df_t2[df_t2["lolos_v5"]].copy()), ("t2_lolos_v6", df_t2[df_t2["lolos_v6"]].copy()), ("ctrl_v3_102", df_ctrl)]:
        y_ben = (sdf["penilaian"] == "Benar").astype(int).values
        y_ns = (sdf["skor"] >= 0.5).astype(int).values
        rng_sub = np.random.default_rng(20261206)
        bs_sub = rng_sub.integers(0, len(sdf), size=(5000, len(sdf)))
        for tgt_nm, y in [("Benar (vs Sebagian/Salah)", y_ben), ("Non-Salah (skor>=0.5 vs Salah)", y_ns)]:
            for vc in ver_cols:
                sc_v = sdf[vc].values
                a = float(_EV3.fast_auc(y, sc_v))
                aucs_b = [ab for idx in bs_sub if not np.isnan(ab := _EV3.fast_auc(y[idx], sc_v[idx]))]
                lo, hi = (float(np.percentile(aucs_b, 2.5)), float(np.percentile(aucs_b, 97.5))) if aucs_b else (np.nan, np.nan)
                ap = float(average_precision_score(y, sc_v))
                auc_rows.append({"subset": sub_nm, "n": len(sdf), "pos": int(y.sum()), "target": tgt_nm, "verifikator": vc, "roc_auc": round(a, 4), "ci_bawah": round(lo, 4), "ci_atas": round(hi, 4), "pr_auc": round(ap, 4)})
    df_auc = pd.DataFrame(auc_rows)
    df_auc.to_csv(OUT_DIR / "auc_v6_tahap6.csv", index=False, encoding="utf-8-sig")
    print("\n=== PART A: BAKE-OFF ROC-AUC v6 vs v5 vs v4 vs v3 (t2_lolos_v5) ===", flush=True)
    print(df_auc[df_auc["subset"] == "t2_lolos_v5"].to_string(index=False), flush=True)

    # Audit 18 FP v1 dengan v6 + PenyaringV6
    hc_fp = df_t2[df_t2["lolos_v5"] & df_t2["verif_any"] & (df_t2["v1_cl"] >= 0.97) & (df_t2["skor"] < 1.0)].copy()
    hc_fp["tolak_pv6"] = ~hc_fp["lolos_v6"]
    hc_fp["tolak_v6_std"] = (~hc_fp["lolos_v6"]) | (hc_fp["v6_win"] < float(cfg6["tau_std"]))
    hc_fp["tolak_v6_strict"] = (~hc_fp["lolos_v6"]) | (hc_fp["v6_win"] < float(cfg6["tau_strict"]))
    hc_fp[["id", "chapter", "penilaian", "jenis", "v1_cl", "v5_win", "v6_mdeb_2m7", "v6_orth_ens", "v6_win", "lolos_v6", "alasan_v6", "tolak_v6_std", "tolak_v6_strict", "kalimat", "catatan"]].round(4).to_csv(
        OUT_DIR / "audit_fp_v1_18_t6.csv", index=False, encoding="utf-8-sig"
    )
    print(f"=== AUDIT 18 FP v1 DENGAN v6 ({v6_win}): tolak std={int(hc_fp['tolak_v6_std'].sum())}/18 | strict={int(hc_fp['tolak_v6_strict'].sum())}/18 ===", flush=True)

    # Tabel Verifikator v6 di atas T5-v6 (rem15)
    t2_lut = df_t2.set_index(["chapter", "kalimat"]).to_dict("index")
    v6_items_by_ch = {
        c: [{**x, **t2_lut[(c, x["kalimat"])], "chapter": c, "pos": int(t2_lut[(c, x["kalimat"])]["pos_v1rerank"])} for x in meta_t2["variants"]["v6_atomik_v1rerank"][c]]
        for c in REM15
    }
    v_rows = []
    for gn, picked_map in [
        ("+ v5 + pos<=1 + no_ilhaeng + v5(tau_std) [no_fb]", {c: [x for x in v6_items_by_ch[c] if x["lolos_v5"] and x["pos"] <= 1 and not x["has_ilhaeng"] and x["v5_win"] >= float(cfg5["tau_std"])] for c in REM15}),
        ("+ v6 + pos<=1 + no_ilhaeng + v6(tau_std) [no_fb]", {c: [x for x in v6_items_by_ch[c] if x["lolos_v6"] and x["pos"] <= 1 and not x["has_ilhaeng"] and x["v6_win"] >= float(cfg6["tau_std"])] for c in REM15}),
        ("+ v6 Macro Balanced (Rescue)", {c: _compute_macro_rows(v6_items_by_ch[c], cfg6, "macro_policy_balanced", "tau_std") for c in REM15}),
        ("+ v6 Macro Strict (Rescue)", {c: _compute_macro_rows(v6_items_by_ch[c], cfg6, "macro_policy_strict", "tau_strict") for c in REM15}),
    ]:
        rows_c = [x for c in REM15 for x in picked_map[c]]
        df_c = pd.DataFrame(rows_c)
        n = len(df_c)
        ch_counts = df_c.groupby("chapter").size().reindex(REM15, fill_value=0) if n else pd.Series(0, index=REM15)
        ch_sc = df_c.groupby("chapter")["skor"].mean() if n else pd.Series(dtype=float)
        v_rows.append(
            {
                "saring": gn, "n": n, "kal_per_ch": round(n / 15.0, 2), "zero_ch": int((ch_counts == 0).sum()),
                "skor_fakta": round(float(df_c["skor"].mean()), 4), "skor_fakta_ch": round(float(ch_sc.mean()), 4),
                "skor_fakta_ch15_zero0": round(float(ch_sc.reindex(REM15, fill_value=0.0).mean()), 4),
                "benar_per_ch": round(float((df_c["penilaian"] == "Benar").sum() / 15.0), 4),
                "benar_pct": round(float((df_c["penilaian"] == "Benar").mean()), 4),
                "salah_pct": round(float(df_c["penilaian"].isin(["Salah", "Tak bermakna"]).mean()), 4),
                "tokoh_tertukar_pct": round(float((df_c["jenis"] == "Tokoh tertukar").mean()), 4),
            }
        )
    df_ver6 = pd.DataFrame(v_rows)
    df_ver6.to_csv(OUT_DIR / "hasil_t6_verif_15ch.csv", index=False, encoding="utf-8-sig")
    print("\n=== TABEL PART A: VERIFIKATOR v6 + MAKRO GATE DI ATAS T5-v6 (rem15) ===", flush=True)
    print(df_ver6.to_string(index=False), flush=True)

    # ================= PART B: Benchmark Generasi VAL_CHS (63 Unit) =================
    gen_specs = [
        ("T5-v6-Base", "beam0_6b", "v6_6b", "beam0", False),
        ("T5-v6-Base", "v6_rerank_6b", "v6_6b", "v6_rr", False),
        ("T5-v8-Large-DPO", "mbr_12b_v5", "v8L_12b", "mbr_v5", False),
        ("T5-v8-Large-DPO", "mbr_12b_split_v6", "v8L_12b", "mbr_v6", False),
        ("Cross-Gen 18b (v8L+v6)", "cross18_mbr_split_v6", "cross18", "mbr_v6", True),
    ]
    gen_rows = []
    for m_lbl, mode_lbl, b_key, sel_mode, _ in gen_specs:
        tot_s, v6_ok, comp_n, ilh_n, subj_m = 0, 0, 0, 0, 0
        sims_g, rou_g, v5s, v6s = [], [], [], []
        ch_items_val: dict[str, list[dict]] = {c: [] for c in VAL_CHS}
        for c in VAL_CHS:
            seen_u = set()
            for ui, u_rec in enumerate(val_chs_units):
                if u_rec["chapter"] != c:
                    continue
                uno, gold = u_rec["unit"], u_rec["gold"]
                u_df = unit_dfs_all[(c, uno)]
                bms = (val_beams["v8L_12b"][ui] + val_beams["v6_6b"][ui]) if b_key == "cross18" else val_beams[b_key][ui]
                if sel_mode == "beam0":
                    pick = [s for s in (bms[0] if bms else []) if _U4._norm_cmp(s) not in seen_u]
                elif sel_mode == "v6_rr":
                    best_sc, pick = -1e9, [s for s in (bms[0] if bms else []) if _U4._norm_cmp(s) not in seen_u]
                    for bi, bm in enumerate(bms):
                        sd = [s for s in bm if _U4._norm_cmp(s) not in seen_u]
                        if not sd or not all(pv6.cek_satu_v6(s, ch_ctx_all[c], u_df=u_df)[0] for s in sd):
                            continue
                        sc = min(sc_lut[f"{c}||{uno}||{s}"][v6_win] for s in sd) - 0.005 * bi
                        if sc > best_sc:
                            best_sc, pick = sc, sd
                elif sel_mode == "mbr_v5":
                    pick, _ = _EV5.select_12beam_mbr(bms, seen_u, c, uno, sc_lut, v5_win, pv6, ch_ctx_all[c], enc)
                else:
                    pick, _ = _PV6.select_cross_beam_mbr(bms, seen_u, c, uno, sc_lut, mbr_ranker, pv6, ch_ctx_all[c], enc, u_df=u_df, pool_split=12)

                eg = enc(gold)
                g_subjs = [_M3.parse_sent_sig(g)["subj"] for g in gold]
                for pi, s in enumerate(pick):
                    seen_u.add(_U4._norm_cmp(s))
                    tot_s += 1
                    lo6, _, va6, _ = pv6.cek_satu_v6(s, ch_ctx_all[c], u_df=u_df)
                    if lo6:
                        v6_ok += 1
                    if _EV3.is_compound_sent(s):
                        comp_n += 1
                    if "일행" in s:
                        ilh_n += 1
                    es = enc([s])[0]
                    ss = eg @ es
                    j = int(np.argmax(ss))
                    sims_g.append(float(ss[j]))
                    rou_g.append(_EV4.char_rouge_l_f1(s, gold[j]))
                    subj_hit = 1.0 if (g_subjs[j] and _M3.parse_sent_sig(s)["subj"] == g_subjs[j]) else 0.0
                    if subj_hit:
                        subj_m += 1
                    ds = sc_lut[f"{c}||{uno}||{s}"]
                    v5s.append(ds[v5_win])
                    v6s.append(ds[v6_win])
                    ch_items_val[c].append({"chapter": c, "unit": uno, "pos": pi, "kalimat": s, "lolos_v6": bool(lo6), "verif_any": bool(va6), "has_ilhaeng": "일행" in s, "v6_win": float(ds[v6_win]), "v1_unit": float(ds["v1_unit_m"]), "_sim": float(ss[j]), "_subj": subj_hit})

        # Evaluasi proxy makro Balanced
        bal_sim, bal_sub, bal_n, bal_ne = [], [], 0, 0
        for c in VAL_CHS:
            kept = _compute_macro_rows(ch_items_val[c], cfg6, "macro_policy_balanced", "tau_mbr_high")
            bal_n += len(kept)
            if kept:
                bal_ne += 1
                bal_sim.append(float(np.mean([x["_sim"] for x in kept])))
                bal_sub.append(float(np.mean([x["_subj"] for x in kept])))
            else:
                bal_sim.append(0.0)
                bal_sub.append(0.0)
        gen_rows.append(
            {
                "generator": m_lbl, "seleksi": mode_lbl, "n": tot_s, "kal_per_unit": round(tot_s / 63.0, 3),
                "lolos_v6_pct": round(v6_ok / max(1, tot_s), 4), "compound_pct": round(comp_n / max(1, tot_s), 4),
                "exact_subj_match_pct": round(subj_m / max(1, tot_s), 4), "sim_gold": round(float(np.mean(sims_g)), 4),
                "rouge_l_f1": round(float(np.mean(rou_g)), 4), "mean_v5_win": round(float(np.mean(v5s)), 4), "mean_v6_win": round(float(np.mean(v6s)), 4),
                "bal_n": bal_n, "bal_zero_ch": 12 - bal_ne, "bal_macro_sim": round(float(np.mean(bal_sim)), 4), "bal_macro_subj": round(float(np.mean(bal_sub)), 4),
            }
        )
    df_gen = pd.DataFrame(gen_rows)
    df_gen.to_csv(OUT_DIR / "benchmark_gen_val_chs_t6.csv", index=False, encoding="utf-8-sig")
    print("\n=== PART B: BENCHMARK GENERASI VAL_CHS (63 UNIT) ===", flush=True)
    print(df_gen.to_string(index=False), flush=True)

    # ================= PART C AWAL: Bangun Varian rem15 Tahap 6 =================
    t2_by_cu = {(str(ur["chapter"]), int(ur["unit"])): ur for ur in kand_t2}
    t5_by_ch = {c: [] for c in REM15}
    for ur in kand_t5:
        t5_by_ch[str(ur["chapter"])].append(ur)

    variants_rem15: dict[str, dict[str, list[dict]]] = {
        "v6_v1rr_v6": v6_items_by_ch,
        "v8L_mbr12_t5": {c: [] for c in REM15},
        "v8L_mbr12_v6": {c: [] for c in REM15},
        "cross18_mbr_v6": {c: [] for c in REM15},
    }

    for c in REM15:
        for x in var_t5["v8L_mbr12"][c]:
            uno = int(x["unit"])
            kal = str(x["kalimat"])
            lo6, _, va6, _ = pv6.cek_satu_v6(kal, ch_ctx_all[c], u_df=unit_dfs_all[(c, uno)])
            ds = sc_lut[f"{c}||{uno}||{kal}"]
            variants_rem15["v8L_mbr12_t5"][c].append({**x, "lolos_v6": bool(lo6), "verif_any": bool(va6), "v6_win": float(ds[v6_win]), "v6_orth_ens": float(ds["v6_orth_ens"]), "v5_win": float(ds[v5_win]), "v1_unit": float(ds["v1_unit_m"])})

        seen_v8, seen_cr = set(), set()
        for ur in t5_by_ch[c]:
            uno = int(ur["unit"])
            u_df = unit_dfs_all[(c, uno)]
            pick8, _ = _PV6.select_cross_beam_mbr(ur["beams"], seen_v8, c, uno, sc_lut, mbr_ranker, pv6, ch_ctx_all[c], enc, u_df=u_df, pool_split=12)
            for pi, s in enumerate(pick8):
                seen_v8.add(_U4._norm_cmp(s))
                lo6, _, va6, _ = pv6.cek_satu_v6(s, ch_ctx_all[c], u_df=u_df)
                ds = sc_lut[f"{c}||{uno}||{s}"]
                variants_rem15["v8L_mbr12_v6"][c].append(
                    {
                        "chapter": c, "unit": uno, "pos": pi, "kalimat": s, "has_ilhaeng": "일행" in s,
                        "lolos_v6": bool(lo6), "verif_any": bool(va6), "compound": _EV3.is_compound_sent(s),
                        "v6_win": float(ds[v6_win]), "v6_orth_ens": float(ds["v6_orth_ens"]), "v5_win": float(ds[v5_win]), "v1_unit": float(ds["v1_unit_m"]),
                    }
                )

            pool_18 = ur["beams"] + t2_by_cu[(c, uno)]["beams"]
            pick_c, bi_c = _PV6.select_cross_beam_mbr(pool_18, seen_cr, c, uno, sc_lut, mbr_ranker, pv6, ch_ctx_all[c], enc, u_df=u_df, pool_split=12)
            for pi, s in enumerate(pick_c):
                seen_cr.add(_U4._norm_cmp(s))
                lo6, _, va6, _ = pv6.cek_satu_v6(s, ch_ctx_all[c], u_df=u_df)
                ds = sc_lut[f"{c}||{uno}||{s}"]
                variants_rem15["cross18_mbr_v6"][c].append(
                    {
                        "chapter": c, "unit": uno, "pos": pi, "kalimat": s, "has_ilhaeng": "일행" in s,
                        "lolos_v6": bool(lo6), "verif_any": bool(va6), "compound": _EV3.is_compound_sent(s),
                        "from_gen": "v8L" if bi_c < 12 else "v6",
                        "v6_win": float(ds[v6_win]), "v6_orth_ens": float(ds["v6_orth_ens"]), "v5_win": float(ds[v5_win]), "v1_unit": float(ds["v1_unit_m"]),
                    }
                )

    (OUT_DIR / "variants_rem15_t6.json").write_text(json.dumps(variants_rem15, ensure_ascii=False), encoding="utf-8")

    # Cek kalimat baru yang belum ada di grade_map
    kunci_p = BUTA6 / "kunci.csv"
    if kunci_p.exists():
        kunci_p.unlink()
    lembar_rows, kunci_rows = build_lembar_kunci_deterministic(df_t2_raw, grade_map, variants_rem15)
    if lembar_rows:
        pd.DataFrame(lembar_rows).to_csv(BUTA6 / "lembar.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
        n_anc = sum(1 for r in kunci_rows if r["is_anchor"] == 1)
        print(f"\nTersimpan {BUTA6 / 'lembar.csv'} ({len(lembar_rows)} baris = {len(lembar_rows)-n_anc} kalimat baru + {n_anc} jangkar). kunci.csv BELUM ditulis (isolasi buta). Waktu {time.time()-t0:.1f}s.", flush=True)
    else:
        lem_p = BUTA6 / "lembar.csv"
        if lem_p.exists():
            lem_p.unlink()
        print(f"\nSemua kandidat Tahap 6 sudah berlabel (n_new=0). Langsung siap untuk --tahap finalisasi! Waktu {time.time()-t0:.1f}s.", flush=True)

    del st
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()


def cmd_finalisasi():
    cfg6 = json.loads((OUT_DIR / "config_terkunci_t6.json").read_text(encoding="utf-8"))
    cfg5 = json.loads((T5_BASE / "config_terkunci_t5.json").read_text(encoding="utf-8"))
    cfg4 = json.loads((T4_BASE / "config_terkunci_t4.json").read_text(encoding="utf-8"))
    cfg3 = json.loads((T3_BASE / "config_terkunci_t3.json").read_text(encoding="utf-8"))
    v4_win, v5_win, v6_win = str(cfg4["winner"]), str(cfg5["winner"]), str(cfg6["winner"])
    tau3_std = float(cfg3["tau_std"])
    tau4_floor, tau4_std = float(cfg4["tau_floor"]), float(cfg4["tau_std"])
    tau5_floor, tau5_std, tau5_high, tau5_strict = float(cfg5["tau_floor"]), float(cfg5["tau_std"]), float(cfg5["tau_high"]), float(cfg5["tau_strict"])

    grade_map, df_t2_raw, df_oa, df_ctrl_raw = load_existing_grade_map()
    variants_rem15 = json.loads((OUT_DIR / "variants_rem15_t6.json").read_text(encoding="utf-8"))

    lem_p = BUTA6 / "lembar.csv"
    if lem_p.exists():
        lem_disk = pd.read_csv(lem_p, dtype=str, encoding="utf-8-sig").fillna("")
        pen_disk = pd.read_csv(BUTA6 / "penilaian.csv", dtype=str, encoding="utf-8-sig").fillna("")
        assert len(lem_disk) == len(pen_disk), (len(lem_disk), len(pen_disk))
        assert set(lem_disk["id"]) == set(pen_disk["id"])
        assert pen_disk["penilaian"].isin(SKOR_MAP).all()

        lem_det, kun_det = build_lembar_kunci_deterministic(df_t2_raw, grade_map, variants_rem15)
        df_lem_det = pd.DataFrame(lem_det)
        assert len(df_lem_det) == len(lem_disk)
        assert (df_lem_det["id"].values == lem_disk["id"].values).all()
        assert (df_lem_det["kalimat"].values == lem_disk["kalimat"].values).all()

        df_kun = pd.DataFrame(kun_det)
        df_kun.to_csv(BUTA6 / "kunci.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
        df_all = lem_disk.merge(df_kun, on=["id", "chapter"], validate="one_to_one").merge(pen_disk, on="id", validate="one_to_one")
        df_all["skor"] = df_all["penilaian"].map(SKOR_MAP)
        df_all.to_csv(BUTA6 / "kalimat_dinilai_t6_15ch.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

        # Audit 20 jangkar kalibrasi buta_t6 vs buta_t2
        df_anc = df_all[df_all["is_anchor"].astype(str) == "1"].copy()
        assert len(df_anc) == 20
        t2_by_id = df_t2_raw.set_index("id").to_dict("index")
        anc_rows = []
        for _, r in df_anc.iterrows():
            aid = str(r["sumber"]).split("::", 1)[1]
            t2r = t2_by_id[aid]
            assert t2r["kalimat"] == r["kalimat"]
            anc_rows.append(
                {
                    "id_t6": r["id"], "id_t2": aid, "chapter": r["chapter"],
                    "penilaian_t2": t2r["penilaian"], "skor_t2": float(t2r["skor"]), "jenis_t2": t2r["jenis"],
                    "penilaian_t6": r["penilaian"], "skor_t6": float(r["skor"]), "jenis_t6": r["jenis"],
                    "delta_skor": float(r["skor"]) - float(t2r["skor"]), "sama_persis": int(r["penilaian"] == t2r["penilaian"]),
                    "kalimat": r["kalimat"], "catatan_t2": t2r["catatan"], "catatan_t6": r["catatan"],
                }
            )
        df_aud = pd.DataFrame(anc_rows)
        df_aud.to_csv(OUT_DIR / "audit_jangkar_t6.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
        kappa = float(cohen_kappa_score(df_aud["penilaian_t2"], df_aud["penilaian_t6"]))
        delta_anc = float(df_aud["skor_t6"].mean() - df_aud["skor_t2"].mean())
        exact_anc = float(df_aud["sama_persis"].mean())
        print(f"=== AUDIT 20 JANGKAR (buta_t6 vs buta_t2): mean_t2={df_aud['skor_t2'].mean():.4f} vs mean_t6={df_aud['skor_t6'].mean():.4f} (delta={delta_anc:+.4f}), exact={exact_anc:.1%}, kappa={kappa:.4f} ===", flush=True)
        if kappa < 0.50 or abs(delta_anc) > 0.15:
            print(f"RE-PLAN TRIGGERED ON ANCHOR AUDIT: kappa={kappa:.4f}, delta={delta_anc:+.4f}", flush=True)
            sys.exit(7)

        for _, r in df_all[df_all["is_anchor"].astype(str) == "0"].iterrows():
            grade_map[(str(r["chapter"]), str(r["kalimat"]))] = {"penilaian": str(r["penilaian"]), "skor": float(r["skor"]), "jenis": str(r["jenis"]), "catatan": str(r["catatan"])}

    # Muat df_t2_v6 & df_ctrl_v5 untuk baseline
    df_t2_v6 = pd.read_csv(OUT_DIR / "kalimat_dinilai_t6_verif_15ch.csv", dtype=str, encoding="utf-8-sig").fillna("")
    for col in ["skor", "v1_ch", "v1_cl", "v1_unit", "v1_comb", "v3_rob_focused", "v4_win", "v5_win", "v6_win"]:
        df_t2_v6[col] = df_t2_v6[col].astype(float)
    for col in ["lolos_v5", "lolos_v6", "verif_any", "verif_any_v6", "has_ilhaeng"]:
        df_t2_v6[col] = df_t2_v6[col].astype(str).str.lower().isin({"true", "1"})
    df_t2_v6["pos_v1rerank"] = df_t2_v6["pos_v1rerank"].astype(int)

    df_ctrl_v5 = pd.read_csv(T5_BASE / "ctrl_dinilai_t5_verif_15ch.csv", dtype=str, encoding="utf-8-sig").fillna("")
    for col in ["skor", "v1_ch", "v1_cl", "v1_unit", "v1_comb", "v2e_cl"]:
        df_ctrl_v5[col] = df_ctrl_v5[col].astype(float)
    for col in ["lolos_final", "verif_any"]:
        df_ctrl_v5[col] = df_ctrl_v5[col].astype(str).str.lower().isin({"true", "1"})

    meta_t2 = json.loads((T2_BASE / "meta_t2_15ch.json").read_text(encoding="utf-8"))
    meta_oa = json.loads((OA_BASE / "meta_15ch_opsi_a.json").read_text(encoding="utf-8"))
    var_t5 = json.loads((T5_BASE / "variants_rem15_t5.json").read_text(encoding="utf-8"))
    t2_lut = df_t2_v6.set_index(["chapter", "kalimat"]).to_dict("index")
    ctrl_lut = df_ctrl_v5.set_index(["chapter", "kalimat"]).to_dict("index")
    oa_lut = df_oa.set_index(["chapter", "kalimat"]).to_dict("index")

    def _select_t5_legacy(items: list[dict], gate_tag: str) -> list[dict]:
        valid = [x for x in items if x["lolos_v5"] and x["pos"] <= 1 and not x["has_ilhaeng"]]
        if gate_tag == "v4_std_floor":
            kept = [x for x in valid if x["v4_win"] >= tau4_std]
            if len(kept) < 2:
                fb = [x for x in valid if x["v4_win"] >= tau4_floor]
                ts = {x["kalimat"] for x in sorted(fb, key=lambda z: z["v4_win"], reverse=True)[:2]}
                kept = [x for x in valid if (x in kept) or (x["kalimat"] in ts)]
            return kept
        if gate_tag == "v5_std_nofb":
            return [x for x in valid if x["v5_win"] >= tau5_std]
        if gate_tag == "v5_high":
            return [x for x in valid if x["v5_win"] >= tau5_high]
        if gate_tag == "v5_strict":
            return [x for x in valid if x["v5_win"] >= tau5_strict]
        if gate_tag == "v5_and_v1":
            return [x for x in valid if x["v5_win"] >= tau5_std and x["v1_unit"] >= 0.95 and x["verif_any"]]
        raise ValueError(gate_tag)

    def _get_pipe_rows(lbl: str, c: str) -> list[dict]:
        if lbl == "Control v3 (+v1+fb2)":
            items = [{**x, **ctrl_lut.get((c, x["kalimat"]), oa_lut[(c, x["kalimat"])])} for x in meta_oa["variants"]["control_v3_rerank"][c]]
            valid = [x for x in items if x["lolos_final"]]
            kept = [x for x in valid if x["v1_ch"] >= 0.97]
            if len(kept) < 2 and len(valid) > len(kept):
                ts = {x["kalimat"] for x in sorted(valid, key=lambda z: z["v1_comb"], reverse=True)[:2]}
                kept = [x for x in valid if (x in kept) or (x["kalimat"] in ts)]
            return kept
        if lbl.startswith("T5-v6 + "):
            items = [{**x, **t2_lut[(c, x["kalimat"])], "pos": int(t2_lut[(c, x["kalimat"])]["pos_v1rerank"])} for x in meta_t2["variants"]["v6_atomik_v1rerank"][c]]
            valid5 = [x for x in items if x["lolos_v5"]]
            if lbl == "T5-v6 + v1 (Tahap 2)":
                kept = [x for x in valid5 if x["v1_ch"] >= 0.97]
                if len(kept) < 2 and len(valid5) > len(kept):
                    ts = {x["kalimat"] for x in sorted(valid5, key=lambda z: z["v1_comb"], reverse=True)[:2]}
                    kept = [x for x in valid5 if (x in kept) or (x["kalimat"] in ts)]
                return kept
            if lbl == "T5-v6 + v3 (Tahap 3 Fokus)":
                pool = [x for x in valid5 if x["pos"] <= 1 and not x["has_ilhaeng"]]
                kept = [x for x in pool if x["v3_rob_focused"] >= tau3_std]
                if len(kept) < 2 and len(pool) > len(kept):
                    ts = {x["kalimat"] for x in sorted(pool, key=lambda z: z["v3_rob_focused"], reverse=True)[:2]}
                    kept = [x for x in pool if (x in kept) or (x["kalimat"] in ts)]
                return kept
            if lbl == "T5-v6 + v4 [no_fb] (Tahap 4 verif)":
                return [x for x in valid5 if x["pos"] <= 1 and not x["has_ilhaeng"] and x["v4_win"] >= tau4_std]
            if lbl == "T5-v6 + v5(tau_std) [no_fb] (Tahap 5 verif)":
                return [x for x in valid5 if x["pos"] <= 1 and not x["has_ilhaeng"] and x["v5_win"] >= tau5_std]
            if lbl == "T5-v6 + PenyaringV6 + v6 Macro Gate":
                return _compute_macro_rows(variants_rem15["v6_v1rr_v6"][c], cfg6, "macro_policy_balanced", "tau_std")
        if lbl == "T5-v7L + v4 + floor (Tahap 4 penuh)":
            return _select_t5_legacy(var_t5["v7L_v4rerank"][c], "v4_std_floor")
        if lbl.startswith("T5-v8L-DPO MBR + v5"):
            if lbl == "T5-v8L-DPO MBR + v5 [no_fb] (Tahap 5)":
                return _select_t5_legacy(var_t5["v8L_mbr12"][c], "v5_std_nofb")
            if lbl == "T5-v8L-DPO MBR + v5 (tau_strict) (Tahap 5)":
                return _select_t5_legacy(var_t5["v8L_mbr12"][c], "v5_strict")
            if lbl == "T5-v8L-DPO MBR + v5_and_v1 (Tahap 5)":
                return _select_t5_legacy(var_t5["v8L_mbr12"][c], "v5_and_v1")
        if lbl == "T5-v8L-DPO MBR + PenyaringV6 + Split-v6 Macro (Balanced Top-K)":
            return _compute_macro_rows(variants_rem15["v8L_mbr12_v6"][c], cfg6, "macro_policy_balanced", "tau_mbr_high")
        if lbl == "T5-v8L-DPO MBR + PenyaringV6 + Split-v6 Macro (Strict Top-K)":
            return _compute_macro_rows(variants_rem15["v8L_mbr12_v6"][c], cfg6, "macro_policy_strict", "tau_mbr_strict")
        if lbl == "Cross-Gen 18b MBR (v8L+v6) + PenyaringV6 + Split-v6 Macro (Balanced Top-K)":
            return _compute_macro_rows(variants_rem15["cross18_mbr_v6"][c], cfg6, "macro_policy_balanced", "tau_mbr_high")
        if lbl == "Cross-Gen 18b MBR (v8L+v6) + PenyaringV6 + Split-v6 Macro (Strict Top-K)":
            return _compute_macro_rows(variants_rem15["cross18_mbr_v6"][c], cfg6, "macro_policy_strict", "tau_mbr_strict")
        if lbl == "Cross-Gen 18b MBR (v8L+v6) + PenyaringV6 + Orth-v6 Macro":
            return _compute_macro_rows(variants_rem15["cross18_mbr_v6"][c], cfg6, "macro_policy_balanced", "tau_orth_high", gate_col="v6_orth_ens", tau_floor_key="tau_orth_floor")
        raise ValueError(lbl)

    END_TO_END_LIST = [
        "Control v3 (+v1+fb2)",
        "T5-v6 + v1 (Tahap 2)",
        "T5-v6 + v3 (Tahap 3 Fokus)",
        "T5-v6 + v4 [no_fb] (Tahap 4 verif)",
        "T5-v6 + v5(tau_std) [no_fb] (Tahap 5 verif)",
        "T5-v7L + v4 + floor (Tahap 4 penuh)",
        "T5-v8L-DPO MBR + v5 [no_fb] (Tahap 5)",
        "T5-v8L-DPO MBR + v5 (tau_strict) (Tahap 5)",
        "T5-v8L-DPO MBR + v5_and_v1 (Tahap 5)",
        "T5-v6 + PenyaringV6 + v6 Macro Gate",
        "T5-v8L-DPO MBR + PenyaringV6 + Split-v6 Macro (Balanced Top-K)",
        "T5-v8L-DPO MBR + PenyaringV6 + Split-v6 Macro (Strict Top-K)",
        "Cross-Gen 18b MBR (v8L+v6) + PenyaringV6 + Split-v6 Macro (Balanced Top-K)",
        "Cross-Gen 18b MBR (v8L+v6) + PenyaringV6 + Split-v6 Macro (Strict Top-K)",
        "Cross-Gen 18b MBR (v8L+v6) + PenyaringV6 + Orth-v6 Macro",
    ]

    rng_moe = np.random.default_rng(20261206)
    BOOT_CH = rng_moe.integers(0, len(REM15), size=(5000, len(REM15)))

    def _boot_moe(df_c: pd.DataFrame) -> dict:
        by_sum, by_n, by_m = np.zeros(len(REM15)), np.zeros(len(REM15)), np.full(len(REM15), np.nan)
        by_m0 = np.zeros(len(REM15))
        for i, c in enumerate(REM15):
            sub = df_c[df_c["chapter"] == c] if not df_c.empty else df_c
            if len(sub) > 0:
                by_sum[i], by_n[i] = float(sub["skor"].sum()), float(len(sub))
                by_m[i] = by_sum[i] / by_n[i]
                by_m0[i] = by_m[i]
        kne = int((~np.isnan(by_m)).sum())
        moe_t = float(student_t.ppf(0.975, df=kne - 1)) * float(np.nanstd(by_m, ddof=1)) / np.sqrt(kne) if kne >= 2 else np.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            mi = np.where(by_n[BOOT_CH].sum(axis=1) > 0, by_sum[BOOT_CH].sum(axis=1) / by_n[BOOT_CH].sum(axis=1), np.nan)
            ma = np.nanmean(by_m[BOOT_CH], axis=1)
        ma0 = by_m0[BOOT_CH].mean(axis=1)
        mi_ok, ma_ok = mi[~np.isnan(mi)], ma[~np.isnan(ma)]
        return {
            "moe95_micro_boot": float((np.percentile(mi_ok, 97.5) - np.percentile(mi_ok, 2.5)) / 2.0),
            "moe95_macro_t": moe_t,
            "moe95_macro_boot": float((np.percentile(ma_ok, 97.5) - np.percentile(ma_ok, 2.5)) / 2.0),
            "moe95_macro_zero0_boot": float((np.percentile(ma0, 97.5) - np.percentile(ma0, 2.5)) / 2.0),
        }

    pipe_dfs, end_rows, per_ch_rows = {}, [], []
    for lbl in END_TO_END_LIST:
        rows_p = []
        for c in REM15:
            for x in _get_pipe_rows(lbl, c):
                gi = grade_map[(c, x["kalimat"])] if "penilaian" not in x else {"penilaian": x["penilaian"], "skor": float(x["skor"]), "jenis": x["jenis"], "catatan": x.get("catatan", "")}
                rows_p.append({"chapter": c, "kalimat": x["kalimat"], "penilaian": gi["penilaian"], "skor": gi["skor"], "jenis": gi["jenis"], "compound": _EV3.is_compound_sent(x["kalimat"])})
        df_c = pd.DataFrame(rows_p)
        pipe_dfs[lbl] = df_c
        n = len(df_c)
        ch_counts = df_c.groupby("chapter").size().reindex(REM15, fill_value=0) if n else pd.Series(0, index=REM15)
        zero_ch = int((ch_counts == 0).sum())
        ch_sc = df_c.groupby("chapter")["skor"].mean() if n else pd.Series(dtype=float)
        moe = _boot_moe(df_c)
        for c in REM15:
            sub_ch = df_c[df_c["chapter"] == c] if n else df_c
            per_ch_rows.append(
                {
                    "pipeline": lbl, "chapter": c, "n": len(sub_ch),
                    "skor_mean": round(float(sub_ch["skor"].mean()), 4) if len(sub_ch) else 0.0,
                    "benar_n": int((sub_ch["penilaian"] == "Benar").sum()) if len(sub_ch) else 0,
                    "salah_n": int(sub_ch["penilaian"].isin(["Salah", "Tak bermakna"]).sum()) if len(sub_ch) else 0,
                }
            )
        end_rows.append(
            {
                "pipeline": lbl, "n": n, "kal_per_ch": round(n / 15.0, 2), "zero_ch": zero_ch,
                "skor_fakta": round(float(df_c["skor"].mean()), 4) if n else 0.0,
                "skor_fakta_ch": round(float(ch_sc.mean()), 4) if n else 0.0,
                "skor_fakta_ch15_zero0": round(float(ch_sc.reindex(REM15, fill_value=0.0).mean()), 4), **moe,
                "benar_per_ch": round(float((df_c["penilaian"] == "Benar").sum() / 15.0), 4),
                "benar_pct": round(float((df_c["penilaian"] == "Benar").mean()), 4) if n else 0.0,
                "sebagian_pct": round(float((df_c["penilaian"] == "Sebagian salah").mean()), 4) if n else 0.0,
                "salah_pct": round(float(df_c["penilaian"].isin(["Salah", "Tak bermakna"]).mean()), 4) if n else 0.0,
                "tokoh_tertukar_pct": round(float((df_c["jenis"] == "Tokoh tertukar").mean()), 4) if n else 0.0,
                "compound_pct": round(float(df_c["compound"].mean()), 4) if n else 0.0,
            }
        )
    df_end = pd.DataFrame(end_rows)
    df_end.round(4).to_csv(OUT_DIR / "hasil_akhir_rem15_t6.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_ch_rows).to_csv(OUT_DIR / "per_chapter_macro_t6.csv", index=False, encoding="utf-8-sig")
    print("\n=== TABEL AKHIR END-TO-END TERKALIBRASI DI rem15 (TAHAP 6) ===", flush=True)
    sh = ["pipeline", "n", "kal_per_ch", "zero_ch", "skor_fakta", "skor_fakta_ch", "skor_fakta_ch15_zero0", "moe95_macro_t", "benar_per_ch", "benar_pct", "salah_pct", "tokoh_tertukar_pct"]
    print(df_end[sh].round(4).to_string(index=False), flush=True)

    # Uji statistik berpasangan akhir (memprioritaskan skor_fakta_ch15_zero0 & skor_fakta_ch)
    per_ch_vec = lambda sub, fn: np.array([fn(sub[sub["chapter"] == c]) if not sub.empty else np.nan for c in REM15], dtype=float)
    METRICS_STAT = [
        ("skor_fakta_ch15_zero0", lambda x: float(x["skor"].mean()) if len(x) else 0.0),
        ("skor_fakta_ch", lambda x: float(x["skor"].mean()) if len(x) else np.nan),
        ("benar_per_ch", lambda x: float((x["penilaian"] == "Benar").sum())),
        ("salah_pct", lambda x: float(x["penilaian"].isin(["Salah", "Tak bermakna"]).mean()) if len(x) else np.nan),
        ("tokoh_tertukar_pct", lambda x: float((x["jenis"] == "Tokoh tertukar").mean()) if len(x) else np.nan),
    ]
    T6_MAIN = [
        "T5-v6 + PenyaringV6 + v6 Macro Gate",
        "T5-v8L-DPO MBR + PenyaringV6 + Split-v6 Macro (Balanced Top-K)",
        "T5-v8L-DPO MBR + PenyaringV6 + Split-v6 Macro (Strict Top-K)",
        "Cross-Gen 18b MBR (v8L+v6) + PenyaringV6 + Split-v6 Macro (Balanced Top-K)",
        "Cross-Gen 18b MBR (v8L+v6) + PenyaringV6 + Split-v6 Macro (Strict Top-K)",
        "Cross-Gen 18b MBR (v8L+v6) + PenyaringV6 + Orth-v6 Macro",
    ]
    BASELINES_COMP = [
        ("t6_vs_ctrl", "Control v3 (+v1+fb2)"),
        ("t6_vs_t5_v6", "T5-v6 + v5(tau_std) [no_fb] (Tahap 5 verif)"),
        ("t6_vs_t5_v8std", "T5-v8L-DPO MBR + v5 [no_fb] (Tahap 5)"),
        ("t6_vs_t5_v8str", "T5-v8L-DPO MBR + v5 (tau_strict) (Tahap 5)"),
        ("t6_vs_t5_v8v1", "T5-v8L-DPO MBR + v5_and_v1 (Tahap 5)"),
    ]
    stat_rows = []
    rng_st = np.random.default_rng(20261206)
    for kel, pb in BASELINES_COMP:
        db = pipe_dfs[pb]
        for pa in T6_MAIN:
            da = pipe_dfs[pa]
            for nm, fn in METRICS_STAT:
                A, B = per_ch_vec(da, fn), per_ch_vec(db, fn)
                m = ~np.isnan(A) & ~np.isnan(B)
                d = (A - B)[m]
                if len(d) == 0:
                    continue
                bs = np.array([d[rng_st.integers(0, len(d), len(d))].mean() for _ in range(5000)])
                p = float(wilcoxon(A[m], B[m]).pvalue) if len(d) >= 5 and (d != 0).any() else 1.0
                stat_rows.append(
                    {
                        "kelompok": kel, "pipeline_a": pa, "pipeline_b": pb, "ukuran": nm,
                        "n_ch": int(m.sum()), "rata_a": float(A[m].mean()), "rata_b": float(B[m].mean()),
                        "selisih": float(d.mean()), "ci_bawah": float(np.percentile(bs, 2.5)), "ci_atas": float(np.percentile(bs, 97.5)),
                        "menang_a": int((d > 0).sum()), "kalah_a": int((d < 0).sum()), "seri": int((d == 0).sum()), "p_wilcoxon": p,
                    }
                )
    df_stat = pd.DataFrame(stat_rows)
    df_stat["p_holm"] = np.nan
    for _, idx in df_stat.groupby(["kelompok", "ukuran"]).groups.items():
        sub = df_stat.loc[idx].dropna(subset=["p_wilcoxon"]).sort_values("p_wilcoxon")
        mg, maks = len(sub), 0.0
        for r, i in enumerate(sub.index):
            maks = max(maks, min(1.0, (mg - r) * float(df_stat.loc[i, "p_wilcoxon"])))
            df_stat.loc[i, "p_holm"] = maks
    df_stat.round(4).to_csv(OUT_DIR / "uji_statistik_akhir_t6.csv", index=False, encoding="utf-8-sig")

    # Perbandingan ch173 lengkap
    rows_173 = []
    for pl in ["T5-v6 + v5(tau_std) [no_fb] (Tahap 5 verif)", "T5-v8L-DPO MBR + v5 (tau_strict) (Tahap 5)"] + T6_MAIN:
        for x in _get_pipe_rows(pl, "ch173"):
            gi = grade_map[("ch173", x["kalimat"])] if "penilaian" not in x else {"penilaian": x["penilaian"], "skor": float(x["skor"]), "jenis": x["jenis"], "catatan": x.get("catatan", "")}
            rows_173.append(
                {
                    "pipeline": pl, "unit": x.get("unit", -1), "pos": x.get("pos", 0),
                    "penilaian": gi["penilaian"], "skor": gi["skor"], "jenis": gi["jenis"],
                    "v6_win": round(float(x.get("v6_win", 0.0)), 4), "v5_win": round(float(x.get("v5_win", 0.0)), 4),
                    "v1_unit": round(float(x.get("v1_unit", 0.0)), 4),
                    "kalimat": x["kalimat"], "catatan": gi["catatan"],
                }
            )
    pd.DataFrame(rows_173).to_csv(OUT_DIR / "perbandingan_ch173_t6.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    print("SELESAI FINALISASI TAHAP 6!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tahap", choices=["siapkan", "finalisasi"], required=True)
    args = ap.parse_args()
    if args.tahap == "siapkan":
        cmd_siapkan()
    else:
        cmd_finalisasi()


if __name__ == "__main__":
    main()
