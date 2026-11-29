"""evaluasi_tahap5.py — Tahap 5 Langkah 4:
--tahap siapkan    : Part A (bake-off v5 di rem15) + Part B (VAL_CHS 63 unit: v6 vs v7L vs v8L-DPO + 12-beam MBR)
                     + Part C awal (12-beam rem15 T5-v8-Large-DPO & bangun HANYA buta_t5/lembar.csv tanpa kunci.csv)
--tahap finalisasi : Verifikasi 20 jangkar -> kunci.csv + kalimat_dinilai_t5_15ch.csv + audit_jangkar_t5.csv
                     + hasil_akhir_rem15_t5.csv + uji_statistik_akhir_t5.csv + perbandingan_ch173_t5.csv
"""
import argparse
import csv
import gc
import importlib.util
import json
import os
import random
import re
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


_T5D = _load_mod("_t5e_dpo", Path(__file__).resolve().parent / "latih_t5_v8_dpo.py")
_LM5 = _T5D._LM5
_SD5 = _T5D._SD5
_LM4 = _T5D._LM4
_SD4 = _T5D._SD4
_SD3 = _T5D._SD3
_FOC3 = _LM4._FOC3
_EV4 = _T5D._EV4
_EV3 = _T5D._EV3
_M3 = _T5D._M3
_IV6 = _T5D._IV6
_P5 = _T5D._P5
_U4 = _T5D._U4

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap5")
OUT_DIR.mkdir(parents=True, exist_ok=True)
BUTA5 = OUT_DIR / "buta_t5"
BUTA5.mkdir(parents=True, exist_ok=True)

T4_BASE = Path("evaluasi_manusia/opsi_c_tahap4")
T3_BASE = Path("evaluasi_manusia/opsi_c_tahap3")
T2_BASE = Path("evaluasi_manusia/opsi_c_tahap2")
OA_BASE = Path("evaluasi_manusia/uji_opsi_a_15ch")

MOD_V6 = Path("model/t5_opsi_c_v6_s0")
MOD_V7L = Path("model/t5_v7_large_s0")
MOD_V8L = Path("model/t5_v8_large_dpo")
ST_NAME = _SD5.ST_NAME
DEV = "cuda" if torch.cuda.is_available() else "cpu"
_RE_GLUED_SELF = re.compile(r"[가-힣]{2,4}(?:은|는|이|가)자신")

SKOR_MAP = {"Benar": 1.0, "Sebagian salah": 0.5, "Salah": 0.0, "Tak bermakna": 0.0}
REM15 = sorted(_SD5.REM15)
CADANGAN8 = set(_SD5.CADANGAN8)
VAL_CHS = sorted(_SD5.VAL_CHS)


def map_ctrl_to_units_and_pos(kand_oa: dict, df_ctrl: pd.DataFrame, df_dialog: pd.DataFrame, tok_seg) -> dict[tuple[str, str], tuple[list[str], int]]:
    strip_fn = lambda s: _U4._norm_cmp(_U4.bersihkan_kalimat_keluaran(s))
    out: dict[tuple[str, str], tuple[list[str], int]] = {}
    for c, grp in df_ctrl.groupby("chapter"):
        U_ch = adegan.unit_chapter(df_dialog[df_dialog["chapter"] == c], tok_seg)
        ulist = kand_oa[c]
        assert len(ulist) == len(U_ch), (c, len(ulist), len(U_ch))
        v6_units = [_IV6.format_unit_v6_lines(u_df, include_header=True) for u_df in U_ch]
        lut: dict[str, int] = {}
        for ui, urec in enumerate(ulist):
            for bk in ("beams_t5b", "beams_t5L"):
                for s in _SD3._iter_beam_sents(urec.get(bk, [])):
                    sc = _U4.bersihkan_kalimat_keluaran(s)
                    if not sc:
                        continue
                    lut.setdefault(strip_fn(sc), ui)
                    for sv in _U4.salvage_clauses(sc, _U4.TOKO_SET):
                        lut.setdefault(strip_fn(sv), ui)
        for _, r in grp.iterrows():
            kal = str(r["kalimat"])
            ui = lut.get(strip_fn(kal), 0)
            out[(c, kal)] = (v6_units[ui], ui + 1)
    return out


def select_12beam_mbr(
    beams: list[list[str]],
    seen_norm: set[str],
    ch: str,
    uno: int,
    sc_lut: dict[str, dict[str, float]],
    win_nm: str,
    pv5,
    ch_ctx,
    enc,
) -> tuple[list[str], int]:
    """Seleksi 12-beam MBR deterministik berbasis NLI v5 + konsensus semantik KR-SBERT."""
    dedup_beams: list[tuple[int, list[str]]] = []
    valid_texts: list[str] = []
    for bi, bm in enumerate(beams):
        sd = [s for s in bm if _U4._norm_cmp(s) not in seen_norm]
        dedup_beams.append((bi, sd))
        if sd:
            valid_texts.append(" ".join(sd))
    if not valid_texts:
        return [], 0

    all_raw_texts = [" ".join(bm) for bm in beams if bm]
    E_pool = enc(all_raw_texts)

    best_score = -1e9
    best_sd = dedup_beams[0][1]
    best_bi = 0
    for bi, sd in dedup_beams:
        if not sd:
            continue
        if not all(pv5.cek_satu_v5(s, ch_ctx)[0] for s in sd):
            continue
        key_fn = lambda s: f"{ch}||{uno}||{s}"
        nli_vals = [sc_lut[key_fn(s)][win_nm] for s in sd]
        s_nli = 0.70 * min(nli_vals) + 0.30 * float(np.mean(nli_vals))
        has_bad_style = any(_EV3.is_compound_sent(s) or ("일행" in s) or bool(_RE_GLUED_SELF.search(s)) for s in sd)
        if has_bad_style:
            s_nli -= 0.15
        e_i = enc([" ".join(sd)])[0]
        s_mbr = float((E_pool @ e_i).mean())
        tot_sc = 0.82 * s_nli + 0.18 * s_mbr - 0.003 * bi
        if tot_sc > best_score:
            best_score = tot_sc
            best_sd = sd
            best_bi = bi
    return best_sd, best_bi


def build_lembar_kunci_deterministic(df_t2: pd.DataFrame, variants_rem15: dict, cfg4: dict, cfg5: dict) -> tuple[list[dict], list[dict]]:
    tau4_floor = float(cfg4["tau_floor"])
    tau5_floor = float(cfg5["tau_floor"])
    t2_graded = {(str(r["chapter"]), str(r["kalimat"])) for _, r in df_t2.iterrows()}

    cand_v7 = {
        (c, x["kalimat"])
        for c in REM15
        for x in variants_rem15["v7L_v4rerank"][c]
        if x["lolos_v5"] and x["pos"] <= 1 and (not x["has_ilhaeng"]) and x["v4_win"] >= tau4_floor
    }
    cand_v8 = {
        (c, x["kalimat"])
        for vnm in ("v8L_beam0", "v8L_mbr12")
        for c in REM15
        for x in variants_rem15[vnm][c]
        if x["lolos_v5"] and x["pos"] <= 1 and (not x["has_ilhaeng"]) and x["v5_win"] >= tau5_floor
    }
    all_new_keys = cand_v7 | cand_v8

    # 20 jangkar kalibrasi buta_t2 (7 Benar, 7 Sebagian salah, 6 Salah, tersebar di chapter, tak bertumpukan)
    rng_a = np.random.default_rng(20261201)
    sel_anc, used_v = [], {"Benar": set(), "Sebagian salah": set(), "Salah": set()}
    anc_cand = df_t2[~df_t2.apply(lambda r: (str(r["chapter"]), str(r["kalimat"])) in all_new_keys, axis=1)].copy()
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

    rng_sh = random.Random(20261201)
    lembar_rows, kunci_rows = [], []
    for c in REM15:
        pmap: dict[str, tuple[int, set[str]]] = {}
        for x in variants_rem15["v7L_v4rerank"][c]:
            if x["lolos_v5"] and x["pos"] <= 1 and (not x["has_ilhaeng"]) and x["v4_win"] >= tau4_floor and (c, x["kalimat"]) not in t2_graded:
                pmap.setdefault(x["kalimat"], (0, set()))[1].add("v7L_v4rerank")
        for vnm in ("v8L_beam0", "v8L_mbr12"):
            for x in variants_rem15[vnm][c]:
                if x["lolos_v5"] and x["pos"] <= 1 and (not x["has_ilhaeng"]) and x["v5_win"] >= tau5_floor and (c, x["kalimat"]) not in t2_graded:
                    pmap.setdefault(x["kalimat"], (0, set()))[1].add(vnm)
        for kal, tag in anc_by_ch[c]:
            pmap[kal] = (1, {tag})

        items_ch = list(pmap.items())
        rng_sh.shuffle(items_ch)
        for idx, (kal, (is_anc, srcs)) in enumerate(items_ch, 1):
            cid = f"{c}-Q{idx:02d}"
            lembar_rows.append({"id": cid, "chapter": c, "kalimat": kal})
            kunci_rows.append({"id": cid, "chapter": c, "is_anchor": is_anc, "sumber": ";".join(sorted(srcs))})
    return lembar_rows, kunci_rows


def load_t2_and_ctrl(cfg_paths_unused=None):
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

    df_ctrl = df_oa[df_oa["in_control"] == 1].copy().reset_index(drop=True)
    return df_t2, df_oa, df_ctrl


def score_all_records_t5(
    uniq_records: list[tuple[str, int, str]],  # (chapter, unit, kalimat)
    units_map: dict[str, list[str]],
    cfg5: dict,
    cfg4: dict,
    enc,
) -> dict[str, dict[str, float]]:
    """Skor seluruh (chapter, unit, kalimat) dengan 5 model NLI + v1_unit serta seluruh ensemble."""
    model_specs = [
        ("v5_mdeb_2m7", Path("model/manhwa_nli_v5_mdeb_2m7"), cfg5["models"]["v5_mdeb_2m7"], True),
        ("v5_bge_m3", Path("model/manhwa_nli_v5_bge_m3"), cfg5["models"]["v5_bge_m3"], True),
        ("v4_mdeb_2m7", Path("model/manhwa_nli_v4_mdeb_2m7"), cfg5["models"]["v4_mdeb_2m7"], False),
        ("v4_bge_m3", Path("model/manhwa_nli_v4_bge_m3"), cfg5["models"]["v4_bge_m3"], False),
        ("v3_rob_focused", Path("model/manhwa_nli_v3_rob_focused"), cfg5["models"]["v3_rob_focused"], False),
        ("v1_unit_m", Path("model/manhwa_nli_s0"), {"max_length": 320, "max_prem_toks": 260, "temperature": 1.0}, False),
    ]
    emb_cache: dict[str, np.ndarray] = {}
    raw_scores: dict[str, np.ndarray] = {}

    for m_nm, m_dir, cal, is_v5 in model_specs:
        max_len = int(cal["max_length"])
        max_prem = int(cal["max_prem_toks"])
        temp = max(1e-3, float(cal["temperature"]))
        tok, mdl = (_LM5.load_nli_v5_3class_backbone(str(m_dir), grad_ckpt=False) if is_v5 else _LM4.load_nli_v4_backbone(str(m_dir), grad_ckpt=False))
        mdl.eval()

        prems, hyps = [], []
        for c, uno, kal in uniq_records:
            if is_v5:
                pr = _SD5.build_cross_unit_v6_premise(units_map, c, int(uno), kal, enc, tok, max_prem_toks=max_prem, emb_cache=emb_cache)
            else:
                uk = f"{c}::u{int(uno)}"
                ul = units_map[uk]
                if uk not in emb_cache:
                    emb_cache[uk] = enc(ul)
                pr = _SD3.build_v6_premise(ul, kal, enc, tok, max_prem, line_embs=emb_cache[uk])
            prems.append(pr)
            hyps.append(kal)

        if is_v5:
            lg = _LM5.predict_v5_logits_raw(mdl, tok, prems, hyps, bs=16, max_length=max_len, use_bf16=False)
            raw_scores[m_nm] = _LM5.v5_logits_to_score(lg, temp=temp, alpha=float(cal.get("alpha", 0.0)))
        else:
            lg = _FOC3.predict_logits_raw(mdl, tok, prems, hyps, bs=16, max_length=max_len, use_bf16=False)
            raw_scores[m_nm] = torch.softmax(lg / temp, dim=-1)[:, 1].numpy().astype(float)

        del mdl
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()

    for enm, w_list in cfg5["ensembles"].items():
        agg = sum(float(w) * raw_scores[m] for m, w in w_list)
        w_sum = sum(float(w) for _, w in w_list)
        raw_scores[enm] = agg / max(1e-9, w_sum)

    out_lut: dict[str, dict[str, float]] = {}
    all_keys = list(raw_scores.keys())
    for idx, (c, uno, kal) in enumerate(uniq_records):
        out_lut[f"{c}||{uno}||{kal}"] = {k: round(float(raw_scores[k][idx]), 6) for k in all_keys}
    return out_lut


def build_common_helpers_and_enriched(
    df_t2: pd.DataFrame,
    df_oa: pd.DataFrame,
    df_ctrl: pd.DataFrame,
    kand_t2: list[dict],
    meta_t2: dict,
    kand_oa: dict,
    meta_oa: dict,
    df_dialog: pd.DataFrame,
    tok_seg,
    sc_lut: dict[str, dict[str, float]],
    cfg4: dict,
    cfg5: dict,
):
    ctrl_u_map = map_ctrl_to_units_and_pos(kand_oa, df_ctrl, df_dialog, tok_seg)
    df_ctrl = df_ctrl.copy()
    df_ctrl["unit"] = [ctrl_u_map[(str(r["chapter"]), str(r["kalimat"]))][1] for _, r in df_ctrl.iterrows()]

    unit_pos_map = _EV3.map_t2_items_to_units_and_pos(kand_t2, meta_t2, REM15)
    t2_units, t2_pos_b0, t2_pos_vr = [], [], []
    for _, r in df_t2.iterrows():
        c, kal = str(r["chapter"]), str(r["kalimat"])
        ref_info = unit_pos_map.get(("v6_atomik_v1rerank", c, kal)) or unit_pos_map.get(("v6_atomik_beam0", c, kal))
        info_b0 = unit_pos_map.get(("v6_atomik_beam0", c, kal))
        info_vr = unit_pos_map.get(("v6_atomik_v1rerank", c, kal))
        t2_units.append(int(ref_info["unit"]))
        t2_pos_b0.append(int(info_b0["pos"]) if info_b0 else -1)
        t2_pos_vr.append(int(info_vr["pos"]) if info_vr else -1)
    df_t2 = df_t2.copy()
    df_t2["unit"] = t2_units
    df_t2["pos_beam0"] = t2_pos_b0
    df_t2["pos_v1rerank"] = t2_pos_vr
    df_t2["has_ilhaeng"] = df_t2["kalimat"].str.contains("일행", regex=False)

    v5_win = str(cfg5["winner"])
    v4_win = str(cfg4["winner"])
    score_cols = ["v5_mdeb_2m7", "v5_bge_m3", "v4_mdeb_2m7", "v4_bge_m3", "v3_rob_focused", "v1_unit_m", "v4_ens_3", "v5_ens_2", "v5_ens_4", "v5_super_ens"]
    for sc_c in score_cols:
        df_t2[sc_c] = [sc_lut[f"{r['chapter']}||{int(r['unit'])}||{r['kalimat']}"][sc_c] for _, r in df_t2.iterrows()]
        df_ctrl[sc_c] = [sc_lut[f"{r['chapter']}||{int(r['unit'])}||{r['kalimat']}"][sc_c] for _, r in df_ctrl.iterrows()]
    df_t2["v5_win"] = df_t2[v5_win]
    df_t2["v4_win"] = df_t2[v4_win]
    df_ctrl["v5_win"] = df_ctrl[v5_win]
    df_ctrl["v4_win"] = df_ctrl[v4_win]

    return df_t2, df_ctrl


def cmd_siapkan():
    t0 = time.time()
    cfg5 = json.loads((OUT_DIR / "config_terkunci_t5.json").read_text(encoding="utf-8"))
    assert not cfg5.get("replan_triggered", False)
    cfg4 = json.loads((T4_BASE / "config_terkunci_t4.json").read_text(encoding="utf-8"))
    cfg3 = json.loads((T3_BASE / "config_terkunci_t3.json").read_text(encoding="utf-8"))

    v5_win = str(cfg5["winner"])
    v4_win = str(cfg4["winner"])
    tau5_floor = float(cfg5["tau_floor"])
    tau5_std = float(cfg5["tau_std"])
    tau5_high = float(cfg5["tau_high"])
    tau5_strict = float(cfg5["tau_strict"])
    tau4_floor = float(cfg4["tau_floor"])
    tau4_std = float(cfg4["tau_std"])
    tau3_std = float(cfg3["tau_std"])
    print(f"Konfigurasi T5: winner={v5_win} | floor={tau5_floor:.4f}, std={tau5_std:.4f}, high={tau5_high:.4f}, strict={tau5_strict:.4f}", flush=True)

    df_dialog = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df_dialog["teks"] = df_dialog["teks"].astype(str).str.replace("\n", " ")
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_U4.KB_MODEL, "tokenizer.json"))
    tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")

    units_map: dict[str, list[str]] = {}
    for c in sorted(set(REM15) | set(VAL_CHS)):
        U = adegan.unit_chapter(df_dialog[df_dialog["chapter"] == c], tok_seg)
        for ui, u_df in enumerate(U, 1):
            units_map[f"{c}::u{ui}"] = _IV6.format_unit_v6_lines(u_df, include_header=True)

    df_t2_raw, df_oa, df_ctrl_raw = load_t2_and_ctrl()
    kand_t2 = json.loads((T2_BASE / "kandidat_t2_15ch.json").read_text(encoding="utf-8"))
    meta_t2 = json.loads((T2_BASE / "meta_t2_15ch.json").read_text(encoding="utf-8"))
    kand_oa = json.loads((OA_BASE / "kandidat_15ch.json").read_text(encoding="utf-8"))
    meta_oa = json.loads((OA_BASE / "meta_15ch_opsi_a.json").read_text(encoding="utf-8"))
    kand_t4 = json.loads((T4_BASE / "kandidat_t4_15ch.json").read_text(encoding="utf-8"))

    # Part B: Generasi 6-beam & 12-beam VAL_CHS (63 unit)
    R_at = pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")
    val_chs_units = []
    for c, g in R_at.groupby("chapter", sort=False):
        if c not in set(VAL_CHS):
            continue
        for r in g.itertuples():
            uno = int(r.unit)
            ul = units_map[f"{c}::u{uno}"]
            val_chs_units.append({"chapter": c, "unit": uno, "x_v6": "\n".join(ul), "u_lines": ul, "gold": _IV6.SPLIT(str(r.ringkasan_ko))})
    assert len(val_chs_units) == 63

    val_b_p = OUT_DIR / "val_chs_beams_t5.json"
    if val_b_p.exists():
        vb_cache = json.loads(val_b_p.read_text(encoding="utf-8"))
        val_v6_6, val_v7_6, val_v8_6, val_v8_12 = vb_cache["v6_6b"], vb_cache["v7L_6b"], vb_cache["v8L_6b"], vb_cache["v8L_12b"]
        print(f"Memuat cache {val_b_p}...", flush=True)
    else:
        val_x = [u["x_v6"] for u in val_chs_units]
        val_v6_6 = _SD5.generate_beams_batched(MOD_V6, val_x, num_beams=6, num_ret=6, max_length=128, init_bs=16)
        val_v7_6 = _SD5.generate_beams_batched(MOD_V7L, val_x, num_beams=6, num_ret=6, max_length=128, init_bs=8)
        val_v8_6 = _SD5.generate_beams_batched(MOD_V8L, val_x, num_beams=6, num_ret=6, max_length=128, init_bs=8)
        val_v8_12 = _SD5.generate_beams_batched(MOD_V8L, val_x, num_beams=12, num_ret=12, max_length=128, init_bs=4)
        val_b_p.write_text(
            json.dumps({"v6_6b": val_v6_6, "v7L_6b": val_v7_6, "v8L_6b": val_v8_6, "v8L_12b": val_v8_12}, ensure_ascii=False),
            encoding="utf-8",
        )

    # Part C: Generasi 12-beam T5-v8-Large-DPO pada rem15 (84 unit)
    kand5_p = OUT_DIR / "kandidat_t5_15ch.json"
    if kand5_p.exists():
        kand_t5 = json.loads(kand5_p.read_text(encoding="utf-8"))
        print(f"Memuat cache {kand5_p} ({len(kand_t5)} unit)...", flush=True)
    else:
        kand_t5 = []
        for ur in kand_t4:
            c, uno = str(ur["chapter"]), int(ur["unit"])
            ul = units_map[f"{c}::u{uno}"]
            kand_t5.append({"chapter": c, "unit": uno, "u_lines": ul, "x_v6": "\n".join(ul)})
        bms12 = _SD5.generate_beams_batched(MOD_V8L, [r["x_v6"] for r in kand_t5], num_beams=12, num_ret=12, max_length=128, init_bs=4)
        for r, bm in zip(kand_t5, bms12):
            r["beams"] = bm
        kand5_p.write_text(json.dumps(kand_t5, ensure_ascii=False), encoding="utf-8")

    # Daftarkan seluruh pasangan unik (c, uno, kal) untuk 1x skoring semua model NLI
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
    ctrl_u_map = map_ctrl_to_units_and_pos(kand_oa, df_ctrl_raw, df_dialog, tok_seg)
    for _, r in df_ctrl_raw.iterrows():
        c, kal = str(r["chapter"]), str(r["kalimat"])
        _reg(c, ctrl_u_map[(c, kal)][1], kal)
    for ui, ur in enumerate(val_chs_units):
        c, uno = ur["chapter"], ur["unit"]
        for bm in val_v6_6[ui] + val_v7_6[ui] + val_v8_6[ui] + val_v8_12[ui]:
            for s in bm:
                _reg(c, uno, s)
    for ur in kand_t4:
        for bm in ur["beams"]:
            for s in bm:
                _reg(ur["chapter"], int(ur["unit"]), s)
    for ur in kand_t5:
        for bm in ur["beams"]:
            for s in bm:
                _reg(ur["chapter"], int(ur["unit"]), s)

    print(f"\n=== SKORING TERPADU 6 MODEL NLI + ENSEMBLE PADA {len(uniq_records)} PASANGAN UNIK ===", flush=True)
    st = SentenceTransformer(ST_NAME, device=DEV, local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    pv5 = _P5.PenyaringV5(tokoh["pembicara"].tolist(), enc)

    sc_cache_p = OUT_DIR / "scores_cache_t5.json"
    if sc_cache_p.exists():
        sc_lut = json.loads(sc_cache_p.read_text(encoding="utf-8"))
        miss = [r for r in uniq_records if f"{r[0]}||{r[1]}||{r[2]}" not in sc_lut]
        if miss:
            sc_lut.update(score_all_records_t5(miss, units_map, cfg5, cfg4, enc))
            sc_cache_p.write_text(json.dumps(sc_lut, ensure_ascii=False), encoding="utf-8")
        print(f"Memuat {sc_cache_p} ({len(sc_lut)} entri).", flush=True)
    else:
        sc_lut = score_all_records_t5(uniq_records, units_map, cfg5, cfg4, enc)
        sc_cache_p.write_text(json.dumps(sc_lut, ensure_ascii=False), encoding="utf-8")

    # ================= PART A: Bake-off Verifier v5 pada rem15 (206 T2 + 102 Ctrl) =================
    df_t2, df_ctrl = build_common_helpers_and_enriched(
        df_t2_raw, df_oa, df_ctrl_raw, kand_t2, meta_t2, kand_oa, meta_oa, df_dialog, tok_seg, sc_lut, cfg4, cfg5
    )
    df_t2.to_csv(OUT_DIR / "kalimat_dinilai_t5_verif_15ch.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    df_ctrl.to_csv(OUT_DIR / "ctrl_dinilai_t5_verif_15ch.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

    ver_cols = ["v1_unit", "v1_comb", "v3_rob_focused", "v4_mdeb_2m7", "v4_bge_m3", "v4_ens_3", "v5_mdeb_2m7", "v5_bge_m3", "v5_ens_2", "v5_ens_4", "v5_super_ens"]
    auc_rows = []
    subsets = [
        ("t2_semua_206", df_t2),
        ("t2_lolos_v5", df_t2[df_t2["lolos_v5"]].copy()),
        ("ctrl_v3_102", df_ctrl),
    ]
    for sub_nm, sdf in subsets:
        y_ben = (sdf["penilaian"] == "Benar").astype(int).values
        y_ns = (sdf["skor"] >= 0.5).astype(int).values
        rng_sub = np.random.default_rng(20261201)
        bs_sub = rng_sub.integers(0, len(sdf), size=(5000, len(sdf)))
        for tgt_nm, y in [("Benar (vs Sebagian/Salah)", y_ben), ("Non-Salah (skor>=0.5 vs Salah)", y_ns)]:
            for vc in ver_cols:
                sc_v = sdf[vc].values
                a = float(_EV3.fast_auc(y, sc_v))
                aucs_b = [ab for idx in bs_sub if not np.isnan(ab := _EV3.fast_auc(y[idx], sc_v[idx]))]
                lo, hi = (float(np.percentile(aucs_b, 2.5)), float(np.percentile(aucs_b, 97.5))) if aucs_b else (np.nan, np.nan)
                ap = float(average_precision_score(y, sc_v))
                auc_rows.append(
                    {
                        "subset": sub_nm, "n": len(sdf), "pos": int(y.sum()), "target": tgt_nm, "verifikator": vc,
                        "roc_auc": round(a, 4), "ci_bawah": round(lo, 4), "ci_atas": round(hi, 4), "pr_auc": round(ap, 4),
                    }
                )
    df_auc = pd.DataFrame(auc_rows)
    df_auc.to_csv(OUT_DIR / "auc_v5_tahap5.csv", index=False, encoding="utf-8-sig")
    print("\n=== PART A: BAKE-OFF ROC-AUC v5 vs v4 vs v3 vs v1 (t2_lolos_v5) ===", flush=True)
    print(df_auc[df_auc["subset"] == "t2_lolos_v5"].to_string(index=False), flush=True)

    # Uji beda bootstrap AUC (t2_lolos_v5)
    sdf = df_t2[df_t2["lolos_v5"]].copy()
    bs_rng = np.random.default_rng(20261201)
    bs_idx = bs_rng.integers(0, len(sdf), size=(5000, len(sdf)))
    for tname, y in [("Benar", (sdf["penilaian"] == "Benar").astype(int).values), ("Non-Salah", (sdf["skor"] >= 0.5).astype(int).values)]:
        for va, vb in [(v5_win, "v1_unit"), (v5_win, "v3_rob_focused"), (v5_win, "v4_bge_m3"), (v5_win, "v4_ens_3")]:
            sa, sb = sdf[va].values, sdf[vb].values
            obs = _EV3.fast_auc(y, sa) - _EV3.fast_auc(y, sb)
            diffs = np.array([_EV3.fast_auc(y[idx], sa[idx]) - _EV3.fast_auc(y[idx], sb[idx]) for idx in bs_idx])
            diffs = diffs[~np.isnan(diffs)]
            p_two = 2.0 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean()))
            print(f"  [boot AUC {tname:9s}] {va} vs {vb}: diff={obs:+.4f}, 95% CI [{np.percentile(diffs,2.5):+.4f}, {np.percentile(diffs,97.5):+.4f}], p_boot={p_two:.4f}")

    # Gerbang verifikator murni pada kandidat Tahap 2 (T5-v6)
    t2_lut = df_t2.set_index(["chapter", "kalimat"]).to_dict("index")
    ctrl_lut = df_ctrl.set_index(["chapter", "kalimat"]).to_dict("index")
    oa_lut = df_oa.set_index(["chapter", "kalimat"]).to_dict("index")

    def enriched(vname: str, c: str) -> list[dict]:
        if vname == "control_v3_rerank":
            return [{**x, **ctrl_lut.get((c, x["kalimat"]), oa_lut[(c, x["kalimat"])]), "chapter": c, "pos": 0, "has_ilhaeng": "일행" in x["kalimat"]} for x in meta_oa["variants"][vname][c]]
        pk = "pos_beam0" if vname == "v6_atomik_beam0" else "pos_v1rerank"
        return [{**x, **t2_lut[(c, x["kalimat"])], "chapter": c, "pos": int(t2_lut[(c, x["kalimat"])][pk])} for x in meta_t2["variants"][vname][c]]

    def sel_verif_gate(vname: str, gname: str, items: list[dict]) -> list[dict]:
        if vname == "control_v3_rerank":
            valid = [x for x in items if x["lolos_final"]]
            if gname == "+ v1(0.97)+fb2":
                kept = [x for x in valid if x["v1_ch"] >= 0.97]
                if len(kept) < 2 and len(valid) > len(kept):
                    ts = {x["kalimat"] for x in sorted(valid, key=lambda z: z["v1_comb"], reverse=True)[:2]}
                    kept = [x for x in valid if (x in kept) or (x["kalimat"] in ts)]
                return kept
            if gname == "+ rag_strict":
                return [x for x in valid if x["verif_any"] and x["v1_cl"] >= 0.97 and x["v2e_cl"] >= 0.80]
        valid = [x for x in items if x["lolos_v5"]]
        if gname == "+ v5+v1(0.97)+fb2":
            kept = [x for x in valid if x["v1_ch"] >= 0.97]
            if len(kept) < 2 and len(valid) > len(kept):
                ts = {x["kalimat"] for x in sorted(valid, key=lambda z: z["v1_comb"], reverse=True)[:2]}
                kept = [x for x in valid if (x in kept) or (x["kalimat"] in ts)]
            return kept
        if gname == "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2":
            pool = [x for x in valid if x["pos"] <= 1 and not x["has_ilhaeng"]]
            kept = [x for x in pool if x["v3_rob_focused"] >= tau3_std]
            if len(kept) < 2 and len(pool) > len(kept):
                ts = {x["kalimat"] for x in sorted(pool, key=lambda z: z["v3_rob_focused"], reverse=True)[:2]}
                kept = [x for x in pool if (x in kept) or (x["kalimat"] in ts)]
            return kept
        if gname == "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std) [no_fb]":
            return [x for x in valid if x["pos"] <= 1 and not x["has_ilhaeng"] and x["v4_win"] >= tau4_std]
        if gname == "+ v5 + pos<=1 + no_ilhaeng + v5(tau_std) [no_fb]":
            return [x for x in valid if x["pos"] <= 1 and not x["has_ilhaeng"] and x["v5_win"] >= tau5_std]
        if gname == "+ v5 + pos<=1 + no_ilhaeng + v5(tau_std)+floor":
            pool = [x for x in valid if x["pos"] <= 1 and not x["has_ilhaeng"]]
            kept = [x for x in pool if x["v5_win"] >= tau5_std]
            if len(kept) < 2:
                fb = [x for x in pool if x["v5_win"] >= tau5_floor]
                ts = {x["kalimat"] for x in sorted(fb, key=lambda z: z["v5_win"], reverse=True)[:2]}
                kept = [x for x in pool if (x in kept) or (x["kalimat"] in ts)]
            return kept
        if gname == "+ v5 + pos<=1 + no_ilhaeng + v5(tau_high)":
            return [x for x in valid if x["pos"] <= 1 and not x["has_ilhaeng"] and x["v5_win"] >= tau5_high]
        if gname == "+ v5 + pos<=1 + no_ilhaeng + v5(tau_strict)":
            return [x for x in valid if x["pos"] <= 1 and not x["has_ilhaeng"] and x["v5_win"] >= tau5_strict]
        if gname == "+ v5 + v5_and_v1":
            return [x for x in valid if x["v5_win"] >= tau5_std and x["v1_unit"] >= 0.95 and x["verif_any"]]
        raise ValueError(gname)

    V_CFGS = [
        ("control_v3_rerank", "+ v1(0.97)+fb2"),
        ("control_v3_rerank", "+ rag_strict"),
        ("v6_atomik_v1rerank", "+ v5+v1(0.97)+fb2"),
        ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2"),
        ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std) [no_fb]"),
        ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v5(tau_std) [no_fb]"),
        ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v5(tau_std)+floor"),
        ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v5(tau_high)"),
        ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v5(tau_strict)"),
        ("v6_atomik_v1rerank", "+ v5 + v5_and_v1"),
    ]
    v_rows = []
    cfg_ver_cache = {}
    for vn, gn in V_CFGS:
        rows_c = [
            {"chapter": c, "kalimat": x["kalimat"], "penilaian": x["penilaian"], "skor": float(x["skor"]), "jenis": x["jenis"], "compound": _EV3.is_compound_sent(x["kalimat"])}
            for c in REM15 for x in sel_verif_gate(vn, gn, enriched(vn, c))
        ]
        df_c = pd.DataFrame(rows_c)
        cfg_ver_cache[(vn, gn)] = df_c
        n = len(df_c)
        ch_counts = df_c.groupby("chapter").size().reindex(REM15, fill_value=0) if n else pd.Series(0, index=REM15)
        zero_ch = int((ch_counts == 0).sum())
        ch_sc = df_c.groupby("chapter")["skor"].mean() if n else pd.Series(dtype=float)
        v_rows.append(
            {
                "metode": vn, "saring": gn, "n": n, "kal_per_ch": round(n / 15.0, 2), "zero_ch": zero_ch,
                "skor_fakta": round(float(df_c["skor"].mean()), 4) if n else 0.0,
                "skor_fakta_ch": round(float(ch_sc.mean()), 4) if n else 0.0,
                "benar_per_ch": round(float((df_c["penilaian"] == "Benar").sum() / 15.0), 4) if n else 0.0,
                "benar_pct": round(float((df_c["penilaian"] == "Benar").mean()), 4) if n else 0.0,
                "salah_pct": round(float(df_c["penilaian"].isin(["Salah", "Tak bermakna"]).mean()), 4) if n else 0.0,
                "tokoh_tertukar_pct": round(float((df_c["jenis"] == "Tokoh tertukar").mean()), 4) if n else 0.0,
            }
        )
    df_ver5 = pd.DataFrame(v_rows)
    df_ver5.to_csv(OUT_DIR / "hasil_t5_verif_15ch.csv", index=False, encoding="utf-8-sig")
    print("\n=== TABEL PART A: VERIFIKATOR v5 DI ATAS T5-v6 (rem15) ===", flush=True)
    print(df_ver5.to_string(index=False), flush=True)

    # Uji statistik berpasangan Part A (verifikator v5 vs Control v3 / Tahap 2 / Tahap 3 / Tahap 4 di atas T5-v6)
    _pv_vec = lambda sub, fn: np.array([fn(sub[sub["chapter"] == c]) if not sub.empty else np.nan for c in REM15], dtype=float)
    _MV_STAT = [
        ("skor_fakta", lambda x: float(x["skor"].mean()) if len(x) else np.nan),
        ("benar_per_ch", lambda x: float((x["penilaian"] == "Benar").sum())),
        ("salah_pct", lambda x: float(x["penilaian"].isin(["Salah", "Tak bermakna"]).mean()) if len(x) else np.nan),
        ("tokoh_tertukar_pct", lambda x: float((x["jenis"] == "Tokoh tertukar").mean()) if len(x) else np.nan),
    ]
    _CV_PAIRS = [
        ("t5_ver_vs_control", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v5(tau_std)+floor"), ("control_v3_rerank", "+ v1(0.97)+fb2")),
        ("t5_ver_vs_control", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v5(tau_std) [no_fb]"), ("control_v3_rerank", "+ v1(0.97)+fb2")),
        ("t5_ver_vs_control", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v5(tau_strict)"), ("control_v3_rerank", "+ rag_strict")),
        ("t5_ver_vs_t2", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v5(tau_std)+floor"), ("v6_atomik_v1rerank", "+ v5+v1(0.97)+fb2")),
        ("t5_ver_vs_t2", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v5(tau_std) [no_fb]"), ("v6_atomik_v1rerank", "+ v5+v1(0.97)+fb2")),
        ("t5_ver_vs_t3", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v5(tau_std)+floor"), ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2")),
        ("t5_ver_vs_t3", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v5(tau_std) [no_fb]"), ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2")),
        ("t5_ver_vs_t4", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v5(tau_std) [no_fb]"), ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v4(tau_std) [no_fb]")),
    ]
    _sv_rows = []
    _rng_v = np.random.default_rng(20261201)
    for kel, ka, kb in _CV_PAIRS:
        da, db = cfg_ver_cache[ka], cfg_ver_cache[kb]
        for nm, fn in _MV_STAT:
            A, B = _pv_vec(da, fn), _pv_vec(db, fn)
            m = ~np.isnan(A) & ~np.isnan(B)
            d = (A - B)[m]
            if len(d) == 0:
                continue
            bs = np.array([d[_rng_v.integers(0, len(d), len(d))].mean() for _ in range(5000)])
            p = float(wilcoxon(A[m], B[m]).pvalue) if len(d) >= 5 and (d != 0).any() else 1.0
            _sv_rows.append(
                {
                    "kelompok": kel, "saring_a": ka[1], "saring_b": kb[1], "ukuran": nm,
                    "n_ch": int(m.sum()), "rata_a": float(A[m].mean()), "rata_b": float(B[m].mean()),
                    "selisih": float(d.mean()), "ci_bawah": float(np.percentile(bs, 2.5)), "ci_atas": float(np.percentile(bs, 97.5)),
                    "menang_a": int((d > 0).sum()), "kalah_a": int((d < 0).sum()), "seri": int((d == 0).sum()), "p_wilcoxon": p,
                }
            )
    df_sv = pd.DataFrame(_sv_rows)
    df_sv["p_holm"] = np.nan
    for _, idx in df_sv.groupby(["kelompok", "ukuran"]).groups.items():
        sub = df_sv.loc[idx].dropna(subset=["p_wilcoxon"]).sort_values("p_wilcoxon")
        mg, maks = len(sub), 0.0
        for r, i in enumerate(sub.index):
            maks = max(maks, min(1.0, (mg - r) * float(df_sv.loc[i, "p_wilcoxon"])))
            df_sv.loc[i, "p_holm"] = maks
    df_sv.round(4).to_csv(OUT_DIR / "uji_statistik_t5_verif.csv", index=False, encoding="utf-8-sig")
    print("Disimpan: uji_statistik_t5_verif.csv", flush=True)

    # Audit 18 FP v1 dengan v5
    hc_fp = df_t2[df_t2["lolos_v5"] & df_t2["verif_any"] & (df_t2["v1_cl"] >= 0.97) & (df_t2["skor"] < 1.0)].copy()
    hc_fp["tolak_v5_std"] = hc_fp["v5_win"] < tau5_std
    hc_fp["tolak_v5_strict"] = hc_fp["v5_win"] < tau5_strict
    hc_fp[["id", "chapter", "penilaian", "jenis", "v1_cl", "v4_bge_m3", "v5_mdeb_2m7", "v5_bge_m3", "v5_win", "tolak_v5_std", "tolak_v5_strict", "kalimat", "catatan"]].round(4).to_csv(
        OUT_DIR / "audit_fp_v1_18_t5.csv", index=False, encoding="utf-8-sig"
    )
    print(f"=== AUDIT 18 FP v1 DENGAN v5 ({v5_win}): tolak std={int(hc_fp['tolak_v5_std'].sum())}/18 | strict={int(hc_fp['tolak_v5_strict'].sum())}/18 ===", flush=True)

    # ================= PART B: Head-to-Head Generator + MBR di VAL_CHS =================
    ch_ctx_val = {c: pv5.prepare_chapter(df_dialog[df_dialog["chapter"] == c]) for c in VAL_CHS}
    gen_specs = [
        ("T5-v6-Base", "beam0_6b", val_v6_6, "beam0"),
        ("T5-v6-Base", "v4_rerank_6b", val_v6_6, "v4_rr"),
        ("T5-v7-Large", "beam0_6b", val_v7_6, "beam0"),
        ("T5-v7-Large", "v4_rerank_6b", val_v7_6, "v4_rr"),
        ("T5-v7-Large", "v5_rerank_6b", val_v7_6, "v5_rr"),
        ("T5-v8-Large-DPO", "beam0_6b", val_v8_6, "beam0"),
        ("T5-v8-Large-DPO", "v5_rerank_6b", val_v8_6, "v5_rr"),
        ("T5-v8-Large-DPO", "mbr_12b_v5", val_v8_12, "mbr"),
    ]
    gen_rows = []
    for m_lbl, mode_lbl, bset, sel_mode in gen_specs:
        tot_s, v5_ok, comp_n, ilh_n, subj_m = 0, 0, 0, 0, 0
        sims_g, rou_g, v4s, v5s = [], [], [], []
        for ui, u_rec in enumerate(val_chs_units):
            c, uno, gold = u_rec["chapter"], u_rec["unit"], u_rec["gold"]
            eg = enc(gold)
            g_subjs = [_M3.parse_sent_sig(g)["subj"] for g in gold]
            bms = bset[ui]
            if sel_mode == "beam0":
                pick = bms[0] if bms else []
            elif sel_mode in ("v4_rr", "v5_rr"):
                k_sc = v4_win if sel_mode == "v4_rr" else v5_win
                best_sc, pick = -1e9, (bms[0] if bms else [])
                for bi, bm in enumerate(bms):
                    if not bm or not all(pv5.cek_satu_v5(s, ch_ctx_val[c])[0] for s in bm):
                        continue
                    sc = min(sc_lut[f"{c}||{uno}||{s}"][k_sc] for s in bm) - 0.005 * bi
                    if sc > best_sc:
                        best_sc, pick = sc, bm
            else:
                pick, _ = select_12beam_mbr(bms, set(), c, uno, sc_lut, v5_win, pv5, ch_ctx_val[c], enc)
            for s in pick:
                tot_s += 1
                if pv5.cek_satu_v5(s, ch_ctx_val[c])[0]:
                    v5_ok += 1
                if _EV3.is_compound_sent(s):
                    comp_n += 1
                if "일행" in s:
                    ilh_n += 1
                es = enc([s])[0]
                ss = eg @ es
                j = int(np.argmax(ss))
                sims_g.append(float(ss[j]))
                rou_g.append(_EV4.char_rouge_l_f1(s, gold[j]))
                if g_subjs[j] and _M3.parse_sent_sig(s)["subj"] == g_subjs[j]:
                    subj_m += 1
                v4s.append(sc_lut[f"{c}||{uno}||{s}"][v4_win])
                v5s.append(sc_lut[f"{c}||{uno}||{s}"][v5_win])
        gen_rows.append(
            {
                "generator": m_lbl, "seleksi": mode_lbl, "units": len(val_chs_units), "n": tot_s,
                "kal_per_unit": round(tot_s / len(val_chs_units), 3),
                "lolos_v5_pct": round(v5_ok / max(1, tot_s), 4),
                "compound_pct": round(comp_n / max(1, tot_s), 4),
                "has_ilhaeng_pct": round(ilh_n / max(1, tot_s), 4),
                "exact_subj_match_pct": round(subj_m / max(1, tot_s), 4),
                "sim_gold": round(float(np.mean(sims_g)), 4),
                "rouge_l_f1": round(float(np.mean(rou_g)), 4),
                "mean_v4_win": round(float(np.mean(v4s)), 4),
                "mean_v5_win": round(float(np.mean(v5s)), 4),
            }
        )
    df_gen = pd.DataFrame(gen_rows)
    df_gen.to_csv(OUT_DIR / "benchmark_gen_val_chs_t5.csv", index=False, encoding="utf-8-sig")
    print("\n=== PART B: BENCHMARK GENERATOR + 12-BEAM MBR VAL_CHS (63 UNIT) ===", flush=True)
    print(df_gen.to_string(index=False), flush=True)

    # ================= PART C AWAL: Varian rem15 T5-v7 & T5-v8 + Lembar Buta buta_t5/lembar.csv =================
    ch_ctx_rem = {c: pv5.prepare_chapter(df_dialog[df_dialog["chapter"] == c]) for c in REM15}
    variants_rem15: dict[str, dict[str, list[dict]]] = {
        "v7L_v4rerank": {c: [] for c in REM15},
        "v8L_beam0": {c: [] for c in REM15},
        "v8L_mbr12": {c: [] for c in REM15},
    }

    by_ch4 = {c: [] for c in REM15}
    for ur in kand_t4:
        by_ch4[ur["chapter"]].append(ur)
    for c in REM15:
        seen4 = set()
        for ur in by_ch4[c]:
            uno = int(ur["unit"])
            b0 = [s for s in (ur["beams"][0] if ur["beams"] else []) if _U4._norm_cmp(s) not in seen4]
            best_sc, pick = -1e9, b0
            for bi, bm in enumerate(ur["beams"]):
                sd = [s for s in bm if _U4._norm_cmp(s) not in seen4]
                if not sd or not all(pv5.cek_satu_v5(s, ch_ctx_rem[c])[0] for s in sd):
                    continue
                sc = min(sc_lut[f"{c}||{uno}||{s}"][v4_win] for s in sd) - 0.005 * bi
                if sc > best_sc:
                    best_sc, pick = sc, sd
            for pi, s in enumerate(pick):
                seen4.add(_U4._norm_cmp(s))
                lo5, _, va5, _ = pv5.cek_satu_v5(s, ch_ctx_rem[c])
                d_s = sc_lut[f"{c}||{uno}||{s}"]
                variants_rem15["v7L_v4rerank"][c].append(
                    {
                        "chapter": c, "unit": uno, "pos": pi, "kalimat": s, "has_ilhaeng": "일행" in s,
                        "lolos_v5": bool(lo5), "verif_any": bool(va5), "compound": _EV3.is_compound_sent(s),
                        "v4_win": d_s[v4_win], "v5_win": d_s[v5_win], "v1_unit": d_s["v1_unit_m"],
                    }
                )

    by_ch5 = {c: [] for c in REM15}
    for ur in kand_t5:
        by_ch5[ur["chapter"]].append(ur)
    sw_mbr = 0
    for c in REM15:
        seen_b0, seen_mbr = set(), set()
        for ur in by_ch5[c]:
            uno = int(ur["unit"])
            b0 = [s for s in (ur["beams"][0] if ur["beams"] else []) if _U4._norm_cmp(s) not in seen_b0]
            for pi, s in enumerate(b0):
                seen_b0.add(_U4._norm_cmp(s))
                lo5, _, va5, _ = pv5.cek_satu_v5(s, ch_ctx_rem[c])
                d_s = sc_lut[f"{c}||{uno}||{s}"]
                variants_rem15["v8L_beam0"][c].append(
                    {
                        "chapter": c, "unit": uno, "pos": pi, "kalimat": s, "has_ilhaeng": "일행" in s,
                        "lolos_v5": bool(lo5), "verif_any": bool(va5), "compound": _EV3.is_compound_sent(s),
                        "v4_win": d_s[v4_win], "v5_win": d_s[v5_win], "v1_unit": d_s["v1_unit_m"],
                    }
                )
            pick_m, bi_m = select_12beam_mbr(ur["beams"], seen_mbr, c, uno, sc_lut, v5_win, pv5, ch_ctx_rem[c], enc)
            if bi_m != 0:
                sw_mbr += 1
            for pi, s in enumerate(pick_m):
                seen_mbr.add(_U4._norm_cmp(s))
                lo5, _, va5, _ = pv5.cek_satu_v5(s, ch_ctx_rem[c])
                d_s = sc_lut[f"{c}||{uno}||{s}"]
                variants_rem15["v8L_mbr12"][c].append(
                    {
                        "chapter": c, "unit": uno, "pos": pi, "kalimat": s, "has_ilhaeng": "일행" in s,
                        "lolos_v5": bool(lo5), "verif_any": bool(va5), "compound": _EV3.is_compound_sent(s),
                        "v4_win": d_s[v4_win], "v5_win": d_s[v5_win], "v1_unit": d_s["v1_unit_m"],
                    }
                )
    print(f"\n12-Beam MBR v5 memilih beam!=0: {sw_mbr}/{len(kand_t5)} ({sw_mbr/max(1,len(kand_t5)):.1%})", flush=True)

    (OUT_DIR / "variants_rem15_t5.json").write_text(json.dumps(variants_rem15, ensure_ascii=False), encoding="utf-8")

    # Bangun HANYA buta_t5/lembar.csv (JANGAN tulis kunci.csv saat tahap siapkan!)
    kunci_p = BUTA5 / "kunci.csv"
    if kunci_p.exists():
        kunci_p.unlink()
    lembar_rows, kunci_rows = build_lembar_kunci_deterministic(df_t2, variants_rem15, cfg4, cfg5)
    pd.DataFrame(lembar_rows).to_csv(BUTA5 / "lembar.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    n_anc = sum(1 for r in kunci_rows if r["is_anchor"] == 1)
    print(f"Tersimpan {BUTA5 / 'lembar.csv'} ({len(lembar_rows)} baris = {len(lembar_rows)-n_anc} kalimat baru + {n_anc} jangkar). kunci.csv BELUM ditulis (isolasi buta). Waktu {time.time()-t0:.1f}s.", flush=True)

    del st
    gc.collect()


def cmd_finalisasi():
    cfg5 = json.loads((OUT_DIR / "config_terkunci_t5.json").read_text(encoding="utf-8"))
    cfg4 = json.loads((T4_BASE / "config_terkunci_t4.json").read_text(encoding="utf-8"))
    cfg3 = json.loads((T3_BASE / "config_terkunci_t3.json").read_text(encoding="utf-8"))
    v4_win, v5_win = str(cfg4["winner"]), str(cfg5["winner"])
    tau3_std = float(cfg3["tau_std"])
    tau4_floor, tau4_std = float(cfg4["tau_floor"]), float(cfg4["tau_std"])
    tau5_floor, tau5_std, tau5_high, tau5_strict = float(cfg5["tau_floor"]), float(cfg5["tau_std"]), float(cfg5["tau_high"]), float(cfg5["tau_strict"])

    lem_disk = pd.read_csv(BUTA5 / "lembar.csv", dtype=str, encoding="utf-8-sig").fillna("")
    pen_disk = pd.read_csv(BUTA5 / "penilaian.csv", dtype=str, encoding="utf-8-sig").fillna("")
    assert len(lem_disk) == len(pen_disk), (len(lem_disk), len(pen_disk))
    assert set(lem_disk["id"]) == set(pen_disk["id"])
    assert pen_disk["penilaian"].isin(SKOR_MAP).all()

    df_t2_raw, df_oa, df_ctrl_raw = load_t2_and_ctrl()
    variants_rem15 = json.loads((OUT_DIR / "variants_rem15_t5.json").read_text(encoding="utf-8"))
    lem_det, kun_det = build_lembar_kunci_deterministic(df_t2_raw, variants_rem15, cfg4, cfg5)
    df_lem_det = pd.DataFrame(lem_det)
    assert len(df_lem_det) == len(lem_disk)
    assert (df_lem_det["id"].values == lem_disk["id"].values).all()
    assert (df_lem_det["kalimat"].values == lem_disk["kalimat"].values).all()

    df_kun = pd.DataFrame(kun_det)
    df_kun.to_csv(BUTA5 / "kunci.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

    df_all = lem_disk.merge(df_kun, on=["id", "chapter"], validate="one_to_one").merge(pen_disk, on="id", validate="one_to_one")
    df_all["skor"] = df_all["penilaian"].map(SKOR_MAP)
    df_all.to_csv(BUTA5 / "kalimat_dinilai_t5_15ch.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

    # Audit kalibrasi 20 jangkar buta_t5 vs buta_t2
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
                "id_t5": r["id"], "id_t2": aid, "chapter": r["chapter"],
                "penilaian_t2": t2r["penilaian"], "skor_t2": float(t2r["skor"]), "jenis_t2": t2r["jenis"],
                "penilaian_t5": r["penilaian"], "skor_t5": float(r["skor"]), "jenis_t5": r["jenis"],
                "delta_skor": float(r["skor"]) - float(t2r["skor"]), "sama_persis": int(r["penilaian"] == t2r["penilaian"]),
                "kalimat": r["kalimat"], "catatan_t2": t2r["catatan"], "catatan_t5": r["catatan"],
            }
        )
    df_aud = pd.DataFrame(anc_rows)
    df_aud.to_csv(OUT_DIR / "audit_jangkar_t5.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    kappa = float(cohen_kappa_score(df_aud["penilaian_t2"], df_aud["penilaian_t5"]))
    delta_anc = float(df_aud["skor_t5"].mean() - df_aud["skor_t2"].mean())
    exact_anc = float(df_aud["sama_persis"].mean())
    print(f"=== AUDIT 20 JANGKAR (buta_t5 vs buta_t2): mean_t2={df_aud['skor_t2'].mean():.4f} vs mean_t5={df_aud['skor_t5'].mean():.4f} (delta={delta_anc:+.4f}), exact={exact_anc:.1%}, kappa={kappa:.4f} ===", flush=True)
    if kappa < 0.50 or abs(delta_anc) > 0.15:
        print(f"RE-PLAN TRIGGERED ON ANCHOR AUDIT: kappa={kappa:.4f}, delta={delta_anc:+.4f}", flush=True)
        sys.exit(7)

    # Peta label gabungan buta_t2 + buta_t5
    grade_map: dict[tuple[str, str], dict] = {}
    for _, r in df_t2_raw.iterrows():
        grade_map[(str(r["chapter"]), str(r["kalimat"]))] = {"penilaian": str(r["penilaian"]), "skor": float(r["skor"]), "jenis": str(r["jenis"]), "catatan": str(r["catatan"])}
    for _, r in df_all[df_all["is_anchor"].astype(str) == "0"].iterrows():
        grade_map[(str(r["chapter"]), str(r["kalimat"]))] = {"penilaian": str(r["penilaian"]), "skor": float(r["skor"]), "jenis": str(r["jenis"]), "catatan": str(r["catatan"])}

    # Muat df_t2_v5 & df_ctrl_v5 dari Tahap Siapkan untuk baseline Control/T2/T3/T4(v6)
    df_t2_v5 = pd.read_csv(OUT_DIR / "kalimat_dinilai_t5_verif_15ch.csv", dtype=str, encoding="utf-8-sig").fillna("")
    for col in ["skor", "v1_ch", "v1_cl", "v1_unit", "v1_comb", "v3_rob_focused", "v4_win", "v5_win"]:
        df_t2_v5[col] = df_t2_v5[col].astype(float)
    for col in ["lolos_v5", "verif_any", "has_ilhaeng"]:
        df_t2_v5[col] = df_t2_v5[col].astype(str).str.lower().isin({"true", "1"})
    df_t2_v5["pos_v1rerank"] = df_t2_v5["pos_v1rerank"].astype(int)

    df_ctrl_v5 = pd.read_csv(OUT_DIR / "ctrl_dinilai_t5_verif_15ch.csv", dtype=str, encoding="utf-8-sig").fillna("")
    for col in ["skor", "v1_ch", "v1_cl", "v1_unit", "v1_comb", "v2e_cl"]:
        df_ctrl_v5[col] = df_ctrl_v5[col].astype(float)
    for col in ["lolos_final", "verif_any"]:
        df_ctrl_v5[col] = df_ctrl_v5[col].astype(str).str.lower().isin({"true", "1"})

    meta_t2 = json.loads((T2_BASE / "meta_t2_15ch.json").read_text(encoding="utf-8"))
    meta_oa = json.loads((OA_BASE / "meta_15ch_opsi_a.json").read_text(encoding="utf-8"))
    t2_lut = df_t2_v5.set_index(["chapter", "kalimat"]).to_dict("index")
    ctrl_lut = df_ctrl_v5.set_index(["chapter", "kalimat"]).to_dict("index")
    oa_lut = df_oa.set_index(["chapter", "kalimat"]).to_dict("index")

    def _select_t5_new(items: list[dict], gate_tag: str) -> list[dict]:
        valid = [x for x in items if x["lolos_v5"] and x["pos"] <= 1 and not x["has_ilhaeng"]]
        if gate_tag == "v4_std_nofb":
            return [x for x in valid if x["v4_win"] >= tau4_std]
        if gate_tag == "v4_std_floor":
            kept = [x for x in valid if x["v4_win"] >= tau4_std]
            if len(kept) < 2:
                fb = [x for x in valid if x["v4_win"] >= tau4_floor]
                ts = {x["kalimat"] for x in sorted(fb, key=lambda z: z["v4_win"], reverse=True)[:2]}
                kept = [x for x in valid if (x in kept) or (x["kalimat"] in ts)]
            return kept
        if gate_tag == "v5_std_nofb":
            return [x for x in valid if x["v5_win"] >= tau5_std]
        if gate_tag == "v5_std_floor":
            kept = [x for x in valid if x["v5_win"] >= tau5_std]
            if len(kept) < 2:
                fb = [x for x in valid if x["v5_win"] >= tau5_floor]
                ts = {x["kalimat"] for x in sorted(fb, key=lambda z: z["v5_win"], reverse=True)[:2]}
                kept = [x for x in valid if (x in kept) or (x["kalimat"] in ts)]
            return kept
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
        if lbl == "Control v3 (+rag_strict)":
            items = [{**x, **ctrl_lut.get((c, x["kalimat"]), oa_lut[(c, x["kalimat"])])} for x in meta_oa["variants"]["control_v3_rerank"][c]]
            return [x for x in items if x["lolos_final"] and x["verif_any"] and x["v1_cl"] >= 0.97 and x["v2e_cl"] >= 0.80]
        if lbl.startswith("T5-v6"):
            items = [{**x, **t2_lut[(c, x["kalimat"])], "pos": int(t2_lut[(c, x["kalimat"])]["pos_v1rerank"])} for x in meta_t2["variants"]["v6_atomik_v1rerank"][c]]
            valid = [x for x in items if x["lolos_v5"]]
            if lbl == "T5-v6 + v1 (Tahap 2)":
                kept = [x for x in valid if x["v1_ch"] >= 0.97]
                if len(kept) < 2 and len(valid) > len(kept):
                    ts = {x["kalimat"] for x in sorted(valid, key=lambda z: z["v1_comb"], reverse=True)[:2]}
                    kept = [x for x in valid if (x in kept) or (x["kalimat"] in ts)]
                return kept
            if lbl == "T5-v6 + v3 (Tahap 3 Fokus)":
                pool = [x for x in valid if x["pos"] <= 1 and not x["has_ilhaeng"]]
                kept = [x for x in pool if x["v3_rob_focused"] >= tau3_std]
                if len(kept) < 2 and len(pool) > len(kept):
                    ts = {x["kalimat"] for x in sorted(pool, key=lambda z: z["v3_rob_focused"], reverse=True)[:2]}
                    kept = [x for x in pool if (x in kept) or (x["kalimat"] in ts)]
                return kept
            if lbl == "T5-v6 + v4 [no_fb] (Tahap 4 verif)":
                return [x for x in valid if x["pos"] <= 1 and not x["has_ilhaeng"] and x["v4_win"] >= tau4_std]
        if lbl == "T5-v7L + v4 + floor (Tahap 4 penuh)":
            return _select_t5_new(variants_rem15["v7L_v4rerank"][c], "v4_std_floor")
        if lbl == "T5-v7L + v4 [no_fb] (Tahap 4 penuh)":
            return _select_t5_new(variants_rem15["v7L_v4rerank"][c], "v4_std_nofb")
        if lbl == "T5-v8L-DPO beam0 + v5 + floor":
            return _select_t5_new(variants_rem15["v8L_beam0"][c], "v5_std_floor")
        if lbl == "T5-v8L-DPO MBR + v5 + floor":
            return _select_t5_new(variants_rem15["v8L_mbr12"][c], "v5_std_floor")
        if lbl == "T5-v8L-DPO MBR + v5 [no_fb]":
            return _select_t5_new(variants_rem15["v8L_mbr12"][c], "v5_std_nofb")
        if lbl == "T5-v8L-DPO MBR + v5 (tau_high)":
            return _select_t5_new(variants_rem15["v8L_mbr12"][c], "v5_high")
        if lbl == "T5-v8L-DPO MBR + v5 (tau_strict)":
            return _select_t5_new(variants_rem15["v8L_mbr12"][c], "v5_strict")
        if lbl == "T5-v8L-DPO MBR + v5_and_v1":
            return _select_t5_new(variants_rem15["v8L_mbr12"][c], "v5_and_v1")
        raise ValueError(lbl)

    END_TO_END_LIST = [
        "Control v3 (+v1+fb2)",
        "Control v3 (+rag_strict)",
        "T5-v6 + v1 (Tahap 2)",
        "T5-v6 + v3 (Tahap 3 Fokus)",
        "T5-v6 + v4 [no_fb] (Tahap 4 verif)",
        "T5-v7L + v4 + floor (Tahap 4 penuh)",
        "T5-v7L + v4 [no_fb] (Tahap 4 penuh)",
        "T5-v8L-DPO beam0 + v5 + floor",
        "T5-v8L-DPO MBR + v5 + floor",
        "T5-v8L-DPO MBR + v5 [no_fb]",
        "T5-v8L-DPO MBR + v5 (tau_high)",
        "T5-v8L-DPO MBR + v5 (tau_strict)",
        "T5-v8L-DPO MBR + v5_and_v1",
    ]
    rng_moe = np.random.default_rng(20261201)
    BOOT_CH = rng_moe.integers(0, len(REM15), size=(5000, len(REM15)))

    def _boot_moe(df_c: pd.DataFrame) -> dict:
        by_sum, by_n, by_m = np.zeros(len(REM15)), np.zeros(len(REM15)), np.full(len(REM15), np.nan)
        for i, c in enumerate(REM15):
            sub = df_c[df_c["chapter"] == c] if not df_c.empty else df_c
            if len(sub) > 0:
                by_sum[i], by_n[i] = float(sub["skor"].sum()), float(len(sub))
                by_m[i] = by_sum[i] / by_n[i]
        kne = int((~np.isnan(by_m)).sum())
        moe_t = float(student_t.ppf(0.975, df=kne - 1)) * float(np.nanstd(by_m, ddof=1)) / np.sqrt(kne) if kne >= 2 else np.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            mi = np.where(by_n[BOOT_CH].sum(axis=1) > 0, by_sum[BOOT_CH].sum(axis=1) / by_n[BOOT_CH].sum(axis=1), np.nan)
            ma = np.nanmean(by_m[BOOT_CH], axis=1)
        mi_ok, ma_ok = mi[~np.isnan(mi)], ma[~np.isnan(ma)]
        return {
            "moe95_micro_boot": float((np.percentile(mi_ok, 97.5) - np.percentile(mi_ok, 2.5)) / 2.0),
            "moe95_macro_t": moe_t,
            "moe95_macro_boot": float((np.percentile(ma_ok, 97.5) - np.percentile(ma_ok, 2.5)) / 2.0),
        }

    pipe_dfs, end_rows = {}, []
    for lbl in END_TO_END_LIST:
        rows_p = []
        for c in REM15:
            for x in _get_pipe_rows(lbl, c):
                g_info = grade_map[(c, x["kalimat"])] if "penilaian" not in x else {"penilaian": x["penilaian"], "skor": float(x["skor"]), "jenis": x["jenis"], "catatan": x.get("catatan", "")}
                rows_p.append(
                    {
                        "chapter": c, "kalimat": x["kalimat"], "penilaian": g_info["penilaian"], "skor": g_info["skor"],
                        "jenis": g_info["jenis"], "compound": _EV3.is_compound_sent(x["kalimat"]),
                    }
                )
        df_c = pd.DataFrame(rows_p)
        pipe_dfs[lbl] = df_c
        n = len(df_c)
        ch_counts = df_c.groupby("chapter").size().reindex(REM15, fill_value=0) if n else pd.Series(0, index=REM15)
        zero_ch = int((ch_counts == 0).sum())
        if n == 0:
            end_rows.append(dict(pipeline=lbl, n=0, kal_per_ch=0.0, zero_ch=15))
            continue
        ch_sc = df_c.groupby("chapter")["skor"].mean()
        moe = _boot_moe(df_c)
        end_rows.append(
            {
                "pipeline": lbl, "n": n, "kal_per_ch": round(n / 15.0, 2), "zero_ch": zero_ch,
                "skor_fakta": round(float(df_c["skor"].mean()), 4), "skor_fakta_ch": round(float(ch_sc.mean()), 4),
                "skor_fakta_ch15_zero0": round(float(ch_sc.reindex(REM15, fill_value=0.0).mean()), 4), **moe,
                "benar_per_ch": round(float((df_c["penilaian"] == "Benar").sum() / 15.0), 4),
                "benar_pct": round(float((df_c["penilaian"] == "Benar").mean()), 4),
                "sebagian_pct": round(float((df_c["penilaian"] == "Sebagian salah").mean()), 4),
                "salah_pct": round(float(df_c["penilaian"].isin(["Salah", "Tak bermakna"]).mean()), 4),
                "tokoh_tertukar_pct": round(float((df_c["jenis"] == "Tokoh tertukar").mean()), 4),
                "compound_pct": round(float(df_c["compound"].mean()), 4),
            }
        )
    df_end = pd.DataFrame(end_rows)
    df_end.round(4).to_csv(OUT_DIR / "hasil_akhir_rem15_t5.csv", index=False, encoding="utf-8-sig")
    print("\n=== TABEL AKHIR END-TO-END TERKALIBRASI DI rem15 (TAHAP 5) ===", flush=True)
    sh = ["pipeline", "n", "kal_per_ch", "zero_ch", "skor_fakta", "moe95_micro_boot", "skor_fakta_ch", "moe95_macro_t", "benar_per_ch", "benar_pct", "salah_pct", "tokoh_tertukar_pct"]
    print(df_end[sh].round(4).to_string(index=False), flush=True)

    # Uji statistik berpasangan akhir
    per_ch_vec = lambda sub, fn: np.array([fn(sub[sub["chapter"] == c]) if not sub.empty else np.nan for c in REM15], dtype=float)
    METRICS_STAT = [
        ("skor_fakta", lambda x: float(x["skor"].mean()) if len(x) else np.nan),
        ("benar_per_ch", lambda x: float((x["penilaian"] == "Benar").sum())),
        ("salah_pct", lambda x: float(x["penilaian"].isin(["Salah", "Tak bermakna"]).mean()) if len(x) else np.nan),
        ("tokoh_tertukar_pct", lambda x: float((x["jenis"] == "Tokoh tertukar").mean()) if len(x) else np.nan),
    ]
    COMPS = [
        ("t5_vs_control", "T5-v8L-DPO MBR + v5 + floor", "Control v3 (+v1+fb2)"),
        ("t5_vs_control", "T5-v8L-DPO MBR + v5 [no_fb]", "Control v3 (+v1+fb2)"),
        ("t5_vs_control", "T5-v8L-DPO MBR + v5 (tau_strict)", "Control v3 (+rag_strict)"),
        ("t5_vs_t2", "T5-v8L-DPO MBR + v5 + floor", "T5-v6 + v1 (Tahap 2)"),
        ("t5_vs_t2", "T5-v8L-DPO MBR + v5 [no_fb]", "T5-v6 + v1 (Tahap 2)"),
        ("t5_vs_t3", "T5-v8L-DPO MBR + v5 + floor", "T5-v6 + v3 (Tahap 3 Fokus)"),
        ("t5_vs_t3", "T5-v8L-DPO MBR + v5 [no_fb]", "T5-v6 + v3 (Tahap 3 Fokus)"),
        ("t5_vs_t4_v6", "T5-v8L-DPO MBR + v5 [no_fb]", "T5-v6 + v4 [no_fb] (Tahap 4 verif)"),
        ("t5_vs_t4_v7", "T5-v8L-DPO MBR + v5 + floor", "T5-v7L + v4 + floor (Tahap 4 penuh)"),
        ("t5_vs_t4_v7", "T5-v8L-DPO MBR + v5 [no_fb]", "T5-v7L + v4 [no_fb] (Tahap 4 penuh)"),
    ]
    stat_rows = []
    rng_st = np.random.default_rng(20261201)
    for kel, pa, pb in COMPS:
        da, db = pipe_dfs[pa], pipe_dfs[pb]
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
    df_stat.round(4).to_csv(OUT_DIR / "uji_statistik_akhir_t5.csv", index=False, encoding="utf-8-sig")

    # Perbandingan ch173 berdampingan lengkap
    rows_173 = []
    for pl in ["T5-v6 + v3 (Tahap 3 Fokus)", "T5-v6 + v4 [no_fb] (Tahap 4 verif)", "T5-v7L + v4 + floor (Tahap 4 penuh)", "T5-v8L-DPO MBR + v5 + floor", "T5-v8L-DPO MBR + v5 [no_fb]"]:
        for x in _get_pipe_rows(pl, "ch173"):
            gi = grade_map[("ch173", x["kalimat"])] if "penilaian" not in x else {"penilaian": x["penilaian"], "skor": float(x["skor"]), "jenis": x["jenis"], "catatan": x.get("catatan", "")}
            rows_173.append(
                {
                    "pipeline": pl, "unit": x.get("unit", -1), "pos": x.get("pos", 0),
                    "penilaian": gi["penilaian"], "skor": gi["skor"], "jenis": gi["jenis"],
                    "v4_win": round(float(x.get("v4_win", 0.0)), 4), "v5_win": round(float(x.get("v5_win", 0.0)), 4),
                    "kalimat": x["kalimat"], "catatan": gi["catatan"],
                }
            )
    pd.DataFrame(rows_173).to_csv(OUT_DIR / "perbandingan_ch173_t5.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    print("SELESAI FINALISASI TAHAP 5!", flush=True)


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
