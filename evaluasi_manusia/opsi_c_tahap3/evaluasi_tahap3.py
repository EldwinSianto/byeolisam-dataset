"""evaluasi_tahap3.py — Tahap 3 Langkah 4: Evaluasi zero-leakage Manhwa-NLI v3 pada rem15 (berpasangan Control v3 & Tahap 2)."""
import csv
import gc
import importlib.util
import json
import os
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
from scipy.stats import rankdata, t as student_t, wilcoxon
from sentence_transformers import SentenceTransformer
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import PreTrainedTokenizerFast

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SD = _load_mod("_ev3_sd", Path(__file__).resolve().parent / "siapkan_data_nli_v3.py")
_LM = _load_mod("_ev3_lm", Path(__file__).resolve().parent / "latih_manhwa_nli_v3.py")
_VA = _load_mod("_ev3_va", ROOT / "evaluasi_manusia/opsi_c_data/validasi_atomik.py")
_IV6 = _SD._IV6
_P5 = _SD._P5
_U4 = _SD._U4

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap3")
T2_BASE = Path("evaluasi_manusia/opsi_c_tahap2")
OA_BASE = Path("evaluasi_manusia/uji_opsi_a_15ch")
ST_NAME = "snunlp/KR-SBERT-V40K-klueNLI-augSTS"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def is_compound_sent(s: str) -> bool:
    s = str(s or "").strip()
    return bool(
        "," in s
        or _VA.RE_COMPOUND_SUBJ2.search(s)
        or _VA.RE_COMPOUND_CONN.search(s)
        or _VA.RE_CONJ_START.search(s)
        or _VA.RE_HAGO_CONN.search(s)
    )


def fast_auc(y_bin: np.ndarray, sc: np.ndarray) -> float:
    n1 = int(y_bin.sum())
    n0 = len(y_bin) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(sc, method="average")
    u1 = float(r[y_bin == 1].sum()) - n1 * (n1 + 1) / 2.0
    return u1 / (n1 * n0)


def map_t2_items_to_units_and_pos(kand_list: list[dict], meta_t2: dict, rem15: list[str]) -> dict[tuple[str, str, str], dict]:
    """Petakan (variant, chapter, kalimat) -> {u_lines, pos, unit_no} secara deterministik."""
    by_ch: dict[str, list[dict]] = {c: [] for c in rem15}
    for ur in kand_list:
        by_ch[ur["chapter"]].append(ur)

    out: dict[tuple[str, str, str], dict] = {}
    for c in rem15:
        ulist = by_ch[c]
        # v6_atomik_beam0
        for item in meta_t2["variants"]["v6_atomik_beam0"][c]:
            kal = item["kalimat"]
            found = None
            for ur in ulist:
                b0 = ur["beams"][0] if ur["beams"] else []
                for pi, s in enumerate(b0):
                    if s == kal:
                        found = (ur["x_v6"].splitlines(), pi, int(ur["unit"]))
                        break
                if found:
                    break
            assert found is not None, ("beam0 unit miss", c, kal)
            out[("v6_atomik_beam0", c, kal)] = {"u_lines": found[0], "pos": found[1], "unit": found[2]}

        # v6_atomik_v1rerank (berurutan mengikuti posisi unit dalam chapter)
        u_ptr = 0
        for item in meta_t2["variants"]["v6_atomik_v1rerank"][c]:
            kal = item["kalimat"]
            found = None
            for u_idx in range(u_ptr, len(ulist)):
                ur = ulist[u_idx]
                for bm in ur["beams"]:
                    for pi, s in enumerate(bm):
                        if s == kal:
                            found = (ur["x_v6"].splitlines(), pi, int(ur["unit"]), u_idx)
                            break
                    if found:
                        break
                if found:
                    break
            if found is None:
                # Fallback penuh di chapter bila ada kalimat dari unit sebelum u_ptr
                for u_idx, ur in enumerate(ulist):
                    for bm in ur["beams"]:
                        for pi, s in enumerate(bm):
                            if s == kal:
                                found = (ur["x_v6"].splitlines(), pi, int(ur["unit"]), u_idx)
                                break
                        if found:
                            break
                    if found:
                        break
            assert found is not None, ("v1rerank unit miss", c, kal)
            u_ptr = found[3]
            out[("v6_atomik_v1rerank", c, kal)] = {"u_lines": found[0], "pos": found[1], "unit": found[2]}
    return out


def map_ctrl_to_v6_units(kand_oa: dict, df_ctrl: pd.DataFrame, df_dialog: pd.DataFrame, tok_seg) -> dict[tuple[str, str], list[str]]:
    """Petakan kalimat control_v3_rerank (102 kalimat rem15) ke baris input_v6 unit asalnya."""
    strip_fn = lambda s: _U4._norm_cmp(_U4.bersihkan_kalimat_keluaran(s))
    out: dict[tuple[str, str], list[str]] = {}
    for c, grp in df_ctrl.groupby("chapter"):
        U_ch = adegan.unit_chapter(df_dialog[df_dialog["chapter"] == c], tok_seg)
        ulist = kand_oa[c]
        assert len(ulist) == len(U_ch), (c, len(ulist), len(U_ch))
        v6_units = [_IV6.format_unit_v6_lines(u_df, include_header=True) for u_df in U_ch]
        lut: dict[str, int] = {}
        for ui, urec in enumerate(ulist):
            for bk in ("beams_t5b", "beams_t5L"):
                for s in _SD._iter_beam_sents(urec.get(bk, [])):
                    sc = _U4.bersihkan_kalimat_keluaran(s)
                    if not sc:
                        continue
                    lut.setdefault(strip_fn(sc), ui)
                    for sv in _U4.salvage_clauses(sc, _U4.TOKO_SET):
                        lut.setdefault(strip_fn(sv), ui)
        for _, r in grp.iterrows():
            kal = str(r["kalimat"])
            ui = lut.get(strip_fn(kal), 0)
            out[(c, kal)] = v6_units[ui]
    return out


def score_sentences_with_v3(
    records: list[tuple[list[str], str]],
    models_cfg: dict,
    enc,
) -> dict[str, np.ndarray]:
    """Skor daftar (u_lines, kalimat) memakai keempat model v3 + 3 ensemble memakai build_v6_premise eksak."""
    scores: dict[str, np.ndarray] = {}
    model_specs = [
        ("v3_rob_syn_oof", Path("model/manhwa_nli_v3_rob_syn_oof"), models_cfg["v3_rob_syn_oof"]),
        ("v3_rob_full", Path("model/manhwa_nli_v3_rob_full"), models_cfg["v3_rob_full"]),
        ("v3_rob_focused", Path("model/manhwa_nli_v3_rob_focused"), models_cfg["v3_rob_focused"]),
        ("v3_mdeb_focused", Path("model/manhwa_nli_v3_mdeb_focused"), models_cfg["v3_mdeb_focused"]),
    ]

    # Cache embedding u_lines berdasarkan tuple teks
    emb_cache: dict[tuple[str, ...], np.ndarray] = {}
    for m_nm, m_dir, cal in model_specs:
        max_len = int(cal["max_length"])
        max_prem = int(cal["max_prem_toks"])
        temp = max(1e-3, float(cal["temperature"]))
        fp32_ev = bool(cal.get("fp32_eval", False))
        tok, mdl = _LM.load_nli_backbone(str(m_dir), grad_ckpt=False)
        mdl.eval()
        mt = (getattr(mdl.config, "model_type", "") or "").lower()

        prems, hyps = [], []
        for u_lines, hyp in records:
            uk = tuple(u_lines)
            if uk not in emb_cache:
                emb_cache[uk] = enc(u_lines)
            prem = _SD.build_v6_premise(u_lines, hyp, enc, tok, max_prem, line_embs=emb_cache[uk])
            prems.append(prem)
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

    scores["v3_ens_foc"] = 0.5 * scores["v3_rob_focused"] + 0.5 * scores["v3_mdeb_focused"]
    scores["v3_ens_all"] = 0.5 * scores["v3_rob_full"] + 0.5 * scores["v3_mdeb_focused"]
    scores["v3_ens_rob"] = 0.5 * scores["v3_rob_full"] + 0.5 * scores["v3_rob_focused"]
    return scores


def main():
    cfg_path = OUT_DIR / "config_terkunci_t3.json"
    assert cfg_path.exists(), f"{cfg_path} belum ada — jalankan latih_manhwa_nli_v3.py dahulu!"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert not cfg.get("replan_triggered", False), "Pemicu re-plan aktif di VAL_UJI_10! Jangan sentuh rem15."

    winner = str(cfg["winner"])
    tau_std = float(cfg["tau_std"])
    tau_strict = float(cfg["tau_strict"])
    print(f"Konfigurasi terkunci dimuat: winner={winner}, tau_std={tau_std:.4f}, tau_strict={tau_strict:.4f}", flush=True)

    # Muat data rem15 yang sudah dinilai buta (ZERO sentuh selama latih/kalibrasi)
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

    REM15 = sorted(df_t2["chapter"].unique().tolist())
    assert len(REM15) == 15 and len(df_t2) == 206

    kand_t2 = json.loads((T2_BASE / "kandidat_t2_15ch.json").read_text(encoding="utf-8"))
    meta_t2 = json.loads((T2_BASE / "meta_t2_15ch.json").read_text(encoding="utf-8"))
    kand_oa = json.loads((OA_BASE / "kandidat_15ch.json").read_text(encoding="utf-8"))
    meta_oa = json.loads((OA_BASE / "meta_15ch_opsi_a.json").read_text(encoding="utf-8"))

    unit_pos_map = map_t2_items_to_units_and_pos(kand_t2, meta_t2, REM15)

    # Pasang unit & pos terkanonisasi ke tiap kalimat unik Tahap 2 (prioritaskan v1rerank atau beam0)
    t2_records: list[tuple[list[str], str]] = []
    t2_units, t2_pos_b0, t2_pos_vr = [], [], []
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

    # Control v3 102 kalimat unik
    df_dialog = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df_dialog["teks"] = df_dialog["teks"].astype(str).str.replace("\n", " ")
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_U4.KB_MODEL, "tokenizer.json"))
    df_ctrl = df_oa[df_oa["in_control"] == 1].copy().reset_index(drop=True)
    assert len(df_ctrl) == 102
    ctrl_u_map = map_ctrl_to_v6_units(kand_oa, df_ctrl, df_dialog, tok_seg)
    ctrl_records = [(ctrl_u_map[(str(r["chapter"]), str(r["kalimat"]))], str(r["kalimat"])) for _, r in df_ctrl.iterrows()]

    # Skor seluruh kalimat rem15 memakai 3 model v3 + v3_ens
    print(f"\n=== SKORING VERIFIKATOR v3 PADA rem15 (206 T2 + 102 Control v3) ===", flush=True)
    st = SentenceTransformer(ST_NAME, device=DEV, local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    all_records = t2_records + ctrl_records
    all_scores = score_sentences_with_v3(all_records, cfg["models"], enc)
    del st
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()

    n_t2 = len(t2_records)
    for k_sc, arr in all_scores.items():
        df_t2[k_sc] = arr[:n_t2]
        df_ctrl[k_sc] = arr[n_t2:]
    df_t2["v3_win"] = df_t2[winner]
    df_ctrl["v3_win"] = df_ctrl[winner]

    df_t2.to_csv(OUT_DIR / "kalimat_dinilai_t3_15ch.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    df_ctrl.to_csv(OUT_DIR / "ctrl_dinilai_t3_15ch.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

    # 1. AUC & PR-AUC bake-off v1 vs v3 (auc_v3_tahap3.csv)
    for dsub in (df_t2, df_ctrl):
        dsub["y_benar"] = (dsub["penilaian"] == "Benar").astype(int)
        dsub["y_non_salah"] = (dsub["skor"] >= 0.5).astype(int)
        for cb in ("lolos_v5", "verif_any"):
            dsub[f"{cb}_num"] = dsub[cb].astype(float)

    VERIF_COLS = [
        "lolos_v5_num",
        "verif_any_num",
        "v1_ch",
        "v1_cl",
        "v1_unit",
        "v1_comb",
        "v3_rob_syn_oof",
        "v3_rob_full",
        "v3_rob_focused",
        "v3_mdeb_focused",
        "v3_ens_foc",
        "v3_ens_all",
        "v3_ens_rob",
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
                auc = fast_auc(y, sc)
                ap = float(average_precision_score(y, sc))
                aucs_b = []
                for idx in bs_idx:
                    a = fast_auc(y[idx], sc[idx])
                    if not np.isnan(a):
                        aucs_b.append(a)
                auc_rows.append(
                    {
                        "subset": sname,
                        "n": len(sdf),
                        "pos": int(y.sum()),
                        "target": tname,
                        "verifikator": vcol,
                        "roc_auc": float(auc),
                        "ci_bawah": float(np.percentile(aucs_b, 2.5)),
                        "ci_atas": float(np.percentile(aucs_b, 97.5)),
                        "pr_auc": ap,
                        "rata_pos": float(sc[y == 1].mean()) if (y == 1).any() else np.nan,
                        "rata_neg": float(sc[y == 0].mean()) if (y == 0).any() else np.nan,
                    }
                )
    df_auc = pd.DataFrame(auc_rows)
    df_auc.round(4).to_csv(OUT_DIR / "auc_v3_tahap3.csv", index=False, encoding="utf-8-sig")

    print("\n=== BAKE-OFF ROC-AUC & PR-AUC PADA TOLOK UKUR UTAMA t2_lolos_v5 (n=160) & t2_semua_206 ===", flush=True)
    print(df_auc[df_auc["subset"].isin(["t2_lolos_v5", "t2_semua_206"])].round(4).to_string(index=False), flush=True)

    print("\n=== UJI SELISIH ROC-AUC v3 vs v1 (bootstrap 5000, t2_lolos_v5 & t2_semua_206) ===", flush=True)
    for sname, sdf in [("t2_lolos_v5", df_t2[df_t2["lolos_v5"]]), ("t2_semua_206", df_t2)]:
        bs_idx = np.random.default_rng(123).integers(0, len(sdf), size=(5000, len(sdf)))
        print(f"-- Subset {sname} (n={len(sdf)}) --")
        for tcol, tname in [("y_non_salah", "Non-Salah"), ("y_benar", "Benar")]:
            y = sdf[tcol].values
            for va, vb in [
                (winner, "v1_unit"),
                (winner, "v1_ch"),
                ("v3_rob_full", "v3_rob_syn_oof"),
                ("v3_rob_focused", "v3_rob_full"),
                ("v3_ens_foc", "v3_rob_focused"),
                ("v3_ens_foc", "v3_mdeb_focused"),
            ]:
                sa = sdf[va].values
                sb = sdf[vb].values
                obs = fast_auc(y, sa) - fast_auc(y, sb)
                diffs = []
                for idx in bs_idx:
                    a = fast_auc(y[idx], sa[idx])
                    b = fast_auc(y[idx], sb[idx])
                    if not (np.isnan(a) or np.isnan(b)):
                        diffs.append(a - b)
                diffs = np.array(diffs)
                p_two = 2.0 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean()))
                print(f"  [{tname:9s}] {va} vs {vb}: diff={obs:+.4f}, 95% CI [{np.percentile(diffs,2.5):+.4f}, {np.percentile(diffs,97.5):+.4f}], p_boot={p_two:.4f}")

    # 2. Tabel Utama rem15 (Control v3, Tahap 2 v1, & Tahap 3 gerbang terkunci v3)
    t2_lookup = df_t2.set_index(["chapter", "kalimat"]).to_dict("index")
    oa_lookup = df_oa.set_index(["chapter", "kalimat"]).to_dict("index")
    ctrl_lookup = df_ctrl.set_index(["chapter", "kalimat"]).to_dict("index")

    def enriched_items(vname: str, c: str) -> list[dict]:
        if vname == "control_v3_rerank":
            res = []
            for x in meta_oa["variants"][vname][c]:
                sc = ctrl_lookup.get((c, x["kalimat"]), oa_lookup[(c, x["kalimat"])])
                res.append({**x, **sc, "pos": 0, "has_ilhaeng": "일행" in x["kalimat"]})
            return res
        pos_key = "pos_beam0" if vname == "v6_atomik_beam0" else "pos_v1rerank"
        res = []
        for x in meta_t2["variants"][vname][c]:
            sc = t2_lookup[(c, x["kalimat"])]
            res.append({**x, **sc, "pos": int(sc[pos_key])})
        return res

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
        elif vname in ("v6_atomik_beam0", "v6_atomik_v1rerank"):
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
            if gname == "+ v5 + v3(tau_std)+fb2":
                kept = [x for x in valid_v5 if x["v3_win"] >= tau_std]
                if len(kept) < 2 and len(valid_v5) > len(kept):
                    top_set = {x["kalimat"] for x in sorted(valid_v5, key=lambda z: z["v3_win"], reverse=True)[:2]}
                    kept = [x for x in valid_v5 if (x in kept) or (x["kalimat"] in top_set)]
                return kept
            if gname == "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2":
                pool = [x for x in valid_v5 if x["pos"] <= 1 and not x["has_ilhaeng"]]
                kept = [x for x in pool if x["v3_win"] >= tau_std]
                if len(kept) < 2 and len(pool) > len(kept):
                    top_set = {x["kalimat"] for x in sorted(pool, key=lambda z: z["v3_win"], reverse=True)[:2]}
                    kept = [x for x in pool if (x in kept) or (x["kalimat"] in top_set)]
                return kept
            if gname == "+ v5 + v3(tau_strict)":
                return [x for x in valid_v5 if x["v3_win"] >= tau_strict]
            if gname == "+ v5 + pos<=1 + no_ilhaeng + v3(tau_strict)":
                return [x for x in valid_v5 if x["pos"] <= 1 and not x["has_ilhaeng"] and x["v3_win"] >= tau_strict]
            if gname == "+ v5 + v3_and_v1":
                return [x for x in valid_v5 if x["v3_win"] >= tau_std and x["v1_unit"] >= 0.95 and x["verif_any"]]
        raise ValueError((vname, gname))

    CONFIGS = [
        ("control_v3_rerank", "semua"),
        ("control_v3_rerank", "+ v1(0.97)+fb2"),
        ("control_v3_rerank", "+ rag_strict"),
        ("v6_atomik_beam0", "semua"),
        ("v6_atomik_beam0", "+ v5+v1(0.97)+fb2"),
        ("v6_atomik_beam0", "+ v5 + v3(tau_std)+fb2"),
        ("v6_atomik_beam0", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2"),
        ("v6_atomik_beam0", "+ v5 + v3(tau_strict)"),
        ("v6_atomik_beam0", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_strict)"),
        ("v6_atomik_beam0", "+ v5 + v3_and_v1"),
        ("v6_atomik_v1rerank", "semua"),
        ("v6_atomik_v1rerank", "+ v5"),
        ("v6_atomik_v1rerank", "+ v5+v1(0.97)+fb2"),
        ("v6_atomik_v1rerank", "+ v5+v1_unit(0.96)+verif"),
        ("v6_atomik_v1rerank", "+ v5 + v3(tau_std)+fb2"),
        ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2"),
        ("v6_atomik_v1rerank", "+ v5 + v3(tau_strict)"),
        ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_strict)"),
        ("v6_atomik_v1rerank", "+ v5 + v3_and_v1"),
    ]

    rng_moe = np.random.default_rng(20261127)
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
        if k_ne >= 2:
            sd_ch = float(np.nanstd(by_ch_mean, ddof=1))
            moe_t = float(student_t.ppf(0.975, df=k_ne - 1)) * sd_ch / np.sqrt(k_ne)
        else:
            sd_ch, moe_t = np.nan, np.nan
        sums_b = by_ch_sum[BOOT_CH_IDX].sum(axis=1)
        ns_b = by_ch_n[BOOT_CH_IDX].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            micro_b = np.where(ns_b > 0, sums_b / ns_b, np.nan)
            macro_b = np.nanmean(by_ch_mean[BOOT_CH_IDX], axis=1)
        mi_ok = micro_b[~np.isnan(micro_b)]
        ma_ok = macro_b[~np.isnan(macro_b)]
        mi_lo, mi_hi = np.percentile(mi_ok, [2.5, 97.5])
        ma_lo, ma_hi = np.percentile(ma_ok, [2.5, 97.5])
        return {
            "sd_ch": sd_ch,
            "moe95_macro_t": moe_t,
            "ci95_micro_lo": float(mi_lo),
            "ci95_micro_hi": float(mi_hi),
            "moe95_micro_boot": float((mi_hi - mi_lo) / 2.0),
            "ci95_macro_lo": float(ma_lo),
            "ci95_macro_hi": float(ma_hi),
            "moe95_macro_boot": float((ma_hi - ma_lo) / 2.0),
        }

    cfg_cache: dict[tuple[str, str], pd.DataFrame] = {}
    main_rows = []
    for vname, gname in CONFIGS:
        rows_c = []
        for c in REM15:
            for x in select_cfg(vname, gname, enriched_items(vname, c)):
                rows_c.append(
                    {
                        "chapter": c,
                        "kalimat": x["kalimat"],
                        "penilaian": x["penilaian"],
                        "skor": float(x["skor"]),
                        "jenis": x["jenis"],
                        "compound": is_compound_sent(x["kalimat"]),
                    }
                )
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
                "metode": vname,
                "saring": gname,
                "n": n,
                "kal_per_ch": float(n / 15.0),
                "min_kal_ch": int(ch_counts.min()),
                "max_kal_ch": int(ch_counts.max()),
                "zero_ch": zero_ch,
                "nonempty_ch": 15 - zero_ch,
                "skor_fakta": float(df_c["skor"].mean()),
                "skor_fakta_ch": float(ch_scores.mean()),
                "skor_fakta_ch15_zero0": float(ch_scores.reindex(REM15, fill_value=0.0).mean()),
                **moe,
                "benar_per_ch": float((df_c["penilaian"] == "Benar").sum() / 15.0),
                "sebagian_per_ch": float((df_c["penilaian"] == "Sebagian salah").sum() / 15.0),
                "salah_per_ch": float((df_c["penilaian"] == "Salah").sum() / 15.0),
                "benar_pct": float((df_c["penilaian"] == "Benar").mean()),
                "sebagian_pct": float((df_c["penilaian"] == "Sebagian salah").mean()),
                "salah_pct": float(df_c["penilaian"].isin(["Salah", "Tak bermakna"]).mean()),
                "tokoh_tertukar_pct": float((df_c["jenis"] == "Tokoh tertukar").mean()),
                "nama_tidak_dikenal_pct": float((df_c["jenis"] == "Nama tidak dikenal").mean()),
                "kejadian_dikarang_pct": float((df_c["jenis"] == "Kejadian dikarang").mean()),
                "hubungan_salah_pct": float((df_c["jenis"] == "Hubungan/alasan salah").mean()),
                "format_rusak_pct": float((df_c["jenis"] == "Format rusak").mean()),
                "compound_pct": float(df_c["compound"].mean()),
            }
        )

    df_main = pd.DataFrame(main_rows)
    df_main.round(4).to_csv(OUT_DIR / "hasil_tahap3_15ch.csv", index=False, encoding="utf-8-sig")

    print("\n=== TABEL UTAMA rem15 TAHAP 3 (GERBANG TERKUNCI DARI VAL_UJI_10) ===", flush=True)
    cols_show = [
        "metode", "saring", "n", "kal_per_ch", "zero_ch", "skor_fakta", "moe95_micro_boot",
        "skor_fakta_ch", "moe95_macro_t", "benar_per_ch", "benar_pct", "sebagian_pct",
        "salah_pct", "tokoh_tertukar_pct", "compound_pct",
    ]
    print(df_main[cols_show].round(4).to_string(index=False), flush=True)

    # 3. Uji statistik berpasangan (t3_vs_control & t3_vs_t2)
    def per_ch_vec(sub: pd.DataFrame, fn) -> np.ndarray:
        if sub.empty:
            return np.array([fn(sub) for _ in REM15], dtype=float)
        return np.array([fn(sub[sub["chapter"] == c]) for c in REM15], dtype=float)

    def holm_bonferroni(df_u: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
        df_u = df_u.copy()
        df_u["p_holm"] = np.nan
        for _, idx in df_u.groupby(group_cols).groups.items():
            sub = df_u.loc[idx].dropna(subset=["p_wilcoxon"]).sort_values("p_wilcoxon")
            m = len(sub)
            maks = 0.0
            for r, i in enumerate(sub.index):
                maks = max(maks, min(1.0, (m - r) * float(df_u.loc[i, "p_wilcoxon"])))
                df_u.loc[i, "p_holm"] = maks
        return df_u

    METRICS_STAT = [
        ("skor_fakta", lambda x: float(x["skor"].mean()) if len(x) else np.nan),
        ("benar_per_ch", lambda x: float((x["penilaian"] == "Benar").sum())),
        ("salah_pct", lambda x: float((x["penilaian"] == "Salah").mean()) if len(x) else np.nan),
        ("tokoh_tertukar_pct", lambda x: float((x["jenis"] == "Tokoh tertukar").mean()) if len(x) else np.nan),
    ]
    COMPARISONS = [
        ("t3_vs_control", ("v6_atomik_v1rerank", "+ v5 + v3(tau_std)+fb2"), ("control_v3_rerank", "+ v1(0.97)+fb2")),
        ("t3_vs_control", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2"), ("control_v3_rerank", "+ v1(0.97)+fb2")),
        ("t3_vs_control", ("v6_atomik_beam0", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2"), ("control_v3_rerank", "+ v1(0.97)+fb2")),
        ("t3_vs_control", ("v6_atomik_v1rerank", "+ v5 + v3(tau_strict)"), ("control_v3_rerank", "+ rag_strict")),
        ("t3_vs_control", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_strict)"), ("control_v3_rerank", "+ rag_strict")),
        ("t3_vs_control", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_strict)"), ("control_v3_rerank", "+ v1(0.97)+fb2")),
        ("t3_vs_control", ("v6_atomik_v1rerank", "+ v5 + v3_and_v1"), ("control_v3_rerank", "+ rag_strict")),
        ("t3_vs_t2", ("v6_atomik_v1rerank", "+ v5 + v3(tau_std)+fb2"), ("v6_atomik_v1rerank", "+ v5+v1(0.97)+fb2")),
        ("t3_vs_t2", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2"), ("v6_atomik_v1rerank", "+ v5+v1(0.97)+fb2")),
        ("t3_vs_t2", ("v6_atomik_beam0", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2"), ("v6_atomik_beam0", "+ v5+v1(0.97)+fb2")),
        ("t3_vs_t2", ("v6_atomik_v1rerank", "+ v5 + v3(tau_strict)"), ("v6_atomik_v1rerank", "+ v5+v1_unit(0.96)+verif")),
        ("t3_vs_t2", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_strict)"), ("v6_atomik_v1rerank", "+ v5+v1_unit(0.96)+verif")),
        ("t3_vs_t2", ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2"), ("v6_atomik_v1rerank", "+ v5 + v3(tau_std)+fb2")),
    ]

    rng_stat = np.random.default_rng(20261127)
    stat_rows = []
    for kel, key_a, key_b in COMPARISONS:
        df_a, df_b = cfg_cache[key_a], cfg_cache[key_b]
        for nm, fn in METRICS_STAT:
            A, B = per_ch_vec(df_a, fn), per_ch_vec(df_b, fn)
            m = ~np.isnan(A) & ~np.isnan(B)
            d = (A - B)[m]
            if len(d) == 0:
                continue
            bs = np.array([d[rng_stat.integers(0, len(d), len(d))].mean() for _ in range(5000)])
            p = float(wilcoxon(A[m], B[m]).pvalue) if len(d) >= 5 and (d != 0).any() else 1.0
            stat_rows.append(
                {
                    "kelompok": kel,
                    "metode_a": key_a[0],
                    "saring_a": key_a[1],
                    "metode_b": key_b[0],
                    "saring_b": key_b[1],
                    "ukuran": nm,
                    "n_ch": int(m.sum()),
                    "rata_a": float(A[m].mean()),
                    "rata_b": float(B[m].mean()),
                    "selisih": float(d.mean()),
                    "ci_bawah": float(np.percentile(bs, 2.5)),
                    "ci_atas": float(np.percentile(bs, 97.5)),
                    "menang_a": int((d > 0).sum()),
                    "kalah_a": int((d < 0).sum()),
                    "seri": int((d == 0).sum()),
                    "p_wilcoxon": p,
                }
            )
    df_stat = holm_bonferroni(pd.DataFrame(stat_rows), ["kelompok", "ukuran"])
    df_stat.round(4).to_csv(OUT_DIR / "uji_statistik_tahap3.csv", index=False, encoding="utf-8-sig")
    print("\n=== UJI STATISTIK BERPASANGAN TAHAP 3 ===", flush=True)
    print(df_stat[df_stat["ukuran"].isin(["skor_fakta", "tokoh_tertukar_pct", "benar_per_ch"])].round(4).to_string(index=False), flush=True)

    # 4. Audit khusus 18 High-Confidence False Positives v1 dari Tahap 2
    hc_fp = df_t2[df_t2["lolos_v5"] & df_t2["verif_any"] & (df_t2["v1_cl"] >= 0.97) & (df_t2["skor"] < 1.0)].copy()
    hc_fp["tolak_tau_std"] = hc_fp["v3_win"] < tau_std
    hc_fp["tolak_tau_strict"] = hc_fp["v3_win"] < tau_strict
    hc_fp[["id", "chapter", "penilaian", "jenis", "v1_cl", "v1_unit", "v3_rob_syn_oof", "v3_rob_full", "v3_rob_focused", "v3_mdeb_focused", "v3_ens_foc", "v3_ens_all", "v3_ens_rob", "v3_win", "tolak_tau_std", "tolak_tau_strict", "pos_v1rerank", "has_ilhaeng", "kalimat", "catatan"]].round(4).to_csv(
        OUT_DIR / "audit_fp_v1_18.csv", index=False, encoding="utf-8-sig"
    )
    print(f"\n=== AUDIT 18 HIGH-CONFIDENCE FP v1 TAHAP 2 ===", flush=True)
    print(f"Total FP v1={len(hc_fp)} | ditolak tau_std={int(hc_fp['tolak_tau_std'].sum())}/{len(hc_fp)} | ditolak tau_strict={int(hc_fp['tolak_tau_strict'].sum())}/{len(hc_fp)}", flush=True)

    # 5. Kurva diagnostik presisi-cakupan v3 (eksplisit post-hoc diagnostik)
    diag_rows = []
    for sub_nm, base_filter in [
        ("v1rerank_v5", lambda r: r["in_v1rerank"] == 1 and r["lolos_v5"]),
        ("v1rerank_v5_pos1_noilh", lambda r: r["in_v1rerank"] == 1 and r["lolos_v5"] and r["pos_v1rerank"] <= 1 and not r["has_ilhaeng"]),
    ]:
        pool_rows = df_t2[df_t2.apply(base_filter, axis=1)]
        qs = np.unique(np.round(np.quantile(pool_rows["v3_win"], [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85]), 4))
        for thr in qs:
            sub = pool_rows[pool_rows["v3_win"] >= thr]
            if len(sub) == 0:
                continue
            diag_rows.append(
                {
                    "pool": sub_nm,
                    "thr": float(thr),
                    "n": len(sub),
                    "kal_per_ch": round(len(sub) / 15.0, 2),
                    "nonempty_ch": int(sub["chapter"].nunique()),
                    "skor_fakta": round(float(sub["skor"].mean()), 4),
                    "benar_pct": round(float((sub["penilaian"] == "Benar").mean()), 4),
                    "salah_pct": round(float((sub["penilaian"] == "Salah").mean()), 4),
                    "tokoh_pct": round(float((sub["jenis"] == "Tokoh tertukar").mean()), 4),
                }
            )
    pd.DataFrame(diag_rows).to_csv(OUT_DIR / "kurva_diagnostik_v3.csv", index=False, encoding="utf-8-sig")

    # 6. Perbandingan berdampingan ch173 (perbandingan_ch173_t3.csv)
    rows_173 = []
    for vname, gname in [
        ("control_v3_rerank", "+ v1(0.97)+fb2"),
        ("control_v3_rerank", "+ rag_strict"),
        ("v6_atomik_v1rerank", "+ v5+v1(0.97)+fb2"),
        ("v6_atomik_v1rerank", "+ v5 + v3(tau_std)+fb2"),
        ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_std)+fb2"),
        ("v6_atomik_v1rerank", "+ v5 + v3(tau_strict)"),
        ("v6_atomik_v1rerank", "+ v5 + pos<=1 + no_ilhaeng + v3(tau_strict)"),
    ]:
        kept173 = select_cfg(vname, gname, enriched_items(vname, "ch173"))
        for x in kept173:
            rows_173.append(
                {
                    "metode": vname,
                    "saring": gname,
                    "id": x["id"],
                    "penilaian": x["penilaian"],
                    "skor": x["skor"],
                    "jenis": x["jenis"],
                    "pos": x["pos"],
                    "v1_unit": round(float(x["v1_unit"]), 4),
                    "v3_win": round(float(x["v3_win"]), 4),
                    "v3_rob_full": round(float(x["v3_rob_full"]), 4),
                    "v3_rob_focused": round(float(x["v3_rob_focused"]), 4),
                    "v3_mdeb_focused": round(float(x["v3_mdeb_focused"]), 4),
                    "v3_ens_foc": round(float(x["v3_ens_foc"]), 4),
                    "kalimat": x["kalimat"],
                    "catatan": x["catatan"],
                }
            )
    pd.DataFrame(rows_173).to_csv(OUT_DIR / "perbandingan_ch173_t3.csv", index=False, encoding="utf-8-sig")
    print("\nSELESAI evaluasi_tahap3.py!", flush=True)


if __name__ == "__main__":
    main()