"""evaluasi_tahap6b.py — Tahap 6B Langkah 4:
--tahap siapkan    : Benchmark VAL_CHS (v6, v8L, v9L, Dual-Dialog, Tri-Gen) -> benchmark_gen_val_chs_t6b.csv,
                     skor seluruh pasangan ternormalisasi -> scores_cache_t6b.json,
                     bangun 5 varian terkunci Tahap 6B di REM15 -> variants_rem15_t6b.json,
                     dan tulis HANYA buta_t6b/lembar.csv (20 jangkar + kalimat baru tanpa kunci.csv).
--tahap finalisasi : Verifikasi 20 jangkar -> kunci.csv + kalimat_dinilai_t6b_15ch.csv + audit_jangkar_t6b.csv
                     + hasil_akhir_rem15_t6b.csv + per_chapter_macro_t6b.csv + uji_statistik_akhir_t6b.csv + perbandingan_ch173_t6b.csv.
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
from sklearn.metrics import cohen_kappa_score
import torch
from transformers import PreTrainedTokenizerFast

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_KB6 = _load_mod("_t6be_kb6", Path(__file__).resolve().parent / "kunci_kebijakan_t6b.py")
_PV6B = _KB6._PV6B
_LM6 = _KB6._LM6
_LM5 = _KB6._LM5
_SD5 = _KB6._SD5
_LM4 = _KB6._LM4
_SD3 = _KB6._SD3
_FOC3 = _KB6._FOC3
_M3 = _KB6._M3
_IV6 = _KB6._IV6
_U4 = _KB6._U4
_EV3 = _KB6._EV3
_EV4 = _load_mod("_t6be_ev4", ROOT / "evaluasi_manusia/opsi_c_tahap4/evaluasi_tahap4.py")
_EV5 = _load_mod("_t6be_ev5", ROOT / "evaluasi_manusia/opsi_c_tahap5/evaluasi_tahap5.py")

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap6")
OUT_DIR.mkdir(parents=True, exist_ok=True)
BUTA6B = OUT_DIR / "buta_t6b"
BUTA6B.mkdir(parents=True, exist_ok=True)

T5_BASE = Path("evaluasi_manusia/opsi_c_tahap5")
T4_BASE = Path("evaluasi_manusia/opsi_c_tahap4")
T3_BASE = Path("evaluasi_manusia/opsi_c_tahap3")
T2_BASE = Path("evaluasi_manusia/opsi_c_tahap2")
OA_BASE = Path("evaluasi_manusia/uji_opsi_a_15ch")

ST_NAME = _KB6.ST_NAME
DEV = _KB6.DEV
SKOR_MAP = {"Benar": 1.0, "Sebagian salah": 0.5, "Salah": 0.0, "Tak bermakna": 0.0}
REM15 = sorted(_SD5.REM15)
VAL_CHS = sorted(_SD5.VAL_CHS)


def load_existing_grade_map_v6b() -> tuple[dict[tuple[str, str], dict], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_t2_raw, df_oa, df_ctrl_raw = _EV5.load_t2_and_ctrl()
    df_t5_raw = pd.read_csv(T5_BASE / "buta_t5/kalimat_dinilai_t5_15ch.csv", dtype=str, encoding="utf-8-sig").fillna("")
    df_t5_raw["skor"] = df_t5_raw["skor"].astype(float)
    df_t6_raw = pd.read_csv(OUT_DIR / "buta_t6/kalimat_dinilai_t6_15ch.csv", dtype=str, encoding="utf-8-sig").fillna("")
    df_t6_raw["skor"] = df_t6_raw["skor"].astype(float)

    grade_map: dict[tuple[str, str], dict] = {}
    sources = [
        df_oa,
        df_t2_raw,
        df_t5_raw[df_t5_raw["is_anchor"].astype(str) == "0"],
        df_t6_raw[df_t6_raw["is_anchor"].astype(str) == "0"],
    ]
    for src_df in sources:
        for _, r in src_df.iterrows():
            grade_map[(str(r["chapter"]), str(r["kalimat"]))] = {
                "penilaian": str(r["penilaian"]), "skor": float(r["skor"]),
                "jenis": str(r["jenis"]), "catatan": str(r["catatan"]),
            }

    # Tambahkan alias ternormalisasi tanpa menimpa kunci eksak
    exact_items = list(grade_map.items())
    for (c, kal), info in exact_items:
        kn = _PV6B.normalisasi_partikel_tokoh_v6b(kal)
        if kn and (c, kn) not in grade_map:
            grade_map[(c, kn)] = dict(info)

    return grade_map, df_t2_raw, df_oa, df_ctrl_raw


def score_all_records_t6b(
    uniq_records: list[tuple[str, int, str]],
    units_map: dict[str, list[str]],
    cfg6b: dict,
    enc,
) -> dict[str, dict[str, float]]:
    sc_p6b = OUT_DIR / "scores_cache_t6b.json"
    out_lut: dict[str, dict[str, float]] = json.loads(sc_p6b.read_text(encoding="utf-8")) if sc_p6b.exists() else {}

    for cp in (T5_BASE / "scores_cache_t5.json", OUT_DIR / "scores_cache_t6.json", OUT_DIR / "val_chs_scores_t6b.json"):
        if cp.exists():
            sub_c = json.loads(cp.read_text(encoding="utf-8"))
            for k, v in sub_c.items():
                if k not in out_lut:
                    out_lut[k] = dict(v)
                else:
                    merged = dict(v)
                    merged.update(out_lut[k])
                    out_lut[k] = merged

    winner_nli = str(cfg6b["winner_nli"])
    need_models = {m for enm in ("v5_super_ens", winner_nli) for m, _ in cfg6b["ensembles"][enm]}
    need_models.add("v1_unit_m")

    model_defs = [
        ("v5_mdeb_2m7", _KB6.MOD_V5_MDEB, cfg6b["models"]["v5_mdeb_2m7"], True),
        ("v5_bge_m3", _KB6.MOD_V5_BGE, cfg6b["models"]["v5_bge_m3"], True),
        ("v4_mdeb_2m7", _KB6.MOD_V4_MDEB, cfg6b["models"]["v4_mdeb_2m7"], False),
        ("v4_bge_m3", _KB6.MOD_V4_BGE, cfg6b["models"]["v4_bge_m3"], False),
        ("v3_rob_focused", _KB6.MOD_V3_ROB, cfg6b["models"]["v3_rob_focused"], False),
        ("v3_mdeb_focused", _KB6.MOD_V3_MDEB, cfg6b["models"]["v3_mdeb_focused"], False),
        ("v1_unit_m", _KB6.MOD_V1, {"max_length": 320, "max_prem_toks": 260, "temperature": 1.0}, False),
    ]

    emb_cache: dict[str, np.ndarray] = {}
    for m_nm, m_dir, cal, is_ord3 in model_defs:
        if m_nm not in need_models:
            continue
        miss = [r for r in uniq_records if m_nm not in out_lut.get(f"{r[0]}||{r[1]}||{r[2]}", {})]
        if not miss:
            continue
        print(f"  Menyekor {len(miss)} pasangan dengan {m_nm}...", flush=True)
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
            out_lut.setdefault(f"{c}||{uno}||{kal}", {})[m_nm] = round(float(val), 6)
        del mdl
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()

    for c, uno, kal in uniq_records:
        row = out_lut[f"{c}||{uno}||{kal}"]
        for enm in ("v5_super_ens", winner_nli):
            w_list = cfg6b["ensembles"][enm]
            agg = sum(float(w) * float(row[m]) for m, w in w_list)
            w_sum = sum(float(w) for _, w in w_list)
            row[enm] = round(agg / max(1e-9, w_sum), 6)

    sc_p6b.write_text(json.dumps(out_lut, ensure_ascii=False), encoding="utf-8")
    return out_lut


def build_lembar_kunci_deterministic_v6b(
    df_t2: pd.DataFrame,
    grade_map: dict[tuple[str, str], dict],
    variants_rem15: dict,
) -> tuple[list[dict], list[dict]]:
    cand_new_by_ch: dict[str, dict[str, set[str]]] = {c: {} for c in REM15}
    all_t6b_keys: set[tuple[str, str]] = set()
    for vnm in variants_rem15:
        for c in REM15:
            for x in variants_rem15[vnm][c]:
                kal = str(x["kalimat"])
                all_t6b_keys.add((c, kal))
                if (c, kal) not in grade_map:
                    cand_new_by_ch[c].setdefault(kal, set()).add(vnm)

    n_new = sum(len(v) for v in cand_new_by_ch.values())
    if n_new == 0:
        return [], []

    # 20 jangkar kalibrasi buta_t2 (7 Benar, 7 Sebagian salah, 6 Salah) terstratifikasi & tak bertumpukan
    rng_a = np.random.default_rng(20261207)
    sel_anc, used_v = [], {"Benar": set(), "Sebagian salah": set(), "Salah": set()}
    anc_cand = df_t2[
        ~df_t2.apply(
            lambda r: (str(r["chapter"]), str(r["kalimat"])) in all_t6b_keys
            or (str(r["chapter"]), _PV6B.normalisasi_partikel_tokoh_v6b(str(r["kalimat"]))) in all_t6b_keys,
            axis=1,
        )
    ].copy()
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

    rng_sh = random.Random(20261207)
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


def _build_single_gen_t6b_rem15(
    c: str,
    unit_recs: list[dict],
    gen_name: str,
    sc_lut: dict[str, dict[str, float]],
    winner_nli: str,
    tau_std: float,
    pv6b,
    ch_ctx: dict,
    unit_dfs: dict[tuple[str, int], object],
) -> list[dict]:
    seen_g = set()
    cands: list[dict] = []
    fb_cands: list[dict] = []
    for ur in unit_recs:
        uno = int(ur["unit"])
        u_df = unit_dfs[(c, uno)]
        sd, bi = _PV6B.pick_beam_for_gen_v6b(gen_name, ur["beams"], seen_g, c, uno, sc_lut, pv6b, ch_ctx, u_df=u_df)
        for pos, sn in enumerate(sd):
            seen_g.add(_U4._norm_cmp(sn))
            lo6b, _, va6b, _ = pv6b.cek_satu_v6b(sn, ch_ctx, u_df=u_df)
            if not lo6b:
                continue
            ds = sc_lut[f"{c}||{uno}||{sn}"]
            item = {
                "chapter": c, "unit": uno, "pos": pos, "beam_idx": bi, "gen": gen_name,
                "kalimat": sn, "s_nli": float(ds[winner_nli]),
                "v5_win": float(ds["v5_super_ens"]), "v1_unit": float(ds["v1_unit_m"]),
                "verif_any": bool(va6b), "has_ilhaeng": "일행" in sn,
                "is_compound": _EV3.is_compound_sent(sn),
            }
            fb_cands.append(item)
            if pos <= 1 and not item["has_ilhaeng"]:
                cands.append(item)

    kept = [x for x in cands if x["s_nli"] >= tau_std]
    if not kept:
        pool_r = cands if cands else fb_cands
        if pool_r:
            kept = [max(pool_r, key=lambda z: (z["s_nli"], -z["unit"], -z["pos"]))]
    return kept


def cmd_siapkan():
    t0 = time.time()
    cfg6b = json.loads((OUT_DIR / "config_terkunci_t6b.json").read_text(encoding="utf-8"))
    assert not cfg6b.get("replan_triggered", False)
    winner_nli = str(cfg6b["winner_nli"])
    tau_std = float(cfg6b["tau_std"])
    gen_shifts = dict(cfg6b["gen_shifts"])
    pol_bal = dict(cfg6b["consensus_balanced"])
    pol_hp = dict(cfg6b["consensus_high_prec"])
    pol_hyb = dict(cfg6b["v9_primary_hybrid"])
    print(f"Konfigurasi T6B: winner_nli={winner_nli}, tau_std={tau_std:.4f}, gen_shifts={gen_shifts}", flush=True)

    df_dialog = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df_dialog["teks"] = df_dialog["teks"].astype(str).str.replace("\n", " ")
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_U4.KB_MODEL, "tokenizer.json", local_files_only=True))
    tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")

    st = SentenceTransformer(ST_NAME, device=DEV, local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    pv6b = _PV6B.PenyaringV6b(tokoh["pembicara"].tolist(), enc)

    units_map: dict[str, list[str]] = {}
    unit_dfs_all: dict[tuple[str, int], pd.DataFrame] = {}
    ch_ctx_all: dict[str, dict] = {}
    for c in sorted(set(REM15) | set(VAL_CHS)):
        d_ch = df_dialog[df_dialog["chapter"] == c]
        ch_ctx_all[c] = pv6b.prepare_chapter(d_ch)
        U = adegan.unit_chapter(d_ch, tok_seg)
        for ui, u_df in enumerate(U, 1):
            units_map[f"{c}::u{ui}"] = _IV6.format_unit_v6_lines(u_df, include_header=True)
            unit_dfs_all[(c, ui)] = u_df

    grade_map, df_t2_raw, _, _ = load_existing_grade_map_v6b()
    kand_t2 = json.loads((T2_BASE / "kandidat_t2_15ch.json").read_text(encoding="utf-8"))
    meta_t2 = json.loads((T2_BASE / "meta_t2_15ch.json").read_text(encoding="utf-8"))
    kand_t5 = json.loads((T5_BASE / "kandidat_t5_15ch.json").read_text(encoding="utf-8"))
    kand_v9 = json.loads((OUT_DIR / "kandidat_v9_rem15_t6b.json").read_text(encoding="utf-8"))

    R_at = pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")
    val_chs_units = [
        {"chapter": str(c), "unit": int(r.unit), "gold": _PV6B.SPLIT(str(r.ringkasan_ko))}
        for c, g in R_at.groupby("chapter", sort=False)
        if c in set(VAL_CHS)
        for r in g.itertuples()
    ]
    assert len(val_chs_units) == 63
    vb_t5 = json.loads((T5_BASE / "val_chs_beams_t5.json").read_text(encoding="utf-8"))
    vb_v9 = json.loads((OUT_DIR / "val_chs_beams_v9_t6b.json").read_text(encoding="utf-8"))["v9L_6b"]

    uniq_records: list[tuple[str, int, str]] = []
    seen_recs: set[tuple[str, int, str]] = set()

    def _reg(c: str, uno: int, raw_s: str):
        sn = _PV6B.normalisasi_partikel_tokoh_v6b(raw_s)
        if not sn:
            return
        k = (str(c), int(uno), sn)
        if k not in seen_recs:
            seen_recs.add(k)
            uniq_records.append(k)

    unit_pos_map = _EV3.map_t2_items_to_units_and_pos(kand_t2, meta_t2, REM15)
    for _, r in df_t2_raw.iterrows():
        c, kal = str(r["chapter"]), str(r["kalimat"])
        ref_i = unit_pos_map.get(("v6_atomik_v1rerank", c, kal)) or unit_pos_map.get(("v6_atomik_beam0", c, kal))
        _reg(c, int(ref_i["unit"]), kal)
    for ui, ur in enumerate(val_chs_units):
        for pk in ("v6_6b", "v7L_6b", "v8L_12b"):
            for bm in vb_t5[pk][ui]:
                for s in bm:
                    _reg(ur["chapter"], ur["unit"], s)
        for bm in vb_v9[ui]:
            for s in bm:
                _reg(ur["chapter"], ur["unit"], s)
    for ur in kand_t2 + kand_t5 + kand_v9:
        for bm in ur["beams"]:
            for s in bm:
                _reg(ur["chapter"], int(ur["unit"]), s)

    print(f"\n=== SKORING TERPADU T6B PADA {len(uniq_records)} PASANGAN UNIK TERNORMALISASI ===", flush=True)
    sc_lut = score_all_records_t6b(uniq_records, units_map, cfg6b, enc)

    # ================= Benchmark Generasi & Konsensus di VAL_CHS (63 Unit) =================
    val_unit_entries_by_ch = {c: [] for c in VAL_CHS}
    for ui, ur in enumerate(val_chs_units):
        c, uno = ur["chapter"], int(ur["unit"])
        val_unit_entries_by_ch[c].append(
            {
                "unit": uno,
                "u_df": unit_dfs_all[(c, uno)],
                "gold": ur["gold"],
                "beams_by_gen": {"v6": vb_t5["v6_6b"][ui], "v8L": vb_t5["v8L_12b"][ui], "v9L": vb_v9[ui]},
            }
        )

    gold_by_cu = {(ur["chapter"], int(ur["unit"])): ur["gold"] for ur in val_chs_units}

    def _eval_val_chs_rows(m_lbl: str, mode_lbl: str, items_by_ch: dict[str, list[dict]], tot_gen_s: int | None = None) -> dict:
        all_it = [x for c in VAL_CHS for x in items_by_ch[c]]
        n_sel = len(all_it)
        ok_n = sum(1 for x in all_it if pv6b.cek_satu_v6b(x["kalimat"], ch_ctx_all[x["chapter"]], u_df=unit_dfs_all[(x["chapter"], int(x["unit"]))])[0])
        comp_n = sum(1 for x in all_it if _EV3.is_compound_sent(x["kalimat"]))
        sims_g, rou_g, nli_vals = [], [], []
        ch_proxy = []
        subj_m = 0
        for c in VAL_CHS:
            ch_vals = []
            for x in items_by_ch[c]:
                gold = gold_by_cu[(c, int(x["unit"]))]
                eg = enc(gold)
                es = enc([x["kalimat"]])[0]
                ss = eg @ es
                j = int(np.argmax(ss))
                sims_g.append(float(ss[j]))
                rou_g.append(_EV4.char_rouge_l_f1(x["kalimat"], gold[j]))
                ps = _M3.parse_sent_sig(x["kalimat"])
                gs = _M3.parse_sent_sig(gold[j])
                subj_ok = bool(ps.get("subj") and ps["subj"] == gs.get("subj"))
                if subj_ok:
                    subj_m += 1
                rec_g, rec_s = gs.get("recip", ""), ps.get("recip", "")
                rec_ok = (not rec_s) or (not rec_g) or (rec_s == rec_g)
                fp = 1.0 if (ss[j] >= 0.66 and subj_ok and rec_ok) else (0.5 if (ss[j] >= 0.56 and subj_ok) else 0.0)
                ch_vals.append(fp)
                nli_vals.append(float(x["s_nli"]))
            ch_proxy.append(float(np.mean(ch_vals)) if ch_vals else 0.0)
        ne = sum(1 for c in VAL_CHS if items_by_ch[c])
        flat_f = []
        for c in VAL_CHS:
            for x in items_by_ch[c]:
                gold = gold_by_cu[(c, int(x["unit"]))]
                ss = enc(gold) @ enc([x["kalimat"]])[0]
                j = int(np.argmax(ss))
                ps, gs = _M3.parse_sent_sig(x["kalimat"]), _M3.parse_sent_sig(gold[j])
                subj_ok = bool(ps.get("subj") and ps["subj"] == gs.get("subj"))
                rec_g, rec_s = gs.get("recip", ""), ps.get("recip", "")
                rec_ok = (not rec_s) or (not rec_g) or (rec_s == rec_g)
                flat_f.append(1.0 if (ss[j] >= 0.66 and subj_ok and rec_ok) else (0.5 if (ss[j] >= 0.56 and subj_ok) else 0.0))
        micro_p = float(np.mean(flat_f)) if flat_f else 0.0
        return {
            "generator": m_lbl, "seleksi": mode_lbl, "n": n_sel, "kal_per_unit": round(n_sel / 63.0, 3),
            "lolos_v6b_pct": round(ok_n / max(1, n_sel), 4), "compound_pct": round(comp_n / max(1, n_sel), 4),
            "exact_subj_match_pct": round(subj_m / max(1, n_sel), 4), "sim_gold": round(float(np.mean(sims_g)) if sims_g else 0.0, 4),
            "rouge_l_f1": round(float(np.mean(rou_g)) if rou_g else 0.0, 4), "mean_nli_win": round(float(np.mean(nli_vals)) if nli_vals else 0.0, 4),
            "ch_nonempty": ne, "macro0_proxy": round(float(np.mean(ch_proxy)), 4), "micro_proxy": round(micro_p, 4),
        }

    val_bench_rows = []
    for g_nm, g_lbl, m_lbl in [
        ("v6", "T5-v6-Base", "v1_rerank_v6b+tau_std"),
        ("v8L", "T5-v8-Large-DPO", "beam0_clean_v6b+tau_std"),
        ("v9L", "T5-v9-Colloq-Large", "beam0_clean_v6b+tau_std"),
    ]:
        items_ch = {}
        for c in VAL_CHS:
            u_recs = [{"unit": x["unit"], "beams": x["beams_by_gen"][g_nm]} for x in val_unit_entries_by_ch[c]]
            items_ch[c] = _build_single_gen_t6b_rem15(c, u_recs, g_nm, sc_lut, winner_nli, tau_std, pv6b, ch_ctx_all[c], unit_dfs_all)
        val_bench_rows.append(_eval_val_chs_rows(g_lbl, m_lbl, items_ch))

    hyb_val_ch = {}
    for c in VAL_CHS:
        cands, pools, fb = _PV6B.extract_unit_candidates_v6b(c, val_unit_entries_by_ch[c], ["v6", "v9L", "v8L"], sc_lut, winner_nli, pv6b, ch_ctx_all[c], unit_dfs_all)
        hyb_val_ch[c] = _PV6B.select_v9_primary_hybrid_v6b(cands, pools, gen_shifts, pol_hyb, enc, fallback_cands=fb)
    val_bench_rows.append(_eval_val_chs_rows("T5-v9L Primary + Cross-Verified Supplement", "v9_primary_hybrid", hyb_val_ch))

    for g_keys, g_lbl, m_lbl, pol in [
        (["v6", "v9L"], "Dual-Dialog Consensus (v6+v9L)", "consensus_balanced", pol_bal),
        (["v6", "v9L", "v8L"], "Tri-Gen Consensus (v6+v9L+v8L)", "consensus_balanced", pol_bal),
        (["v6", "v9L", "v8L"], "Tri-Gen Consensus (v6+v9L+v8L)", "consensus_high_prec", pol_hp),
    ]:
        items_ch = {}
        for c in VAL_CHS:
            cands, pools, fb = _PV6B.extract_unit_candidates_v6b(c, val_unit_entries_by_ch[c], g_keys, sc_lut, winner_nli, pv6b, ch_ctx_all[c], unit_dfs_all)
            items_ch[c] = _PV6B.select_consensus_chapter_v6b(cands, pools, g_keys, gen_shifts, pol, enc, fallback_cands=fb)
        val_bench_rows.append(_eval_val_chs_rows(g_lbl, m_lbl, items_ch))

    df_val_b = pd.DataFrame(val_bench_rows)
    df_val_b.to_csv(OUT_DIR / "benchmark_gen_val_chs_t6b.csv", index=False, encoding="utf-8-sig")
    print("\n=== BENCHMARK VAL_CHS TAHAP 6B (63 UNIT, 12 CHAPTER) ===", flush=True)
    print(df_val_b.to_string(index=False), flush=True)

    # ================= Bangun 5 Varian Terkunci Tahap 6B di REM15 =================
    k2_cu = {(str(ur["chapter"]), int(ur["unit"])): ur for ur in kand_t2}
    k5_cu = {(str(ur["chapter"]), int(ur["unit"])): ur for ur in kand_t5}
    k9_cu = {(str(ur["chapter"]), int(ur["unit"])): ur for ur in kand_v9}
    rem_units_by_ch = {c: sorted({uno for (ch, uno) in unit_dfs_all if ch == c}) for c in REM15}

    t2_lut_u = {}
    for _, r in df_t2_raw.iterrows():
        c, kal = str(r["chapter"]), str(r["kalimat"])
        ref_i = unit_pos_map.get(("v6_atomik_v1rerank", c, kal)) or unit_pos_map.get(("v6_atomik_beam0", c, kal))
        t2_lut_u[(c, kal)] = (int(ref_i["unit"]), int(ref_i["pos"]))

    v6_ablation_by_ch: dict[str, list[dict]] = {c: [] for c in REM15}
    for c in REM15:
        cands_v6, fb_v6 = [], []
        for x in meta_t2["variants"]["v6_atomik_v1rerank"][c]:
            kal_raw = str(x["kalimat"])
            uno, pos = t2_lut_u[(c, kal_raw)]
            sn = _PV6B.normalisasi_partikel_tokoh_v6b(kal_raw)
            lo6b, _, va6b, _ = pv6b.cek_satu_v6b(sn, ch_ctx_all[c], u_df=unit_dfs_all[(c, uno)])
            if not lo6b:
                continue
            ds = sc_lut[f"{c}||{uno}||{sn}"]
            it = {
                "chapter": c, "unit": uno, "pos": pos, "gen": "v6", "kalimat": sn,
                "s_nli": float(ds[winner_nli]), "v5_win": float(ds["v5_super_ens"]), "v1_unit": float(ds["v1_unit_m"]),
                "verif_any": bool(va6b), "has_ilhaeng": "일행" in sn, "is_compound": _EV3.is_compound_sent(sn),
            }
            fb_v6.append(it)
            if pos <= 1 and not it["has_ilhaeng"]:
                cands_v6.append(it)
        kept = [x for x in cands_v6 if x["s_nli"] >= tau_std]
        if not kept:
            pool_r = cands_v6 if cands_v6 else fb_v6
            if pool_r:
                kept = [max(pool_r, key=lambda z: (z["s_nli"], -z["unit"], -z["pos"]))]
        v6_ablation_by_ch[c] = kept

    VAR_KEYS = [
        "T5-v6 + PenyaringV6b + v5(tau_std) [no_fb] (Tahap 6B ablasinya)",
        "T5-v9-Colloq-Large + PenyaringV6b + v5(tau_std) (Tahap 6B tunggal)",
        "T5-v9L Primary + Cross-Verified Supplement (Tahap 6B Hibrida)",
        "Dual-Dialog Consensus (v6+v9L) + PenyaringV6b (Balanced)",
        "Tri-Gen Consensus (v6+v9L+v8L) + PenyaringV6b (High-Precision)",
    ]
    variants_rem15: dict[str, dict[str, list[dict]]] = {k: {c: [] for c in REM15} for k in VAR_KEYS}

    def _clean_export(lst: list[dict]) -> list[dict]:
        return [
            {
                "chapter": str(x["chapter"]), "unit": int(x["unit"]), "pos": int(x["pos"]),
                "gen": str(x["gen"]), "kalimat": str(x["kalimat"]),
                "s_nli": round(float(x.get("s_nli", 0.0)), 6),
                "s_comp": round(float(x.get("s_comp", x.get("s_nli", 0.0))), 6),
                "s_agree": round(float(x.get("s_agree", 0.0)), 6),
            }
            for x in lst
        ]

    for c in REM15:
        u_recs_v9 = [k9_cu[(c, uno)] for uno in rem_units_by_ch[c]]
        variants_rem15[VAR_KEYS[0]][c] = _clean_export(v6_ablation_by_ch[c])
        variants_rem15[VAR_KEYS[1]][c] = _clean_export(
            _build_single_gen_t6b_rem15(c, u_recs_v9, "v9L", sc_lut, winner_nli, tau_std, pv6b, ch_ctx_all[c], unit_dfs_all)
        )
        rem_entries = [
            {
                "unit": uno,
                "u_df": unit_dfs_all[(c, uno)],
                "beams_by_gen": {
                    "v6": k2_cu[(c, uno)]["beams"],
                    "v9L": k9_cu[(c, uno)]["beams"],
                    "v8L": k5_cu[(c, uno)]["beams"],
                },
            }
            for uno in rem_units_by_ch[c]
        ]
        c_tri, p_tri, fb_tri = _PV6B.extract_unit_candidates_v6b(c, rem_entries, ["v6", "v9L", "v8L"], sc_lut, winner_nli, pv6b, ch_ctx_all[c], unit_dfs_all)
        variants_rem15[VAR_KEYS[2]][c] = _clean_export(
            _PV6B.select_v9_primary_hybrid_v6b(c_tri, p_tri, gen_shifts, pol_hyb, enc, fallback_cands=fb_tri)
        )
        c_du, p_du, fb_du = _PV6B.extract_unit_candidates_v6b(c, rem_entries, ["v6", "v9L"], sc_lut, winner_nli, pv6b, ch_ctx_all[c], unit_dfs_all)
        variants_rem15[VAR_KEYS[3]][c] = _clean_export(
            _PV6B.select_consensus_chapter_v6b(c_du, p_du, ["v6", "v9L"], gen_shifts, pol_bal, enc, fallback_cands=fb_du)
        )
        variants_rem15[VAR_KEYS[4]][c] = _clean_export(
            _PV6B.select_consensus_chapter_v6b(c_tri, p_tri, ["v6", "v9L", "v8L"], gen_shifts, pol_hp, enc, fallback_cands=fb_tri)
        )

    (OUT_DIR / "variants_rem15_t6b.json").write_text(json.dumps(variants_rem15, ensure_ascii=False), encoding="utf-8")

    # Bangun buta_t6b/lembar.csv tanpa kunci.csv
    kunci_p = BUTA6B / "kunci.csv"
    if kunci_p.exists():
        kunci_p.unlink()
    lembar_rows, kunci_rows = build_lembar_kunci_deterministic_v6b(df_t2_raw, grade_map, variants_rem15)
    if lembar_rows:
        pd.DataFrame(lembar_rows).to_csv(BUTA6B / "lembar.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
        n_anc = sum(1 for r in kunci_rows if r["is_anchor"] == 1)
        print(
            f"\nTersimpan {BUTA6B / 'lembar.csv'} ({len(lembar_rows)} baris = {len(lembar_rows) - n_anc} kalimat baru + {n_anc} jangkar). "
            f"kunci.csv BELUM ditulis (isolasi buta). Waktu {time.time() - t0:.1f}s.",
            flush=True,
        )
    else:
        lem_p = BUTA6B / "lembar.csv"
        if lem_p.exists():
            lem_p.unlink()
        print(f"\nSemua kandidat Tahap 6B sudah berlabel (n_new=0). Siap --tahap finalisasi! Waktu {time.time() - t0:.1f}s.", flush=True)

    del st
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()


def cmd_finalisasi():
    cfg6b = json.loads((OUT_DIR / "config_terkunci_t6b.json").read_text(encoding="utf-8"))
    cfg6a = json.loads((OUT_DIR / "config_terkunci_t6.json").read_text(encoding="utf-8"))
    cfg5 = json.loads((T5_BASE / "config_terkunci_t5.json").read_text(encoding="utf-8"))
    cfg4 = json.loads((T4_BASE / "config_terkunci_t4.json").read_text(encoding="utf-8"))
    cfg3 = json.loads((T3_BASE / "config_terkunci_t3.json").read_text(encoding="utf-8"))

    tau3_std = float(cfg3["tau_std"])
    tau4_floor, tau4_std = float(cfg4["tau_floor"]), float(cfg4["tau_std"])
    tau5_std, tau5_strict = float(cfg5["tau_std"]), float(cfg5["tau_strict"])

    grade_map, df_t2_raw, df_oa, df_ctrl_raw = load_existing_grade_map_v6b()
    variants_t6b = json.loads((OUT_DIR / "variants_rem15_t6b.json").read_text(encoding="utf-8"))
    variants_t6a = json.loads((OUT_DIR / "variants_rem15_t6.json").read_text(encoding="utf-8"))

    lem_p = BUTA6B / "lembar.csv"
    if lem_p.exists():
        lem_disk = pd.read_csv(lem_p, dtype=str, encoding="utf-8-sig").fillna("")
        pen_disk = pd.read_csv(BUTA6B / "penilaian.csv", dtype=str, encoding="utf-8-sig").fillna("")
        assert len(lem_disk) == len(pen_disk), (len(lem_disk), len(pen_disk))
        assert set(lem_disk["id"]) == set(pen_disk["id"])
        assert pen_disk["penilaian"].isin(SKOR_MAP).all()

        lem_det, kun_det = build_lembar_kunci_deterministic_v6b(df_t2_raw, grade_map, variants_t6b)
        df_lem_det = pd.DataFrame(lem_det)
        assert len(df_lem_det) == len(lem_disk)
        assert (df_lem_det["id"].values == lem_disk["id"].values).all()
        assert (df_lem_det["kalimat"].values == lem_disk["kalimat"].values).all()

        df_kun = pd.DataFrame(kun_det)
        df_kun.to_csv(BUTA6B / "kunci.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
        df_all = lem_disk.merge(df_kun, on=["id", "chapter"], validate="one_to_one").merge(pen_disk, on="id", validate="one_to_one")
        df_all["skor"] = df_all["penilaian"].map(SKOR_MAP)
        df_all.to_csv(BUTA6B / "kalimat_dinilai_t6b_15ch.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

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
                    "id_t6b": r["id"], "id_t2": aid, "chapter": r["chapter"],
                    "penilaian_t2": t2r["penilaian"], "skor_t2": float(t2r["skor"]), "jenis_t2": t2r["jenis"],
                    "penilaian_t6b": r["penilaian"], "skor_t6b": float(r["skor"]), "jenis_t6b": r["jenis"],
                    "delta_skor": float(r["skor"]) - float(t2r["skor"]), "sama_persis": int(r["penilaian"] == t2r["penilaian"]),
                    "kalimat": r["kalimat"], "catatan_t2": t2r["catatan"], "catatan_t6b": r["catatan"],
                }
            )
        df_aud = pd.DataFrame(anc_rows)
        df_aud.to_csv(OUT_DIR / "audit_jangkar_t6b.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
        kappa = float(cohen_kappa_score(df_aud["penilaian_t2"], df_aud["penilaian_t6b"]))
        delta_anc = float(df_aud["skor_t6b"].mean() - df_aud["skor_t2"].mean())
        exact_anc = float(df_aud["sama_persis"].mean())
        print(f"=== AUDIT 20 JANGKAR (buta_t6b vs buta_t2): mean_t2={df_aud['skor_t2'].mean():.4f} vs mean_t6b={df_aud['skor_t6b'].mean():.4f} (delta={delta_anc:+.4f}), exact={exact_anc:.1%}, kappa={kappa:.4f} ===", flush=True)
        if kappa < 0.50 or abs(delta_anc) > 0.15:
            print(f"RE-PLAN TRIGGERED ON ANCHOR AUDIT T6B: kappa={kappa:.4f}, delta={delta_anc:+.4f}", flush=True)
            sys.exit(7)

        for _, r in df_all[df_all["is_anchor"].astype(str) == "0"].iterrows():
            c, kal = str(r["chapter"]), str(r["kalimat"])
            info = {"penilaian": str(r["penilaian"]), "skor": float(r["skor"]), "jenis": str(r["jenis"]), "catatan": str(r["catatan"])}
            grade_map[(c, kal)] = info
            kn = _PV6B.normalisasi_partikel_tokoh_v6b(kal)
            if kn and (c, kn) not in grade_map:
                grade_map[(c, kn)] = dict(info)

    # Muat data pendukung baseline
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
    sc_lut_b = json.loads((OUT_DIR / "scores_cache_t6b.json").read_text(encoding="utf-8"))

    _t6_eval_mod = _load_mod("_t6be_t6", Path(__file__).resolve().parent / "evaluasi_tahap6.py")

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
        if gate_tag == "v5_strict":
            return [x for x in valid if x["v5_win"] >= tau5_strict]
        if gate_tag == "v5_and_v1":
            return [x for x in valid if x["v5_win"] >= tau5_std and x["v1_unit"] >= 0.95 and x["verif_any"]]
        raise ValueError(gate_tag)

    T6B_VARS = list(variants_t6b.keys())

    def _get_pipe_rows(lbl: str, c: str) -> list[dict]:
        if lbl == "Control v3 (+v1+fb2)":
            items = [{**x, **ctrl_lut.get((c, x["kalimat"]), oa_lut[(c, x["kalimat"])])} for x in meta_oa["variants"]["control_v3_rerank"][c]]
            valid = [x for x in items if x["lolos_final"]]
            kept = [x for x in valid if x["v1_ch"] >= 0.97]
            if len(kept) < 2 and len(valid) > len(kept):
                ts = {x["kalimat"] for x in sorted(valid, key=lambda z: z["v1_comb"], reverse=True)[:2]}
                kept = [x for x in valid if (x in kept) or (x["kalimat"] in ts)]
            return kept
        if lbl == "T5-v6 + v1 (Tahap 2)":
            items = [{**x, **t2_lut[(c, x["kalimat"])], "pos": int(t2_lut[(c, x["kalimat"])]["pos_v1rerank"])} for x in meta_t2["variants"]["v6_atomik_v1rerank"][c]]
            valid5 = [x for x in items if x["lolos_v5"]]
            kept = [x for x in valid5 if x["v1_ch"] >= 0.97]
            if len(kept) < 2 and len(valid5) > len(kept):
                ts = {x["kalimat"] for x in sorted(valid5, key=lambda z: z["v1_comb"], reverse=True)[:2]}
                kept = [x for x in valid5 if (x in kept) or (x["kalimat"] in ts)]
            return kept
        if lbl == "T5-v6 + v3 (Tahap 3 Fokus)":
            items = [{**x, **t2_lut[(c, x["kalimat"])], "pos": int(t2_lut[(c, x["kalimat"])]["pos_v1rerank"])} for x in meta_t2["variants"]["v6_atomik_v1rerank"][c]]
            pool = [x for x in items if x["lolos_v5"] and x["pos"] <= 1 and not x["has_ilhaeng"]]
            kept = [x for x in pool if x["v3_rob_focused"] >= tau3_std]
            if len(kept) < 2 and len(pool) > len(kept):
                ts = {x["kalimat"] for x in sorted(pool, key=lambda z: z["v3_rob_focused"], reverse=True)[:2]}
                kept = [x for x in pool if (x in kept) or (x["kalimat"] in ts)]
            return kept
        if lbl == "T5-v6 + v4 [no_fb] (Tahap 4 verif)":
            items = [{**x, **t2_lut[(c, x["kalimat"])], "pos": int(t2_lut[(c, x["kalimat"])]["pos_v1rerank"])} for x in meta_t2["variants"]["v6_atomik_v1rerank"][c]]
            return [x for x in items if x["lolos_v5"] and x["pos"] <= 1 and not x["has_ilhaeng"] and x["v4_win"] >= tau4_std]
        if lbl == "T5-v6 + v5(tau_std) [no_fb] (Tahap 5 verif)":
            items = [{**x, **t2_lut[(c, x["kalimat"])], "pos": int(t2_lut[(c, x["kalimat"])]["pos_v1rerank"])} for x in meta_t2["variants"]["v6_atomik_v1rerank"][c]]
            return [x for x in items if x["lolos_v5"] and x["pos"] <= 1 and not x["has_ilhaeng"] and x["v5_win"] >= tau5_std]
        if lbl == "T5-v7L + v4 + floor (Tahap 4 penuh)":
            return _select_t5_legacy(var_t5["v7L_v4rerank"][c], "v4_std_floor")
        if lbl == "T5-v8L-DPO MBR + v5 [no_fb] (Tahap 5)":
            return _select_t5_legacy(var_t5["v8L_mbr12"][c], "v5_std_nofb")
        if lbl == "T5-v8L-DPO MBR + v5 (tau_strict) (Tahap 5)":
            return _select_t5_legacy(var_t5["v8L_mbr12"][c], "v5_strict")
        if lbl == "T5-v8L-DPO MBR + v5_and_v1 (Tahap 5)":
            return _select_t5_legacy(var_t5["v8L_mbr12"][c], "v5_and_v1")
        if lbl == "T5-v6 + PenyaringV6 + v6 Macro Gate (Tahap 6A)":
            return _t6_eval_mod._compute_macro_rows(variants_t6a["v6_v1rr_v6"][c], cfg6a, "macro_policy_balanced", "tau_std")
        if lbl == "Cross-Gen 18b MBR (v8L+v6) + PenyaringV6 + Split-v6 Macro (Balanced Top-K) (Tahap 6A)":
            return _t6_eval_mod._compute_macro_rows(variants_t6a["cross18_mbr_v6"][c], cfg6a, "macro_policy_balanced", "tau_mbr_high")
        if lbl == "Cross-Gen 18b MBR (v8L+v6) + PenyaringV6 + Split-v6 Macro (Strict Top-K) (Tahap 6A)":
            return _t6_eval_mod._compute_macro_rows(variants_t6a["cross18_mbr_v6"][c], cfg6a, "macro_policy_strict", "tau_mbr_strict")
        if lbl in variants_t6b:
            return variants_t6b[lbl][c]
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
        "T5-v6 + PenyaringV6 + v6 Macro Gate (Tahap 6A)",
        "Cross-Gen 18b MBR (v8L+v6) + PenyaringV6 + Split-v6 Macro (Balanced Top-K) (Tahap 6A)",
        "Cross-Gen 18b MBR (v8L+v6) + PenyaringV6 + Split-v6 Macro (Strict Top-K) (Tahap 6A)",
    ] + T6B_VARS

    rng_moe = np.random.default_rng(20261207)
    BOOT_CH = rng_moe.integers(0, len(REM15), size=(10000, len(REM15)))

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
                kal = str(x["kalimat"])
                gi = grade_map[(c, kal)] if "penilaian" not in x else {"penilaian": x["penilaian"], "skor": float(x["skor"]), "jenis": x["jenis"], "catatan": x.get("catatan", "")}
                rows_p.append({"chapter": c, "kalimat": kal, "penilaian": gi["penilaian"], "skor": gi["skor"], "jenis": gi["jenis"], "compound": _EV3.is_compound_sent(kal)})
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
    df_end.round(4).to_csv(OUT_DIR / "hasil_akhir_rem15_t6b.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_ch_rows).to_csv(OUT_DIR / "per_chapter_macro_t6b.csv", index=False, encoding="utf-8-sig")
    print("\n=== TABEL AKHIR END-TO-END TERKALIBRASI DI rem15 (TAHAP 6B) ===", flush=True)
    sh = ["pipeline", "n", "kal_per_ch", "zero_ch", "skor_fakta", "skor_fakta_ch", "skor_fakta_ch15_zero0", "moe95_macro_t", "benar_per_ch", "benar_pct", "salah_pct", "tokoh_tertukar_pct"]
    print(df_end[sh].round(4).to_string(index=False), flush=True)

    # Uji statistik berpasangan 10.000 bootstrap + Wilcoxon + Holm-Bonferroni
    per_ch_vec = lambda sub, fn: np.array([fn(sub[sub["chapter"] == c]) if not sub.empty else np.nan for c in REM15], dtype=float)
    METRICS_STAT = [
        ("skor_fakta_ch15_zero0", lambda x: float(x["skor"].mean()) if len(x) else 0.0),
        ("skor_fakta_ch", lambda x: float(x["skor"].mean()) if len(x) else np.nan),
        ("benar_per_ch", lambda x: float((x["penilaian"] == "Benar").sum())),
        ("salah_pct", lambda x: float(x["penilaian"].isin(["Salah", "Tak bermakna"]).mean()) if len(x) else np.nan),
        ("tokoh_tertukar_pct", lambda x: float((x["jenis"] == "Tokoh tertukar").mean()) if len(x) else np.nan),
    ]
    BASELINES_COMP = [
        ("t6b_vs_ctrl", "Control v3 (+v1+fb2)"),
        ("t6b_vs_t5_v6", "T5-v6 + v5(tau_std) [no_fb] (Tahap 5 verif)"),
        ("t6b_vs_t5_v8std", "T5-v8L-DPO MBR + v5 [no_fb] (Tahap 5)"),
        ("t6b_vs_t6a_cross", "Cross-Gen 18b MBR (v8L+v6) + PenyaringV6 + Split-v6 Macro (Strict Top-K) (Tahap 6A)"),
    ]
    stat_rows = []
    rng_st = np.random.default_rng(20261207)
    for kel, pb in BASELINES_COMP:
        db = pipe_dfs[pb]
        for pa in T6B_VARS:
            da = pipe_dfs[pa]
            for nm, fn in METRICS_STAT:
                A, B = per_ch_vec(da, fn), per_ch_vec(db, fn)
                m = ~np.isnan(A) & ~np.isnan(B)
                d = (A - B)[m]
                if len(d) == 0:
                    continue
                bs = np.array([d[rng_st.integers(0, len(d), len(d))].mean() for _ in range(10000)])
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
    df_stat.round(4).to_csv(OUT_DIR / "uji_statistik_akhir_t6b.csv", index=False, encoding="utf-8-sig")

    # Tabel kualitatif ch173
    winner_nli = str(cfg6b["winner_nli"])
    rows_173 = []
    for pl in [
        "T5-v6 + v5(tau_std) [no_fb] (Tahap 5 verif)",
        "T5-v8L-DPO MBR + v5 (tau_strict) (Tahap 5)",
        "Cross-Gen 18b MBR (v8L+v6) + PenyaringV6 + Split-v6 Macro (Strict Top-K) (Tahap 6A)",
    ] + T6B_VARS:
        for x in _get_pipe_rows(pl, "ch173"):
            kal = str(x["kalimat"])
            uno = int(x.get("unit", -1))
            gi = grade_map[("ch173", kal)] if "penilaian" not in x else {"penilaian": x["penilaian"], "skor": float(x["skor"]), "jenis": x["jenis"], "catatan": x.get("catatan", "")}
            ds = sc_lut_b.get(f"ch173||{uno}||{kal}", sc_lut_b.get(f"ch173||{uno}||{_PV6B.normalisasi_partikel_tokoh_v6b(kal)}", {}))
            rows_173.append(
                {
                    "pipeline": pl, "unit": uno, "pos": int(x.get("pos", 0)), "gen": x.get("gen", ""),
                    "penilaian": gi["penilaian"], "skor": gi["skor"], "jenis": gi["jenis"],
                    "s_nli": round(float(x.get("s_nli", ds.get(winner_nli, x.get("v5_win", 0.0)))), 4),
                    "s_comp": round(float(x.get("s_comp", x.get("s_nli", 0.0))), 4),
                    "s_agree": round(float(x.get("s_agree", 0.0)), 4),
                    "kalimat": kal, "catatan": gi["catatan"],
                }
            )
    pd.DataFrame(rows_173).to_csv(OUT_DIR / "perbandingan_ch173_t6b.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    print("SELESAI FINALISASI TAHAP 6B!", flush=True)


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
