"""latih_manhwa_nli_v6.py — Tahap 6 Langkah 3:
1. Latih Manhwa-NLI v6 (v6_mdeb_2m7 & v6_bge_m3) 3-kelas ordinal pasca-DPO (FP32 master + BF16 autocast + ordinal margin loss 0.30).
2. Evaluasi epoch di VAL_UJI_10, VAL_CHS_HARD, VAL_CONVERSE_HARD, dan VAL_POSTDPO_HARD; kalibrasi suhu T & alpha.
3. Benchmark ansambel lintas-generasi -> val_benchmark_t6.csv.
4. Kalibrasi Split-Verifier + kebijakan makro (w_v1, tau_v1, top_k, tau_mbr_*) murni pada VAL_UJI_10 + VAL_CHS -> config_terkunci_t6.json.
"""
import gc
import importlib.util
import json
import math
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
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer
from transformers import PreTrainedTokenizerFast

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_PV6 = _load_mod("_t6l_pv6", Path(__file__).resolve().parent / "pipeline_v6.py")
_LM5 = _load_mod("_t6l_lm5", ROOT / "evaluasi_manusia/opsi_c_tahap5/latih_manhwa_nli_v5.py")
_SD5 = _LM5._SD5
_SD3 = _SD5._SD3
_LM4 = _LM5._LM4
_FOC3 = _LM5._FOC3
_LM3 = _LM5._LM3
_M3 = _SD5._M3
_IV6 = _PV6._IV6
_U4 = _PV6._U4

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap6")
OUT_DIR.mkdir(parents=True, exist_ok=True)
T5_DIR = Path("evaluasi_manusia/opsi_c_tahap5")

MOD_V6_MDEB = Path("model/manhwa_nli_v6_mdeb_2m7")
MOD_V6_BGE = Path("model/manhwa_nli_v6_bge_m3")
MOD_V5_MDEB = _LM5.MOD_V5_MDEB
MOD_V5_BGE = _LM5.MOD_V5_BGE
MOD_V4_MDEB = _LM5.MOD_V4_MDEB
MOD_V4_BGE = _LM5.MOD_V4_BGE
MOD_V3_ROB = _LM5.MOD_V3_ROB
MOD_V1 = _LM5.MOD_V1

ST_NAME = _LM5.ST_NAME
DEV = _LM5.DEV
SEED = 0
P_SWAP_TRAIN = 0.6
RANK_WEIGHT = 0.30
VRAM_CAP_GB = 13.5


def eval_v6_scores(
    mdl,
    tok,
    val_uji_ex: list[dict],
    uji_cache: tuple,
    val_hard_ex: list[dict],
    hard_pairs: list[tuple],
    val_conv_ex: list[dict],
    conv_pairs: list[tuple],
    val_post_ex: list[dict],
    post_pairs: list[tuple],
    max_length: int,
    use_bf16: bool,
    temperature: float = 1.0,
    alpha: float = 0.0,
) -> dict:
    u_prems, u_hyps, spans, cl_prems, cl_hyps = uji_cache
    lg_u = _LM5.predict_v5_logits_raw(mdl, tok, u_prems, u_hyps, bs=12, max_length=max_length, use_bf16=use_bf16)
    lg_cl = _LM5.predict_v5_logits_raw(mdl, tok, cl_prems, cl_hyps, bs=12, max_length=max_length, use_bf16=use_bf16)
    lg_h = _LM5.predict_v5_logits_raw(mdl, tok, [x[0] for x in hard_pairs], [x[1] for x in hard_pairs], bs=12, max_length=max_length, use_bf16=use_bf16)
    lg_cv = _LM5.predict_v5_logits_raw(mdl, tok, [x[0] for x in conv_pairs], [x[1] for x in conv_pairs], bs=12, max_length=max_length, use_bf16=use_bf16)
    lg_pd = _LM5.predict_v5_logits_raw(mdl, tok, [x[0] for x in post_pairs], [x[1] for x in post_pairs], bs=12, max_length=max_length, use_bf16=use_bf16)

    p_u = _LM5.v5_logits_to_score(lg_u, temp=temperature, alpha=alpha)
    p_cl_raw = _LM5.v5_logits_to_score(lg_cl, temp=temperature, alpha=alpha)
    p_cl = np.array([float(min(p_cl_raw[a:b])) for a, b in spans], dtype=float)
    p_h = _LM5.v5_logits_to_score(lg_h, temp=temperature, alpha=alpha)
    p_cv = _LM5.v5_logits_to_score(lg_cv, temp=temperature, alpha=alpha)
    p_pd = _LM5.v5_logits_to_score(lg_pd, temp=temperature, alpha=alpha)

    y_ns = np.array([1 if float(ex["skor"]) >= 0.5 else 0 for ex in val_uji_ex])
    y_ben = np.array([1 if ex["penilaian"] == "Benar" else 0 for ex in val_uji_ex])
    v5_m = np.array([bool(ex.get("lolos_v5", True)) for ex in val_uji_ex])
    v6_m = np.array([bool(ex.get("lolos_v6", True)) for ex in val_uji_ex])
    y_h = np.array([1 if float(ex["y"]) >= 0.5 else 0 for ex in val_hard_ex])
    y_cv = np.array([1 if float(ex["y"]) >= 0.5 else 0 for ex in val_conv_ex])
    y_pd = np.array([1 if float(ex["y"]) >= 0.5 else 0 for ex in val_post_ex])

    auc_ns_u = _LM3.safe_auc(y_ns[v5_m], p_u[v5_m])
    auc_bn_u = _LM3.safe_auc(y_ben[v5_m], p_u[v5_m])
    auc_hard = _LM3.safe_auc(y_h, p_h)
    auc_post = _LM3.safe_auc(y_pd, p_pd)
    sel_score = 0.30 * auc_ns_u + 0.30 * auc_bn_u + 0.25 * auc_hard + 0.15 * auc_post

    return {
        "auc_uji_all_ns_u": _LM3.safe_auc(y_ns, p_u),
        "auc_uji_all_ben_u": _LM3.safe_auc(y_ben, p_u),
        "auc_uji_v5_ns_u": auc_ns_u,
        "auc_uji_v5_ben_u": auc_bn_u,
        "auc_uji_v6_ns_u": _LM3.safe_auc(y_ns[v6_m], p_u[v6_m]),
        "auc_uji_v6_ben_u": _LM3.safe_auc(y_ben[v6_m], p_u[v6_m]),
        "auc_uji_v5_ns_cl": _LM3.safe_auc(y_ns[v5_m], p_cl[v5_m]),
        "auc_uji_v5_ben_cl": _LM3.safe_auc(y_ben[v5_m], p_cl[v5_m]),
        "auc_val_chs_hard": auc_hard,
        "auc_val_converse_hard": _LM3.safe_auc(y_cv, p_cv),
        "auc_val_postdpo_hard": auc_post,
        "sel_score": sel_score,
        "p_u": p_u,
        "p_cl": p_cl,
        "p_h": p_h,
        "p_cv": p_cv,
        "p_pd": p_pd,
        "lg_u": lg_u,
    }


def train_v6_model(
    name: str,
    model_id: str,
    out_dir: Path,
    idx_key: str,
    max_prem_toks: int,
    epochs: int,
    train_examples: list[dict],
    val_uji_ex: list[dict],
    val_oof_ex: list[dict],
    val_hard_ex: list[dict],
    val_conv_ex: list[dict],
    val_post_ex: list[dict],
    units_map: dict[str, list[str]],
    enc,
    attempts: list[tuple[int, int, float, int, bool, bool]],
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    pos_mass = sum(float(ex["weight"]) * float(ex["y"]) for ex in train_examples)
    neg_mass = sum(float(ex["weight"]) * (1.0 - float(ex["y"])) for ex in train_examples)
    pos_wt = min(2.0, math.sqrt(neg_mass / max(1e-6, pos_mass)))
    w_cls = torch.tensor([1.0, 1.35, pos_wt], dtype=torch.float32, device=DEV)

    for ai, (bs, accum, lr, max_len, grad_ckpt, use_bf16) in enumerate(attempts):
        mdl = None
        try:
            print(f"\n=== MELATIH {name} ({model_id}) -> {out_dir} [ep={epochs}, bs={bs}x{accum}, lr={lr}, len={max_len}, bf16={use_bf16}, gc={grad_ckpt}, w_cls={[round(float(v),3) for v in w_cls]}] ===", flush=True)
            tok, mdl = _LM5.load_nli_v5_3class_backbone(model_id, grad_ckpt=grad_ckpt)

            smoke_pairs = _LM5.instantiate_v5_pairs(train_examples[:32], units_map, idx_key=idx_key, p_swap=0.0, seed_val=7)
            _LM5.smoke_test_precision_v5(mdl, tok, smoke_pairs, bs=bs, max_length=max_len, use_bf16=use_bf16)

            uji_cache = _LM5.build_v5_clause_eval_cache(val_uji_ex, units_map, enc, tok, max_prem_toks)
            hard_pairs = _LM5.instantiate_v5_pairs(val_hard_ex, units_map, idx_key=idx_key, p_swap=0.0, seed_val=102)
            conv_pairs = _LM5.instantiate_v5_pairs(val_conv_ex, units_map, idx_key=idx_key, p_swap=0.0, seed_val=103)
            post_pairs = _LM5.instantiate_v5_pairs(val_post_ex, units_map, idx_key=idx_key, p_swap=0.0, seed_val=104)
            oof_pairs = _LM5.instantiate_v5_pairs(val_oof_ex, units_map, idx_key=idx_key, p_swap=0.0, seed_val=101)

            ev0 = eval_v6_scores(mdl, tok, val_uji_ex, uji_cache, val_hard_ex, hard_pairs, val_conv_ex, conv_pairs, val_post_ex, post_pairs, max_len, use_bf16=False)
            print(
                f"  Epoch 0 | v5_ns={ev0['auc_uji_v5_ns_u']:.4f} v5_ben={ev0['auc_uji_v5_ben_u']:.4f} "
                f"hard={ev0['auc_val_chs_hard']:.4f} conv={ev0['auc_val_converse_hard']:.4f} post={ev0['auc_val_postdpo_hard']:.4f} sel={ev0['sel_score']:.4f}",
                flush=True,
            )
            assert ev0["auc_val_chs_hard"] >= 0.52 and ev0["auc_uji_v5_ben_u"] >= 0.60, f"Orientasi head {name} gagal di Epoch 0: {ev0}"

            opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=0.01)
            est_batches = math.ceil(len(train_examples) / bs)
            steps_per_ep = math.ceil(est_batches / accum)
            tot_steps = epochs * steps_per_ep
            warm_steps = max(1, int(0.1 * tot_steps))
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt,
                lambda s: (s + 1) / warm_steps if s < warm_steps else 0.5 * (1.0 + np.cos(np.pi * (s - warm_steps) / max(1, tot_steps - warm_steps))),
            )
            mt = (getattr(mdl.config, "model_type", "") or "").lower()

            best_sel = -1.0
            best_ep = 0
            best_lg_cal = None
            hist = []

            for ep in range(1, epochs + 1):
                t0 = time.time()
                mdl.train()
                ep_pairs = _LM5.instantiate_v5_pairs(train_examples, units_map, idx_key=idx_key, p_swap=P_SWAP_TRAIN, seed_val=SEED + ep * 999)
                ep_batches = _LM5.build_ordinal_paired_batches(ep_pairs, bs=bs, seed_val=SEED + ep * 77)

                losses, ce_ls, rank_ls = [], [], []
                opt.zero_grad(set_to_none=True)
                n_ep_b = len(ep_batches)
                for bi, chunk in enumerate(ep_batches):
                    inp = _U4.tokenize_nli_pairs(tok, [x[0] for x in chunk], [x[1] for x in chunk], max_length=max_len, model_type=mt).to(DEV)
                    y3 = torch.tensor([x[2] for x in chunk], dtype=torch.float32, device=DEV)
                    sw = torch.tensor([x[4] for x in chunk], dtype=torch.float32, device=DEV)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda" and use_bf16)):
                        lg = mdl(**inp).logits.float()
                        lp = F.log_softmax(lg, dim=-1)
                        loss_ce = (-(w_cls * y3 * lp).sum(dim=-1) * sw).mean()

                        s_ord = lg[:, 2] - lg[:, 0]
                        by_uk_p, by_uk_m, by_uk_n = {}, {}, {}
                        for idx_m, it in enumerate(chunk):
                            uk = it[6]["unit_key"]
                            if it[3] >= 0.85:
                                by_uk_p.setdefault(uk, []).append(idx_m)
                            elif it[3] <= 0.20:
                                by_uk_n.setdefault(uk, []).append(idx_m)
                            else:
                                by_uk_m.setdefault(uk, []).append(idx_m)

                        r_terms = []
                        for uk in set(by_uk_p) | set(by_uk_m) | set(by_uk_n):
                            p_is, m_is, n_is = by_uk_p.get(uk, []), by_uk_m.get(uk, []), by_uk_n.get(uk, [])
                            for a in p_is:
                                for b in n_is:
                                    r_terms.append(F.softplus(0.70 - (s_ord[a] - s_ord[b])))
                                for b in m_is:
                                    r_terms.append(F.softplus(0.35 - (s_ord[a] - s_ord[b])))
                            for a in m_is:
                                for b in n_is:
                                    r_terms.append(F.softplus(0.35 - (s_ord[a] - s_ord[b])))
                        loss_rank = torch.stack(r_terms).mean() if r_terms else torch.zeros((), device=DEV)
                        loss_raw = loss_ce + RANK_WEIGHT * loss_rank

                    if not torch.isfinite(loss_raw):
                        raise RuntimeError(f"Non-finite loss di epoch {ep} batch {bi}: {loss_raw.item()}")
                    is_step = ((bi + 1) % accum == 0) or (bi + 1 == n_ep_b)
                    div = accum if (bi + 1) <= (n_ep_b // accum) * accum else max(1, n_ep_b % accum)
                    (loss_raw / div).backward()
                    losses.append(float(loss_raw.item()))
                    ce_ls.append(float(loss_ce.item()))
                    rank_ls.append(float(loss_rank.item()))
                    if is_step:
                        bad_g = sum(1 for p in mdl.parameters() if p.grad is not None and not torch.isfinite(p.grad).all())
                        if bad_g > 0:
                            raise RuntimeError(f"Non-finite grad di epoch {ep} batch {bi} ({bad_g} param)")
                        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                        opt.step()
                        sched.step()
                        opt.zero_grad(set_to_none=True)

                ev = eval_v6_scores(mdl, tok, val_uji_ex, uji_cache, val_hard_ex, hard_pairs, val_conv_ex, conv_pairs, val_post_ex, post_pairs, max_len, use_bf16=False)
                saved = ev["sel_score"] > best_sel
                if saved:
                    best_sel = ev["sel_score"]
                    best_ep = ep
                    lg_o = _LM5.predict_v5_logits_raw(mdl, tok, [x[0] for x in oof_pairs], [x[1] for x in oof_pairs], 12, max_len, use_bf16=False)
                    best_lg_cal = torch.cat([ev["lg_u"], lg_o], dim=0)
                    mdl.save_pretrained(out_dir)
                    tok.save_pretrained(out_dir)

                row = {
                    "epoch": ep,
                    "loss_train": round(float(np.mean(losses)), 4),
                    "loss_ce": round(float(np.mean(ce_ls)), 4),
                    "loss_rank": round(float(np.mean(rank_ls)), 4),
                    "v5_ns_u": round(ev["auc_uji_v5_ns_u"], 4),
                    "v5_ben_u": round(ev["auc_uji_v5_ben_u"], 4),
                    "v6_ns_u": round(ev["auc_uji_v6_ns_u"], 4),
                    "v6_ben_u": round(ev["auc_uji_v6_ben_u"], 4),
                    "val_chs_hard": round(ev["auc_val_chs_hard"], 4),
                    "val_converse_hard": round(ev["auc_val_converse_hard"], 4),
                    "val_postdpo_hard": round(ev["auc_val_postdpo_hard"], 4),
                    "sel_score": round(ev["sel_score"], 4),
                    "detik": round(time.time() - t0, 1),
                    "saved": saved,
                }
                hist.append(row)
                print(f"  {row}", flush=True)

            pd.DataFrame(hist).to_csv(OUT_DIR / f"log_latih_{name}.csv", index=False, encoding="utf-8-sig")

            y3_cal = torch.tensor(
                [ex.get("y3", _SD5.verd_to_y3(ex.get("penilaian", "Salah"))) for ex in (val_uji_ex + val_oof_ex)],
                dtype=torch.float32,
            )
            t_opt, nll_b, nll_a = _LM5.fit_temperature_3class(best_lg_cal, y3_cal)

            tok_b, mdl_b = _LM5.load_nli_v5_3class_backbone(str(out_dir), grad_ckpt=False)
            best_alpha, best_a_sel, best_a_meta = 0.0, -1.0, {}
            for alph in (0.0, 0.20, 0.40, 0.60):
                ev_a = eval_v6_scores(
                    mdl_b, tok_b, val_uji_ex, uji_cache, val_hard_ex, hard_pairs, val_conv_ex, conv_pairs, val_post_ex, post_pairs,
                    max_len, False, temperature=t_opt, alpha=alph
                )
                if ev_a["sel_score"] > best_a_sel:
                    best_a_sel = ev_a["sel_score"]
                    best_alpha = alph
                    best_a_meta = {k: round(float(v), 4) for k, v in ev_a.items() if isinstance(v, (int, float))}
            del mdl_b

            cal_info = {
                "name": name,
                "backbone": model_id,
                "num_labels": 3,
                "max_prem_toks": max_prem_toks,
                "max_length": max_len,
                "fp32_eval": True,
                "ep_best": best_ep,
                "temperature": round(t_opt, 4),
                "nll_before": round(nll_b, 4),
                "nll_after": round(nll_a, 4),
                "alpha": round(best_alpha, 2),
                **best_a_meta,
            }
            (out_dir / "calibration.json").write_text(json.dumps(cal_info, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  Kalibrasi {name}: T={t_opt:.3f} (NLL {nll_b:.4f} -> {nll_a:.4f}) alpha={best_alpha:.2f} sel={cal_info['sel_score']:.4f}", flush=True)

            del mdl, opt, sched
            gc.collect()
            if DEV == "cuda":
                torch.cuda.empty_cache()
            return cal_info
        except Exception as e:
            print(f"  Peringatan {name} attempt {ai} gagal: {type(e).__name__}: {e}", flush=True)
            if mdl is not None:
                del mdl
            gc.collect()
            if DEV == "cuda":
                torch.cuda.empty_cache()
            if ai + 1 >= len(attempts):
                raise


def _score_val_chs_v6(
    val_chs_units: list[dict],
    val_beams_dict: dict,
    units_map: dict[str, list[str]],
    cals: dict,
    ensembles: dict,
    enc,
) -> dict[str, dict[str, float]]:
    """Skor seluruh kandidat beam VAL_CHS dengan v6_* dan gabungkan dengan scores_cache_t5.json."""
    sc_v6_p = OUT_DIR / "val_chs_scores_t6.json"
    t5_sc = json.loads((T5_DIR / "scores_cache_t5.json").read_text(encoding="utf-8"))

    uniq: list[tuple[str, int, str]] = []
    seen = set()
    for ui, ur in enumerate(val_chs_units):
        c, uno = ur["chapter"], int(ur["unit"])
        for pk in ("v6_6b", "v8L_12b"):
            for bm in val_beams_dict[pk][ui]:
                for s in bm:
                    k = (c, uno, s)
                    if k not in seen:
                        seen.add(k)
                        uniq.append(k)

    existing = json.loads(sc_v6_p.read_text(encoding="utf-8")) if sc_v6_p.exists() else {}
    miss = [k for k in uniq if f"{k[0]}||{k[1]}||{k[2]}" not in existing or "v6_mdeb_2m7" not in existing.get(f"{k[0]}||{k[1]}||{k[2]}", {})]

    if miss:
        emb_cache: dict[str, np.ndarray] = {}
        cal = cals["v6_mdeb_2m7"]
        tok, mdl = _LM5.load_nli_v5_3class_backbone(str(MOD_V6_MDEB), grad_ckpt=False)
        prems, hyps = [], []
        for c, uno, kal in miss:
            pr = _SD5.build_cross_unit_v6_premise(units_map, c, int(uno), kal, enc, tok, max_prem_toks=int(cal["max_prem_toks"]), emb_cache=emb_cache)
            prems.append(pr)
            hyps.append(kal)
        lg = _LM5.predict_v5_logits_raw(mdl, tok, prems, hyps, bs=16, max_length=int(cal["max_length"]), use_bf16=False)
        vals = _LM5.v5_logits_to_score(lg, temp=float(cal["temperature"]), alpha=float(cal["alpha"]))
        del mdl
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()

        for idx, (c, uno, kal) in enumerate(miss):
            key_s = f"{c}||{uno}||{kal}"
            row = dict(t5_sc.get(key_s, {}))
            row.update(existing.get(key_s, {}))
            row["v6_mdeb_2m7"] = round(float(vals[idx]), 6)
            existing[key_s] = row

    # Hitung ulang semua ensemble pada seluruh kunci VAL_CHS
    for c, uno, kal in uniq:
        key_s = f"{c}||{uno}||{kal}"
        row = dict(t5_sc[key_s])
        row.update(existing.get(key_s, {}))
        for enm, w_list in ensembles.items():
            agg = sum(float(w) * float(row[m]) for m, w in w_list)
            w_sum = sum(float(w) for _, w in w_list)
            row[enm] = round(agg / max(1e-9, w_sum), 6)
        existing[key_s] = row

    sc_v6_p.write_text(json.dumps(existing, ensure_ascii=False), encoding="utf-8")
    return existing


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    d_p = OUT_DIR / "data_nli_v6.json"
    assert d_p.exists(), f"{d_p} belum ada — jalankan siapkan_data_nli_v6.py!"
    payload = json.loads(d_p.read_text(encoding="utf-8"))
    units_map: dict[str, list[str]] = payload["units"]
    all_ex: list[dict] = payload["examples"]
    sp_meta = payload["splits"]
    assert not ({ex["chapter"] for ex in all_ex} & (set(sp_meta["rem15"]) | set(sp_meta["cadangan8"])))

    by_sp: dict[str, list[dict]] = {}
    for ex in all_ex:
        by_sp.setdefault(ex["split"], []).append(ex)

    train_ex = by_sp["syn_train"] + by_sp["oof_train"] + by_sp["real_train"]
    val_uji_ex = by_sp["val_uji"]
    val_oof_ex = by_sp["val_oof"]
    val_hard_ex = [
        ex for ex in (by_sp["val_syn"] + by_sp["val_oof"])
        if ex["kind"] in ("gold_pos", "oof_pos", "oof_actor_mismatch", "syn_actor_swap")
    ]
    val_conv_ex = [ex for ex in by_sp["val_syn"] if ex["kind"] in ("gold_pos", "syn_converse_dir")]
    val_post_ex = [ex for ex in by_sp["val_syn"] if ex["kind"] in ("gold_pos", "syn_arg_drop", "syn_modality_rhet", "syn_group_grade")]

    print(
        f"Data v6 siap: train={len(train_ex)} (syn={len(by_sp['syn_train'])}, oof={len(by_sp['oof_train'])}, real={len(by_sp['real_train'])}), "
        f"val_uji={len(val_uji_ex)}, val_chs_hard={len(val_hard_ex)}, val_conv={len(val_conv_ex)}, val_postdpo={len(val_post_ex)}",
        flush=True,
    )

    st = SentenceTransformer(ST_NAME, device=DEV, local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    # 1. Muat / latih model v6_mdeb_2m7 pasca-DPO
    m_cal_p = MOD_V6_MDEB / "calibration.json"
    if m_cal_p.exists():
        cal_v6_mdeb = json.loads(m_cal_p.read_text(encoding="utf-8"))
        print(f"[SKIP] Memuat v6_mdeb_2m7 (T={cal_v6_mdeb['temperature']}, alpha={cal_v6_mdeb['alpha']}, sel={cal_v6_mdeb['sel_score']})", flush=True)
    else:
        cal_v6_mdeb = train_v6_model(
            "v6_mdeb_2m7", _SD5.MDEB_2M7_ID, MOD_V6_MDEB, "idx_mdeb2m7_cu", _SD5.MAX_PREM_V5, 4,
            train_ex, val_uji_ex, val_oof_ex, val_hard_ex, val_conv_ex, val_post_ex, units_map, enc,
            attempts=[(8, 2, 1.2e-5, 448, True, True), (6, 3, 1.2e-5, 448, True, True)],
        )

    cal_rob3 = json.loads((MOD_V3_ROB / "calibration.json").read_text(encoding="utf-8"))
    cal_v4_mdeb = json.loads((MOD_V4_MDEB / "calibration.json").read_text(encoding="utf-8"))
    cal_v4_bge = json.loads((MOD_V4_BGE / "calibration.json").read_text(encoding="utf-8"))
    cal_v5_mdeb = json.loads((MOD_V5_MDEB / "calibration.json").read_text(encoding="utf-8"))
    cal_v5_bge = json.loads((MOD_V5_BGE / "calibration.json").read_text(encoding="utf-8"))

    # 2. Benchmark seluruh model v1/v3/v4/v5/v6 + ansambel pada VAL_UJI_10 & VAL_CHS
    print("\n=== BENCHMARK VALIDASI TAHAP 6 (VAL_UJI_10 + VAL_CHS_HARD + VAL_CONVERSE_HARD + VAL_POSTDPO_HARD) ===", flush=True)
    df_resmi = pd.read_csv("evaluasi_manusia/uji_resmi_26ch/buta_resmi/kalimat_dinilai_26ch.csv", encoding="utf-8-sig").fillna("")
    v1_lut = {(r["chapter"], _U4._norm_cmp(r["kalimat"])): r for _, r in df_resmi.iterrows()}

    y_ns = np.array([1 if float(ex["skor"]) >= 0.5 else 0 for ex in val_uji_ex])
    y_ben = np.array([1 if ex["penilaian"] == "Benar" else 0 for ex in val_uji_ex])
    v5_m = np.array([bool(ex.get("lolos_v5", True)) for ex in val_uji_ex])
    v6_m = np.array([bool(ex.get("lolos_v6", True)) for ex in val_uji_ex])
    y_hard = np.array([1 if float(ex["y"]) >= 0.5 else 0 for ex in val_hard_ex])
    y_conv = np.array([1 if float(ex["y"]) >= 0.5 else 0 for ex in val_conv_ex])
    y_post = np.array([1 if float(ex["y"]) >= 0.5 else 0 for ex in val_post_ex])

    res_map: dict[str, dict] = {}
    emb_single_cache: dict[str, np.ndarray] = {}

    def _eval_single_unit_model(m_dir: Path, max_prem: int, max_len: int, temp: float):
        tok, mdl = _LM4.load_nli_v4_backbone(str(m_dir), grad_ckpt=False)
        ck = _FOC3.build_clause_eval_cache(val_uji_ex, units_map, enc, tok, max_prem)
        hp, cvp, pdp = [], [], []
        for lst_ex, dst in [(val_hard_ex, hp), (val_conv_ex, cvp), (val_post_ex, pdp)]:
            for ex in lst_ex:
                uk = ex["unit_key"]
                if uk not in emb_single_cache:
                    emb_single_cache[uk] = enc(units_map[uk])
                pr = _SD3.build_v6_premise(units_map[uk], ex["kalimat"], enc, tok, max_prem, line_embs=emb_single_cache[uk])
                dst.append((pr, ex["kalimat"], float(ex["y"]), 1.0, ex["split"], ex))
        ev = _FOC3.eval_scores_with_clauses(mdl, tok, val_uji_ex, ck, val_hard_ex, hp, max_len, False, temperature=temp)
        lg_cv = _FOC3.predict_logits_raw(mdl, tok, [x[0] for x in cvp], [x[1] for x in cvp], 16, max_len, False)
        lg_pd = _FOC3.predict_logits_raw(mdl, tok, [x[0] for x in pdp], [x[1] for x in pdp], 16, max_len, False)
        p_cv = torch.softmax(lg_cv / max(1e-3, temp), dim=-1)[:, 1].numpy()
        p_pd = torch.softmax(lg_pd / max(1e-3, temp), dim=-1)[:, 1].numpy()
        ev["auc_val_converse_hard"] = _LM3.safe_auc(y_conv, p_cv)
        ev["auc_val_postdpo_hard"] = _LM3.safe_auc(y_post, p_pd)
        ev["p_cv"] = p_cv
        ev["p_pd"] = p_pd
        ev["auc_uji_v6_ns_u"] = _LM3.safe_auc(y_ns[v6_m], ev["p_u"][v6_m])
        ev["auc_uji_v6_ben_u"] = _LM3.safe_auc(y_ben[v6_m], ev["p_u"][v6_m])
        ev["sel_score"] = 0.30 * ev["auc_uji_v5_ns_u"] + 0.30 * ev["auc_uji_v5_ben_u"] + 0.25 * ev["auc_val_chs_hard"] + 0.15 * ev["auc_val_postdpo_hard"]
        del mdl
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()
        return ev

    res_map["v1_unit_v6"] = _eval_single_unit_model(MOD_V1, 260, 320, 1.0)
    res_map["v3_rob_focused"] = _eval_single_unit_model(MOD_V3_ROB, 260, 320, float(cal_rob3["temperature"]))
    res_map["v4_mdeb_2m7"] = _eval_single_unit_model(MOD_V4_MDEB, 280, 340, float(cal_v4_mdeb["temperature"]))
    res_map["v4_bge_m3"] = _eval_single_unit_model(MOD_V4_BGE, 280, 340, float(cal_v4_bge["temperature"]))

    for m_nm, m_dir, cal in [
        ("v5_mdeb_2m7", MOD_V5_MDEB, cal_v5_mdeb),
        ("v5_bge_m3", MOD_V5_BGE, cal_v5_bge),
        ("v6_mdeb_2m7", MOD_V6_MDEB, cal_v6_mdeb),
    ]:
        tok, mdl = _LM5.load_nli_v5_3class_backbone(str(m_dir), grad_ckpt=False)
        ck = _LM5.build_v5_clause_eval_cache(val_uji_ex, units_map, enc, tok, _SD5.MAX_PREM_V5)
        hp, cvp, pdp = [], [], []
        for lst_ex, dst in [(val_hard_ex, hp), (val_conv_ex, cvp), (val_post_ex, pdp)]:
            for ex in lst_ex:
                pr = _SD5.build_cross_unit_v6_premise(units_map, ex["chapter"], int(ex["unit"]), ex["kalimat"], enc, tok, _SD5.MAX_PREM_V5, emb_cache=emb_single_cache)
                dst.append((pr, ex["kalimat"], float(ex["y"]), 1.0, ex["split"], ex))
        res_map[m_nm] = eval_v6_scores(
            mdl, tok, val_uji_ex, ck, val_hard_ex, hp, val_conv_ex, cvp, val_post_ex, pdp,
            int(cal["max_length"]), False, temperature=float(cal["temperature"]), alpha=float(cal["alpha"])
        )
        del mdl
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()

    ens_specs = {
        "v5_super_ens": [("v5_bge_m3", 0.35), ("v5_mdeb_2m7", 0.20), ("v4_bge_m3", 0.25), ("v4_mdeb_2m7", 0.10), ("v3_rob_focused", 0.10)],
        "v6_orth_ens": [("v6_mdeb_2m7", 0.35), ("v4_bge_m3", 0.35), ("v4_mdeb_2m7", 0.15), ("v3_rob_focused", 0.15)],
        "v6_hybrid_ens": [("v6_mdeb_2m7", 0.28), ("v5_bge_m3", 0.28), ("v4_bge_m3", 0.24), ("v4_mdeb_2m7", 0.10), ("v3_rob_focused", 0.10)],
        "v6_super_ens": [("v5_bge_m3", 0.30), ("v6_mdeb_2m7", 0.24), ("v4_bge_m3", 0.22), ("v5_mdeb_2m7", 0.08), ("v4_mdeb_2m7", 0.08), ("v3_rob_focused", 0.08)],
    }
    for enm, w_list in ens_specs.items():
        p_u = sum(w * res_map[m]["p_u"] for m, w in w_list)
        p_cl = sum(w * res_map[m]["p_cl"] for m, w in w_list)
        p_h = sum(w * res_map[m]["p_h"] for m, w in w_list)
        p_cv = sum(w * res_map[m]["p_cv"] for m, w in w_list)
        p_pd = sum(w * res_map[m]["p_pd"] for m, w in w_list)
        a_ns_u = _LM3.safe_auc(y_ns[v5_m], p_u[v5_m])
        a_bn_u = _LM3.safe_auc(y_ben[v5_m], p_u[v5_m])
        a_hd = _LM3.safe_auc(y_hard, p_h)
        a_pd = _LM3.safe_auc(y_post, p_pd)
        res_map[enm] = {
            "auc_uji_all_ns_u": _LM3.safe_auc(y_ns, p_u),
            "auc_uji_all_ben_u": _LM3.safe_auc(y_ben, p_u),
            "auc_uji_v5_ns_u": a_ns_u,
            "auc_uji_v5_ben_u": a_bn_u,
            "auc_uji_v6_ns_u": _LM3.safe_auc(y_ns[v6_m], p_u[v6_m]),
            "auc_uji_v6_ben_u": _LM3.safe_auc(y_ben[v6_m], p_u[v6_m]),
            "auc_uji_v5_ns_cl": _LM3.safe_auc(y_ns[v5_m], p_cl[v5_m]),
            "auc_uji_v5_ben_cl": _LM3.safe_auc(y_ben[v5_m], p_cl[v5_m]),
            "auc_val_chs_hard": a_hd,
            "auc_val_converse_hard": _LM3.safe_auc(y_conv, p_cv),
            "auc_val_postdpo_hard": a_pd,
            "sel_score": 0.30 * a_ns_u + 0.30 * a_bn_u + 0.25 * a_hd + 0.15 * a_pd,
            "p_u": p_u,
            "p_cl": p_cl,
            "p_h": p_h,
            "p_cv": p_cv,
            "p_pd": p_pd,
        }

    v1_p_u = np.array([float(v1_lut[(ex["chapter"], _U4._norm_cmp(ex["kalimat"]))]["v1_unit"]) for ex in val_uji_ex])
    v1_hd = float(res_map["v1_unit_v6"]["auc_val_chs_hard"])
    v1_cv = float(res_map["v1_unit_v6"]["auc_val_converse_hard"])
    v1_pd = float(res_map["v1_unit_v6"]["auc_val_postdpo_hard"])
    v1_ns = _LM3.safe_auc(y_ns[v5_m], v1_p_u[v5_m])
    v1_bn = _LM3.safe_auc(y_ben[v5_m], v1_p_u[v5_m])

    bench_rows = [
        {
            "model": "v1_unit_asli",
            "auc_uji_all_ns_u": round(_LM3.safe_auc(y_ns, v1_p_u), 4),
            "auc_uji_all_ben_u": round(_LM3.safe_auc(y_ben, v1_p_u), 4),
            "auc_uji_v5_ns_u": round(v1_ns, 4),
            "auc_uji_v5_ben_u": round(v1_bn, 4),
            "auc_uji_v6_ns_u": round(_LM3.safe_auc(y_ns[v6_m], v1_p_u[v6_m]), 4),
            "auc_uji_v6_ben_u": round(_LM3.safe_auc(y_ben[v6_m], v1_p_u[v6_m]), 4),
            "auc_val_chs_hard": round(v1_hd, 4),
            "auc_val_converse_hard": round(v1_cv, 4),
            "auc_val_postdpo_hard": round(v1_pd, 4),
            "sel_score": round(0.30 * v1_ns + 0.30 * v1_bn + 0.25 * v1_hd + 0.15 * v1_pd, 4),
        }
    ]
    model_order = [
        "v3_rob_focused", "v4_mdeb_2m7", "v4_bge_m3", "v5_mdeb_2m7", "v5_bge_m3",
        "v6_mdeb_2m7", "v5_super_ens", "v6_orth_ens", "v6_hybrid_ens", "v6_super_ens"
    ]
    for m_nm in model_order:
        r = res_map[m_nm]
        bench_rows.append(
            {
                "model": m_nm,
                "auc_uji_all_ns_u": round(float(r["auc_uji_all_ns_u"]), 4),
                "auc_uji_all_ben_u": round(float(r["auc_uji_all_ben_u"]), 4),
                "auc_uji_v5_ns_u": round(float(r["auc_uji_v5_ns_u"]), 4),
                "auc_uji_v5_ben_u": round(float(r["auc_uji_v5_ben_u"]), 4),
                "auc_uji_v6_ns_u": round(float(r["auc_uji_v6_ns_u"]), 4),
                "auc_uji_v6_ben_u": round(float(r["auc_uji_v6_ben_u"]), 4),
                "auc_val_chs_hard": round(float(r["auc_val_chs_hard"]), 4),
                "auc_val_converse_hard": round(float(r["auc_val_converse_hard"]), 4),
                "auc_val_postdpo_hard": round(float(r["auc_val_postdpo_hard"]), 4),
                "sel_score": round(float(r["sel_score"]), 4),
            }
        )
    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(OUT_DIR / "val_benchmark_t6.csv", index=False, encoding="utf-8-sig")
    print(df_bench.to_string(index=False), flush=True)

    winner_v6 = max(["v6_orth_ens", "v6_hybrid_ens", "v6_super_ens"], key=lambda m: float(res_map[m]["sel_score"]))
    best_v6_single = "v6_mdeb_2m7"
    mbr_ranker = "v5_super_ens"  # Split-Verifier: dipisah penuh dari winner_v6 saat memilih beam MBR
    win_sel = float(res_map[winner_v6]["sel_score"])
    win_sel_t5 = (float(res_map[winner_v6]["auc_uji_v5_ns_u"]) + float(res_map[winner_v6]["auc_uji_v5_ben_u"]) + float(res_map[winner_v6]["auc_val_chs_hard"])) / 3.0
    v5_sel_t6 = float(res_map["v5_super_ens"]["sel_score"])
    if win_sel_t5 < 0.8300 or win_sel <= v5_sel_t6:
        print(f"RE-PLAN TRIGGERED ON VAL: {winner_v6} sel_t5={win_sel_t5:.4f}, sel_t6={win_sel:.4f} vs v5_super_ens={v5_sel_t6:.4f}", flush=True)
        (OUT_DIR / "config_terkunci_t6.json").write_text(
            json.dumps({"replan_triggered": True, "winner": winner_v6, "win_sel_t5": round(win_sel_t5, 4), "win_sel_t6": round(win_sel, 4), "v5_sel_t6": round(v5_sel_t6, 4)}, indent=2),
            encoding="utf-8",
        )
        sys.exit(5)

    # 3. Ambang kuantil VAL_UJI_10 pada winner_v6 & v6_orth_ens
    sc_win_v5 = res_map[winner_v6]["p_u"][v5_m]
    tau_floor = float(np.quantile(sc_win_v5, 0.35))
    tau_std = float(np.quantile(sc_win_v5, 0.55))
    tau_high = float(np.quantile(sc_win_v5, 0.65))
    tau_strict = float(np.quantile(sc_win_v5, 0.72))

    sc_orth_v5 = res_map["v6_orth_ens"]["p_u"][v5_m]
    tau_orth_floor = float(np.quantile(sc_orth_v5, 0.35))
    tau_orth_std = float(np.quantile(sc_orth_v5, 0.55))

    # 4. Skor kandidat VAL_CHS dengan v6 & kalibrasi ambang khusus keluaran MBR di VAL_CHS (0% rem15)
    cals_all = {
        "v6_mdeb_2m7": cal_v6_mdeb,
        "v5_mdeb_2m7": cal_v5_mdeb,
        "v5_bge_m3": cal_v5_bge,
        "v4_mdeb_2m7": cal_v4_mdeb,
        "v4_bge_m3": cal_v4_bge,
        "v3_rob_focused": cal_rob3,
    }
    R_at = pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")
    df_dlg = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df_dlg["teks"] = df_dlg["teks"].astype(str).str.replace("\n", " ")
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_U4.KB_MODEL, "tokenizer.json"))
    tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
    pv6 = _PV6.PenyaringV6(tokoh["pembicara"].tolist(), enc)

    val_chs = sorted(sp_meta["val_chs"])
    val_chs_units = []
    ch_ctx_val, unit_dfs_val = {}, {}
    for c in val_chs:
        d_ch = df_dlg[df_dlg["chapter"] == c]
        ch_ctx_val[c] = pv6.prepare_chapter(d_ch)
        U = adegan.unit_chapter(d_ch, tok_seg)
        for ui, u_df in enumerate(U, 1):
            unit_dfs_val[(c, ui)] = u_df
    for c, g in R_at.groupby("chapter", sort=False):
        if c not in set(val_chs):
            continue
        for r in g.itertuples():
            val_chs_units.append({"chapter": str(c), "unit": int(r.unit), "gold": _IV6.SPLIT(str(r.ringkasan_ko))})

    val_beams_dict = json.loads((T5_DIR / "val_chs_beams_t5.json").read_text(encoding="utf-8"))
    val_sc_lut = _score_val_chs_v6(val_chs_units, val_beams_dict, units_map, cals_all, ens_specs, enc)

    # Kumpulkan item terpilih oleh 12b MBR & Cross-18b MBR pada VAL_CHS
    def _collect_val_chs_mbr(use_cross: bool) -> list[dict]:
        items = []
        for c in val_chs:
            seen = set()
            for ui, ur in enumerate(val_chs_units):
                if ur["chapter"] != c:
                    continue
                uno, gold = ur["unit"], ur["gold"]
                u_df = unit_dfs_val[(c, uno)]
                pool = (val_beams_dict["v8L_12b"][ui] + val_beams_dict["v6_6b"][ui]) if use_cross else val_beams_dict["v8L_12b"][ui]
                pick, _ = _PV6.select_cross_beam_mbr(pool, seen, c, uno, val_sc_lut, mbr_ranker, pv6, ch_ctx_val[c], enc, u_df=u_df, pool_split=12)
                for pi, s in enumerate(pick):
                    seen.add(_U4._norm_cmp(s))
                    lo6, _, va6, _ = pv6.cek_satu_v6(s, ch_ctx_val[c], u_df=u_df)
                    ds = val_sc_lut[f"{c}||{uno}||{s}"]
                    items.append(
                        {
                            "chapter": c, "unit": uno, "pos": pi, "kalimat": s, "gold": gold,
                            "lolos_v6": bool(lo6), "verif_any": bool(va6), "has_ilhaeng": "일행" in s,
                            "v6_win": float(ds[winner_v6]), "v6_orth_ens": float(ds["v6_orth_ens"]), "v1_unit": float(ds["v1_unit_m"]),
                        }
                    )
        return items

    val_mbr_v8 = _collect_val_chs_mbr(use_cross=False)
    val_mbr_cross = _collect_val_chs_mbr(use_cross=True)
    mbr_clean_scs = [x["v6_win"] for x in val_mbr_cross if x["lolos_v6"] and x["pos"] <= 1 and not x["has_ilhaeng"]]
    tau_mbr_std = max(tau_std, float(np.quantile(mbr_clean_scs, 0.42)))
    tau_mbr_high = max(tau_std, float(np.quantile(mbr_clean_scs, 0.50)))
    tau_mbr_strict = max(tau_high, float(np.quantile(mbr_clean_scs, 0.60)))

    orth_clean_scs = [x["v6_orth_ens"] for x in val_mbr_cross if x["lolos_v6"] and x["pos"] <= 1 and not x["has_ilhaeng"]]
    tau_orth_high = max(tau_orth_std, float(np.quantile(orth_clean_scs, 0.50)))

    # 5. Optimasi parameter kebijakan makro (w_v1, tau_v1, top_k) MURNI pada VAL_UJI_10
    val_uji_chs = sorted(sp_meta["val_uji_10"])
    uji_items_by_ch: dict[str, list[dict]] = {c: [] for c in val_uji_chs}
    for i, ex in enumerate(val_uji_ex):
        c = ex["chapter"]
        uji_items_by_ch[c].append(
            {
                "chapter": c, "unit": int(ex["unit"]), "pos": 0, "kalimat": ex["kalimat"],
                "skor": float(ex["skor"]), "lolos_v6": bool(ex.get("lolos_v6", True)),
                "verif_any": bool(ex.get("verif_any_v6", ex.get("verif_any", False))),
                "has_ilhaeng": "일행" in ex["kalimat"],
                "v6_win": float(res_map[winner_v6]["p_u"][i]),
                "v1_unit": float(v1_p_u[i]),
            }
        )

    def _eval_uji_macro(tau_g: float, w_v1: float, tau_v1: float, top_k: int) -> tuple[float, float, int, int]:
        g_cfg = {
            "w_main": round(1.0 - w_v1, 4), "w_v1": w_v1, "bonus_va": 0.03, "pen_no_va": 0.04,
            "pos1_pen": 0.05, "pos1_delta": 0.04, "tau_gate": tau_g, "tau_floor": tau_floor,
            "tau_v1": tau_v1, "require_verif_any": False, "top_k": top_k,
            "gate_col": "v6_win", "v1_col": "v1_unit", "rescue_top1": True,
        }
        ch_means, tot_n, nonempty = [], 0, 0
        for c in val_uji_chs:
            kept = _PV6.select_chapter_macro_gate(uji_items_by_ch[c], g_cfg)
            tot_n += len(kept)
            if kept:
                nonempty += 1
                ch_means.append(float(np.mean([x["skor"] for x in kept])))
            else:
                ch_means.append(0.0)
        return float(np.mean(ch_means)), float(np.mean([m for m in ch_means if m >= 0])), nonempty, tot_n

    best_bal = None
    best_str = None
    for w_v1 in (0.0, 0.12, 0.18):
        for tau_v1 in (0.0, 0.80, 0.88):
            for top_k in (3, 4, 5):
                m_bal, _, ne_b, n_b = _eval_uji_macro(tau_std, w_v1, tau_v1, top_k)
                # Penalti ringan bila chapter non-empty < 10 atau rata-rata terlalu sedikit (< 2.0/ch di mode balanced)
                obj_b = m_bal - (0.2 if ne_b < 10 else 0.0) - (0.02 if n_b < 22 else 0.0)
                cand_b = (obj_b, m_bal, n_b, ne_b, w_v1, tau_v1, top_k)
                if best_bal is None or cand_b > best_bal:
                    best_bal = cand_b

                m_str, _, ne_s, n_s = _eval_uji_macro(tau_strict, w_v1, tau_v1, top_k)
                obj_s = m_str - (0.2 if ne_s < 10 else 0.0) - (0.02 if n_s < 18 else 0.0)
                cand_s = (obj_s, m_str, n_s, ne_s, w_v1, tau_v1, top_k)
                if best_str is None or cand_s > best_str:
                    best_str = cand_s

    assert best_bal is not None and best_str is not None
    print(
        f"\n[VAL_UJI_10 Optimasi Makro] Balanced: macro_zero0={best_bal[1]:.4f} (n={best_bal[2]}, ch={best_bal[3]}/10, w_v1={best_bal[4]}, tau_v1={best_bal[5]}, k={best_bal[6]})"
        f"\n                            Strict  : macro_zero0={best_str[1]:.4f} (n={best_str[2]}, ch={best_str[3]}/10, w_v1={best_str[4]}, tau_v1={best_str[5]}, k={best_str[6]})",
        flush=True,
    )

    # Verifikasi konsistensi macro_sim_gold & macro_subj_match pada VAL_CHS (12 ch)
    def _eval_val_chs_proxy(items: list[dict], tau_g: float, w_v1: float, tau_v1: float, top_k: int) -> dict:
        g_cfg = {
            "w_main": round(1.0 - w_v1, 4), "w_v1": w_v1, "bonus_va": 0.03, "pen_no_va": 0.04,
            "pos1_pen": 0.05, "pos1_delta": 0.04, "tau_gate": tau_g, "tau_floor": tau_floor,
            "tau_v1": tau_v1, "require_verif_any": False, "top_k": top_k,
            "gate_col": "v6_win", "v1_col": "v1_unit", "rescue_top1": True,
        }
        ch_sim, ch_sub, tot_n, ne = [], [], 0, 0
        for c in val_chs:
            kept = _PV6.select_chapter_macro_gate([x for x in items if x["chapter"] == c], g_cfg)
            tot_n += len(kept)
            if kept:
                ne += 1
                sims, subs = [], []
                for x in kept:
                    eg = enc(x["gold"])
                    es = enc([x["kalimat"]])[0]
                    ss = eg @ es
                    j = int(np.argmax(ss))
                    sims.append(float(ss[j]))
                    gs = _M3.parse_sent_sig(x["gold"][j])["subj"]
                    subs.append(1.0 if (gs and _M3.parse_sent_sig(x["kalimat"])["subj"] == gs) else 0.0)
                ch_sim.append(float(np.mean(sims)))
                ch_sub.append(float(np.mean(subs)))
            else:
                ch_sim.append(0.0)
                ch_sub.append(0.0)
        return {"n": tot_n, "ch_nonempty": ne, "macro_sim_gold": round(float(np.mean(ch_sim)), 4), "macro_subj_match": round(float(np.mean(ch_sub)), 4)}

    proxy_v8_bal = _eval_val_chs_proxy(val_mbr_v8, tau_mbr_high, best_bal[4], best_bal[5], best_bal[6])
    proxy_cr_bal = _eval_val_chs_proxy(val_mbr_cross, tau_mbr_high, best_bal[4], best_bal[5], best_bal[6])
    proxy_cr_str = _eval_val_chs_proxy(val_mbr_cross, tau_mbr_strict, best_str[4], best_str[5], best_str[6])
    print(f"[VAL_CHS Proxy] v8_bal={proxy_v8_bal} | cross_bal={proxy_cr_bal} | cross_str={proxy_cr_str}", flush=True)

    locked = {
        "replan_triggered": False,
        "score_mode": "p_u",
        "best_v6_single": best_v6_single,
        "winner": winner_v6,
        "winner_sel_score": round(win_sel, 4),
        "winner_sel_t5": round(win_sel_t5, 4),
        "mbr_ranker": mbr_ranker,
        "tau_floor": round(tau_floor, 4),
        "tau_std": round(tau_std, 4),
        "tau_high": round(tau_high, 4),
        "tau_strict": round(tau_strict, 4),
        "tau_mbr_std": round(tau_mbr_std, 4),
        "tau_mbr_high": round(tau_mbr_high, 4),
        "tau_mbr_strict": round(tau_mbr_strict, 4),
        "tau_orth_floor": round(tau_orth_floor, 4),
        "tau_orth_std": round(tau_orth_std, 4),
        "tau_orth_high": round(tau_orth_high, 4),
        "macro_policy_balanced": {
            "w_main": round(1.0 - best_bal[4], 4), "w_v1": best_bal[4], "tau_v1": best_bal[5], "top_k": best_bal[6],
            "bonus_va": 0.03, "pen_no_va": 0.04, "pos1_pen": 0.05, "pos1_delta": 0.04, "rescue_top1": True,
            "val_uji_macro_zero0": round(best_bal[1], 4), "val_uji_n": best_bal[2],
        },
        "macro_policy_strict": {
            "w_main": round(1.0 - best_str[4], 4), "w_v1": best_str[4], "tau_v1": best_str[5], "top_k": best_str[6],
            "bonus_va": 0.03, "pen_no_va": 0.04, "pos1_pen": 0.05, "pos1_delta": 0.04, "rescue_top1": True,
            "val_uji_macro_zero0": round(best_str[1], 4), "val_uji_n": best_str[2],
        },
        "val_chs_proxies": {"v8_bal": proxy_v8_bal, "cross_bal": proxy_cr_bal, "cross_str": proxy_cr_str},
        "models": {
            "v6_mdeb_2m7": cal_v6_mdeb,
            "v5_mdeb_2m7": cal_v5_mdeb,
            "v5_bge_m3": cal_v5_bge,
            "v4_mdeb_2m7": cal_v4_mdeb,
            "v4_bge_m3": cal_v4_bge,
            "v3_rob_focused": cal_rob3,
        },
        "ensembles": {k: [[m, round(float(w), 6)] for m, w in v] for k, v in ens_specs.items()},
    }
    (OUT_DIR / "config_terkunci_t6.json").write_text(json.dumps(locked, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nTersimpan config_terkunci_t6.json | winner={winner_v6} (sel={win_sel:.4f}), mbr_ranker={mbr_ranker}", flush=True)

    del st
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
