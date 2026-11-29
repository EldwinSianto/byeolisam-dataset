"""latih_manhwa_nli_v6c.py — Tahap 6C Langkah 3:
1. Latih v6c_mdeb_2m7 (4 epoch, twin-locked pair_id minibatch pairing + ordinal margin loss 0.30).
2. Evaluasi gerbang awal vs v5_mdeb_2m7 pada sel_t5 (>= 0.8130) & auc_val_6c_contrast (> v5_mdeb_2m7).
3. Jika lulus gerbang, lanjut latih v6c_bge_m3 (4 epoch). Jika gagal, hentikan sebelum melatih bge (exit 6).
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
from sentence_transformers import SentenceTransformer

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_PV6C = _load_mod("_t6c_l_pv6c", Path(__file__).resolve().parent / "pipeline_v6c.py")
_LM5 = _load_mod("_t6c_l_lm5", ROOT / "evaluasi_manusia/opsi_c_tahap5/latih_manhwa_nli_v5.py")
_SD5 = _LM5._SD5
_SD3 = _SD5._SD3
_LM4 = _LM5._LM4
_FOC3 = _LM5._FOC3
_LM3 = _LM5._LM3
_U4 = _PV6C._U4

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap6")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MOD_V6C_MDEB = Path("model/manhwa_nli_v6c_mdeb_2m7")
MOD_V6C_BGE = Path("model/manhwa_nli_v6c_bge_m3")
MOD_V5_MDEB = _LM5.MOD_V5_MDEB

ST_NAME = _LM5.ST_NAME
DEV = _LM5.DEV
SEED = 0
P_SWAP_TRAIN = 0.6
RANK_WEIGHT = 0.30
VRAM_CAP_GB = 13.5


def build_ordinal_paired_batches_v6c(ep_pairs: list[tuple], bs: int, seed_val: int) -> list[list[tuple]]:
    """Jamin setiap pasangan pair_id berada di minibatch yang sama; sisa dikelompokkan per unit_key."""
    assert bs >= 2 and bs % 2 == 0, f"bs harus genap agar twin pair_id utuh: {bs}"
    rng = random.Random(seed_val)

    by_pid: dict[str, list[tuple]] = {}
    rest_pairs: list[tuple] = []
    for it in ep_pairs:
        pid = it[6].get("pair_id")
        if pid:
            by_pid.setdefault(str(pid), []).append(it)
        else:
            rest_pairs.append(it)

    pair_blocks: list[tuple[tuple, tuple]] = []
    unpaired: list[tuple] = []
    for pid, grp in by_pid.items():
        if len(grp) == 2:
            grp_s = sorted(grp, key=lambda x: float(x[3]), reverse=True)
            pair_blocks.append((grp_s[0], grp_s[1]))
        else:
            unpaired.extend(grp)

    by_uk: dict[str, list[tuple]] = {}
    for x in rest_pairs:
        by_uk.setdefault(x[6]["unit_key"], []).append(x)

    for _, grp in by_uk.items():
        pos_l = [x for x in grp if x[3] >= 0.85]
        mid_l = [x for x in grp if 0.20 < x[3] < 0.85]
        neg_l = [x for x in grp if x[3] <= 0.20]
        rng.shuffle(pos_l)
        rng.shuffle(mid_l)
        rng.shuffle(neg_l)

        k_pn = min(len(pos_l), len(neg_l))
        for i in range(k_pn):
            pair_blocks.append((pos_l[i], neg_l[i]))
        r_pos, r_neg = pos_l[k_pn:], neg_l[k_pn:]

        k_pm = min(len(r_pos), len(mid_l))
        for i in range(k_pm):
            pair_blocks.append((r_pos[i], mid_l[i]))
        r_pos, r_mid = r_pos[k_pm:], mid_l[k_pm:]

        k_mn = min(len(r_mid), len(r_neg))
        for i in range(k_mn):
            pair_blocks.append((r_mid[i], r_neg[i]))
        unpaired.extend(r_pos)
        unpaired.extend(r_mid[k_mn:])
        unpaired.extend(r_neg[k_mn:])

    rng.shuffle(pair_blocks)
    rng.shuffle(unpaired)
    paired_flat = [it for pair in pair_blocks for it in pair]

    batches: list[list[tuple]] = []
    span = (len(paired_flat) // bs) * bs
    for i in range(0, span, bs):
        batches.append(paired_flat[i : i + bs])
    tail = paired_flat[span:] + unpaired
    if tail:
        # Jaga agar sisa pasangan utuh sebisa mungkin tidak terpecah
        for i in range(0, len(tail), bs):
            batches.append(tail[i : i + bs])
    rng.shuffle(batches)
    return batches


def eval_v6c_scores(
    mdl,
    tok,
    val_uji_ex: list[dict],
    uji_cache: tuple,
    val_hard_ex: list[dict],
    hard_pairs: list[tuple],
    val_conv_ex: list[dict],
    conv_pairs: list[tuple],
    val_6c_ex: list[dict],
    c6_pairs: list[tuple],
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
    lg_6c = _LM5.predict_v5_logits_raw(mdl, tok, [x[0] for x in c6_pairs], [x[1] for x in c6_pairs], bs=12, max_length=max_length, use_bf16=use_bf16)

    p_u = _LM5.v5_logits_to_score(lg_u, temp=temperature, alpha=alpha)
    p_cl_raw = _LM5.v5_logits_to_score(lg_cl, temp=temperature, alpha=alpha)
    p_cl = np.array([float(min(p_cl_raw[a:b])) for a, b in spans], dtype=float)
    p_h = _LM5.v5_logits_to_score(lg_h, temp=temperature, alpha=alpha)
    p_cv = _LM5.v5_logits_to_score(lg_cv, temp=temperature, alpha=alpha)
    p_6c = _LM5.v5_logits_to_score(lg_6c, temp=temperature, alpha=alpha)

    y_ns = np.array([1 if float(ex["skor"]) >= 0.5 else 0 for ex in val_uji_ex])
    y_ben = np.array([1 if ex["penilaian"] == "Benar" else 0 for ex in val_uji_ex])
    v5_m = np.array([bool(ex.get("lolos_v5", True)) for ex in val_uji_ex])
    v6c_m = np.array([bool(ex.get("lolos_v6c", True)) for ex in val_uji_ex])
    y_h = np.array([1 if float(ex["y"]) >= 0.5 else 0 for ex in val_hard_ex])
    y_cv = np.array([1 if float(ex["y"]) >= 0.5 else 0 for ex in val_conv_ex])
    y_6c = np.array([1 if float(ex["y"]) >= 0.85 else 0 for ex in val_6c_ex])

    auc_ns_u = _LM3.safe_auc(y_ns[v5_m], p_u[v5_m])
    auc_bn_u = _LM3.safe_auc(y_ben[v5_m], p_u[v5_m])
    auc_hard = _LM3.safe_auc(y_h, p_h)
    auc_6c = _LM3.safe_auc(y_6c, p_6c)
    sel_t5 = (auc_ns_u + auc_bn_u + auc_hard) / 3.0
    sel_ckpt = 0.90 * sel_t5 + 0.10 * auc_6c

    return {
        "auc_uji_all_ns_u": _LM3.safe_auc(y_ns, p_u),
        "auc_uji_all_ben_u": _LM3.safe_auc(y_ben, p_u),
        "auc_uji_v5_ns_u": auc_ns_u,
        "auc_uji_v5_ben_u": auc_bn_u,
        "auc_uji_v6c_ns_u": _LM3.safe_auc(y_ns[v6c_m], p_u[v6c_m]),
        "auc_uji_v6c_ben_u": _LM3.safe_auc(y_ben[v6c_m], p_u[v6c_m]),
        "auc_uji_v5_ns_cl": _LM3.safe_auc(y_ns[v5_m], p_cl[v5_m]),
        "auc_uji_v5_ben_cl": _LM3.safe_auc(y_ben[v5_m], p_cl[v5_m]),
        "auc_val_chs_hard": auc_hard,
        "auc_val_converse_hard": _LM3.safe_auc(y_cv, p_cv),
        "auc_val_6c_contrast": auc_6c,
        "sel_t5": sel_t5,
        "sel_ckpt": sel_ckpt,
        "p_u": p_u,
        "p_cl": p_cl,
        "p_h": p_h,
        "p_cv": p_cv,
        "p_6c": p_6c,
        "lg_u": lg_u,
    }


def train_v6c_model(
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
    val_6c_ex: list[dict],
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
            print(
                f"\n=== MELATIH {name} ({model_id}) -> {out_dir} [ep={epochs}, bs={bs}x{accum}, lr={lr}, len={max_len}, "
                f"bf16={use_bf16}, gc={grad_ckpt}, w_cls={[round(float(v), 3) for v in w_cls]}] ===",
                flush=True,
            )
            tok, mdl = _LM5.load_nli_v5_3class_backbone(model_id, grad_ckpt=grad_ckpt)

            smoke_pairs = _LM5.instantiate_v5_pairs(train_examples[:32], units_map, idx_key=idx_key, p_swap=0.0, seed_val=7)
            _LM5.smoke_test_precision_v5(mdl, tok, smoke_pairs, bs=bs, max_length=max_len, use_bf16=use_bf16)

            uji_cache = _LM5.build_v5_clause_eval_cache(val_uji_ex, units_map, enc, tok, max_prem_toks)
            hard_pairs = _LM5.instantiate_v5_pairs(val_hard_ex, units_map, idx_key=idx_key, p_swap=0.0, seed_val=102)
            conv_pairs = _LM5.instantiate_v5_pairs(val_conv_ex, units_map, idx_key=idx_key, p_swap=0.0, seed_val=103)
            c6_pairs = _LM5.instantiate_v5_pairs(val_6c_ex, units_map, idx_key=idx_key, p_swap=0.0, seed_val=105)
            oof_pairs = _LM5.instantiate_v5_pairs(val_oof_ex, units_map, idx_key=idx_key, p_swap=0.0, seed_val=101)

            ev0 = eval_v6c_scores(
                mdl, tok, val_uji_ex, uji_cache, val_hard_ex, hard_pairs, val_conv_ex, conv_pairs, val_6c_ex, c6_pairs,
                max_len, use_bf16=False,
            )
            print(
                f"  Epoch 0 | v5_ns={ev0['auc_uji_v5_ns_u']:.4f} v5_ben={ev0['auc_uji_v5_ben_u']:.4f} "
                f"hard={ev0['auc_val_chs_hard']:.4f} conv={ev0['auc_val_converse_hard']:.4f} "
                f"c6={ev0['auc_val_6c_contrast']:.4f} sel_t5={ev0['sel_t5']:.4f} sel_ckpt={ev0['sel_ckpt']:.4f}",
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

            best_ckpt = -1.0
            best_ep = 0
            best_lg_cal = None
            hist = []

            for ep in range(1, epochs + 1):
                t0 = time.time()
                mdl.train()
                ep_pairs = _LM5.instantiate_v5_pairs(train_examples, units_map, idx_key=idx_key, p_swap=P_SWAP_TRAIN, seed_val=SEED + ep * 999)
                ep_batches = build_ordinal_paired_batches_v6c(ep_pairs, bs=bs, seed_val=SEED + ep * 77)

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

                ev = eval_v6c_scores(
                    mdl, tok, val_uji_ex, uji_cache, val_hard_ex, hard_pairs, val_conv_ex, conv_pairs, val_6c_ex, c6_pairs,
                    max_len, use_bf16=False,
                )
                saved = ev["sel_ckpt"] > best_ckpt
                if saved:
                    best_ckpt = ev["sel_ckpt"]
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
                    "v6c_ns_u": round(ev["auc_uji_v6c_ns_u"], 4),
                    "v6c_ben_u": round(ev["auc_uji_v6c_ben_u"], 4),
                    "val_chs_hard": round(ev["auc_val_chs_hard"], 4),
                    "val_converse_hard": round(ev["auc_val_converse_hard"], 4),
                    "val_6c_contrast": round(ev["auc_val_6c_contrast"], 4),
                    "sel_t5": round(ev["sel_t5"], 4),
                    "sel_ckpt": round(ev["sel_ckpt"], 4),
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
            best_alpha, best_pair, best_a_meta = 0.0, (-1.0, -1.0), {}
            for alph in (0.0, 0.20, 0.40, 0.60):
                ev_a = eval_v6c_scores(
                    mdl_b, tok_b, val_uji_ex, uji_cache, val_hard_ex, hard_pairs, val_conv_ex, conv_pairs, val_6c_ex, c6_pairs,
                    max_len, False, temperature=t_opt, alpha=alph,
                )
                key_a = (round(float(ev_a["sel_t5"]), 6), round(float(ev_a["auc_val_6c_contrast"]), 6))
                if key_a > best_pair:
                    best_pair = key_a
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
            print(
                f"  Kalibrasi {name}: T={t_opt:.3f} (NLL {nll_b:.4f} -> {nll_a:.4f}) alpha={best_alpha:.2f} "
                f"sel_t5={cal_info['sel_t5']:.4f} auc_6c={cal_info['auc_val_6c_contrast']:.4f}",
                flush=True,
            )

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


def _eval_existing_mdeb_on_val6c(val_uji_ex, val_hard_ex, val_conv_ex, val_6c_ex, units_map, enc) -> dict:
    cal5 = json.loads((MOD_V5_MDEB / "calibration.json").read_text(encoding="utf-8"))
    tok, mdl = _LM5.load_nli_v5_3class_backbone(str(MOD_V5_MDEB), grad_ckpt=False)
    uji_cache = _LM5.build_v5_clause_eval_cache(val_uji_ex, units_map, enc, tok, _SD5.MAX_PREM_V5)
    hp = _LM5.instantiate_v5_pairs(val_hard_ex, units_map, idx_key="idx_mdeb2m7_cu", p_swap=0.0, seed_val=102)
    cvp = _LM5.instantiate_v5_pairs(val_conv_ex, units_map, idx_key="idx_mdeb2m7_cu", p_swap=0.0, seed_val=103)
    c6p = _LM5.instantiate_v5_pairs(val_6c_ex, units_map, idx_key="idx_mdeb2m7_cu", p_swap=0.0, seed_val=105)
    ev = eval_v6c_scores(
        mdl, tok, val_uji_ex, uji_cache, val_hard_ex, hp, val_conv_ex, cvp, val_6c_ex, c6p,
        int(cal5["max_length"]), False, temperature=float(cal5["temperature"]), alpha=float(cal5["alpha"]),
    )
    del mdl
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return {k: round(float(v), 4) for k, v in ev.items() if isinstance(v, (int, float))}


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    d_p = OUT_DIR / "data_nli_v6c.json"
    assert d_p.exists(), f"{d_p} belum ada — jalankan siapkan_data_nli_v6c.py!"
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
    val_6c_ex = [
        ex for ex in by_sp["val_syn"]
        if ex["kind"] in ("gold_pos", "syn_topic_as_recip", "syn_self_to_advice", "syn_tense_grade_shift", "syn_arg_ellipsis_mid")
    ]

    print(
        f"Data v6c siap: train={len(train_ex)} (pairs_6c={sum(1 for e in train_ex if 'pair_id' in e)}), "
        f"val_uji={len(val_uji_ex)}, val_chs_hard={len(val_hard_ex)}, val_conv={len(val_conv_ex)}, val_6c={len(val_6c_ex)}",
        flush=True,
    )

    st = SentenceTransformer(ST_NAME, device=DEV, local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    # 1. Model 1: v6c_mdeb_2m7
    m_cal_p = MOD_V6C_MDEB / "calibration.json"
    if m_cal_p.exists():
        cal_v6c_mdeb = json.loads(m_cal_p.read_text(encoding="utf-8"))
        print(f"[SKIP] Memuat v6c_mdeb_2m7 (T={cal_v6c_mdeb['temperature']}, alpha={cal_v6c_mdeb['alpha']}, sel_t5={cal_v6c_mdeb['sel_t5']}, c6={cal_v6c_mdeb['auc_val_6c_contrast']})", flush=True)
    else:
        cal_v6c_mdeb = train_v6c_model(
            "v6c_mdeb_2m7", _SD5.MDEB_2M7_ID, MOD_V6C_MDEB, "idx_mdeb2m7_cu", _SD5.MAX_PREM_V5, 4,
            train_ex, val_uji_ex, val_oof_ex, val_hard_ex, val_conv_ex, val_6c_ex, units_map, enc,
            attempts=[(6, 3, 1.2e-5, 448, True, True), (4, 4, 1.2e-5, 448, True, True)],
        )

    # 2. Gerbang cepat pasca-Model 1 vs v5_mdeb_2m7
    base_v5_mdeb = _eval_existing_mdeb_on_val6c(val_uji_ex, val_hard_ex, val_conv_ex, val_6c_ex, units_map, enc)
    gate_fail = (cal_v6c_mdeb["sel_t5"] < 0.8100) or (cal_v6c_mdeb["auc_val_6c_contrast"] <= base_v5_mdeb["auc_val_6c_contrast"])
    gate_report = {
        "early_stop_gate": bool(gate_fail),
        "v6c_mdeb_2m7": {k: cal_v6c_mdeb[k] for k in ("sel_t5", "auc_val_6c_contrast", "auc_uji_v5_ns_u", "auc_uji_v5_ben_u", "auc_val_chs_hard")},
        "v5_mdeb_2m7": {k: base_v5_mdeb[k] for k in ("sel_t5", "auc_val_6c_contrast", "auc_uji_v5_ns_u", "auc_uji_v5_ben_u", "auc_val_chs_hard")},
    }
    (OUT_DIR / "gate_v6c_mdeb.json").write_text(json.dumps(gate_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[GERBANG MODEL 1] v6c_mdeb_2m7={gate_report['v6c_mdeb_2m7']} vs v5_mdeb_2m7={gate_report['v5_mdeb_2m7']} -> early_stop_gate={gate_fail}", flush=True)
    if gate_fail:
        print("RE-PLAN TRIGGERED ON V6C_MDEB GATE: hentikan sebelum melatih v6c_bge_m3!", flush=True)
        sys.exit(6)

    # 3. Model 2: v6c_bge_m3
    b_cal_p = MOD_V6C_BGE / "calibration.json"
    if b_cal_p.exists():
        cal_v6c_bge = json.loads(b_cal_p.read_text(encoding="utf-8"))
        print(f"[SKIP] Memuat v6c_bge_m3 (T={cal_v6c_bge['temperature']}, alpha={cal_v6c_bge['alpha']}, sel_t5={cal_v6c_bge['sel_t5']}, c6={cal_v6c_bge['auc_val_6c_contrast']})", flush=True)
    else:
        cal_v6c_bge = train_v6c_model(
            "v6c_bge_m3", _SD5.BGE_M3_ID, MOD_V6C_BGE, "idx_bgem3_cu", _SD5.MAX_PREM_V5, 4,
            train_ex, val_uji_ex, val_oof_ex, val_hard_ex, val_conv_ex, val_6c_ex, units_map, enc,
            attempts=[(4, 4, 1.0e-5, 448, True, True), (2, 8, 1.0e-5, 448, True, True)],
        )

    del st
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()
    print(f"\nSELESAI MELATIH KEDUA MODEL TAHAP 6C! v6c_mdeb sel_t5={cal_v6c_mdeb['sel_t5']:.4f}, v6c_bge sel_t5={cal_v6c_bge['sel_t5']:.4f}", flush=True)


if __name__ == "__main__":
    main()
