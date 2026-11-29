"""latih_manhwa_nli_v5.py — Tahap 5 Langkah 2:
Latih Manhwa-NLI v5 3-kelas ordinal (SALAH=0, SEBAGIAN=1, BENAR=2) dengan konteks lintas-unit (380 tok) & ordinal margin ranking loss,
benchmark VAL_UJI_10 + VAL_CHS_HARD + VAL_CONVERSE_HARD vs v4/v3/v1, dan kunci Super-Ensemble & ambang tau_*.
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
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SD5 = _load_mod("_t5l_sd5", Path(__file__).resolve().parent / "siapkan_data_nli_v5.py")
_LM4 = _load_mod("_t5l_lm4", ROOT / "evaluasi_manusia/opsi_c_tahap4/latih_manhwa_nli_v4.py")
_SD3 = _SD5._SD3
_FOC3 = _LM4._FOC3
_LM3 = _FOC3._LM
_U4 = _SD5._U4

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap5")
MOD_V5_MDEB = Path("model/manhwa_nli_v5_mdeb_2m7")
MOD_V5_BGE = Path("model/manhwa_nli_v5_bge_m3")
MOD_V4_MDEB = Path("model/manhwa_nli_v4_mdeb_2m7")
MOD_V4_BGE = Path("model/manhwa_nli_v4_bge_m3")
MOD_V3_ROB = Path("model/manhwa_nli_v3_rob_focused")
MOD_V1 = Path("model/manhwa_nli_s0")

ST_NAME = _SD5.ST_NAME
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
P_SWAP_TRAIN = 0.6
RANK_WEIGHT = 0.30
VRAM_CAP_GB = 13.5


def load_nli_v5_3class_backbone(model_id_or_dir: str, grad_ckpt: bool = False):
    """Muat model NLI dalam fp32 dengan konversi head ke 3 kelas ordinal {0: SALAH, 1: SEBAGIAN, 2: BENAR}."""
    tok = AutoTokenizer.from_pretrained(model_id_or_dir, use_fast=True)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_id_or_dir, dtype=torch.float32)

    id2l = {int(k): str(v).lower() for k, v in getattr(mdl.config, "id2label", {}).items()}
    is_v5 = (len(id2l) == 3 and id2l.get(0) == "salah" and id2l.get(1) == "sebagian" and id2l.get(2) == "benar")
    if not is_v5:
        if hasattr(mdl, "classifier") and hasattr(mdl.classifier, "out_proj") and isinstance(mdl.classifier.out_proj, torch.nn.Linear):
            head_parent, head_attr = mdl.classifier, "out_proj"
        elif hasattr(mdl, "classifier") and isinstance(mdl.classifier, torch.nn.Linear):
            head_parent, head_attr = mdl, "classifier"
        else:
            raise RuntimeError(f"Struktur head tidak dikenal pada {model_id_or_dir}")

        old_lin = getattr(head_parent, head_attr)
        out_n = old_lin.out_features
        ent_cands = [idx for idx, lbl in id2l.items() if "entail" in lbl and "not_" not in lbl and "non_" not in lbl]
        assert len(ent_cands) == 1, f"Label entailment ambigu pada {model_id_or_dir}: {id2l}"
        ent_i = ent_cands[0]

        new_lin = torch.nn.Linear(old_lin.in_features, 3, bias=(old_lin.bias is not None), dtype=torch.float32)
        with torch.no_grad():
            if out_n == 3:
                con_cands = [idx for idx, lbl in id2l.items() if "contra" in lbl]
                neu_cands = [idx for idx, lbl in id2l.items() if "neutral" in lbl]
                assert len(con_cands) == 1 and len(neu_cands) == 1, id2l
                con_i, neu_i = con_cands[0], neu_cands[0]
                new_lin.weight[0].copy_(old_lin.weight[con_i].float())
                new_lin.weight[1].copy_(old_lin.weight[neu_i].float())
                new_lin.weight[2].copy_(old_lin.weight[ent_i].float())
                if old_lin.bias is not None:
                    new_lin.bias[0].copy_(old_lin.bias[con_i].float())
                    new_lin.bias[1].copy_(old_lin.bias[neu_i].float())
                    new_lin.bias[2].copy_(old_lin.bias[ent_i].float())
            elif out_n == 2:
                not_cands = [k for k in range(2) if k != ent_i]
                assert len(not_cands) == 1, id2l
                not_i = not_cands[0]
                new_lin.weight[0].copy_(old_lin.weight[not_i].float())
                new_lin.weight[2].copy_(old_lin.weight[ent_i].float())
                new_lin.weight[1].copy_(0.5 * (old_lin.weight[ent_i].float() + old_lin.weight[not_i].float()))
                if old_lin.bias is not None:
                    new_lin.bias[0].copy_(old_lin.bias[not_i].float())
                    new_lin.bias[2].copy_(old_lin.bias[ent_i].float())
                    new_lin.bias[1].copy_(0.5 * (old_lin.bias[ent_i].float() + old_lin.bias[not_i].float()) - 0.35)
            else:
                raise RuntimeError(f"Jumlah kelas pretrained {out_n} tidak didukung ({id2l})")

        setattr(head_parent, head_attr, new_lin)
        mdl.num_labels = 3
        mdl.config.num_labels = 3
        mdl.config.id2label = {0: "SALAH", 1: "SEBAGIAN", 2: "BENAR"}
        mdl.config.label2id = {"SALAH": 0, "SEBAGIAN": 1, "BENAR": 2}

    mdl = mdl.float().to(DEV)
    if grad_ckpt:
        if hasattr(mdl.config, "use_cache"):
            mdl.config.use_cache = False
        try:
            mdl.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            mdl.gradient_checkpointing_enable()
    return tok, mdl


def v5_logits_to_score(logits: torch.Tensor, temp: float = 1.0, alpha: float = 0.0) -> np.ndarray:
    """Konversi logit 3-kelas [SALAH, SEBAGIAN, BENAR] ke skor [0,1]: alpha*P(2) + (1-alpha)*(P(2) + 0.5*P(1))."""
    probs = torch.softmax(logits.float() / max(1e-3, float(temp)), dim=-1)
    p1 = probs[:, 1]
    p2 = probs[:, 2]
    sc = p2 + 0.5 * (1.0 - float(alpha)) * p1
    return sc.detach().cpu().numpy().astype(float)


def instantiate_v5_pairs(
    examples: list[dict],
    units_map: dict[str, list[str]],
    idx_key: str,
    p_swap: float,
    seed_val: int,
) -> list[tuple[str, str, list[float], float, float, str, dict]]:
    rng = random.Random(seed_val)
    out = []
    for ex in examples:
        u_cur = units_map[ex["unit_key"]]
        pk = ex.get("prev_unit_key", "")
        u_prev = units_map.get(pk) if pk else None
        p_idx, c_idx = ex[idx_key]
        prem = _SD5.format_cross_unit_premise(u_prev, p_idx, u_cur, c_idx)
        hyp = ex["kalimat"]
        if p_swap > 0 and (p_swap >= 1.0 or rng.random() < p_swap):
            mp = _LM3.build_swap_map_robust(prem, hyp, rng)
            if mp:
                prem = _U4.apply_swap(prem, mp)
                hyp = _U4.apply_swap(hyp, mp)
        y3 = ex.get("y3", _SD5.verd_to_y3(ex.get("penilaian", "Salah")))
        out.append((prem, hyp, [float(v) for v in y3], float(ex["y"]), float(ex["weight"]), ex["split"], ex))
    return out


def build_ordinal_paired_batches(ep_pairs: list[tuple], bs: int, seed_val: int) -> list[list[tuple]]:
    """Kelompokkan pasangan ordinal dalam unit yang sama ((Benar, Salah), (Benar, Sebagian), (Sebagian, Salah))."""
    rng = random.Random(seed_val)
    by_uk: dict[str, list[tuple]] = {}
    for x in ep_pairs:
        by_uk.setdefault(x[6]["unit_key"], []).append(x)

    pair_blocks: list[tuple[tuple, tuple]] = []
    unpaired: list[tuple] = []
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
    if bs >= 2:
        span = (len(paired_flat) // bs) * bs
        for i in range(0, span, bs):
            batches.append(paired_flat[i : i + bs])
        tail = paired_flat[span:] + unpaired
    else:
        tail = paired_flat + unpaired

    rng.shuffle(tail)
    for i in range(0, len(tail), bs):
        batches.append(tail[i : i + bs])
    rng.shuffle(batches)
    return batches


@torch.no_grad()
def predict_v5_logits_raw(mdl, tok, prems: list[str], hyps: list[str], bs: int, max_length: int, use_bf16: bool) -> torch.Tensor:
    if not hyps:
        return torch.empty((0, 3), dtype=torch.float32)
    mdl.eval()
    mt = (getattr(mdl.config, "model_type", "") or "").lower()
    chunks = []
    for i in range(0, len(hyps), bs):
        inp = _U4.tokenize_nli_pairs(tok, prems[i : i + bs], hyps[i : i + bs], max_length=max_length, model_type=mt).to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda" and use_bf16)):
            lg = mdl(**inp).logits.float()
        chunks.append(lg.cpu())
    return torch.cat(chunks, dim=0)


def build_v5_clause_eval_cache(
    examples: list[dict],
    units_map: dict[str, list[str]],
    enc,
    tok,
    max_prem_toks: int,
) -> tuple[list[str], list[str], list[tuple[int, int]], list[str], list[str]]:
    emb_cache: dict[str, np.ndarray] = {}
    all_u_prems, all_u_hyps = [], []
    all_cl_prems, all_cl_hyps, spans = [], [], []
    for ex in examples:
        c = ex["chapter"]
        uno = int(ex["unit"])
        hyp = ex["kalimat"]
        all_u_prems.append(_SD5.build_cross_unit_v6_premise(units_map, c, uno, hyp, enc, tok, max_prem_toks=max_prem_toks, emb_cache=emb_cache))
        all_u_hyps.append(hyp)

        cs = _U4.split_clauses(hyp)
        st_i = len(all_cl_hyps)
        for cl in cs:
            all_cl_prems.append(_SD5.build_cross_unit_v6_premise(units_map, c, uno, cl, enc, tok, max_prem_toks=max_prem_toks, emb_cache=emb_cache))
            all_cl_hyps.append(cl)
        spans.append((st_i, len(all_cl_hyps)))
    return all_u_prems, all_u_hyps, spans, all_cl_prems, all_cl_hyps


def fit_temperature_3class(logits: torch.Tensor, y3: torch.Tensor) -> tuple[float, float, float]:
    """Cari skala suhu skalar T > 0 pada logits validasi untuk meminimalkan NLL 3-kelas."""
    logits_f = logits.float()
    y3_f = y3.float()
    with torch.no_grad():
        nll_b = float(-(y3_f * F.log_softmax(logits_f, dim=-1)).sum(dim=-1).mean().item())

    log_t = torch.zeros((), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=60)

    def _closure():
        opt.zero_grad()
        t = torch.exp(log_t).clamp(0.35, 6.0)
        loss = -(y3_f * F.log_softmax(logits_f / t, dim=-1)).sum(dim=-1).mean()
        loss.backward()
        return loss

    opt.step(_closure)
    t_opt = float(torch.exp(log_t).clamp(0.35, 6.0).item())
    with torch.no_grad():
        nll_a = float(-(y3_f * F.log_softmax(logits_f / t_opt, dim=-1)).sum(dim=-1).mean().item())
    return t_opt, nll_b, nll_a


def eval_v5_scores(
    mdl,
    tok,
    val_uji_ex: list[dict],
    uji_cache: tuple,
    val_hard_ex: list[dict],
    hard_pairs: list[tuple],
    val_conv_ex: list[dict],
    conv_pairs: list[tuple],
    max_length: int,
    use_bf16: bool,
    temperature: float = 1.0,
    alpha: float = 0.0,
) -> dict:
    u_prems, u_hyps, spans, cl_prems, cl_hyps = uji_cache
    lg_u = predict_v5_logits_raw(mdl, tok, u_prems, u_hyps, bs=12, max_length=max_length, use_bf16=use_bf16)
    lg_cl = predict_v5_logits_raw(mdl, tok, cl_prems, cl_hyps, bs=12, max_length=max_length, use_bf16=use_bf16)
    lg_h = predict_v5_logits_raw(mdl, tok, [x[0] for x in hard_pairs], [x[1] for x in hard_pairs], bs=12, max_length=max_length, use_bf16=use_bf16)
    lg_cv = predict_v5_logits_raw(mdl, tok, [x[0] for x in conv_pairs], [x[1] for x in conv_pairs], bs=12, max_length=max_length, use_bf16=use_bf16)

    p_u = v5_logits_to_score(lg_u, temp=temperature, alpha=alpha)
    p_cl_raw = v5_logits_to_score(lg_cl, temp=temperature, alpha=alpha)
    p_cl = np.array([float(min(p_cl_raw[a:b])) for a, b in spans], dtype=float)
    p_h = v5_logits_to_score(lg_h, temp=temperature, alpha=alpha)
    p_cv = v5_logits_to_score(lg_cv, temp=temperature, alpha=alpha)

    y_ns = np.array([1 if float(ex["skor"]) >= 0.5 else 0 for ex in val_uji_ex])
    y_ben = np.array([1 if ex["penilaian"] == "Benar" else 0 for ex in val_uji_ex])
    v5_m = np.array([bool(ex.get("lolos_v5", True)) for ex in val_uji_ex])
    y_h = np.array([1 if float(ex["y"]) >= 0.5 else 0 for ex in val_hard_ex])
    y_cv = np.array([1 if float(ex["y"]) >= 0.5 else 0 for ex in val_conv_ex])

    auc_ns_u = _LM3.safe_auc(y_ns[v5_m], p_u[v5_m])
    auc_bn_u = _LM3.safe_auc(y_ben[v5_m], p_u[v5_m])
    auc_hard = _LM3.safe_auc(y_h, p_h)
    sel_score = (auc_ns_u + auc_bn_u + auc_hard) / 3.0

    return {
        "auc_uji_all_ns_u": _LM3.safe_auc(y_ns, p_u),
        "auc_uji_all_ben_u": _LM3.safe_auc(y_ben, p_u),
        "auc_uji_v5_ns_u": auc_ns_u,
        "auc_uji_v5_ben_u": auc_bn_u,
        "auc_uji_v5_ns_cl": _LM3.safe_auc(y_ns[v5_m], p_cl[v5_m]),
        "auc_uji_v5_ben_cl": _LM3.safe_auc(y_ben[v5_m], p_cl[v5_m]),
        "auc_val_chs_hard": auc_hard,
        "auc_val_converse_hard": _LM3.safe_auc(y_cv, p_cv),
        "sel_score": sel_score,
        "p_u": p_u,
        "p_cl": p_cl,
        "p_h": p_h,
        "p_cv": p_cv,
        "lg_u": lg_u,
    }


def smoke_test_precision_v5(mdl, tok, sample_pairs: list[tuple], bs: int, max_length: int, use_bf16: bool):
    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    mt = (getattr(mdl.config, "model_type", "") or "").lower()
    mdl.train()
    longest = sorted(sample_pairs, key=lambda x: len(x[0]) + len(x[1]), reverse=True)[:bs]
    inp = _U4.tokenize_nli_pairs(tok, [x[0] for x in longest], [x[1] for x in longest], max_length=max_length, model_type=mt).to(DEV)
    y3 = torch.tensor([x[2] for x in longest], dtype=torch.float32, device=DEV)
    sw = torch.tensor([x[4] for x in longest], dtype=torch.float32, device=DEV)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda" and use_bf16)):
        lg = mdl(**inp).logits.float()
        lp = F.log_softmax(lg, dim=-1)
        loss = (-(y3 * lp).sum(dim=-1) * sw).mean()
    if not torch.isfinite(loss):
        raise RuntimeError(f"Smoke test v5 non-finite loss: {loss.item()}")
    loss.backward()
    bad_g = sum(1 for p in mdl.parameters() if p.grad is not None and not torch.isfinite(p.grad).all())
    if bad_g > 0:
        raise RuntimeError(f"Smoke test v5 non-finite grad pada {bad_g} parameter")
    mdl.zero_grad(set_to_none=True)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else 0.0
    print(f"  [Smoke test v5] bf16={use_bf16} bs={bs} len={max_length} loss={loss.item():.4f} peak_vram={peak_gb:.2f} GB", flush=True)
    if peak_gb >= VRAM_CAP_GB:
        raise RuntimeError(f"VRAM {peak_gb:.2f} GB >= batas {VRAM_CAP_GB} GB")


def train_v5_model(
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
            tok, mdl = load_nli_v5_3class_backbone(model_id, grad_ckpt=grad_ckpt)

            smoke_pairs = instantiate_v5_pairs(train_examples[:32], units_map, idx_key=idx_key, p_swap=0.0, seed_val=7)
            smoke_test_precision_v5(mdl, tok, smoke_pairs, bs=bs, max_length=max_len, use_bf16=use_bf16)

            uji_cache = build_v5_clause_eval_cache(val_uji_ex, units_map, enc, tok, max_prem_toks)
            hard_pairs = instantiate_v5_pairs(val_hard_ex, units_map, idx_key=idx_key, p_swap=0.0, seed_val=102)
            conv_pairs = instantiate_v5_pairs(val_conv_ex, units_map, idx_key=idx_key, p_swap=0.0, seed_val=103)
            oof_pairs = instantiate_v5_pairs(val_oof_ex, units_map, idx_key=idx_key, p_swap=0.0, seed_val=101)

            ev0 = eval_v5_scores(mdl, tok, val_uji_ex, uji_cache, val_hard_ex, hard_pairs, val_conv_ex, conv_pairs, max_len, use_bf16)
            print(
                f"  Epoch 0 (head pre-trained 3-kelas) | v5_ns_u={ev0['auc_uji_v5_ns_u']:.4f} v5_ben_u={ev0['auc_uji_v5_ben_u']:.4f} "
                f"hard={ev0['auc_val_chs_hard']:.4f} conv={ev0['auc_val_converse_hard']:.4f} sel={ev0['sel_score']:.4f}",
                flush=True,
            )
            assert (
                ev0["auc_val_chs_hard"] >= 0.52 and ev0["auc_uji_v5_ben_u"] >= 0.60 and ev0["sel_score"] >= 0.57
            ), f"Orientasi head {name} gagal di Epoch 0: {ev0}"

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
            best_ev = None
            hist = []

            for ep in range(1, epochs + 1):
                t0 = time.time()
                mdl.train()
                ep_pairs = instantiate_v5_pairs(train_examples, units_map, idx_key=idx_key, p_swap=P_SWAP_TRAIN, seed_val=SEED + ep * 999)
                ep_batches = build_ordinal_paired_batches(ep_pairs, bs=bs, seed_val=SEED + ep * 77)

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

                ev = eval_v5_scores(mdl, tok, val_uji_ex, uji_cache, val_hard_ex, hard_pairs, val_conv_ex, conv_pairs, max_len, use_bf16)
                saved = ev["sel_score"] > best_sel
                if saved:
                    best_sel = ev["sel_score"]
                    best_ep = ep
                    lg_o = predict_v5_logits_raw(mdl, tok, [x[0] for x in oof_pairs], [x[1] for x in oof_pairs], 12, max_len, use_bf16)
                    best_lg_cal = torch.cat([ev["lg_u"], lg_o], dim=0)
                    best_ev = {k: v for k, v in ev.items() if isinstance(v, (int, float, np.ndarray, torch.Tensor))}
                    mdl.save_pretrained(out_dir)
                    tok.save_pretrained(out_dir)

                row = {
                    "epoch": ep,
                    "loss_train": round(float(np.mean(losses)), 4),
                    "loss_ce": round(float(np.mean(ce_ls)), 4),
                    "loss_rank": round(float(np.mean(rank_ls)), 4),
                    "v5_ns_u": round(ev["auc_uji_v5_ns_u"], 4),
                    "v5_ben_u": round(ev["auc_uji_v5_ben_u"], 4),
                    "v5_ns_cl": round(ev["auc_uji_v5_ns_cl"], 4),
                    "v5_ben_cl": round(ev["auc_uji_v5_ben_cl"], 4),
                    "val_chs_hard": round(ev["auc_val_chs_hard"], 4),
                    "val_converse_hard": round(ev["auc_val_converse_hard"], 4),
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
            t_opt, nll_b, nll_a = fit_temperature_3class(best_lg_cal, y3_cal)

            # Pilih alpha terbaik pada p_v5 = alpha*P(2) + (1-alpha)*(P(2) + 0.5*P(1)) dari epoch terbaik tersimpan
            tok_b, mdl_b = load_nli_v5_3class_backbone(str(out_dir), grad_ckpt=False)
            best_alpha, best_a_sel, best_a_meta = 0.0, -1.0, {}
            for alph in (0.0, 0.20, 0.40, 0.60):
                ev_a = eval_v5_scores(
                    mdl_b, tok_b, val_uji_ex, uji_cache, val_hard_ex, hard_pairs, val_conv_ex, conv_pairs,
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


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    d_p = OUT_DIR / "data_nli_v5.json"
    assert d_p.exists(), f"{d_p} belum ada — jalankan siapkan_data_nli_v5.py!"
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
    # Pertahankan VAL_CHS_HARD 401 eksak untuk perbandingan adil Tahap 3/4 + VAL_CONVERSE_HARD diagnostik
    val_hard_ex = [
        ex for ex in (by_sp["val_syn"] + by_sp["val_oof"])
        if ex["kind"] in ("gold_pos", "oof_pos", "oof_actor_mismatch", "syn_actor_swap")
    ]
    val_conv_ex = [
        ex for ex in by_sp["val_syn"]
        if ex["kind"] in ("gold_pos", "syn_converse_dir")
    ]
    print(
        f"Data v5 siap: train={len(train_ex)} (syn={len(by_sp['syn_train'])}, oof={len(by_sp['oof_train'])}, real={len(by_sp['real_train'])}), "
        f"val_uji={len(val_uji_ex)} (v5={sum(1 for e in val_uji_ex if e.get('lolos_v5', True))}), "
        f"val_chs_hard={len(val_hard_ex)}, val_conv_hard={len(val_conv_ex)}",
        flush=True,
    )

    st = SentenceTransformer(ST_NAME, device=DEV, local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    # 1. Latih dua model 3-kelas lintas-unit v5
    m_cal_p = MOD_V5_MDEB / "calibration.json"
    if m_cal_p.exists():
        cal_v5_mdeb = json.loads(m_cal_p.read_text(encoding="utf-8"))
        print(f"[SKIP] Memuat v5_mdeb_2m7 (T={cal_v5_mdeb['temperature']}, alpha={cal_v5_mdeb['alpha']})", flush=True)
    else:
        cal_v5_mdeb = train_v5_model(
            "v5_mdeb_2m7", _SD5.MDEB_2M7_ID, MOD_V5_MDEB, "idx_mdeb2m7_cu", _SD5.MAX_PREM_V5, 5,
            train_ex, val_uji_ex, val_oof_ex, val_hard_ex, val_conv_ex, units_map, enc,
            attempts=[(6, 3, 1.2e-5, 448, True, True), (4, 4, 1.2e-5, 448, True, True)],
        )

    b_cal_p = MOD_V5_BGE / "calibration.json"
    if b_cal_p.exists():
        cal_v5_bge = json.loads(b_cal_p.read_text(encoding="utf-8"))
        print(f"[SKIP] Memuat v5_bge_m3 (T={cal_v5_bge['temperature']}, alpha={cal_v5_bge['alpha']})", flush=True)
    else:
        cal_v5_bge = train_v5_model(
            "v5_bge_m3", _SD5.BGE_M3_ID, MOD_V5_BGE, "idx_bgem3_cu", _SD5.MAX_PREM_V5, 4,
            train_ex, val_uji_ex, val_oof_ex, val_hard_ex, val_conv_ex, units_map, enc,
            attempts=[(4, 4, 1.0e-5, 448, True, True), (2, 8, 1.0e-5, 448, True, True)],
        )

    cal_rob3 = json.loads((MOD_V3_ROB / "calibration.json").read_text(encoding="utf-8"))
    cal_v4_mdeb = json.loads((MOD_V4_MDEB / "calibration.json").read_text(encoding="utf-8"))
    cal_v4_bge = json.loads((MOD_V4_BGE / "calibration.json").read_text(encoding="utf-8"))

    # 2. Benchmark lengkap v5 vs v4 vs v3 vs v1 pada VAL_UJI_10 & VAL_CHS_HARD & VAL_CONVERSE_HARD
    print("\n=== BENCHMARK VALIDASI TAHAP 5 (VAL_UJI_10 + VAL_CHS_HARD + VAL_CONVERSE_HARD) ===", flush=True)
    df_resmi = pd.read_csv("evaluasi_manusia/uji_resmi_26ch/buta_resmi/kalimat_dinilai_26ch.csv", encoding="utf-8-sig").fillna("")
    v1_lut = {(r["chapter"], _U4._norm_cmp(r["kalimat"])): r for _, r in df_resmi.iterrows()}

    y_ns = np.array([1 if float(ex["skor"]) >= 0.5 else 0 for ex in val_uji_ex])
    y_ben = np.array([1 if ex["penilaian"] == "Benar" else 0 for ex in val_uji_ex])
    v5_m = np.array([bool(ex.get("lolos_v5", True)) for ex in val_uji_ex])
    y_hard = np.array([1 if float(ex["y"]) >= 0.5 else 0 for ex in val_hard_ex])
    y_conv = np.array([1 if float(ex["y"]) >= 0.5 else 0 for ex in val_conv_ex])

    res_map: dict[str, dict] = {}
    emb_single_cache: dict[str, np.ndarray] = {}

    def _eval_single_unit_model(m_nm: str, m_dir: Path, max_prem: int, max_len: int, temp: float):
        tok, mdl = _LM4.load_nli_v4_backbone(str(m_dir), grad_ckpt=False)
        ck = _FOC3.build_clause_eval_cache(val_uji_ex, units_map, enc, tok, max_prem)
        hp = []
        cvp = []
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
        del mdl
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()
        return ev

    res_map["v1_unit_v6"] = _eval_single_unit_model("v1_unit_v6", MOD_V1, 260, 320, 1.0)
    res_map["v3_rob_focused"] = _eval_single_unit_model("v3_rob_focused", MOD_V3_ROB, 260, 320, float(cal_rob3["temperature"]))
    res_map["v4_mdeb_2m7"] = _eval_single_unit_model("v4_mdeb_2m7", MOD_V4_MDEB, 280, 340, float(cal_v4_mdeb["temperature"]))
    res_map["v4_bge_m3"] = _eval_single_unit_model("v4_bge_m3", MOD_V4_BGE, 280, 340, float(cal_v4_bge["temperature"]))

    for m_nm, m_dir, cal in [
        ("v5_mdeb_2m7", MOD_V5_MDEB, cal_v5_mdeb),
        ("v5_bge_m3", MOD_V5_BGE, cal_v5_bge),
    ]:
        tok, mdl = load_nli_v5_3class_backbone(str(m_dir), grad_ckpt=False)
        ck = build_v5_clause_eval_cache(val_uji_ex, units_map, enc, tok, _SD5.MAX_PREM_V5)
        hp, cvp = [], []
        for lst_ex, dst in [(val_hard_ex, hp), (val_conv_ex, cvp)]:
            for ex in lst_ex:
                pr = _SD5.build_cross_unit_v6_premise(units_map, ex["chapter"], int(ex["unit"]), ex["kalimat"], enc, tok, _SD5.MAX_PREM_V5, emb_cache=emb_single_cache)
                dst.append((pr, ex["kalimat"], float(ex["y"]), 1.0, ex["split"], ex))
        res_map[m_nm] = eval_v5_scores(
            mdl, tok, val_uji_ex, ck, val_hard_ex, hp, val_conv_ex, cvp,
            int(cal["max_length"]), False, temperature=float(cal["temperature"]), alpha=float(cal["alpha"])
        )
        del mdl
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()

    ens_specs = {
        "v4_ens_3": [("v4_mdeb_2m7", 1 / 3), ("v4_bge_m3", 1 / 3), ("v3_rob_focused", 1 / 3)],
        "v5_ens_2": [("v5_bge_m3", 0.55), ("v5_mdeb_2m7", 0.45)],
        "v5_ens_4": [("v5_bge_m3", 0.35), ("v5_mdeb_2m7", 0.25), ("v4_bge_m3", 0.25), ("v4_mdeb_2m7", 0.15)],
        "v5_super_ens": [("v5_bge_m3", 0.35), ("v5_mdeb_2m7", 0.20), ("v4_bge_m3", 0.25), ("v4_mdeb_2m7", 0.10), ("v3_rob_focused", 0.10)],
    }
    for enm, w_list in ens_specs.items():
        p_u = sum(w * res_map[m]["p_u"] for m, w in w_list)
        p_cl = sum(w * res_map[m]["p_cl"] for m, w in w_list)
        p_h = sum(w * res_map[m]["p_h"] for m, w in w_list)
        p_cv = sum(w * res_map[m]["p_cv"] for m, w in w_list)
        a_ns_u = _LM3.safe_auc(y_ns[v5_m], p_u[v5_m])
        a_bn_u = _LM3.safe_auc(y_ben[v5_m], p_u[v5_m])
        a_hd = _LM3.safe_auc(y_hard, p_h)
        res_map[enm] = {
            "auc_uji_all_ns_u": _LM3.safe_auc(y_ns, p_u),
            "auc_uji_all_ben_u": _LM3.safe_auc(y_ben, p_u),
            "auc_uji_v5_ns_u": a_ns_u,
            "auc_uji_v5_ben_u": a_bn_u,
            "auc_uji_v5_ns_cl": _LM3.safe_auc(y_ns[v5_m], p_cl[v5_m]),
            "auc_uji_v5_ben_cl": _LM3.safe_auc(y_ben[v5_m], p_cl[v5_m]),
            "auc_val_chs_hard": a_hd,
            "auc_val_converse_hard": _LM3.safe_auc(y_conv, p_cv),
            "sel_score": (a_ns_u + a_bn_u + a_hd) / 3.0,
            "p_u": p_u,
            "p_cl": p_cl,
            "p_h": p_h,
            "p_cv": p_cv,
        }

    v1_p_u = np.array([float(v1_lut[(ex["chapter"], _U4._norm_cmp(ex["kalimat"]))]["v1_unit"]) for ex in val_uji_ex])
    v1_p_cl = np.array([float(v1_lut[(ex["chapter"], _U4._norm_cmp(ex["kalimat"]))]["v1_cl"]) for ex in val_uji_ex])
    v1_hd = float(res_map["v1_unit_v6"]["auc_val_chs_hard"])
    v1_cv = float(res_map["v1_unit_v6"]["auc_val_converse_hard"])

    bench_rows = [
        {
            "model": "v1_unit_asli",
            "auc_uji_all_ns_u": round(_LM3.safe_auc(y_ns, v1_p_u), 4),
            "auc_uji_all_ben_u": round(_LM3.safe_auc(y_ben, v1_p_u), 4),
            "auc_uji_v5_ns_u": round(_LM3.safe_auc(y_ns[v5_m], v1_p_u[v5_m]), 4),
            "auc_uji_v5_ben_u": round(_LM3.safe_auc(y_ben[v5_m], v1_p_u[v5_m]), 4),
            "auc_uji_v5_ns_cl": round(_LM3.safe_auc(y_ns[v5_m], v1_p_cl[v5_m]), 4),
            "auc_uji_v5_ben_cl": round(_LM3.safe_auc(y_ben[v5_m], v1_p_cl[v5_m]), 4),
            "auc_val_chs_hard": round(v1_hd, 4),
            "auc_val_converse_hard": round(v1_cv, 4),
            "sel_score": round((_LM3.safe_auc(y_ns[v5_m], v1_p_u[v5_m]) + _LM3.safe_auc(y_ben[v5_m], v1_p_u[v5_m]) + v1_hd) / 3.0, 4),
        }
    ]
    for m_nm in ["v3_rob_focused", "v4_mdeb_2m7", "v4_bge_m3", "v4_ens_3", "v5_mdeb_2m7", "v5_bge_m3", "v5_ens_2", "v5_ens_4", "v5_super_ens"]:
        r = res_map[m_nm]
        bench_rows.append(
            {
                "model": m_nm,
                "auc_uji_all_ns_u": round(float(r["auc_uji_all_ns_u"]), 4),
                "auc_uji_all_ben_u": round(float(r["auc_uji_all_ben_u"]), 4),
                "auc_uji_v5_ns_u": round(float(r["auc_uji_v5_ns_u"]), 4),
                "auc_uji_v5_ben_u": round(float(r["auc_uji_v5_ben_u"]), 4),
                "auc_uji_v5_ns_cl": round(float(r["auc_uji_v5_ns_cl"]), 4),
                "auc_uji_v5_ben_cl": round(float(r["auc_uji_v5_ben_cl"]), 4),
                "auc_val_chs_hard": round(float(r["auc_val_chs_hard"]), 4),
                "auc_val_converse_hard": round(float(r["auc_val_converse_hard"]), 4),
                "sel_score": round(float(r["sel_score"]), 4),
            }
        )
    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(OUT_DIR / "val_benchmark_t5.csv", index=False, encoding="utf-8-sig")
    print(df_bench.to_string(index=False), flush=True)

    v5_cands = ["v5_mdeb_2m7", "v5_bge_m3", "v5_ens_2", "v5_ens_4", "v5_super_ens"]
    winner = max(v5_cands, key=lambda m: float(res_map[m]["sel_score"]))
    best_v5_single = max(["v5_mdeb_2m7", "v5_bge_m3"], key=lambda m: float(res_map[m]["sel_score"]))
    win_sel = float(res_map[winner]["sel_score"])
    if win_sel < 0.8300:
        print(f"RE-PLAN TRIGGERED ON VAL: winner={winner} sel_score={win_sel:.4f} < 0.8300!", flush=True)
        (OUT_DIR / "config_terkunci_t5.json").write_text(json.dumps({"replan_triggered": True, "winner": winner, "winner_sel_score": round(win_sel, 4)}, indent=2), encoding="utf-8")
        sys.exit(5)

    sc_win_v5 = res_map[winner]["p_u"][v5_m]
    ex_v5 = [ex for ex, ok in zip(val_uji_ex, v5_m) if ok]
    tau_floor = float(np.quantile(sc_win_v5, 0.35))
    tau_std = float(np.quantile(sc_win_v5, 0.55))
    tau_high = float(np.quantile(sc_win_v5, 0.65))
    tau_strict = float(np.quantile(sc_win_v5, 0.72))

    def _stats_thr(thr: float) -> dict:
        kept = [ex for ex, sc in zip(ex_v5, sc_win_v5) if sc >= thr]
        return {
            "n": len(kept),
            "frac_v5": round(len(kept) / max(1, len(ex_v5)), 4),
            "ch_nonempty": len({ex["chapter"] for ex in kept}),
            "skor_fakta": round(float(np.mean([float(ex["skor"]) for ex in kept])), 4) if kept else 0.0,
            "benar_pct": round(float(np.mean([1.0 if ex["penilaian"] == "Benar" else 0.0 for ex in kept])), 4) if kept else 0.0,
        }

    locked = {
        "replan_triggered": False,
        "score_mode": "p_u",
        "best_v5_single": best_v5_single,
        "winner": winner,
        "winner_sel_score": round(win_sel, 4),
        "tau_floor": round(tau_floor, 4),
        "tau_std": round(tau_std, 4),
        "tau_high": round(tau_high, 4),
        "tau_strict": round(tau_strict, 4),
        "val_uji_v5_floor": _stats_thr(tau_floor),
        "val_uji_v5_std": _stats_thr(tau_std),
        "val_uji_v5_high": _stats_thr(tau_high),
        "val_uji_v5_strict": _stats_thr(tau_strict),
        "models": {
            "v5_mdeb_2m7": cal_v5_mdeb,
            "v5_bge_m3": cal_v5_bge,
            "v4_mdeb_2m7": cal_v4_mdeb,
            "v4_bge_m3": cal_v4_bge,
            "v3_rob_focused": cal_rob3,
        },
        "ensembles": {k: [[m, round(float(w), 6)] for m, w in v] for k, v in ens_specs.items()},
    }
    (OUT_DIR / "config_terkunci_t5.json").write_text(json.dumps(locked, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== KONFIGURASI TERKUNCI TAHAP 5 ===", flush=True)
    print(f"Winner: {winner} (best_v5_single={best_v5_single}, sel={win_sel:.4f})", flush=True)
    print(f"tau_floor ={tau_floor:.4f} -> {locked['val_uji_v5_floor']}", flush=True)
    print(f"tau_std   ={tau_std:.4f} -> {locked['val_uji_v5_std']}", flush=True)
    print(f"tau_high  ={tau_high:.4f} -> {locked['val_uji_v5_high']}", flush=True)
    print(f"tau_strict={tau_strict:.4f} -> {locked['val_uji_v5_strict']}", flush=True)

    del st
    gc.collect()


if __name__ == "__main__":
    main()
