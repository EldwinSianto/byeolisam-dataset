"""latih_manhwa_nli_v4.py — Tahap 4 Langkah 2: Latih v4_mdeb_2m7 & v4_bge_m3 (preservasi head NLI + ranking berpasangan per-unit), benchmark VAL_UJI_10 + VAL_CHS_HARD, & kunci ambang."""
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


_SD4 = _load_mod("_t4l_sd4", Path(__file__).resolve().parent / "siapkan_data_nli_v4.py")
_FOC3 = _load_mod("_t4l_foc3", ROOT / "evaluasi_manusia/opsi_c_tahap3/latih_manhwa_nli_v3_focused.py")
_LM3 = _FOC3._LM
_SD3 = _SD4._SD3
_U4 = _SD4._U4

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap4")
MOD_MDEB_2M7 = Path("model/manhwa_nli_v4_mdeb_2m7")
MOD_BGE_M3 = Path("model/manhwa_nli_v4_bge_m3")
MOD_ROB_FOC3 = Path("model/manhwa_nli_v3_rob_focused")
MOD_DEB_FOC3 = Path("model/manhwa_nli_v3_mdeb_focused")
MOD_V1 = Path("model/manhwa_nli_s0")

ST_NAME = _SD4.ST_NAME
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
P_SWAP_TRAIN = 0.6
RANK_MARGIN = 0.60
RANK_WEIGHT = 0.30
VRAM_CAP_GB = 13.5


def load_nli_v4_backbone(model_id_or_dir: str, grad_ckpt: bool = False):
    """Muat model NLI dalam fp32 dengan mempertahankan orientasi bobot head entailment pre-trained -> {0: UNFACTUAL, 1: FACTUAL}."""
    tok = AutoTokenizer.from_pretrained(model_id_or_dir, use_fast=True)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_id_or_dir, dtype=torch.float32)

    id2l = {int(k): str(v).lower() for k, v in getattr(mdl.config, "id2label", {}).items()}
    is_ours = (len(id2l) == 2 and id2l.get(0) == "unfactual" and id2l.get(1) == "factual")
    if not is_ours:
        if hasattr(mdl, "classifier") and hasattr(mdl.classifier, "out_proj") and isinstance(mdl.classifier.out_proj, torch.nn.Linear):
            head_parent, head_attr = mdl.classifier, "out_proj"
        elif hasattr(mdl, "classifier") and isinstance(mdl.classifier, torch.nn.Linear):
            head_parent, head_attr = mdl, "classifier"
        else:
            raise RuntimeError(f"Struktur head klasifikasi tidak dikenal pada {model_id_or_dir}")

        old_lin = getattr(head_parent, head_attr)
        out_n = old_lin.out_features
        ent_cands = [idx for idx, lbl in id2l.items() if "entail" in lbl and "not_" not in lbl and "non_" not in lbl]
        assert len(ent_cands) == 1, f"Label entailment ambigu pada {model_id_or_dir}: {id2l}"
        ent_i = ent_cands[0]
        other_is = [k for k in range(out_n) if k != ent_i]

        new_lin = torch.nn.Linear(old_lin.in_features, 2, bias=(old_lin.bias is not None), dtype=torch.float32)
        with torch.no_grad():
            new_lin.weight[1].copy_(old_lin.weight[ent_i].float())
            new_lin.weight[0].copy_(old_lin.weight[other_is].float().mean(dim=0))
            if old_lin.bias is not None:
                new_lin.bias[1].copy_(old_lin.bias[ent_i].float())
                new_lin.bias[0].copy_(old_lin.bias[other_is].float().mean(dim=0))
        setattr(head_parent, head_attr, new_lin)
        mdl.num_labels = 2
        mdl.config.num_labels = 2
        mdl.config.id2label = {0: "UNFACTUAL", 1: "FACTUAL"}
        mdl.config.label2id = {"UNFACTUAL": 0, "FACTUAL": 1}

    mdl = mdl.float().to(DEV)
    if grad_ckpt:
        if hasattr(mdl.config, "use_cache"):
            mdl.config.use_cache = False
        try:
            mdl.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            mdl.gradient_checkpointing_enable()
    return tok, mdl


def build_paired_batches(ep_pairs: list[tuple], bs: int, seed_val: int) -> list[list[tuple]]:
    """Kelompokkan pasangan (pos, neg) ber-unit sama agar tiap mini-batch berpasangan mendorong margin ranking."""
    rng = random.Random(seed_val)
    by_uk: dict[str, list[tuple]] = {}
    for x in ep_pairs:
        by_uk.setdefault(x[5]["unit_key"], []).append(x)

    pair_blocks: list[tuple] = []
    unpaired: list[tuple] = []
    for uk, grp in by_uk.items():
        pos_l = [x for x in grp if x[2] >= 0.9]
        neg_l = [x for x in grp if x[2] <= 0.1]
        mid_l = [x for x in grp if 0.1 < x[2] < 0.9]
        rng.shuffle(pos_l)
        rng.shuffle(neg_l)
        k = min(len(pos_l), len(neg_l))
        for i in range(k):
            pair_blocks.append((pos_l[i], neg_l[i]))
        unpaired.extend(pos_l[k:])
        unpaired.extend(neg_l[k:])
        unpaired.extend(mid_l)

    rng.shuffle(pair_blocks)
    rng.shuffle(unpaired)

    paired_flat = []
    for p_it, n_it in pair_blocks:
        paired_flat.extend((p_it, n_it))

    batches: list[list[tuple]] = []
    if bs >= 2:
        pair_span = (len(paired_flat) // bs) * bs
        for i in range(0, pair_span, bs):
            batches.append(paired_flat[i : i + bs])
        tail = paired_flat[pair_span:] + unpaired
    else:
        tail = paired_flat + unpaired

    rng.shuffle(tail)
    for i in range(0, len(tail), bs):
        batches.append(tail[i : i + bs])

    rng.shuffle(batches)
    return batches


def smoke_test_precision_v4(mdl, tok, sample_pairs: list[tuple], bs: int, max_length: int, use_bf16: bool):
    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    mt = (getattr(mdl.config, "model_type", "") or "").lower()
    mdl.train()
    longest = sorted(sample_pairs, key=lambda x: len(x[0]) + len(x[1]), reverse=True)[:bs]
    inp = _U4.tokenize_nli_pairs(tok, [x[0] for x in longest], [x[1] for x in longest], max_length=max_length, model_type=mt).to(DEV)
    y = torch.tensor([x[2] for x in longest], dtype=torch.float32, device=DEV)
    sw = torch.tensor([x[3] for x in longest], dtype=torch.float32, device=DEV)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda" and use_bf16)):
        lg = mdl(**inp).logits.float()
        lp = F.log_softmax(lg, dim=-1)
        loss = (-(y * lp[:, 1] + (1.0 - y) * lp[:, 0]) * sw).mean()
    if not torch.isfinite(loss):
        raise RuntimeError(f"Smoke test non-finite loss: {loss.item()}")
    loss.backward()
    bad_g = sum(1 for p in mdl.parameters() if p.grad is not None and not torch.isfinite(p.grad).all())
    if bad_g > 0:
        raise RuntimeError(f"Smoke test non-finite grad pada {bad_g} parameter")
    mdl.zero_grad(set_to_none=True)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else 0.0
    print(f"  [Smoke test v4] bf16={use_bf16} bs={bs} len={max_length} loss={loss.item():.4f} peak_vram={peak_gb:.2f} GB", flush=True)
    if peak_gb >= VRAM_CAP_GB:
        raise RuntimeError(f"VRAM {peak_gb:.2f} GB >= batas {VRAM_CAP_GB} GB")


def train_v4_model(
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
    units_map: dict[str, list[str]],
    enc,
    attempts: list[tuple[int, int, float, int, bool, bool]],
) -> dict:
    """attempts: [(bs, accum, lr, max_len, grad_ckpt, use_bf16)]"""
    out_dir.mkdir(parents=True, exist_ok=True)
    pos_mass = sum(float(ex["weight"]) * float(ex["y"]) for ex in train_examples)
    neg_mass = sum(float(ex["weight"]) * (1.0 - float(ex["y"])) for ex in train_examples)
    pos_wt = min(2.0, math.sqrt(neg_mass / max(1e-6, pos_mass)))

    for ai, (bs, accum, lr, max_len, grad_ckpt, use_bf16) in enumerate(attempts):
        mdl = None
        try:
            print(f"\n=== MELATIH {name} ({model_id}) -> {out_dir} [ep={epochs}, bs={bs}x{accum}, lr={lr}, len={max_len}, bf16={use_bf16}, gc={grad_ckpt}, pos_wt={pos_wt:.3f}] ===", flush=True)
            tok, mdl = load_nli_v4_backbone(model_id, grad_ckpt=grad_ckpt)

            smoke_pairs = _FOC3.instantiate_pairs_idx(train_examples[:32], units_map, idx_key=idx_key, p_swap=0.0, seed_val=7)
            smoke_test_precision_v4(mdl, tok, smoke_pairs, bs=bs, max_length=max_len, use_bf16=use_bf16)

            uji_cache = _FOC3.build_clause_eval_cache(val_uji_ex, units_map, enc, tok, max_prem_toks)
            hard_pairs = _FOC3.instantiate_pairs_idx(val_hard_ex, units_map, idx_key=idx_key, p_swap=0.0, seed_val=102)
            oof_pairs = _FOC3.instantiate_pairs_idx(val_oof_ex, units_map, idx_key=idx_key, p_swap=0.0, seed_val=101)

            ev0 = _FOC3.eval_scores_with_clauses(mdl, tok, val_uji_ex, uji_cache, val_hard_ex, hard_pairs, max_len, use_bf16)
            print(
                f"  Epoch 0 (head pre-trained) | v5_ns_u={ev0['auc_uji_v5_ns_u']:.4f} v5_ben_u={ev0['auc_uji_v5_ben_u']:.4f} "
                f"hard={ev0['auc_val_chs_hard']:.4f} sel={ev0['sel_score']:.4f}",
                flush=True,
            )
            assert (
                ev0["auc_val_chs_hard"] >= 0.53 and ev0["auc_uji_v5_ben_u"] >= 0.62 and ev0["sel_score"] >= 0.58
            ), f"Orientasi head {name} gagal di Epoch 0: hard={ev0['auc_val_chs_hard']:.4f}, ben={ev0['auc_uji_v5_ben_u']:.4f}, sel={ev0['sel_score']:.4f}"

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
            best_meta = {}
            hist = []

            for ep in range(1, epochs + 1):
                t0 = time.time()
                mdl.train()
                ep_pairs = _FOC3.instantiate_pairs_idx(train_examples, units_map, idx_key=idx_key, p_swap=P_SWAP_TRAIN, seed_val=SEED + ep * 999)
                ep_batches = build_paired_batches(ep_pairs, bs=bs, seed_val=SEED + ep * 77)

                losses, bce_ls, rank_ls = [], [], []
                opt.zero_grad(set_to_none=True)
                n_ep_b = len(ep_batches)
                for bi, chunk in enumerate(ep_batches):
                    inp = _U4.tokenize_nli_pairs(tok, [x[0] for x in chunk], [x[1] for x in chunk], max_length=max_len, model_type=mt).to(DEV)
                    y = torch.tensor([x[2] for x in chunk], dtype=torch.float32, device=DEV)
                    sw = torch.tensor([x[3] for x in chunk], dtype=torch.float32, device=DEV)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda" and use_bf16)):
                        lg = mdl(**inp).logits.float()
                        lp = F.log_softmax(lg, dim=-1)
                        loss_bce = (-(pos_wt * y * lp[:, 1] + (1.0 - y) * lp[:, 0]) * sw).mean()

                        s = lg[:, 1] - lg[:, 0]
                        by_uk_pos, by_uk_neg = {}, {}
                        for idx_m, it in enumerate(chunk):
                            uk = it[5]["unit_key"]
                            if it[2] >= 0.9:
                                by_uk_pos.setdefault(uk, []).append(idx_m)
                            elif it[2] <= 0.1:
                                by_uk_neg.setdefault(uk, []).append(idx_m)
                        r_terms = []
                        for uk, p_is in by_uk_pos.items():
                            n_is = by_uk_neg.get(uk)
                            if not n_is:
                                continue
                            for a in p_is:
                                for b in n_is:
                                    r_terms.append(F.softplus(RANK_MARGIN - (s[a] - s[b])))
                        loss_rank = torch.stack(r_terms).mean() if r_terms else torch.zeros((), device=DEV)
                        loss_raw = loss_bce + RANK_WEIGHT * loss_rank

                    if not torch.isfinite(loss_raw):
                        raise RuntimeError(f"Non-finite loss di epoch {ep} batch {bi}: {loss_raw.item()}")
                    is_step = ((bi + 1) % accum == 0) or (bi + 1 == n_ep_b)
                    div = accum if (bi + 1) <= (n_ep_b // accum) * accum else max(1, n_ep_b % accum)
                    (loss_raw / div).backward()
                    losses.append(float(loss_raw.item()))
                    bce_ls.append(float(loss_bce.item()))
                    rank_ls.append(float(loss_rank.item()))
                    if is_step:
                        bad_g = sum(1 for p in mdl.parameters() if p.grad is not None and not torch.isfinite(p.grad).all())
                        if bad_g > 0:
                            raise RuntimeError(f"Non-finite grad di epoch {ep} batch {bi} ({bad_g} param)")
                        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                        opt.step()
                        sched.step()
                        opt.zero_grad(set_to_none=True)

                ev = _FOC3.eval_scores_with_clauses(mdl, tok, val_uji_ex, uji_cache, val_hard_ex, hard_pairs, max_len, use_bf16)
                saved = ev["sel_score"] > best_sel
                if saved:
                    best_sel = ev["sel_score"]
                    best_ep = ep
                    lg_o = _FOC3.predict_logits_raw(mdl, tok, [x[0] for x in oof_pairs], [x[1] for x in oof_pairs], 16, max_len, use_bf16)
                    best_lg_cal = torch.cat([ev["lg_u"], lg_o], dim=0)
                    best_meta = {k: round(float(v), 4) for k, v in ev.items() if isinstance(v, (int, float))}
                    mdl.save_pretrained(out_dir)
                    tok.save_pretrained(out_dir)

                row = {
                    "epoch": ep,
                    "loss_train": round(float(np.mean(losses)), 4),
                    "loss_bce": round(float(np.mean(bce_ls)), 4),
                    "loss_rank": round(float(np.mean(rank_ls)), 4),
                    "v5_ns_u": round(ev["auc_uji_v5_ns_u"], 4),
                    "v5_ben_u": round(ev["auc_uji_v5_ben_u"], 4),
                    "v5_ns_cl": round(ev["auc_uji_v5_ns_cl"], 4),
                    "v5_ben_cl": round(ev["auc_uji_v5_ben_cl"], 4),
                    "val_chs_hard": round(ev["auc_val_chs_hard"], 4),
                    "sel_score": round(ev["sel_score"], 4),
                    "detik": round(time.time() - t0, 1),
                    "saved": saved,
                }
                hist.append(row)
                print(f"  {row}", flush=True)

            pd.DataFrame(hist).to_csv(OUT_DIR / f"log_latih_{name}.csv", index=False, encoding="utf-8-sig")

            y_cal = torch.tensor([float(ex["y"]) for ex in val_uji_ex] + [float(ex["y"]) for ex in val_oof_ex], dtype=torch.float32)
            t_opt, nll_b, nll_a = _LM3.fit_temperature_soft(best_lg_cal, y_cal)

            cal_info = {
                "name": name,
                "backbone": model_id,
                "max_prem_toks": max_prem_toks,
                "max_length": max_len,
                "fp32_eval": True,
                "ep_best": best_ep,
                "temperature": round(t_opt, 4),
                "nll_before": round(nll_b, 4),
                "nll_after": round(nll_a, 4),
                **best_meta,
            }
            (out_dir / "calibration.json").write_text(json.dumps(cal_info, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  Kalibrasi {name}: T={t_opt:.3f} (NLL {nll_b:.4f} -> {nll_a:.4f}) sel={best_meta['sel_score']:.4f}", flush=True)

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

    d_p = OUT_DIR / "data_nli_v4.json"
    assert d_p.exists(), f"{d_p} belum ada — jalankan siapkan_data_nli_v4.py!"
    payload = json.loads(d_p.read_text(encoding="utf-8"))
    units_map: dict[str, list[str]] = payload["units"]
    all_ex: list[dict] = payload["examples"]
    splits_meta = payload["splits"]
    assert not ({ex["chapter"] for ex in all_ex} & (set(splits_meta["rem15"]) | set(splits_meta["cadangan8"])))

    by_sp: dict[str, list[dict]] = {}
    for ex in all_ex:
        by_sp.setdefault(ex["split"], []).append(ex)

    train_ex = by_sp["syn_train"] + by_sp["oof_train"] + by_sp["real_train"]
    val_uji_ex = by_sp["val_uji"]
    val_oof_ex = by_sp["val_oof"]
    val_hard_ex = [
        ex
        for ex in (by_sp["val_syn"] + by_sp["val_oof"])
        if ex["kind"] in ("gold_pos", "oof_pos", "oof_actor_mismatch", "syn_actor_swap")
    ]
    print(
        f"Data v4 siap: train={len(train_ex)} (syn={len(by_sp['syn_train'])}, oof={len(by_sp['oof_train'])}, real={len(by_sp['real_train'])}), "
        f"val_uji={len(val_uji_ex)} (v5={sum(1 for e in val_uji_ex if e.get('lolos_v5', True))}), "
        f"val_chs_hard={len(val_hard_ex)} (pos={sum(1 for e in val_hard_ex if e['y']>=0.5)}, neg={sum(1 for e in val_hard_ex if e['y']<0.5)})",
        flush=True,
    )

    st = SentenceTransformer(ST_NAME, device=DEV, local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    # 1. Latih dua backbone besar v4 (atau muat ulang jika sudah terkalibrasi penuh)
    m2m7_cal_p = MOD_MDEB_2M7 / "calibration.json"
    if m2m7_cal_p.exists():
        cal_m2m7 = json.loads(m2m7_cal_p.read_text(encoding="utf-8"))
        print(f"[SKIP] Memuat v4_mdeb_2m7 (T={cal_m2m7['temperature']})", flush=True)
    else:
        cal_m2m7 = train_v4_model(
            "v4_mdeb_2m7",
            _SD4.MDEB_2M7_ID,
            MOD_MDEB_2M7,
            "idx_mdeb2m7",
            _SD4.MAX_PREM_V4,
            5,
            train_ex,
            val_uji_ex,
            val_oof_ex,
            val_hard_ex,
            units_map,
            enc,
            attempts=[(8, 2, 1.2e-5, 340, True, True), (4, 4, 1.2e-5, 340, True, False)],
        )

    bgem3_cal_p = MOD_BGE_M3 / "calibration.json"
    if bgem3_cal_p.exists():
        cal_bgem3 = json.loads(bgem3_cal_p.read_text(encoding="utf-8"))
        print(f"[SKIP] Memuat v4_bge_m3 (T={cal_bgem3['temperature']})", flush=True)
    else:
        cal_bgem3 = train_v4_model(
            "v4_bge_m3",
            _SD4.BGE_M3_ID,
            MOD_BGE_M3,
            "idx_bgem3",
            _SD4.MAX_PREM_V4,
            4,
            train_ex,
            val_uji_ex,
            val_oof_ex,
            val_hard_ex,
            units_map,
            enc,
            attempts=[(6, 3, 1.0e-5, 340, True, True), (4, 4, 1.0e-5, 340, True, True), (2, 8, 1.0e-5, 340, True, True)],
        )

    cal_rob3 = json.loads((MOD_ROB_FOC3 / "calibration.json").read_text(encoding="utf-8"))
    cal_deb3 = json.loads((MOD_DEB_FOC3 / "calibration.json").read_text(encoding="utf-8"))

    # 2. Benchmark lengkap di VAL_UJI_10 & VAL_CHS_HARD
    print("\n=== BENCHMARK VALIDASI TAHAP 4 (VAL_UJI_10 & VAL_CHS_HARD) ===", flush=True)
    df_resmi = pd.read_csv("evaluasi_manusia/uji_resmi_26ch/buta_resmi/kalimat_dinilai_26ch.csv", encoding="utf-8-sig").fillna("")
    v1_lut = {(r["chapter"], _U4._norm_cmp(r["kalimat"])): r for _, r in df_resmi.iterrows()}

    eval_models = [
        ("v1_unit_v6", MOD_V1, 260, 320, 1.0, False),
        ("v3_rob_focused", MOD_ROB_FOC3, 260, 320, float(cal_rob3["temperature"]), False),
        ("v3_mdeb_focused", MOD_DEB_FOC3, 280, 340, float(cal_deb3["temperature"]), True),
        ("v4_mdeb_2m7", MOD_MDEB_2M7, _SD4.MAX_PREM_V4, 340, float(cal_m2m7["temperature"]), True),
        ("v4_bge_m3", MOD_BGE_M3, _SD4.MAX_PREM_V4, 340, float(cal_bgem3["temperature"]), True),
    ]

    cache_by_cfg = {}
    hard_by_tok = {}
    res_map = {}
    for m_nm, m_dir, m_prem, mlen, temp, fp32_ev in eval_models:
        tok, mdl = load_nli_v4_backbone(str(m_dir), grad_ckpt=False)
        ckey = (type(tok).__name__, getattr(tok, "vocab_size", 0), m_prem)
        if ckey not in cache_by_cfg:
            cache_by_cfg[ckey] = _FOC3.build_clause_eval_cache(val_uji_ex, units_map, enc, tok, m_prem)
            hard_embs = {}
            hp_list = []
            for ex in val_hard_ex:
                if ex["unit_key"] not in hard_embs:
                    hard_embs[ex["unit_key"]] = enc(units_map[ex["unit_key"]])
                pr = _SD3.build_v6_premise(units_map[ex["unit_key"]], ex["kalimat"], enc, tok, m_prem, line_embs=hard_embs[ex["unit_key"]])
                hp_list.append((pr, ex["kalimat"], float(ex["y"]), 1.0, ex["split"], ex))
            hard_by_tok[ckey] = hp_list

        ev = _FOC3.eval_scores_with_clauses(
            mdl, tok, val_uji_ex, cache_by_cfg[ckey], val_hard_ex, hard_by_tok[ckey], mlen, not fp32_ev, temperature=temp
        )
        res_map[m_nm] = ev
        del mdl
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()

    y_ns = np.array([1 if float(ex["skor"]) >= 0.5 else 0 for ex in val_uji_ex])
    y_ben = np.array([1 if ex["penilaian"] == "Benar" else 0 for ex in val_uji_ex])
    v5_m = np.array([bool(ex.get("lolos_v5", True)) for ex in val_uji_ex])
    y_hard = np.array([1 if float(ex["y"]) >= 0.5 else 0 for ex in val_hard_ex])

    ens_specs = [
        ("v3_ens_foc", ["v3_rob_focused", "v3_mdeb_focused"]),
        ("v4_ens_2", ["v4_mdeb_2m7", "v4_bge_m3"]),
        ("v4_ens_3", ["v4_mdeb_2m7", "v4_bge_m3", "v3_rob_focused"]),
        ("v4_ens_mdeb", ["v4_mdeb_2m7", "v3_mdeb_focused"]),
        ("v4_ens_super", ["v4_mdeb_2m7", "v4_bge_m3", "v3_mdeb_focused"]),
    ]
    for ens_nm, members in ens_specs:
        p_u = sum(res_map[m]["p_u"] for m in members) / len(members)
        p_cl = sum(res_map[m]["p_cl"] for m in members) / len(members)
        p_h = sum(res_map[m]["p_h"] for m in members) / len(members)
        a_ns_u = _LM3.safe_auc(y_ns[v5_m], p_u[v5_m])
        a_bn_u = _LM3.safe_auc(y_ben[v5_m], p_u[v5_m])
        a_hd = _LM3.safe_auc(y_hard, p_h)
        res_map[ens_nm] = {
            "auc_uji_all_ns_u": _LM3.safe_auc(y_ns, p_u),
            "auc_uji_all_ben_u": _LM3.safe_auc(y_ben, p_u),
            "auc_uji_v5_ns_u": a_ns_u,
            "auc_uji_v5_ben_u": a_bn_u,
            "auc_uji_v5_ns_cl": _LM3.safe_auc(y_ns[v5_m], p_cl[v5_m]),
            "auc_uji_v5_ben_cl": _LM3.safe_auc(y_ben[v5_m], p_cl[v5_m]),
            "auc_val_chs_hard": a_hd,
            "sel_score": (a_ns_u + a_bn_u + a_hd) / 3.0,
            "p_u": p_u,
            "p_cl": p_cl,
            "p_h": p_h,
        }

    v1_u4_p_u = np.array([float(v1_lut[(ex["chapter"], _U4._norm_cmp(ex["kalimat"]))]["v1_unit"]) for ex in val_uji_ex])
    v1_u4_p_cl = np.array([float(v1_lut[(ex["chapter"], _U4._norm_cmp(ex["kalimat"]))]["v1_cl"]) for ex in val_uji_ex])
    v1_hard = float(res_map["v1_unit_v6"]["auc_val_chs_hard"])
    bench_rows = [
        {
            "model": "v1_unit_asli",
            "auc_uji_all_ns_u": round(_LM3.safe_auc(y_ns, v1_u4_p_u), 4),
            "auc_uji_all_ben_u": round(_LM3.safe_auc(y_ben, v1_u4_p_u), 4),
            "auc_uji_v5_ns_u": round(_LM3.safe_auc(y_ns[v5_m], v1_u4_p_u[v5_m]), 4),
            "auc_uji_v5_ben_u": round(_LM3.safe_auc(y_ben[v5_m], v1_u4_p_u[v5_m]), 4),
            "auc_uji_v5_ns_cl": round(_LM3.safe_auc(y_ns[v5_m], v1_u4_p_cl[v5_m]), 4),
            "auc_uji_v5_ben_cl": round(_LM3.safe_auc(y_ben[v5_m], v1_u4_p_cl[v5_m]), 4),
            "auc_val_chs_hard": round(v1_hard, 4),
            "sel_score": round((_LM3.safe_auc(y_ns[v5_m], v1_u4_p_u[v5_m]) + _LM3.safe_auc(y_ben[v5_m], v1_u4_p_u[v5_m]) + v1_hard) / 3.0, 4),
        }
    ]
    order_nm = [
        "v3_rob_focused",
        "v3_mdeb_focused",
        "v3_ens_foc",
        "v4_mdeb_2m7",
        "v4_bge_m3",
        "v4_ens_2",
        "v4_ens_3",
        "v4_ens_mdeb",
        "v4_ens_super",
    ]
    for m_nm in order_nm:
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
                "sel_score": round(float(r["sel_score"]), 4),
            }
        )
    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(OUT_DIR / "val_benchmark_t4.csv", index=False, encoding="utf-8-sig")
    print(df_bench.to_string(index=False), flush=True)

    # 3. Cek gerbang re-plan atas v3_rob_focused
    v3_rob_sel = float(res_map["v3_rob_focused"]["sel_score"])
    v4_singles = ["v4_mdeb_2m7", "v4_bge_m3"]
    v4_ensembles = ["v4_ens_2", "v4_ens_3", "v4_ens_mdeb", "v4_ens_super"]
    v4_all = v4_singles + v4_ensembles
    beating_v3 = [c for c in v4_all if float(res_map[c]["sel_score"]) > max(0.7869, v3_rob_sel)]
    print(f"\nSyarat lanjut Tahap 4 vs v3_rob_focused (sel={v3_rob_sel:.4f}, ref_t3=0.7869): lulus={beating_v3}", flush=True)
    if not beating_v3:
        print("RE-PLAN TRIGGERED ON VAL_UJI_10 / VAL_CHS_HARD (v4 belum melampaui v3_rob_focused)!", flush=True)
        (OUT_DIR / "config_terkunci_t4.json").write_text(json.dumps({"replan_triggered": True, "bench": bench_rows}, indent=2), encoding="utf-8")
        sys.exit(4)

    best_single = max(v4_singles, key=lambda m: float(res_map[m]["sel_score"]))
    best_ens = max(v4_ensembles, key=lambda m: float(res_map[m]["sel_score"]))
    winner = best_ens if float(res_map[best_ens]["sel_score"]) >= float(res_map[best_single]["sel_score"]) + 0.003 else best_single

    # Kunci 3 ambang kuantil di VAL_UJI_10 (lolos_v5=True, p_u)
    sc_win_v5 = res_map[winner]["p_u"][v5_m]
    ex_v5 = [ex for ex, ok in zip(val_uji_ex, v5_m) if ok]
    tau_floor = float(np.quantile(sc_win_v5, 0.35))
    tau_std = float(np.quantile(sc_win_v5, 0.55))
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
        "best_single": best_single,
        "best_ens": best_ens,
        "winner": winner,
        "winner_sel_score": round(float(res_map[winner]["sel_score"]), 4),
        "tau_floor": round(tau_floor, 4),
        "tau_std": round(tau_std, 4),
        "tau_strict": round(tau_strict, 4),
        "val_uji_v5_floor": _stats_thr(tau_floor),
        "val_uji_v5_std": _stats_thr(tau_std),
        "val_uji_v5_strict": _stats_thr(tau_strict),
        "models": {
            "v4_mdeb_2m7": cal_m2m7,
            "v4_bge_m3": cal_bgem3,
            "v3_rob_focused": cal_rob3,
            "v3_mdeb_focused": cal_deb3,
        },
        "ensembles": {nm: members for nm, members in ens_specs},
    }
    (OUT_DIR / "config_terkunci_t4.json").write_text(json.dumps(locked, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== KONFIGURASI TERKUNCI TAHAP 4 ===", flush=True)
    print(f"Pemenang: {winner} (best_single={best_single}, best_ens={best_ens}, sel={res_map[winner]['sel_score']:.4f})", flush=True)
    print(f"tau_floor ={tau_floor:.4f} -> {locked['val_uji_v5_floor']}", flush=True)
    print(f"tau_std   ={tau_std:.4f} -> {locked['val_uji_v5_std']}", flush=True)
    print(f"tau_strict={tau_strict:.4f} -> {locked['val_uji_v5_strict']}", flush=True)

    del st
    gc.collect()


if __name__ == "__main__":
    main()
