"""latih_manhwa_nli_v3_focused.py — Tahap 3-Revisi: Latih v3_rob_focused (260-tok) & v3_mdeb_focused (280-tok FP32), benchmark VAL_UJI_10 + VAL_CHS_HARD, & kunci ambang."""
import csv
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
from transformers import AutoTokenizer


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SD = _load_mod("_t3f_sd", Path(__file__).resolve().parent / "siapkan_data_nli_v3.py")
_LM = _load_mod("_t3f_lm", Path(__file__).resolve().parent / "latih_manhwa_nli_v3.py")
_U4 = _SD._U4

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap3")
MOD_V1 = Path("model/manhwa_nli_s0")
MOD_ROB_OOF = Path("model/manhwa_nli_v3_rob_syn_oof")
MOD_ROB_FULL = Path("model/manhwa_nli_v3_rob_full")
MOD_ROB_FOC = Path("model/manhwa_nli_v3_rob_focused")
MOD_DEB_FOC = Path("model/manhwa_nli_v3_mdeb_focused")
ST_NAME = "snunlp/KR-SBERT-V40K-klueNLI-augSTS"

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
EPOCHS = 5
P_SWAP_TRAIN = 0.6


def instantiate_pairs_idx(
    examples: list[dict],
    units_map: dict[str, list[str]],
    idx_key: str,
    p_swap: float,
    seed_val: int,
) -> list[tuple[str, str, float, float, str, dict]]:
    rng = random.Random(seed_val)
    out = []
    for ex in examples:
        u_lines = units_map[ex["unit_key"]]
        prem = "\n".join(u_lines[j] for j in ex[idx_key])
        hyp = ex["kalimat"]
        if p_swap > 0 and (p_swap >= 1.0 or rng.random() < p_swap):
            mp = _LM.build_swap_map_robust(prem, hyp, rng)
            if mp:
                prem = _U4.apply_swap(prem, mp)
                hyp = _U4.apply_swap(hyp, mp)
        out.append((prem, hyp, float(ex["y"]), float(ex["weight"]), ex["split"], ex))
    return out


def build_clause_eval_cache(
    examples: list[dict],
    units_map: dict[str, list[str]],
    enc,
    tok,
    max_prem_toks: int,
) -> tuple[list[str], list[str], list[tuple[int, int]], list[str], list[str]]:
    """Siapkan pasangan (premis, hipotesis) baik tingkat kalimat penuh maupun per klausa split_clauses."""
    unit_embs: dict[str, np.ndarray] = {}
    all_cl_prems, all_cl_hyps, spans = [], [], []
    all_u_prems, all_u_hyps = [], []

    for ex in examples:
        u_lines = units_map[ex["unit_key"]]
        hyp = ex["kalimat"]
        if ex["unit_key"] not in unit_embs:
            unit_embs[ex["unit_key"]] = enc(u_lines)
        le = unit_embs[ex["unit_key"]]
        all_u_prems.append(_SD.build_v6_premise(u_lines, hyp, enc, tok, max_prem_toks, line_embs=le))
        all_u_hyps.append(hyp)

        cs = _U4.split_clauses(hyp)
        st_i = len(all_cl_hyps)
        for cl in cs:
            all_cl_prems.append(_SD.build_v6_premise(u_lines, cl, enc, tok, max_prem_toks, line_embs=le))
            all_cl_hyps.append(cl)
        spans.append((st_i, len(all_cl_hyps)))
    return all_u_prems, all_u_hyps, spans, all_cl_prems, all_cl_hyps


@torch.no_grad()
def predict_logits_raw(mdl, tok, prems: list[str], hyps: list[str], bs: int, max_length: int, use_bf16: bool) -> torch.Tensor:
    if not hyps:
        return torch.empty((0, 2), dtype=torch.float32)
    mdl.eval()
    mt = (getattr(mdl.config, "model_type", "") or "").lower()
    chunks = []
    for i in range(0, len(hyps), bs):
        inp = _U4.tokenize_nli_pairs(tok, prems[i : i + bs], hyps[i : i + bs], max_length=max_length, model_type=mt).to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda" and use_bf16)):
            lg = mdl(**inp).logits.float()
        chunks.append(lg.cpu())
    return torch.cat(chunks, dim=0)


def eval_scores_with_clauses(
    mdl,
    tok,
    val_uji_ex: list[dict],
    uji_cache: tuple,
    val_hard_ex: list[dict],
    hard_pairs: list[tuple],
    max_length: int,
    use_bf16: bool,
    temperature: float = 1.0,
) -> dict:
    u_prems, u_hyps, spans, cl_prems, cl_hyps = uji_cache
    t_val = max(1e-3, float(temperature))

    lg_u = predict_logits_raw(mdl, tok, u_prems, u_hyps, bs=16, max_length=max_length, use_bf16=use_bf16)
    lg_cl = predict_logits_raw(mdl, tok, cl_prems, cl_hyps, bs=16, max_length=max_length, use_bf16=use_bf16)
    lg_h = predict_logits_raw(mdl, tok, [x[0] for x in hard_pairs], [x[1] for x in hard_pairs], bs=16, max_length=max_length, use_bf16=use_bf16)

    p_u = torch.softmax(lg_u / t_val, dim=-1)[:, 1].numpy()
    p_cl_raw = torch.softmax(lg_cl / t_val, dim=-1)[:, 1].numpy()
    p_cl = np.array([float(min(p_cl_raw[a:b])) for a, b in spans], dtype=float)
    p_h = torch.softmax(lg_h / t_val, dim=-1)[:, 1].numpy()

    y_ns = np.array([1 if float(ex["skor"]) >= 0.5 else 0 for ex in val_uji_ex])
    y_ben = np.array([1 if ex["penilaian"] == "Benar" else 0 for ex in val_uji_ex])
    v5_m = np.array([bool(ex.get("lolos_v5", True)) for ex in val_uji_ex])
    y_hard = np.array([1 if float(ex["y"]) >= 0.5 else 0 for ex in val_hard_ex])

    auc_ns_u = _LM.safe_auc(y_ns[v5_m], p_u[v5_m])
    auc_ben_u = _LM.safe_auc(y_ben[v5_m], p_u[v5_m])
    auc_ns_cl = _LM.safe_auc(y_ns[v5_m], p_cl[v5_m])
    auc_ben_cl = _LM.safe_auc(y_ben[v5_m], p_cl[v5_m])
    auc_hard = _LM.safe_auc(y_hard, p_h)
    sel_score = (auc_ns_u + auc_ben_u + auc_hard) / 3.0

    return {
        "auc_uji_all_ns_u": _LM.safe_auc(y_ns, p_u),
        "auc_uji_all_ben_u": _LM.safe_auc(y_ben, p_u),
        "auc_uji_v5_ns_u": auc_ns_u,
        "auc_uji_v5_ben_u": auc_ben_u,
        "auc_uji_v5_ns_cl": auc_ns_cl,
        "auc_uji_v5_ben_cl": auc_ben_cl,
        "ap_uji_v5_ns_cl": _LM.safe_ap(y_ns[v5_m], p_cl[v5_m]),
        "ap_uji_v5_ben_cl": _LM.safe_ap(y_ben[v5_m], p_cl[v5_m]),
        "auc_val_chs_hard": auc_hard,
        "sel_score": sel_score,
        "lg_u": lg_u,
        "p_u": p_u,
        "p_cl": p_cl,
        "p_h": p_h,
    }


def smoke_test_precision(mdl, tok, sample_pairs, bs: int, max_length: int, use_bf16: bool, vram_cap_gb: float = 6.5):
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
    print(f"  [Smoke test] bf16={use_bf16} bs={bs} len={max_length} loss={loss.item():.4f} peak_vram={peak_gb:.2f} GB", flush=True)
    if peak_gb >= vram_cap_gb:
        raise RuntimeError(f"VRAM {peak_gb:.2f} GB >= batas {vram_cap_gb} GB")


def train_focused_model(
    name: str,
    model_id: str,
    out_dir: Path,
    idx_key: str,
    max_prem_toks: int,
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
            print(f"\n=== MELATIH {name} ({model_id}) -> {out_dir} [bs={bs}x{accum}, len={max_len}, bf16={use_bf16}, gc={grad_ckpt}, pos_wt={pos_wt:.3f}] ===", flush=True)
            tok, mdl = _LM.load_nli_backbone(model_id, grad_ckpt=grad_ckpt)

            smoke_pairs = instantiate_pairs_idx(train_examples[:32], units_map, idx_key=idx_key, p_swap=0.0, seed_val=7)
            smoke_test_precision(mdl, tok, smoke_pairs, bs=bs, max_length=max_len, use_bf16=use_bf16)

            uji_cache = build_clause_eval_cache(val_uji_ex, units_map, enc, tok, max_prem_toks)
            hard_pairs = instantiate_pairs_idx(val_hard_ex, units_map, idx_key=idx_key, p_swap=0.0, seed_val=102)
            oof_pairs = instantiate_pairs_idx(val_oof_ex, units_map, idx_key=idx_key, p_swap=0.0, seed_val=101)

            opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=0.01)
            steps_per_ep = math.ceil(math.ceil(len(train_examples) / bs) / accum)
            tot_steps = EPOCHS * steps_per_ep
            warm_steps = max(1, int(0.1 * tot_steps))
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt,
                lambda s: (s + 1) / warm_steps if s < warm_steps else 0.5 * (1.0 + np.cos(np.pi * (s - warm_steps) / max(1, tot_steps - warm_steps))),
            )
            mt = (getattr(mdl.config, "model_type", "") or "").lower()

            ev0 = eval_scores_with_clauses(mdl, tok, val_uji_ex, uji_cache, val_hard_ex, hard_pairs, max_len, use_bf16)
            print(
                f"  Epoch 0 | v5_ns_cl={ev0['auc_uji_v5_ns_cl']:.4f} v5_ben_cl={ev0['auc_uji_v5_ben_cl']:.4f} "
                f"hard={ev0['auc_val_chs_hard']:.4f} sel={ev0['sel_score']:.4f}",
                flush=True,
            )

            best_sel = -1.0
            best_ep = 0
            best_lg_cal = None
            best_meta = {}
            hist = []

            for ep in range(1, EPOCHS + 1):
                t0 = time.time()
                mdl.train()
                ep_pairs = instantiate_pairs_idx(train_examples, units_map, idx_key=idx_key, p_swap=P_SWAP_TRAIN, seed_val=SEED + ep * 999)
                random.Random(SEED + ep).shuffle(ep_pairs)

                losses = []
                opt.zero_grad(set_to_none=True)
                n_ep_b = math.ceil(len(ep_pairs) / bs)
                for bi, i in enumerate(range(0, len(ep_pairs), bs)):
                    chunk = ep_pairs[i : i + bs]
                    inp = _U4.tokenize_nli_pairs(tok, [x[0] for x in chunk], [x[1] for x in chunk], max_length=max_len, model_type=mt).to(DEV)
                    y = torch.tensor([x[2] for x in chunk], dtype=torch.float32, device=DEV)
                    sw = torch.tensor([x[3] for x in chunk], dtype=torch.float32, device=DEV)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda" and use_bf16)):
                        lg = mdl(**inp).logits.float()
                        lp = F.log_softmax(lg, dim=-1)
                        loss_raw = (-(pos_wt * y * lp[:, 1] + (1.0 - y) * lp[:, 0]) * sw).mean()
                    if not torch.isfinite(loss_raw):
                        raise RuntimeError(f"Non-finite loss di epoch {ep} batch {bi}: {loss_raw.item()}")
                    is_step = ((bi + 1) % accum == 0) or (bi + 1 == n_ep_b)
                    div = accum if (bi + 1) <= (n_ep_b // accum) * accum else max(1, n_ep_b % accum)
                    (loss_raw / div).backward()
                    losses.append(float(loss_raw.item()))
                    if is_step:
                        bad_g = sum(1 for p in mdl.parameters() if p.grad is not None and not torch.isfinite(p.grad).all())
                        if bad_g > 0:
                            raise RuntimeError(f"Non-finite grad di epoch {ep} batch {bi} ({bad_g} param)")
                        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                        opt.step()
                        sched.step()
                        opt.zero_grad(set_to_none=True)

                ev = eval_scores_with_clauses(mdl, tok, val_uji_ex, uji_cache, val_hard_ex, hard_pairs, max_len, use_bf16)
                saved = ev["sel_score"] > best_sel
                if saved:
                    best_sel = ev["sel_score"]
                    best_ep = ep
                    lg_o = predict_logits_raw(mdl, tok, [x[0] for x in oof_pairs], [x[1] for x in oof_pairs], 16, max_len, use_bf16)
                    best_lg_cal = torch.cat([ev["lg_u"], lg_o], dim=0)
                    best_meta = {k: round(float(v), 4) for k, v in ev.items() if isinstance(v, (int, float))}
                    mdl.save_pretrained(out_dir)
                    tok.save_pretrained(out_dir)

                row = {
                    "epoch": ep,
                    "loss_train": round(float(np.mean(losses)), 4),
                    "v5_ns_cl": round(ev["auc_uji_v5_ns_cl"], 4),
                    "v5_ben_cl": round(ev["auc_uji_v5_ben_cl"], 4),
                    "v5_ns_u": round(ev["auc_uji_v5_ns_u"], 4),
                    "v5_ben_u": round(ev["auc_uji_v5_ben_u"], 4),
                    "val_chs_hard": round(ev["auc_val_chs_hard"], 4),
                    "sel_score": round(ev["sel_score"], 4),
                    "detik": round(time.time() - t0, 1),
                    "saved": saved,
                }
                hist.append(row)
                print(f"  {row}", flush=True)

            pd.DataFrame(hist).to_csv(OUT_DIR / f"log_latih_{name}.csv", index=False, encoding="utf-8-sig")

            y_cal = torch.tensor([float(ex["y"]) for ex in val_uji_ex] + [float(ex["y"]) for ex in val_oof_ex], dtype=torch.float32)
            t_opt, nll_b, nll_a = _LM.fit_temperature_soft(best_lg_cal, y_cal)

            cal_info = {
                "name": name,
                "backbone": model_id,
                "max_prem_toks": max_prem_toks,
                "max_length": max_len,
                "fp32_eval": not use_bf16,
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

    foc_p = OUT_DIR / "data_nli_v3_focused.json"
    assert foc_p.exists(), f"{foc_p} belum ada — jalankan siapkan_data_nli_v3.py --focused!"
    payload = json.loads(foc_p.read_text(encoding="utf-8"))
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
        f"Data fokus siap: train={len(train_ex)} (syn={len(by_sp['syn_train'])}, oof={len(by_sp['oof_train'])}, real={len(by_sp['real_train'])}), "
        f"val_uji={len(val_uji_ex)} (v5={sum(1 for e in val_uji_ex if e.get('lolos_v5', True))}), "
        f"val_chs_hard={len(val_hard_ex)} (pos={sum(1 for e in val_hard_ex if e['y']>=0.5)}, neg={sum(1 for e in val_hard_ex if e['y']<0.5)})",
        flush=True,
    )

    st = SentenceTransformer(ST_NAME, device=DEV, local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    # 1. Pakai v3_rob_focused yang sudah ada jika terkalibrasi, lalu latih v3_mdeb_focused (bobot fp32)
    rob_cal_p = MOD_ROB_FOC / "calibration.json"
    if rob_cal_p.exists():
        cal_rob_foc = json.loads(rob_cal_p.read_text(encoding="utf-8"))
        print(f"\n[SKIP] Memakai checkpoint v3_rob_focused yang sudah terlatih & terkalibrasi (T={cal_rob_foc['temperature']})", flush=True)
    else:
        cal_rob_foc = train_focused_model(
            "v3_rob_focused",
            _U4.NLI_ROBERTA_MODEL,
            MOD_ROB_FOC,
            "idx_foc",
            _SD.MAX_PREM_FOC_ROB,
            train_ex,
            val_uji_ex,
            val_oof_ex,
            val_hard_ex,
            units_map,
            enc,
            attempts=[(12, 2, 2e-5, 320, False, True)],
        )
    cal_mdeb_foc = train_focused_model(
        "v3_mdeb_focused",
        _U4.NLI_MDEBERTA_MODEL,
        MOD_DEB_FOC,
        "idx_foc_deb",
        _SD.MAX_PREM_FOC_DEB,
        train_ex,
        val_uji_ex,
        val_oof_ex,
        val_hard_ex,
        units_map,
        enc,
        attempts=[
            (8, 2, 1.5e-5, 340, True, True),    # bobot fp32 + autocast bf16 + gc(use_reentrant=False)
            (4, 4, 1.5e-5, 340, False, False), # fallback fp32 murni tanpa grad_ckpt
        ],
    )
    cal_mdeb_foc["fp32_eval"] = True
    (MOD_DEB_FOC / "calibration.json").write_text(json.dumps(cal_mdeb_foc, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. Lengkapi metadata kalibrasi model 440-tok lama agar pemuatan konsisten di Langkah 4
    cal_rob_oof = json.loads((MOD_ROB_OOF / "calibration.json").read_text(encoding="utf-8"))
    cal_rob_full = json.loads((MOD_ROB_FULL / "calibration.json").read_text(encoding="utf-8"))
    cal_rob_oof.update({"max_prem_toks": _SD.MAX_PREM_ROB, "max_length": 512, "fp32_eval": False})
    cal_rob_full.update({"max_prem_toks": _SD.MAX_PREM_ROB, "max_length": 512, "fp32_eval": False})
    (MOD_ROB_OOF / "calibration.json").write_text(json.dumps(cal_rob_oof, ensure_ascii=False, indent=2), encoding="utf-8")
    (MOD_ROB_FULL / "calibration.json").write_text(json.dumps(cal_rob_full, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3. Benchmark menyeluruh pada VAL_UJI_10 & VAL_CHS_HARD
    print("\n=== BENCHMARK VALIDASI TAHAP 3-REVISI (VAL_UJI_10 & VAL_CHS_HARD) ===", flush=True)
    df_resmi = pd.read_csv("evaluasi_manusia/uji_resmi_26ch/buta_resmi/kalimat_dinilai_26ch.csv", encoding="utf-8-sig").fillna("")
    v1_lut = {(r["chapter"], _U4._norm_cmp(r["kalimat"])): r for _, r in df_resmi.iterrows()}

    eval_models = [
        ("v1_unit_v6", MOD_V1, _SD.MAX_PREM_FOC_ROB, 320, 1.0, False),
        ("v3_rob_syn_oof", MOD_ROB_OOF, _SD.MAX_PREM_ROB, 512, float(cal_rob_oof["temperature"]), False),
        ("v3_rob_full", MOD_ROB_FULL, _SD.MAX_PREM_ROB, 512, float(cal_rob_full["temperature"]), False),
        ("v3_rob_focused", MOD_ROB_FOC, _SD.MAX_PREM_FOC_ROB, 320, float(cal_rob_foc["temperature"]), False),
        ("v3_mdeb_focused", MOD_DEB_FOC, _SD.MAX_PREM_FOC_DEB, 340, float(cal_mdeb_foc["temperature"]), True),
    ]

    cache_by_cfg = {}
    hard_by_tok = {}
    res_map = {}

    for m_nm, m_dir, m_prem, mlen, temp, fp32_ev in eval_models:
        tok, mdl = _LM.load_nli_backbone(str(m_dir), grad_ckpt=False)
        ckey = (type(tok).__name__, m_prem)
        if ckey not in cache_by_cfg:
            cache_by_cfg[ckey] = build_clause_eval_cache(val_uji_ex, units_map, enc, tok, m_prem)
            hard_embs = {}
            hp_list = []
            for ex in val_hard_ex:
                if ex["unit_key"] not in hard_embs:
                    hard_embs[ex["unit_key"]] = enc(units_map[ex["unit_key"]])
                pr = _SD.build_v6_premise(units_map[ex["unit_key"]], ex["kalimat"], enc, tok, m_prem, line_embs=hard_embs[ex["unit_key"]])
                hp_list.append((pr, ex["kalimat"], float(ex["y"]), 1.0, ex["split"], ex))
            hard_by_tok[ckey] = hp_list

        ev = eval_scores_with_clauses(
            mdl, tok, val_uji_ex, cache_by_cfg[ckey], val_hard_ex, hard_by_tok[ckey], mlen, not fp32_ev, temperature=temp
        )
        res_map[m_nm] = ev
        del mdl
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()

    # Baseline v1 asli (lines_v4 top8) dari buta_resmi
    v1_u4_p_u = np.array([float(v1_lut[(ex["chapter"], _U4._norm_cmp(ex["kalimat"]))]["v1_unit"]) for ex in val_uji_ex])
    v1_u4_p_cl = np.array([float(v1_lut[(ex["chapter"], _U4._norm_cmp(ex["kalimat"]))]["v1_cl"]) for ex in val_uji_ex])

    y_ns = np.array([1 if float(ex["skor"]) >= 0.5 else 0 for ex in val_uji_ex])
    y_ben = np.array([1 if ex["penilaian"] == "Benar" else 0 for ex in val_uji_ex])
    v5_m = np.array([bool(ex.get("lolos_v5", True)) for ex in val_uji_ex])
    y_hard = np.array([1 if float(ex["y"]) >= 0.5 else 0 for ex in val_hard_ex])

    # Tambahkan 3 ensemble murni v3 (sel_score memakai p_u agar konsisten dengan inferensi kalimat utuh)
    for ens_nm, m_a, m_b in [
        ("v3_ens_foc", "v3_rob_focused", "v3_mdeb_focused"),
        ("v3_ens_all", "v3_rob_full", "v3_mdeb_focused"),
        ("v3_ens_rob", "v3_rob_full", "v3_rob_focused"),
    ]:
        p_u = 0.5 * res_map[m_a]["p_u"] + 0.5 * res_map[m_b]["p_u"]
        p_cl = 0.5 * res_map[m_a]["p_cl"] + 0.5 * res_map[m_b]["p_cl"]
        p_h = 0.5 * res_map[m_a]["p_h"] + 0.5 * res_map[m_b]["p_h"]
        a_ns_u = _LM.safe_auc(y_ns[v5_m], p_u[v5_m])
        a_bn_u = _LM.safe_auc(y_ben[v5_m], p_u[v5_m])
        a_ns_cl = _LM.safe_auc(y_ns[v5_m], p_cl[v5_m])
        a_bn_cl = _LM.safe_auc(y_ben[v5_m], p_cl[v5_m])
        a_hd = _LM.safe_auc(y_hard, p_h)
        res_map[ens_nm] = {
            "auc_uji_all_ns_u": _LM.safe_auc(y_ns, p_u),
            "auc_uji_all_ben_u": _LM.safe_auc(y_ben, p_u),
            "auc_uji_v5_ns_u": a_ns_u,
            "auc_uji_v5_ben_u": a_bn_u,
            "auc_uji_v5_ns_cl": a_ns_cl,
            "auc_uji_v5_ben_cl": a_bn_cl,
            "ap_uji_v5_ns_cl": _LM.safe_ap(y_ns[v5_m], p_cl[v5_m]),
            "ap_uji_v5_ben_cl": _LM.safe_ap(y_ben[v5_m], p_cl[v5_m]),
            "auc_val_chs_hard": a_hd,
            "sel_score": (a_ns_u + a_bn_u + a_hd) / 3.0,
            "p_u": p_u,
            "p_cl": p_cl,
            "p_h": p_h,
        }

    bench_rows = [
        {
            "model": "v1_unit_asli",
            "auc_uji_all_ns_u": round(_LM.safe_auc(y_ns, v1_u4_p_u), 4),
            "auc_uji_all_ben_u": round(_LM.safe_auc(y_ben, v1_u4_p_u), 4),
            "auc_uji_v5_ns_u": round(_LM.safe_auc(y_ns[v5_m], v1_u4_p_u[v5_m]), 4),
            "auc_uji_v5_ben_u": round(_LM.safe_auc(y_ben[v5_m], v1_u4_p_u[v5_m]), 4),
            "auc_uji_v5_ns_cl": round(_LM.safe_auc(y_ns[v5_m], v1_u4_p_cl[v5_m]), 4),
            "auc_uji_v5_ben_cl": round(_LM.safe_auc(y_ben[v5_m], v1_u4_p_cl[v5_m]), 4),
            "auc_val_chs_hard": round(float(res_map["v1_unit_v6"]["auc_val_chs_hard"]), 4),
            "sel_score": round((_LM.safe_auc(y_ns[v5_m], v1_u4_p_u[v5_m]) + _LM.safe_auc(y_ben[v5_m], v1_u4_p_u[v5_m]) + float(res_map["v1_unit_v6"]["auc_val_chs_hard"])) / 3.0, 4),
        }
    ]
    for m_nm in ["v1_unit_v6", "v3_rob_syn_oof", "v3_rob_full", "v3_rob_focused", "v3_mdeb_focused", "v3_ens_foc", "v3_ens_all", "v3_ens_rob"]:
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
    df_bench.to_csv(OUT_DIR / "val_benchmark_t3.csv", index=False, encoding="utf-8-sig")
    print(df_bench.to_string(index=False), flush=True)

    # 4. Cek pemicu re-plan
    v1_ns_ref = float(_LM.safe_auc(y_ns[v5_m], v1_u4_p_u[v5_m]))
    v1_ben_ref = float(_LM.safe_auc(y_ben[v5_m], v1_u4_p_u[v5_m]))
    v1_hard_ref = float(res_map["v1_unit_v6"]["auc_val_chs_hard"])
    cands = ["v3_rob_syn_oof", "v3_rob_full", "v3_rob_focused", "v3_mdeb_focused", "v3_ens_foc", "v3_ens_all", "v3_ens_rob"]

    def _beats_replan(m_nm: str) -> bool:
        r = res_map[m_nm]
        gain_uji = max(r["auc_uji_v5_ns_cl"] - v1_ns_ref, r["auc_uji_v5_ben_cl"] - v1_ben_ref, r["auc_uji_v5_ns_u"] - v1_ns_ref, r["auc_uji_v5_ben_u"] - v1_ben_ref)
        gain_hard = r["auc_val_chs_hard"] - v1_hard_ref
        return (gain_uji >= 0.02) and (gain_hard >= 0.05)

    valid_cands = [c for c in cands if _beats_replan(c)]
    print(f"\nCek ambang lanjut: v1_unit_asli(ns={v1_ns_ref:.4f}, ben={v1_ben_ref:.4f}), v1_hard={v1_hard_ref:.4f} -> kandidat lulus={valid_cands}", flush=True)
    if not valid_cands:
        print("RE-PLAN TRIGGERED ON VAL_UJI_10 / VAL_CHS_HARD!", flush=True)
        (OUT_DIR / "config_terkunci_t3.json").write_text(json.dumps({"replan_triggered": True, "bench": bench_rows}, indent=2), encoding="utf-8")
        sys.exit(4)

    # Pilih pemenang berdasarkan sel_score
    singles = ["v3_rob_syn_oof", "v3_rob_full", "v3_rob_focused", "v3_mdeb_focused"]
    best_single = max(singles, key=lambda m: float(res_map[m]["sel_score"]))
    best_ens = max(["v3_ens_foc", "v3_ens_all", "v3_ens_rob"], key=lambda m: float(res_map[m]["sel_score"]))
    winner = best_ens if float(res_map[best_ens]["sel_score"]) >= float(res_map[best_single]["sel_score"]) + 0.010 else best_single

    # Kunci ambang pada VAL_UJI_10 (lolos_v5=True, kalimat utuh p_u)
    sc_win_v5 = res_map[winner]["p_u"][v5_m]
    ex_v5 = [ex for ex, ok in zip(val_uji_ex, v5_m) if ok]
    tau_std = float(np.quantile(sc_win_v5, 0.575))

    best_strict = None
    for thr in sorted(set(np.round(sc_win_v5, 4).tolist())):
        kept = [ex for ex, sc in zip(ex_v5, sc_win_v5) if sc >= thr]
        if len(kept) < 15:
            continue
        chs_k = {ex["chapter"] for ex in kept}
        if len(chs_k) < 8:
            continue
        sf = float(np.mean([float(ex["skor"]) for ex in kept]))
        ben_r = float(np.mean([1.0 if ex["penilaian"] == "Benar" else 0.0 for ex in kept]))
        tok_r = float(np.mean([1.0 if ex["jenis"] == "Tokoh tertukar" else 0.0 for ex in kept]))
        k_opt = (sf, ben_r, -tok_r, len(kept))
        if best_strict is None or k_opt > best_strict[0]:
            best_strict = (k_opt, float(thr), len(kept), len(chs_k), sf, ben_r)

    if best_strict is None:
        tau_strict = float(np.quantile(sc_win_v5, 0.72))
        strict_info = {"fallback": True}
    else:
        _, tau_strict, n_st, ch_st, sf_st, ben_st = best_strict
        strict_info = {"n": n_st, "ch_nonempty": ch_st, "skor_fakta": round(sf_st, 4), "benar_pct": round(ben_st, 4)}

    kept_std = [ex for ex, sc in zip(ex_v5, sc_win_v5) if sc >= tau_std]
    std_info = {
        "n": len(kept_std),
        "frac_v5": round(len(kept_std) / max(1, len(ex_v5)), 4),
        "ch_nonempty": len({ex["chapter"] for ex in kept_std}),
        "skor_fakta": round(float(np.mean([float(ex["skor"]) for ex in kept_std])), 4),
        "benar_pct": round(float(np.mean([1.0 if ex["penilaian"] == "Benar" else 0.0 for ex in kept_std])), 4),
    }

    locked = {
        "replan_triggered": False,
        "score_mode": "p_u",
        "best_single": best_single,
        "best_ens": best_ens,
        "winner": winner,
        "tau_std": round(tau_std, 4),
        "tau_strict": round(tau_strict, 4),
        "val_uji_v5_std": std_info,
        "val_uji_v5_strict": strict_info,
        "models": {
            "v3_rob_syn_oof": cal_rob_oof,
            "v3_rob_full": cal_rob_full,
            "v3_rob_focused": cal_rob_foc,
            "v3_mdeb_focused": cal_mdeb_foc,
        },
    }
    (OUT_DIR / "config_terkunci_t3.json").write_text(json.dumps(locked, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== KONFIGURASI TERKUNCI TAHAP 3-REVISI ===", flush=True)
    print(f"Pemenang: {winner} (best_single={best_single}, sel={res_map[winner]['sel_score']:.4f})", flush=True)
    print(f"tau_std   = {tau_std:.4f} -> VAL_UJI_10 {std_info}", flush=True)
    print(f"tau_strict= {tau_strict:.4f} -> VAL_UJI_10 {strict_info}", flush=True)

    del st
    gc.collect()


if __name__ == "__main__":
    main()