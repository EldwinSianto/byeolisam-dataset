"""latih_manhwa_nli_v3.py — Tahap 3 Langkah 3: Latih 3 kandidat Manhwa-NLI v3 (RoBERTa & mDeBERTa), kalibrasi suhu, & kunci ambang di VAL_UJI_10."""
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
from huggingface_hub import hf_hub_download
from scipy.optimize import minimize_scalar
from sentence_transformers import SentenceTransformer
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerFast

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SD = _load_mod("_t3_sd", Path(__file__).resolve().parent / "siapkan_data_nli_v3.py")
_IV6 = _SD._IV6
_P5 = _SD._P5
_U4 = _SD._U4

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap3")
MOD_V1 = Path("model/manhwa_nli_s0")
MOD_ROB_OOF = Path("model/manhwa_nli_v3_rob_syn_oof")
MOD_ROB_FULL = Path("model/manhwa_nli_v3_rob_full")
MOD_DEB_FULL = Path("model/manhwa_nli_v3_mdeb_full")

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
EPOCHS = 6
P_SWAP_TRAIN = 0.6


def build_swap_map_robust(prem: str, hyp: str, rng: random.Random) -> dict[str, str]:
    """Pastikan aman terhadap key pendek / None pada data input_v6 + atomik."""
    try:
        return _U4.build_swap_map(prem, hyp, rng)
    except Exception:
        return {}


def instantiate_pairs(
    examples: list[dict],
    units_map: dict[str, list[str]],
    use_deb: bool,
    p_swap: float,
    seed_val: int,
) -> list[tuple[str, str, float, float, str, dict]]:
    rng = random.Random(seed_val)
    out = []
    idx_key = "idx_deb" if use_deb else "idx_rob"
    for ex in examples:
        u_lines = units_map[ex["unit_key"]]
        prem = "\n".join(u_lines[j] for j in ex[idx_key])
        hyp = ex["kalimat"]
        if p_swap > 0 and (p_swap >= 1.0 or rng.random() < p_swap):
            mp = build_swap_map_robust(prem, hyp, rng)
            if mp:
                prem = _U4.apply_swap(prem, mp)
                hyp = _U4.apply_swap(hyp, mp)
        out.append((prem, hyp, float(ex["y"]), float(ex["weight"]), ex["split"], ex))
    return out


def load_nli_backbone(model_id: str, grad_ckpt: bool = False):
    for local_only in (True, False):
        try:
            try:
                tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, local_files_only=local_only)
            except Exception:
                tok = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(model_id, "tokenizer.json"))
            mdl = AutoModelForSequenceClassification.from_pretrained(
                model_id,
                num_labels=2,
                ignore_mismatched_sizes=True,
                dtype=torch.float32,
                id2label={0: "UNFACTUAL", 1: "FACTUAL"},
                label2id={"UNFACTUAL": 0, "FACTUAL": 1},
                local_files_only=local_only,
            ).float().to(DEV)
            if grad_ckpt:
                if hasattr(mdl.config, "use_cache"):
                    mdl.config.use_cache = False
                try:
                    mdl.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    mdl.gradient_checkpointing_enable()
            return tok, mdl
        except Exception as e:
            if not local_only:
                raise e


def smoke_test_bf16(mdl, tok, sample_pairs, bs: int, max_length: int):
    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    mt = (getattr(mdl.config, "model_type", "") or "").lower()
    mdl.train()
    # Pilih batch terpanjang untuk memastikan VRAM & panjang sekuens aman
    longest = sorted(sample_pairs, key=lambda x: len(x[0]) + len(x[1]), reverse=True)[:bs]
    inp = _U4.tokenize_nli_pairs(tok, [x[0] for x in longest], [x[1] for x in longest], max_length=max_length, model_type=mt).to(DEV)
    y = torch.tensor([x[2] for x in longest], dtype=torch.float32, device=DEV)
    sw = torch.tensor([x[3] for x in longest], dtype=torch.float32, device=DEV)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
        logits = mdl(**inp).logits.float()
        lp = F.log_softmax(logits, dim=-1)
        loss = (-(y * lp[:, 1] + (1.0 - y) * lp[:, 0]) * sw).mean()
    if not torch.isfinite(loss):
        raise RuntimeError(f"Smoke test non-finite loss: {loss.item()}")
    loss.backward()
    mdl.zero_grad(set_to_none=True)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else 0.0
    print(f"  [Smoke test] bs={bs} max_len={max_length} loss={loss.item():.4f} peak_vram={peak_gb:.2f} GB", flush=True)
    if peak_gb >= 7.0:
        raise RuntimeError(f"Smoke test VRAM melebihi anggaran 7.0 GB: {peak_gb:.2f} GB")


@torch.no_grad()
def predict_logits(mdl, tok, pairs: list[tuple], bs: int, max_length: int) -> torch.Tensor:
    if not pairs:
        return torch.empty((0, 2), dtype=torch.float32)
    mdl.eval()
    mt = (getattr(mdl.config, "model_type", "") or "").lower()
    chunks = []
    for i in range(0, len(pairs), bs):
        ch = pairs[i : i + bs]
        inp = _U4.tokenize_nli_pairs(tok, [x[0] for x in ch], [x[1] for x in ch], max_length=max_length, model_type=mt).to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
            lg = mdl(**inp).logits.float()
        chunks.append(lg.cpu())
    return torch.cat(chunks, dim=0)


def safe_auc(y_bin: np.ndarray, scores: np.ndarray) -> float:
    n1 = int(np.sum(y_bin == 1))
    n0 = int(np.sum(y_bin == 0))
    if n1 == 0 or n0 == 0:
        return 0.5
    return float(roc_auc_score(y_bin, scores))


def safe_ap(y_bin: np.ndarray, scores: np.ndarray) -> float:
    n1 = int(np.sum(y_bin == 1))
    if n1 == 0:
        return 0.0
    return float(average_precision_score(y_bin, scores))


def eval_validation_sets(
    logits_uji: torch.Tensor,
    logits_oof: torch.Tensor,
    val_uji_pairs: list[tuple],
    val_oof_pairs: list[tuple],
) -> dict:
    probs_uji = torch.softmax(logits_uji, dim=-1)[:, 1].numpy()
    probs_oof = torch.softmax(logits_oof, dim=-1)[:, 1].numpy()

    y_ns = np.array([1 if float(x[5]["skor"]) >= 0.5 else 0 for x in val_uji_pairs])
    y_ben = np.array([1 if x[5]["penilaian"] == "Benar" else 0 for x in val_uji_pairs])
    v5_m = np.array([bool(x[5].get("lolos_v5", True)) for x in val_uji_pairs])

    auc_ns = safe_auc(y_ns, probs_uji)
    auc_ben = safe_auc(y_ben, probs_uji)
    auc_ns_v5 = safe_auc(y_ns[v5_m], probs_uji[v5_m]) if v5_m.sum() > 5 else auc_ns
    auc_ben_v5 = safe_auc(y_ben[v5_m], probs_uji[v5_m]) if v5_m.sum() > 5 else auc_ben

    y_oof = np.array([1 if x[2] >= 0.5 else 0 for x in val_oof_pairs])
    auc_oof = safe_auc(y_oof, probs_oof)

    combo = 0.50 * auc_ns + 0.25 * auc_ben + 0.25 * auc_oof
    return {
        "auc_uji_ns": auc_ns,
        "auc_uji_ben": auc_ben,
        "auc_uji_v5_ns": auc_ns_v5,
        "auc_uji_v5_ben": auc_ben_v5,
        "auc_oof_val": auc_oof,
        "combo": combo,
        "probs_uji": probs_uji,
        "probs_oof": probs_oof,
    }


def fit_temperature_soft(logits: torch.Tensor, y_soft: torch.Tensor) -> tuple[float, float, float]:
    def _nll(t: float) -> float:
        lp = F.log_softmax(logits / max(1e-3, t), dim=-1)
        return float((-(y_soft * lp[:, 1] + (1.0 - y_soft) * lp[:, 0])).mean().item())

    nll_before = _nll(1.0)
    res = minimize_scalar(_nll, bounds=(0.2, 5.0), method="bounded")
    t_opt = float(res.x)
    nll_after = _nll(t_opt)
    return t_opt, nll_before, nll_after


def train_candidate(
    cand_name: str,
    model_id: str,
    out_dir: Path,
    train_examples: list[dict],
    val_uji_ex: list[dict],
    val_oof_ex: list[dict],
    units_map: dict[str, list[str]],
    attempts: list[tuple[str, int, int, float, int, bool]],
) -> dict:
    """Latih 1 kandidat NLI v3 dan simpan bobot terbaik + calibration.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pos_mass = sum(float(ex["weight"]) * float(ex["y"]) for ex in train_examples)
    neg_mass = sum(float(ex["weight"]) * (1.0 - float(ex["y"])) for ex in train_examples)
    pos_wt = min(2.0, math.sqrt(neg_mass / max(1e-6, pos_mass)))

    for ai, (actual_id, bs, accum, lr, max_len, grad_ckpt) in enumerate(attempts):
        mdl = None
        try:
            use_deb = ("deberta" in actual_id.lower()) and (max_len > 512)
            print(f"\n=== MELATIH {cand_name} ({actual_id}) -> {out_dir} [bs={bs}x{accum}, len={max_len}, gc={grad_ckpt}, use_deb_win={use_deb}, pos_wt={pos_wt:.3f}] ===", flush=True)
            tok, mdl = load_nli_backbone(actual_id, grad_ckpt=grad_ckpt)

            val_uji_pairs = instantiate_pairs(val_uji_ex, units_map, use_deb=use_deb, p_swap=0.0, seed_val=100)
            val_oof_pairs = instantiate_pairs(val_oof_ex, units_map, use_deb=use_deb, p_swap=0.0, seed_val=101)
            smoke_pairs = instantiate_pairs(train_examples[:32], units_map, use_deb=use_deb, p_swap=0.0, seed_val=7)
            smoke_test_bf16(mdl, tok, smoke_pairs, bs=bs, max_length=max_len)

            opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=0.01)
            n_batches = math.ceil(len(train_examples) / bs)
            steps_per_ep = math.ceil(n_batches / accum)
            tot_steps = EPOCHS * steps_per_ep
            warm_steps = max(1, int(0.1 * tot_steps))
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt,
                lambda s: (s + 1) / warm_steps if s < warm_steps else 0.5 * (1.0 + np.cos(np.pi * (s - warm_steps) / max(1, tot_steps - warm_steps))),
            )
            mt = (getattr(mdl.config, "model_type", "") or "").lower()

            lg_u0 = predict_logits(mdl, tok, val_uji_pairs, bs=16, max_length=max_len)
            lg_o0 = predict_logits(mdl, tok, val_oof_pairs, bs=16, max_length=max_len)
            ev0 = eval_validation_sets(lg_u0, lg_o0, val_uji_pairs, val_oof_pairs)
            print(
                f"  Epoch 0 | uji_ns={ev0['auc_uji_ns']:.4f} uji_ben={ev0['auc_uji_ben']:.4f} "
                f"uji_v5_ns={ev0['auc_uji_v5_ns']:.4f} oof_val={ev0['auc_oof_val']:.4f} combo={ev0['combo']:.4f}",
                flush=True,
            )

            best_combo = -1.0
            best_ep = 0
            best_meta = {}
            best_lg_u, best_lg_o = None, None
            hist = []

            for ep in range(1, EPOCHS + 1):
                t0 = time.time()
                mdl.train()
                ep_pairs = instantiate_pairs(train_examples, units_map, use_deb=use_deb, p_swap=P_SWAP_TRAIN, seed_val=SEED + ep * 999)
                random.Random(SEED + ep).shuffle(ep_pairs)

                losses = []
                opt.zero_grad(set_to_none=True)
                n_ep_b = math.ceil(len(ep_pairs) / bs)
                for bi, i in enumerate(range(0, len(ep_pairs), bs)):
                    chunk = ep_pairs[i : i + bs]
                    inp = _U4.tokenize_nli_pairs(tok, [x[0] for x in chunk], [x[1] for x in chunk], max_length=max_len, model_type=mt).to(DEV)
                    y = torch.tensor([x[2] for x in chunk], dtype=torch.float32, device=DEV)
                    sw = torch.tensor([x[3] for x in chunk], dtype=torch.float32, device=DEV)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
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
                        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                        opt.step()
                        sched.step()
                        opt.zero_grad(set_to_none=True)

                lg_u = predict_logits(mdl, tok, val_uji_pairs, bs=16, max_length=max_len)
                lg_o = predict_logits(mdl, tok, val_oof_pairs, bs=16, max_length=max_len)
                ev = eval_validation_sets(lg_u, lg_o, val_uji_pairs, val_oof_pairs)
                saved = ev["combo"] > best_combo
                if saved:
                    best_combo = ev["combo"]
                    best_ep = ep
                    best_lg_u, best_lg_o = lg_u, lg_o
                    best_meta = {k: round(float(v), 4) for k, v in ev.items() if isinstance(v, (int, float))}
                    mdl.save_pretrained(out_dir)
                    tok.save_pretrained(out_dir)
                row = {
                    "epoch": ep,
                    "backbone": actual_id,
                    "loss_train": round(float(np.mean(losses)), 4),
                    "auc_uji_ns": round(ev["auc_uji_ns"], 4),
                    "auc_uji_ben": round(ev["auc_uji_ben"], 4),
                    "auc_uji_v5_ns": round(ev["auc_uji_v5_ns"], 4),
                    "auc_uji_v5_ben": round(ev["auc_uji_v5_ben"], 4),
                    "auc_oof_val": round(ev["auc_oof_val"], 4),
                    "combo": round(ev["combo"], 4),
                    "detik": round(time.time() - t0, 1),
                    "saved": saved,
                }
                hist.append(row)
                print(f"  {row}", flush=True)

            pd.DataFrame(hist).to_csv(OUT_DIR / f"log_latih_{cand_name}.csv", index=False, encoding="utf-8-sig")

            # Fit temperature on VAL_UJI_10 + VAL_CHS_OOF
            lg_cal = torch.cat([best_lg_u, best_lg_o], dim=0)
            y_cal = torch.tensor([x[2] for x in val_uji_pairs] + [x[2] for x in val_oof_pairs], dtype=torch.float32)
            t_opt, nll_b, nll_a = fit_temperature_soft(lg_cal, y_cal)

            cal_info = {
                "name": cand_name,
                "backbone": actual_id,
                "max_length": max_len,
                "use_deb_win": use_deb,
                "ep_best": best_ep,
                "temperature": round(t_opt, 4),
                "nll_before": round(nll_b, 4),
                "nll_after": round(nll_a, 4),
                **best_meta,
            }
            (out_dir / "calibration.json").write_text(json.dumps(cal_info, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  Kalibrasi {cand_name}: T={t_opt:.3f} (NLL {nll_b:.4f} -> {nll_a:.4f}) combo={best_meta['combo']:.4f}", flush=True)

            del mdl, opt, sched
            gc.collect()
            if DEV == "cuda":
                torch.cuda.empty_cache()
            return cal_info
        except Exception as e:
            print(f"  Peringatan {cand_name} attempt {ai} ({actual_id}) gagal: {type(e).__name__}: {e}", flush=True)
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

    data_p = OUT_DIR / "data_nli_v3.json"
    assert data_p.exists(), f"{data_p} belum ada — jalankan siapkan_data_nli_v3.py dahulu!"
    payload = json.loads(data_p.read_text(encoding="utf-8"))
    units_map: dict[str, list[str]] = payload["units"]
    all_ex: list[dict] = payload["examples"]
    splits_meta = payload["splits"]

    # Verifikasi bebas kebocoran REM15 / CADANGAN8
    rem15_s = set(splits_meta["rem15"])
    cad8_s = set(splits_meta["cadangan8"])
    ex_chs = {ex["chapter"] for ex in all_ex}
    assert not (ex_chs & rem15_s) and not (ex_chs & cad8_s)

    by_sp: dict[str, list[dict]] = {}
    for ex in all_ex:
        by_sp.setdefault(ex["split"], []).append(ex)

    train_syn_oof = by_sp["syn_train"] + by_sp["oof_train"]
    train_full = train_syn_oof + by_sp["real_train"]
    val_uji = by_sp["val_uji"]

    # VAL_CHS_OOF: gunakan val_oof jika cukup seimbang (>=5 pos & >=5 neg), atau gabungkan val_oof + val_syn
    val_oof_only = by_sp["val_oof"]
    n_oof_pos = sum(1 for ex in val_oof_only if float(ex["y"]) >= 0.5)
    n_oof_neg = sum(1 for ex in val_oof_only if float(ex["y"]) < 0.5)
    if n_oof_pos >= 5 and n_oof_neg >= 5:
        val_oof_eval = val_oof_only
        oof_tag = f"val_oof ({n_oof_pos}+ / {n_oof_neg}-)"
    else:
        val_oof_eval = val_oof_only + by_sp["val_syn"]
        oof_tag = f"val_oof+val_syn ({sum(1 for e in val_oof_eval if e['y']>=0.5)}+ / {sum(1 for e in val_oof_eval if e['y']<0.5)}-)"

    print(
        f"Data latih siap:\n"
        f"  rob_syn_oof: {len(train_syn_oof)} (syn={len(by_sp['syn_train'])}, oof={len(by_sp['oof_train'])})\n"
        f"  rob/mdeb_full: {len(train_full)} (+ real_train={len(by_sp['real_train'])})\n"
        f"  val_uji_10 : {len(val_uji)} (lolos_v5={sum(1 for e in val_uji if e.get('lolos_v5', True))})\n"
        f"  val_oof    : {oof_tag}",
        flush=True,
    )

    # 1. Latih 3 kandidat v3
    cal_syn = train_candidate(
        "v3_rob_syn_oof",
        _U4.NLI_ROBERTA_MODEL,
        MOD_ROB_OOF,
        train_syn_oof,
        val_uji,
        val_oof_eval,
        units_map,
        attempts=[(_U4.NLI_ROBERTA_MODEL, 8, 2, 2e-5, 512, False)],
    )
    cal_rob = train_candidate(
        "v3_rob_full",
        _U4.NLI_ROBERTA_MODEL,
        MOD_ROB_FULL,
        train_full,
        val_uji,
        val_oof_eval,
        units_map,
        attempts=[(_U4.NLI_ROBERTA_MODEL, 8, 2, 2e-5, 512, False)],
    )
    cal_deb = train_candidate(
        "v3_mdeb_full",
        _U4.NLI_MDEBERTA_MODEL,
        MOD_DEB_FULL,
        train_full,
        val_uji,
        val_oof_eval,
        units_map,
        attempts=[
            (_U4.NLI_MDEBERTA_MODEL, 4, 4, 1.5e-5, 640, True),
            (_U4.NLI_MDEBERTA_MODEL, 2, 8, 1.5e-5, 512, True),
            (_U4.NLI_ROBERTA_LARGE_MODEL, 4, 4, 1e-5, 512, True),
        ],
    )

    # 2. Evaluasi & bandingkan v1_unit vs 3 kandidat v3 + v3_ens hanya pada VAL_UJI_10 & VAL_CHS_OOF
    print("\n=== BENCHMARK VALIDASI v1 vs v3 DI VAL_UJI_10 & VAL_CHS_OOF ===", flush=True)
    # Hitung v1_unit langsung pada premis v6 dan muat juga v1_unit asli buta_resmi (lines_v4)
    df_resmi = pd.read_csv("evaluasi_manusia/uji_resmi_26ch/buta_resmi/kalimat_dinilai_26ch.csv", encoding="utf-8-sig").fillna("")
    v1_orig_map = {
        (r["chapter"], _U4._norm_cmp(r["kalimat"])): float(r["v1_unit"])
        for _, r in df_resmi.iterrows()
        if str(r.get("v1_unit", "")).strip() != ""
    }

    score_map_uji: dict[str, np.ndarray] = {}
    score_map_oof: dict[str, np.ndarray] = {}
    score_map_uji["v1_unit_v4"] = np.array(
        [v1_orig_map[(ex["chapter"], _U4._norm_cmp(ex["kalimat"]))] for ex in val_uji],
        dtype=float,
    )

    models_to_score = [
        ("v1_unit_v6", MOD_V1, False, 512, 1.0),
        ("v3_rob_syn_oof", MOD_ROB_OOF, bool(cal_syn["use_deb_win"]), int(cal_syn["max_length"]), float(cal_syn["temperature"])),
        ("v3_rob_full", MOD_ROB_FULL, bool(cal_rob["use_deb_win"]), int(cal_rob["max_length"]), float(cal_rob["temperature"])),
        ("v3_mdeb_full", MOD_DEB_FULL, bool(cal_deb["use_deb_win"]), int(cal_deb["max_length"]), float(cal_deb["temperature"])),
    ]
    for m_nm, m_dir, u_deb, mlen, temp in models_to_score:
        tok, mdl = load_nli_backbone(str(m_dir), grad_ckpt=False)
        pairs_u = instantiate_pairs(val_uji, units_map, use_deb=u_deb, p_swap=0.0, seed_val=0)
        pairs_o = instantiate_pairs(val_oof_eval, units_map, use_deb=u_deb, p_swap=0.0, seed_val=0)
        lg_u = predict_logits(mdl, tok, pairs_u, bs=16, max_length=mlen)
        lg_o = predict_logits(mdl, tok, pairs_o, bs=16, max_length=mlen)
        score_map_uji[m_nm] = torch.softmax(lg_u / max(1e-3, temp), dim=-1)[:, 1].numpy()
        score_map_oof[m_nm] = torch.softmax(lg_o / max(1e-3, temp), dim=-1)[:, 1].numpy()
        del mdl
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()

    score_map_uji["v3_ens"] = 0.5 * score_map_uji["v3_rob_full"] + 0.5 * score_map_uji["v3_mdeb_full"]
    score_map_oof["v3_ens"] = 0.5 * score_map_oof["v3_rob_full"] + 0.5 * score_map_oof["v3_mdeb_full"]

    y_ns = np.array([1 if float(ex["skor"]) >= 0.5 else 0 for ex in val_uji])
    y_ben = np.array([1 if ex["penilaian"] == "Benar" else 0 for ex in val_uji])
    v5_m = np.array([bool(ex.get("lolos_v5", True)) for ex in val_uji])
    y_oof = np.array([1 if float(ex["y"]) >= 0.5 else 0 for ex in val_oof_eval])

    bench_rows = []
    for m_nm, sc_u in score_map_uji.items():
        sc_o = score_map_oof.get(m_nm)
        row = {
            "model": m_nm,
            "n_uji": len(val_uji),
            "n_uji_v5": int(v5_m.sum()),
            "auc_uji_all_ns": round(safe_auc(y_ns, sc_u), 4),
            "auc_uji_all_ben": round(safe_auc(y_ben, sc_u), 4),
            "auc_uji_v5_ns": round(safe_auc(y_ns[v5_m], sc_u[v5_m]), 4),
            "auc_uji_v5_ben": round(safe_auc(y_ben[v5_m], sc_u[v5_m]), 4),
            "ap_uji_v5_ns": round(safe_ap(y_ns[v5_m], sc_u[v5_m]), 4),
            "ap_uji_v5_ben": round(safe_ap(y_ben[v5_m], sc_u[v5_m]), 4),
            "auc_val_oof": round(safe_auc(y_oof, sc_o), 4) if sc_o is not None else np.nan,
        }
        bench_rows.append(row)
    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(OUT_DIR / "val_benchmark_t3.csv", index=False, encoding="utf-8-sig")
    print(df_bench.to_string(index=False), flush=True)

    # 3. Cek pemicu re-plan (+0.03 vs v1_unit terbaik di VAL_UJI_10 lolos_v5=True)
    base_v1_ns = max(
        float(df_bench.loc[df_bench["model"] == "v1_unit_v4", "auc_uji_v5_ns"].iloc[0]),
        float(df_bench.loc[df_bench["model"] == "v1_unit_v6", "auc_uji_v5_ns"].iloc[0]),
    )
    cand_names = ["v3_rob_syn_oof", "v3_rob_full", "v3_mdeb_full", "v3_ens"]
    best_cand_ns = max(float(df_bench.loc[df_bench["model"] == c, "auc_uji_v5_ns"].iloc[0]) for c in cand_names)
    gain_ns = best_cand_ns - base_v1_ns
    print(f"\nCek ambang lanjut VAL_UJI_10 (lolos_v5=True): v1_unit_best={base_v1_ns:.4f}, v3_best={best_cand_ns:.4f}, delta={gain_ns:+.4f}", flush=True)

    if gain_ns < 0.03:
        print(f"RE-PLAN TRIGGERED ON VAL_UJI_10: delta Non-Salah AUC ({gain_ns:+.4f}) < +0.03 vs v1_unit! Menghentikan sebelum menyentuh rem15.", flush=True)
        (OUT_DIR / "config_terkunci_t3.json").write_text(
            json.dumps({"replan_triggered": True, "base_v1_ns": base_v1_ns, "best_cand_ns": best_cand_ns, "gain_ns": gain_ns}, indent=2),
            encoding="utf-8",
        )
        sys.exit(4)

    # 4. Pilih model pemenang & kunci ambang tau_std + tau_strict pada VAL_UJI_10 (lolos_v5=True)
    singles = ["v3_rob_syn_oof", "v3_rob_full", "v3_mdeb_full"]
    single_sorted = sorted(
        singles,
        key=lambda m: (
            float(df_bench.loc[df_bench["model"] == m, "auc_uji_v5_ns"].iloc[0]),
            float(df_bench.loc[df_bench["model"] == m, "auc_uji_v5_ben"].iloc[0]),
        ),
        reverse=True,
    )
    best_single = single_sorted[0]
    auc_single_ns = float(df_bench.loc[df_bench["model"] == best_single, "auc_uji_v5_ns"].iloc[0])
    auc_ens_ns = float(df_bench.loc[df_bench["model"] == "v3_ens", "auc_uji_v5_ns"].iloc[0])
    if auc_ens_ns >= auc_single_ns + 0.015:
        winner = "v3_ens"
    else:
        winner = best_single

    # Kunci tau_std (target sisa ~40%-45% kalimat lolos_v5) & tau_strict (maks skor_fakta dg >=8/10 ch & >=1.5 kal/ch)
    sc_win_v5 = score_map_uji[winner][v5_m]
    ex_v5 = [ex for ex, ok in zip(val_uji, v5_m) if ok]
    tau_std = float(np.quantile(sc_win_v5, 0.575))

    best_strict = None
    cands_thr = sorted(set(np.round(sc_win_v5, 4).tolist()))
    for thr in cands_thr:
        kept = [ex for ex, sc in zip(ex_v5, sc_win_v5) if sc >= thr]
        if len(kept) < 15:  # < 1.5 kal/ch pada 10 chapter
            continue
        chs_k = {ex["chapter"] for ex in kept}
        if len(chs_k) < 8:
            continue
        sf = float(np.mean([float(ex["skor"]) for ex in kept]))
        ben_r = float(np.mean([1.0 if ex["penilaian"] == "Benar" else 0.0 for ex in kept]))
        tok_r = float(np.mean([1.0 if ex["jenis"] == "Tokoh tertukar" else 0.0 for ex in kept]))
        key_opt = (sf, ben_r, -tok_r, len(kept))
        if best_strict is None or key_opt > best_strict[0]:
            best_strict = (key_opt, float(thr), len(kept), len(chs_k), sf, ben_r)

    if best_strict is None:
        tau_strict = float(np.quantile(sc_win_v5, 0.72))
        strict_info = {"fallback": True, "tau": tau_strict}
    else:
        _, tau_strict, n_st, ch_st, sf_st, ben_st = best_strict
        strict_info = {"fallback": False, "n": n_st, "ch_nonempty": ch_st, "skor_fakta": round(sf_st, 4), "benar_pct": round(ben_st, 4)}

    # Juga catat metrik tau_std pada VAL_UJI_10
    kept_std = [ex for ex, sc in zip(ex_v5, sc_win_v5) if sc >= tau_std]
    std_info = {
        "n": len(kept_std),
        "frac_v5": round(len(kept_std) / max(1, len(ex_v5)), 4),
        "ch_nonempty": len({ex["chapter"] for ex in kept_std}),
        "skor_fakta": round(float(np.mean([float(ex["skor"]) for ex in kept_std])), 4),
        "benar_pct": round(float(np.mean([1.0 if ex["penilaian"] == "Benar" else 0.0 for ex in kept_std])), 4),
    }

    locked_cfg = {
        "replan_triggered": False,
        "base_v1_v5_ns_auc": base_v1_ns,
        "best_cand_v5_ns_auc": best_cand_ns,
        "gain_vs_v1": round(gain_ns, 4),
        "best_single": best_single,
        "winner": winner,
        "tau_std": round(tau_std, 4),
        "tau_strict": round(tau_strict, 4),
        "val_uji_v5_std": std_info,
        "val_uji_v5_strict": strict_info,
        "models": {
            "v3_rob_syn_oof": cal_syn,
            "v3_rob_full": cal_rob,
            "v3_mdeb_full": cal_deb,
        },
    }
    (OUT_DIR / "config_terkunci_t3.json").write_text(json.dumps(locked_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== KONFIGURASI TERKUNCI TAHAP 3 ===", flush=True)
    print(f"Pemenang: {winner} (best_single={best_single}, auc_v5_ns={auc_single_ns:.4f}, ens={auc_ens_ns:.4f})", flush=True)
    print(f"tau_std   = {tau_std:.4f} -> VAL_UJI_10 {std_info}", flush=True)
    print(f"tau_strict= {tau_strict:.4f} -> VAL_UJI_10 {strict_info}", flush=True)


if __name__ == "__main__":
    main()