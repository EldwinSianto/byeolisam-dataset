"""latih_manhwa_nli_v2.py — Latih & adu dua backbone Manhwa-NLI v2 (RoBERTa vs mDeBERTa/RoBERTa-large) dengan hard negatives v4, premis jendela, & kalibrasi suhu."""
import argparse
import csv
import gc
import json
import math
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, roc_auc_score
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerFast

import adegan
import util_v4 as U4

OUT_DIR = Path("evaluasi_manusia/uji_latih_terbaik_v4")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MOD_ROB = Path("model/manhwa_nli_v2_roberta")
MOD_DEB = Path("model/manhwa_nli_v2_mdeberta")
MOD_V1 = Path("model/manhwa_nli_s0")

SEED = 0
EPOCHS = 6
P_SWAP_TRAIN = 0.6
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def build_hard_negatives_v4(sent_pos: str, unit_lines: list[str], other_sents: list[str], rng) -> list[tuple[str, str]]:
    """Bangkitkan hingga 6 hard negative beragam: swap, dir_swap, mood_flip, neg, voc_unknown, cross, clause_mix."""
    negs = []
    seen = {sent_pos}
    unit_joined = "\n".join(unit_lines)
    unit_names = U4.extract_names_in_text(unit_joined, U4.TOKO_NAMA)
    sent_names = U4.extract_names_in_text(sent_pos, U4.TOKO_NAMA)

    def _add(tag, cand):
        if cand and cand != sent_pos and cand not in seen:
            seen.add(cand)
            negs.append((tag, cand))
            return True
        return False

    # 1. swap
    cand_swap = None
    if len(sent_names) >= 2:
        same_bat = [
            (a, b)
            for i, a in enumerate(sent_names)
            for b in sent_names[i + 1 :]
            if U4.has_batchim(a[-1]) == U4.has_batchim(b[-1])
        ]
        a, b = rng.choice(same_bat if same_bat else [(sent_names[0], sent_names[1])])
        cand_swap = U4.replace_names_with_particles(sent_pos, {a: b, b: a})
    elif len(sent_names) == 1:
        a = sent_names[0]
        alt = [n for n in unit_names if n != a]
        if alt:
            same_bat = [b for b in alt if U4.has_batchim(b[-1]) == U4.has_batchim(a[-1])]
            b = rng.choice(same_bat if same_bat else alt)
            cand_swap = U4.replace_names_with_particles(sent_pos, {a: b})
        elif "누군가" in unit_joined:
            cand_swap = U4.replace_names_with_particles(sent_pos, {a: "누군가"})
    elif "누군가" in sent_pos and unit_names:
        cand_swap = U4.replace_names_with_particles(sent_pos, {"누군가": rng.choice(unit_names)})
    if not _add("swap", cand_swap) and sent_names:
        a = sent_names[0]
        alt_g = [n for n in U4.TOKO_NAMA[:15] if n != a and U4.has_batchim(n[-1]) == U4.has_batchim(a[-1])]
        if alt_g:
            _add("swap", U4.replace_names_with_particles(sent_pos, {a: rng.choice(alt_g)}))

    # 2. dir_swap (hanya bila pola A... B에게 ada)
    _add("dir_swap", U4.swap_direction(sent_pos, unit_names, U4.TOKO_NAMA, rng))

    # 3. mood_flip (tanya <-> pernyataan / ajakan <-> larangan)
    _add("mood_flip", U4.flip_mood(sent_pos))

    # 4. neg (polaritas v4)
    _add("neg", U4.flip_negation_v4(sent_pos))

    # 5. voc_unknown (bila ada Unknown memanggil tokoh)
    _add("voc_unknown", U4.make_voc_unknown_neg(sent_pos, unit_lines, U4.TOKO_NAMA, rng))

    # 6. cross (unit lain di chapter yang sama)
    if other_sents:
        for _ in range(5):
            if _add("cross", rng.choice(other_sents)):
                break

    # 7. clause_mix (campur 1 klausa benar + 1 klausa unit lain / klausa kedua ditukar tokoh)
    clauses_cur = re.split(r"(?<=[고며]),\s+|(?<=지만),?\s+|(?<=는데),?\s+", sent_pos)
    added_mix = False
    if len(clauses_cur) >= 2 and other_sents:
        for _ in range(5):
            osent = rng.choice(other_sents)
            clauses_oth = re.split(r"(?<=[고며]),\s+|(?<=지만),?\s+|(?<=는데),?\s+", osent)
            if len(clauses_oth) >= 2:
                sep = " " if clauses_cur[0].endswith((",", " ")) else ", "
                if _add("clause_mix", f"{clauses_cur[0]}{sep}{clauses_oth[-1]}"):
                    added_mix = True
                    break
    if not added_mix and len(clauses_cur) >= 2:
        c2_names = U4.extract_names_in_text(clauses_cur[1], U4.TOKO_NAMA)
        if c2_names:
            a = c2_names[0]
            alt = [n for n in (unit_names + U4.TOKO_NAMA[:12]) if n != a]
            if alt:
                c2_bad = U4.replace_names_with_particles(clauses_cur[1], {a: rng.choice(alt)})
                sep = " " if clauses_cur[0].endswith((",", " ")) else ", "
                _add("clause_mix", f"{clauses_cur[0]}{sep}{c2_bad}")

    return negs[:6]


def precompute_unit_examples(df_dialog, tok_seg, enc, rng):
    R = pd.read_csv("acuan/adegan_latih.csv", encoding="utf-8-sig")
    uji = set(pd.read_csv("ringkasan/metrik.csv", encoding="utf-8-sig").query("set == 'uji'")["nama"])
    assert not (set(R["chapter"]) & (U4.DILARANG | uji)), "Data latih bocor ke set setel/uji!"

    train_units, val_units = [], []
    by_ch_sents, unit_records = {}, []

    for c, g in R.groupby("chapter"):
        U = adegan.unit_chapter(df_dialog[df_dialog["chapter"] == c], tok_seg)
        ch_unit_sents = {}
        for r in g.itertuples():
            u = U[r.unit - 1]
            assert (u.bubble_id.iloc[0], u.bubble_id.iloc[-1]) == (r.balon_awal, r.balon_akhir), (c, r.unit)
            lines = U4.bersih_gabung_v4_lines(u)
            sents = U4.SPLIT(r.ringkasan_ko)
            ch_unit_sents[int(r.unit)] = sents
            unit_records.append((c, int(r.unit), lines, sents))
        by_ch_sents[c] = ch_unit_sents

    kind_counts = {}
    for c, unit_no, lines, sents in unit_records:
        other_sents = [s for uno, ss in by_ch_sents[c].items() if uno != unit_no for s in ss]
        E_lines = enc(lines)
        raw_items, to_enc = [], []
        for s_pos in sents:
            raw_items.append((1, "pos", s_pos))
            to_enc.append(s_pos)
            kind_counts["pos"] = kind_counts.get("pos", 0) + 1
            for tag, s_neg in build_hard_negatives_v4(s_pos, lines, other_sents, rng):
                raw_items.append((0, tag, s_neg))
                to_enc.append(s_neg)
                if c not in U4.VAL_CHS:
                    kind_counts[tag] = kind_counts.get(tag, 0) + 1
        Es = enc(to_enc)
        cand_pairs = []
        for (lbl, kind, s_txt), e in zip(raw_items, Es):
            sim = E_lines @ e
            win_idx = U4.select_window_indices(sim, seed_k=5, radius=1, max_lines=12)
            cand_pairs.append((lbl, kind, s_txt, win_idx))
        rec = {"chapter": c, "unit": unit_no, "lines": lines, "pairs": cand_pairs}
        if c in U4.VAL_CHS:
            val_units.append(rec)
        else:
            train_units.append(rec)

    print("Distribusi pasangan latih per jenis:", kind_counts, flush=True)
    return train_units, val_units


def instantiate_pairs(units, p_swap: float, seed_val: int) -> list[tuple[str, str, int, str]]:
    rng = random.Random(seed_val)
    out = []
    for u in units:
        lines = u["lines"]
        for lbl, kind, sent, win_idx in u["pairs"]:
            prem = "\n".join(lines[j] for j in win_idx)
            hyp = sent
            if p_swap > 0 and (p_swap >= 1.0 or rng.random() < p_swap):
                mp = U4.build_swap_map(prem, hyp, rng)
                if mp:
                    prem = U4.apply_swap(prem, mp)
                    hyp = U4.apply_swap(hyp, mp)
            out.append((prem, hyp, lbl, kind))
    return out


def eval_split(mdl, tok, pairs: list[tuple[str, str, int, str]], bs: int, max_length: int):
    mdl.eval()
    mt = (getattr(mdl.config, "model_type", "") or "").lower()
    logits_all, labels = [], []
    tot_loss = 0.0
    with torch.no_grad():
        for i in range(0, len(pairs), bs):
            chunk = pairs[i : i + bs]
            inp = U4.tokenize_nli_pairs(
                tok, [x[0] for x in chunk], [x[1] for x in chunk], max_length=max_length, model_type=mt
            ).to(DEV)
            y = torch.tensor([x[2] for x in chunk], dtype=torch.long, device=DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                lg = mdl(**inp).logits.float()
                loss = F.cross_entropy(lg, y, reduction="sum")
            tot_loss += float(loss.item())
            logits_all.append(lg.cpu())
            labels.extend([x[2] for x in chunk])
    lg_cat = torch.cat(logits_all, dim=0)
    probs = torch.softmax(lg_cat, dim=-1)[:, 1].numpy()
    y_arr = np.array(labels)
    auc = float(roc_auc_score(y_arr, probs))
    ap = float(average_precision_score(y_arr, probs))
    return tot_loss / max(1, len(pairs)), auc, ap, lg_cat, torch.tensor(y_arr, dtype=torch.long)


def load_candidate_backbone(model_id: str, prefer_fast_auto: bool = True):
    try:
        tok = AutoTokenizer.from_pretrained(model_id, use_fast=prefer_fast_auto, local_files_only=True)
        mdl = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            num_labels=2,
            ignore_mismatched_sizes=True,
            id2label={0: "UNFACTUAL", 1: "FACTUAL"},
            label2id={"UNFACTUAL": 0, "FACTUAL": 1},
            local_files_only=True,
        ).to(DEV)
    except Exception:
        try:
            tok = AutoTokenizer.from_pretrained(model_id, use_fast=prefer_fast_auto)
        except Exception:
            pjson = hf_hub_download(model_id, "tokenizer.json")
            tok = PreTrainedTokenizerFast(tokenizer_file=pjson)
        mdl = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            num_labels=2,
            ignore_mismatched_sizes=True,
            id2label={0: "UNFACTUAL", 1: "FACTUAL"},
            label2id={"UNFACTUAL": 0, "FACTUAL": 1},
        ).to(DEV)
    return tok, mdl


def smoke_test_bf16(mdl, tok, sample_pairs, bs: int, max_length: int):
    """Uji 1 batch bf16 untuk memastikan loss finite dan VRAM aman."""
    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    mt = (getattr(mdl.config, "model_type", "") or "").lower()
    mdl.train()
    chunk = sample_pairs[:bs]
    inp = U4.tokenize_nli_pairs(tok, [x[0] for x in chunk], [x[1] for x in chunk], max_length=max_length, model_type=mt).to(DEV)
    y = torch.tensor([x[2] for x in chunk], dtype=torch.long, device=DEV)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
        logits = mdl(**inp).logits.float()
        loss = F.cross_entropy(logits, y)
    if not torch.isfinite(loss):
        raise RuntimeError(f"Smoke test menghasilkan loss non-finite: {loss.item()}")
    loss.backward()
    mdl.zero_grad(set_to_none=True)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else 0.0
    print(f"  [Smoke test] loss={loss.item():.4f}, peak_vram={peak_gb:.2f} GB", flush=True)
    if peak_gb >= 14.5:
        raise RuntimeError(f"Smoke test VRAM terlalu tinggi: {peak_gb:.2f} GB")


def fit_temperature(logits_val: torch.Tensor, y_val: torch.Tensor) -> tuple[float, float, float]:
    nll_before = float(F.cross_entropy(logits_val, y_val).item())
    res = minimize_scalar(
        lambda t: float(F.cross_entropy(logits_val / t, y_val).item()),
        bounds=(0.2, 5.0),
        method="bounded",
    )
    t_opt = float(res.x)
    nll_after = float(res.fun)
    return t_opt, nll_before, nll_after


def train_one_backbone(name: str, model_id: str, out_dir: Path, train_units, val_orig, val_swap, bs: int, accum: int, lr: float, max_length: int, log_name: str, fallback_large: bool = False):
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = [(model_id, bs, accum, lr, max_length)]
    if fallback_large:
        candidates.append((U4.NLI_ROBERTA_LARGE_MODEL, 8, 2, 1e-5, 508))

    n_pos_tr = sum(1 for u in train_units for x in u["pairs"] if x[0] == 1)
    n_neg_tr = sum(1 for u in train_units for x in u["pairs"] if x[0] == 0)
    pos_wt = min(2.5, float(np.sqrt(n_neg_tr / max(1, n_pos_tr))))
    ce_weights = torch.tensor([1.0, pos_wt], dtype=torch.float32, device=DEV)

    for ci, (actual_id, cur_bs, cur_acc, cur_lr, cur_mlen) in enumerate(candidates):
        mdl = None
        try:
            print(f"\n=== MELATIH KANDIDAT {name} ({actual_id}) -> {out_dir} ===", flush=True)
            tok, mdl = load_candidate_backbone(actual_id)
            smoke_pairs = instantiate_pairs(train_units[:8], p_swap=0.0, seed_val=7)
            smoke_test_bf16(mdl, tok, smoke_pairs, bs=cur_bs, max_length=cur_mlen)
            print(f"  Train pairs={n_pos_tr+n_neg_tr} (pos={n_pos_tr}, neg={n_neg_tr}, pos_wt={pos_wt:.3f}), bs={cur_bs}x{cur_acc}, lr={cur_lr}", flush=True)

            opt = torch.optim.AdamW(mdl.parameters(), lr=cur_lr, weight_decay=0.01)
            n_batches = math.ceil((n_pos_tr + n_neg_tr) / cur_bs)
            steps_per_ep = math.ceil(n_batches / cur_acc)
            tot_steps = EPOCHS * steps_per_ep
            warm_steps = max(1, int(0.1 * tot_steps))
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt,
                lambda s: (s + 1) / warm_steps if s < warm_steps else 0.5 * (1.0 + np.cos(np.pi * (s - warm_steps) / max(1, tot_steps - warm_steps))),
            )
            mt = (getattr(mdl.config, "model_type", "") or "").lower()

            _, a0, ap0, _, _ = eval_split(mdl, tok, val_orig, bs=32, max_length=cur_mlen)
            _, as0, aps0, _, _ = eval_split(mdl, tok, val_swap, bs=32, max_length=cur_mlen)
            print(f"  Epoch 0 | val_orig auc={a0:.4f} ap={ap0:.4f} | val_swap auc={as0:.4f} ap={aps0:.4f}", flush=True)

            best_auc = -1.0
            ep_best = 0
            best_stats = {}
            hist = []
            for ep in range(1, EPOCHS + 1):
                t0 = time.time()
                mdl.train()
                ep_pairs = instantiate_pairs(train_units, p_swap=P_SWAP_TRAIN, seed_val=SEED + ep * 999)
                random.Random(SEED + ep).shuffle(ep_pairs)
                losses = []
                opt.zero_grad(set_to_none=True)
                n_ep_b = math.ceil(len(ep_pairs) / cur_bs)
                for bi, i in enumerate(range(0, len(ep_pairs), cur_bs)):
                    chunk = ep_pairs[i : i + cur_bs]
                    inp = U4.tokenize_nli_pairs(
                        tok, [x[0] for x in chunk], [x[1] for x in chunk], max_length=cur_mlen, model_type=mt
                    ).to(DEV)
                    y = torch.tensor([x[2] for x in chunk], dtype=torch.long, device=DEV)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                        logits = mdl(**inp).logits.float()
                        loss_raw = F.cross_entropy(logits, y, weight=ce_weights)
                    if not torch.isfinite(loss_raw):
                        raise RuntimeError(f"Non-finite loss di epoch {ep} batch {bi}: {loss_raw.item()}")
                    is_step = ((bi + 1) % cur_acc == 0) or (bi + 1 == n_ep_b)
                    div = cur_acc if (bi + 1) <= (n_ep_b // cur_acc) * cur_acc else max(1, n_ep_b % cur_acc)
                    (loss_raw / div).backward()
                    losses.append(float(loss_raw.item()))
                    if is_step:
                        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                        opt.step()
                        sched.step()
                        opt.zero_grad(set_to_none=True)

                _, ao, apo, lg_o, y_o = eval_split(mdl, tok, val_orig, bs=32, max_length=cur_mlen)
                _, asw, apsw, lg_s, y_s = eval_split(mdl, tok, val_swap, bs=32, max_length=cur_mlen)
                agab = 0.5 * (ao + asw)
                saved = agab > best_auc
                if saved:
                    best_auc = agab
                    ep_best = ep
                    best_stats = {"val_auc_orig": round(ao, 4), "val_auc_swap": round(asw, 4), "val_auc_gab": round(agab, 4), "lg_val": torch.cat([lg_o, lg_s], dim=0), "y_val": torch.cat([y_o, y_s], dim=0)}
                    mdl.save_pretrained(out_dir)
                    tok.save_pretrained(out_dir)
                row = dict(
                    epoch=ep,
                    backbone=actual_id,
                    loss_train=round(float(np.mean(losses)), 4),
                    val_auc_orig=round(ao, 4),
                    val_auc_swap=round(asw, 4),
                    val_auc_gab=round(agab, 4),
                    val_ap_orig=round(apo, 4),
                    detik=round(time.time() - t0, 1),
                    saved=saved,
                )
                hist.append(row)
                print(" ", row, flush=True)

            pd.DataFrame(hist).to_csv(OUT_DIR / log_name, index=False, encoding="utf-8-sig")
            t_opt, nll_b, nll_a = fit_temperature(best_stats["lg_val"], best_stats["y_val"])
            cal = dict(
                name=name,
                backbone=actual_id,
                max_length=cur_mlen,
                ep_best=ep_best,
                val_auc_orig=best_stats["val_auc_orig"],
                val_auc_swap=best_stats["val_auc_swap"],
                val_auc_gab=best_stats["val_auc_gab"],
                temperature=round(t_opt, 4),
                nll_val_before=round(nll_b, 4),
                nll_val_after=round(nll_a, 4),
            )
            (out_dir / "calibration.json").write_text(json.dumps(cal, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  Kalibrasi {name}: T={t_opt:.3f} (NLL val {nll_b:.4f} -> {nll_a:.4f}), val_auc_gab={best_stats['val_auc_gab']:.4f}", flush=True)

            del mdl
            gc.collect()
            if DEV == "cuda":
                torch.cuda.empty_cache()
            return cal
        except Exception as e:
            print(f"  Peringatan: {actual_id} gagal ({type(e).__name__}: {e}).", flush=True)
            if mdl is not None:
                del mdl
            gc.collect()
            if DEV == "cuda":
                torch.cuda.empty_cache()
            if ci + 1 >= len(candidates):
                raise
            print(f"  Fallback ke {candidates[ci + 1][0]}...", flush=True)


def score_dataset_df(df_sub: pd.DataFrame, lines_map: dict, mdl, tok, max_length: int, temp: float, use_window: bool, enc) -> tuple[np.ndarray, np.ndarray]:
    if not len(df_sub):
        return np.array([]), np.array([])
    p_full = np.zeros(len(df_sub))
    p_cl = np.zeros(len(df_sub))
    df_reset = df_sub.reset_index(drop=True)
    for ch, grp in df_reset.groupby("chapter"):
        idxs = grp.index.tolist()
        sents = grp["kalimat"].tolist()
        lines_ch, E_ch = lines_map[ch]
        if use_window:
            prems = [U4.make_premise_window(s, lines_ch, E_ch, enc, seed_k=5, radius=1, max_lines=12) for s in sents]
        else:
            prems = [U4.make_premise_top8(s, lines_ch, E_ch, enc, top_k=8) for s in sents]
        cal_f, _ = U4.batch_nli_probs(prems, sents, tok, mdl, DEV, bs=32, max_length=max_length, temperature=temp)
        for j, idx in enumerate(idxs):
            p_full[idx] = cal_f[j]

        all_cl, spans = [], []
        for s in sents:
            cs = U4.split_clauses(s)
            a = len(all_cl)
            all_cl.extend(cs)
            spans.append((a, len(all_cl)))
        if use_window:
            prems_cl = [U4.make_premise_window(cl, lines_ch, E_ch, enc, seed_k=5, radius=1, max_lines=12) for cl in all_cl]
        else:
            prems_cl = [U4.make_premise_top8(cl, lines_ch, E_ch, enc, top_k=8) for cl in all_cl]
        cal_cl, _ = U4.batch_nli_probs(prems_cl, all_cl, tok, mdl, DEV, bs=32, max_length=max_length, temperature=temp)
        for j, idx in enumerate(idxs):
            a, b = spans[j]
            p_cl[idx] = float(min(cal_cl[a:b]))
    return p_full, p_cl


def run_benchmark(df_dialog, tok_seg, enc):
    print("\n=== BENCHMARK ZERO-LEAKAGE MANHWA-NLI v1 vs v2 (CH001-CH016 BUTA SEBELUMNYA) ===", flush=True)
    b1 = pd.read_csv("evaluasi_manusia/uji_latih_terbaik/buta_bc/kalimat_dinilai.csv", encoding="utf-8-sig")
    b2 = pd.read_csv("evaluasi_manusia/uji_latih_terbaik_v2/buta_bc2/kalimat_dinilai.csv", encoding="utf-8-sig")
    b3 = pd.read_csv("evaluasi_manusia/uji_latih_terbaik_v3/buta_bc3/kalimat_dinilai_v3.csv", encoding="utf-8-sig")

    chs = sorted(set(b1["chapter"]) | set(b2["chapter"]) | set(b3["chapter"]))
    lines_v2_map, lines_v4_map = {}, {}
    for ch in chs:
        U_ch = adegan.unit_chapter(df_dialog[df_dialog["chapter"] == ch], tok_seg)
        l2 = [ln for u in U_ch for ln in U4._BE.bersih_gabung_v2_lines(u)]
        l4 = [ln for u in U_ch for ln in U4.bersih_gabung_v4_lines(u)]
        lines_v2_map[ch] = (l2, enc(l2))
        lines_v4_map[ch] = (l4, enc(l4))

    specs = [
        ("v1_roberta", MOD_V1, False, 508, 1.0),
        ("v2_roberta", MOD_ROB, True, 508, U4.load_nli_temperature(MOD_ROB)),
        ("v2_mdeberta", MOD_DEB, True, json.loads((MOD_DEB / "calibration.json").read_text(encoding="utf-8")).get("max_length", 512), U4.load_nli_temperature(MOD_DEB)),
    ]

    datasets = [("buta_bc", b1), ("buta_bc2", b2), ("buta_bc3", b3)]
    score_store = {dname: {} for dname, _ in datasets}

    for mname, mdir, use_win, mlen, temp in specs:
        tok = AutoTokenizer.from_pretrained(mdir)
        mdl = AutoModelForSequenceClassification.from_pretrained(mdir).to(DEV).eval()
        lmap = lines_v4_map if use_win else lines_v2_map
        for dname, ddf in datasets:
            pf, pcl = score_dataset_df(ddf, lmap, mdl, tok, mlen, temp, use_win, enc)
            score_store[dname][mname] = (pf, pcl)
        del mdl
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()

    for dname, _ in datasets:
        pf_r, pcl_r = score_store[dname]["v2_roberta"]
        pf_d, pcl_d = score_store[dname]["v2_mdeberta"]
        score_store[dname]["v2_ensemble"] = (0.5 * (pf_r + pf_d), 0.5 * (pcl_r + pcl_d))

    subsets = [
        ("buta_bc2", "semua 4 metode + cek (N=171)", b2[b2["lolos"]].copy()),
        ("buta_bc2", "t5_bc_beam + cek (N=42)", b2[(b2["sumber"] == "t5_bc_beam") & (b2["lolos"])].copy()),
        ("buta_bc3", "semua 3 varian + saring_v3 (N=114)", b3[b3["lolos_v3"]].copy()),
        ("buta_bc3", "t5_bc_v3_beam0 + saring_v3 (N=35)", b3[(b3["sumber"] == "t5_bc_v3_beam0") & (b3["lolos_v3"])].copy()),
        ("buta_bc", "t5_bc_beam + cek (N=42)", b1[(b1["sumber"] == "t5_bc_beam") & (b1["lolos"])].copy()),
    ]
    base_df_idx = {
        "buta_bc": b1.index,
        "buta_bc2": b2.index,
        "buta_bc3": b3.index,
    }
    full_tables = {"buta_bc": b1, "buta_bc2": b2, "buta_bc3": b3}

    bench_rows = []
    model_names = ["v1_roberta", "v2_roberta", "v2_mdeberta", "v2_ensemble"]
    for dname, sname, sub in subsets:
        pos_mask = full_tables[dname].index.get_indexer(sub.index)
        bs_mask = sub["penilaian"].isin(["Benar", "Salah"]).values
        y_bs = (sub.loc[bs_mask, "penilaian"] == "Benar").astype(int).values
        y_all = (sub["penilaian"] == "Benar").astype(int).values
        for mname in model_names:
            pf_arr, pcl_arr = score_store[dname][mname]
            sc_f = pf_arr[pos_mask]
            sc_cl = pcl_arr[pos_mask]
            sc_blend = 0.55 * sc_f + 0.45 * sc_cl
            auc_bs_f = float(roc_auc_score(y_bs, sc_f[bs_mask]))
            auc_all_f = float(roc_auc_score(y_all, sc_f))
            auc_bs_cl = float(roc_auc_score(y_bs, sc_cl[bs_mask]))
            auc_all_cl = float(roc_auc_score(y_all, sc_cl))
            auc_all_bl = float(roc_auc_score(y_all, sc_blend))
            bench_rows.append(
                dict(
                    dataset=dname,
                    subset=sname,
                    model=mname,
                    n=len(sub),
                    auc_bs_full=round(auc_bs_f, 4),
                    auc_all_full=round(auc_all_f, 4),
                    auc_bs_cl=round(auc_bs_cl, 4),
                    auc_all_cl=round(auc_all_cl, 4),
                    auc_all_blend=round(auc_all_bl, 4),
                )
            )

    bdf = pd.DataFrame(bench_rows)
    bdf.to_csv(OUT_DIR / "eval_nli_v2_benchmark.csv", index=False, encoding="utf-8-sig")
    print(bdf.to_string(index=False), flush=True)

    # Kurva Presisi-Cakupan pada buta_bc3 t5_bc_v3_beam0 + saring_v3 dan buta_bc2 t5_bc_beam + cek
    print("\n=== KURVA PRESISI vs CAKUPAN (skor kalibrasi pf_full) ===", flush=True)
    for dname, cond, desc in [
        ("buta_bc3", (b3["sumber"] == "t5_bc_v3_beam0") & (b3["lolos_v3"]), "buta_bc3: t5_bc_v3_beam0 + saring_v3"),
        ("buta_bc2", (b2["sumber"] == "t5_bc_beam") & (b2["lolos"]), "buta_bc2: t5_bc_beam + cek"),
    ]:
        print(f"-- {desc} --", flush=True)
        sub = full_tables[dname][cond].copy()
        pos_mask = full_tables[dname].index.get_indexer(sub.index)
        for mname in ["v1_roberta", "v2_roberta", "v2_mdeberta", "v2_ensemble"]:
            pf = score_store[dname][mname][0][pos_mask]
            sub_m = sub.assign(pf=pf)
            pts = []
            for tau in (0.50, 0.70, 0.80, 0.85, 0.90, 0.95):
                f = sub_m[sub_m["pf"] >= tau]
                if len(f) == 0:
                    continue
                pts.append(
                    f"t>={tau:.2f}:n={len(f)}({f['skor'].mean():.3f}/B={(f['penilaian']=='Benar').mean():.0%})"
                )
            print(f"  {mname:12s}: " + " | ".join(pts), flush=True)

    # Pemilihan pemenang objektif sesuai rencana
    cal_r = json.loads((MOD_ROB / "calibration.json").read_text(encoding="utf-8"))
    cal_d = json.loads((MOD_DEB / "calibration.json").read_text(encoding="utf-8"))
    val_auc_map = {
        "v2_roberta": float(cal_r["val_auc_gab"]),
        "v2_mdeberta": float(cal_d["val_auc_gab"]),
    }

    sub_key_eval = bdf[
        ((bdf["dataset"] == "buta_bc2") & (bdf["subset"].str.startswith("semua")))
        | ((bdf["dataset"] == "buta_bc2") & (bdf["subset"].str.startswith("t5_bc_beam")))
        | ((bdf["dataset"] == "buta_bc3") & (bdf["subset"].str.startswith("semua")))
        | ((bdf["dataset"] == "buta_bc3") & (bdf["subset"].str.startswith("t5_bc_v3_beam0")))
    ]
    mean_all = sub_key_eval.groupby("model")["auc_all_full"].mean().to_dict()
    best_single_all = max(mean_all["v2_roberta"], mean_all["v2_mdeberta"])

    b2_all_row = bdf[(bdf["dataset"] == "buta_bc2") & (bdf["subset"].str.startswith("semua"))]
    b2_beam_row = bdf[(bdf["dataset"] == "buta_bc2") & (bdf["subset"].str.startswith("t5_bc_beam"))].set_index("model")["auc_all_full"].to_dict()

    if mean_all["v2_ensemble"] >= best_single_all + 0.015:
        winner = "v2_ensemble"
    else:
        single_sc = {
            m: 0.5 * (val_auc_map[m] + b2_beam_row[m])
            for m in ("v2_roberta", "v2_mdeberta")
        }
        winner = max(single_sc, key=single_sc.get)

    v1_ref_b2_bs = float(b2_all_row.loc[b2_all_row["model"] == "v1_roberta", "auc_bs_full"].iloc[0])
    v2_best_b2_bs = float(b2_all_row.loc[b2_all_row["model"].isin(["v2_roberta", "v2_mdeberta"]), "auc_bs_full"].max())

    winner_info = {
        "winner": winner,
        "models": {
            "v2_roberta": {"dir": str(MOD_ROB), **cal_r},
            "v2_mdeberta": {"dir": str(MOD_DEB), **cal_d},
        },
        "mean_auc_all_4subsets": {k: round(float(v), 4) for k, v in mean_all.items()},
        "v1_buta_bc2_auc_bs": v1_ref_b2_bs,
        "v2_best_single_buta_bc2_auc_bs": v2_best_b2_bs,
        "beats_v1_threshold": v2_best_b2_bs >= min(0.793, v1_ref_b2_bs),
    }
    (OUT_DIR / "nli_v2_winner.json").write_text(json.dumps(winner_info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nPEMENANG MANHWA-NLI v2:", json.dumps(winner_info, ensure_ascii=False, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="both", choices=["roberta", "mdeberta", "both", "eval_only"])
    args = ap.parse_args()

    rng = random.Random(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df["teks"] = df["teks"].astype(str).str.replace("\n", " ")
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(U4.KB_MODEL, "tokenizer.json"))
    st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device=DEV)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    if args.backbone != "eval_only":
        print("Membangun pasangan hard-negative NLI v2 (bersih_gabung_v4 + premis jendela)...", flush=True)
        train_units, val_units = precompute_unit_examples(df, tok_seg, enc, rng)
        val_orig = instantiate_pairs(val_units, p_swap=0.0, seed_val=100)
        val_swap = instantiate_pairs(val_units, p_swap=1.0, seed_val=2026)

        if args.backbone in ("roberta", "both"):
            train_one_backbone(
                "v2_roberta", U4.NLI_ROBERTA_MODEL, MOD_ROB, train_units, val_orig, val_swap,
                bs=16, accum=1, lr=2e-5, max_length=508, log_name="log_latih_nli_v2_roberta.csv", fallback_large=False,
            )
        if args.backbone in ("mdeberta", "both"):
            train_one_backbone(
                "v2_mdeberta", U4.NLI_MDEBERTA_MODEL, MOD_DEB, train_units, val_orig, val_swap,
                bs=8, accum=2, lr=1.5e-5, max_length=512, log_name="log_latih_nli_v2_mdeberta.csv", fallback_large=True,
            )

    if (MOD_ROB / "calibration.json").exists() and (MOD_DEB / "calibration.json").exists():
        run_benchmark(df, tok_seg, enc)


if __name__ == "__main__":
    main()
