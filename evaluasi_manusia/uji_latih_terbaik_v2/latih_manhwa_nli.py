"""latih_manhwa_nli.py — Step 1: Fine-tune Huffon/klue-roberta-base-nli -> model/manhwa_nli_s0/ + eval zero-leakage di buta_bc."""
import csv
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from sklearn.metrics import average_precision_score, roc_auc_score
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerFast

import adegan
from bersih_dan_entitas import (
    DILARANG,
    KB_MODEL,
    NLI_BASE_MODEL,
    SPLIT,
    TOKO_NAMA,
    VAL_CHS,
    apply_swap,
    bersih_gabung_v2_lines,
    build_swap_map,
    extract_names_in_text,
    flip_negation,
    has_batchim,
    make_premise,
    replace_names_with_particles,
    split_clauses,
)

OUT_DIR = Path("evaluasi_manusia/uji_latih_terbaik_v2")
OUT_MODEL = Path("model/manhwa_nli_s0")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_MODEL.mkdir(parents=True, exist_ok=True)

SEED = 0
EPOCHS = 6
BS = 16
LR = 2e-5
WD = 0.01
P_SWAP_TRAIN = 0.6
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def build_hard_negatives(sent_pos: str, unit_lines: list[str], other_sents: list[str], rng) -> list[tuple[str, str]]:
    """Bangkitkan 4 jenis hard negative per kalimat positif: swap, neg, cross, clause_mix."""
    negs = []
    seen_txt = {sent_pos}
    unit_joined = "\n".join(unit_lines)
    unit_names = extract_names_in_text(unit_joined, TOKO_NAMA)
    sent_names = extract_names_in_text(sent_pos, TOKO_NAMA)

    def _add(tag, cand):
        if cand and cand != sent_pos and cand not in seen_txt:
            seen_txt.add(cand)
            negs.append((tag, cand))
            return True
        return False

    # 1. swap: tukar 2 tokoh dalam kalimat, atau ganti pelaku dgn tokoh lain dari unit / 누군가
    cand_swap = None
    if len(sent_names) >= 2:
        same_bat = [(a, b) for i, a in enumerate(sent_names) for b in sent_names[i + 1 :] if has_batchim(a[-1]) == has_batchim(b[-1])]
        a, b = rng.choice(same_bat if same_bat else [(sent_names[0], sent_names[1])])
        cand_swap = replace_names_with_particles(sent_pos, {a: b, b: a})
    elif len(sent_names) == 1:
        a = sent_names[0]
        alt = [n for n in unit_names if n != a]
        if alt:
            same_bat = [b for b in alt if has_batchim(b[-1]) == has_batchim(a[-1])]
            b = rng.choice(same_bat if same_bat else alt)
            cand_swap = replace_names_with_particles(sent_pos, {a: b})
        elif "누군가" in unit_joined:
            cand_swap = replace_names_with_particles(sent_pos, {a: "누군가"})
    elif "누군가" in sent_pos and unit_names:
        b = rng.choice(unit_names)
        cand_swap = replace_names_with_particles(sent_pos, {"누군가": b})
    if not _add("swap", cand_swap) and len(sent_names) >= 1 and len(TOKO_NAMA) >= 2:
        a = sent_names[0]
        alt_global = [n for n in TOKO_NAMA[:15] if n != a and has_batchim(n[-1]) == has_batchim(a[-1])]
        if alt_global:
            _add("swap", replace_names_with_particles(sent_pos, {a: rng.choice(alt_global)}))

    # 2. neg: balik polaritas negasi atau fallback ke substitusi tokoh berbeda kedua
    cand_neg = flip_negation(sent_pos)
    if not _add("neg", cand_neg):
        if sent_names:
            a = rng.choice(sent_names)
            alt = [n for n in (unit_names + TOKO_NAMA[:12]) if n != a]
            if alt:
                _add("neg2", replace_names_with_particles(sent_pos, {a: rng.choice(alt)}))

    # 3. cross: kalimat emas dari unit BERBEDA di chapter yang sama
    if other_sents:
        for _ in range(5):
            cs = rng.choice(other_sents)
            if _add("cross", cs):
                break

    # 4. clause_mix: campur klausa dari kalimat lain atau tukar pasangan tokoh lain
    clauses_cur = re.split(r"(?<=[고며]),\s+|(?<=지만)\s+|(?<=는데)\s+", sent_pos)
    if len(clauses_cur) >= 2 and other_sents:
        for _ in range(5):
            osent = rng.choice(other_sents)
            clauses_oth = re.split(r"(?<=[고며]),\s+|(?<=지만)\s+|(?<=는데)\s+", osent)
            if len(clauses_oth) >= 2:
                mix = f"{clauses_cur[0]}, {clauses_oth[-1]}" if not clauses_cur[0].endswith((",", " ")) else f"{clauses_cur[0]} {clauses_oth[-1]}"
                if _add("clause_mix", mix):
                    break
    if len(negs) < 4 and sent_names:
        a = sent_names[-1]
        alt = [n for n in TOKO_NAMA[:15] if n != a and has_batchim(n[-1]) == has_batchim(a[-1])]
        if alt:
            _add("swap_alt", replace_names_with_particles(sent_pos, {a: rng.choice(alt)}))

    return negs


def precompute_unit_examples(df_dialog, tok_seg, enc, rng):
    R = pd.read_csv("acuan/adegan_latih.csv", encoding="utf-8-sig")
    uji = set(pd.read_csv("ringkasan/metrik.csv", encoding="utf-8-sig").query("set == 'uji'")["nama"])
    assert not (set(R["chapter"]) & (DILARANG | uji)), "Data latih bocor ke set setel/uji!"

    train_units, val_units = [], []
    by_ch_sents = {}
    unit_records = []

    for c, g in R.groupby("chapter"):
        U = adegan.unit_chapter(df_dialog[df_dialog["chapter"] == c], tok_seg)
        ch_unit_sents = {}
        for r in g.itertuples():
            u = U[r.unit - 1]
            assert (u.bubble_id.iloc[0], u.bubble_id.iloc[-1]) == (r.balon_awal, r.balon_akhir), (c, r.unit)
            lines = bersih_gabung_v2_lines(u)
            sents = SPLIT(r.ringkasan_ko)
            ch_unit_sents[int(r.unit)] = sents
            unit_records.append((c, int(r.unit), lines, sents))
        by_ch_sents[c] = ch_unit_sents

    for c, unit_no, lines, sents in unit_records:
        other_sents = [s for uno, ss in by_ch_sents[c].items() if uno != unit_no for s in ss]
        E_lines = enc(lines)
        cand_pairs = []  # (label, kind, sent, top_idx)
        all_sents_to_enc = []
        raw_items = []
        for s_pos in sents:
            raw_items.append((1, "pos", s_pos))
            all_sents_to_enc.append(s_pos)
            for tag, s_neg in build_hard_negatives(s_pos, lines, other_sents, rng):
                raw_items.append((0, tag, s_neg))
                all_sents_to_enc.append(s_neg)
        Es = enc(all_sents_to_enc)
        for (lbl, kind, s_txt), e in zip(raw_items, Es):
            sim = E_lines @ e
            k = min(8, len(lines))
            top_idx = sorted(np.argsort(-sim)[:k].tolist())
            cand_pairs.append((lbl, kind, s_txt, top_idx))
        rec = {"chapter": c, "unit": unit_no, "lines": lines, "pairs": cand_pairs}
        if c in VAL_CHS:
            val_units.append(rec)
        else:
            train_units.append(rec)

    return train_units, val_units


def instantiate_pairs(units, p_swap: float, seed_val: int) -> list[tuple[str, str, int, str]]:
    rng = random.Random(seed_val)
    out = []
    for u in units:
        lines = u["lines"]
        for lbl, kind, sent, top_idx in u["pairs"]:
            prem_lines = [lines[j] for j in top_idx]
            prem = "\n".join(prem_lines)
            hyp = sent
            if p_swap > 0 and (p_swap >= 1.0 or rng.random() < p_swap):
                mp = build_swap_map(prem, hyp, rng)
                if mp:
                    prem = apply_swap(prem, mp)
                    hyp = apply_swap(hyp, mp)
            out.append((prem, hyp, lbl, kind))
    return out


def eval_split(mdl, nli_tok, pairs: list[tuple[str, str, int, str]], bs: int = 32):
    mdl.eval()
    probs, labels = [], []
    tot_loss = 0.0
    with torch.no_grad():
        for i in range(0, len(pairs), bs):
            chunk = pairs[i : i + bs]
            inp = nli_tok(
                [x[0] for x in chunk],
                [x[1] for x in chunk],
                padding=True,
                truncation=True,
                max_length=508,
                return_token_type_ids=False,
                return_tensors="pt",
            ).to(DEV)
            y = torch.tensor([x[2] for x in chunk], dtype=torch.long, device=DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = mdl(**inp).logits
                loss = F.cross_entropy(logits.float(), y, reduction="sum")
            tot_loss += float(loss.item())
            p1 = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
            probs.extend(p1.tolist())
            labels.extend([x[2] for x in chunk])
    auc = float(roc_auc_score(labels, probs))
    ap = float(average_precision_score(labels, probs))
    return tot_loss / max(1, len(pairs)), auc, ap, np.array(probs), np.array(labels)


def score_sentences_against_ch(mdl, nli_tok, sents: list[str], ch_lines: list[str], E_ch, enc, top_k: int = 8):
    if not sents:
        return np.array([]), np.array([])
    prems_full = [make_premise(s, ch_lines, E_ch, enc, top_k=top_k) for s in sents]
    p_full = []
    mdl.eval()
    with torch.no_grad():
        for i in range(0, len(sents), 32):
            inp = nli_tok(
                prems_full[i : i + 32],
                sents[i : i + 32],
                padding=True,
                truncation=True,
                max_length=508,
                return_token_type_ids=False,
                return_tensors="pt",
            ).to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = mdl(**inp).logits
            p_full.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy().tolist())

    # Clause-level min score
    all_cl, cl_spans = [], []
    for s in sents:
        cs = split_clauses(s)
        st_idx = len(all_cl)
        all_cl.extend(cs)
        cl_spans.append((st_idx, len(all_cl)))
    prems_cl = [make_premise(cl, ch_lines, E_ch, enc, top_k=top_k) for cl in all_cl]
    p_cl = []
    with torch.no_grad():
        for i in range(0, len(all_cl), 32):
            inp = nli_tok(
                prems_cl[i : i + 32],
                all_cl[i : i + 32],
                padding=True,
                truncation=True,
                max_length=508,
                return_token_type_ids=False,
                return_tensors="pt",
            ).to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = mdl(**inp).logits
            p_cl.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy().tolist())
    p_cl_min = [float(min(p_cl[a:b])) for a, b in cl_spans]
    return np.array(p_full), np.array(p_cl_min)


def main():
    rng = random.Random(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df["teks"] = df["teks"].astype(str).str.replace("\n", " ")
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(KB_MODEL, "tokenizer.json"))
    st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device=DEV)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    print("Membangun pasangan hard-negative NLI dari adegan_latih.csv (bersih_gabung v2)...", flush=True)
    train_units, val_units = precompute_unit_examples(df, tok_seg, enc, rng)
    val_orig = instantiate_pairs(val_units, p_swap=0.0, seed_val=100)
    val_swap = instantiate_pairs(val_units, p_swap=1.0, seed_val=2026)
    n_pos_tr = sum(1 for u in train_units for x in u["pairs"] if x[0] == 1)
    n_neg_tr = sum(1 for u in train_units for x in u["pairs"] if x[0] == 0)
    print(f"Train units={len(train_units)} ({n_pos_tr} pos, {n_neg_tr} hard neg), Val units={len(val_units)} ({len(val_orig)} pairs)", flush=True)

    try:
        nli_tok = AutoTokenizer.from_pretrained(NLI_BASE_MODEL, local_files_only=True)
        mdl = AutoModelForSequenceClassification.from_pretrained(
            NLI_BASE_MODEL,
            num_labels=2,
            ignore_mismatched_sizes=True,
            id2label={0: "UNFACTUAL", 1: "FACTUAL"},
            label2id={"UNFACTUAL": 0, "FACTUAL": 1},
            local_files_only=True,
        ).to(DEV)
    except Exception:
        nli_tok = AutoTokenizer.from_pretrained(NLI_BASE_MODEL)
        mdl = AutoModelForSequenceClassification.from_pretrained(
            NLI_BASE_MODEL,
            num_labels=2,
            ignore_mismatched_sizes=True,
            id2label={0: "UNFACTUAL", 1: "FACTUAL"},
            label2id={"UNFACTUAL": 0, "FACTUAL": 1},
        ).to(DEV)

    pos_wt = float(n_neg_tr / max(1, n_pos_tr))
    ce_weights = torch.tensor([1.0, pos_wt], dtype=torch.float32, device=DEV)
    opt = torch.optim.AdamW(mdl.parameters(), lr=LR, weight_decay=WD)
    steps_per_ep = (n_pos_tr + n_neg_tr + BS - 1) // BS
    tot_steps = EPOCHS * steps_per_ep
    warm_steps = max(1, int(0.1 * tot_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warm_steps if s < warm_steps else 0.5 * (1.0 + np.cos(np.pi * (s - warm_steps) / max(1, tot_steps - warm_steps))),
    )

    l0, a0, ap0, _, _ = eval_split(mdl, nli_tok, val_orig)
    ls0, as0, aps0, _, _ = eval_split(mdl, nli_tok, val_swap)
    print(f"Epoch 0 | val_orig auc={a0:.4f} ap={ap0:.4f} | val_swap auc={as0:.4f} ap={aps0:.4f}", flush=True)

    best_auc = -1.0
    ep_best = 0
    hist = []
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        mdl.train()
        ep_pairs = instantiate_pairs(train_units, p_swap=P_SWAP_TRAIN, seed_val=SEED + ep * 999)
        random.Random(SEED + ep).shuffle(ep_pairs)
        losses = []
        for i in range(0, len(ep_pairs), BS):
            chunk = ep_pairs[i : i + BS]
            inp = nli_tok(
                [x[0] for x in chunk],
                [x[1] for x in chunk],
                padding=True,
                truncation=True,
                max_length=508,
                return_token_type_ids=False,
                return_tensors="pt",
            ).to(DEV)
            y = torch.tensor([x[2] for x in chunk], dtype=torch.long, device=DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = mdl(**inp).logits
                loss = F.cross_entropy(logits.float(), y, weight=ce_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(float(loss.item()))

        lo, ao, apo, _, _ = eval_split(mdl, nli_tok, val_orig)
        ls, asw, apsw, _, _ = eval_split(mdl, nli_tok, val_swap)
        agab = 0.5 * (ao + asw)
        saved = agab > best_auc
        if saved:
            best_auc = agab
            ep_best = ep
            mdl.save_pretrained(OUT_MODEL)
            nli_tok.save_pretrained(OUT_MODEL)
        row = dict(
            epoch=ep,
            loss_train=round(float(np.mean(losses)), 4),
            val_auc_orig=round(ao, 4),
            val_auc_swap=round(asw, 4),
            val_auc_gab=round(agab, 4),
            val_ap_orig=round(apo, 4),
            detik=round(time.time() - t0, 1),
            saved=saved,
        )
        hist.append(row)
        print(row, flush=True)

    pd.DataFrame(hist).to_csv(OUT_DIR / "log_latih_manhwa_nli.csv", index=False, encoding="utf-8-sig")

    # Zero-leakage evaluation on already-graded 209 unique sentences of buta_bc/kalimat_dinilai.csv
    print("\n=== EVALUASI ZERO-LEAKAGE MANHWA-NLI PADA buta_bc (CH001..016 TIDAK PERNAH DILIHAT) ===", flush=True)
    best_mdl = AutoModelForSequenceClassification.from_pretrained(OUT_MODEL).to(DEV).eval()
    best_tok = AutoTokenizer.from_pretrained(OUT_MODEL)

    buta_df = pd.read_csv("evaluasi_manusia/uji_latih_terbaik/buta_bc/kalimat_dinilai.csv", encoding="utf-8-sig")
    ch_cache = {}
    for ch in sorted(buta_df["chapter"].unique()):
        U_ch = adegan.unit_chapter(df[df["chapter"] == ch], tok_seg)
        lines_ch = [ln for u in U_ch for ln in bersih_gabung_v2_lines(u)]
        ch_cache[ch] = (lines_ch, enc(lines_ch))

    p_full_all = np.zeros(len(buta_df))
    p_cl_all = np.zeros(len(buta_df))
    for ch, idxs in buta_df.groupby("chapter").groups.items():
        idx_list = list(idxs)
        sents = buta_df.loc[idx_list, "kalimat"].tolist()
        lines_ch, E_ch = ch_cache[ch]
        pf, pcmin = score_sentences_against_ch(best_mdl, best_tok, sents, lines_ch, E_ch, enc, top_k=8)
        p_full_all[idx_list] = pf
        p_cl_all[idx_list] = pcmin

    buta_df["p_fact_full"] = np.round(p_full_all, 4)
    buta_df["p_fact_clause_min"] = np.round(p_cl_all, 4)
    buta_df.to_csv(OUT_DIR / "eval_nli_buta_bc.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

    for subset_nm, sub in [
        ("t5_bc_beam (semua, N=62)", buta_df[buta_df["sumber"] == "t5_bc_beam"]),
        ("Semua T5 (base+bc, N=187)", buta_df[buta_df["sumber"] != "kobart_asli"]),
        ("t5_bc_beam (+cek, N=42)", buta_df[(buta_df["sumber"] == "t5_bc_beam") & (buta_df["lolos"])]),
    ]:
        print(f"\n[{subset_nm}]")
        bs_df = sub[sub["penilaian"].isin(["Benar", "Salah"])].copy()
        y_bs = (bs_df["penilaian"] == "Benar").astype(int)
        y_ben = (sub["penilaian"] == "Benar").astype(int)
        for mnm, score_fn in [
            ("cek_atribusi (biner)", lambda d: d["lolos"].astype(float)),
            ("KLUE-NLI zero-shot (1-pc)", lambda d: 1.0 - d["p_contra"]),
            ("KLUE-NLI zero-shot (pe)", lambda d: d["p_entail"]),
            ("Manhwa-NLI p_fact_full", lambda d: d["p_fact_full"]),
            ("Manhwa-NLI p_fact_cl_min", lambda d: d["p_fact_clause_min"]),
        ]:
            auc_bs = roc_auc_score(y_bs, score_fn(bs_df))
            auc_all = roc_auc_score(y_ben, score_fn(sub))
            print(f"  {mnm:26s}: AUC(Benar vs Salah)={auc_bs:.3f} | AUC(Benar vs lainnya)={auc_all:.3f}")

    # Precision-Coverage curve pada t5_bc_beam (+ cek)
    sub_beam = buta_df[(buta_df["sumber"] == "t5_bc_beam") & (buta_df["lolos"])]
    n_ch = buta_df["chapter"].nunique()
    print(f"\n=== KURVA PRESISI vs CAKUPAN pada t5_bc_beam (+ cek, n_ch={n_ch}) ===")
    for col in ("p_fact_full", "p_fact_clause_min"):
        print(f"-- Skor: {col} --")
        for tau in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85):
            f = sub_beam[sub_beam[col] >= tau]
            if len(f) == 0:
                continue
            print(
                f"  tau>={tau:.2f}: n={len(f):2d} ({len(f)/n_ch:.2f}/ch) | "
                f"skor_fakta={f['skor'].mean():.3f} | benar={float((f['penilaian']=='Benar').mean()):.1%} | "
                f"salah={float(f['penilaian'].isin(['Salah','Tak bermakna']).mean()):.1%} | "
                f"tokoh_tertukar={float((f['jenis']=='Tokoh tertukar').mean()):.1%}"
            )


if __name__ == "__main__":
    main()
