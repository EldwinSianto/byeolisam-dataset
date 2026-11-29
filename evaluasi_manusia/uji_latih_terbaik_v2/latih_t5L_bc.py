"""latih_t5L_bc.py — Step 2: Train T5-large (lcw99/t5-large-korean-text-summary) dengan B+C v2 -> model/t5L_bc_s0/."""
import argparse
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModelForSeq2SeqLM, PreTrainedTokenizerFast
from transformers.modeling_outputs import BaseModelOutput
from transformers.optimization import Adafactor

import adegan
from bersih_dan_entitas import (
    DILARANG,
    KB_MODEL,
    T5_LARGE_MODEL,
    TOKO_NAMA,
    VAL_CHS,
    apply_swap,
    bersih_gabung_v2,
    build_swap_map,
    extract_names_in_text,
    flip_negation,
    has_batchim,
    replace_names_with_particles,
)

OUT_MODEL = Path("model/t5L_bc_s0")
OUT_LOG_DIR = Path("evaluasi_manusia/uji_latih_terbaik_v2")
OUT_MODEL.mkdir(parents=True, exist_ok=True)
OUT_LOG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 0
EPOCHS = 8
PATIENCE = 2
MB = 1
ACCUM = 4
LR = 5e-5
WD = 0.01
DROPOUT = 0.15
LABEL_SMOOTH = 0.1
CON_WEIGHT = 0.5
CON_MARGIN = 0.25
CON_TEMP = 2.0
P_SWAP = 0.8
AUG = 0.05
MAX_IN = 1000
MAX_OUT = 128

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EOS, PAD = 1, 0


def buat_negatif_v2(x_text: str, y_text: str, active_names: list[str], rng) -> tuple[str | None, str]:
    """3 jenis hard negative: polarity/negasi, speaker-swap A<->B, dan wrong-actor / Unknown corruption."""
    y_names = extract_names_in_text(y_text, active_names)
    x_names = extract_names_in_text(x_text, active_names)

    # 1. Negation / polarity flip (25% peluang bila pola negasi tersedia)
    if rng.random() < 0.25:
        neg_flip = flip_negation(y_text)
        if neg_flip and neg_flip != y_text:
            return neg_flip, "neg"

    # 2. Unknown / wrong-actor corruption saat '누군가' muncul atau hanya 1 tokoh bernama
    if "누군가" in x_text and ("누군가" in y_text or len(y_names) == 1):
        if "누군가" in y_text and x_names:
            cand = replace_names_with_particles(y_text, {"누군가": rng.choice(x_names)})
            if cand != y_text:
                return cand, "unk_to_named"
        elif len(y_names) == 1:
            a = y_names[0]
            alt_x = [n for n in x_names if n != a]
            if alt_x and rng.random() < 0.5:
                same_bat = [b for b in alt_x if has_batchim(b[-1]) == has_batchim(a[-1])]
                b = rng.choice(same_bat if same_bat else alt_x)
                cand = replace_names_with_particles(y_text, {a: b})
            else:
                cand = replace_names_with_particles(y_text, {a: "누군가"})
            if cand != y_text:
                return cand, "unk_corrupt"

    # 3. Speaker swap dua arah (A <-> B) bila >= 2 tokoh bernama
    if len(y_names) >= 2:
        same_bat = [(a, b) for i, a in enumerate(y_names) for b in y_names[i + 1 :] if has_batchim(a[-1]) == has_batchim(b[-1])]
        a, b = rng.choice(same_bat) if same_bat else rng.sample(y_names, 2)
        cand = replace_names_with_particles(y_text, {a: b, b: a})
        if cand != y_text:
            return cand, "swap"

    # 4. Ganti satu tokoh dengan tokoh lain di x_text atau balik negasi sebagai fallback
    if len(y_names) == 1:
        a = y_names[0]
        alt_x = [n for n in x_names if n != a]
        if alt_x:
            same_bat = [b for b in alt_x if has_batchim(b[-1]) == has_batchim(a[-1])]
            b = rng.choice(same_bat if same_bat else alt_x)
            cand = replace_names_with_particles(y_text, {a: b})
            if cand != y_text:
                return cand, "wrong_actor"

    neg_flip = flip_negation(y_text)
    if neg_flip and neg_flip != y_text:
        return neg_flip, "neg"
    return None, "none"


def make_batch(items):
    X = [it[3] for it in items]
    Y = [it[4] for it in items]
    n = max(map(len, X))
    x = torch.tensor([s + [PAD] * (n - len(s)) for s in X], device=DEV)
    am = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in X], device=DEV)
    m = max(map(len, Y))
    y = torch.tensor([s + [-100] * (m - len(s)) for s in Y], device=DEV)

    neg_idx = [i for i, it in enumerate(items) if it[5] is not None]
    if neg_idx:
        Yn = [items[i][5] for i in neg_idx]
        mn = max(map(len, Yn))
        yn = torch.tensor([s + [-100] * (mn - len(s)) for s in Yn], device=DEV)
    else:
        yn = None
    return x, am, y, neg_idx, yn


def seq_logprob(logits, labels):
    lp = F.log_softmax(logits.float(), dim=-1)
    mask = labels != -100
    safe = labels.masked_fill(~mask, 0)
    tok_lp = lp.gather(-1, safe.unsqueeze(-1)).squeeze(-1) * mask
    return tok_lp.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)


def eval_val(mdl, items, limit: int = 0):
    mdl.eval()
    sub = items[:limit] if limit else items
    tot_nll, tot_tok = 0.0, 0
    hits, margins = [], []
    with torch.no_grad():
        for i in range(0, len(sub), MB):
            x, am, y, neg_idx, yn = make_batch(sub[i : i + MB])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                enc_out = mdl.get_encoder()(input_ids=x, attention_mask=am)
                out_p = mdl(encoder_outputs=enc_out, attention_mask=am, labels=y)
            nll_p = F.cross_entropy(out_p.logits.float().view(-1, out_p.logits.size(-1)), y.view(-1), ignore_index=-100, reduction="sum")
            tot_nll += float(nll_p.item())
            tot_tok += int((y != -100).sum().item())
            if neg_idx:
                s_pos = seq_logprob(out_p.logits[neg_idx], y[neg_idx])
                enc_sub = BaseModelOutput(last_hidden_state=enc_out.last_hidden_state[neg_idx])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out_n = mdl(encoder_outputs=enc_sub, attention_mask=am[neg_idx], labels=yn)
                s_neg = seq_logprob(out_n.logits, yn)
                diff = (s_pos - s_neg).cpu().numpy()
                hits.extend((diff > 0).tolist())
                margins.extend(diff.tolist())
    return tot_nll / max(1, tot_tok), float(np.mean(hits)) if hits else 0.0, float(np.mean(margins)) if margins else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Uji 2 langkah Adafactor + bf16 + GC + mini val & cek puncak VRAM")
    a = ap.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan")
    R = pd.read_csv("acuan/adegan_latih.csv", encoding="utf-8-sig")
    uji = set(pd.read_csv("ringkasan/metrik.csv", encoding="utf-8-sig").query("set == 'uji'")["nama"])
    assert not (set(R["chapter"]) & (DILARANG | uji)), "data latih bocor ke set setel/uji"

    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(KB_MODEL, "tokenizer.json"))
    try:
        tok = PreTrainedTokenizerFast(
            tokenizer_file=hf_hub_download(T5_LARGE_MODEL, "tokenizer.json", local_files_only=True),
            eos_token="</s>",
            pad_token="<pad>",
            unk_token="<unk>",
        )
    except Exception:
        tok = PreTrainedTokenizerFast(
            tokenizer_file=hf_hub_download(T5_LARGE_MODEL, "tokenizer.json"),
            eos_token="</s>",
            pad_token="<pad>",
            unk_token="<unk>",
        )

    data = {"latih": [], "val": []}
    for c, g in R.groupby("chapter"):
        U = adegan.unit_chapter(df[df["chapter"] == c], tok_seg)
        for r in g.itertuples():
            u = U[r.unit - 1]
            assert (u.bubble_id.iloc[0], u.bubble_id.iloc[-1]) == (r.balon_awal, r.balon_akhir), (c, r.unit)
            data["val" if c in VAL_CHS else "latih"].append((u, r.ringkasan_ko))

    print({"latih": len(data["latih"]), "val": len(data["val"]), "val_chs": len(VAL_CHS)}, flush=True)

    enc_x = lambda teks: [i for i in tok(teks)["input_ids"] if i != EOS][: MAX_IN - 1] + [EOS]
    enc_y = lambda teks: [i for i in tok(teks)["input_ids"] if i != EOS][: MAX_OUT - 1] + [EOS]

    def build_examples(pairs, p_swap, aug, seed_val):
        rng = random.Random(seed_val)
        out = []
        kind_counts = {}
        for u, ref in pairs:
            if aug and len(u) > 8:
                u = u.drop(u.index[rng.sample(range(len(u)), max(1, int(aug * len(u))))])
            x_txt = bersih_gabung_v2(u)
            y_txt = str(ref).strip()
            cand_names = list(TOKO_NAMA)
            if p_swap > 0 and rng.random() < p_swap:
                mp = build_swap_map(x_txt, y_txt, rng)
                if mp:
                    x_txt = apply_swap(x_txt, mp)
                    y_txt = apply_swap(y_txt, mp)
                    cand_names = sorted(set(mp.values()) | set(TOKO_NAMA), key=len, reverse=True)
            y_neg, neg_kind = buat_negatif_v2(x_txt, y_txt, cand_names, rng)
            kind_counts[neg_kind] = kind_counts.get(neg_kind, 0) + 1
            out.append((x_txt, y_txt, y_neg, enc_x(x_txt), enc_y(y_txt), enc_y(y_neg) if y_neg else None))
        return out, kind_counts

    val_orig, kvo = build_examples(data["val"], p_swap=0.0, aug=0.0, seed_val=100)
    val_swap, kvs = build_examples(data["val"], p_swap=1.0, aug=0.0, seed_val=2026)
    print("Distribusi negatif val_orig:", kvo, "| val_swap:", kvs, flush=True)

    try:
        cfg = AutoConfig.from_pretrained(T5_LARGE_MODEL, local_files_only=True)
        cfg.dropout_rate = DROPOUT
        mdl = AutoModelForSeq2SeqLM.from_pretrained(T5_LARGE_MODEL, config=cfg, local_files_only=True).to(DEV)
    except Exception:
        cfg = AutoConfig.from_pretrained(T5_LARGE_MODEL)
        cfg.dropout_rate = DROPOUT
        mdl = AutoModelForSeq2SeqLM.from_pretrained(T5_LARGE_MODEL, config=cfg).to(DEV)

    mdl.gradient_checkpointing_enable()
    mdl.config.use_cache = False

    opt = Adafactor(
        mdl.parameters(),
        lr=LR,
        weight_decay=WD,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
    )
    steps_per_ep = (len(data["latih"]) + ACCUM - 1) // ACCUM
    tot_steps = EPOCHS * steps_per_ep
    warm_steps = max(1, int(0.1 * tot_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warm_steps if s < warm_steps else 0.5 * (1.0 + np.cos(np.pi * (s - warm_steps) / max(1, tot_steps - warm_steps))),
    )

    if a.smoke:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        mdl.train()
        ep_items, ktr = build_examples(data["latih"], p_swap=P_SWAP, aug=AUG, seed_val=SEED + 1000)
        # Pilih sampel panjang supaya puncak VRAM teruji realistis
        ep_items.sort(key=lambda it: len(it[3]), reverse=True)
        smoke_items = ep_items[: ACCUM * 2]
        opt.zero_grad()
        for step_idx in range(2):
            sub = smoke_items[step_idx * ACCUM : (step_idx + 1) * ACCUM]
            sum_l, sum_ce, sum_con = 0.0, 0.0, 0.0
            for item in sub:
                x, am, y, neg_idx, yn = make_batch([item])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    enc_out = mdl.get_encoder()(input_ids=x, attention_mask=am)
                    out_p = mdl(encoder_outputs=enc_out, attention_mask=am, labels=y)
                loss_ce = F.cross_entropy(
                    out_p.logits.float().view(-1, out_p.logits.size(-1)),
                    y.view(-1),
                    ignore_index=-100,
                    label_smoothing=LABEL_SMOOTH,
                )
                if neg_idx:
                    s_pos = seq_logprob(out_p.logits[neg_idx], y[neg_idx])
                    enc_sub = BaseModelOutput(last_hidden_state=enc_out.last_hidden_state[neg_idx])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out_n = mdl(encoder_outputs=enc_sub, attention_mask=am[neg_idx], labels=yn)
                    s_neg = seq_logprob(out_n.logits, yn)
                    loss_con = F.softplus(CON_TEMP * (CON_MARGIN - (s_pos - s_neg))).mean()
                else:
                    loss_con = torch.zeros((), device=DEV)
                loss = (loss_ce + CON_WEIGHT * loss_con) / len(sub)
                assert torch.isfinite(loss), f"Non-finite loss: {loss}"
                loss.backward()
                sum_l += float(loss.item())
                sum_ce += float(loss_ce.item()) / len(sub)
                sum_con += float(loss_con.item()) / len(sub)
            gn = float(torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0).item())
            opt.step()
            sched.step()
            opt.zero_grad()
            print(f"Smoke step {step_idx+1}: loss={sum_l:.4f} (ce={sum_ce:.4f}, con={sum_con:.4f}), grad_norm={gn:.3f}", flush=True)
        vl_m, va_m, vm_m = eval_val(mdl, val_orig, limit=8)
        pk = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        print(f"Smoke mini val (n=8): nll={vl_m:.4f}, acc={va_m:.3f}, margin={vm_m:.4f} | peak_VRAM={pk:.2f} GB", flush=True)
        return

    vl0, va0, vm0 = eval_val(mdl, val_orig)
    vls0, vas0, vms0 = eval_val(mdl, val_swap)
    log = [
        dict(
            epoch=0,
            loss_latih=None,
            loss_ce=None,
            loss_con=None,
            val_loss_orig=round(vl0, 4),
            val_loss_swap=round(vls0, 4),
            val_loss_gab=round(0.5 * (vl0 + vls0), 4),
            val_acc_orig=round(va0, 4),
            val_acc_swap=round(vas0, 4),
            margin_orig=round(vm0, 4),
            margin_swap=round(vms0, 4),
            detik=0.0,
        )
    ]
    print("\n=== MULAI PELATIHAN T5-LARGE B+C v2 ===", flush=True)
    print(log[-1], flush=True)

    terbaik = None
    ep_best = 0
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        mdl.train()
        ep_items, ktr = build_examples(data["latih"], p_swap=P_SWAP, aug=AUG, seed_val=SEED + ep * 1000)
        random.Random(SEED + ep).shuffle(ep_items)
        tl, tce, tcon = [], [], []
        opt.zero_grad()
        for i in range(0, len(ep_items), ACCUM):
            chunk = ep_items[i : i + ACCUM]
            b_l, b_ce, b_con = 0.0, 0.0, 0.0
            for item in chunk:
                x, am, y, neg_idx, yn = make_batch([item])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    enc_out = mdl.get_encoder()(input_ids=x, attention_mask=am)
                    out_p = mdl(encoder_outputs=enc_out, attention_mask=am, labels=y)
                loss_ce = F.cross_entropy(
                    out_p.logits.float().view(-1, out_p.logits.size(-1)),
                    y.view(-1),
                    ignore_index=-100,
                    label_smoothing=LABEL_SMOOTH,
                )
                if neg_idx:
                    s_pos = seq_logprob(out_p.logits[neg_idx], y[neg_idx])
                    enc_sub = BaseModelOutput(last_hidden_state=enc_out.last_hidden_state[neg_idx])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out_n = mdl(encoder_outputs=enc_sub, attention_mask=am[neg_idx], labels=yn)
                    s_neg = seq_logprob(out_n.logits, yn)
                    loss_con = F.softplus(CON_TEMP * (CON_MARGIN - (s_pos - s_neg))).mean()
                else:
                    loss_con = torch.zeros((), device=DEV)
                loss = (loss_ce + CON_WEIGHT * loss_con) / len(chunk)
                loss.backward()
                b_l += float(loss.item())
                b_ce += float(loss_ce.item()) / len(chunk)
                b_con += float(loss_con.item()) / len(chunk)
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            tl.append(b_l)
            tce.append(b_ce)
            tcon.append(b_con)

        vl, va, vm = eval_val(mdl, val_orig)
        vls, vas, vms = eval_val(mdl, val_swap)
        vg = 0.5 * (vl + vls)
        row = dict(
            epoch=ep,
            loss_latih=round(float(np.mean(tl)), 4),
            loss_ce=round(float(np.mean(tce)), 4),
            loss_con=round(float(np.mean(tcon)), 4),
            val_loss_orig=round(vl, 4),
            val_loss_swap=round(vls, 4),
            val_loss_gab=round(vg, 4),
            val_acc_orig=round(va, 4),
            val_acc_swap=round(vas, 4),
            margin_orig=round(vm, 4),
            margin_swap=round(vms, 4),
            detik=round(time.time() - t0, 1),
        )
        if terbaik is None or vg < terbaik:
            terbaik = vg
            ep_best = ep
            mdl.save_pretrained(OUT_MODEL)
            tok.backend_tokenizer.save(str(OUT_MODEL / "tokenizer.json"))
            row["disimpan"] = True
        log.append(row)
        print(row, "neg_kinds:", ktr, flush=True)
        if ep - ep_best >= PATIENCE:
            print(f"berhenti dini di epoch {ep} (terbaik: epoch {ep_best})", flush=True)
            break

    pd.DataFrame(log).to_csv(OUT_LOG_DIR / "log_latih_t5L_bc.csv", index=False, encoding="utf-8-sig")
    json.dump(
        {"base": T5_LARGE_MODEL, "val_chs": sorted(VAL_CHS), "epoch_terbaik": ep_best, "log": log},
        open(OUT_MODEL / "log_latih.json", "w", encoding="utf-8"),
        ensure_ascii=False,
        indent=1,
    )
    print(f"selesai latih T5-large B+C v2! model disimpan di {OUT_MODEL}, epoch terbaik: {ep_best}", flush=True)


if __name__ == "__main__":
    main()
