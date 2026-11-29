"""latih_bc_v4.py — Latih ulang T5-base B+C v4 selaras input bersih_gabung_v4 dengan Multi-Negative Contrastive Margin Loss (K_NEG=2)."""
import argparse
import gc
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

import adegan
import util_v4 as U4

OUT_LOG_DIR = Path("evaluasi_manusia/uji_latih_terbaik_v4")
OUT_LOG_DIR.mkdir(parents=True, exist_ok=True)

EPOCHS = 12
PATIENCE = 3
BS = 4
LR = 5e-5
WD = 0.05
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


def _actor_neg(x_txt: str, y_txt: str, active_names: list[str], rng, exclude: str | None = None) -> tuple[str | None, str]:
    unit_lines = x_txt.splitlines()
    unit_names = U4.extract_names_in_text(x_txt, active_names)
    y_names = U4.extract_names_in_text(y_txt, active_names)

    # Prioritas 1: korup Unknown jika relevan
    if "누군가" in x_txt and ("누군가" in y_txt or len(y_names) == 1):
        voc = U4.make_voc_unknown_neg(y_txt, unit_lines, active_names, rng)
        if voc and voc != y_txt and voc != exclude:
            return voc, "unk_corrupt"

    # Prioritas 2: balik arah A... B에게
    dswap = U4.swap_direction(y_txt, unit_names, active_names, rng)
    if dswap and dswap != y_txt and dswap != exclude:
        return dswap, "dir_swap"

    # Prioritas 3: tukar 2 tokoh dalam y_txt
    if len(y_names) >= 2:
        pairs = [(a, b) for i, a in enumerate(y_names) for b in y_names[i + 1 :]]
        same_bat = [(a, b) for a, b in pairs if U4.has_batchim(a[-1]) == U4.has_batchim(b[-1])]
        cands = same_bat if (same_bat and not exclude) else pairs
        rng.shuffle(cands)
        for a, b in cands:
            cand = U4.replace_names_with_particles(y_txt, {a: b, b: a})
            if cand != y_txt and cand != exclude:
                return cand, "swap"

    # Prioritas 4: ganti tokoh dengan tokoh lain di x_txt
    if y_names:
        a = rng.choice(y_names)
        alt_x = [n for n in unit_names if n != a]
        if alt_x:
            same_bat = [b for b in alt_x if U4.has_batchim(b[-1]) == U4.has_batchim(a[-1])]
            pool = same_bat if (same_bat and not exclude) else alt_x
            rng.shuffle(pool)
            for b in pool:
                cand = U4.replace_names_with_particles(y_txt, {a: b})
                if cand != y_txt and cand != exclude:
                    return cand, "wrong_actor"
    return None, "none"


def buat_negatif_multi_v4(x_txt: str, y_txt: str, active_names: list[str], rng) -> list[tuple[str, str]]:
    """Bangkitkan hingga 2 hard negative berbeda: Slot 1 (aktor/arah) + Slot 2 (mood/negasi/alternatif)."""
    out = []
    n1, tag1 = _actor_neg(x_txt, y_txt, active_names, rng)
    if n1:
        out.append((tag1, n1))

    # Slot 2: prioritas mood_flip atau neg_flip
    n2, tag2 = None, "none"
    m_cand = U4.flip_mood(y_txt)
    neg_cand = U4.flip_negation_v4(y_txt)
    if m_cand and neg_cand:
        pick_m = rng.random() < 0.55
        n2, tag2 = (m_cand, "mood_flip") if pick_m else (neg_cand, "neg")
    elif m_cand:
        n2, tag2 = m_cand, "mood_flip"
    elif neg_cand:
        n2, tag2 = neg_cand, "neg"

    if n2 and n2 != y_txt and (not n1 or n2 != n1):
        out.append((tag2, n2))
    else:
        n2_alt, tag2_alt = _actor_neg(x_txt, y_txt, active_names, rng, exclude=n1)
        if n2_alt:
            out.append((tag2_alt, n2_alt))
    return out[:2]


def seq_logprob(logits, labels):
    lp = F.log_softmax(logits.float(), dim=-1)
    mask = labels != -100
    safe = labels.masked_fill(~mask, 0)
    tok_lp = lp.gather(-1, safe.unsqueeze(-1)).squeeze(-1) * mask
    return tok_lp.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    seed = int(args.seed)

    out_model = Path(f"model/t5_bc_v4_s{seed}")
    out_model.mkdir(parents=True, exist_ok=True)
    log_csv = OUT_LOG_DIR / f"log_latih_bc_v4_s{seed}.csv"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan")
    R = pd.read_csv("acuan/adegan_latih.csv", encoding="utf-8-sig")
    uji = set(pd.read_csv("ringkasan/metrik.csv", encoding="utf-8-sig").query("set == 'uji'")["nama"])
    assert not (set(R["chapter"]) & (U4.DILARANG | uji)), "Data latih bocor ke set setel/uji!"

    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(U4.KB_MODEL, "tokenizer.json"))
    tok = PreTrainedTokenizerFast(
        tokenizer_file=hf_hub_download(U4.T5_BASE_MODEL, "tokenizer.json"),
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
            data["val" if c in U4.VAL_CHS else "latih"].append((u, r.ringkasan_ko))

    print(f"[Seed {seed}] latih={len(data['latih'])}, val={len(data['val'])}, out={out_model}", flush=True)

    enc_x = lambda teks: [i for i in tok(teks)["input_ids"] if i != EOS][: MAX_IN - 1] + [EOS]
    enc_y = lambda teks: [i for i in tok(teks)["input_ids"] if i != EOS][: MAX_OUT - 1] + [EOS]

    def build_examples(pairs, p_swap: float, aug: float, seed_val: int):
        rng = random.Random(seed_val)
        out = []
        for u, ref in pairs:
            if aug and len(u) > 8:
                u = u.drop(u.index[rng.sample(range(len(u)), max(1, int(aug * len(u))))])
            x_txt = U4.bersih_gabung_v4(u)
            y_txt = str(ref).strip()
            cand_names = list(U4.TOKO_NAMA)
            if p_swap > 0 and rng.random() < p_swap:
                mp = U4.build_swap_map(x_txt, y_txt, rng)
                if mp:
                    x_txt = U4.apply_swap(x_txt, mp)
                    y_txt = U4.apply_swap(y_txt, mp)
                    cand_names = sorted(set(mp.values()) | set(U4.TOKO_NAMA), key=len, reverse=True)
            negs = buat_negatif_multi_v4(x_txt, y_txt, cand_names, rng)
            out.append((x_txt, y_txt, negs, enc_x(x_txt), enc_y(y_txt), [(tg, enc_y(yn)) for tg, yn in negs]))
        return out

    def make_batch(items):
        X = [it[3] for it in items]
        Y = [it[4] for it in items]
        n = max(map(len, X))
        x = torch.tensor([s + [PAD] * (n - len(s)) for s in X], device=DEV)
        am = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in X], device=DEV)
        m = max(map(len, Y))
        y = torch.tensor([s + [-100] * (m - len(s)) for s in Y], device=DEV)

        slot_b, slot_yn, is_first = [], [], []
        for bi, it in enumerate(items):
            for si, (_, yn_tok) in enumerate(it[5]):
                slot_b.append(bi)
                slot_yn.append(yn_tok)
                is_first.append(si == 0)
        if slot_yn:
            mn = max(map(len, slot_yn))
            yn_t = torch.tensor([s + [-100] * (mn - len(s)) for s in slot_yn], device=DEV)
            b_t = torch.tensor(slot_b, dtype=torch.long, device=DEV)
            f_mask = torch.tensor(is_first, dtype=torch.bool, device=DEV)
        else:
            yn_t, b_t, f_mask = None, None, None
        return x, am, y, b_t, yn_t, f_mask

    def eval_val(mdl, items):
        mdl.eval()
        tot_nll, tot_tok = 0.0, 0
        hits_s1, margins_s1, hits_all = [], [], []
        with torch.no_grad():
            for i in range(0, len(items), BS):
                x, am, y, b_t, yn_t, f_mask = make_batch(items[i : i + BS])
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                    enc_out = mdl.get_encoder()(input_ids=x, attention_mask=am)
                    out_p = mdl(encoder_outputs=enc_out, attention_mask=am, labels=y)
                nll_p = F.cross_entropy(out_p.logits.float().view(-1, out_p.logits.size(-1)), y.view(-1), ignore_index=-100, reduction="sum")
                tot_nll += float(nll_p.item())
                tot_tok += int((y != -100).sum().item())
                if b_t is not None:
                    s_pos = seq_logprob(out_p.logits, y)[b_t]
                    enc_sub = BaseModelOutput(last_hidden_state=enc_out.last_hidden_state[b_t])
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                        out_n = mdl(encoder_outputs=enc_sub, attention_mask=am[b_t], labels=yn_t)
                    s_neg = seq_logprob(out_n.logits, yn_t)
                    diff = (s_pos - s_neg).cpu().numpy()
                    hits_all.extend((diff > 0).tolist())
                    fm = f_mask.cpu().numpy()
                    if fm.any():
                        hits_s1.extend((diff[fm] > 0).tolist())
                        margins_s1.extend(diff[fm].tolist())
        return (
            tot_nll / max(1, tot_tok),
            float(np.mean(hits_s1)) if hits_s1 else 0.0,
            float(np.mean(margins_s1)) if margins_s1 else 0.0,
            float(np.mean(hits_all)) if hits_all else 0.0,
        )

    sample_sw = build_examples(data["latih"][:3], p_swap=1.0, aug=0.0, seed_val=42 + seed)
    print("\n=== VERIFIKASI CONTOH ENTITY SWAP + 2 HARD NEGATIVES v4 ===", flush=True)
    for idx, (xt, yt, negs, _, _, _) in enumerate(sample_sw, 1):
        print(f"  [{idx}] Y_pos: {yt}")
        for tg, yn in negs:
            print(f"      neg({tg}): {yn}")

    val_orig = build_examples(data["val"], p_swap=0.0, aug=0.0, seed_val=100)
    val_swap = build_examples(data["val"], p_swap=1.0, aug=0.0, seed_val=2026)

    cfg = AutoConfig.from_pretrained(U4.T5_BASE_MODEL)
    cfg.dropout_rate = DROPOUT
    mdl = AutoModelForSeq2SeqLM.from_pretrained(U4.T5_BASE_MODEL, config=cfg).to(DEV)

    opt = torch.optim.AdamW(mdl.parameters(), lr=LR, weight_decay=WD)
    steps_per_ep = (len(data["latih"]) + BS - 1) // BS
    tot_steps = EPOCHS * steps_per_ep
    warm_steps = max(1, int(0.1 * tot_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warm_steps if s < warm_steps else 0.5 * (1.0 + np.cos(np.pi * (s - warm_steps) / max(1, tot_steps - warm_steps))),
    )

    vl0, va0, vm0, vma0 = eval_val(mdl, val_orig)
    vls0, vas0, vms0, vmas0 = eval_val(mdl, val_swap)
    log = [
        dict(
            epoch=0, loss_latih=None, loss_ce=None, loss_con=None,
            val_loss_orig=round(vl0, 4), val_loss_swap=round(vls0, 4), val_loss_gab=round(0.5 * (vl0 + vls0), 4),
            val_acc_orig=round(va0, 4), val_acc_swap=round(vas0, 4),
            val_acc_multi=round(0.5 * (vma0 + vmas0), 4), margin_orig=round(vm0, 4), margin_swap=round(vms0, 4),
            detik=0.0,
        )
    ]
    print("\n=== MULAI PELATIHAN ===", flush=True)
    print(log[-1], flush=True)

    terbaik = None
    ep_best = 0
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        mdl.train()
        ep_items = build_examples(data["latih"], p_swap=P_SWAP, aug=AUG, seed_val=seed * 50000 + ep * 1000)
        random.Random(seed * 100 + ep).shuffle(ep_items)
        tl, tce, tcon = [], [], []
        for i in range(0, len(ep_items), BS):
            x, am, y, b_t, yn_t, _ = make_batch(ep_items[i : i + BS])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                enc_out = mdl.get_encoder()(input_ids=x, attention_mask=am)
                out_p = mdl(encoder_outputs=enc_out, attention_mask=am, labels=y)
            loss_ce = F.cross_entropy(
                out_p.logits.float().view(-1, out_p.logits.size(-1)),
                y.view(-1),
                ignore_index=-100,
                label_smoothing=LABEL_SMOOTH,
            )
            if b_t is not None:
                s_pos = seq_logprob(out_p.logits, y)[b_t]
                enc_sub = BaseModelOutput(last_hidden_state=enc_out.last_hidden_state[b_t])
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                    out_n = mdl(encoder_outputs=enc_sub, attention_mask=am[b_t], labels=yn_t)
                s_neg = seq_logprob(out_n.logits, yn_t)
                loss_con = F.softplus(CON_TEMP * (CON_MARGIN - (s_pos - s_neg))).mean()
            else:
                loss_con = torch.zeros((), device=DEV)
            loss = loss_ce + CON_WEIGHT * loss_con
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            tl.append(float(loss.item()))
            tce.append(float(loss_ce.item()))
            tcon.append(float(loss_con.item()))

        vl, va, vm, vma = eval_val(mdl, val_orig)
        vls, vas, vms, vmas = eval_val(mdl, val_swap)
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
            val_acc_multi=round(0.5 * (vma + vmas), 4),
            margin_orig=round(vm, 4),
            margin_swap=round(vms, 4),
            detik=round(time.time() - t0, 1),
        )
        if terbaik is None or vg < terbaik:
            terbaik = vg
            ep_best = ep
            mdl.save_pretrained(out_model)
            tok.backend_tokenizer.save(str(out_model / "tokenizer.json"))
            row["disimpan"] = True
        log.append(row)
        print(row, flush=True)
        if ep - ep_best >= PATIENCE:
            print(f"berhenti dini di epoch {ep} (terbaik: epoch {ep_best})", flush=True)
            break

    pd.DataFrame(log).to_csv(log_csv, index=False, encoding="utf-8-sig")
    (out_model / "log_latih.json").write_text(
        json.dumps({"seed": seed, "base": U4.T5_BASE_MODEL, "val_chs": sorted(U4.VAL_CHS), "epoch_terbaik": ep_best, "log": log}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"selesai latih seed {seed}! model di {out_model}, epoch terbaik: {ep_best}", flush=True)

    del mdl
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
