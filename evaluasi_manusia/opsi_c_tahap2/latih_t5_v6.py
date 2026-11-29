"""latih_t5_v6.py — Latih ulang T5-base Opsi C Tahap 2 pada input_v6 + acuan/adegan_latih_atomik.csv (MB=2, ACCUM=2)."""
import argparse
import gc
import importlib.util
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

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModelForSeq2SeqLM, PreTrainedTokenizerFast
from transformers.modeling_outputs import BaseModelOutput

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_IV6 = _load_mod("_t2_iv6", ROOT / "evaluasi_manusia/opsi_c_data/input_v6.py")
_BC4 = _load_mod("_t2_bc4", ROOT / "evaluasi_manusia/uji_latih_terbaik_v4/latih_bc_v4.py")
_U4 = _IV6._U4

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

REM15 = {
    "ch146", "ch164", "ch169", "ch171", "ch173",
    "ch176", "ch182", "ch184", "ch189", "ch191",
    "ch196", "ch203", "ch207", "ch211", "ch216",
}
CADANGAN8 = {"ch158", "ch165", "ch172", "ch177", "ch181", "ch188", "ch204", "ch208"}

EPOCHS = 12
PATIENCE = 3
MB = 2
ACCUM = 2
BS = MB * ACCUM  # efektif batch = 4 (identik latih_bc_v4)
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

RE_THOUGHT_END = re.compile(r"(?:속으로\s+)?(?:생각한다|고민한다|걱정한다|회상한다)\.$")


def flip_thought_to_speech(x_txt: str, y_txt: str, active_names: list[str], rng) -> str | None:
    """Ubah 1 kalimat pikiran/narasi menjadi seolah diucapkan keluar kepada tokoh lain B."""
    sents = _IV6.SPLIT(y_txt)
    idxs = [i for i, s in enumerate(sents) if RE_THOUGHT_END.search(s)]
    if not idxs:
        return None
    pick_i = rng.choice(idxs)
    s = sents[pick_i]
    m_sub = re.match(r"^([가-힣]{2,4})(?:은|는|이|가)\s", s)
    subj = m_sub.group(1) if m_sub else None

    if re.search(r"(?:에게|한테)\s", s):
        s_new = RE_THOUGHT_END.sub("말한다.", s)
    else:
        unit_names = _U4.extract_names_in_text(x_txt, active_names)
        cands = [n for n in unit_names if n != subj]
        if cands:
            b = rng.choice(cands)
            s_new = RE_THOUGHT_END.sub(f"{b}에게 말한다.", s)
        else:
            s_new = RE_THOUGHT_END.sub("말한다.", s)
    if s_new == s:
        return None
    out = list(sents)
    out[pick_i] = s_new
    cand = " ".join(out)
    return cand if cand != y_txt else None


def buat_negatif_multi_v6(x_txt: str, y_txt: str, active_names: list[str], rng) -> list[tuple[str, str]]:
    """Slot 1 (aktor/arah) + Slot 2 (thought_speech_flip 35% atau mood/neg/alt)."""
    out = []
    n1, tag1 = _BC4._actor_neg(x_txt, y_txt, active_names, rng)
    if n1:
        out.append((tag1, n1))

    n2, tag2 = None, "none"
    if rng.random() < 0.35:
        ts_cand = flip_thought_to_speech(x_txt, y_txt, active_names, rng)
        if ts_cand and ts_cand != y_txt and (not n1 or ts_cand != n1):
            n2, tag2 = ts_cand, "thought_speech_flip"

    if not n2:
        m_cand = _U4.flip_mood(y_txt)
        neg_cand = _U4.flip_negation_v4(y_txt)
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
        n2_alt, tag2_alt = _BC4._actor_neg(x_txt, y_txt, active_names, rng, exclude=n1)
        if n2_alt:
            out.append((tag2_alt, n2_alt))
    return out[:2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    seed = int(args.seed)

    out_model = Path(f"model/t5_opsi_c_v6_s{seed}")
    out_model.mkdir(parents=True, exist_ok=True)
    log_csv = OUT_DIR / f"log_latih_t5_v6_s{seed}.csv"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan")
    R = pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")
    uji = set(pd.read_csv("ringkasan/metrik.csv", encoding="utf-8-sig").query("set == 'uji'")["nama"])
    leaked = set(R["chapter"]) & (_U4.DILARANG | uji | REM15 | CADANGAN8)
    assert not leaked, f"Kebocoran data latih: {sorted(leaked)}"
    assert len(R) == 806, len(R)

    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_U4.KB_MODEL, "tokenizer.json"))
    tok = PreTrainedTokenizerFast(
        tokenizer_file=hf_hub_download(_U4.T5_BASE_MODEL, "tokenizer.json"),
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )

    data = {"latih": [], "val": []}
    for c, g in R.groupby("chapter", sort=False):
        U = adegan.unit_chapter(df[df["chapter"] == c], tok_seg)
        for r in g.itertuples():
            u = U[int(r.unit) - 1]
            assert (u.bubble_id.iloc[0], u.bubble_id.iloc[-1]) == (r.balon_awal, r.balon_akhir), (c, r.unit)
            data["val" if c in _U4.VAL_CHS else "latih"].append((u, str(r.ringkasan_ko)))

    print(f"[Seed {seed} Tahap 2] latih={len(data['latih'])}, val={len(data['val'])}, MB={MB}, ACCUM={ACCUM}, out={out_model}", flush=True)

    enc_x = lambda teks: [i for i in tok(teks)["input_ids"] if i != EOS][: MAX_IN - 1] + [EOS]
    enc_y = lambda teks: [i for i in tok(teks)["input_ids"] if i != EOS][: MAX_OUT - 1] + [EOS]

    def build_examples(pairs, p_swap: float, aug: float, seed_val: int):
        rng = random.Random(seed_val)
        out = []
        for u, ref in pairs:
            if aug and len(u) > 8:
                u = u.drop(u.index[rng.sample(range(len(u)), max(1, int(aug * len(u))))])
            x_txt = _IV6.format_unit_v6(u, include_header=True)
            y_txt = str(ref).strip()
            cand_names = list(_U4.TOKO_NAMA)
            if p_swap > 0 and rng.random() < p_swap:
                mp = _U4.build_swap_map(x_txt, y_txt, rng)
                if mp:
                    x_txt = _U4.apply_swap(x_txt, mp)
                    y_txt = _U4.apply_swap(y_txt, mp)
                    cand_names = sorted(set(mp.values()) | set(_U4.TOKO_NAMA), key=len, reverse=True)
            negs = buat_negatif_multi_v6(x_txt, y_txt, cand_names, rng)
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
            for i in range(0, len(items), MB):
                x, am, y, b_t, yn_t, f_mask = make_batch(items[i : i + MB])
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                    enc_out = mdl.get_encoder()(input_ids=x, attention_mask=am)
                    out_p = mdl(encoder_outputs=enc_out, attention_mask=am, labels=y)
                nll_p = F.cross_entropy(
                    out_p.logits.float().view(-1, out_p.logits.size(-1)),
                    y.view(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                tot_nll += float(nll_p.item())
                tot_tok += int((y != -100).sum().item())
                if b_t is not None:
                    s_pos = _BC4.seq_logprob(out_p.logits, y)[b_t]
                    enc_sub = BaseModelOutput(last_hidden_state=enc_out.last_hidden_state[b_t])
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                        out_n = mdl(encoder_outputs=enc_sub, attention_mask=am[b_t], labels=yn_t)
                    s_neg = _BC4.seq_logprob(out_n.logits, yn_t)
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
    print("\n=== VERIFIKASI INPUT_V6 + ENTITY SWAP + HARD NEGATIVES v6 ===", flush=True)
    for idx, (xt, yt, negs, _, _, _) in enumerate(sample_sw, 1):
        print(f"  [{idx}] X[:220]: {xt[:220].replace(chr(10), ' | ')}")
        print(f"      Y_pos: {yt}")
        for tg, yn in negs:
            print(f"      neg({tg}): {yn}")

    val_orig = build_examples(data["val"], p_swap=0.0, aug=0.0, seed_val=100)
    val_swap = build_examples(data["val"], p_swap=1.0, aug=0.0, seed_val=2026)

    cfg = AutoConfig.from_pretrained(_U4.T5_BASE_MODEL)
    cfg.dropout_rate = DROPOUT
    mdl = AutoModelForSeq2SeqLM.from_pretrained(_U4.T5_BASE_MODEL, config=cfg).to(DEV)

    opt = torch.optim.AdamW(mdl.parameters(), lr=LR, weight_decay=WD)
    steps_per_ep = math.ceil(len(data["latih"]) / BS)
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
    print("\n=== MULAI PELATIHAN TAHAP 2 ===", flush=True)
    print(log[-1], flush=True)

    terbaik = None
    ep_best = 0
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        mdl.train()
        ep_items = build_examples(data["latih"], p_swap=P_SWAP, aug=AUG, seed_val=seed * 50000 + ep * 1000)
        random.Random(seed * 100 + ep).shuffle(ep_items)
        tl, tce, tcon = [], [], []

        for b_start in range(0, len(ep_items), BS):
            chunk = ep_items[b_start : b_start + BS]
            n_chunk = len(chunk)
            opt.zero_grad()
            sum_l, sum_ce, sum_con = 0.0, 0.0, 0.0
            for mb_start in range(0, n_chunk, MB):
                mb_items = chunk[mb_start : mb_start + MB]
                w = len(mb_items) / float(n_chunk)
                x, am, y, b_t, yn_t, _ = make_batch(mb_items)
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
                    s_pos = _BC4.seq_logprob(out_p.logits, y)[b_t]
                    enc_sub = BaseModelOutput(last_hidden_state=enc_out.last_hidden_state[b_t])
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                        out_n = mdl(encoder_outputs=enc_sub, attention_mask=am[b_t], labels=yn_t)
                    s_neg = _BC4.seq_logprob(out_n.logits, yn_t)
                    loss_con = F.softplus(CON_TEMP * (CON_MARGIN - (s_pos - s_neg))).mean()
                else:
                    loss_con = torch.zeros((), device=DEV)
                loss = w * (loss_ce + CON_WEIGHT * loss_con)
                loss.backward()
                sum_l += float(loss.item())
                sum_ce += w * float(loss_ce.item())
                sum_con += w * float(loss_con.item())

            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            sched.step()
            tl.append(sum_l)
            tce.append(sum_ce)
            tcon.append(sum_con)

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
        json.dumps({"seed": seed, "base": _U4.T5_BASE_MODEL, "val_chs": sorted(_U4.VAL_CHS), "epoch_terbaik": ep_best, "log": log}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"selesai latih Tahap 2 seed {seed}! model di {out_model}, epoch terbaik: {ep_best}", flush=True)

    del mdl
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
