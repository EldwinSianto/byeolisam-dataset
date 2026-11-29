"""latih_t5_v7_large.py — Tahap 4 Langkah 3: Latih generator T5-v7-Large (lcw99/t5-large-korean-text-summary) pada input_v6 + OOF & 4-pola Contrastive Actor-Preference Loss."""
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
from transformers import AutoConfig, AutoModelForSeq2SeqLM, PreTrainedTokenizerFast
from transformers.modeling_outputs import BaseModelOutput
from transformers.optimization import Adafactor

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SD4 = _load_mod("_t4g_sd4", Path(__file__).resolve().parent / "siapkan_data_nli_v4.py")
_LT6 = _SD4._LT6
_BC4 = _LT6._BC4
_IV6 = _SD4._IV6
_U4 = _SD4._U4

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap4")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_MODEL = Path("model/t5_v7_large_s0")
LOG_CSV = OUT_DIR / "log_latih_t5_v7_large_s0.csv"
OOF_CSV = Path("evaluasi_manusia/opsi_c_tahap3/mined_oof_pairs.csv")

BASE_MODEL = "lcw99/t5-large-korean-text-summary"
REM15 = set(_SD4.REM15)
CADANGAN8 = set(_SD4.CADANGAN8)

EPOCHS = 8
PATIENCE = 3
MB = 1
ACCUM = 4
BS = MB * ACCUM
WD = 0.05
DROPOUT = 0.15
LABEL_SMOOTH = 0.1
CON_WEIGHT = 0.65
CON_MARGIN = 0.30
CON_TEMP = 2.0
P_SWAP = 0.8
AUG = 0.05
MAX_IN = 1000
MAX_OUT = 128
VRAM_CAP_GB = 13.5

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EOS, PAD = 1, 0


def _char_bigrams(s: str) -> set[str]:
    t = _U4._norm_cmp(s)
    if len(t) < 2:
        return {t} if t else set()
    return {t[i : i + 2] for i in range(len(t) - 1)}


def _replace_closest_sent(y_sents: list[str], oof_neg_sent: str) -> str:
    """Gantikan kalimat paling mirip dalam y_sents dengan kalimat negatif OOF agar panjang setara."""
    if not y_sents or len(y_sents) == 1:
        return oof_neg_sent
    bg_n = _char_bigrams(oof_neg_sent)
    best_i, best_sim = 0, -1.0
    for idx, ys in enumerate(y_sents):
        bg_y = _char_bigrams(ys)
        u = len(bg_n | bg_y)
        sim = len(bg_n & bg_y) / u if u else 0.0
        if sim > best_sim:
            best_sim = sim
            best_i = idx
    out = list(y_sents)
    out[best_i] = oof_neg_sent
    return " ".join(out)


def _synth_v7_slot2(x_raw: str, y_raw: str, rng: random.Random, exclude: str | None = None) -> tuple[str | None, str]:
    """Negatif sintetis slot 2 mencakup 3 kelas baru (self_other, unk_to_main, overgen) + mood/neg/thought."""
    y_sents = _IV6.SPLIT(y_raw)
    if not y_sents:
        return None, "none"
    u_lines = x_raw.splitlines()
    unit_names = _U4.extract_names_in_text(x_raw, _U4.TOKO_NAMA)
    pick_i = rng.randrange(len(y_sents))
    s_base = y_sents[pick_i]

    cands: list[tuple[str, str]] = []
    for tag, fn in [
        ("syn_self_other", lambda: _SD4.make_self_other_neg(s_base, unit_names, rng)),
        ("syn_unk_to_main", lambda: _SD4.make_unk_to_main_neg(s_base, u_lines, unit_names, rng)),
        ("syn_overgen", lambda: _SD4.make_overgen_neg(s_base, u_lines, rng)),
        ("thought_speech_flip", lambda: _LT6.flip_thought_to_speech(x_raw, s_base, _U4.TOKO_NAMA, rng)),
        ("mood_flip", lambda: _U4.flip_mood(s_base)),
        ("neg", lambda: _U4.flip_negation_v4(s_base)),
    ]:
        c_s = fn()
        if c_s and c_s != s_base:
            arr = list(y_sents)
            arr[pick_i] = c_s
            joined = " ".join(arr)
            if joined != y_raw and joined != exclude:
                cands.append((tag, joined))

    if cands:
        prio = [c for c in cands if c[0] in ("syn_self_other", "syn_unk_to_main", "syn_overgen")]
        pool = prio if (prio and rng.random() < 0.70) else cands
        tg, txt = rng.choice(pool)
        return txt, tg
    return None, "none"


def build_v7_contrastive_pairs(
    u_df,
    ref: str,
    chapter: str,
    unit_no: int,
    oof_negs_map: dict[tuple[str, int], list[tuple[str, str]]],
    p_swap: float,
    aug: float,
    rng: random.Random,
) -> tuple[str, str, list[tuple[str, str]]]:
    if aug and len(u_df) > 8:
        u_df = u_df.drop(u_df.index[rng.sample(range(len(u_df)), max(1, int(aug * len(u_df))))])

    x_raw = _IV6.format_unit_v6(u_df, include_header=True)
    y_raw = str(ref).strip()
    y_sents = _IV6.SPLIT(y_raw)
    mp = _U4.build_swap_map(x_raw, y_raw, rng) if (p_swap > 0 and rng.random() < p_swap) else {}

    # Slot 1 (belum di-swap): prioritaskan OOF T5-v6 nyata bila ada, fallback aktor swap v4
    n1_raw, tg1 = None, "none"
    oof_list = oof_negs_map.get((chapter, unit_no), [])
    if oof_list:
        actor_oof = [x for x in oof_list if x[0] == "oof_actor_mismatch"]
        pool_oof = actor_oof if (actor_oof and rng.random() < 0.60) else oof_list
        tg_o, neg_s = rng.choice(pool_oof)
        cand1 = _replace_closest_sent(y_sents, neg_s)
        if cand1 and cand1 != y_raw:
            n1_raw, tg1 = cand1, tg_o

    # Slot 2 (belum di-swap): 4 pola error Tahap 3/4
    n2_raw, tg2 = _synth_v7_slot2(x_raw, y_raw, rng, exclude=n1_raw)

    # Terapkan swap_map identik ke X, Y_pos, N1, N2
    x_txt = _U4.apply_swap(x_raw, mp) if mp else x_raw
    y_txt = _U4.apply_swap(y_raw, mp) if mp else y_raw
    cand_names = sorted(set(mp.values()) | set(_U4.TOKO_NAMA), key=len, reverse=True) if mp else list(_U4.TOKO_NAMA)

    negs: list[tuple[str, str]] = []
    if n1_raw:
        n1_sw = _U4.apply_swap(n1_raw, mp) if mp else n1_raw
        if n1_sw != y_txt:
            negs.append((tg1, n1_sw))
    if not negs:
        n1_fb, tg1_fb = _BC4._actor_neg(x_txt, y_txt, cand_names, rng)
        if n1_fb and n1_fb != y_txt:
            negs.append((tg1_fb, n1_fb))

    ex1 = negs[0][1] if negs else None
    if n2_raw:
        n2_sw = _U4.apply_swap(n2_raw, mp) if mp else n2_raw
        if n2_sw != y_txt and n2_sw != ex1:
            negs.append((tg2, n2_sw))
    if len(negs) < 2:
        n2_fb, tg2_fb = _BC4._actor_neg(x_txt, y_txt, cand_names, rng, exclude=ex1)
        if n2_fb and n2_fb != y_txt and n2_fb != ex1:
            negs.append((tg2_fb, n2_fb))

    return x_txt, y_txt, negs[:2]


def run_training_attempt(
    mode_name: str,
    use_lora: bool,
    lr: float,
    data: dict,
    oof_negs_map: dict,
    tok,
):
    print(f"\n=== T5-v7-Large ({BASE_MODEL}) mode={mode_name} lr={lr} [MB={MB}, ACCUM={ACCUM}] ===", flush=True)
    enc_x = lambda teks: [i for i in tok(teks)["input_ids"] if i != EOS][: MAX_IN - 1] + [EOS]
    enc_y = lambda teks: [i for i in tok(teks)["input_ids"] if i != EOS][: MAX_OUT - 1] + [EOS]

    def build_examples(pairs, p_swap: float, aug: float, seed_val: int, with_oof: bool):
        rng = random.Random(seed_val)
        omap = oof_negs_map if with_oof else {}
        out = []
        for c, uno, u_df, ref in pairs:
            xt, yt, negs = build_v7_contrastive_pairs(u_df, ref, c, uno, omap, p_swap, aug, rng)
            out.append((xt, yt, negs, enc_x(xt), enc_y(yt), [(tg, enc_y(yn)) for tg, yn in negs]))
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

    mdl = None
    try:
        cfg = AutoConfig.from_pretrained(BASE_MODEL)
        cfg.dropout_rate = DROPOUT
        cfg.use_cache = False
        mdl = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL, config=cfg, dtype=torch.float32).float().to(DEV)
        try:
            mdl.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            mdl.gradient_checkpointing_enable()

        if use_lora:
            from peft import LoraConfig, get_peft_model
            mdl = get_peft_model(
                mdl,
                LoraConfig(task_type="SEQ_2_SEQ_LM", r=32, lora_alpha=64, lora_dropout=0.05, target_modules="all-linear"),
            )
            n_tr = sum(p.numel() for p in mdl.parameters() if p.requires_grad)
            n_all = sum(p.numel() for p in mdl.parameters())
            print(f"  LoRA r=32 terlatih: {n_tr/1e6:.2f}M / {n_all/1e6:.1f}M", flush=True)

        # Smoke test VRAM pada 2 unit terpanjang
        smoke_pool = build_examples(sorted(data["latih"], key=lambda it: len(it[2]), reverse=True)[:4], p_swap=1.0, aug=0.0, seed_val=7, with_oof=True)
        if DEV == "cuda":
            torch.cuda.reset_peak_memory_stats()
        mdl.train()
        for sit in smoke_pool[:2]:
            x, am, y, b_t, yn_t, _ = make_batch([sit])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                enc_out = mdl.get_encoder()(input_ids=x, attention_mask=am)
                out_p = mdl(encoder_outputs=enc_out, attention_mask=am, labels=y)
            l_ce = F.cross_entropy(out_p.logits.float().view(-1, out_p.logits.size(-1)), y.view(-1), ignore_index=-100, label_smoothing=LABEL_SMOOTH)
            if b_t is not None:
                sp = _BC4.seq_logprob(out_p.logits, y)[b_t]
                es = BaseModelOutput(last_hidden_state=enc_out.last_hidden_state[b_t])
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                    on = mdl(encoder_outputs=es, attention_mask=am[b_t], labels=yn_t)
                sn = _BC4.seq_logprob(on.logits, yn_t)
                l_con = F.softplus(CON_TEMP * (CON_MARGIN - (sp - sn))).mean()
            else:
                l_con = torch.zeros((), device=DEV)
            loss_s = l_ce + CON_WEIGHT * l_con
            assert torch.isfinite(loss_s), f"Smoke test loss NaN: {loss_s}"
            loss_s.backward()
        bad_g = sum(1 for p in mdl.parameters() if p.grad is not None and not torch.isfinite(p.grad).all())
        assert bad_g == 0, f"Smoke test non-finite grad: {bad_g}"
        mdl.zero_grad(set_to_none=True)
        peak_gb = torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else 0.0
        print(f"  [Smoke test T5-v7-Large] mode={mode_name} loss={loss_s.item():.4f} peak_vram={peak_gb:.2f} GB", flush=True)
        if peak_gb >= VRAM_CAP_GB:
            raise RuntimeError(f"Smoke VRAM {peak_gb:.2f} GB >= batas {VRAM_CAP_GB} GB")

        sample_sw = build_examples(data["latih"][:2], p_swap=1.0, aug=0.0, seed_val=42, with_oof=True)
        print("  Sampel pasangan latih T5-v7-Large:", flush=True)
        for idx, (xt, yt, negs, _, _, _) in enumerate(sample_sw, 1):
            print(f"    [{idx}] Y_pos: {yt}")
            for tg, yn in negs:
                print(f"        neg({tg}): {yn}")

        val_orig = build_examples(data["val"], p_swap=0.0, aug=0.0, seed_val=100, with_oof=False)
        val_swap = build_examples(data["val"], p_swap=1.0, aug=0.0, seed_val=2026, with_oof=False)

        pars = [p for p in mdl.parameters() if p.requires_grad]
        if use_lora:
            opt = torch.optim.AdamW(pars, lr=lr, weight_decay=0.01)
        else:
            opt = Adafactor(pars, lr=lr, scale_parameter=False, relative_step=False, warmup_init=False)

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
                epoch=0, mode=mode_name, loss_latih=None, loss_ce=None, loss_con=None,
                val_loss_orig=round(vl0, 4), val_loss_swap=round(vls0, 4), val_loss_gab=round(0.5 * (vl0 + vls0), 4),
                val_acc_orig=round(va0, 4), val_acc_swap=round(vas0, 4), val_acc_multi=round(0.5 * (vma0 + vmas0), 4),
                margin_orig=round(vm0, 4), margin_swap=round(vms0, 4), detik=0.0,
            )
        ]
        print(log[-1], flush=True)

        OUT_MODEL.mkdir(parents=True, exist_ok=True)
        lora_best_dir = OUT_DIR / "_tmp_t5_v7_lora_best"
        terbaik = None
        ep_best = 0
        for ep in range(1, EPOCHS + 1):
            t0 = time.time()
            mdl.train()
            ep_items = build_examples(data["latih"], p_swap=P_SWAP, aug=AUG, seed_val=ep * 1000, with_oof=True)
            random.Random(100 + ep).shuffle(ep_items)
            tl, tce, tcon = [], [], []

            for b_start in range(0, len(ep_items), BS):
                chunk = ep_items[b_start : b_start + BS]
                n_chunk = len(chunk)
                opt.zero_grad(set_to_none=True)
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
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite loss di ep {ep} b {b_start}: {loss.item()}")
                    loss.backward()
                    sum_l += float(loss.item())
                    sum_ce += w * float(loss_ce.item())
                    sum_con += w * float(loss_con.item())

                bad_g = sum(1 for p in pars if p.grad is not None and not torch.isfinite(p.grad).all())
                if bad_g > 0:
                    raise RuntimeError(f"Non-finite grad di ep {ep} b {b_start}")
                torch.nn.utils.clip_grad_norm_(pars, 1.0)
                opt.step()
                sched.step()
                tl.append(sum_l)
                tce.append(sum_ce)
                tcon.append(sum_con)

            vl, va, vm, vma = eval_val(mdl, val_orig)
            vls, vas, vms, vmas = eval_val(mdl, val_swap)
            vg = 0.5 * (vl + vls)
            row = dict(
                epoch=ep, mode=mode_name,
                loss_latih=round(float(np.mean(tl)), 4), loss_ce=round(float(np.mean(tce)), 4), loss_con=round(float(np.mean(tcon)), 4),
                val_loss_orig=round(vl, 4), val_loss_swap=round(vls, 4), val_loss_gab=round(vg, 4),
                val_acc_orig=round(va, 4), val_acc_swap=round(vas, 4), val_acc_multi=round(0.5 * (vma + vmas), 4),
                margin_orig=round(vm, 4), margin_swap=round(vms, 4), detik=round(time.time() - t0, 1),
            )
            if terbaik is None or vg < terbaik:
                terbaik = vg
                ep_best = ep
                if use_lora:
                    lora_best_dir.mkdir(parents=True, exist_ok=True)
                    mdl.save_pretrained(lora_best_dir)
                else:
                    mdl.config.use_cache = True
                    mdl.save_pretrained(OUT_MODEL)
                    mdl.config.use_cache = False
                    tok.backend_tokenizer.save(str(OUT_MODEL / "tokenizer.json"))
                row["disimpan"] = True
            log.append(row)
            print(row, flush=True)
            if ep - ep_best >= PATIENCE:
                print(f"berhenti dini di epoch {ep} (terbaik: epoch {ep_best})", flush=True)
                break

        if use_lora:
            from peft import PeftModel
            del mdl, opt, sched
            gc.collect()
            if DEV == "cuda":
                torch.cuda.empty_cache()
            base_m = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
            peft_m = PeftModel.from_pretrained(base_m, str(lora_best_dir))
            merged = peft_m.merge_and_unload()
            merged.config.use_cache = True
            merged.save_pretrained(OUT_MODEL)
            tok.backend_tokenizer.save(str(OUT_MODEL / "tokenizer.json"))
            del merged, peft_m, base_m
        else:
            del mdl, opt, sched

        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()

        pd.DataFrame(log).to_csv(LOG_CSV, index=False, encoding="utf-8-sig")
        (OUT_MODEL / "log_latih.json").write_text(
            json.dumps({"seed": 0, "mode": mode_name, "base": BASE_MODEL, "val_chs": sorted(_U4.VAL_CHS), "epoch_terbaik": ep_best, "best_val_loss_gab": round(float(terbaik), 4), "log": log}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        print(f"SELESAI T5-v7-Large ({mode_name}) -> {OUT_MODEL}, epoch={ep_best}, best_val_loss_gab={terbaik:.4f}", flush=True)
        return True
    except Exception as e:
        print(f"Peringatan T5-v7-Large mode={mode_name} gagal: {type(e).__name__}: {e}", flush=True)
        if mdl is not None:
            del mdl
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()
        return False


def main():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan")
    R = pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")
    uji = set(pd.read_csv("ringkasan/metrik.csv", encoding="utf-8-sig").query("set == 'uji'")["nama"])
    leaked = set(R["chapter"]) & (_U4.DILARANG | uji | REM15 | CADANGAN8)
    assert not leaked, f"Kebocoran data latih: {sorted(leaked)}"
    assert len(R) == 806, len(R)

    assert OOF_CSV.exists(), f"{OOF_CSV} belum ada!"
    df_oof = pd.read_csv(OOF_CSV, encoding="utf-8-sig").fillna("")
    oof_negs_map: dict[tuple[str, int], list[tuple[str, str]]] = {}
    for _, r in df_oof.iterrows():
        if str(r["split"]) != "train_oof" or float(r["y"]) >= 0.5:
            continue
        assert str(r["chapter"]) not in (REM15 | CADANGAN8 | uji | _U4.DILARANG)
        oof_negs_map.setdefault((str(r["chapter"]), int(r["unit"])), []).append((str(r["kind"]), str(r["kalimat"]).strip()))

    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_U4.KB_MODEL, "tokenizer.json"))
    tok = PreTrainedTokenizerFast(
        tokenizer_file=hf_hub_download(BASE_MODEL, "tokenizer.json"),
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )

    data = {"latih": [], "val": []}
    for c, g in R.groupby("chapter", sort=False):
        U = adegan.unit_chapter(df[df["chapter"] == c], tok_seg)
        for r in g.itertuples():
            uno = int(r.unit)
            u = U[uno - 1]
            assert (u.bubble_id.iloc[0], u.bubble_id.iloc[-1]) == (r.balon_awal, r.balon_akhir), (c, uno)
            data["val" if c in _U4.VAL_CHS else "latih"].append((c, uno, u, str(r.ringkasan_ko)))

    print(f"[T5-v7-Large] latih={len(data['latih'])}, val={len(data['val'])}, oof_neg_units={len(oof_negs_map)}", flush=True)

    ok = run_training_attempt("adafactor_full", False, 8e-5, data, oof_negs_map, tok)
    if not ok:
        ok = run_training_attempt("lora_r32", True, 2e-4, data, oof_negs_map, tok)
    if not ok:
        raise RuntimeError("Semua attempt pelatihan T5-v7-Large gagal!")


if __name__ == "__main__":
    main()
