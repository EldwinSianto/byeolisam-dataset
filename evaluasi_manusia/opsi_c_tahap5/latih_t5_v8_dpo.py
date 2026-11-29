"""latih_t5_v8_dpo.py — Tahap 5 Langkah 3:
Latih T5-v8-Large-DPO (model/t5_v8_large_dpo) di atas T5-v7-Large memakai PEFT LoRA r=32 + disable_adapter()
dengan DPO ternormalisasi panjang per token (beta=2.5 + 0.10*SFT, zero-dropout) berpandu Manhwa-NLI v5,
serta pasangan panjang-setara dan seleksi checkpoint via generasi nyata 6-beam di VAL_CHS.
"""
import gc
import importlib.util
import json
import math
import os
import random
import re
import shutil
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
from peft import LoraConfig, PeftModel, get_peft_model
from sentence_transformers import SentenceTransformer
from transformers import AutoConfig, AutoModelForSeq2SeqLM, PreTrainedTokenizerFast
from transformers.modeling_outputs import BaseModelOutput

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_LM5 = _load_mod("_t5g_lm5", Path(__file__).resolve().parent / "latih_manhwa_nli_v5.py")
_SD5 = _LM5._SD5
_LM4 = _LM5._LM4
_FOC3 = _LM4._FOC3
_SD4 = _SD5._SD4
_SD3 = _SD5._SD3
_M3 = _SD5._M3
_EV4 = _load_mod("_t5g_ev4", ROOT / "evaluasi_manusia/opsi_c_tahap4/evaluasi_tahap4.py")
_EV3 = _EV4._EV3
_LT6 = _SD5._LT6
_BC4 = _LT6._BC4
_IV6 = _SD5._IV6
_P5 = _SD5._P5
_U4 = _SD5._U4

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap5")
BASE_V7L = Path("model/t5_v7_large_s0")
OUT_MODEL = Path("model/t5_v8_large_dpo")
LOG_CSV = OUT_DIR / "log_latih_t5_v8_dpo.csv"
ST_NAME = _SD5.ST_NAME

BETA = 2.5
SFT_WEIGHT = 0.10
P_SWAP = 0.35
MAX_IN = 1000
MAX_OUT = 128
MB = 1
ACCUM = 8
VRAM_CAP_GB = 13.5
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EOS, PAD = 1, 0

_RE_GLUED_SELF = re.compile(r"[가-힣]{2,4}(?:은|는|이|가)자신")


def seq_mean_logprob(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    lp = F.log_softmax(logits.float(), dim=-1)
    mask = labels != -100
    safe = labels.masked_fill(~mask, 0)
    tok_lp = lp.gather(-1, safe.unsqueeze(-1)).squeeze(-1) * mask
    return tok_lp.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)


def is_clean_beam(sents: list[str], pv5, ch_ctx) -> bool:
    if not sents:
        return False
    for s in sents:
        if not pv5.cek_satu_v5(s, ch_ctx)[0]:
            return False
        if _EV3.is_compound_sent(s):
            return False
        if "일행" in s:
            return False
        if _RE_GLUED_SELF.search(s):
            return False
    return True


def score_pairs_locked(
    pairs: list[tuple[str, int, str]],  # (chapter, unit, kalimat)
    cfg5: dict,
    model_or_ens: str,
    units_map: dict[str, list[str]],
    enc,
) -> dict[tuple[str, int, str], float]:
    """Skor batch (chapter, unit, kalimat) dengan model/ensemble terkunci Tahap 5."""
    uniq = list(dict.fromkeys(pairs))
    if not uniq:
        return {}

    ensembles = cfg5["ensembles"]
    if model_or_ens in ensembles:
        members = [(m, float(w)) for m, w in ensembles[model_or_ens]]
    else:
        members = [(model_or_ens, 1.0)]

    v5_dirs = {"v5_mdeb_2m7": Path("model/manhwa_nli_v5_mdeb_2m7"), "v5_bge_m3": Path("model/manhwa_nli_v5_bge_m3")}
    v4_dirs = {
        "v4_mdeb_2m7": Path("model/manhwa_nli_v4_mdeb_2m7"),
        "v4_bge_m3": Path("model/manhwa_nli_v4_bge_m3"),
        "v3_rob_focused": Path("model/manhwa_nli_v3_rob_focused"),
    }

    emb_cache: dict[str, np.ndarray] = {}
    agg_sc = np.zeros(len(uniq), dtype=float)
    w_sum = 0.0

    for m_nm, w in members:
        cal = cfg5["models"][m_nm]
        max_len = int(cal["max_length"])
        max_prem = int(cal["max_prem_toks"])
        temp = max(1e-3, float(cal["temperature"]))
        is_v5 = m_nm in v5_dirs
        if is_v5:
            tok, mdl = _LM5.load_nli_v5_3class_backbone(str(v5_dirs[m_nm]), grad_ckpt=False)
            alpha = float(cal.get("alpha", 0.0))
        else:
            tok, mdl = _LM4.load_nli_v4_backbone(str(v4_dirs[m_nm]), grad_ckpt=False)

        prems, hyps = [], []
        for c, uno, kal in uniq:
            if is_v5:
                pr = _SD5.build_cross_unit_v6_premise(units_map, c, int(uno), kal, enc, tok, max_prem_toks=max_prem, emb_cache=emb_cache)
            else:
                uk = f"{c}::u{int(uno)}"
                ul = units_map[uk]
                if uk not in emb_cache:
                    emb_cache[uk] = enc(ul)
                pr = _SD3.build_v6_premise(ul, kal, enc, tok, max_prem, line_embs=emb_cache[uk])
            prems.append(pr)
            hyps.append(kal)

        if is_v5:
            lg = _LM5.predict_v5_logits_raw(mdl, tok, prems, hyps, bs=16, max_length=max_len, use_bf16=False)
            probs = _LM5.v5_logits_to_score(lg, temp=temp, alpha=alpha)
        else:
            lg = _FOC3.predict_logits_raw(mdl, tok, prems, hyps, bs=16, max_length=max_len, use_bf16=False)
            probs = torch.softmax(lg / temp, dim=-1)[:, 1].numpy().astype(float)

        agg_sc += w * probs
        w_sum += w
        del mdl
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()

    agg_sc /= max(1e-9, w_sum)
    return {k: float(v) for k, v in zip(uniq, agg_sc)}


def _char_bigrams(s: str) -> set[str]:
    t = _U4._norm_cmp(s)
    if len(t) < 2:
        return {t} if t else set()
    return {t[i : i + 2] for i in range(len(t) - 1)}


def _replace_closest_sent(y_sents: list[str], neg_sent: str) -> str:
    if not y_sents or len(y_sents) == 1:
        return neg_sent
    bg_n = _char_bigrams(neg_sent)
    best_i, best_sim = 0, -1.0
    for idx, ys in enumerate(y_sents):
        bg_y = _char_bigrams(ys)
        u = len(bg_n | bg_y)
        sim = len(bg_n & bg_y) / u if u else 0.0
        if sim > best_sim:
            best_sim = sim
            best_i = idx
    out = list(y_sents)
    out[best_i] = neg_sent
    return " ".join(out)


def _len_parity_ok(y_win: str, y_lose: str) -> bool:
    if not y_win or not y_lose or y_win == y_lose:
        return False
    if len(_IV6.SPLIT(y_win)) != len(_IV6.SPLIT(y_lose)):
        return False
    ratio = len(y_lose) / max(1, len(y_win))
    return 0.80 <= ratio <= 1.25


def _synth_lose_fallback(x_raw: str, y_win_sents: list[str], rng: random.Random) -> str | None:
    if not y_win_sents:
        return None
    y_win = " ".join(y_win_sents)
    u_lines = x_raw.splitlines()
    unit_names = _U4.extract_names_in_text(x_raw, _U4.TOKO_NAMA)
    idxs = list(range(len(y_win_sents)))
    rng.shuffle(idxs)
    for pi in idxs:
        sb = y_win_sents[pi]
        for fn in [
            lambda: _SD5.make_converse_dir_neg(sb, u_lines, unit_names, rng),
            lambda: _SD4.make_self_other_neg(sb, unit_names, rng),
            lambda: _SD4.make_unk_to_main_neg(sb, u_lines, unit_names, rng),
            lambda: _BC4._actor_neg(x_raw, sb, unit_names or list(_U4.TOKO_NAMA), rng)[0],
            lambda: _SD4.make_overgen_neg(sb, u_lines, rng),
        ]:
            cand = fn()
            if cand and cand != sb:
                arr = list(y_win_sents)
                arr[pi] = cand
                cand_joined = " ".join(arr)
                if _len_parity_ok(y_win, cand_joined):
                    return cand_joined
    return None


def build_dpo_dataset(cfg5: dict, st, pv5) -> list[dict]:
    dpo_cache = OUT_DIR / "dpo_pairs_v8.json"
    if dpo_cache.exists():
        rows = json.loads(dpo_cache.read_text(encoding="utf-8"))
        print(f"Memuat cache pasangan DPO {dpo_cache} ({len(rows)} pasangan).", flush=True)
        return rows

    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df["teks"] = df["teks"].astype(str).str.replace("\n", " ")

    d5 = json.loads((OUT_DIR / "data_nli_v5.json").read_text(encoding="utf-8"))
    units_map: dict[str, list[str]] = d5["units"]
    sp_meta = d5["splits"]
    forbidden = set(sp_meta["rem15"]) | set(sp_meta["cadangan8"]) | set(sp_meta["val_chs"]) | set(sp_meta["val_uji_10"])
    train_at_set = set(sp_meta["train_at_chs"])

    kand_v7 = json.loads((OUT_DIR / "kandidat_latih_v7.json").read_text(encoding="utf-8"))
    assert not ({x["chapter"] for x in kand_v7} & forbidden)

    win_nm = str(cfg5["winner"])
    tau_floor = float(cfg5["tau_floor"])
    tau_std = float(cfg5["tau_std"])
    tau_high = float(cfg5["tau_high"])

    all_pairs = []
    for rec in kand_v7:
        c, uno = str(rec["chapter"]), int(rec["unit"])
        for s in rec["gold"]:
            all_pairs.append((c, uno, s))
        for bm in rec["beams"]:
            for s in bm:
                all_pairs.append((c, uno, s))
    all_pairs = list(dict.fromkeys(all_pairs))

    kand_sc_cache = OUT_DIR / "kand_v7_scores_v5.json"
    if kand_sc_cache.exists():
        raw_lut = json.loads(kand_sc_cache.read_text(encoding="utf-8"))
        sc_lut = {}
        for k, v in raw_lut.items():
            c_k, u_k, s_k = k.split("||", 2)
            sc_lut[(c_k, int(u_k), s_k)] = float(v)
        missing = [p for p in all_pairs if p not in sc_lut]
        if missing:
            print(f"Menyekor {len(missing)} pasangan tambahan dengan '{win_nm}'...", flush=True)
            sc_lut.update(score_pairs_locked(missing, cfg5, win_nm, units_map, enc))
            kand_sc_cache.write_text(json.dumps({f"{c}||{u}||{s}": v for (c, u, s), v in sc_lut.items()}, ensure_ascii=False), encoding="utf-8")
        print(f"Memuat cache skor NLI v5 {kand_sc_cache} ({len(sc_lut)} entri).", flush=True)
    else:
        print(f"Menyekor kandidat DPO T5-v7-Large memakai verifier terkunci '{win_nm}'...", flush=True)
        sc_lut = score_pairs_locked(all_pairs, cfg5, win_nm, units_map, enc)
        kand_sc_cache.write_text(json.dumps({f"{c}||{u}||{s}": v for (c, u, s), v in sc_lut.items()}, ensure_ascii=False), encoding="utf-8")

    ch_ctx_cache = {}
    rng = random.Random(20261202)
    out_rows = []
    src_counts: dict[str, int] = {}

    for rec in kand_v7:
        c, uno = str(rec["chapter"]), int(rec["unit"])
        assert c not in forbidden
        if c not in ch_ctx_cache:
            ch_ctx_cache[c] = pv5.prepare_chapter(df[df["chapter"] == c])
        ctx = ch_ctx_cache[c]
        gold = [str(s).strip() for s in rec["gold"] if str(s).strip()]

        beam_infos = []
        seen_txt = set()
        for bi, bm in enumerate(rec["beams"]):
            bm_cl = [str(s).strip() for s in bm if str(s).strip()]
            if not bm_cl:
                continue
            txt = " ".join(bm_cl)
            if txt in seen_txt:
                continue
            seen_txt.add(txt)
            scs = [sc_lut[(c, uno, s)] for s in bm_cl]
            min_sc = min(scs)
            b_sc = 0.70 * min_sc + 0.30 * float(np.mean(scs))
            clean = is_clean_beam(bm_cl, pv5, ctx)
            beam_infos.append(
                {
                    "bi": bi,
                    "sents": bm_cl,
                    "txt": txt,
                    "min_sc": float(min_sc),
                    "b_sc": float(b_sc),
                    "clean": clean,
                    "n": len(_IV6.SPLIT(txt)),
                }
            )

        # Cari kandidat beam menang on-policy (bersih, min_sc >= tau_std, b_sc >= tau_high)
        clean_wins = [b for b in beam_infos if b["clean"] and b["min_sc"] >= tau_std and b["b_sc"] >= tau_high]
        if c in train_at_set and gold and clean_wins:
            eg = enc(gold)
            g_subjs = [_M3.parse_sent_sig(g)["subj"] for g in gold]
            kept_wins = []
            for b in clean_wins:
                ew = enc(b["sents"])
                sim_mat = ew @ eg.T
                max_sims = sim_mat.max(axis=1)
                best_g = sim_mat.argmax(axis=1)
                if float(max_sims.mean()) < 0.56:
                    continue
                subj_clash = False
                for si, (ms, gi) in enumerate(zip(max_sims, best_g)):
                    if float(ms) >= 0.55 and g_subjs[int(gi)]:
                        ws = _M3.parse_sent_sig(b["sents"][si])["subj"]
                        if ws and ws != g_subjs[int(gi)]:
                            subj_clash = True
                            break
                if not subj_clash:
                    kept_wins.append(b)
            clean_wins = kept_wins
        clean_wins.sort(key=lambda b: b["b_sc"], reverse=True)

        # Kumpulkan kalimat bermasalah dari seluruh beam unit ini untuk minimal-pair negatif
        bad_sents_map: dict[str, float] = {}
        for bm in rec["beams"]:
            for s in bm:
                s_cl = str(s).strip()
                if not s_cl:
                    continue
                sc_s = sc_lut[(c, uno, s_cl)]
                bad_flag = (sc_s < tau_floor) or (not pv5.cek_satu_v5(s_cl, ctx)[0]) or _EV3.is_compound_sent(s_cl) or ("일행" in s_cl) or bool(_RE_GLUED_SELF.search(s_cl))
                if bad_flag:
                    bad_sents_map[s_cl] = sc_s
        bad_sents = sorted(bad_sents_map.items(), key=lambda kv: kv[1])

        y_win = y_lose = None
        w_sc = l_sc = 0.0
        w_src = l_src = ""

        # Prioritas 1 & 2: on_policy_beam_pair lalu on_policy_minpair
        if clean_wins:
            bm_w = clean_wins[0]
            lose_b = [
                b for b in beam_infos
                if b["n"] == bm_w["n"]
                and _len_parity_ok(bm_w["txt"], b["txt"])
                and ((not b["clean"]) or (b["b_sc"] <= bm_w["b_sc"] - 0.15 and b["b_sc"] < tau_std))
            ]
            if lose_b:
                lose_b.sort(key=lambda b: b["b_sc"])
                y_win, w_sc, w_src = bm_w["txt"], bm_w["b_sc"], "on_policy_beam_pair"
                y_lose, l_sc, l_src = lose_b[0]["txt"], lose_b[0]["b_sc"], "beam_lose"
            else:
                for bs_txt, bs_sc in bad_sents:
                    cand = _replace_closest_sent(bm_w["sents"], bs_txt)
                    if _len_parity_ok(bm_w["txt"], cand):
                        y_win, w_sc, w_src = bm_w["txt"], bm_w["b_sc"], "on_policy_minpair"
                        y_lose, l_sc, l_src = cand, bs_sc, "beam_minpair"
                        break
                if y_win is None:
                    fb = _synth_lose_fallback(rec["x_v6"], bm_w["sents"], rng)
                    if fb:
                        y_win, w_sc, w_src = bm_w["txt"], bm_w["b_sc"], "on_policy_minpair"
                        y_lose, l_sc, l_src = fb, 0.0, "syn_minpair"

        # Prioritas 3: gold_concise_minpair (hanya train_at)
        if y_win is None and (c in train_at_set) and gold:
            n_b0 = len(rec["beams"][0]) if (rec["beams"] and rec["beams"][0]) else 2
            n_target = max(1, min(len(gold), n_b0, 2))
            top_idx = sorted(sorted(range(len(gold)), key=lambda i: sc_lut[(c, uno, gold[i])], reverse=True)[:n_target])
            yw_sents = [gold[i] for i in top_idx]
            yw_cand = " ".join(yw_sents)
            yw_scs = [sc_lut[(c, uno, s)] for s in yw_sents]
            yw_bsc = 0.70 * min(yw_scs) + 0.30 * float(np.mean(yw_scs))
            for bs_txt, bs_sc in bad_sents:
                if bs_sc >= tau_floor:
                    continue
                cand = _replace_closest_sent(yw_sents, bs_txt)
                if _len_parity_ok(yw_cand, cand):
                    y_win, w_sc, w_src = yw_cand, yw_bsc, "gold_concise_minpair"
                    y_lose, l_sc, l_src = cand, bs_sc, "beam_minpair"
                    break
            if y_win is None:
                fb = _synth_lose_fallback(rec["x_v6"], yw_sents, rng)
                if fb:
                    y_win, w_sc, w_src = yw_cand, yw_bsc, "gold_concise_minpair"
                    y_lose, l_sc, l_src = fb, 0.0, "syn_minpair"

        if y_win is None or y_lose is None:
            continue

        tag_pair = f"{w_src}::{l_src}"
        src_counts[tag_pair] = src_counts.get(tag_pair, 0) + 1
        out_rows.append(
            {
                "chapter": c,
                "unit": uno,
                "x_v6": rec["x_v6"],
                "y_win": y_win,
                "y_lose": y_lose,
                "w_sc": round(float(w_sc), 4),
                "l_sc": round(float(l_sc), 4),
                "w_src": w_src,
                "l_src": l_src,
            }
        )

    mean_wc = sum(len(r["y_win"]) for r in out_rows) / max(1, len(out_rows))
    mean_lc = sum(len(r["y_lose"]) for r in out_rows) / max(1, len(out_rows))
    mean_ws = sum(len(_IV6.SPLIT(r["y_win"])) for r in out_rows) / max(1, len(out_rows))
    mean_ls = sum(len(_IV6.SPLIT(r["y_lose"])) for r in out_rows) / max(1, len(out_rows))
    len_ratio = sum(len(r["y_win"]) for r in out_rows) / max(1, sum(len(r["y_lose"]) for r in out_rows))
    print(f"Ringkasan DPO v8: total={len(out_rows)} | mean_char W={mean_wc:.1f} L={mean_lc:.1f} (ratio={len_ratio:.4f}) | mean_sent W={mean_ws:.2f} L={mean_ls:.2f}", flush=True)
    print(f"Distribusi w_src::l_src: {src_counts}", flush=True)

    assert len(out_rows) >= 650, len(out_rows)
    assert all(len(_IV6.SPLIT(r["y_win"])) == len(_IV6.SPLIT(r["y_lose"])) for r in out_rows), "Jumlah kalimat DPO tidak sama!"
    assert 0.93 <= len_ratio <= 1.07, f"Rasio panjang di luar [0.93, 1.07]: {len_ratio:.4f}"

    dpo_cache.write_text(json.dumps(out_rows, ensure_ascii=False), encoding="utf-8")
    return out_rows


@torch.no_grad()
def eval_val_chs_generation(
    mdl,
    tok,
    val_chs_units: list[dict],
    cfg5: dict,
    win_nm: str,
    units_map: dict[str, list[str]],
    enc,
    pv5,
    ch_ctx_val: dict,
    use_base_ref: bool = False,
) -> dict:
    """Evaluasi generasi nyata 6-beam pada VAL_CHS (63 unit) dengan rerank verifier v5."""
    mdl.eval()
    all_bms: list[list[list[str]]] = []
    uniq_scores = []

    def _gen_pass():
        b_out = []
        pad_id = int(tok.pad_token_id or 0)
        bs = 8
        for st in range(0, len(val_chs_units), bs):
            chunk = val_chs_units[st : st + bs]
            seqs = [[i for i in tok(u["x_v6"])["input_ids"] if i != EOS][:999] + [EOS] for u in chunk]
            ml = max(len(x) for x in seqs)
            ids_t = torch.full((len(chunk), ml), pad_id, dtype=torch.long, device=DEV)
            mask_t = torch.zeros((len(chunk), ml), dtype=torch.long, device=DEV)
            for i, seq in enumerate(seqs):
                ids_t[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=DEV)
                mask_t[i, : len(seq)] = 1
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                g = mdl.generate(
                    input_ids=ids_t,
                    attention_mask=mask_t,
                    num_beams=6,
                    num_return_sequences=6,
                    max_length=128,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
            for bi, u in enumerate(chunk):
                bms = []
                for dec in g[bi * 6 : (bi + 1) * 6]:
                    r = tok.decode(dec, skip_special_tokens=False).replace("<pad>", "").replace("</s>", "").strip()
                    sents = [_P5.bersihkan_kalimat_keluaran(s) for s in _P5.SPLIT(r) if _P5.bersihkan_kalimat_keluaran(s)]
                    bms.append(sents)
                    for s in sents:
                        uniq_scores.append((u["chapter"], u["unit"], s))
                b_out.append(bms)
        return b_out

    if use_base_ref and hasattr(mdl, "disable_adapter"):
        with mdl.disable_adapter():
            all_bms = _gen_pass()
    else:
        all_bms = _gen_pass()

    # Bebaskan sebentar KV/vram agar skoring NLI nyaman
    if DEV == "cuda":
        torch.cuda.empty_cache()
    sc_lut = score_pairs_locked(uniq_scores, cfg5, win_nm, units_map, enc)

    tot_s, v5_ok, comp_n, subj_m = 0, 0, 0, 0
    sims_g, rou_g, v5s = [], [], []
    for u, bms in zip(val_chs_units, all_bms):
        c, uno, gold = u["chapter"], u["unit"], u["gold"]
        eg = enc(gold)
        g_subjs = [_M3.parse_sent_sig(g)["subj"] for g in gold]
        best_sc, pick = -1e9, (bms[0] if bms else [])
        for bi, bm in enumerate(bms):
            if not bm or not all(pv5.cek_satu_v5(s, ch_ctx_val[c])[0] for s in bm):
                continue
            sc = min(sc_lut[(c, uno, s)] for s in bm) - 0.005 * bi
            if sc > best_sc:
                best_sc, pick = sc, bm
        for s in pick:
            tot_s += 1
            if pv5.cek_satu_v5(s, ch_ctx_val[c])[0]:
                v5_ok += 1
            if _EV3.is_compound_sent(s):
                comp_n += 1
            es = enc([s])[0]
            ss = eg @ es
            j = int(np.argmax(ss))
            sims_g.append(float(ss[j]))
            rou_g.append(_EV4.char_rouge_l_f1(s, gold[j]))
            if g_subjs[j] and _M3.parse_sent_sig(s)["subj"] == g_subjs[j]:
                subj_m += 1
            v5s.append(sc_lut[(c, uno, s)])

    lo_p = v5_ok / max(1, tot_s)
    cp_p = comp_n / max(1, tot_s)
    sj_p = subj_m / max(1, tot_s)
    sg = float(np.mean(sims_g)) if sims_g else 0.0
    rl = float(np.mean(rou_g)) if rou_g else 0.0
    mv5 = float(np.mean(v5s)) if v5s else 0.0
    gen_sel = 0.35 * mv5 + 0.25 * sg + 0.20 * lo_p + 0.20 * sj_p - 0.30 * cp_p
    return {
        "n_sent": tot_s,
        "lolos_v5_pct": round(lo_p, 4),
        "compound_pct": round(cp_p, 4),
        "exact_subj_match_pct": round(sj_p, 4),
        "sim_gold": round(sg, 4),
        "rouge_l_f1": round(rl, 4),
        "mean_v5_win": round(mv5, 4),
        "gen_sel": round(gen_sel, 4),
    }


def run_dpo_attempt(
    lr: float,
    epochs: int,
    dpo_pairs: list[dict],
    val_chs_units: list[dict],
    cfg5: dict,
    units_map: dict[str, list[str]],
    enc,
    pv5,
    ch_ctx_val: dict,
) -> tuple[bool, list[dict]]:
    print(f"\n=== MELATIH T5-v8-Large-DPO [lr={lr}, epochs={epochs}, beta={BETA}, sft={SFT_WEIGHT}, MB={MB}, ACCUM={ACCUM}] ===", flush=True)
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(BASE_V7L / "tokenizer.json"),
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    cfg_t5 = AutoConfig.from_pretrained(BASE_V7L)
    cfg_t5.dropout_rate = 0.0
    cfg_t5.use_cache = False
    mdl = AutoModelForSeq2SeqLM.from_pretrained(BASE_V7L, config=cfg_t5, dtype=torch.float32).to(DEV)
    try:
        mdl.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        mdl.gradient_checkpointing_enable()

    mdl = get_peft_model(
        mdl,
        LoraConfig(task_type="SEQ_2_SEQ_LM", r=32, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear"),
    )
    if hasattr(mdl, "enable_input_require_grads"):
        mdl.enable_input_require_grads()
    n_tr = sum(p.numel() for p in mdl.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in mdl.parameters())
    print(f"  LoRA r=32 parameter: {n_tr/1e6:.2f}M / {n_all/1e6:.1f}M", flush=True)

    enc_x = lambda txt: [i for i in tok(txt)["input_ids"] if i != EOS][: MAX_IN - 1] + [EOS]
    enc_y = lambda txt: [i for i in tok(txt)["input_ids"] if i != EOS][: MAX_OUT - 1] + [EOS]

    def _batch_pair(rec: dict, apply_swap: bool, rng: random.Random):
        x_t, yw_t, yl_t = rec["x_v6"], rec["y_win"], rec["y_lose"]
        if apply_swap:
            mp = _U4.build_swap_map(x_t, yw_t + " " + yl_t, rng)
            if mp:
                x_t = _U4.apply_swap(x_t, mp)
                yw_t = _U4.apply_swap(yw_t, mp)
                yl_t = _U4.apply_swap(yl_t, mp)
        ix = enc_x(x_t)
        iw = enc_y(yw_t)
        il = enc_y(yl_t)
        x = torch.tensor([ix], dtype=torch.long, device=DEV)
        am = torch.ones_like(x)
        my = max(len(iw), len(il))
        y2 = torch.tensor([iw + [-100] * (my - len(iw)), il + [-100] * (my - len(il))], dtype=torch.long, device=DEV)
        return x, am, y2

    # Smoke test VRAM & disable_adapter()
    longest_rec = max(dpo_pairs, key=lambda r: len(r["x_v6"]) + max(len(r["y_win"]), len(r["y_lose"])))
    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    mdl.train()
    sx, sam, sy2 = _batch_pair(longest_rec, False, random.Random(7))
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
        enc_p = mdl.get_encoder()(input_ids=sx, attention_mask=sam)
        ep2 = BaseModelOutput(last_hidden_state=enc_p.last_hidden_state.repeat(2, 1, 1))
        op = mdl(encoder_outputs=ep2, attention_mask=sam.repeat(2, 1), labels=sy2)
        with mdl.disable_adapter(), torch.no_grad():
            enc_r = mdl.get_encoder()(input_ids=sx, attention_mask=sam)
            er2 = BaseModelOutput(last_hidden_state=enc_r.last_hidden_state.repeat(2, 1, 1))
            oref = mdl(encoder_outputs=er2, attention_mask=sam.repeat(2, 1), labels=sy2)
    lp_p = seq_mean_logprob(op.logits, sy2)
    lp_r = seq_mean_logprob(oref.logits, sy2)
    l_dpo_sm = -F.logsigmoid(BETA * ((lp_p[0] - lp_r[0]) - (lp_p[1] - lp_r[1])))
    assert abs(float(l_dpo_sm.item()) - math.log(2.0)) < 1e-3, l_dpo_sm.item()
    loss_sm = l_dpo_sm + SFT_WEIGHT * F.cross_entropy(
        op.logits[0].float(), sy2[0], ignore_index=-100, label_smoothing=0.0
    )
    assert torch.isfinite(loss_sm), loss_sm
    loss_sm.backward()
    bad_g = sum(1 for p in mdl.parameters() if p.requires_grad and p.grad is not None and not torch.isfinite(p.grad).all())
    assert bad_g == 0, f"Smoke test bad grad: {bad_g}"
    mdl.zero_grad(set_to_none=True)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else 0.0
    print(f"  [Smoke test T5-v8-DPO] loss={loss_sm.item():.4f} peak_vram={peak_gb:.2f} GB", flush=True)
    if peak_gb >= VRAM_CAP_GB:
        raise RuntimeError(f"Smoke VRAM {peak_gb:.2f} GB >= batas {VRAM_CAP_GB} GB")

    win_nm = str(cfg5["winner"])
    ev0 = eval_val_chs_generation(mdl, tok, val_chs_units, cfg5, win_nm, units_map, enc, pv5, ch_ctx_val, use_base_ref=True)
    hist = [{"epoch": 0, "lr": lr, "loss_tot": None, "loss_dpo": None, "loss_sft": None, "reward_acc": None, "detik": 0.0, "saved": False, **ev0}]
    print(f"  Epoch 0 (T5-v7-Large): {hist[-1]}", flush=True)

    pars = [p for p in mdl.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(pars, lr=lr, weight_decay=0.01)
    steps_per_ep = math.ceil(len(dpo_pairs) / ACCUM)
    tot_steps = epochs * steps_per_ep
    warm_steps = max(1, int(0.15 * tot_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warm_steps if s < warm_steps else 0.5 * (1.0 + np.cos(np.pi * (s - warm_steps) / max(1, tot_steps - warm_steps))),
    )

    lora_best_dir = OUT_DIR / "_tmp_t5_v8_lora_best"
    if lora_best_dir.exists():
        shutil.rmtree(lora_best_dir)
    best_sel = ev0["gen_sel"]
    best_ep = 0

    for ep in range(1, epochs + 1):
        t0 = time.time()
        mdl.train()
        order = list(range(len(dpo_pairs)))
        random.Random(2026 + ep).shuffle(order)
        sw_rng = random.Random(5000 + ep)

        ltot, ldpo, lsft, raccs = [], [], [], []
        opt.zero_grad(set_to_none=True)
        for bi, idx in enumerate(order):
            rec = dpo_pairs[idx]
            x, am, y2 = _batch_pair(rec, sw_rng.random() < P_SWAP, sw_rng)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                enc_p = mdl.get_encoder()(input_ids=x, attention_mask=am)
                ep2 = BaseModelOutput(last_hidden_state=enc_p.last_hidden_state.repeat(2, 1, 1))
                op = mdl(encoder_outputs=ep2, attention_mask=am.repeat(2, 1), labels=y2)
                with mdl.disable_adapter(), torch.no_grad():
                    enc_r = mdl.get_encoder()(input_ids=x, attention_mask=am)
                    er2 = BaseModelOutput(last_hidden_state=enc_r.last_hidden_state.repeat(2, 1, 1))
                    oref = mdl(encoder_outputs=er2, attention_mask=am.repeat(2, 1), labels=y2)
            lp_p = seq_mean_logprob(op.logits, y2)
            lp_r = seq_mean_logprob(oref.logits, y2)
            margin = (lp_p[0] - lp_r[0]) - (lp_p[1] - lp_r[1])
            l_dpo = -F.logsigmoid(BETA * margin)
            l_sft = F.cross_entropy(op.logits[0].float(), y2[0], ignore_index=-100, label_smoothing=0.0)
            loss_raw = l_dpo + SFT_WEIGHT * l_sft

            if not torch.isfinite(loss_raw):
                raise RuntimeError(f"Non-finite loss di ep {ep} step {bi}: {loss_raw.item()}")
            is_step = ((bi + 1) % ACCUM == 0) or (bi + 1 == len(order))
            div = ACCUM if (bi + 1) <= (len(order) // ACCUM) * ACCUM else max(1, len(order) % ACCUM)
            (loss_raw / div).backward()

            ltot.append(float(loss_raw.item()))
            ldpo.append(float(l_dpo.item()))
            lsft.append(float(l_sft.item()))
            raccs.append(1.0 if float(margin.item()) > 0.0 else 0.0)

            if is_step:
                bad_g = sum(1 for p in pars if p.grad is not None and not torch.isfinite(p.grad).all())
                if bad_g > 0:
                    raise RuntimeError(f"Non-finite grad di ep {ep} step {bi}")
                torch.nn.utils.clip_grad_norm_(pars, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        ev = eval_val_chs_generation(mdl, tok, val_chs_units, cfg5, win_nm, units_map, enc, pv5, ch_ctx_val, use_base_ref=False)
        saved = (ev["gen_sel"] > best_sel) and (75 <= ev["n_sent"] <= 130)
        if saved:
            best_sel = ev["gen_sel"]
            best_ep = ep
            lora_best_dir.mkdir(parents=True, exist_ok=True)
            mdl.save_pretrained(lora_best_dir)
        row = {
            "epoch": ep,
            "lr": lr,
            "loss_tot": round(float(np.mean(ltot)), 4),
            "loss_dpo": round(float(np.mean(ldpo)), 4),
            "loss_sft": round(float(np.mean(lsft)), 4),
            "reward_acc": round(float(np.mean(raccs)), 4),
            "detik": round(time.time() - t0, 1),
            "saved": saved,
            **ev,
        }
        hist.append(row)
        print(f"  Epoch {ep}: {row}", flush=True)

    del mdl, opt, sched
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()

    if best_ep == 0 or not lora_best_dir.exists():
        return False, hist

    # Merge LoRA terbaik ke model mandiri model/t5_v8_large_dpo
    base_m = AutoModelForSeq2SeqLM.from_pretrained(BASE_V7L, dtype=torch.float32)
    peft_m = PeftModel.from_pretrained(base_m, str(lora_best_dir))
    merged = peft_m.merge_and_unload()
    OUT_MODEL.mkdir(parents=True, exist_ok=True)
    merged.config.dropout_rate = 0.15
    merged.config.use_cache = True
    merged.save_pretrained(OUT_MODEL)
    tok.backend_tokenizer.save(str(OUT_MODEL / "tokenizer.json"))
    shutil.rmtree(lora_best_dir, ignore_errors=True)
    del merged, peft_m, base_m
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()

    (OUT_MODEL / "log_dpo.json").write_text(
        json.dumps({"base": str(BASE_V7L), "lr": lr, "epochs": epochs, "beta": BETA, "sft_weight": SFT_WEIGHT, "best_epoch": best_ep, "best_gen_sel": best_sel, "hist": hist}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"SELESAI T5-v8-Large-DPO -> {OUT_MODEL} (best_epoch={best_ep}, gen_sel={best_sel:.4f} vs ep0={ev0['gen_sel']:.4f})", flush=True)
    return True, hist


def main():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    cfg5_p = OUT_DIR / "config_terkunci_t5.json"
    assert cfg5_p.exists(), f"{cfg5_p} belum ada — jalankan latih_manhwa_nli_v5.py!"
    cfg5 = json.loads(cfg5_p.read_text(encoding="utf-8"))
    assert not cfg5.get("replan_triggered", False), "Re-plan aktif di Langkah 2!"

    st = SentenceTransformer(ST_NAME, device=DEV, local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
    pv5 = _P5.PenyaringV5(tokoh["pembicara"].tolist(), enc)

    dpo_pairs = build_dpo_dataset(cfg5, st, pv5)

    # Siapkan unit VAL_CHS (63 unit) untuk seleksi generasi nyata DPO
    df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df["teks"] = df["teks"].astype(str).str.replace("\n", " ")
    d5 = json.loads((OUT_DIR / "data_nli_v5.json").read_text(encoding="utf-8"))
    units_map: dict[str, list[str]] = d5["units"]
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=str(BASE_V7L / "tokenizer.json"))  # not used for adegan
    from huggingface_hub import hf_hub_download
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_U4.KB_MODEL, "tokenizer.json"))

    R_at = pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")
    val_chs = sorted(d5["splits"]["val_chs"])
    val_chs_units = []
    for c, g in R_at.groupby("chapter", sort=False):
        if c not in set(val_chs):
            continue
        U = adegan.unit_chapter(df[df["chapter"] == c], tok_seg)
        for r in g.itertuples():
            uno = int(r.unit)
            ul = units_map[f"{c}::u{uno}"]
            val_chs_units.append({"chapter": c, "unit": uno, "x_v6": "\n".join(ul), "gold": _IV6.SPLIT(str(r.ringkasan_ko))})
    assert len(val_chs_units) == 63
    ch_ctx_val = {c: pv5.prepare_chapter(df[df["chapter"] == c]) for c in val_chs}

    all_hist = []
    for lr_try in (1.5e-5, 7.5e-6):
        ok, hist = run_dpo_attempt(lr_try, 3, dpo_pairs, val_chs_units, cfg5, units_map, enc, pv5, ch_ctx_val)
        all_hist.extend(hist)
        pd.DataFrame(all_hist).to_csv(LOG_CSV, index=False, encoding="utf-8-sig")
        if ok:
            break
    else:
        print("RE-PLAN TRIGGERED ON VAL_CHS: Semua attempt T5-v8-Large-DPO gagal melampaui T5-v7-Large!", flush=True)
        sys.exit(6)

    del st
    gc.collect()


if __name__ == "__main__":
    main()
