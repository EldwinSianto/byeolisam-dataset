"""mine_oof_t5_v6.py — Tahap 3 Langkah 1: 5-fold OOF mining T5-v6 (139 train ch + VAL_CHS) & ekstraksi pasangan OOF presisi tinggi."""
import argparse
import csv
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
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import GroupKFold
from transformers import AutoConfig, AutoModelForSeq2SeqLM, PreTrainedTokenizerFast

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_IV6 = _load_mod("_t3_iv6", ROOT / "evaluasi_manusia/opsi_c_data/input_v6.py")
_P5 = _load_mod("_t3_p5", ROOT / "evaluasi_manusia/uji_opsi_a_15ch/pipeline_v5.py")
_U4 = _IV6._U4

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap3")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MOD_V6 = Path("model/t5_opsi_c_v6_s0")
ST_NAME = "snunlp/KR-SBERT-V40K-klueNLI-augSTS"

REM15 = {
    "ch146", "ch164", "ch169", "ch171", "ch173",
    "ch176", "ch182", "ch184", "ch189", "ch191",
    "ch196", "ch203", "ch207", "ch211", "ch216",
}
CADANGAN8 = {"ch158", "ch165", "ch172", "ch177", "ch181", "ch188", "ch204", "ch208"}

EPOCHS = 6
MB = 2
ACCUM = 2
BS = MB * ACCUM
LR = 5e-5
WD = 0.05
DROPOUT = 0.15
LABEL_SMOOTH = 0.1
P_SWAP = 0.8
AUG = 0.05
MAX_IN = 1000
MAX_OUT = 128

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EOS, PAD = 1, 0

RE_TIME_PFX = re.compile(
    r"^(?:다음\s*날|일요일에|주말에|토요일에|5월에|시험\s*기간에|수학여행에서|중학교\s*때|과거에|밤에|저녁에|아침에|점심에|학교에서|집에서|방과\s*후에|급식\s*시간에|야자\s*시간에|자습\s*시간에|체육\s*시간에|병원에서|공원에서|매점에서|노래방에서|오락실에서|화장실에서|계단에서)[,\s]+"
)
RE_SUBJ_HEAD = re.compile(r"^([가-힣]{2,4}(?:\s+(?:엄마|아빠))?|인물[A-Z]|누군가|선생님|학주|담임|친구들|아이들|부모님|남매|모두)(?:\s+일행)?(?:은|는|이|가|도|과|와|랑)(?![가-힣])")
RE_RECIP = re.compile(r"(?<![가-힣])([가-힣]{2,4}(?:\s+(?:엄마|아빠))?|인물[A-Z]|누군가|선생님|친구들|아이들|부모님)(?:에게|한테)(?![가-힣])")
RE_INNER_THOUGHT = re.compile(r"(?:속으로\s+(?:생각|고민|걱정|회상|안도|다짐|판단|후회|당황)|(?:라고|다고)\s*(?:속으로\s*)?(?:생각|회상|고민|걱정)한다\.)")
RE_SPOKEN_TO_OTHER = re.compile(r"(?:에게|한테)\s+.*(?:말한다|말했다|묻는다|물었다|물어본다|답한다|답했다|소리친다|따진다|부탁한다|제안한다|경고한다|권한다|설명한다|전한다)\.")
RE_NEG_POL = re.compile(r"(?:지\s+말라고|하지\s+않|않는다|않았다|않다고|않고|안\s+한|안\s+했|못\s*한|못\s*했|없다고|없다|싫어한다|거절한다)")

_KNOWN_NAMES_SORTED = sorted(_U4.TOKO_NAMA, key=len, reverse=True)
_RE_ACTOR_STRIP = re.compile(
    r"(?<![가-힣])(?:" + "|".join(re.escape(x) for x in _KNOWN_NAMES_SORTED) + r"|누군가)(?:\s+(?:엄마|아빠))?"
)


def parse_sent_sig(sent: str) -> dict:
    s = str(sent or "").strip()
    s_core = RE_TIME_PFX.sub("", s, count=1).strip()
    m_sub = RE_SUBJ_HEAD.match(s_core)
    subj = m_sub.group(1) if m_sub else ""
    m_rec = RE_RECIP.search(s_core)
    recip = m_rec.group(1) if m_rec else ""
    all_toko = set(_U4.extract_names_in_text(s, _U4.TOKO_NAMA))
    is_thought = bool(RE_INNER_THOUGHT.search(s)) and not bool(RE_SPOKEN_TO_OTHER.search(s))
    is_spoken = bool(RE_SPOKEN_TO_OTHER.search(s)) and not ("속으로" in s)
    return {
        "subj": subj,
        "recip": recip,
        "all_toko": frozenset(all_toko),
        "has_ilhaeng": ("일행" in s),
        "is_thought": is_thought,
        "is_spoken": is_spoken,
        "has_neg": bool(RE_NEG_POL.search(s)),
    }


def delex_sent(sent: str) -> str:
    s = _RE_ACTOR_STRIP.sub("누구", str(sent or "").strip())
    s = s.replace("일행", "")
    return re.sub(r"\s{2,}", " ", s).strip()


def unit_actor_info(u_df: pd.DataFrame) -> tuple[set[str], set[str], set[str]]:
    """Kembalikan (all_present_toko, ucapan_named_sp, internal_named_sp) untuk 1 unit."""
    present = set()
    ucapan_sp, internal_sp = set(), set()
    tmp_anon: dict[str, str] = {}
    raw_blob_parts = []
    for r in u_df.itertuples():
        sp_raw = str(r.pembicara).strip()
        txt_raw = str(r.teks).strip()
        raw_blob_parts.append(sp_raw)
        raw_blob_parts.append(txt_raw)
        nm, is_named = _IV6.nama_kr_v6(sp_raw, tmp_anon)
        if is_named:
            if nm.endswith((" 엄마", " 아빠")):
                base = nm.split()[0]
                present.add(base)
            else:
                present.add(nm)
            if r.tipe == "ucapan":
                ucapan_sp.add(nm)
            elif r.tipe in ("pikiran", "narasi"):
                internal_sp.add(nm)
        present.update(_U4.extract_names_in_text(_IV6.normalisasi_teks_v6(txt_raw), _U4.TOKO_NAMA))
    # Cek alias pendek dalam teks unit agar tidak false-positive absent_actor
    raw_blob = " ".join(raw_blob_parts)
    for al, full in _IV6.ALIAS_TO_FULL.items():
        if _IV6._alias_in_blob(al, raw_blob):
            present.add(full)
    for full in _U4.TOKO_NAMA:
        if len(full) == 3 and full[1:] not in _IV6.AMBIG_SHORT2:
            if _IV6._alias_in_blob(full[1:], raw_blob):
                present.add(full)
    return present, ucapan_sp, internal_sp


def generate_4beam(mdl, tok, x_list: list[str]) -> list[list[list[str]]]:
    mdl.eval()
    out = []
    for x_txt in x_list:
        ids = torch.tensor([[i for i in tok(x_txt)["input_ids"] if i != EOS][:999] + [EOS]], device=DEV)
        with torch.no_grad():
            g = mdl.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                num_beams=4,
                num_return_sequences=4,
                max_length=MAX_OUT,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
        beams = []
        for dec in g:
            raw = tok.decode(dec, skip_special_tokens=False).replace("<pad>", "").replace("</s>", "").strip()
            sents = [_P5.bersihkan_kalimat_keluaran(s) for s in _P5.SPLIT(raw) if _P5.bersihkan_kalimat_keluaran(s)]
            beams.append(sents)
        out.append(beams)
    return out


def train_and_gen_fold(fold_id: int, train_pairs, val_pairs, tok, seed_base: int = 1000) -> list[list[list[str]]]:
    t_fold = time.time()
    random.seed(seed_base + fold_id)
    np.random.seed(seed_base + fold_id)
    torch.manual_seed(seed_base + fold_id)

    enc_x = lambda txt: [i for i in tok(txt)["input_ids"] if i != EOS][: MAX_IN - 1] + [EOS]
    enc_y = lambda txt: [i for i in tok(txt)["input_ids"] if i != EOS][: MAX_OUT - 1] + [EOS]

    def build_items(pairs, p_swap: float, aug: float, seed_val: int):
        rng = random.Random(seed_val)
        res = []
        for u_df, ref in pairs:
            if aug and len(u_df) > 8:
                u_df = u_df.drop(u_df.index[rng.sample(range(len(u_df)), max(1, int(aug * len(u_df))))])
            xt = _IV6.format_unit_v6(u_df, include_header=True)
            yt = str(ref).strip()
            if p_swap > 0 and rng.random() < p_swap:
                mp = _U4.build_swap_map(xt, yt, rng)
                if mp:
                    xt = _U4.apply_swap(xt, mp)
                    yt = _U4.apply_swap(yt, mp)
            res.append((enc_x(xt), enc_y(yt)))
        return res

    def make_batch(items):
        xs = [it[0] for it in items]
        ys = [it[1] for it in items]
        mx = max(map(len, xs))
        my = max(map(len, ys))
        x = torch.tensor([s + [PAD] * (mx - len(s)) for s in xs], device=DEV)
        am = torch.tensor([[1] * len(s) + [0] * (mx - len(s)) for s in xs], device=DEV)
        y = torch.tensor([s + [-100] * (my - len(s)) for s in ys], device=DEV)
        return x, am, y

    def eval_nll(mdl, val_items):
        mdl.eval()
        tot_nll, tot_tok = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(val_items), MB):
                x, am, y = make_batch(val_items[i : i + MB])
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                    lg = mdl(input_ids=x, attention_mask=am, labels=y).logits.float()
                tot_nll += float(F.cross_entropy(lg.view(-1, lg.size(-1)), y.view(-1), ignore_index=-100, reduction="sum").item())
                tot_tok += int((y != -100).sum().item())
        return tot_nll / max(1, tot_tok)

    val_items = build_items(val_pairs, p_swap=0.0, aug=0.0, seed_val=999 + fold_id)
    val_x_raw = [_IV6.format_unit_v6(u_df, include_header=True) for u_df, _ in val_pairs]

    cfg = AutoConfig.from_pretrained(_U4.T5_BASE_MODEL)
    cfg.dropout_rate = DROPOUT
    mdl = AutoModelForSeq2SeqLM.from_pretrained(_U4.T5_BASE_MODEL, config=cfg).to(DEV)

    opt = torch.optim.AdamW(mdl.parameters(), lr=LR, weight_decay=WD)
    steps_per_ep = math.ceil(len(train_pairs) / BS)
    tot_steps = EPOCHS * steps_per_ep
    warm_steps = max(1, int(0.1 * tot_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warm_steps if s < warm_steps else 0.5 * (1.0 + np.cos(np.pi * (s - warm_steps) / max(1, tot_steps - warm_steps))),
    )

    best_nll = 1e9
    best_ep = 0
    best_sd = None
    print(f"\n[Fold {fold_id}/4] train={len(train_pairs)} unit, val_oof={len(val_pairs)} unit", flush=True)
    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        mdl.train()
        ep_items = build_items(train_pairs, p_swap=P_SWAP, aug=AUG, seed_val=(fold_id + 1) * 50000 + ep * 1000)
        random.Random((fold_id + 1) * 100 + ep).shuffle(ep_items)
        losses = []
        for b0 in range(0, len(ep_items), BS):
            chunk = ep_items[b0 : b0 + BS]
            n_c = len(chunk)
            opt.zero_grad()
            s_loss = 0.0
            for m0 in range(0, n_c, MB):
                mb = chunk[m0 : m0 + MB]
                w = len(mb) / float(n_c)
                x, am, y = make_batch(mb)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                    lg = mdl(input_ids=x, attention_mask=am, labels=y).logits.float()
                loss = w * F.cross_entropy(lg.view(-1, lg.size(-1)), y.view(-1), ignore_index=-100, label_smoothing=LABEL_SMOOTH)
                loss.backward()
                s_loss += float(loss.item())
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(s_loss)

        vnll = eval_nll(mdl, val_items)
        mark = ""
        if vnll < best_nll:
            best_nll = vnll
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            mark = " *"
        print(f"  [Fold {fold_id} Ep {ep}/{EPOCHS}] train_ce={np.mean(losses):.4f} val_nll={vnll:.4f}{mark} ({time.time()-t0:.1f}s)", flush=True)

    assert best_sd is not None
    mdl.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})
    beams_out = generate_4beam(mdl, tok, val_x_raw)
    print(f"[Fold {fold_id} selesai] best_ep={best_ep} (val_nll={best_nll:.4f}), OOF gen {len(beams_out)} unit in {time.time()-t_fold:.1f}s", flush=True)

    del mdl, best_sd, opt, sched
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return beams_out


def extract_oof_pairs(records: list[dict], df_dialog: pd.DataFrame, tok_seg, st, pv5) -> pd.DataFrame:
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    by_ch: dict[str, list[dict]] = {}
    for rec in records:
        by_ch.setdefault(rec["chapter"], []).append(rec)

    out_rows = []
    for c, ulist in by_ch.items():
        d_ch = df_dialog[df_dialog["chapter"] == c]
        ch_ctx = pv5.prepare_chapter(d_ch)
        U_ch = adegan.unit_chapter(d_ch, tok_seg)

        for rec in ulist:
            u_idx = int(rec["unit"]) - 1
            u_df = U_ch[u_idx]
            present_toko, ucapan_sp, internal_sp = unit_actor_info(u_df)

            gold_sents = rec["gold_sents"]
            if not gold_sents:
                continue
            gold_sigs = [parse_sent_sig(g) for g in gold_sents]
            gold_delex = [delex_sent(g) for g in gold_sents]
            E_gold = enc(gold_delex)

            # Kumpulkan kalimat OOF unik dari 4 beam
            seen_u = set()
            cand_sents = []
            for beam in rec["beams"]:
                for s in beam:
                    s_cl = str(s).strip()
                    if len(s_cl) < 10 or not s_cl.endswith(".") or s_cl in seen_u:
                        continue
                    seen_u.add(s_cl)
                    if s_cl in gold_sents:
                        continue
                    cand_sents.append(s_cl)
            if not cand_sents:
                continue

            E_cand = enc([delex_sent(s) for s in cand_sents])
            sim_mat = E_cand @ E_gold.T  # [n_cand, n_gold]

            for j, s in enumerate(cand_sents):
                lo5, al5, _, _ = pv5.cek_satu_v5(s, ch_ctx)
                sig_s = parse_sent_sig(s)
                gi = int(np.argmax(sim_mat[j]))
                max_sim = float(sim_mat[j, gi])
                g_star = gold_sents[gi]
                sig_g = gold_sigs[gi]

                # Cek kondisi kontradiksi OOF presisi tinggi
                label, kind = None, None
                absent = sorted(sig_s["all_toko"] - present_toko)
                if not lo5 and al5.startswith("atribusi:"):
                    label, kind = 0.0, "oof_v5_atrib"
                elif absent:
                    label, kind = 0.0, "oof_absent_actor"
                elif max_sim >= 0.72 and (
                    (sig_s["subj"] and sig_g["subj"] and sig_s["subj"] != sig_g["subj"])
                    or (sig_s["recip"] and sig_g["recip"] and sig_s["recip"] != sig_g["recip"])
                    or bool(sig_s["all_toko"] - sig_g["all_toko"])
                ):
                    label, kind = 0.0, "oof_actor_mismatch"
                elif sig_s["has_ilhaeng"] and not sig_g["has_ilhaeng"] and max_sim >= 0.65:
                    label, kind = 0.0, "oof_ilhaeng_err"
                elif max_sim >= 0.72 and (
                    (sig_s["is_spoken"] and sig_g["is_thought"] and sig_s["subj"] and sig_s["subj"] not in ucapan_sp)
                    or (sig_s["is_thought"] and sig_g["is_spoken"] and sig_s["subj"] and sig_s["subj"] not in internal_sp)
                ):
                    label, kind = 0.0, "oof_mode_mismatch"
                elif (
                    max_sim >= 0.75
                    and sig_s["subj"] == sig_g["subj"]
                    and sig_s["all_toko"] == sig_g["all_toko"]
                    and sig_s["has_neg"] != sig_g["has_neg"]
                ):
                    label, kind = 0.0, "oof_neg_flip"
                elif (
                    lo5
                    and max_sim >= 0.88
                    and sig_s["subj"] == sig_g["subj"]
                    and sig_s["recip"] == sig_g["recip"]
                    and sig_s["all_toko"] == sig_g["all_toko"]
                    and sig_s["is_thought"] == sig_g["is_thought"]
                    and sig_s["has_ilhaeng"] == sig_g["has_ilhaeng"]
                    and sig_s["has_neg"] == sig_g["has_neg"]
                ):
                    label, kind = 1.0, "oof_pos"

                if label is None:
                    continue

                out_rows.append(
                    {
                        "chapter": c,
                        "unit": int(rec["unit"]),
                        "split": rec["split"],
                        "fold": rec["fold"],
                        "kalimat": s,
                        "gold_match": g_star,
                        "sim_delex": round(max_sim, 4),
                        "lolos_v5": bool(lo5),
                        "alasan_v5": al5,
                        "y": float(label),
                        "kind": kind,
                    }
                )

    return pd.DataFrame(out_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume-mine", action="store_true", help="Gunakan cache oof_t5_v6_806.json bila sudah ada")
    args = ap.parse_args()

    df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df["teks"] = df["teks"].astype(str).str.replace("\n", " ")
    R = pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")
    uji = set(pd.read_csv("ringkasan/metrik.csv", encoding="utf-8-sig").query("set == 'uji'")["nama"])

    leaked = set(R["chapter"]) & (_U4.DILARANG | uji | REM15 | CADANGAN8)
    assert not leaked, f"Kebocoran data latih: {sorted(leaked)}"
    assert len(R) == 806, len(R)

    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_U4.KB_MODEL, "tokenizer.json"))
    tok_t5 = PreTrainedTokenizerFast(
        tokenizer_file=hf_hub_download(_U4.T5_BASE_MODEL, "tokenizer.json"),
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )

    cache_path = OUT_DIR / "oof_t5_v6_806.json"
    if args.resume_mine and cache_path.exists():
        print(f"Memuat cache {cache_path}...", flush=True)
        records = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        train_meta, train_pairs = [], []
        val_meta, val_pairs = [], []
        for c, g in R.groupby("chapter", sort=False):
            U = adegan.unit_chapter(df[df["chapter"] == c], tok_seg)
            for r in g.itertuples():
                u_df = U[int(r.unit) - 1]
                assert (u_df.bubble_id.iloc[0], u_df.bubble_id.iloc[-1]) == (r.balon_awal, r.balon_akhir), (c, r.unit)
                xt = _IV6.format_unit_v6(u_df, include_header=True)
                gs = _IV6.SPLIT(str(r.ringkasan_ko))
                rec = {
                    "chapter": c,
                    "unit": int(r.unit),
                    "split": "val_oof" if c in _U4.VAL_CHS else "train_oof",
                    "fold": -1,
                    "x_v6": xt,
                    "gold_sents": gs,
                }
                if c in _U4.VAL_CHS:
                    val_meta.append(rec)
                    val_pairs.append((u_df, str(r.ringkasan_ko)))
                else:
                    train_meta.append(rec)
                    train_pairs.append((u_df, str(r.ringkasan_ko)))

        assert len(train_pairs) == 743 and len(val_pairs) == 63
        gkf = GroupKFold(n_splits=5)
        groups = [m["chapter"] for m in train_meta]
        dummy_x = np.zeros(len(train_meta))
        oof_beams_train: list[list[list[str]] | None] = [None] * len(train_meta)

        t_all = time.time()
        for f, (tr_idx, va_idx) in enumerate(gkf.split(dummy_x, groups=groups)):
            tr_ch = {train_meta[i]["chapter"] for i in tr_idx}
            va_ch = {train_meta[i]["chapter"] for i in va_idx}
            assert not (tr_ch & va_ch), f"Chapter overlap di fold {f}"
            for i in va_idx:
                train_meta[i]["fold"] = f
            beams_f = train_and_gen_fold(
                f,
                [train_pairs[i] for i in tr_idx],
                [train_pairs[i] for i in va_idx],
                tok_t5,
            )
            for loc_i, orig_i in enumerate(va_idx):
                oof_beams_train[orig_i] = beams_f[loc_i]

        assert all(b is not None for b in oof_beams_train)
        for m, b in zip(train_meta, oof_beams_train):
            m["beams"] = b

        # VAL_CHS memakai model Tahap 2 (t5_opsi_c_v6_s0) yang tidak pernah melihat VAL_CHS
        print(f"\n[VAL_CHS] inferensi 4-beam memakai {MOD_V6} ({len(val_meta)} unit)...", flush=True)
        mdl_v6 = AutoModelForSeq2SeqLM.from_pretrained(MOD_V6).to(DEV).eval()
        beams_val = generate_4beam(mdl_v6, tok_t5, [m["x_v6"] for m in val_meta])
        for m, b in zip(val_meta, beams_val):
            m["beams"] = b
        del mdl_v6
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()

        records = train_meta + val_meta
        records.sort(key=lambda r: (r["chapter"], int(r["unit"])))
        cache_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        print(f"Tersimpan {cache_path}: {len(records)} unit dalam {time.time()-t_all:.1f}s", flush=True)

    # Ekstraksi pasangan OOF
    print("\n=== EKSTRAKSI PASANGAN OOF PRESISI TINGGI ===", flush=True)
    tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
    st = SentenceTransformer(ST_NAME, device=DEV, local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    pv5 = _P5.PenyaringV5(tokoh["pembicara"].tolist(), enc)

    df_oof = extract_oof_pairs(records, df, tok_seg, st, pv5)
    oof_csv = OUT_DIR / "mined_oof_pairs.csv"
    df_oof.to_csv(oof_csv, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

    for sp_nm in ("train_oof", "val_oof"):
        sub = df_oof[df_oof["split"] == sp_nm]
        n_neg = int((sub["y"] == 0.0).sum())
        n_pos = int((sub["y"] == 1.0).sum())
        print(f"  [{sp_nm}] total={len(sub)}, pos={n_pos}, neg={n_neg} | per kind={sub['kind'].value_counts().to_dict()}", flush=True)

    n_neg_train = int((df_oof[df_oof["split"] == "train_oof"]["y"] == 0.0).sum())
    assert n_neg_train >= 300, f"Negatif OOF di TRAIN_AT_CHS < 300: {n_neg_train}"

    print("\n15 sampel acak pasangan OOF:")
    samp = df_oof.sample(n=min(15, len(df_oof)), random_state=42)
    for _, r in samp.iterrows():
        print(f"  [{r['chapter']}-u{r['unit']}] y={int(r['y'])} {r['kind']:18s} sim={r['sim_delex']:.2f} | OOF: {r['kalimat']} || GOLD: {r['gold_match']}")


if __name__ == "__main__":
    main()