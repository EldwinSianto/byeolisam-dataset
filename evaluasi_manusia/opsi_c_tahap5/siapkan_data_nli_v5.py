"""siapkan_data_nli_v5.py — Tahap 5 Langkah 1:
1. Bangkitkan kandidat 6-beam on-policy T5-v7-Large pada 171 chapter latih aman (0 irisan REM15/CADANGAN8/VAL) -> kandidat_latih_v7.json
2. Format premis lintas-unit (unit k-1 + unit k, max 380 token) + kelas 3 ordinal [Salah, Sebagian, Benar]
3. Gabung L1_gold + L2_syn (+syn_converse_dir) + L3_oof (T5-v6 + T5-v7 on-policy) + L4_real diperluas (historis aman -> real_train >= 1000) -> data_nli_v5.json
"""
from collections import Counter
import gc
import importlib.util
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

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, PreTrainedTokenizerFast

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SD4 = _load_mod("_t5_sd4", ROOT / "evaluasi_manusia/opsi_c_tahap4/siapkan_data_nli_v4.py")
_SD3 = _SD4._SD3
_M3 = _SD4._M3
_IV6 = _SD4._IV6
_P5 = _SD4._P5
_LT6 = _SD4._LT6
_U4 = _SD4._U4

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap5")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MOD_V7L = Path("model/t5_v7_large_s0")
OOF_V6_CSV = Path("evaluasi_manusia/opsi_c_tahap3/mined_oof_pairs.csv")

MDEB_2M7_ID = _SD4.MDEB_2M7_ID
BGE_M3_ID = _SD4.BGE_M3_ID
ST_NAME = _SD4.ST_NAME

VAL_CHS = sorted(_SD4.VAL_CHS)
VAL_UJI_10 = list(_SD4.VAL_UJI_10)
TRAIN_UJI_16 = list(_SD4.TRAIN_UJI_16)
REM15 = sorted(_SD4.REM15)
CADANGAN8 = sorted(_SD4.CADANGAN8)

MAX_PREM_V5 = 380
MAX_PREV_V5 = 90
MIN_CUR_V5 = 280
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EOS, PAD = 1, 0

_CONVERSE_SWAPS = [
    (re.compile(r"전화를\s+걸었다"), "전화를 받았다"),
    (re.compile(r"전화를\s+받았다"), "전화를 걸었다"),
    (re.compile(r"전화를\s+(?:건다|한다)"), "전화를 받는다"),
    (re.compile(r"전화를\s+받는다"), "전화를 건다"),
    (re.compile(r"문자를\s+보냈다"), "문자를 받았다"),
    (re.compile(r"문자를\s+받았다"), "문자를 보냈다"),
    (re.compile(r"문자를\s+보낸다"), "문자를 받는다"),
    (re.compile(r"문자를\s+받는다"), "문자를 보낸다"),
    (re.compile(r"연락을\s+했다"), "연락을 받았다"),
    (re.compile(r"연락을\s+받았다"), "연락을 했다"),
    (re.compile(r"연락을\s+한다"), "연락을 받는다"),
    (re.compile(r"연락을\s+받는다"), "연락을 한다"),
    (re.compile(r"바꿔\s*달라고\s+부탁한다"), "바꿔 주겠다고 한다"),
    (re.compile(r"바꿔\s*주겠다고\s+한다"), "바꿔 달라고 부탁한다"),
    (re.compile(r"도와\s*달라고\s+부탁한다"), "도와주겠다고 한다"),
    (re.compile(r"달라고\s+부탁했다"), "주겠다고 했다"),
    (re.compile(r"달라고\s+부탁한다"), "주겠다고 한다"),
    (re.compile(r"주겠다고\s+한다"), "달라고 부탁한다"),
    (re.compile(r"부탁했다"), "들어주었다"),
    (re.compile(r"부탁한다"), "들어준다"),
    (re.compile(r"물어본다"), "대답한다"),
    (re.compile(r"물어봤다"), "대답했다"),
    (re.compile(r"질문한다"), "대답한다"),
    (re.compile(r"묻는다\.$"), "답한다."),
    (re.compile(r"답한다\.$"), "묻는다."),
    (re.compile(r"물었다\.$"), "답했다."),
    (re.compile(r"답했다\.$"), "물었다."),
    (re.compile(r"사과했다"), "사과를 받았다"),
    (re.compile(r"사과한다"), "사과를 받는다"),
    (re.compile(r"고백했다"), "고백을 받았다"),
    (re.compile(r"고백한다"), "고백을 받는다"),
    (re.compile(r"때렸다"), "맞았다"),
    (re.compile(r"때린다"), "맞는다"),
    (re.compile(r"맞는다"), "때린다"),
    (re.compile(r"도와주었다"), "도움을 받았다"),
    (re.compile(r"도와준다"), "도움을 받는다"),
    (re.compile(r"칭찬했다"), "칭찬을 받았다"),
    (re.compile(r"칭찬한다"), "칭찬을 받는다"),
]


def make_converse_dir_neg(sent_pos: str, u_lines: list[str], unit_names: list[str], rng: random.Random) -> str | None:
    """Balik arah predikat dua-pihak / resiprokal (menelepon<->menerima telepon, bertanya<->menjawab, memukul<->dipukul, dll)."""
    for pat, rep in _CONVERSE_SWAPS:
        if pat.search(sent_pos):
            cand = pat.sub(rep, sent_pos, count=1)
            if cand != sent_pos:
                return cand
    # Pola A는 B에게 ... 말한다/이야기한다 -> A는 B에게서 ... 듣는다 (arah penerimaan dibalik)
    if ("에게 " in sent_pos or "한테 " in sent_pos) and re.search(r"(?:말한다|이야기한다)\.$", sent_pos):
        cand = re.sub(r"(?<=[가-힣])(에게|한테)\s+", r"\1서 ", sent_pos, count=1)
        cand = re.sub(r"(?:말한다|이야기한다)\.$", "듣는다.", cand)
        if cand != sent_pos:
            return cand
    return None


def build_atomic_negs_v5(
    sent_pos: str,
    u_lines: list[str],
    other_gold_sents: list[str],
    rng: random.Random,
    allow_cross: bool = True,
) -> list[tuple[str, str]]:
    """Negatif sintetik v5 (maks 4/positif): pertahankan syn_actor_swap v4 identik untuk VAL_CHS_HARD + tambah syn_converse_dir."""
    negs: list[tuple[str, str]] = []
    seen = {sent_pos}
    unit_joined = "\n".join(u_lines)
    unit_names = _U4.extract_names_in_text(unit_joined, _U4.TOKO_NAMA)
    sig = _M3.parse_sent_sig(sent_pos)
    sent_names = list(sig["all_toko"])

    def _add(tag: str, cand: str | None) -> bool:
        if cand and cand != sent_pos and cand not in seen:
            seen.add(cand)
            negs.append((tag, cand))
            return True
        return False

    # 1. syn_actor_swap IDENTIK dengan Tahap 3/4 (agar VAL_CHS_HARD 401 sebanding eksak)
    cand_as = None
    if sig["subj"] in _U4.TOKO_SET and sig["recip"] in _U4.TOKO_SET and sig["subj"] != sig["recip"]:
        cand_as = _U4.replace_names_with_particles(sent_pos, {sig["subj"]: sig["recip"], sig["recip"]: sig["subj"]})
    elif sent_names:
        a = sig["subj"] if sig["subj"] in sent_names else sent_names[0]
        alt_u = [n for n in unit_names if n not in sent_names] or [n for n in unit_names if n != a]
        if alt_u:
            same_bat = [b for b in alt_u if _U4.has_batchim(b[-1]) == _U4.has_batchim(a[-1])]
            b = rng.choice(same_bat if same_bat else alt_u)
            cand_as = _U4.replace_names_with_particles(sent_pos, {a: b})
    _add("syn_actor_swap", cand_as)

    # 2. Negatif resiprokal baru Tahap 5 + 3 kelas terarah Tahap 4
    _add("syn_converse_dir", make_converse_dir_neg(sent_pos, u_lines, unit_names, rng))
    _add("syn_unk_to_main", _SD4.make_unk_to_main_neg(sent_pos, u_lines, unit_names, rng))
    _add("syn_self_other", _SD4.make_self_other_neg(sent_pos, unit_names, rng))
    _add("syn_overgen", _SD4.make_overgen_neg(sent_pos, u_lines, rng))

    if len(negs) < 4:
        cand_rs = None
        if sig["recip"] in _U4.TOKO_SET:
            b = sig["recip"]
            pool_c = [n for n in unit_names if n != b and n != sig["subj"]]
            if pool_c:
                cand_rs = _U4.replace_names_with_particles(sent_pos, {b: rng.choice(pool_c)})
            else:
                cand_rs = _U4.swap_direction(sent_pos, unit_names, _U4.TOKO_NAMA, rng)
        elif len(sent_names) >= 2:
            a, b = sent_names[0], sent_names[1]
            cand_rs = _U4.replace_names_with_particles(sent_pos, {a: b, b: a})
        _add("syn_recipient_swap", cand_rs)

    if len(negs) < 4:
        cand_md = _LT6.flip_thought_to_speech(unit_joined, sent_pos, _U4.TOKO_NAMA, rng)
        if not cand_md and _SD3._RE_SPEECH_TO_THOUGHT.search(sent_pos):
            s_th = re.sub(r"(?<![가-힣])[가-힣]{2,4}(?:에게|한테)\s+", "", sent_pos, count=1)
            s_th = _SD3._RE_SPEECH_TO_THOUGHT.sub("속으로 생각한다.", s_th)
            if s_th != sent_pos:
                cand_md = s_th
        _add("syn_mode_or_dir", cand_md)

    if allow_cross and other_gold_sents and len(negs) < 4:
        for _ in range(4):
            if _add("syn_cross_unit", rng.choice(other_gold_sents)):
                break

    return negs[:4]


def select_cross_unit_indices(
    u_prev_lines: list[str] | None,
    u_cur_lines: list[str],
    hyp: str,
    enc,
    tok,
    max_prem_toks: int = MAX_PREM_V5,
    max_prev_toks: int = MAX_PREV_V5,
    prev_embs: np.ndarray | None = None,
    cur_embs: np.ndarray | None = None,
) -> tuple[list[int], list[int]]:
    """Pilih (prev_idx, cur_idx) untuk premis lintas-unit (unit k-1 + unit k) agar total token <= max_prem_toks."""
    prev_idx: list[int] = []
    used_prev_toks = _SD3._tok_len(tok, "[현재 장면]") + 1

    if u_prev_lines:
        wrap_toks = _SD3._tok_len(tok, "[이전 장면]\n[현재 장면]") + 2
        prev_cap = min(max_prev_toks, max(0, max_prem_toks - MIN_CUR_V5))
        if prev_cap > wrap_toks + 12:
            avail_prev = prev_cap - wrap_toks
            has_hdr = u_prev_lines[0].startswith("[등장:")
            p_start = 1 if has_hdr else 0
            picked_p: set[int] = set()
            tok_p = 0
            if has_hdr:
                hl = _SD3._tok_len(tok, u_prev_lines[0]) + 1
                if hl <= avail_prev // 2:
                    picked_p.add(0)
                    tok_p += hl

            if prev_embs is None:
                prev_embs = enc(u_prev_lines)
            e_h = enc([hyp])[0]
            hyp_names = set(_U4.extract_names_in_text(hyp, _U4.TOKO_NAMA))
            cands = []
            for pi in range(p_start, len(u_prev_lines)):
                if u_prev_lines[pi] == "---":
                    continue
                ln_names = set(_U4.extract_names_in_text(u_prev_lines[pi], _U4.TOKO_NAMA))
                ov = (len(ln_names & hyp_names) / max(1, len(hyp_names))) if hyp_names else 0.0
                sc = float(prev_embs[pi] @ e_h) + 0.10 * ov
                cands.append((sc, pi))
            cands.sort(reverse=True)
            n_dlg = 0
            for _, pi in cands:
                if n_dlg >= 3:
                    break
                ln_t = _SD3._tok_len(tok, u_prev_lines[pi]) + 1
                if tok_p + ln_t <= avail_prev:
                    picked_p.add(pi)
                    tok_p += ln_t
                    n_dlg += 1
            if n_dlg > 0:
                prev_idx = sorted(picked_p)
                used_prev_toks = wrap_toks + tok_p

    cur_budget = max(MIN_CUR_V5, max_prem_toks - used_prev_toks)
    cur_idx = _SD3.select_v6_window_indices(u_cur_lines, hyp, enc, tok, cur_budget, line_embs=cur_embs)
    return prev_idx, cur_idx


def format_cross_unit_premise(
    u_prev_lines: list[str] | None,
    prev_idx: list[int],
    u_cur_lines: list[str],
    cur_idx: list[int],
) -> str:
    cur_txt = "\n".join(u_cur_lines[i] for i in cur_idx)
    if u_prev_lines and prev_idx:
        prev_txt = "\n".join(u_prev_lines[i] for i in prev_idx)
        return f"[이전 장면]\n{prev_txt}\n[현재 장면]\n{cur_txt}"
    return f"[현재 장면]\n{cur_txt}"


def build_cross_unit_v6_premise(
    units_map: dict[str, list[str]],
    chapter: str,
    uno: int,
    hyp: str,
    enc,
    tok,
    max_prem_toks: int = MAX_PREM_V5,
    emb_cache: dict[str, np.ndarray] | None = None,
) -> str:
    uk_cur = f"{chapter}::u{uno}"
    u_cur = units_map[uk_cur]
    uk_prev = f"{chapter}::u{uno - 1}" if uno > 1 else None
    u_prev = units_map.get(uk_prev) if uk_prev else None
    if emb_cache is not None:
        if uk_cur not in emb_cache:
            emb_cache[uk_cur] = enc(u_cur)
        cur_embs = emb_cache[uk_cur]
        prev_embs = None
        if u_prev and uk_prev:
            if uk_prev not in emb_cache:
                emb_cache[uk_prev] = enc(u_prev)
            prev_embs = emb_cache[uk_prev]
    else:
        cur_embs = enc(u_cur)
        prev_embs = enc(u_prev) if u_prev else None

    p_idx, c_idx = select_cross_unit_indices(
        u_prev, u_cur, hyp, enc, tok, max_prem_toks=max_prem_toks, prev_embs=prev_embs, cur_embs=cur_embs
    )
    return format_cross_unit_premise(u_prev, p_idx, u_cur, c_idx)


def generate_beams_batched(
    mod_dir: Path,
    inputs: list[str],
    num_beams: int = 6,
    num_ret: int = 6,
    max_length: int = 96,
    init_bs: int = 8,
) -> list[list[list[str]]]:
    print(f"Generasi batched {mod_dir} (n={len(inputs)}, beams={num_beams}, ret={num_ret}, bs={init_bs})...", flush=True)
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(mod_dir / "tokenizer.json"),
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    mdl = AutoModelForSeq2SeqLM.from_pretrained(mod_dir, dtype=torch.float32).to(DEV).eval()
    mdl.config.use_cache = True
    enc_seqs = [[i for i in tok(x)["input_ids"] if i != EOS][:999] + [EOS] for x in inputs]

    # Urutkan berdasarkan panjang agar padding minimal lalu kembalikan ke urutan asli
    order = sorted(range(len(enc_seqs)), key=lambda idx: len(enc_seqs[idx]), reverse=True)
    results: list[list[list[str]] | None] = [None] * len(enc_seqs)

    pos = 0
    cur_bs = init_bs
    t0 = time.time()
    while pos < len(order):
        batch_idxs = order[pos : pos + cur_bs]
        seqs = [enc_seqs[i] for i in batch_idxs]
        mx = max(len(s) for s in seqs)
        inp_ids = torch.tensor([s + [PAD] * (mx - len(s)) for s in seqs], device=DEV)
        am = torch.tensor([[1] * len(s) + [0] * (mx - len(s)) for s in seqs], device=DEV)
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                g = mdl.generate(
                    input_ids=inp_ids,
                    attention_mask=am,
                    num_beams=num_beams,
                    num_return_sequences=num_ret,
                    max_length=max_length,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
            for bi, orig_i in enumerate(batch_idxs):
                sub_g = g[bi * num_ret : (bi + 1) * num_ret]
                beams = []
                for dec in sub_g:
                    r = tok.decode(dec, skip_special_tokens=False).replace("<pad>", "").replace("</s>", "").strip()
                    sents = [_P5.bersihkan_kalimat_keluaran(s) for s in _P5.SPLIT(r) if _P5.bersihkan_kalimat_keluaran(s)]
                    beams.append(sents)
                results[orig_i] = beams
            pos += len(batch_idxs)
            if pos % 160 < cur_bs or pos == len(order):
                print(f"  progres generasi: {pos}/{len(order)} ({time.time()-t0:.1f}s)", flush=True)
        except torch.OutOfMemoryError:
            if cur_bs == 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            print(f"  [OOM backoff] menurunkan batch_size -> {cur_bs}", flush=True)
            torch.cuda.empty_cache()

    del mdl
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()
    assert all(r is not None for r in results)
    return results  # type: ignore


def verd_to_y3(verd: str) -> list[float]:
    if verd == "Benar":
        return [0.0, 0.0, 1.0]
    if verd == "Sebagian salah":
        return [0.0, 1.0, 0.0]
    return [1.0, 0.0, 0.0]


def collect_historical_real_train(
    df_dialog: pd.DataFrame,
    safe_train_chs: set[str],
    seen_exact: set[tuple[str, str]],
    units_map: dict[str, list[str]],
    ch_num_units: dict[str, int],
    enc,
    emb_cache: dict[str, np.ndarray],
) -> list[dict]:
    """Ekspansi L4_real dari CSV berlabel historis pada chapter safe_train_chs menggunakan pemetaan unit konsensus + SBERT."""
    hist_csvs = [
        ("bc4", "evaluasi_manusia/uji_latih_terbaik_v4/buta_bc4/kalimat_dinilai_v4.csv"),
        ("bc3", "evaluasi_manusia/uji_latih_terbaik_v3/buta_bc3/kalimat_dinilai_v3.csv"),
        ("resmi26", "evaluasi_manusia/uji_resmi_26ch/buta_resmi/kalimat_dinilai_26ch.csv"),
        ("bc2", "evaluasi_manusia/uji_latih_terbaik_v2/buta_bc2/kalimat_dinilai.csv"),
        ("bc1", "evaluasi_manusia/uji_latih_terbaik/buta_bc/kalimat_dinilai.csv"),
        ("buta_b", "evaluasi_manusia/uji_bersih_input/buta_b/kalimat_dinilai.csv"),
        ("mb_buta2", "evaluasi_manusia/uji_model_besar/buta2/kalimat_dinilai.csv"),
        ("multi", "evaluasi_manusia/uji_multi/hasil_gabung.csv"),
        ("unit", "evaluasi_manusia/uji_unit/hasil_gabung.csv"),
        ("pilot", "evaluasi_manusia/pilot_adegan/hasil_gabung.csv"),
        ("pilot_v", "evaluasi_manusia/pilot_adegan_validasi/hasil_gabung.csv"),
        ("oof_v2", "evaluasi_manusia/uji_verifier/oof_v2.csv"),
    ]
    agg: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
    for tag, cp in hist_csvs:
        p = Path(cp)
        if not p.exists():
            continue
        d_csv = pd.read_csv(p, encoding="utf-8-sig").fillna("")
        for _, r in d_csv.iterrows():
            if int(r.get("is_anchor", 0) or 0) == 1:
                continue
            c = str(r["chapter"]).strip()
            if c not in safe_train_chs:
                continue
            verd_raw = str(r["penilaian"]).strip()
            if verd_raw not in ("Benar", "Sebagian salah", "Salah", "Tak bermakna"):
                continue
            verd = "Salah" if verd_raw == "Tak bermakna" else verd_raw
            kal = _U4.bersihkan_kalimat_keluaran(str(r["kalimat"]).strip())
            if not kal or len(kal) < 8 or len(_U4.split_clauses(kal)) > 2:
                continue
            nc = _U4._norm_cmp(kal)
            if (c, nc) in seen_exact:
                continue
            agg.setdefault((c, nc), []).append((verd, tag, kal))

    by_ch_items: dict[str, list[tuple[str, list[tuple[str, str, str]]]]] = {}
    n_ext_conf = 0
    for (c, nc), lst in agg.items():
        vset = {x[0] for x in lst}
        if "Benar" in vset and "Salah" in vset:
            n_ext_conf += 1
            continue
        by_ch_items.setdefault(c, []).append((nc, lst))
    print(f"Historis aman pra-peta: unik_kandidat={sum(len(v) for v in by_ch_items.values())}, konflik_ekstrem_dibuang={n_ext_conf}", flush=True)

    # Kumpulkan vektor embedding baris unit per chapter sekali jalan
    out_real: list[dict] = []
    n_low_sim = 0
    for c, items in sorted(by_ch_items.items()):
        n_u = ch_num_units[c]
        u_embs = []
        u_names = []
        for ui in range(1, n_u + 1):
            uk = f"{c}::u{ui}"
            ul = units_map[uk]
            if uk not in emb_cache:
                emb_cache[uk] = enc(ul)
            u_embs.append(emb_cache[uk])
            u_names.append(set(_U4.extract_names_in_text("\n".join(ul), _U4.TOKO_NAMA)))

        kals = [lst[0][2] for _, lst in items]
        E_k = enc(kals)

        for idx, (nc, lst) in enumerate(items):
            kal = lst[0][2]
            kal_names = set(_U4.extract_names_in_text(kal, _U4.TOKO_NAMA))
            ek = E_k[idx]
            best_ui, best_score, best_max_sim = -1, -1e9, -1.0
            for ui in range(1, n_u + 1):
                mx_sim = float((u_embs[ui - 1] @ ek).max())
                ov = (len(kal_names & u_names[ui - 1]) / max(1, len(kal_names))) if kal_names else 0.0
                sc = 0.72 * mx_sim + 0.28 * ov
                if sc > best_score:
                    best_score = sc
                    best_ui = ui
                    best_max_sim = mx_sim
            if best_max_sim < 0.42:
                n_low_sim += 1
                continue

            v_arr = [verd_to_y3(x[0]) for x in lst]
            y3 = [round(float(np.mean([v[k] for v in v_arr])), 4) for k in range(3)]
            y_val = float(y3[2] + 0.5 * y3[1])
            n_uniq_v = len({x[0] for x in lst})
            n_cl = len(_U4.split_clauses(kal))
            if n_uniq_v == 1:
                w = 2.2 if n_cl == 1 else 1.5
                verd_lbl = lst[0][0]
            else:
                w = 1.1
                verd_lbl = "Sebagian salah" if y3[1] >= max(y3[0], y3[2]) else ("Benar" if y3[2] > y3[0] else "Salah")

            ukey = f"{c}::u{best_ui}"
            out_real.append(
                {
                    "chapter": c,
                    "unit": best_ui,
                    "unit_key": ukey,
                    "prev_unit_key": f"{c}::u{best_ui - 1}" if best_ui > 1 else "",
                    "kalimat": kal,
                    "y": y_val,
                    "y3": y3,
                    "penilaian": verd_lbl,
                    "skor": y_val,
                    "jenis": f"hist_{lst[0][1]}",
                    "weight": float(w),
                    "layer": "L4_real",
                    "kind": f"real_hist_{lst[0][1]}",
                    "split": "real_train",
                }
            )
    print(f"Historis aman terpetakan: +{len(out_real)} contoh (dibuang max_line_sim<0.42: {n_low_sim})", flush=True)
    return out_real


def main():
    rng = random.Random(20261201)
    df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df["teks"] = df["teks"].astype(str).str.replace("\n", " ")

    train_at_chs, setel_16 = _SD3.verify_all_splits(df)
    safe_train_chs = set(train_at_chs) | set(setel_16) | set(TRAIN_UJI_16)
    forbidden = set(REM15) | set(CADANGAN8) | set(VAL_CHS) | set(VAL_UJI_10)
    assert not (safe_train_chs & forbidden), safe_train_chs & forbidden
    assert len(safe_train_chs) == 171 and len(forbidden) == 45

    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_U4.KB_MODEL, "tokenizer.json"))
    R = pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")
    assert OOF_V6_CSV.exists(), f"{OOF_V6_CSV} belum ada!"
    df_oof_v6 = pd.read_csv(OOF_V6_CSV, encoding="utf-8-sig").fillna("")

    # Pre-cache seluruh unit input_v6 untuk semua chapter latih + validasi (193 chapter, tanpa REM15/CADANGAN8)
    relevant_chs = sorted(safe_train_chs | set(VAL_CHS) | set(VAL_UJI_10))
    assert not (set(relevant_chs) & (set(REM15) | set(CADANGAN8)))
    unit_lines_cache: dict[str, list[str]] = {}
    ch_num_units: dict[str, int] = {}
    train_units_for_gen: list[dict] = []

    gold_by_ch_u: dict[tuple[str, int], list[str]] = {}
    balon_chk: dict[tuple[str, int], tuple[str, str]] = {}
    for r in R.itertuples():
        gold_by_ch_u[(str(r.chapter), int(r.unit))] = _IV6.SPLIT(str(r.ringkasan_ko))
        balon_chk[(str(r.chapter), int(r.unit))] = (str(r.balon_awal), str(r.balon_akhir))

    for c in relevant_chs:
        U = adegan.unit_chapter(df[df["chapter"] == c], tok_seg)
        ch_num_units[c] = len(U)
        for ui, u_df in enumerate(U, 1):
            uk = f"{c}::u{ui}"
            ul = _IV6.format_unit_v6_lines(u_df, include_header=True)
            unit_lines_cache[uk] = ul
            if (c, ui) in balon_chk:
                assert (str(u_df.bubble_id.iloc[0]), str(u_df.bubble_id.iloc[-1])) == balon_chk[(c, ui)], (c, ui)
            is_gen_target = (
                (c in train_at_chs and (c, ui) in gold_by_ch_u)
                or (c in set(setel_16))
                or (c in set(TRAIN_UJI_16))
            )
            if is_gen_target:
                assert c not in forbidden
                train_units_for_gen.append(
                    {
                        "chapter": c,
                        "unit": ui,
                        "unit_key": uk,
                        "prev_unit_key": f"{c}::u{ui - 1}" if ui > 1 else "",
                        "u_lines": ul,
                        "x_v6": "\n".join(ul),
                        "gold": gold_by_ch_u.get((c, ui), []),
                    }
                )

    assert 910 <= len(train_units_for_gen) <= 930, len(train_units_for_gen)
    kand_p = OUT_DIR / "kandidat_latih_v7.json"
    if kand_p.exists():
        kand_v7 = json.loads(kand_p.read_text(encoding="utf-8"))
        assert len(kand_v7) == len(train_units_for_gen) and not ({x["chapter"] for x in kand_v7} & forbidden)
        print(f"Memuat cache {kand_p} ({len(kand_v7)} unit).", flush=True)
    else:
        beams_v7 = generate_beams_batched(MOD_V7L, [x["x_v6"] for x in train_units_for_gen], num_beams=6, num_ret=6, max_length=96, init_bs=8)
        for rec, bm in zip(train_units_for_gen, beams_v7):
            rec["beams"] = bm
        kand_v7 = train_units_for_gen
        kand_p.write_text(json.dumps(kand_v7, ensure_ascii=False), encoding="utf-8")
        print(f"Tersimpan {kand_p} ({kand_p.stat().st_size/1e6:.2f} MB).", flush=True)

    # L1_gold + L2_syn
    by_ch_gold: dict[str, dict[int, list[str]]] = {}
    for (c, uno), gs in gold_by_ch_u.items():
        by_ch_gold.setdefault(c, {})[uno] = gs

    l12_train, l12_val = [], []
    n_cross_tr, n_syn_tr = 0, 0
    for (c, uno), gs in sorted(gold_by_ch_u.items()):
        ukey = f"{c}::u{uno}"
        p_ukey = f"{c}::u{uno - 1}" if uno > 1 else ""
        u_lines = unit_lines_cache[ukey]
        is_val = c in set(VAL_CHS)
        target = l12_val if is_val else l12_train
        sp_tag = "val_syn" if is_val else "syn_train"
        other_gold = [s for u2, ss in by_ch_gold[c].items() if u2 != uno for s in ss]

        for s_pos in gs:
            target.append(
                {
                    "chapter": c,
                    "unit": uno,
                    "unit_key": ukey,
                    "prev_unit_key": p_ukey,
                    "kalimat": s_pos,
                    "y": 1.0,
                    "y3": [0.0, 0.0, 1.0],
                    "penilaian": "Benar",
                    "skor": 1.0,
                    "jenis": "",
                    "weight": 1.0,
                    "layer": "L1_gold",
                    "kind": "gold_pos",
                    "split": sp_tag,
                }
            )
            allow_cross = True if is_val else (n_cross_tr / max(1, n_syn_tr) < 0.08)
            negs = build_atomic_negs_v5(s_pos, u_lines, other_gold, rng, allow_cross=allow_cross)
            for tag, s_neg in negs:
                if not is_val:
                    n_syn_tr += 1
                    if tag == "syn_cross_unit":
                        n_cross_tr += 1
                target.append(
                    {
                        "chapter": c,
                        "unit": uno,
                        "unit_key": ukey,
                        "prev_unit_key": p_ukey,
                        "kalimat": s_neg,
                        "y": 0.0,
                        "y3": [1.0, 0.0, 0.0],
                        "penilaian": "Salah",
                        "skor": 0.0,
                        "jenis": "Sintetik",
                        "weight": 1.0 if is_val else 0.75,
                        "layer": "L2_syn",
                        "kind": tag,
                        "split": sp_tag,
                    }
                )

    # Muat KR-SBERT & PenyaringV5 untuk L3_oof (v7 on-policy) + L4_real historis + jendela lintas-unit
    print(f"Memuat KR-SBERT & tokenizer v5 (max_prem={MAX_PREM_V5} tok lintas-unit)...", flush=True)
    st = SentenceTransformer(ST_NAME, device=DEV, local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
    pv5 = _P5.PenyaringV5(tokoh["pembicara"].tolist(), enc)
    ch_ctx_cache = {}
    emb_cache: dict[str, np.ndarray] = {}

    # L3_oof: gabung OOF T5-v6 lama + OOF on-policy T5-v7-Large baru
    l3_train, l3_val = [], []
    seen_l3 = set()
    for _, r in df_oof_v6.iterrows():
        c = str(r["chapter"])
        uno = int(r["unit"])
        ukey = f"{c}::u{uno}"
        kal = str(r["kalimat"]).strip()
        if (ukey, kal) in seen_l3:
            continue
        seen_l3.add((ukey, kal))
        y_val = float(r["y"])
        k_nm = str(r["kind"])
        is_val = c in set(VAL_CHS)
        w_l3 = 0.7 if (not is_val and k_nm == "oof_v5_atrib") else (1.4 if not is_val else 1.0)
        ex = {
            "chapter": c,
            "unit": uno,
            "unit_key": ukey,
            "prev_unit_key": f"{c}::u{uno - 1}" if uno > 1 else "",
            "kalimat": kal,
            "y": y_val,
            "y3": [0.0, 0.0, 1.0] if y_val >= 0.5 else [1.0, 0.0, 0.0],
            "penilaian": "Benar" if y_val >= 0.5 else "Salah",
            "skor": y_val,
            "jenis": k_nm,
            "weight": w_l3,
            "layer": "L3_oof",
            "kind": k_nm,
            "split": "val_oof" if is_val else "oof_train",
        }
        (l3_val if is_val else l3_train).append(ex)

    # Tambang on-policy T5-v7-Large pada train_at_chs memakai _M3.extract_oof_pairs + v5 attribution pada 171 unit
    recs_for_m3 = [
        {
            "chapter": x["chapter"],
            "unit": int(x["unit"]),
            "split": "train_oof",
            "fold": -1,
            "gold_sents": x["gold"],
            "beams": x["beams"],
        }
        for x in kand_v7
        if x["gold"]
    ]
    df_oof_v7 = _M3.extract_oof_pairs(recs_for_m3, df, tok_seg, st, pv5)
    v7_added = 0
    for _, r in df_oof_v7.iterrows():
        if float(r["y"]) >= 0.5 or v7_added >= 1500:
            continue
        c = str(r["chapter"])
        uno = int(r["unit"])
        assert c in safe_train_chs
        ukey = f"{c}::u{uno}"
        kal = str(r["kalimat"]).strip()
        if (ukey, kal) in seen_l3:
            continue
        seen_l3.add((ukey, kal))
        k_raw = str(r["kind"])
        k_v7 = f"oof_v7_{k_raw[4:]}" if k_raw.startswith("oof_") else f"oof_v7_{k_raw}"
        l3_train.append(
            {
                "chapter": c,
                "unit": uno,
                "unit_key": ukey,
                "prev_unit_key": f"{c}::u{uno - 1}" if uno > 1 else "",
                "kalimat": kal,
                "y": 0.0,
                "y3": [1.0, 0.0, 0.0],
                "penilaian": "Salah",
                "skor": 0.0,
                "jenis": k_v7,
                "weight": 1.10,
                "layer": "L3_oof",
                "kind": k_v7,
                "split": "oof_train",
            }
        )
        v7_added += 1

    # Tambahkan v5 attribution failures pada setel_16 & TRAIN_UJI_16 yang belum ada emasnya
    for rec in kand_v7:
        if rec["gold"] or v7_added >= 1500:
            continue
        c = rec["chapter"]
        assert c in safe_train_chs
        if c not in ch_ctx_cache:
            ch_ctx_cache[c] = pv5.prepare_chapter(df[df["chapter"] == c])
        uno = int(rec["unit"])
        ukey = rec["unit_key"]
        for bm in rec["beams"]:
            for s in bm:
                s_cl = str(s).strip()
                if len(s_cl) < 10 or (ukey, s_cl) in seen_l3:
                    continue
                lo5, al5, _, _ = pv5.cek_satu_v5(s_cl, ch_ctx_cache[c])
                if not lo5 and (al5.startswith("atribusi:") or al5.startswith("bad_subj:")):
                    seen_l3.add((ukey, s_cl))
                    l3_train.append(
                        {
                            "chapter": c,
                            "unit": uno,
                            "unit_key": ukey,
                            "prev_unit_key": rec["prev_unit_key"],
                            "kalimat": s_cl,
                            "y": 0.0,
                            "y3": [1.0, 0.0, 0.0],
                            "penilaian": "Salah",
                            "skor": 0.0,
                            "jenis": "oof_v7_v5atrib",
                            "weight": 1.10,
                            "layer": "L3_oof",
                            "kind": "oof_v7_v5atrib",
                            "split": "oof_train",
                        }
                    )
                    v7_added += 1
                    if v7_added >= 1500:
                        break
            if v7_added >= 1500:
                break
    print(f"On-policy T5-v7-Large hard negatives ditambahkan ke L3_oof: +{v7_added}", flush=True)

    # L4_real: exact bc4/bc3/resmi26 (Sebagian=0.50 agar sinkron dengan nilai harapan 3-kelas) + ekspansi CSV historis aman
    l4_exact_tr, l4_val_uji, _ = _SD3.collect_exact_real_examples(
        df,
        tok_seg,
        train_at_chs,
        setel_16,
        unit_lines_cache,
        sebagian_target=0.50,
        real_train_weight=3.0,
    )
    assert len(l4_val_uji) == 126
    for ex in l4_exact_tr + l4_val_uji:
        ex["y3"] = verd_to_y3(ex["penilaian"])
        ex["prev_unit_key"] = f"{ex['chapter']}::u{int(ex['unit']) - 1}" if int(ex["unit"]) > 1 else ""

    seen_exact = {(ex["chapter"], _U4._norm_cmp(ex["kalimat"])) for ex in l4_exact_tr + l4_val_uji}
    l4_hist_tr = collect_historical_real_train(df, safe_train_chs, seen_exact, unit_lines_cache, ch_num_units, enc, emb_cache)
    l4_train = l4_exact_tr + l4_hist_tr
    assert len(l4_train) >= 1000, f"real_train kurang dari 1000: {len(l4_train)}"

    all_examples = l12_train + l12_val + l3_train + l3_val + l4_train + l4_val_uji
    all_chs_used = {ex["chapter"] for ex in all_examples}
    assert not (all_chs_used & set(REM15)), all_chs_used & set(REM15)
    assert not (all_chs_used & set(CADANGAN8)), all_chs_used & set(CADANGAN8)

    # Precompute indeks jendela lintas-unit (max 380 token) untuk kedua tokenizer v5
    tok_m2m7 = AutoTokenizer.from_pretrained(MDEB_2M7_ID, use_fast=True)
    tok_bgem3 = AutoTokenizer.from_pretrained(BGE_M3_ID, use_fast=True)
    for ex in all_examples:
        c = ex["chapter"]
        uno = int(ex["unit"])
        uk_cur = ex["unit_key"]
        uk_prev = ex.get("prev_unit_key", "")
        u_cur = unit_lines_cache[uk_cur]
        u_prev = unit_lines_cache.get(uk_prev) if uk_prev else None
        if uk_cur not in emb_cache:
            emb_cache[uk_cur] = enc(u_cur)
        if uk_prev and u_prev is not None and uk_prev not in emb_cache:
            emb_cache[uk_prev] = enc(u_prev)

        pm_prev, pm_cur = select_cross_unit_indices(
            u_prev, u_cur, ex["kalimat"], enc, tok_m2m7, max_prem_toks=MAX_PREM_V5,
            prev_embs=emb_cache.get(uk_prev), cur_embs=emb_cache[uk_cur]
        )
        pb_prev, pb_cur = select_cross_unit_indices(
            u_prev, u_cur, ex["kalimat"], enc, tok_bgem3, max_prem_toks=MAX_PREM_V5,
            prev_embs=emb_cache.get(uk_prev), cur_embs=emb_cache[uk_cur]
        )
        ex["idx_mdeb2m7_cu"] = [pm_prev, pm_cur]
        ex["idx_bgem3_cu"] = [pb_prev, pb_cur]

    # Bendera lolos_v5 pada val_uji & val_oof
    n_v5_val_uji = 0
    for ex in all_examples:
        if ex["split"] in ("val_uji", "val_oof"):
            c = ex["chapter"]
            if c not in ch_ctx_cache:
                ch_ctx_cache[c] = pv5.prepare_chapter(df[df["chapter"] == c])
            lo5, al5, va5, _ = pv5.cek_satu_v5(ex["kalimat"], ch_ctx_cache[c])
            ex["lolos_v5"] = bool(lo5)
            ex["alasan_v5"] = al5
            ex["verif_any"] = bool(va5)
            if ex["split"] == "val_uji" and lo5:
                n_v5_val_uji += 1
    assert n_v5_val_uji == 95, n_v5_val_uji

    payload = {
        "max_prem_v5": MAX_PREM_V5,
        "max_prev_v5": MAX_PREV_V5,
        "splits": {
            "train_at_chs": sorted(train_at_chs),
            "val_chs": VAL_CHS,
            "setel_16": sorted(setel_16),
            "train_uji_16": TRAIN_UJI_16,
            "val_uji_10": VAL_UJI_10,
            "rem15": REM15,
            "cadangan8": CADANGAN8,
        },
        "units": unit_lines_cache,
        "examples": all_examples,
    }
    out_json = OUT_DIR / "data_nli_v5.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    df_sum = pd.DataFrame(all_examples)
    print(f"\n=== RINGKASAN DATASET {out_json.name} ===", flush=True)
    for (sp, ly), grp in df_sum.groupby(["split", "layer"]):
        vc_k = grp["kind"].value_counts().to_dict()
        print(f"  split={sp:10s} layer={ly:8s} n={len(grp):5d} ch={grp['chapter'].nunique():3d} y_mean={grp['y'].mean():.3f} w_mean={grp['weight'].mean():.2f} | {vc_k}", flush=True)
    print(f"Total train={int(df_sum['split'].isin(['syn_train','oof_train','real_train']).sum())}, real_train={len(l4_train)}, val_uji={len(l4_val_uji)} (v5={n_v5_val_uji})", flush=True)
    print(f"Tersimpan {out_json} ({out_json.stat().st_size/1e6:.2f} MB). Nol kebocoran ke REM15 & CADANGAN8.", flush=True)

    del st
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
