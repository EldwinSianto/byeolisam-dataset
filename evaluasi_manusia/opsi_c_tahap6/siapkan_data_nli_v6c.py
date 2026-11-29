"""siapkan_data_nli_v6c.py — Tahap 6C Langkah 2:
Bangun dataset NLI 3-kelas seimbang (berbasis data_nli_v5.json, TANPA skew negatif Tahap 6A):
1. Penambangan on-policy 6-beam T5-v9-Colloq-Large pada 916 unit latih aman -> kandidat_latih_v9.json
   dengan pasangan SEIMBANG oof_v9_pos (weight=0.95) & oof_v9_* negatif tercap <= len(oof_v9_pos).
2. Empat transformasi kontras berpasangan 1:1 (pair_id) pada train_at_chs + val_syn diagnostik:
   - syn_topic_as_recip (penerima diganti tokoh pihak ketiga yang tak berbicara di u-1..u+1)
   - syn_self_to_advice (penjelasan diri/retoris dibalik menjadi nasihat/larangan)
   - syn_tense_grade_shift (pergeseran kelas/kala waktu/persepsi langsung)
   - syn_arg_ellipsis_mid (kelas ordinal SEBAGIAN y=0.5 dari penghilangan partner/argumen)
3. Hitung indeks premis lintas-unit 380 token hanya untuk contoh baru + tandai lolos_v6c pada val_uji & val_oof -> data_nli_v6c.json.
"""
import gc
import importlib.util
import json
import os
import random
import re
import sys
import time
from collections import Counter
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
from transformers import AutoTokenizer, PreTrainedTokenizerFast

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_PV6C = _load_mod("_t6c_pv6c", Path(__file__).resolve().parent / "pipeline_v6c.py")
_SD6 = _load_mod("_t6c_sd6", Path(__file__).resolve().parent / "siapkan_data_nli_v6.py")
_LT9 = _load_mod("_t6c_lt9", Path(__file__).resolve().parent / "latih_t5_v9_colloq_large.py")
_SD5 = _SD6._SD5
_M3 = _PV6C._M3
_EV3 = _PV6C._EV3
_IV6 = _PV6C._IV6
_U4 = _PV6C._U4

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap6")
OUT_DIR.mkdir(parents=True, exist_ok=True)
T5_DIR = Path("evaluasi_manusia/opsi_c_tahap5")
MOD_V9L = Path("model/t5_v9_colloq_large_s0")

MDEB_2M7_ID = _SD5.MDEB_2M7_ID
BGE_M3_ID = _SD5.BGE_M3_ID
ST_NAME = _SD5.ST_NAME
MAX_PREM_V6C = _SD5.MAX_PREM_V5

VAL_CHS = sorted(_SD5.VAL_CHS)
VAL_UJI_10 = list(_SD5.VAL_UJI_10)
REM15 = sorted(_SD5.REM15)
CADANGAN8 = sorted(_SD5.CADANGAN8)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

RE_LINE_SP_V6C = re.compile(r"^([가-힣]{2,4})(?:\([^)]*\))?(?:→([가-힣]{2,4}))?:")
RE_SPOKEN_AB_V6C = re.compile(
    r"^([가-힣]{2,4})(은|는|이|가)\s+([가-힣]{2,4})(에게|한테)\s+(.*(?:말한다|이야기한다|설명한다|털어놓는다|묻는다|조언한다|부탁한다|사과한다|따진다|소리친다|전한다)\.$)"
)
RE_SELF_CUE_V6C = re.compile(r"(?:자신이|자신은|본인이|못\s*하|안\s*하|않겠|어렵|힘들|부담|준비|안\s*됐|할\s*수\s*없)")
RE_SELF_VERB_V6C = re.compile(r"(?:말한다|설명한다|털어놓는다|이야기한다|해명한다)\.$")
RE_PARTNER_PAIR_V6C = re.compile(r"([가-힣]{2,4})(와|과)\s+([가-힣]{2,4})(이|가)\s+")

TENSE_GRADE_PATS_V6C = [
    (re.compile(r"1학년"), "2학년"),
    (re.compile(r"2학년"), "3학년"),
    (re.compile(r"3학년"), "2학년"),
    (re.compile(r"속으로\s+후회한다\.$"), "속으로 다짐한다."),
    (re.compile(r"속으로\s+다짐한다\.$"), "속으로 후회한다."),
    (re.compile(r"전해\s*듣는다\.$"), "직접 발견한다."),
    (re.compile(r"알게\s+된다\.$"), "직접 목격한다."),
    (re.compile(r"(?:직접\s+)?(?:발견한다|목격한다)\.$"), "전해 듣는다."),
    (re.compile(r"(해|써|봐|줘|와|보여|챙겨|도와|알려|빌려|불러)\s+달라고\s+(?:말한다|부탁한다)\.$"), r"\1야 한다고 말한다."),
    (re.compile(r"(해|써|보여|챙겨|도와|알려)\s*야\s+한다고\s+말한다\.$"), r"\1 달라고 말한다."),
    (re.compile(r"(?<![가-힣])오늘(?=\s)"), "내일"),
    (re.compile(r"(?<![가-힣])내일(?=\s)"), "오늘"),
    (re.compile(r"(?<![가-힣])지금(?=\s)"), "나중에"),
]

OOF_V9_NEG_PRIO = {
    "oof_v9_actor_mismatch": 0,
    "oof_v9_speech_mismatch": 1,
    "oof_v9_thought_mismatch": 2,
    "oof_v9_unknown_recip_corrupt": 3,
    "oof_v9_neg_flip": 4,
    "oof_v9_absent_actor": 5,
    "oof_v9_mode_mismatch": 6,
    "oof_v9_v5_atrib": 7,
    "oof_v9_atribusi": 8,
    "oof_v9_bad_subj": 9,
    "oof_v9_ilhaeng_err": 10,
}


def make_topic_as_recip_neg(
    s_pos: str,
    uk: str,
    ch: str,
    uno: int,
    unit_active_sp: dict[str, set[str]],
    u_blob: str,
) -> str | None:
    m = RE_SPOKEN_AB_V6C.match(s_pos)
    if not m:
        return None
    a, p_subj, b, p_rec, rest = m.groups()
    if a not in _U4.TOKO_SET or b not in _U4.TOKO_SET or a == b:
        return None

    adj_sp = (
        set(unit_active_sp.get(uk, set()))
        | set(unit_active_sp.get(f"{ch}::u{uno - 1}", set()))
        | set(unit_active_sp.get(f"{ch}::u{uno + 1}", set()))
    )
    cands_c = [
        nm
        for nm in _U4.TOKO_SET
        if nm != a and nm != b and nm not in adj_sp and (nm in s_pos or nm in u_blob)
    ]
    if not cands_c:
        cur_sp = unit_active_sp.get(uk, set())
        cands_c = [nm for nm in _U4.TOKO_SET if nm != a and nm != b and nm not in cur_sp and nm in s_pos]
    if not cands_c:
        return None

    cands_c.sort(key=lambda nm: (0 if nm in s_pos else 1, nm))
    c_tok = cands_c[0]
    rest_clean = re.sub(rf"(?<![가-힣]){re.escape(c_tok)}(?:이|가)(?=\s)", "자신이", rest, count=1)
    cand = f"{a}{p_subj} {c_tok}{p_rec} {rest_clean}"
    return cand if cand != s_pos and len(cand) >= 14 else None


def make_self_to_advice_neg(s_pos: str) -> str | None:
    m = RE_SPOKEN_AB_V6C.match(s_pos)
    if m and RE_SELF_CUE_V6C.search(m.group(5)) and RE_SELF_VERB_V6C.search(s_pos):
        a, p_subj, b, p_rec, _ = m.groups()
        if a in _U4.TOKO_SET and b in _U4.TOKO_SET:
            cand = None
            if re.search(r"(?:하지\s*못한다고|안\s*하겠다고|못\s*하겠다고|하지\s*않겠다고)\s+(?:말한다|설명한다|털어놓는다|이야기한다|해명한다)\.$", s_pos):
                cand = re.sub(
                    r"(?:하지\s*못한다고|안\s*하겠다고|못\s*하겠다고|하지\s*않겠다고)\s+(?:말한다|설명한다|털어놓는다|이야기한다|해명한다)\.$",
                    "하지 말라고 조언한다.",
                    s_pos,
                    count=1,
                )
            elif re.search(r"(?:할\s*수\s*없다고|어렵다고|힘들다고|부담스럽다고|안\s*됐다고)\s+(?:말한다|설명한다|털어놓는다|이야기한다|해명한다)\.$", s_pos):
                cand = re.sub(
                    r"(?:할\s*수\s*없다고|어렵다고|힘들다고|부담스럽다고|안\s*됐다고)\s+(?:말한다|설명한다|털어놓는다|이야기한다|해명한다)\.$",
                    "조심하라고 조언한다.",
                    s_pos,
                    count=1,
                )
            elif re.search(r"하겠다고\s+(?:말한다|설명한다|털어놓는다|이야기한다|해명한다)\.$", s_pos):
                cand = re.sub(
                    r"하겠다고\s+(?:말한다|설명한다|털어놓는다|이야기한다|해명한다)\.$",
                    "하라고 조언한다.",
                    s_pos,
                    count=1,
                )
            elif re.search(r"(?:다고|라고)\s+(?:말한다|설명한다|털어놓는다|이야기한다|해명한다)\.$", s_pos):
                cand = re.sub(
                    r"(?:다고|라고)\s+(?:말한다|설명한다|털어놓는다|이야기한다|해명한다)\.$",
                    "다고 조언한다.",
                    s_pos,
                    count=1,
                )
            if cand and cand != s_pos and len(cand) >= 14:
                return cand

    flips = [
        (re.compile(r"하지\s+말라고\s+(?:말한다|경고한다|조언한다|부탁한다|소리친다)\.$"), "하라고 말한다."),
        (re.compile(r"하라고\s+(?:말한다|조언한다|부탁한다|소리친다)\.$"), "하지 말라고 말한다."),
        (re.compile(r"(?:만\s+)?하겠다고\s+속으로\s+(?:생각한다|다짐한다)\.$"), "하지 않겠다고 속으로 다짐한다."),
        (re.compile(r"할\s+것이라고\s+속으로\s+생각한다\.$"), "하지 않을 것이라고 속으로 생각한다."),
        (re.compile(r"하지\s+않겠다고\s+속으로\s+(?:생각한다|다짐한다)\.$"), "하겠다고 속으로 생각한다."),
    ]
    for pat, rep in flips:
        if pat.search(s_pos):
            cand = pat.sub(rep, s_pos, count=1)
            if cand != s_pos and len(cand) >= 12:
                return cand
    return None


def make_tense_grade_shift_neg(s_pos: str) -> str | None:
    for pat, rep in TENSE_GRADE_PATS_V6C:
        if pat.search(s_pos):
            cand = pat.sub(rep, s_pos, count=1)
            if cand != s_pos and len(cand) >= 12:
                return cand
    return None


def make_arg_ellipsis_mid(s_pos: str) -> str | None:
    m = RE_PARTNER_PAIR_V6C.search(s_pos)
    if m and m.group(1) in _U4.TOKO_SET and m.group(3) in _U4.TOKO_SET:
        cand = (s_pos[: m.start()] + f"{m.group(1)}{m.group(2)} " + s_pos[m.end() :]).strip()
        cand = re.sub(r"\s+", " ", cand)
        if cand != s_pos and len(cand) >= 14:
            return cand
    return _SD6.make_arg_drop_neg(s_pos)


def main():
    t0 = time.time()
    d5_p = T5_DIR / "data_nli_v5.json"
    k7_p = T5_DIR / "kandidat_latih_v7.json"
    assert d5_p.exists() and k7_p.exists()

    d5 = json.loads(d5_p.read_text(encoding="utf-8"))
    units_map: dict[str, list[str]] = d5["units"]
    sp_meta = d5["splits"]
    base_examples: list[dict] = d5["examples"]

    forbidden = set(REM15) | set(CADANGAN8) | set(VAL_CHS) | set(VAL_UJI_10)
    safe_train_chs = set(sp_meta["train_at_chs"]) | set(sp_meta["setel_16"]) | set(sp_meta["train_uji_16"])
    assert not (safe_train_chs & forbidden)
    assert not ({ex["chapter"] for ex in base_examples} & (set(REM15) | set(CADANGAN8)))

    kand_v7 = json.loads(k7_p.read_text(encoding="utf-8"))
    assert len(kand_v7) == 916
    assert not ({x["chapter"] for x in kand_v7} & forbidden)

    # 1. Penambangan on-policy 6-beam T5-v9-Colloq-Large pada 916 unit latih aman
    k9_p = OUT_DIR / "kandidat_latih_v9.json"
    if k9_p.exists():
        kand_v9 = json.loads(k9_p.read_text(encoding="utf-8"))
        assert len(kand_v9) == len(kand_v7) and not ({x["chapter"] for x in kand_v9} & forbidden)
        print(f"Memuat cache {k9_p} ({len(kand_v9)} unit).", flush=True)
    else:
        assert MOD_V9L.exists(), f"{MOD_V9L} belum ada!"
        beams_v9 = _LT9.generate_v9_beams_batched(
            MOD_V9L, [x["x_v6"] for x in kand_v7], num_beams=6, num_ret=6, max_length=96, init_bs=8
        )
        kand_v9 = []
        for rec, bm in zip(kand_v7, beams_v9):
            kand_v9.append(
                {
                    "chapter": rec["chapter"],
                    "unit": int(rec["unit"]),
                    "unit_key": rec["unit_key"],
                    "prev_unit_key": rec.get("prev_unit_key", ""),
                    "u_lines": rec["u_lines"],
                    "x_v6": rec["x_v6"],
                    "gold": rec.get("gold", []),
                    "beams": bm,
                }
            )
        k9_p.write_text(json.dumps(kand_v9, ensure_ascii=False), encoding="utf-8")
        print(f"Tersimpan {k9_p} ({k9_p.stat().st_size / 1e6:.2f} MB).", flush=True)

    df_dlg = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df_dlg["teks"] = df_dlg["teks"].astype(str).str.replace("\n", " ")
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_U4.KB_MODEL, "tokenizer.json", local_files_only=True))
    tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")

    st = SentenceTransformer(ST_NAME, device=DEV, local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    pv6c = _PV6C.PenyaringV6c(tokoh["pembicara"].tolist(), enc)

    relevant_chs = sorted(safe_train_chs | set(VAL_CHS) | set(VAL_UJI_10))
    u_df_lookup: dict[tuple[str, int], pd.DataFrame] = {}
    ch_ctx_cache: dict[str, dict] = {}
    for c in relevant_chs:
        d_ch = df_dlg[df_dlg["chapter"] == c]
        ch_ctx_cache[c] = pv6c.prepare_chapter(d_ch)
        for ui, u_df in enumerate(adegan.unit_chapter(d_ch, tok_seg), 1):
            u_df_lookup[(c, ui)] = u_df

    # 1a. Positif On-Policy T5-v9L (sim >= 0.80 & tanda tangan subj/recip/modalitas/negasi cocok)
    seen_all_uk = {(ex["unit_key"], ex["kalimat"].strip()) for ex in base_examples}
    seen_l3 = {(ex["unit_key"], ex["kalimat"].strip()) for ex in base_examples if ex["layer"] == "L3_oof"}
    oof_v9_pos: list[dict] = []
    for rec in kand_v9:
        golds = [g.strip() for g in rec.get("gold", []) if str(g).strip()]
        if not golds:
            continue
        c = str(rec["chapter"])
        uno = int(rec["unit"])
        assert c in safe_train_chs
        ukey = rec["unit_key"]
        u_df = u_df_lookup[(c, uno)]
        gold_set = set(golds) | {_PV6C.normalisasi_partikel_tokoh_v6b(g) for g in golds}
        gold_sigs = [_M3.parse_sent_sig(g) for g in golds]
        E_gold = enc(golds)

        cands_pos = []
        seen_local = set()
        for bm in rec["beams"][:6]:
            for pos, raw_s in enumerate(bm):
                if pos > 2:
                    break
                sn = _PV6C.normalisasi_partikel_tokoh_v6b(raw_s)
                if not sn or sn in seen_local or sn in gold_set or ("일행" in sn):
                    continue
                if len(sn) < 12 or _EV3.is_compound_sent(sn) or (ukey, sn) in seen_all_uk:
                    continue
                if pv6c.cek_satu_v6c(sn, ch_ctx_cache[c], u_df=u_df)[0]:
                    seen_local.add(sn)
                    cands_pos.append(sn)
        if not cands_pos:
            continue

        sims = enc(cands_pos) @ E_gold.T
        added_u = 0
        for si_c, sn in enumerate(cands_pos):
            if added_u >= 2:
                break
            gi = int(np.argmax(sims[si_c]))
            max_sim = float(sims[si_c, gi])
            if max_sim < 0.80:
                continue
            sig_s = _M3.parse_sent_sig(sn)
            sig_g = gold_sigs[gi]
            if (
                sig_s["subj"]
                and sig_s["subj"] == sig_g["subj"]
                and sig_s["recip"] == sig_g["recip"]
                and sig_s["all_toko"] == sig_g["all_toko"]
                and sig_s["is_thought"] == sig_g["is_thought"]
                and sig_s["has_neg"] == sig_g["has_neg"]
            ):
                seen_all_uk.add((ukey, sn))
                seen_l3.add((ukey, sn))
                oof_v9_pos.append(
                    {
                        "chapter": c,
                        "unit": uno,
                        "unit_key": ukey,
                        "prev_unit_key": rec.get("prev_unit_key", ""),
                        "kalimat": sn,
                        "y": 1.0,
                        "y3": [0.0, 0.0, 1.0],
                        "penilaian": "Benar",
                        "skor": 1.0,
                        "jenis": "oof_v9_pos",
                        "weight": 0.95,
                        "layer": "L3_oof",
                        "kind": "oof_v9_pos",
                        "split": "oof_train",
                    }
                )
                added_u += 1

    # 1b. Negatif On-Policy T5-v9L (di-cap ketat <= len(oof_v9_pos))
    recs_for_m3 = [
        {
            "chapter": x["chapter"],
            "unit": int(x["unit"]),
            "split": "train_oof",
            "fold": -1,
            "gold_sents": x["gold"],
            "beams": x["beams"],
        }
        for x in kand_v9
        if x.get("gold")
    ]
    df_oof_v9 = _M3.extract_oof_pairs(recs_for_m3, df_dlg, tok_seg, st, pv6c)
    neg_pool_v9: list[dict] = []
    for _, r in df_oof_v9.iterrows():
        if float(r["y"]) >= 0.5:
            continue
        c, uno = str(r["chapter"]), int(r["unit"])
        assert c in safe_train_chs
        ukey = f"{c}::u{uno}"
        kal = _PV6C.normalisasi_partikel_tokoh_v6b(str(r["kalimat"]).strip())
        if not kal or (ukey, kal) in seen_l3 or (ukey, kal) in seen_all_uk:
            continue
        k_raw = str(r["kind"])
        k_v9 = f"oof_v9_{k_raw[4:]}" if k_raw.startswith("oof_") else f"oof_v9_{k_raw}"
        neg_pool_v9.append(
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
                "jenis": k_v9,
                "weight": 1.10,
                "layer": "L3_oof",
                "kind": k_v9,
                "split": "oof_train",
            }
        )

    target_prefixes = ("atribusi:", "bad_subj:", "speech_mismatch:", "thought_mismatch:", "unknown_recip_corrupt:")
    for rec in kand_v9:
        c = str(rec["chapter"])
        assert c in safe_train_chs
        uno = int(rec["unit"])
        ukey = rec["unit_key"]
        u_df = u_df_lookup[(c, uno)]
        for bm in rec["beams"]:
            for s in bm:
                sn = _PV6C.normalisasi_partikel_tokoh_v6b(str(s).strip())
                if len(sn) < 10 or (ukey, sn) in seen_l3 or (ukey, sn) in seen_all_uk:
                    continue
                lo6c, al6c, _, _ = pv6c.cek_satu_v6c(sn, ch_ctx_cache[c], u_df=u_df)
                if not lo6c and al6c.startswith(target_prefixes):
                    tag_nm = f"oof_v9_{al6c.split(':', 1)[0]}"
                    neg_pool_v9.append(
                        {
                            "chapter": c,
                            "unit": uno,
                            "unit_key": ukey,
                            "prev_unit_key": rec.get("prev_unit_key", ""),
                            "kalimat": sn,
                            "y": 0.0,
                            "y3": [1.0, 0.0, 0.0],
                            "penilaian": "Salah",
                            "skor": 0.0,
                            "jenis": tag_nm,
                            "weight": 1.10,
                            "layer": "L3_oof",
                            "kind": tag_nm,
                            "split": "oof_train",
                        }
                    )

    dedup_neg: list[dict] = []
    seen_neg_pool = set()
    for ex in neg_pool_v9:
        key_u = (ex["unit_key"], ex["kalimat"])
        if key_u in seen_l3 or key_u in seen_all_uk or key_u in seen_neg_pool:
            continue
        seen_neg_pool.add(key_u)
        dedup_neg.append(ex)

    buckets: dict[str, list[dict]] = {}
    for ex in dedup_neg:
        buckets.setdefault(ex["kind"], []).append(ex)
    for k_b in buckets:
        buckets[k_b].sort(key=lambda x: (x["chapter"], x["unit"], x["kalimat"]))

    oof_v9_neg: list[dict] = []
    cap_neg = len(oof_v9_pos)
    cap_actor = cap_neg // 2
    actor_list = buckets.get("oof_v9_actor_mismatch", [])
    actor_take = actor_list[:cap_actor]
    actor_rem = actor_list[cap_actor:]
    for ex in actor_take:
        key_u = (ex["unit_key"], ex["kalimat"])
        seen_l3.add(key_u)
        seen_all_uk.add(key_u)
        oof_v9_neg.append(ex)

    non_actor_order = [
        "oof_v9_speech_mismatch",
        "oof_v9_thought_mismatch",
        "oof_v9_unknown_recip_corrupt",
        "oof_v9_neg_flip",
        "oof_v9_mode_mismatch",
        "oof_v9_absent_actor",
        "oof_v9_v5_atrib",
        "oof_v9_atribusi",
        "oof_v9_bad_subj",
        "oof_v9_ilhaeng_err",
    ]
    for extra_k in sorted(buckets):
        if extra_k != "oof_v9_actor_mismatch" and extra_k not in non_actor_order:
            non_actor_order.append(extra_k)

    ptr = {k: 0 for k in non_actor_order}
    while len(oof_v9_neg) < cap_neg:
        progressed = False
        for k_b in non_actor_order:
            if len(oof_v9_neg) >= cap_neg:
                break
            lst_b = buckets.get(k_b, [])
            if ptr[k_b] < len(lst_b):
                ex = lst_b[ptr[k_b]]
                ptr[k_b] += 1
                key_u = (ex["unit_key"], ex["kalimat"])
                if key_u not in seen_l3 and key_u not in seen_all_uk:
                    seen_l3.add(key_u)
                    seen_all_uk.add(key_u)
                    oof_v9_neg.append(ex)
                progressed = True
        if not progressed:
            break

    for ex in actor_rem:
        if len(oof_v9_neg) >= cap_neg:
            break
        key_u = (ex["unit_key"], ex["kalimat"])
        if key_u not in seen_l3 and key_u not in seen_all_uk:
            seen_l3.add(key_u)
            seen_all_uk.add(key_u)
            oof_v9_neg.append(ex)

    print(
        f"On-policy T5-v9L L3_oof seimbang: pos={len(oof_v9_pos)}, neg={len(oof_v9_neg)} "
        f"(neg_pool={len(dedup_neg)}, dist_neg={dict(Counter(x['kind'] for x in oof_v9_neg))})",
        flush=True,
    )
    assert len(oof_v9_pos) >= 150, f"oof_v9_pos < 150: {len(oof_v9_pos)}"
    assert len(oof_v9_neg) <= len(oof_v9_pos)

    # 2. Empat transformasi kontras berpasangan 1:1 pada adegan_latih_atomik.csv
    unit_active_sp: dict[str, set[str]] = {}
    for uk, lines in units_map.items():
        sps = set()
        for ln in lines:
            m = RE_LINE_SP_V6C.match(ln)
            if m and m.group(1) in _U4.TOKO_SET:
                sps.add(m.group(1))
        unit_active_sp[uk] = sps

    gold_idx_lut: dict[tuple[str, str], tuple[list, list]] = {}
    for ex in base_examples:
        if ex.get("layer") == "L1_gold":
            uk = ex["unit_key"]
            kal_s = ex["kalimat"].strip()
            pair_i = (ex["idx_mdeb2m7_cu"], ex["idx_bgem3_cu"])
            gold_idx_lut[(uk, kal_s)] = pair_i
            gold_idx_lut[(uk, _PV6C.normalisasi_partikel_tokoh_v6b(kal_s))] = pair_i

    R_at = pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")
    new_examples: list[dict] = list(oof_v9_pos) + list(oof_v9_neg)
    syn_cnt_tr, syn_cnt_val = Counter(), Counter()
    pair_ctr = 0

    for r in R_at.itertuples():
        c = str(r.chapter)
        uno = int(r.unit)
        ukey = f"{c}::u{uno}"
        p_ukey = f"{c}::u{uno - 1}" if uno > 1 else ""
        is_val = c in set(VAL_CHS)
        sp_tag = "val_syn" if is_val else "syn_train"
        u_blob = " ".join(units_map.get(ukey, []))

        for s_pos_raw in _IV6.SPLIT(str(r.ringkasan_ko)):
            s_pos = s_pos_raw.strip()
            if not s_pos:
                continue
            cand_specs = [
                ("syn_topic_as_recip", make_topic_as_recip_neg(s_pos, ukey, c, uno, unit_active_sp, u_blob), 0.0, [1.0, 0.0, 0.0], "Salah", "Tokoh tertukar", 1.0, 0.85, "p6c"),
                ("syn_self_to_advice", make_self_to_advice_neg(s_pos), 0.0, [1.0, 0.0, 0.0], "Salah", "Hubungan/alasan salah", 1.0, 0.85, "p6c"),
                ("syn_tense_grade_shift", make_tense_grade_shift_neg(s_pos), 0.0, [1.0, 0.0, 0.0], "Salah", "Hubungan/alasan salah", 0.95, 0.85, "p6c"),
                ("syn_arg_ellipsis_mid", make_arg_ellipsis_mid(s_pos), 0.5, [0.0, 1.0, 0.0], "Sebagian salah", "Elipsis argumen", 1.0, 0.50, "m6c"),
            ]
            for k_tag, s_alt, y_val, y3_val, pen_lbl, jen_lbl, w_alt, w_twin, pid_pfx in cand_specs:
                if not s_alt or s_alt == s_pos or (ukey, s_alt) in seen_all_uk:
                    continue
                seen_all_uk.add((ukey, s_alt))

                if is_val:
                    syn_cnt_val[k_tag] += 1
                    new_examples.append(
                        {
                            "chapter": c,
                            "unit": uno,
                            "unit_key": ukey,
                            "prev_unit_key": p_ukey,
                            "kalimat": s_alt,
                            "y": y_val,
                            "y3": y3_val,
                            "penilaian": pen_lbl,
                            "skor": y_val,
                            "jenis": jen_lbl,
                            "weight": 1.0,
                            "layer": "L2_syn",
                            "kind": k_tag,
                            "split": sp_tag,
                        }
                    )
                else:
                    pair_ctr += 1
                    pid = f"{pid_pfx}_{pair_ctr}"
                    syn_cnt_tr[k_tag] += 1

                    twin_ex = {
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
                        "weight": w_twin,
                        "layer": "L1_gold",
                        "kind": "gold_pos_twin_6c",
                        "split": sp_tag,
                        "pair_id": pid,
                    }
                    g_idx = gold_idx_lut.get((ukey, s_pos)) or gold_idx_lut.get((ukey, _PV6C.normalisasi_partikel_tokoh_v6b(s_pos)))
                    if g_idx is not None:
                        twin_ex["idx_mdeb2m7_cu"] = g_idx[0]
                        twin_ex["idx_bgem3_cu"] = g_idx[1]
                    new_examples.append(twin_ex)
                    new_examples.append(
                        {
                            "chapter": c,
                            "unit": uno,
                            "unit_key": ukey,
                            "prev_unit_key": p_ukey,
                            "kalimat": s_alt,
                            "y": y_val,
                            "y3": y3_val,
                            "penilaian": pen_lbl,
                            "skor": y_val,
                            "jenis": jen_lbl,
                            "weight": w_alt,
                            "layer": "L2_syn",
                            "kind": k_tag,
                            "split": sp_tag,
                            "pair_id": pid,
                        }
                    )

    print(f"Transformasi 6C train: {dict(syn_cnt_tr)} | val_syn: {dict(syn_cnt_val)}", flush=True)

    # 3. Hitung indeks premis lintas-unit 380 token hanya untuk contoh baru yg belum punya indeks
    need_idx = [ex for ex in new_examples if "idx_mdeb2m7_cu" not in ex or "idx_bgem3_cu" not in ex]
    print(f"Menghitung idx_mdeb2m7_cu & idx_bgem3_cu untuk {len(need_idx)} contoh baru (total new={len(new_examples)})...", flush=True)
    tok_m2m7 = AutoTokenizer.from_pretrained(MDEB_2M7_ID, use_fast=True)
    tok_bgem3 = AutoTokenizer.from_pretrained(BGE_M3_ID, use_fast=True)
    emb_cache: dict[str, np.ndarray] = {}

    for ex in need_idx:
        uk_cur = ex["unit_key"]
        uk_prev = ex.get("prev_unit_key", "")
        u_cur = units_map[uk_cur]
        u_prev = units_map.get(uk_prev) if uk_prev else None
        if uk_cur not in emb_cache:
            emb_cache[uk_cur] = enc(u_cur)
        if uk_prev and u_prev is not None and uk_prev not in emb_cache:
            emb_cache[uk_prev] = enc(u_prev)
        pm_prev, pm_cur = _SD5.select_cross_unit_indices(
            u_prev, u_cur, ex["kalimat"], enc, tok_m2m7, max_prem_toks=MAX_PREM_V6C,
            prev_embs=emb_cache.get(uk_prev), cur_embs=emb_cache[uk_cur],
        )
        pb_prev, pb_cur = _SD5.select_cross_unit_indices(
            u_prev, u_cur, ex["kalimat"], enc, tok_bgem3, max_prem_toks=MAX_PREM_V6C,
            prev_embs=emb_cache.get(uk_prev), cur_embs=emb_cache[uk_cur],
        )
        ex["idx_mdeb2m7_cu"] = [pm_prev, pm_cur]
        ex["idx_bgem3_cu"] = [pb_prev, pb_cur]

    all_examples = base_examples + new_examples
    all_chs_used = {ex["chapter"] for ex in all_examples}
    assert not (all_chs_used & set(REM15)), all_chs_used & set(REM15)
    assert not (all_chs_used & set(CADANGAN8)), all_chs_used & set(CADANGAN8)

    # 4. Tandai lolos_v6c pada val_uji & val_oof
    n_v6c_uji = 0
    for ex in all_examples:
        if ex["split"] in ("val_uji", "val_oof"):
            c = ex["chapter"]
            uno = int(ex["unit"])
            lo6c, al6c, va6c, _ = pv6c.cek_satu_v6c(ex["kalimat"], ch_ctx_cache[c], u_df=u_df_lookup[(c, uno)])
            ex["lolos_v6c"] = bool(lo6c)
            ex["alasan_v6c"] = al6c
            ex["verif_any_v6c"] = bool(va6c)
            if ex["split"] == "val_uji" and lo6c:
                n_v6c_uji += 1

    # 5. Verifikasi keseimbangan massa & jumlah kelas SEBAGIAN di train
    tr_ex = [ex for ex in all_examples if ex["split"] in ("syn_train", "oof_train", "real_train")]
    pos_mass = sum(float(ex["weight"]) * float(ex["y"]) for ex in tr_ex)
    neg_mass = sum(float(ex["weight"]) * (1.0 - float(ex["y"])) for ex in tr_ex)
    ratio_np = neg_mass / max(1e-6, pos_mass)
    n_mid_train = sum(1 for ex in tr_ex if 0.20 < float(ex["y"]) < 0.85)
    print(
        f"\n[INVARIAN KESEIMBANGAN] train={len(tr_ex)}, pos_mass={pos_mass:.1f}, neg_mass={neg_mass:.1f}, "
        f"ratio={ratio_np:.4f}, n_mid_train={n_mid_train}, val_uji_lolos_v6c={n_v6c_uji}",
        flush=True,
    )
    assert ratio_np <= 2.65, f"Negatif skew terlampau tinggi: {ratio_np:.4f} > 2.65"
    assert n_mid_train >= 650, f"Jumlah kelas SEBAGIAN di train kurang dari 650: {n_mid_train}"
    assert n_v6c_uji == 95, f"val_uji lolos_v6c={n_v6c_uji} != 95"

    payload = {
        "max_prem_v6c": MAX_PREM_V6C,
        "max_prev_v6c": _SD5.MAX_PREV_V5,
        "splits": sp_meta,
        "units": units_map,
        "examples": all_examples,
    }
    out_json = OUT_DIR / "data_nli_v6c.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    df_sum = pd.DataFrame(all_examples)
    print(f"\n=== RINGKASAN DATASET {out_json.name} ===", flush=True)
    for (sp, ly), grp in df_sum.groupby(["split", "layer"]):
        vc_k = grp["kind"].value_counts().to_dict()
        print(
            f"  split={sp:10s} layer={ly:8s} n={len(grp):5d} ch={grp['chapter'].nunique():3d} "
            f"y_mean={grp['y'].mean():.3f} w_mean={grp['weight'].mean():.2f} | {vc_k}",
            flush=True,
        )
    print(f"Tersimpan {out_json} ({out_json.stat().st_size / 1e6:.2f} MB) dalam {time.time() - t0:.1f}s.", flush=True)

    del st
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
