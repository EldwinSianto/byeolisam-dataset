"""siapkan_data_nli_v4.py — Tahap 4 Langkah 1: Dataset Manhwa-NLI v4 (premis v6 terfokus + 3 kelas negatif baru: unk_to_main, self_other, overgen)."""
import importlib.util
import json
import os
import random
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, PreTrainedTokenizerFast

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SD3 = _load_mod("_t4_sd3", ROOT / "evaluasi_manusia/opsi_c_tahap3/siapkan_data_nli_v3.py")
_IV6 = _SD3._IV6
_P5 = _SD3._P5
_M3 = _SD3._M3
_LT6 = _SD3._LT6
_U4 = _SD3._U4

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap4")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OOF_CSV = Path("evaluasi_manusia/opsi_c_tahap3/mined_oof_pairs.csv")

MDEB_2M7_ID = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
BGE_M3_ID = "MoritzLaurer/bge-m3-zeroshot-v2.0"
MAX_PREM_V4 = 280

VAL_CHS = _SD3.VAL_CHS
VAL_UJI_10 = _SD3.VAL_UJI_10
TRAIN_UJI_16 = _SD3.TRAIN_UJI_16
REM15 = _SD3.REM15
CADANGAN8 = _SD3.CADANGAN8
ST_NAME = _SD3.ST_NAME

_RE_ANON_REF = re.compile(r"(?:누군가|인물[A-Z])")
_RE_GENERIC_SUBJ = re.compile(r"^(친구들?|학생들?|아이들|상대(?:방)?|후배|선배)(은|는|이|가)\s")
_RE_SELF_POS = re.compile(r"(자신|자기)(의|이|가|에게|한테)?\s")
_RE_PARENT_TOK = re.compile(r"(?:[가-힣]{2,4}\s+)?(?:아빠|엄마)(?=(?:은|는|이|가|의|에게|한테|를|을))")


def _sub_with_particle(text: str, target_word: str, new_name: str) -> str:
    """Ganti target_word berikut partikel Korea sederhana dengan new_name yang cocok batchim-nya."""
    has_b = _U4.has_batchim(new_name[-1])
    out = text
    out = re.sub(rf"(?<![가-힣]){re.escape(target_word)}(?:은|는)", new_name + ("은" if has_b else "는"), out)
    out = re.sub(rf"(?<![가-힣]){re.escape(target_word)}(?:이|가)", new_name + ("이" if has_b else "가"), out)
    out = re.sub(rf"(?<![가-힣]){re.escape(target_word)}(?:을|를)", new_name + ("을" if has_b else "를"), out)
    out = re.sub(rf"(?<![가-힣]){re.escape(target_word)}(?:과|와)", new_name + ("과" if has_b else "와"), out)
    out = re.sub(rf"(?<![가-힣]){re.escape(target_word)}(?=(?:에게|한테|의|도|만|랑)?(?![가-힣]))", new_name, out)
    return out


def make_unk_to_main_neg(sent_pos: str, u_lines: list[str], unit_names: list[str], rng: random.Random) -> str | None:
    """Negatif pola #2: figuran/Unknown <-> tokoh utama dalam unit."""
    unit_joined = "\n".join(u_lines)
    if not ("누군가" in unit_joined or "인물" in unit_joined):
        return None

    m_an = _RE_ANON_REF.search(sent_pos)
    if m_an and unit_names:
        cand = _sub_with_particle(sent_pos, m_an.group(0), rng.choice(unit_names))
        if cand != sent_pos:
            return cand

    m_gen = _RE_GENERIC_SUBJ.match(sent_pos)
    if m_gen and unit_names:
        b = rng.choice(unit_names)
        part = ("은" if _U4.has_batchim(b[-1]) else "는") if m_gen.group(2) in ("은", "는") else ("이" if _U4.has_batchim(b[-1]) else "가")
        cand = f"{b}{part} " + sent_pos[m_gen.end() :]
        if cand != sent_pos:
            return cand

    voc_neg = _U4.make_voc_unknown_neg(sent_pos, u_lines, _U4.TOKO_NAMA, rng)
    if voc_neg and voc_neg != sent_pos:
        return voc_neg

    sig = _M3.parse_sent_sig(sent_pos)
    if sig["subj"] in _U4.TOKO_SET and "누군가:" in unit_joined:
        cand = _U4.replace_names_with_particles(sent_pos, {sig["subj"]: "누군가"})
        if cand != sent_pos:
            return cand
    return None


def make_self_other_neg(sent_pos: str, unit_names: list[str], rng: random.Random) -> str | None:
    """Negatif pola #4: rujukan diri sendiri (자신/스스로) <-> tokoh lain dalam unit."""
    sig = _M3.parse_sent_sig(sent_pos)
    subj = sig["subj"]
    others = [n for n in unit_names if n != subj]

    # Kasus 1: kalimat punya 자신 -> ganti dengan tokoh lain B
    m_s = _RE_SELF_POS.search(sent_pos)
    if m_s and others:
        b = rng.choice(others)
        p = m_s.group(2) or ""
        if p in ("이", "가"):
            rep = b + ("이" if _U4.has_batchim(b[-1]) else "가") + " "
        elif p in ("의", "에게", "한테"):
            rep = f"{b}{p} "
        else:
            rep = f"{b} "
        cand = sent_pos[: m_s.start()] + rep + sent_pos[m_s.end() :]
        if cand != sent_pos:
            return cand

    # Kasus 2: A는 ... B가/B의/B에게 ... -> ganti kemunculan B menjadi 자신이/자신의/자신에게
    if subj in _U4.TOKO_SET:
        sent_others = [n for n in sig["all_toko"] if n != subj]
        for b in sent_others:
            m_b = re.search(rf"(?<![가-힣]){re.escape(b)}(이|가|의|에게|한테)(?=\s)", sent_pos[len(subj) + 1 :])
            if m_b:
                st = len(subj) + 1 + m_b.start()
                en = len(subj) + 1 + m_b.end()
                pt = m_b.group(1)
                rep = "자신이" if pt in ("이", "가") else ("자신의" if pt == "의" else "자신에게")
                cand = sent_pos[:st] + rep + sent_pos[en:]
                if cand != sent_pos:
                    return cand

    # Kasus 3: A는 ... 속으로 생각한다/느낀다 dengan 1 tokoh lain -> balik subjek-objek/isi
    if subj in _U4.TOKO_SET and others and ("속으로 " in sent_pos or "자신" in sent_pos):
        b = rng.choice(others)
        cand = _U4.replace_names_with_particles(sent_pos, {subj: b})
        if cand != sent_pos:
            return cand
    return None


def make_overgen_neg(sent_pos: str, u_lines: list[str], rng: random.Random) -> str | None:
    """Negatif over-generalisasi: 엄마/아빠 -> 부모님, 1 tokoh -> 아이들/친구들, atau +일행."""
    unit_joined = "\n".join(u_lines)
    sig = _M3.parse_sent_sig(sent_pos)

    if _RE_PARENT_TOK.search(sent_pos) and "부모님" not in unit_joined:
        cand = _RE_PARENT_TOK.sub("부모님", sent_pos, count=1)
        if cand != sent_pos:
            return cand

    if sig["subj"] in _U4.TOKO_SET:
        pools = []
        if "아이들" not in unit_joined and "아이들은" not in sent_pos:
            pools.append("아이들은 ")
        if "친구들" not in unit_joined and "친구들은" not in sent_pos:
            pools.append("친구들은 ")
        if "일행" not in sent_pos:
            pools.append(f"{sig['subj']} 일행은 ")
        if pools:
            rep = rng.choice(pools)
            cand = re.sub(rf"^{re.escape(sig['subj'])}(?:은|는|이|가)\s", rep, sent_pos, count=1)
            if cand != sent_pos:
                return cand

    if sig["recip"] in _U4.TOKO_SET and "친구들" not in unit_joined:
        cand = re.sub(rf"(?<![가-힣]){re.escape(sig['recip'])}(?:에게|한테)\s", "친구들에게 ", sent_pos, count=1)
        if cand != sent_pos:
            return cand
    return None


def build_atomic_negs_v4(
    sent_pos: str,
    u_lines: list[str],
    other_gold_sents: list[str],
    rng: random.Random,
    allow_cross: bool = True,
) -> list[tuple[str, str]]:
    """Bangun hingga 4 negatif sintetik v4 per kalimat positif (mencakup v3 + 3 pola Tahap 3)."""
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

    # 1. syn_actor_swap (pertahankan penamaan ini agar VAL_CHS_HARD sebanding persis dg Tahap 3)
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

    # 2. Tiga kelas baru Tahap 4 (unk_to_main, self_other, overgen)
    _add("syn_unk_to_main", make_unk_to_main_neg(sent_pos, u_lines, unit_names, rng))
    _add("syn_self_other", make_self_other_neg(sent_pos, unit_names, rng))
    _add("syn_overgen", make_overgen_neg(sent_pos, u_lines, rng))

    # 3. syn_recipient_swap jika masih ada slot < 4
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

    # 4. syn_mode_or_dir
    if len(negs) < 4:
        cand_md = _LT6.flip_thought_to_speech(unit_joined, sent_pos, _U4.TOKO_NAMA, rng)
        if not cand_md and _SD3._RE_SPEECH_TO_THOUGHT.search(sent_pos):
            s_th = re.sub(r"(?<![가-힣])[가-힣]{2,4}(?:에게|한테)\s+", "", sent_pos, count=1)
            s_th = _SD3._RE_SPEECH_TO_THOUGHT.sub("속으로 생각한다.", s_th)
            if s_th != sent_pos:
                cand_md = s_th
        if not cand_md:
            for pat, rep in _SD3._DIR_SWAPS:
                if pat.search(sent_pos):
                    c2 = pat.sub(rep, sent_pos, count=1)
                    if c2 != sent_pos:
                        cand_md = c2
                        break
        _add("syn_mode_or_dir", cand_md)

    # 5. syn_cross_unit (maks 1 dan dikontrol cap)
    if allow_cross and other_gold_sents and len(negs) < 4:
        for _ in range(4):
            if _add("syn_cross_unit", rng.choice(other_gold_sents)):
                break

    return negs[:4]


def main():
    rng = random.Random(20261130)
    df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df["teks"] = df["teks"].astype(str).str.replace("\n", " ")

    train_at_chs, setel_16 = _SD3.verify_all_splits(df)
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_U4.KB_MODEL, "tokenizer.json"))

    R = pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")
    assert OOF_CSV.exists(), f"{OOF_CSV} belum ada!"
    df_oof = pd.read_csv(OOF_CSV, encoding="utf-8-sig").fillna("")

    unit_lines_cache: dict[str, list[str]] = {}
    by_ch_gold: dict[str, dict[int, list[str]]] = {}
    gold_records = []

    for c, g in R.groupby("chapter", sort=False):
        U = adegan.unit_chapter(df[df["chapter"] == c], tok_seg)
        by_ch_gold[c] = {}
        for r in g.itertuples():
            uno = int(r.unit)
            u_df = U[uno - 1]
            assert (u_df.bubble_id.iloc[0], u_df.bubble_id.iloc[-1]) == (r.balon_awal, r.balon_akhir)
            ukey = f"{c}::u{uno}"
            u_lines = _IV6.format_unit_v6_lines(u_df, include_header=True)
            unit_lines_cache[ukey] = u_lines
            gs = _IV6.SPLIT(str(r.ringkasan_ko))
            by_ch_gold[c][uno] = gs
            gold_records.append((c, uno, ukey, u_lines, gs))

    # Lapisan 1 (Emas) & Lapisan 2 (Negatif Sintetik v4 maks 4/positif, penyeimbang cross <= 10%)
    l12_train, l12_val = [], []
    n_cross_tr, n_syn_tr = 0, 0
    for c, uno, ukey, u_lines, gs in gold_records:
        is_val = c in VAL_CHS
        target = l12_val if is_val else l12_train
        sp_tag = "val_syn" if is_val else "syn_train"
        other_gold = [s for u2, ss in by_ch_gold[c].items() if u2 != uno for s in ss]

        for s_pos in gs:
            target.append(
                {
                    "chapter": c,
                    "unit": uno,
                    "unit_key": ukey,
                    "kalimat": s_pos,
                    "y": 1.0,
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
            negs = build_atomic_negs_v4(s_pos, u_lines, other_gold, rng, allow_cross=allow_cross)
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
                        "kalimat": s_neg,
                        "y": 0.0,
                        "penilaian": "Salah",
                        "skor": 0.0,
                        "jenis": "Sintetik",
                        "weight": 1.0 if is_val else 0.80,
                        "layer": "L2_syn",
                        "kind": tag,
                        "split": sp_tag,
                    }
                )

    # Lapisan 3: Pasangan OOF Nyata T5-v6 (w=1.0)
    l3_train, l3_val = [], []
    seen_l3 = set()
    for _, r in df_oof.iterrows():
        c = str(r["chapter"])
        uno = int(r["unit"])
        ukey = f"{c}::u{uno}"
        kal = str(r["kalimat"]).strip()
        if (ukey, kal) in seen_l3:
            continue
        seen_l3.add((ukey, kal))
        assert ukey in unit_lines_cache
        y_val = float(r["y"])
        k_nm = str(r["kind"])
        is_val = c in VAL_CHS
        assert is_val == (r["split"] == "val_oof")
        w_l3 = 0.7 if (not is_val and k_nm == "oof_v5_atrib") else (1.5 if not is_val else 1.0)
        ex = {
            "chapter": c,
            "unit": uno,
            "unit_key": ukey,
            "kalimat": kal,
            "y": y_val,
            "penilaian": "Benar" if y_val >= 0.5 else "Salah",
            "skor": y_val,
            "jenis": k_nm,
            "weight": w_l3,
            "layer": "L3_oof",
            "kind": k_nm,
            "split": "val_oof" if is_val else "oof_train",
        }
        (l3_val if is_val else l3_train).append(ex)

    # Lapisan 4: Kalimat Nyata Terpetakan Unit Eksak (Sebagian=0.45, weight=3.0)
    l4_train, l4_val_uji, _ = _SD3.collect_exact_real_examples(
        df,
        tok_seg,
        train_at_chs,
        setel_16,
        unit_lines_cache,
        sebagian_target=0.45,
        real_train_weight=3.0,
    )

    all_examples = l12_train + l12_val + l3_train + l3_val + l4_train + l4_val_uji
    all_chs_used = {ex["chapter"] for ex in all_examples}
    assert not (all_chs_used & set(REM15)), all_chs_used & set(REM15)
    assert not (all_chs_used & set(CADANGAN8)), all_chs_used & set(CADANGAN8)

    # Precompute indeks jendela premis v6 (280 tok) untuk kedua tokenizer v4
    print(f"Memuat KR-SBERT & tokenizer v4 (max_prem={MAX_PREM_V4} tok)...", flush=True)
    st = SentenceTransformer(ST_NAME, device="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "-1" else "cpu", local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    tok_m2m7 = AutoTokenizer.from_pretrained(MDEB_2M7_ID, use_fast=True)
    tok_bgem3 = AutoTokenizer.from_pretrained(BGE_M3_ID, use_fast=True)

    unit_embs: dict[str, np.ndarray] = {}
    unit_full_m2m7: dict[str, bool] = {}
    unit_full_bgem3: dict[str, bool] = {}
    for ukey, u_lines in unit_lines_cache.items():
        ftxt = "\n".join(u_lines)
        unit_full_m2m7[ukey] = _SD3._tok_len(tok_m2m7, ftxt) <= MAX_PREM_V4
        unit_full_bgem3[ukey] = _SD3._tok_len(tok_bgem3, ftxt) <= MAX_PREM_V4
        if not (unit_full_m2m7[ukey] and unit_full_bgem3[ukey]):
            unit_embs[ukey] = enc(u_lines)

    for ex in all_examples:
        uk = ex["unit_key"]
        u_lines = unit_lines_cache[uk]
        all_idx = list(range(len(u_lines)))
        le = unit_embs.get(uk)
        ex["idx_mdeb2m7"] = all_idx if unit_full_m2m7[uk] else _SD3.select_v6_window_indices(u_lines, ex["kalimat"], enc, tok_m2m7, MAX_PREM_V4, line_embs=le)
        ex["idx_bgem3"] = all_idx if unit_full_bgem3[uk] else _SD3.select_v6_window_indices(u_lines, ex["kalimat"], enc, tok_bgem3, MAX_PREM_V4, line_embs=le)

    # Tambahkan bendera lolos_v5 pada val_uji & val_oof
    tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
    pv5 = _P5.PenyaringV5(tokoh["pembicara"].tolist(), enc)
    ch_ctx_cache = {}
    for ex in all_examples:
        if ex["split"] in ("val_uji", "val_oof"):
            c = ex["chapter"]
            if c not in ch_ctx_cache:
                ch_ctx_cache[c] = pv5.prepare_chapter(df[df["chapter"] == c])
            lo5, al5, va5, _ = pv5.cek_satu_v5(ex["kalimat"], ch_ctx_cache[c])
            ex["lolos_v5"] = bool(lo5)
            ex["alasan_v5"] = al5
            ex["verif_any"] = bool(va5)

    payload = {
        "max_prem_v4": MAX_PREM_V4,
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
    out_json = OUT_DIR / "data_nli_v4.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    df_sum = pd.DataFrame(all_examples)
    print(f"\n=== RINGKASAN DATASET {out_json.name} ===", flush=True)
    for (sp, ly), grp in df_sum.groupby(["split", "layer"]):
        vc_k = grp["kind"].value_counts().to_dict()
        print(f"  split={sp:10s} layer={ly:8s} n={len(grp):5d} ch={grp['chapter'].nunique():3d} y_mean={grp['y'].mean():.3f} w_mean={grp['weight'].mean():.2f} | {vc_k}", flush=True)
    print(f"Tersimpan {out_json} ({out_json.stat().st_size/1e6:.2f} MB). Nol kebocoran ke REM15 & CADANGAN8.", flush=True)


if __name__ == "__main__":
    main()
