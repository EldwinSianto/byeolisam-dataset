"""siapkan_data_nli_v6.py — Tahap 6 Langkah 2:
1. Bangkitkan kandidat 6-beam on-policy T5-v8-Large-DPO pada 171 chapter latih aman -> kandidat_latih_v8.json
2. Tambang hard negative on-policy pasca-DPO (oof_v8_*, weight=1.25) memakai _M3.extract_oof_pairs & PenyaringV6
3. Tambahkan 3 negatif sintetik penutup blind spot Tahap 5: syn_arg_drop, syn_modality_rhet, syn_group_grade
4. Hitung jendela lintas-unit 380 token hanya untuk contoh baru + tandai lolos_v6 pada val_uji & val_oof -> data_nli_v6.json
"""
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
from transformers import AutoTokenizer, PreTrainedTokenizerFast

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_PV6 = _load_mod("_t6_pv6", Path(__file__).resolve().parent / "pipeline_v6.py")
_SD5 = _load_mod("_t6_sd5", ROOT / "evaluasi_manusia/opsi_c_tahap5/siapkan_data_nli_v5.py")
_SD4 = _SD5._SD4
_SD3 = _SD5._SD3
_M3 = _SD5._M3
_IV6 = _PV6._IV6
_U4 = _PV6._U4

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap6")
OUT_DIR.mkdir(parents=True, exist_ok=True)
T5_DIR = Path("evaluasi_manusia/opsi_c_tahap5")
MOD_V8L = Path("model/t5_v8_large_dpo")

MDEB_2M7_ID = _SD5.MDEB_2M7_ID
BGE_M3_ID = _SD5.BGE_M3_ID
ST_NAME = _SD5.ST_NAME
MAX_PREM_V6 = _SD5.MAX_PREM_V5

VAL_CHS = sorted(_SD5.VAL_CHS)
VAL_UJI_10 = list(_SD5.VAL_UJI_10)
TRAIN_UJI_16 = list(_SD5.TRAIN_UJI_16)
REM15 = sorted(_SD5.REM15)
CADANGAN8 = sorted(_SD5.CADANGAN8)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

PERSON_TERMS = sorted(
    set(_U4.TOKO_NAMA) | {"남자친구", "여자친구", "엄마", "아빠", "어머니", "아버지", "오빠", "누나", "언니", "동생"},
    key=len,
    reverse=True,
)
_P_ALT = "|".join(re.escape(x) for x in PERSON_TERMS)
RE_MATRIX_PREF = re.compile(
    r"^([가-힣]{2,4}(?:\s+(?:엄마|아빠))?(?:은|는|이|가)\s+(?:[가-힣]{2,4}(?:\s+(?:엄마|아빠))?(?:에게|한테)\s+)?)"
)
RE_PERSON_EMBED = re.compile(
    rf"(?<![가-힣])((?:[가-힣]{{2,4}}\s+)?(?:{_P_ALT})(?:이|가|의)\s+)"
    r"(?=.{5,}(?:말한다|말했다|생각한다|생각했다|묻는다|물었다|설명한다|회상한다|느낀다|떠올린다|전한다|밝힌다|부탁한다|경고한다|궁금해한다|걱정한다|의심한다)\.$)"
)
RE_BAD_MODIFIER_BEFORE = re.compile(r"(?:자신의|본인의|친한|다른|같은|우리|그|이|저|[가-힣]+(?:하는|하던|한|된|인|할))\s+$")

_MOD_FLIPS = [
    (re.compile(r"는지\s+(?:의문이\s+든다고|궁금해한다|묻는다|생각한다)"), "었다고 말한다"),
    (re.compile(r"할\s+수\s+있는지\s+묻는다\.$"), "하지 못한다고 말한다."),
    (re.compile(r"하겠다고\s+속으로\s+생각한다\.$"), "하겠다고 말한다."),
    (re.compile(r"하지\s+말라고\s+(?:말한다|경고한다|소리친다)\.$"), "하라고 말한다."),
    (re.compile(r"하라고\s+(?:말한다|부탁한다|소리친다)\.$"), "하지 말라고 말한다."),
    (re.compile(r"고\s+속으로\s+(?:후회한다|생각한다|느낀다)\.$"), "고 직접 말한다."),
    (re.compile(r"이유를\s+묻는다\.$"), "이유를 설명한다."),
]

_GROUP_SWAPS = [
    ("후배들", "선배들"),
    ("선배들", "후배들"),
    ("친구들", "후배들"),
    ("아이들", "선배들"),
    ("2학년", "3학년"),
    ("3학년", "2학년"),
    ("1학년", "2학년"),
    ("엄마", "아빠"),
    ("아빠", "엄마"),
    ("남자", "여자"),
    ("여자", "남자"),
    ("형", "동생"),
    ("동생", "형"),
]


def make_arg_drop_neg(sent_pos: str) -> str | None:
    mp = RE_MATRIX_PREF.match(sent_pos)
    if not mp:
        return None
    pref = mp.group(1)
    rest = sent_pos[len(pref) :]
    m = RE_PERSON_EMBED.search(rest)
    if not m:
        return None
    before = rest[: m.start()]
    if RE_BAD_MODIFIER_BEFORE.search(before):
        return None
    cand = re.sub(r"\s+", " ", pref + before + rest[m.end() :]).strip()
    return cand if len(cand) >= 14 and cand != sent_pos else None


def make_modality_rhet_neg(sent_pos: str) -> str | None:
    for pat, rep in _MOD_FLIPS:
        if pat.search(sent_pos):
            cand = pat.sub(rep, sent_pos, count=1)
            if cand != sent_pos:
                return cand
    return None


def make_group_grade_neg(sent_pos: str) -> str | None:
    mp = RE_MATRIX_PREF.match(sent_pos)
    start = mp.end() if mp else 0
    rest = sent_pos[start:]
    for a, b in _GROUP_SWAPS:
        if re.search(rf"(?<![가-힣]){re.escape(a)}(?=(?:은|는|이|가|을|를|의|에게|한테|과|와|랑|도|\s))", rest):
            rep_rest = _U4.replace_names_with_particles(rest, {a: b})
            cand = sent_pos[:start] + rep_rest
            if cand != sent_pos:
                return cand
    return None


def main():
    t0 = time.time()
    rng = random.Random(20261206)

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

    # 1. Generasi on-policy 6-beam T5-v8-Large-DPO pada 916 unit latih aman
    k8_p = OUT_DIR / "kandidat_latih_v8.json"
    if k8_p.exists():
        kand_v8 = json.loads(k8_p.read_text(encoding="utf-8"))
        assert len(kand_v8) == len(kand_v7) and not ({x["chapter"] for x in kand_v8} & forbidden)
        print(f"Memuat cache {k8_p} ({len(kand_v8)} unit).", flush=True)
    else:
        beams_v8 = _SD5.generate_beams_batched(MOD_V8L, [x["x_v6"] for x in kand_v7], num_beams=6, num_ret=6, max_length=96, init_bs=8)
        kand_v8 = []
        for rec, bm in zip(kand_v7, beams_v8):
            kand_v8.append(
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
        k8_p.write_text(json.dumps(kand_v8, ensure_ascii=False), encoding="utf-8")
        print(f"Tersimpan {k8_p} ({k8_p.stat().st_size / 1e6:.2f} MB).", flush=True)

    # Muat dialog & PenyaringV6
    df_dlg = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df_dlg["teks"] = df_dlg["teks"].astype(str).str.replace("\n", " ")
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_U4.KB_MODEL, "tokenizer.json"))
    tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")

    st = SentenceTransformer(ST_NAME, device=DEV, local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    pv6 = _PV6.PenyaringV6(tokoh["pembicara"].tolist(), enc)

    relevant_chs = sorted(safe_train_chs | set(VAL_CHS) | set(VAL_UJI_10))
    u_df_lookup: dict[tuple[str, int], pd.DataFrame] = {}
    ch_ctx_cache: dict[str, dict] = {}
    for c in relevant_chs:
        d_ch = df_dlg[df_dlg["chapter"] == c]
        ch_ctx_cache[c] = pv6.prepare_chapter(d_ch)
        U = adegan.unit_chapter(d_ch, tok_seg)
        for ui, u_df in enumerate(U, 1):
            u_df_lookup[(c, ui)] = u_df

    # 2. Tambang hard negative on-policy T5-v8-Large-DPO -> L3_oof
    seen_l3 = {(ex["unit_key"], ex["kalimat"].strip()) for ex in base_examples if ex["layer"] == "L3_oof"}
    recs_for_m3 = [
        {
            "chapter": x["chapter"],
            "unit": int(x["unit"]),
            "split": "train_oof",
            "fold": -1,
            "gold_sents": x["gold"],
            "beams": x["beams"],
        }
        for x in kand_v8
        if x.get("gold")
    ]
    df_oof_v8 = _M3.extract_oof_pairs(recs_for_m3, df_dlg, tok_seg, st, pv6)
    new_examples: list[dict] = []
    v8_added = 0

    for _, r in df_oof_v8.iterrows():
        if float(r["y"]) >= 0.5 or v8_added >= 1500:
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
        k_v8 = f"oof_v8_{k_raw[4:]}" if k_raw.startswith("oof_") else f"oof_v8_{k_raw}"
        new_examples.append(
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
                "jenis": k_v8,
                "weight": 1.25,
                "layer": "L3_oof",
                "kind": k_v8,
                "split": "oof_train",
            }
        )
        v8_added += 1

    # Kegagalan PenyaringV6 pada unit tak ber-gold (setel_16 & TRAIN_UJI_16) + kegagalan v6 ekstra di unit ber-gold
    for rec in kand_v8:
        if v8_added >= 1500:
            break
        c = rec["chapter"]
        assert c in safe_train_chs
        uno = int(rec["unit"])
        ukey = rec["unit_key"]
        u_df = u_df_lookup[(c, uno)]
        has_gold = bool(rec.get("gold"))
        target_prefixes = ("atribusi:", "bad_subj:", "speech_mismatch:", "thought_mismatch:") if not has_gold else ("speech_mismatch:", "thought_mismatch:")
        for bm in rec["beams"]:
            for s in bm:
                s_cl = str(s).strip()
                if len(s_cl) < 10 or (ukey, s_cl) in seen_l3:
                    continue
                lo6, al6, _, _ = pv6.cek_satu_v6(s_cl, ch_ctx_cache[c], u_df=u_df)
                if not lo6 and al6.startswith(target_prefixes):
                    seen_l3.add((ukey, s_cl))
                    tag_nm = f"oof_v8_{al6.split(':', 1)[0]}"
                    new_examples.append(
                        {
                            "chapter": c,
                            "unit": uno,
                            "unit_key": ukey,
                            "prev_unit_key": rec.get("prev_unit_key", ""),
                            "kalimat": s_cl,
                            "y": 0.0,
                            "y3": [1.0, 0.0, 0.0],
                            "penilaian": "Salah",
                            "skor": 0.0,
                            "jenis": tag_nm,
                            "weight": 1.25,
                            "layer": "L3_oof",
                            "kind": tag_nm,
                            "split": "oof_train",
                        }
                    )
                    v8_added += 1
                    if v8_added >= 1500:
                        break
            if v8_added >= 1500:
                break

    print(f"On-policy T5-v8-Large-DPO hard negatives ditambahkan ke L3_oof: +{v8_added}", flush=True)

    # 3. Tambahkan 3 negatif sintetik penutup blind spot Tahap 5 (syn_arg_drop, syn_modality_rhet, syn_group_grade)
    seen_all_uk = {(ex["unit_key"], ex["kalimat"].strip()) for ex in (base_examples + new_examples)}
    R_at = pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")
    syn_added = {"syn_arg_drop": 0, "syn_modality_rhet": 0, "syn_group_grade": 0}
    val_syn_added = {"syn_arg_drop": 0, "syn_modality_rhet": 0, "syn_group_grade": 0}

    for r in R_at.itertuples():
        c = str(r.chapter)
        uno = int(r.unit)
        ukey = f"{c}::u{uno}"
        p_ukey = f"{c}::u{uno - 1}" if uno > 1 else ""
        is_val = c in set(VAL_CHS)
        sp_tag = "val_syn" if is_val else "syn_train"
        w_syn = 1.0 if is_val else 0.85

        for si, s_pos in enumerate(_IV6.SPLIT(str(r.ringkasan_ko))):
            # Urutan prioritas bergilir agar seimbang bila >2 kandidat cocok, tetap memprioritaskan arg_drop
            cands = [
                ("syn_arg_drop", make_arg_drop_neg(s_pos)),
                ("syn_group_grade", make_group_grade_neg(s_pos)),
                ("syn_modality_rhet", make_modality_rhet_neg(s_pos)),
            ]
            if si % 2 == 1:
                cands = [cands[0], cands[2], cands[1]]
            picked_for_s = 0
            for k_tag, s_neg in cands:
                if picked_for_s >= 2:
                    break
                if not s_neg or s_neg == s_pos or (ukey, s_neg) in seen_all_uk:
                    continue
                seen_all_uk.add((ukey, s_neg))
                new_examples.append(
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
                        "weight": w_syn,
                        "layer": "L2_syn",
                        "kind": k_tag,
                        "split": sp_tag,
                    }
                )
                picked_for_s += 1
                if is_val:
                    val_syn_added[k_tag] += 1
                else:
                    syn_added[k_tag] += 1

    print(f"Negatif sintetik Tahap 6 train: {syn_added} | val_syn: {val_syn_added}", flush=True)

    # 4. Hitung jendela lintas-unit 380 token HANYA untuk new_examples
    print(f"Menghitung idx_mdeb2m7_cu & idx_bgem3_cu untuk {len(new_examples)} contoh baru...", flush=True)
    tok_m2m7 = AutoTokenizer.from_pretrained(MDEB_2M7_ID, use_fast=True)
    tok_bgem3 = AutoTokenizer.from_pretrained(BGE_M3_ID, use_fast=True)
    emb_cache: dict[str, np.ndarray] = {}

    for ex in new_examples:
        uk_cur = ex["unit_key"]
        uk_prev = ex.get("prev_unit_key", "")
        u_cur = units_map[uk_cur]
        u_prev = units_map.get(uk_prev) if uk_prev else None
        if uk_cur not in emb_cache:
            emb_cache[uk_cur] = enc(u_cur)
        if uk_prev and u_prev is not None and uk_prev not in emb_cache:
            emb_cache[uk_prev] = enc(u_prev)
        pm_prev, pm_cur = _SD5.select_cross_unit_indices(
            u_prev, u_cur, ex["kalimat"], enc, tok_m2m7, max_prem_toks=MAX_PREM_V6, prev_embs=emb_cache.get(uk_prev), cur_embs=emb_cache[uk_cur]
        )
        pb_prev, pb_cur = _SD5.select_cross_unit_indices(
            u_prev, u_cur, ex["kalimat"], enc, tok_bgem3, max_prem_toks=MAX_PREM_V6, prev_embs=emb_cache.get(uk_prev), cur_embs=emb_cache[uk_cur]
        )
        ex["idx_mdeb2m7_cu"] = [pm_prev, pm_cur]
        ex["idx_bgem3_cu"] = [pb_prev, pb_cur]

    all_examples = base_examples + new_examples
    all_chs_used = {ex["chapter"] for ex in all_examples}
    assert not (all_chs_used & set(REM15)), all_chs_used & set(REM15)
    assert not (all_chs_used & set(CADANGAN8)), all_chs_used & set(CADANGAN8)

    # 5. Tandai lolos_v6 pada val_uji & val_oof
    n_v6_uji = 0
    for ex in all_examples:
        if ex["split"] in ("val_uji", "val_oof"):
            c = ex["chapter"]
            uno = int(ex["unit"])
            lo6, al6, va6, _ = pv6.cek_satu_v6(ex["kalimat"], ch_ctx_cache[c], u_df=u_df_lookup[(c, uno)])
            ex["lolos_v6"] = bool(lo6)
            ex["alasan_v6"] = al6
            ex["verif_any_v6"] = bool(va6)
            if ex["split"] == "val_uji" and lo6:
                n_v6_uji += 1

    payload = {
        "max_prem_v6": MAX_PREM_V6,
        "max_prev_v6": _SD5.MAX_PREV_V5,
        "splits": sp_meta,
        "units": units_map,
        "examples": all_examples,
    }
    out_json = OUT_DIR / "data_nli_v6.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    df_sum = pd.DataFrame(all_examples)
    print(f"\n=== RINGKASAN DATASET {out_json.name} ===", flush=True)
    for (sp, ly), grp in df_sum.groupby(["split", "layer"]):
        vc_k = grp["kind"].value_counts().to_dict()
        print(f"  split={sp:10s} layer={ly:8s} n={len(grp):5d} ch={grp['chapter'].nunique():3d} y_mean={grp['y'].mean():.3f} w_mean={grp['weight'].mean():.2f} | {vc_k}", flush=True)
    n_train_tot = int(df_sum["split"].isin(["syn_train", "oof_train", "real_train"]).sum())
    print(f"Total train={n_train_tot}, baru=+{len(new_examples)}, val_uji_lolos_v5={sum(1 for e in all_examples if e['split']=='val_uji' and e.get('lolos_v5'))}, val_uji_lolos_v6={n_v6_uji}. Waktu {time.time()-t0:.1f}s.", flush=True)

    del st
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
