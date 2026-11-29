"""siapkan_data_nli_v3.py — Tahap 3 Langkah 2: Bangun premis input_v6 + 4 lapisan dataset terpetakan unit eksak untuk Manhwa-NLI v3."""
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


_IV6 = _load_mod("_nli3_iv6", ROOT / "evaluasi_manusia/opsi_c_data/input_v6.py")
_P5 = _load_mod("_nli3_p5", ROOT / "evaluasi_manusia/uji_opsi_a_15ch/pipeline_v5.py")
_M3 = _load_mod("_nli3_m3", Path(__file__).resolve().parent / "mine_oof_t5_v6.py")
_LT6 = _load_mod("_nli3_lt6", ROOT / "evaluasi_manusia/opsi_c_tahap2/latih_t5_v6.py")
_U4 = _IV6._U4

OUT_DIR = Path("evaluasi_manusia/opsi_c_tahap3")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ST_NAME = "snunlp/KR-SBERT-V40K-klueNLI-augSTS"

VAL_CHS = sorted(_U4.VAL_CHS)
VAL_UJI_10 = ["ch030", "ch058", "ch073", "ch084", "ch102", "ch130", "ch143", "ch160", "ch185", "ch210"]
TRAIN_UJI_16 = ["ch020", "ch040", "ch050", "ch063", "ch068", "ch076", "ch080", "ch087", "ch092", "ch112", "ch122", "ch135", "ch139", "ch150", "ch170", "ch195"]
REM15 = sorted(["ch146", "ch164", "ch169", "ch171", "ch173", "ch176", "ch182", "ch184", "ch189", "ch191", "ch196", "ch203", "ch207", "ch211", "ch216"])
CADANGAN8 = sorted(["ch158", "ch165", "ch172", "ch177", "ch181", "ch188", "ch204", "ch208"])

MAX_PREM_ROB = 440
MAX_PREM_DEB = 560
MAX_PREM_FOC_ROB = 260
MAX_PREM_FOC_DEB = 280

_DIR_SWAPS = [
    (re.compile(r"전화를\s+건다"), "전화를 받는다"),
    (re.compile(r"전화를\s+걸었다"), "전화를 받았다"),
    (re.compile(r"전화를\s+받는다"), "전화를 건다"),
    (re.compile(r"전화를\s+받았다"), "전화를 걸었다"),
    (re.compile(r"달라고\s+부탁한다"), "주겠다고 한다"),
    (re.compile(r"달라고\s+부탁했다"), "주겠다고 했다"),
    (re.compile(r"주겠다고\s+한다"), "달라고 부탁한다"),
    (re.compile(r"빌려\s*달라고\s+한다"), "빌려주겠다고 한다"),
    (re.compile(r"물어본다\.$"), "대답한다."),
    (re.compile(r"묻는다\.$"), "답한다."),
    (re.compile(r"답한다\.$"), "묻는다."),
]
_RE_SPEECH_TO_THOUGHT = re.compile(r"(?:말한다|말했다|이야기한다|이야기했다)\.$")


def verify_all_splits(df_dialog: pd.DataFrame) -> tuple[set[str], set[str]]:
    R = pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")
    met = pd.read_csv("ringkasan/metrik.csv", encoding="utf-8-sig")
    setel_16 = sorted(met[met["set"] == "setel"]["nama"].unique().tolist())
    uji_26 = sorted(met[met["set"] == "uji"]["nama"].unique().tolist())
    train_at = sorted(set(R["chapter"].unique()) - set(VAL_CHS))

    assert len(train_at) == 139 and len(VAL_CHS) == 12
    assert len(setel_16) == 16 and len(uji_26) == 26
    assert sorted(TRAIN_UJI_16 + VAL_UJI_10) == uji_26
    assert len(REM15) == 15 and len(CADANGAN8) == 8

    groups = [
        set(train_at),
        set(VAL_CHS),
        set(setel_16),
        set(TRAIN_UJI_16),
        set(VAL_UJI_10),
        set(REM15),
        set(CADANGAN8),
    ]
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            assert not (groups[i] & groups[j]), f"Split overlap: {i} & {j}: {groups[i] & groups[j]}"
    assert set(setel_16) <= _U4.DILARANG and _U4.DILARANG <= (set(setel_16) | set(REM15))
    assert not (set(train_at) & _U4.DILARANG)
    all_dialog_chs = set(df_dialog["chapter"].unique())
    for g in groups:
        assert g <= all_dialog_chs
    return set(train_at), set(setel_16)


def _tok_len(tok, txt: str) -> int:
    return len(tok(txt, truncation=False, add_special_tokens=False)["input_ids"])


def select_v6_window_indices(
    u_lines: list[str],
    hyp: str,
    enc,
    tok,
    max_prem_toks: int,
    line_embs: np.ndarray | None = None,
) -> list[int]:
    """Pilih indeks u_lines sehingga panjang token <= max_prem_toks dengan mempertahankan [등장:] & jendela dialog kontigu."""
    if not u_lines:
        return []
    if _tok_len(tok, "\n".join(u_lines)) <= max_prem_toks:
        return list(range(len(u_lines)))

    has_hdr = u_lines[0].startswith("[등장:")
    start_c = 1 if has_hdr else 0
    picked: set[int] = {0} if has_hdr else set()

    line_lens = [_tok_len(tok, ln) + 1 for ln in u_lines]
    used_toks = line_lens[0] if has_hdr else 0

    if line_embs is None:
        line_embs = enc(u_lines)
    e_h = enc([hyp])[0]
    hyp_names = set(_U4.extract_names_in_text(hyp, _U4.TOKO_NAMA))

    scores = np.full(len(u_lines), -1e9, dtype=float)
    for i in range(start_c, len(u_lines)):
        if u_lines[i] == "---":
            continue
        ln_names = set(_U4.extract_names_in_text(u_lines[i], _U4.TOKO_NAMA))
        ov = (len(ln_names & hyp_names) / max(1, len(hyp_names))) if hyp_names else 0.0
        scores[i] = float(line_embs[i] @ e_h) + 0.10 * ov

    order = [int(i) for i in np.argsort(-scores) if scores[i] > -1e8]
    if not order:
        for i in range(start_c, len(u_lines)):
            if used_toks + line_lens[i] <= max_prem_toks:
                picked.add(i)
                used_toks += line_lens[i]
        return sorted(picked)

    def _try_add(idx: int, cap: int) -> bool:
        nonlocal used_toks
        if idx in picked or idx < start_c or idx >= len(u_lines):
            return False
        if used_toks + line_lens[idx] <= cap:
            picked.add(idx)
            used_toks += line_lens[idx]
            return True
        return False

    # Fasa 1: jendela kontigu di sekitar seed terbaik (sisakan ruang bila ada seed terpisah)
    seeds = order[: min(3, len(order))]
    s0 = seeds[0]
    has_distant_seed = any(abs(s - s0) >= 4 for s in seeds[1:])
    cap_p1 = int(max_prem_toks * 0.72) if has_distant_seed else max_prem_toks
    _try_add(s0, max_prem_toks)
    lo, hi = s0 - 1, s0 + 1
    while lo >= start_c or hi < len(u_lines):
        added = False
        if lo >= start_c and _try_add(lo, cap_p1):
            added = True
        lo -= 1
        if hi < len(u_lines) and _try_add(hi, cap_p1):
            added = True
        hi += 1
        if not added:
            break

    # Fasa 2: tambah konteks sempit di sekitar seed ke-2 dan ke-3 yang belum tercakup
    for s in seeds[1:]:
        if s in picked:
            continue
        _try_add(s, max_prem_toks)
        for d in (1, 2):
            _try_add(s - d, max_prem_toks)
            _try_add(s + d, max_prem_toks)

    # Fasa 3: isi sisa anggaran di sekitar jendela utama
    lo2, hi2 = s0 - 1, s0 + 1
    for _ in range(len(u_lines)):
        progressed = False
        if lo2 >= start_c:
            if lo2 not in picked and _try_add(lo2, max_prem_toks):
                progressed = True
            elif lo2 in picked:
                progressed = True
            lo2 -= 1
        if hi2 < len(u_lines):
            if hi2 not in picked and _try_add(hi2, max_prem_toks):
                progressed = True
            elif hi2 in picked:
                progressed = True
            hi2 += 1
        if not progressed and lo2 < start_c and hi2 >= len(u_lines):
            break

    idx_sorted = sorted(picked)
    # Bersihkan pemisah '---' berlebih di tepi/berurutan
    cleaned: list[int] = []
    for idx in idx_sorted:
        if u_lines[idx] == "---":
            if not cleaned or u_lines[cleaned[-1]] == "---" or (has_hdr and len(cleaned) == 1):
                continue
        cleaned.append(idx)
    while cleaned and u_lines[cleaned[-1]] == "---":
        cleaned.pop()
    return cleaned


def build_v6_premise(
    u_lines: list[str],
    hyp: str,
    enc,
    tok,
    max_prem_toks: int,
    line_embs: np.ndarray | None = None,
) -> str:
    idx = select_v6_window_indices(u_lines, hyp, enc, tok, max_prem_toks, line_embs=line_embs)
    return "\n".join(u_lines[j] for j in idx)


def build_atomic_negs_v3(
    sent_pos: str,
    u_lines: list[str],
    other_gold_sents: list[str],
    rng: random.Random,
    allow_cross: bool = True,
) -> list[tuple[str, str]]:
    """Negatif sintetik atomik bersih (maks 4/positif), fokus pada Tokoh tertukar/arah/일행/mode tanpa klise 말하지 않는다."""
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

    # 1. syn_actor_swap: tukar subj <-> recip, atau ganti subj/nama dengan aktor unit lain
    cand_as = None
    if sig["subj"] in _U4.TOKO_SET and sig["recip"] in _U4.TOKO_SET and sig["subj"] != sig["recip"]:
        cand_as = _U4.replace_names_with_particles(sent_pos, {sig["subj"]: sig["recip"], sig["recip"]: sig["subj"]})
    elif sent_names:
        a = sig["subj"] if sig["subj"] in sent_names else sent_names[0]
        alt_u = [n for n in unit_names if n not in sent_names]
        if not alt_u:
            alt_u = [n for n in unit_names if n != a]
        if alt_u:
            same_bat = [b for b in alt_u if _U4.has_batchim(b[-1]) == _U4.has_batchim(a[-1])]
            b = rng.choice(same_bat if same_bat else alt_u)
            cand_as = _U4.replace_names_with_particles(sent_pos, {a: b})
        elif "누군가" in unit_joined:
            cand_as = _U4.replace_names_with_particles(sent_pos, {a: "누군가"})
    elif "누군가" in sent_pos and unit_names:
        cand_as = _U4.replace_names_with_particles(sent_pos, {"누군가": rng.choice(unit_names)})
    if not _add("syn_actor_swap", cand_as) and sent_names:
        a = sent_names[0]
        alt_g = [n for n in _U4.TOKO_NAMA[:16] if n != a and _U4.has_batchim(n[-1]) == _U4.has_batchim(a[-1])]
        if alt_g:
            _add("syn_actor_swap", _U4.replace_names_with_particles(sent_pos, {a: rng.choice(alt_g)}))

    # 2. syn_recipient_swap: ganti penerima B에게 -> C에게 / 자신에게 / B를
    cand_rs = None
    if sig["recip"] in _U4.TOKO_SET:
        b = sig["recip"]
        pool_c = [n for n in unit_names if n != b and n != sig["subj"]]
        if pool_c and rng.random() < 0.70:
            cand_rs = _U4.replace_names_with_particles(sent_pos, {b: rng.choice(pool_c)})
        elif rng.random() < 0.65:
            cand_rs = re.sub(rf"(?<![가-힣]){re.escape(b)}(?:에게|한테)", "자신에게", sent_pos, count=1)
        else:
            cand_rs = _U4.swap_direction(sent_pos, unit_names, _U4.TOKO_NAMA, rng)
    elif len(sent_names) >= 2:
        a, b = sent_names[0], sent_names[1]
        cand_rs = _U4.replace_names_with_particles(sent_pos, {a: b, b: a})
    _add("syn_recipient_swap", cand_rs)

    # 3. syn_reflexive_or_group: B의->자신의 / 아빠·엄마->부모님 / A은->A 일행은 / 하라고<->하지 말라고
    cand_rg = None
    m_pos = re.search(rf"(?<![가-힣])({'|'.join(map(re.escape, _U4.TOKO_NAMA))})의\s", sent_pos)
    if m_pos and rng.random() < 0.60:
        cand_rg = sent_pos[: m_pos.start()] + "자신의 " + sent_pos[m_pos.end() :]
    elif re.search(r"[가-힣]{2,4}\s+(?:아빠|엄마)(?:은|는|이|가|의)", sent_pos):
        cand_rg = re.sub(r"[가-힣]{2,4}\s+(?:아빠|엄마)(?=(?:은|는|이|가|의))", "부모님", sent_pos, count=1)
    elif "일행" not in sent_pos and sig["subj"] in _U4.TOKO_SET and rng.random() < 0.50:
        a = sig["subj"]
        cand_rg = re.sub(rf"^{re.escape(a)}(?:은|는|이|가)\s", f"{a} 일행은 ", sent_pos, count=1)
    if not _add("syn_reflexive_or_group", cand_rg):
        if "일행" not in sent_pos and sig["subj"] in _U4.TOKO_SET:
            _add("syn_reflexive_or_group", re.sub(rf"^{re.escape(sig['subj'])}(?:은|는|이|가)\s", f"{sig['subj']} 일행은 ", sent_pos, count=1))

    # 4. syn_mode_or_dir: thought<->speech atau pembalikan arah/mood alami
    cand_md = _LT6.flip_thought_to_speech(unit_joined, sent_pos, _U4.TOKO_NAMA, rng)
    if not cand_md and _RE_SPEECH_TO_THOUGHT.search(sent_pos):
        s_th = re.sub(r"(?<![가-힣])[가-힣]{2,4}(?:에게|한테)\s+", "", sent_pos, count=1)
        s_th = _RE_SPEECH_TO_THOUGHT.sub("속으로 생각한다.", s_th)
        if s_th != sent_pos:
            cand_md = s_th
    if not cand_md:
        for pat, rep in _DIR_SWAPS:
            if pat.search(sent_pos):
                c2 = pat.sub(rep, sent_pos, count=1)
                if c2 != sent_pos:
                    cand_md = c2
                    break
    if not cand_md:
        cand_md = _U4.flip_mood(sent_pos)
    _add("syn_mode_or_dir", cand_md)

    # 5. syn_cross_unit (dibatasi <= 20% total negatif oleh caller, atau sebagai pengisi jika slot < 3)
    if allow_cross and other_gold_sents and len(negs) < 4:
        for _ in range(5):
            if _add("syn_cross_unit", rng.choice(other_gold_sents)):
                break

    return negs[:4]


def _iter_beam_sents(b):
    if isinstance(b, str):
        for s in _U4.SPLIT(b):
            yield s
    elif isinstance(b, list):
        for x in b:
            yield from _iter_beam_sents(x)


def collect_exact_real_examples(
    df_dialog: pd.DataFrame,
    tok_seg,
    train_at_chs: set[str],
    setel_chs: set[str],
    unit_lines_cache: dict[str, list[str]],
    sebagian_target: float = 0.25,
    real_train_weight: float = 2.0,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Kumpulkan Lapisan 4 terpetakan unit eksak (bc4, bc3, resmi26) menjadi real_train (setel+train_uji) & val_uji."""
    configs = [
        ("bc4", "evaluasi_manusia/uji_latih_terbaik_v4/buta_bc4/kalimat_dinilai_v4.csv", "evaluasi_manusia/uji_latih_terbaik_v4/kandidat_16ch_v4.json", ["beams_s0", "beams_s1"]),
        ("bc3", "evaluasi_manusia/uji_latih_terbaik_v3/buta_bc3/kalimat_dinilai_v3.csv", "evaluasi_manusia/uji_latih_terbaik_v3/kandidat_16ch_v3.json", ["beams_t5b", "beams_t5L"]),
        ("resmi26", "evaluasi_manusia/uji_resmi_26ch/buta_resmi/kalimat_dinilai_26ch.csv", "evaluasi_manusia/uji_resmi_26ch/kandidat_26ch.json", ["beams_t5b", "beams_t5L"]),
    ]
    strip_fn = lambda s: _U4._norm_cmp(_U4.bersihkan_kalimat_keluaran(s))
    y_map = {"Benar": 1.0, "Sebagian salah": float(sebagian_target), "Salah": 0.0, "Tak bermakna": 0.0}

    seen_keys: set[tuple[str, str]] = set()
    real_train, val_uji, real_diag = [], [], []

    for nm, csv_p, json_p, beam_keys in configs:
        d_csv = pd.read_csv(csv_p, encoding="utf-8-sig").fillna("")
        kand = json.loads(Path(json_p).read_text(encoding="utf-8"))

        # Pastikan cache input_v6 unit sudah terbangun untuk semua chapter yang muncul
        lut: dict[tuple[str, str], set[int]] = {}
        for c, ulist in kand.items():
            assert c not in set(REM15) and c not in set(CADANGAN8) and c not in train_at_chs and c not in set(VAL_CHS)
            U_ch = adegan.unit_chapter(df_dialog[df_dialog["chapter"] == c], tok_seg)
            assert len(ulist) == len(U_ch), (nm, c, len(ulist), len(U_ch))
            for ui, u_df in enumerate(U_ch):
                ukey = f"{c}::u{ui + 1}"
                if ukey not in unit_lines_cache:
                    unit_lines_cache[ukey] = _IV6.format_unit_v6_lines(u_df, include_header=True)
            for ui, urec in enumerate(ulist):
                cands = []
                for bk in beam_keys:
                    cands.extend(_iter_beam_sents(urec.get(bk, [])))
                if "b0_v3" in urec:
                    cands.extend(_iter_beam_sents(urec["b0_v3"]))
                for s in cands:
                    sc = _U4.bersihkan_kalimat_keluaran(s)
                    if not sc:
                        continue
                    lut.setdefault((c, strip_fn(sc)), set()).add(ui)
                    for sv in _U4.salvage_clauses(sc, _U4.TOKO_SET):
                        lut.setdefault((c, strip_fn(sv)), set()).add(ui)

        for _, r in d_csv.iterrows():
            if nm == "resmi26" and int(r.get("is_anchor", 0)) == 1:
                continue
            c = str(r["chapter"])
            verd = str(r["penilaian"])
            if verd not in y_map:
                continue
            kal = str(r["kalimat"]).strip()
            nc = strip_fn(kal)
            if (c, nc) in seen_keys:
                continue
            us = lut.get((c, nc), set())
            if len(us) != 1:
                continue
            seen_keys.add((c, nc))
            ui = next(iter(us))
            ukey = f"{c}::u{ui + 1}"

            if c in VAL_UJI_10:
                sp = "val_uji"
                w = 1.0
            elif c in set(TRAIN_UJI_16) or c in setel_chs:
                sp = "real_train"
                w = float(real_train_weight)
            else:
                raise AssertionError(f"Chapter tak dikenal pada {nm}: {c}")

            ex = {
                "chapter": c,
                "unit": ui + 1,
                "unit_key": ukey,
                "kalimat": kal,
                "y": float(y_map[verd]),
                "penilaian": verd,
                "skor": float(r["skor"]),
                "jenis": str(r.get("jenis", "")),
                "weight": float(w),
                "layer": "L4_real",
                "kind": f"real_{nm}",
                "split": sp,
            }
            if sp == "val_uji":
                val_uji.append(ex)
            else:
                real_train.append(ex)
            real_diag.append(ex)

    return real_train, val_uji, real_diag


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--focused", action="store_true", help="Bangun data_nli_v3_focused.json (260/280-tok, Sebagian=0.50, rebalance L2/L3/L4)")
    args = ap.parse_args()
    focused = bool(args.focused)

    rng = random.Random(20261129)
    df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df["teks"] = df["teks"].astype(str).str.replace("\n", " ")

    train_at_chs, setel_16 = verify_all_splits(df)
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_U4.KB_MODEL, "tokenizer.json"))

    R = pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")
    oof_csv = OUT_DIR / "mined_oof_pairs.csv"
    assert oof_csv.exists(), f"{oof_csv} belum ada — jalankan Langkah 1 dahulu!"
    df_oof = pd.read_csv(oof_csv, encoding="utf-8-sig").fillna("")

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

    # Bangun Lapisan 1 (Emas Atomik) & Lapisan 2 (Negatif Sintetik Atomik Bersih)
    l12_train, l12_val = [], []
    n_cross_tr, n_syn_tr = 0, 0
    cross_cap = 0.10 if focused else 0.20
    syn_wt = 0.8 if focused else 1.0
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
            allow_cross = True if is_val else (n_cross_tr / max(1, n_syn_tr) < cross_cap)
            negs = build_atomic_negs_v3(s_pos, u_lines, other_gold, rng, allow_cross=allow_cross)
            if focused and not is_val and len(negs) > 2:
                # Ambil maks 2 sintetik tersulit: prioritaskan actor_swap/recipient_swap + 1 variasi keras
                prio = [x for x in negs if x[0] in ("syn_actor_swap", "syn_recipient_swap")]
                rest = [x for x in negs if x[0] not in ("syn_actor_swap", "syn_recipient_swap", "syn_cross_unit")]
                cross = [x for x in negs if x[0] == "syn_cross_unit"]
                chosen = []
                if prio:
                    chosen.append(prio[0])
                others = prio[1:] + rest
                rng.shuffle(others)
                if others and len(chosen) < 2:
                    chosen.append(others[0])
                for cx in cross:
                    if len(chosen) < 2 and (n_cross_tr / max(1, n_syn_tr) < cross_cap):
                        chosen.append(cx)
                negs = chosen[:2]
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
                        "weight": 1.0 if is_val else syn_wt,
                        "layer": "L2_syn",
                        "kind": tag,
                        "split": sp_tag,
                    }
                )

    # Lapisan 3: Pasangan OOF Nyata T5-v6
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
        if focused and not is_val:
            if k_nm == "oof_v5_atrib":
                w_l3 = 0.5
            elif y_val >= 0.5:
                w_l3 = 1.5
            else:
                w_l3 = 2.5
        else:
            w_l3 = 1.2 if y_val >= 0.5 else 1.5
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

    # Lapisan 4: Kalimat Nyata Terpetakan Unit Eksak (bc4, bc3, resmi26)
    l4_train, l4_val_uji, _ = collect_exact_real_examples(
        df,
        tok_seg,
        train_at_chs,
        setel_16,
        unit_lines_cache,
        sebagian_target=0.50 if focused else 0.25,
        real_train_weight=3.0 if focused else 2.0,
    )

    all_examples = l12_train + l12_val + l3_train + l3_val + l4_train + l4_val_uji
    all_chs_used = {ex["chapter"] for ex in all_examples}
    assert not (all_chs_used & set(REM15)), all_chs_used & set(REM15)
    assert not (all_chs_used & set(CADANGAN8)), all_chs_used & set(CADANGAN8)

    # Precompute indeks jendela premis v6
    lim_r = MAX_PREM_FOC_ROB if focused else MAX_PREM_ROB
    lim_d = MAX_PREM_FOC_DEB if focused else MAX_PREM_DEB
    print(f"Memuat KR-SBERT & tokenizer untuk pemilihan jendela premis v6 (focused={focused}, RoBERTa={lim_r}, mDeBERTa={lim_d})...", flush=True)
    st = SentenceTransformer(ST_NAME, device="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "-1" else "cpu", local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    tok_rob = AutoTokenizer.from_pretrained(_U4.NLI_ROBERTA_MODEL, local_files_only=True)
    tok_deb = AutoTokenizer.from_pretrained(_U4.NLI_MDEBERTA_MODEL, local_files_only=True)

    unit_embs: dict[str, np.ndarray] = {}
    unit_full_rob: dict[str, bool] = {}
    unit_full_deb: dict[str, bool] = {}
    for ukey, u_lines in unit_lines_cache.items():
        ftxt = "\n".join(u_lines)
        unit_full_rob[ukey] = _tok_len(tok_rob, ftxt) <= lim_r
        unit_full_deb[ukey] = _tok_len(tok_deb, ftxt) <= lim_d
        if not (unit_full_rob[ukey] and unit_full_deb[ukey]):
            unit_embs[ukey] = enc(u_lines)

    need_hyp_idx = [i for i, ex in enumerate(all_examples) if not (unit_full_rob[ex["unit_key"]] and unit_full_deb[ex["unit_key"]])]
    print(f"Total contoh={len(all_examples)} | unit utuh tanpa potong={len(all_examples)-len(need_hyp_idx)} | perlu jendela={len(need_hyp_idx)}", flush=True)
    k_r = "idx_foc" if focused else "idx_rob"
    k_d = "idx_foc_deb" if focused else "idx_deb"
    for ex in all_examples:
        uk = ex["unit_key"]
        u_lines = unit_lines_cache[uk]
        all_idx = list(range(len(u_lines)))
        le = unit_embs.get(uk)
        ex[k_r] = all_idx if unit_full_rob[uk] else select_v6_window_indices(u_lines, ex["kalimat"], enc, tok_rob, lim_r, line_embs=le)
        ex[k_d] = all_idx if unit_full_deb[uk] else select_v6_window_indices(u_lines, ex["kalimat"], enc, tok_deb, lim_d, line_embs=le)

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
        "focused": focused,
        "max_prem_rob": lim_r,
        "max_prem_deb": lim_d,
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
    out_json = OUT_DIR / ("data_nli_v3_focused.json" if focused else "data_nli_v3.json")
    out_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    df_sum = pd.DataFrame(all_examples)
    print(f"\n=== RINGKASAN DATASET {out_json.name} ===", flush=True)
    for (sp, ly), grp in df_sum.groupby(["split", "layer"]):
        vc_k = grp["kind"].value_counts().to_dict()
        print(f"  split={sp:10s} layer={ly:8s} n={len(grp):5d} ch={grp['chapter'].nunique():3d} y_mean={grp['y'].mean():.3f} w_mean={grp['weight'].mean():.2f} | {vc_k}", flush=True)
    print(f"Tersimpan {out_json} ({out_json.stat().st_size/1e6:.2f} MB).", flush=True)


if __name__ == "__main__":
    main()