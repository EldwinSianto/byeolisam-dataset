"""pipeline_v6.py — Tahap 6 Langkah 1:
PenyaringV6 (100% deterministik Non-LLM) + Selektor MBR Lintas-Generator & Gerbang Makro Tingkat-Chapter.
"""
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if not Path("data/tokoh.csv").exists():
    os.chdir(ROOT)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_P5 = _load_mod("_v6_p5", ROOT / "evaluasi_manusia/uji_opsi_a_15ch/pipeline_v5.py")
_VA = _load_mod("_v6_va", ROOT / "evaluasi_manusia/opsi_c_data/validasi_atomik.py")
_IV6 = _VA._IV6
_U4 = _VA._U4
_EV3 = _load_mod("_v6_ev3", ROOT / "evaluasi_manusia/opsi_c_tahap3/evaluasi_tahap3.py")

SPLIT = _P5.SPLIT
bersihkan_kalimat_keluaran = _P5.bersihkan_kalimat_keluaran

RE_CAND_TOK_V6 = re.compile(
    r"(?<![가-힣])([가-힣]{2,4})(?:은|는|이|가|에게|한테|을|를|와|과|의|도|만|랑|하고|께)(?=[\s,.?!]|$)"
)
RE_NAME_PART_V6 = re.compile(r"(?<![가-힣])([가-힣]{2,4})(은|는|이|가|을|를|과|와)(?=[\s,.?!]|$)")
BAT_REQ_V6 = {"은": True, "는": False, "이": True, "가": False, "을": True, "를": False, "과": True, "와": False}
RE_THOUGHT_ANY_V6 = re.compile(r"속으로\s+(?:생각한다|느낀다|후회한다|다짐한다|떠올린다|회상한다|고민한다|말한다)\.")
_RE_GLUED_SELF = re.compile(r"[가-힣]{2,4}(?:은|는|이|가)자신")


class PenyaringV6(_P5.PenyaringV5):
    """PenyaringV5 + detektor potongan 2-suku-kata nama (pref2_trunc), short_alias, bad_batchim, & modalitas unit."""

    def prepare_chapter(self, d_ch):
        ch_ctx = super().prepare_chapter(d_ch)
        ch_pref2_map: dict[str, set[str]] = {}
        for nm in ch_ctx.get("ch_sp3", set()):
            p2 = nm[:2]
            if p2 not in self.known_names:
                ch_pref2_map.setdefault(p2, set()).add(nm[2])
        ch_ctx["ch_pref2_map"] = ch_pref2_map
        return ch_ctx

    @staticmethod
    def _unit_modality_sets(u_df) -> tuple[set[str], set[str]]:
        ucapan_sp: set[str] = set()
        internal_sp: set[str] = set()
        tmp_anon: dict[str, str] = {}
        for r in u_df.itertuples():
            nm, is_named = _IV6.nama_kr_v6(r.pembicara, tmp_anon)
            if not is_named:
                continue
            if r.tipe == "ucapan":
                ucapan_sp.add(nm)
            elif r.tipe in ("pikiran", "narasi"):
                internal_sp.add(nm)
        return ucapan_sp, internal_sp

    def cek_satu_v6(self, s: str, ch_ctx: dict, u_df=None) -> tuple[bool, str, bool, bool]:
        """Kembalikan (lolos, alasan, verif_any, verif_all)."""
        s_clean = bersihkan_kalimat_keluaran(s)
        lo5, al5, ver_any, ver_all = self.cek_satu_v5(s_clean, ch_ctx)
        if not lo5:
            return False, al5, False, False

        ch_voc = ch_ctx.get("ch_voc", set())
        ch_blob = ch_ctx.get("ch_blob", "")
        ch_sp3 = ch_ctx.get("ch_sp3", set())
        ch_pref2_map = ch_ctx.get("ch_pref2_map", {})

        for m in RE_CAND_TOK_V6.finditer(s_clean):
            tok = m.group(1)
            if tok in self.known_names:
                continue
            if len(tok) == 4 and tok[:3] in self.known_names and tok[3] in ("만", "도", "랑", "와", "과"):
                continue
            if tok in ch_voc:
                return False, f"voc_corrupt:{tok}", False, False
            if tok not in ch_blob and len(tok) in (3, 4) and any(_P5.lev1(tok, nm) for nm in ch_sp3):
                return False, f"lev1_corrupt:{tok}", False, False
            if tok in ch_pref2_map:
                thirds = "".join(sorted(ch_pref2_map[tok]))
                if not re.search(rf"(?<![가-힣]){re.escape(tok)}(?![{re.escape(thirds)}])", ch_blob):
                    return False, f"pref2_trunc:{tok}", False, False

        s_mask = s_clean.replace("수원역", "역사앞").replace("기량껏", "최선껏")
        ma = _VA.RE_SHORT_ALIAS.search(s_mask)
        if ma:
            return False, f"short_alias:{ma.group(1)}", False, False

        for mb in RE_NAME_PART_V6.finditer(s_clean):
            nm, pt = mb.group(1), mb.group(2)
            if nm in _U4.TOKO_SET and _U4.has_batchim(nm[-1]) != BAT_REQ_V6[pt]:
                return False, f"bad_batchim:{nm}{pt}", False, False

        if u_df is not None:
            ucapan_sp, internal_sp = self._unit_modality_sets(u_df)
            mn = _VA.RE_START_NAMED.match(s_clean)
            if mn:
                subj = mn.group(1)
                if subj not in ucapan_sp and subj in internal_sp and _VA.RE_SPOKEN_TO_OTHER.search(s_clean):
                    return False, f"speech_mismatch:{subj}", False, False
                if subj not in internal_sp and subj in ucapan_sp and RE_THOUGHT_ANY_V6.search(s_clean):
                    return False, f"thought_mismatch:{subj}", False, False

        return True, "", bool(ver_any), bool(ver_all)


def select_cross_beam_mbr(
    beams: list[list[str]],
    seen_norm: set[str],
    ch: str,
    uno: int,
    sc_lut: dict[str, dict[str, float]],
    mbr_ranker: str,
    pv6: PenyaringV6,
    ch_ctx: dict,
    enc,
    u_df=None,
    pool_split: int = 12,
) -> tuple[list[str], int]:
    """Seleksi MBR lintas-generator/beam memakai PenyaringV6 & mbr_ranker terpisah dari gerbang."""
    dedup_beams: list[tuple[int, list[str]]] = []
    valid_texts: list[str] = []
    for bi, bm in enumerate(beams):
        sd = [s for s in bm if _U4._norm_cmp(s) not in seen_norm]
        dedup_beams.append((bi, sd))
        if sd:
            valid_texts.append(" ".join(sd))
    if not valid_texts:
        return [], 0

    all_raw_texts = [" ".join(bm) for bm in beams if bm]
    E_pool = enc(all_raw_texts)

    def _pick(allow_bad_style: bool) -> tuple[list[str], int, float]:
        best_score = -1e9
        best_sd: list[str] = []
        best_bi = 0
        for bi, sd in dedup_beams:
            if not sd:
                continue
            if not all(pv6.cek_satu_v6(s, ch_ctx, u_df=u_df)[0] for s in sd):
                continue
            has_bad_style = any(_EV3.is_compound_sent(s) or ("일행" in s) or bool(_RE_GLUED_SELF.search(s)) for s in sd)
            if has_bad_style and not allow_bad_style:
                continue
            nli_vals = [sc_lut[f"{ch}||{uno}||{s}"][mbr_ranker] for s in sd]
            s_nli = 0.70 * min(nli_vals) + 0.30 * float(np.mean(nli_vals))
            if has_bad_style:
                s_nli -= 0.15
            e_i = enc([" ".join(sd)])[0]
            s_mbr = float((E_pool @ e_i).mean())
            local_bi = bi if bi < pool_split else (bi - pool_split)
            tot_sc = 0.78 * s_nli + 0.22 * s_mbr - 0.002 * local_bi
            if tot_sc > best_score:
                best_score = tot_sc
                best_sd = sd
                best_bi = bi
        return best_sd, best_bi, best_score

    best_sd, best_bi, best_score = _pick(allow_bad_style=False)
    if best_score < -1e8:
        best_sd, best_bi, _ = _pick(allow_bad_style=True)
    return best_sd, best_bi


def select_chapter_macro_gate(items: list[dict], cfg_gate: dict) -> list[dict]:
    """Seleksi makro tingkat-chapter: komposit ortogonal + penalti pos=1 + kuota Top-K + Top-1 Chapter Rescue."""
    w_main = float(cfg_gate.get("w_main", 0.85))
    w_v1 = float(cfg_gate.get("w_v1", 0.15))
    bonus_va = float(cfg_gate.get("bonus_va", 0.03))
    pen_no_va = float(cfg_gate.get("pen_no_va", 0.04))
    pos1_pen = float(cfg_gate.get("pos1_pen", 0.05))
    pos1_delta = float(cfg_gate.get("pos1_delta", 0.04))
    tau_gate = float(cfg_gate["tau_gate"])
    tau_floor = float(cfg_gate["tau_floor"])
    tau_v1 = float(cfg_gate.get("tau_v1", 0.0))
    req_va = bool(cfg_gate.get("require_verif_any", False))
    top_k = int(cfg_gate.get("top_k", 4))
    gate_col = str(cfg_gate.get("gate_col", "v6_win"))
    v1_col = str(cfg_gate.get("v1_col", "v1_unit"))
    rescue_top1 = bool(cfg_gate.get("rescue_top1", True))

    valid_all = [x for x in items if x.get("lolos_v6", False)]
    valid = [x for x in valid_all if x.get("pos", 0) <= 1 and not x.get("has_ilhaeng", False)]

    scored: list[dict] = []
    for ord_idx, x in enumerate(valid):
        s_g = float(x[gate_col])
        s_v1 = float(x[v1_col])
        va = bool(x.get("verif_any", False))
        pos = int(x.get("pos", 0))
        g_sc = w_main * s_g + w_v1 * s_v1 + (bonus_va if va else -pen_no_va) - (pos1_pen * pos)
        xc = dict(x)
        xc["_g_sc"] = g_sc
        xc["_ord"] = ord_idx
        scored.append(xc)

    kept = [
        x
        for x in scored
        if float(x[gate_col]) >= (tau_gate + (pos1_delta if int(x.get("pos", 0)) == 1 else 0.0))
        and float(x[v1_col]) >= tau_v1
        and (not req_va or bool(x.get("verif_any", False)))
    ]
    if top_k > 0 and len(kept) > top_k:
        kept = sorted(kept, key=lambda z: z["_g_sc"], reverse=True)[:top_k]

    if not kept and rescue_top1:
        pool_src = scored
        if not pool_src and valid_all:
            pool_src = []
            for ord_idx, x in enumerate(valid_all):
                s_g = float(x[gate_col])
                s_v1 = float(x[v1_col])
                va = bool(x.get("verif_any", False))
                pos = int(x.get("pos", 0))
                xc = dict(x)
                xc["_g_sc"] = w_main * s_g + w_v1 * s_v1 + (bonus_va if va else -pen_no_va) - (pos1_pen * pos)
                xc["_ord"] = ord_idx
                pool_src.append(xc)
        if pool_src:
            fb = [x for x in pool_src if float(x[gate_col]) >= tau_floor]
            cand_pool = fb if fb else pool_src
            kept = [max(cand_pool, key=lambda z: z["_g_sc"])]

    kept.sort(key=lambda z: (int(z.get("unit", 0)), int(z.get("pos", 0)), int(z["_ord"])))
    return kept


def _self_verify():
    from collections import Counter
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from sentence_transformers import SentenceTransformer
    from transformers import PreTrainedTokenizerFast
    import adegan

    df_dlg = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df_dlg["teks"] = df_dlg["teks"].astype(str).str.replace("\n", " ")
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_U4.KB_MODEL, "tokenizer.json"))
    tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")

    st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device="cuda", local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    pv6 = PenyaringV6(tokoh["pembicara"].tolist(), enc)

    R_at = pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")
    assert len(R_at) == 806

    gold_rej_extra = Counter()
    gold_rej_full = Counter()
    total_gold_sents = 0
    ch_ctx_cache = {}
    unit_map_val = {}

    for c, g in R_at.groupby("chapter", sort=False):
        d_ch = df_dlg[df_dlg["chapter"] == c]
        ch_ctx = pv6.prepare_chapter(d_ch)
        ch_ctx_cache[c] = ch_ctx
        U = adegan.unit_chapter(d_ch, tok_seg)
        for r in g.itertuples():
            uno = int(r.unit)
            u_df = U[uno - 1]
            if c in _U4.VAL_CHS:
                unit_map_val[(c, uno)] = u_df
            for s in SPLIT(str(r.ringkasan_ko)):
                total_gold_sents += 1
                lo5, al5, _, _ = pv6.cek_satu_v5(s, ch_ctx)
                lo6, al6, _, _ = pv6.cek_satu_v6(s, ch_ctx, u_df=u_df)
                if not lo6:
                    gold_rej_full[al6.split(":")[0]] += 1
                    if lo5:
                        gold_rej_extra[al6.split(":")[0]] += 1

    print(f"Total gold sents: {total_gold_sents}")
    print(f"gold_rejections (extra v6 over v5): {sum(gold_rej_extra.values())} {dict(gold_rej_extra)}")
    print(f"gold_rejections (full cek_satu_v6): {sum(gold_rej_full.values())} {dict(gold_rej_full)}")

    # Verifikasi pada VAL_CHS beams (val_chs_beams_t5.json)
    vb = json.loads(Path("evaluasi_manusia/opsi_c_tahap5/val_chs_beams_t5.json").read_text(encoding="utf-8"))
    val_units = []
    for c, g in R_at.groupby("chapter", sort=False):
        if c in _U4.VAL_CHS:
            for r in g.itertuples():
                val_units.append((str(c), int(r.unit)))
    assert len(val_units) == 63

    extra_rej = Counter()
    tot_v5_ok = 0
    for ui, (c, uno) in enumerate(val_units):
        ch_ctx = ch_ctx_cache[c]
        u_df = unit_map_val[(c, uno)]
        for pool_k in ("v6_6b", "v8L_12b"):
            for bm in vb[pool_k][ui]:
                for s in bm:
                    lo5, _, _, _ = pv6.cek_satu_v5(s, ch_ctx)
                    if lo5:
                        tot_v5_ok += 1
                        lo6, al6, _, _ = pv6.cek_satu_v6(s, ch_ctx, u_df=u_df)
                        if not lo6:
                            extra_rej[al6.split(":")[0]] += 1

    n_extra = sum(extra_rej.values())
    print(f"VAL_CHS beams lolos_v5={tot_v5_ok} | val_chs_extra_rejections={n_extra} {dict(extra_rej)}")


if __name__ == "__main__":
    _self_verify()
