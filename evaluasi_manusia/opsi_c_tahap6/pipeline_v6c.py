"""pipeline_v6c.py — Tahap 6C Langkah 1:
Normalisasi morfologis (warisan 6B) + PenyaringV6c (filter penerima manusia tak dikenal berdasar batchim
+ penanda kalimat pendek generik) + ekstraksi bebas-MBR & selektor konsensus asimetris (100% Non-LLM).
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


_PV6B = _load_mod("_v6c_pv6b", Path(__file__).resolve().parent / "pipeline_v6b.py")
_IV6 = _PV6B._IV6
_U4 = _PV6B._U4
_M3 = _PV6B._M3
_EV3 = _PV6B._EV3

SPLIT = _PV6B.SPLIT
normalisasi_partikel_tokoh_v6b = _PV6B.normalisasi_partikel_tokoh_v6b
GEN_PRIO_V6B = _PV6B.GEN_PRIO_V6B
_sent_agreement_factor = _PV6B._sent_agreement_factor
_prepare_emb_lut = _PV6B._prepare_emb_lut
_is_redundant_chapter = _PV6B._is_redundant_chapter

RE_REC3_V6C = re.compile(r"(?<![가-힣])([가-힣]{3,4})(?:에게|한테)(?=[\s,.?!]|$)")
COMMON_ROLES_REC_V6C = {
    "친구들", "아이들", "선생님", "후배들", "선배들", "누군가", "아버지", "어머니",
    "자신들", "학생들", "남자들", "여자들", "사람들", "동생들", "어른들", "아저씨",
    "아줌마", "상대방", "양아치", "싸이코", "요시키", "남자애들", "여자애들", "남자친구",
    "여자친구", "친척형", "담임선생", "학부모", "가족들", "경찰관", "의사샘", "점원분",
    "사장님", "할머니", "할아버지", "선배님", "후배님", "형님들", "누나들", "언니들",
}
PART_BAT_V6C = r'(?:은|이|을|아|과|이랑|에게|한테|도|만|의|네|씨|군|양|님|쪽|한테서|에게서|이랑은|이란|이라는|이나|처럼|보다|까지|부터|마저|조차)?(?=[\s,.?!~"\'\)\]\-]|$)'
PART_NOBAT_V6C = r'(?:는|가|를|야|와|랑|에게|한테|도|만|의|네|씨|군|양|님|쪽|한테서|에게서|랑은|란|라는|나|처럼|보다|까지|부터|마저|조차)?(?=[\s,.?!~"\'\)\]\-]|$)'


def appears_cleanly_in_blob_v6c(tok: str, ch_blob: str) -> bool:
    """True jika tok muncul di teks dialog dengan batas kata & partikel yang cocok dengan batchim huruf akhir."""
    if not tok or not ch_blob:
        return False
    pat_p = PART_BAT_V6C if _U4.has_batchim(tok[-1]) else PART_NOBAT_V6C
    return bool(re.search(rf"(?<![가-힣]){re.escape(tok)}{pat_p}", ch_blob))


class PenyaringV6c(_PV6B.PenyaringV6b):
    """PenyaringV6b + filter penerima manusia tak dikenal pada slot [가-힣]{3,4}(에게|한테)."""

    def cek_satu_v6c(self, s: str, ch_ctx: dict, u_df=None) -> tuple[bool, str, bool, bool]:
        """Kembalikan (lolos, alasan, verif_any, verif_all) pada string ternormalisasi."""
        lo, al, va, vall = self.cek_satu_v6b(s, ch_ctx, u_df=u_df)
        if not lo:
            return False, al, False, False

        s_norm = normalisasi_partikel_tokoh_v6b(s)
        ch_blob = ch_ctx.get("ch_blob", "")
        for m in RE_REC3_V6C.finditer(s_norm):
            tok = m.group(1)
            if tok in self.known_names or tok in COMMON_ROLES_REC_V6C:
                continue
            if tok.endswith(("들", "님", "씨", "쪽", "분")):
                continue
            if len(tok) == 4 and tok[:3] in self.known_names and tok[3] in ("만", "도", "랑", "와", "과"):
                continue
            if not appears_cleanly_in_blob_v6c(tok, ch_blob):
                return False, f"unknown_recip_corrupt:{tok}", False, False

        return True, "", bool(va), bool(vall)


def pick_beam_for_gen_v6c(
    gen_name: str,
    beams: list[list[str]],
    seen_norm: set[str],
    c: str,
    uno: int,
    sc_lut: dict[str, dict[str, float]],
    pv6c: PenyaringV6c,
    ch_ctx: dict,
    u_df=None,
) -> tuple[list[str], int]:
    """Pilih 1 beam per unit per generator: v6 memakai rerank v1_unit_m (bersih v6c), v8L/v9L bebas rerank NLI."""
    if not beams:
        return [], 0

    dedup_beams: list[tuple[int, list[str]]] = []
    for bi, bm in enumerate(beams):
        sd_norm: list[str] = []
        seen_local = set()
        for raw_s in bm:
            sn = normalisasi_partikel_tokoh_v6b(raw_s)
            if not sn:
                continue
            nc = _U4._norm_cmp(sn)
            if nc in seen_norm or nc in seen_local:
                continue
            seen_local.add(nc)
            sd_norm.append(sn)
        dedup_beams.append((bi, sd_norm))

    if gen_name == "v6":
        best_sc = -1e9
        best_sd: list[str] = []
        best_bi = 0
        for bi, sd in dedup_beams:
            if not sd:
                continue
            if not all(pv6c.cek_satu_v6c(s, ch_ctx, u_df=u_df)[0] for s in sd):
                continue
            vals = [float(sc_lut[f"{c}||{uno}||{s}"]["v1_unit_m"]) for s in sd]
            sc = float(np.mean(vals)) - 0.005 * bi
            if sc > best_sc:
                best_sc = sc
                best_sd = sd
                best_bi = bi
        if best_sd:
            return best_sd, best_bi
        for bi, sd in dedup_beams:
            if sd:
                return sd, bi
        return [], 0

    best_cnt = -1
    best_sd = []
    best_bi = 0
    for bi, sd in dedup_beams:
        if not sd:
            continue
        top2 = sd[:2]
        n_ok = sum(
            1
            for s in top2
            if pv6c.cek_satu_v6c(s, ch_ctx, u_df=u_df)[0]
            and ("일행" not in s)
            and (not _EV3.is_compound_sent(s))
        )
        if n_ok == len(top2):
            return sd, bi
        if n_ok > best_cnt:
            best_cnt = n_ok
            best_sd = sd
            best_bi = bi
    return best_sd, best_bi


def extract_unit_candidates_v6c(
    c: str,
    unit_entries: list[dict],
    gen_keys: list[str],
    sc_lut: dict[str, dict[str, float]],
    nli_col: str,
    pv6c: PenyaringV6c,
    ch_ctx: dict,
    unit_dfs: dict[tuple[str, int], object] | None = None,
) -> tuple[list[dict], dict[int, dict[str, list[str]]], list[dict]]:
    """Ekstrak kandidat bersih v6c (pos<=1, bebas 일행/majemuk, plus fitur generik) & pool agreement [:6]."""
    seen_by_gen = {g: set() for g in gen_keys}
    pools_by_unit: dict[int, dict[str, list[str]]] = {}
    cands: list[dict] = []
    fallback_cands: list[dict] = []

    for ent in unit_entries:
        uno = int(ent["unit"])
        u_df = ent.get("u_df") if "u_df" in ent else (unit_dfs.get((c, uno)) if unit_dfs else None)
        pools_by_unit[uno] = {}

        n_unit_named_sp = 0
        if u_df is not None:
            tmp_anon: dict[str, str] = {}
            sp_u: set[str] = set()
            for r_u in u_df.itertuples():
                nm_u, is_n_u = _IV6.nama_kr_v6(r_u.pembicara, tmp_anon)
                if is_n_u:
                    sp_u.add(nm_u)
            n_unit_named_sp = len(sp_u)

        for g in gen_keys:
            bms = ent["beams_by_gen"][g]
            pool_seen = set()
            clean_pool: list[str] = []
            for bm in bms[:6]:
                for raw_s in bm:
                    sn = normalisasi_partikel_tokoh_v6b(raw_s)
                    if not sn or sn in pool_seen or ("일행" in sn):
                        continue
                    if pv6c.cek_satu_v6c(sn, ch_ctx, u_df=u_df)[0]:
                        pool_seen.add(sn)
                        clean_pool.append(sn)
            if clean_pool:
                pools_by_unit[uno][g] = clean_pool

            picked_sd, picked_bi = pick_beam_for_gen_v6c(
                g, bms, seen_by_gen[g], c, uno, sc_lut, pv6c, ch_ctx, u_df=u_df
            )
            for pos, sn in enumerate(picked_sd):
                seen_by_gen[g].add(_U4._norm_cmp(sn))
                lo6c, _, va6c, _ = pv6c.cek_satu_v6c(sn, ch_ctx, u_df=u_df)
                if not lo6c:
                    continue
                ds = sc_lut[f"{c}||{uno}||{sn}"]
                has_named_char = any(nm in sn for nm in _U4.TOKO_SET)
                is_generic_short = bool((not has_named_char) and len(sn.split()) <= 4 and n_unit_named_sp >= 2)
                item = {
                    "chapter": c,
                    "unit": uno,
                    "pos": int(pos),
                    "beam_idx": int(picked_bi),
                    "gen": g,
                    "kalimat": sn,
                    "s_nli": float(ds[nli_col]),
                    "v1_unit": float(ds.get("v1_unit_m", ds.get("v1_unit", 0.0))),
                    "verif_any": bool(va6c),
                    "has_ilhaeng": ("일행" in sn),
                    "is_compound": bool(_EV3.is_compound_sent(sn)),
                    "n_unit_named_sp": int(n_unit_named_sp),
                    "has_named_char": bool(has_named_char),
                    "is_generic_short": is_generic_short,
                }
                fallback_cands.append(item)
                if pos <= 1 and (not item["has_ilhaeng"]) and (not item["is_compound"]):
                    cands.append(item)

    return cands, pools_by_unit, fallback_cands


def _score_consensus_cands_v6c(
    src_items: list[dict],
    pools_by_unit: dict[int, dict[str, list[str]]],
    gen_keys: list[str],
    gen_shifts: dict[str, float],
    w_ag: float,
    e_lut: dict,
    sig_cache: dict[str, dict],
    pen_generic: float = 0.0,
) -> list[dict]:
    def _sig(txt: str) -> dict:
        if txt not in sig_cache:
            sig_cache[txt] = _M3.parse_sent_sig(txt)
        return sig_cache[txt]

    out: list[dict] = []
    for idx_ord, x in enumerate(src_items):
        uno = int(x["unit"])
        g = str(x["gen"])
        sn = str(x["kalimat"])
        s_nli_adj = float(x["s_nli"]) - float(gen_shifts.get(g, 0.0))
        es = e_lut[sn]
        sig_s = _sig(sn)

        ag_terms = []
        u_pools = pools_by_unit.get(uno, {})
        for g_oth in gen_keys:
            if g_oth == g:
                continue
            pl_oth = u_pools.get(g_oth, [])
            if not pl_oth:
                continue
            e_oth = np.stack([e_lut[t] for t in pl_oth])
            sims = e_oth @ es
            k = int(np.argmax(sims))
            sim_max = float(sims[k])
            fac = _sent_agreement_factor(sig_s, _sig(pl_oth[k]))
            ag_terms.append(fac * sim_max)

        s_agree = float(np.mean(ag_terms)) if ag_terms else s_nli_adj
        pen = float(pen_generic) if x.get("is_generic_short", False) else 0.0
        s_comp = (1.0 - w_ag) * s_nli_adj + w_ag * s_agree - pen

        xc = dict(x)
        xc["s_nli_adj"] = s_nli_adj
        xc["s_agree"] = s_agree
        xc["pen_generic"] = pen
        xc["s_comp"] = s_comp
        xc["via_solo"] = False
        xc["_sig"] = sig_s
        xc["_ord"] = idx_ord
        out.append(xc)

    out.sort(
        key=lambda z: (
            round(z["s_comp"], 8),
            round(z["s_nli_adj"], 8),
            GEN_PRIO_V6B.get(z["gen"], 0),
            -int(z["pos"]),
        ),
        reverse=True,
    )
    return out


def select_consensus_chapter_v6c(
    cands: list[dict],
    pools_by_unit: dict[int, dict[str, list[str]]],
    gen_keys: list[str],
    gen_shifts: dict[str, float],
    cfg_pol: dict,
    emb_lut_or_enc,
    fallback_cands: list[dict] | None = None,
) -> list[dict]:
    """Seleksi asimetris: lantai s_nli_min (anti blind-spot ag tinggi) + jalur solo tau_solo + pen_generic."""
    w_ag = float(cfg_pol["w_ag"])
    tau_cons = float(cfg_pol["tau_cons"])
    tau_nli_min = float(cfg_pol.get("tau_nli_min", cfg_pol.get("tau_floor", 0.0)))
    raw_solo = cfg_pol.get("tau_solo", None)
    tau_solo = float(raw_solo) if raw_solo is not None else None
    pen_generic = float(cfg_pol.get("pen_generic", 0.0))
    top_k = int(cfg_pol.get("top_k", 5))
    rescue_top1 = bool(cfg_pol.get("rescue_top1", True))

    e_lut = _prepare_emb_lut(cands, pools_by_unit, emb_lut_or_enc, fallback_cands=fallback_cands)
    sig_cache: dict[str, dict] = {}
    scored = _score_consensus_cands_v6c(
        cands, pools_by_unit, gen_keys, gen_shifts, w_ag, e_lut, sig_cache, pen_generic=pen_generic
    )

    eligible: list[dict] = []
    for x in scored:
        pass_cons = (x["s_comp"] >= tau_cons) and (x["s_nli_adj"] >= tau_nli_min)
        pass_solo = (
            (tau_solo is not None)
            and (x["s_nli_adj"] >= tau_solo)
            and (not x.get("is_generic_short", False))
        )
        if pass_cons or pass_solo:
            xc = dict(x)
            xc["via_solo"] = bool(pass_solo and not pass_cons)
            eligible.append(xc)

    eligible.sort(
        key=lambda x: (
            round(x["s_comp"] if not x["via_solo"] else max(x["s_comp"], x["s_nli_adj"] - 0.05), 8),
            round(x["s_nli_adj"], 8),
            GEN_PRIO_V6B.get(x["gen"], 0),
            -int(x["pos"]),
        ),
        reverse=True,
    )

    kept: list[dict] = []
    for it in eligible:
        if len(kept) >= top_k:
            break
        if not _is_redundant_chapter(it, kept, e_lut):
            kept.append(it)

    if not kept and rescue_top1:
        if scored:
            kept = [scored[0]]
        elif fallback_cands:
            scored_fb = _score_consensus_cands_v6c(
                fallback_cands, pools_by_unit, gen_keys, gen_shifts, w_ag, e_lut, sig_cache, pen_generic=pen_generic
            )
            if scored_fb:
                kept = [scored_fb[0]]

    kept.sort(key=lambda z: (int(z["unit"]), int(z["pos"]), -GEN_PRIO_V6B.get(z["gen"], 0), int(z["_ord"])))
    return kept


def _self_verify():
    from collections import Counter
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from sentence_transformers import SentenceTransformer
    from transformers import PreTrainedTokenizerFast
    import adegan

    assert not appears_cleanly_in_blob_v6c("원수진", "너 원수진가 걔한테 고백받는 거 들었어.")
    assert appears_cleanly_in_blob_v6c("김은찬", "김은찬이 그랬어")
    assert appears_cleanly_in_blob_v6c("정다혜", "정다혜한테 갔어")
    print("Grammar test appears_cleanly_in_blob_v6c: OK", flush=True)

    df_dlg = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df_dlg["teks"] = df_dlg["teks"].astype(str).str.replace("\n", " ")
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_U4.KB_MODEL, "tokenizer.json", local_files_only=True))
    tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")

    st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device="cuda", local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    pv6c = PenyaringV6c(tokoh["pembicara"].tolist(), enc)

    R_at = pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")
    assert len(R_at) == 806

    gold_rej_extra = Counter()
    gold_rej_full = Counter()
    total_gold_sents = 0
    ch_ctx_cache = {}
    unit_map_all = {}

    for c, g in R_at.groupby("chapter", sort=False):
        d_ch = df_dlg[df_dlg["chapter"] == c]
        ch_ctx = pv6c.prepare_chapter(d_ch)
        ch_ctx_cache[c] = ch_ctx
        U = adegan.unit_chapter(d_ch, tok_seg)
        for r in g.itertuples():
            uno = int(r.unit)
            u_df = U[uno - 1]
            unit_map_all[(c, uno)] = u_df
            for s in SPLIT(str(r.ringkasan_ko)):
                total_gold_sents += 1
                sn = normalisasi_partikel_tokoh_v6b(s)
                lo5, _, _, _ = pv6c.cek_satu_v5(sn, ch_ctx)
                lo6c, al6c, _, _ = pv6c.cek_satu_v6c(s, ch_ctx, u_df=u_df)
                if not lo6c:
                    gold_rej_full[al6c.split(":")[0]] += 1
                    if lo5:
                        gold_rej_extra[al6c.split(":")[0]] += 1

    print(f"Total gold sents: {total_gold_sents}")
    print(f"gold_rejections (extra v6c over v5): {sum(gold_rej_extra.values())} {dict(gold_rej_extra)}")
    print(f"gold_rejections (full cek_satu_v6c): {sum(gold_rej_full.values())} {dict(gold_rej_full)}")
    assert sum(gold_rej_extra.values()) == 0, f"Extra v6c rejections on gold: {gold_rej_extra}"

    d5 = json.loads(Path("evaluasi_manusia/opsi_c_tahap5/data_nli_v5.json").read_text(encoding="utf-8"))
    val_uji = [ex for ex in d5["examples"] if ex["split"] == "val_uji"]
    v5_ok = [ex for ex in val_uji if ex.get("lolos_v5", True)]
    for ex in val_uji:
        c = ex["chapter"]
        if c not in ch_ctx_cache:
            d_ch = df_dlg[df_dlg["chapter"] == c]
            ch_ctx_cache[c] = pv6c.prepare_chapter(d_ch)
            for ui, u_df in enumerate(adegan.unit_chapter(d_ch, tok_seg), 1):
                unit_map_all[(c, ui)] = u_df
    uji_rej_extra = Counter()
    uji_v6c_ok = 0
    for ex in v5_ok:
        c = ex["chapter"]
        uno = int(ex["unit"])
        lo6c, al6c, _, _ = pv6c.cek_satu_v6c(ex["kalimat"], ch_ctx_cache[c], u_df=unit_map_all[(c, uno)])
        if lo6c:
            uji_v6c_ok += 1
        else:
            uji_rej_extra[al6c.split(":")[0]] += 1
    print(f"VAL_UJI_10 lolos_v5={len(v5_ok)} | lolos_v6c={uji_v6c_ok} | extra_rejections={dict(uji_rej_extra)}")
    assert uji_v6c_ok == len(v5_ok), f"Extra rejections on VAL_UJI_10: {uji_rej_extra}"


if __name__ == "__main__":
    _self_verify()
