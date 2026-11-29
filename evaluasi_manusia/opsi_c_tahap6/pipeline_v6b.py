"""pipeline_v6b.py — Tahap 6B Langkah 1:
Normalisasi partikel morfologis deterministik + PenyaringV6b (tanpa veto gaya short_alias/bad_batchim)
+ ekstraksi kandidat bebas-MBR & selektor konsensus kalimat lintas-arsitektur (100% Non-LLM).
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


_P5 = _load_mod("_v6b_p5", ROOT / "evaluasi_manusia/uji_opsi_a_15ch/pipeline_v5.py")
_VA = _load_mod("_v6b_va", ROOT / "evaluasi_manusia/opsi_c_data/validasi_atomik.py")
_M3 = _load_mod("_v6b_m3", ROOT / "evaluasi_manusia/opsi_c_tahap3/mine_oof_t5_v6.py")
_EV3 = _load_mod("_v6b_ev3", ROOT / "evaluasi_manusia/opsi_c_tahap3/evaluasi_tahap3.py")
_IV6 = _VA._IV6
_U4 = _VA._U4

SPLIT = _P5.SPLIT
bersihkan_kalimat_keluaran = _P5.bersihkan_kalimat_keluaran

RE_CAND_TOK_V6 = re.compile(
    r"(?<![가-힣])([가-힣]{2,4})(?:은|는|이|가|에게|한테|을|를|와|과|의|도|만|랑|하고|께)(?=[\s,.?!]|$)"
)
RE_NAME_PART_V6 = re.compile(r"(?<![가-힣])([가-힣]{2,4})(은|는|이|가|을|를|과|와)(?=[\s,.?!]|$)")
BAT_REQ_V6 = {"은": True, "는": False, "이": True, "가": False, "을": True, "를": False, "과": True, "와": False}
PAIR_FLIP_V6 = {"은": "는", "는": "은", "이": "가", "가": "이", "을": "를", "를": "을", "과": "와", "와": "과"}
RE_THOUGHT_ANY_V6 = re.compile(r"속으로\s+(?:생각한다|느낀다|후회한다|다짐한다|떠올린다|회상한다|고민한다|말한다)\.")

GEN_PRIO_V6B = {"v9L": 3, "v6": 2, "v8L": 1, "v7L": 0}


def normalisasi_partikel_tokoh_v6b(s: str) -> str:
    """Normalisasi keluaran + perbaiki partikel josa salah batchim setelah nama tokoh resmi."""
    s_clean = bersihkan_kalimat_keluaran(s)
    if not s_clean:
        return s_clean

    def _fix_match(m: re.Match) -> str:
        nm, pt = m.group(1), m.group(2)
        if nm in _U4.TOKO_SET and _U4.has_batchim(nm[-1]) != BAT_REQ_V6[pt]:
            return f"{nm}{PAIR_FLIP_V6[pt]}"
        return m.group(0)

    return RE_NAME_PART_V6.sub(_fix_match, s_clean)


class PenyaringV6b(_P5.PenyaringV5):
    """PenyaringV5 + pref2_trunc + modalitas unit (speech/thought mismatch), tanpa memveto short_alias/bad_batchim."""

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

    def cek_satu_v6b(self, s: str, ch_ctx: dict, u_df=None) -> tuple[bool, str, bool, bool]:
        """Kembalikan (lolos, alasan, verif_any, verif_all) pada string ternormalisasi."""
        s_norm = normalisasi_partikel_tokoh_v6b(s)
        lo5, al5, ver_any, ver_all = self.cek_satu_v5(s_norm, ch_ctx)
        if not lo5:
            return False, al5, False, False

        ch_voc = ch_ctx.get("ch_voc", set())
        ch_blob = ch_ctx.get("ch_blob", "")
        ch_sp3 = ch_ctx.get("ch_sp3", set())
        ch_pref2_map = ch_ctx.get("ch_pref2_map", {})

        for m in RE_CAND_TOK_V6.finditer(s_norm):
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

        if u_df is not None:
            ucapan_sp, internal_sp = self._unit_modality_sets(u_df)
            mn = _VA.RE_START_NAMED.match(s_norm)
            if mn:
                subj = mn.group(1)
                if subj not in ucapan_sp and subj in internal_sp and _VA.RE_SPOKEN_TO_OTHER.search(s_norm):
                    return False, f"speech_mismatch:{subj}", False, False
                if subj not in internal_sp and subj in ucapan_sp and RE_THOUGHT_ANY_V6.search(s_norm):
                    return False, f"thought_mismatch:{subj}", False, False

        return True, "", bool(ver_any), bool(ver_all)


def pick_beam_for_gen_v6b(
    gen_name: str,
    beams: list[list[str]],
    seen_norm: set[str],
    c: str,
    uno: int,
    sc_lut: dict[str, dict[str, float]],
    pv6b: PenyaringV6b,
    ch_ctx: dict,
    u_df=None,
) -> tuple[list[str], int]:
    """Pilih 1 beam per unit per generator: v6 memakai rerank v1_unit_m (bersih v6b), v8L/v9L bebas rerank NLI."""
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
            if not all(pv6b.cek_satu_v6b(s, ch_ctx, u_df=u_df)[0] for s in sd):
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

    # v9L / v8L / v7L: evaluasi pos<=1 (top2 = sd[:2]); pilih beam pertama yang seluruh top2-nya bersih PenyaringV6b & bebas 일행/majemuk
    best_cnt = -1
    best_sd: list[str] = []
    best_bi = 0
    for bi, sd in dedup_beams:
        if not sd:
            continue
        top2 = sd[:2]
        n_ok = sum(
            1
            for s in top2
            if pv6b.cek_satu_v6b(s, ch_ctx, u_df=u_df)[0]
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


def extract_unit_candidates_v6b(
    c: str,
    unit_entries: list[dict],
    gen_keys: list[str],
    sc_lut: dict[str, dict[str, float]],
    nli_col: str,
    pv6b: PenyaringV6b,
    ch_ctx: dict,
    unit_dfs: dict[tuple[str, int], object] | None = None,
) -> tuple[list[dict], dict[int, dict[str, list[str]]], list[dict]]:
    """Ekstrak kandidat bersih (pos<=1, bebas 일행/majemuk) dan pool agreement [:6] per unit untuk 1 chapter."""
    seen_by_gen = {g: set() for g in gen_keys}
    pools_by_unit: dict[int, dict[str, list[str]]] = {}
    cands: list[dict] = []
    fallback_cands: list[dict] = []

    for ent in unit_entries:
        uno = int(ent["unit"])
        u_df = ent.get("u_df") if "u_df" in ent else (unit_dfs.get((c, uno)) if unit_dfs else None)
        pools_by_unit[uno] = {}

        for g in gen_keys:
            bms = ent["beams_by_gen"][g]
            # Pool agreement bersih dari beams[:6]
            pool_seen = set()
            clean_pool: list[str] = []
            for bm in bms[:6]:
                for raw_s in bm:
                    sn = normalisasi_partikel_tokoh_v6b(raw_s)
                    if not sn or sn in pool_seen or ("일행" in sn):
                        continue
                    if pv6b.cek_satu_v6b(sn, ch_ctx, u_df=u_df)[0]:
                        pool_seen.add(sn)
                        clean_pool.append(sn)
            if clean_pool:
                pools_by_unit[uno][g] = clean_pool

            picked_sd, picked_bi = pick_beam_for_gen_v6b(
                g, bms, seen_by_gen[g], c, uno, sc_lut, pv6b, ch_ctx, u_df=u_df
            )
            for pos, sn in enumerate(picked_sd):
                seen_by_gen[g].add(_U4._norm_cmp(sn))
                lo6b, _, va6b, _ = pv6b.cek_satu_v6b(sn, ch_ctx, u_df=u_df)
                if not lo6b:
                    continue
                ds = sc_lut[f"{c}||{uno}||{sn}"]
                item = {
                    "chapter": c,
                    "unit": uno,
                    "pos": int(pos),
                    "beam_idx": int(picked_bi),
                    "gen": g,
                    "kalimat": sn,
                    "s_nli": float(ds[nli_col]),
                    "v1_unit": float(ds.get("v1_unit_m", ds.get("v1_unit", 0.0))),
                    "verif_any": bool(va6b),
                    "has_ilhaeng": ("일행" in sn),
                    "is_compound": bool(_EV3.is_compound_sent(sn)),
                }
                fallback_cands.append(item)
                if pos <= 1 and (not item["has_ilhaeng"]) and (not item["is_compound"]):
                    cands.append(item)

    return cands, pools_by_unit, fallback_cands


def _sent_agreement_factor(sig_s: dict, sig_o: dict) -> float:
    """Faktor kesepakatan aktor/arah/modalitas antara dua kalimat atomik."""
    subj_s = sig_s.get("subj", "")
    subj_o = sig_o.get("subj", "")
    if subj_s and subj_s == subj_o:
        rec_s = sig_s.get("recip", "")
        rec_o = sig_o.get("recip", "")
        if rec_s and rec_o and subj_s == rec_o and rec_s == subj_o:
            return 0.25
        if (sig_s.get("is_thought") != sig_o.get("is_thought")) and (
            sig_s.get("is_spoken") or sig_o.get("is_spoken") or sig_s.get("is_thought") or sig_o.get("is_thought")
        ):
            return 0.65
        return 1.00
    return 0.45


def _prepare_emb_lut(cands: list[dict], pools_by_unit: dict[int, dict[str, list[str]]], emb_lut_or_enc, fallback_cands: list[dict] | None = None) -> dict:
    if not callable(emb_lut_or_enc):
        return emb_lut_or_enc
    need = {x["kalimat"] for x in cands} | {x["kalimat"] for x in (fallback_cands or [])}
    for up in pools_by_unit.values():
        for pl in up.values():
            need.update(pl)
    txt_l = sorted(need)
    E_arr = emb_lut_or_enc(txt_l) if txt_l else np.zeros((0, 768))
    return {t: E_arr[i] for i, t in enumerate(txt_l)}


def _score_consensus_cands(
    src_items: list[dict],
    pools_by_unit: dict[int, dict[str, list[str]]],
    gen_keys: list[str],
    gen_shifts: dict[str, float],
    w_ag: float,
    e_lut: dict,
    sig_cache: dict[str, dict],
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
        s_comp = (1.0 - w_ag) * s_nli_adj + w_ag * s_agree

        xc = dict(x)
        xc["s_nli_adj"] = s_nli_adj
        xc["s_agree"] = s_agree
        xc["s_comp"] = s_comp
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


def _is_redundant_chapter(it: dict, kept: list[dict], e_lut: dict) -> bool:
    e_it = e_lut[it["kalimat"]]
    sig_it = it["_sig"]
    for prev in kept:
        cos_sim = float(e_lut[prev["kalimat"]] @ e_it)
        if int(it["unit"]) == int(prev["unit"]):
            if cos_sim >= 0.68:
                return True
            if sig_it.get("subj") and sig_it["subj"] == prev["_sig"].get("subj") and cos_sim >= 0.58:
                return True
        else:
            if cos_sim >= 0.80:
                return True
    return False


def select_consensus_chapter_v6b(
    cands: list[dict],
    pools_by_unit: dict[int, dict[str, list[str]]],
    gen_keys: list[str],
    gen_shifts: dict[str, float],
    cfg_pol: dict,
    emb_lut_or_enc,
    fallback_cands: list[dict] | None = None,
) -> list[dict]:
    """Seleksi tingkat-chapter berbasis konsensus lintas-arsitektur + anti-redundansi + Top-1 Rescue."""
    w_ag = float(cfg_pol["w_ag"])
    tau_cons = float(cfg_pol["tau_cons"])
    tau_floor = float(cfg_pol["tau_floor"])
    top_k = int(cfg_pol.get("top_k", 5))
    rescue_top1 = bool(cfg_pol.get("rescue_top1", True))

    e_lut = _prepare_emb_lut(cands, pools_by_unit, emb_lut_or_enc, fallback_cands=fallback_cands)
    sig_cache: dict[str, dict] = {}
    scored = _score_consensus_cands(cands, pools_by_unit, gen_keys, gen_shifts, w_ag, e_lut, sig_cache)
    eligible = [x for x in scored if x["s_comp"] >= tau_cons and x["s_nli_adj"] >= tau_floor]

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
            scored_fb = _score_consensus_cands(fallback_cands, pools_by_unit, gen_keys, gen_shifts, w_ag, e_lut, sig_cache)
            if scored_fb:
                kept = [scored_fb[0]]

    kept.sort(key=lambda z: (int(z["unit"]), int(z["pos"]), -GEN_PRIO_V6B.get(z["gen"], 0), int(z["_ord"])))
    return kept


def select_v9_primary_hybrid_v6b(
    cands: list[dict],
    pools_by_unit: dict[int, dict[str, list[str]]],
    gen_shifts: dict[str, float],
    cfg_hyb: dict,
    emb_lut_or_enc,
    fallback_cands: list[dict] | None = None,
) -> list[dict]:
    """Tier 1 v9L inti (>=tau_std) + Tier 2 suplemen v6/v8L ketat terverifikasi + Rescue lintas-generator."""
    gen_keys = ["v6", "v9L", "v8L"]
    w_ag = float(cfg_hyb.get("w_ag", 0.24))
    tau_std = float(cfg_hyb["tau_std"])
    tau_sup_nli = float(cfg_hyb["tau_sup_nli"])
    tau_sup_agree = float(cfg_hyb["tau_sup_agree"])
    top_k = int(cfg_hyb.get("top_k", 5))
    rescue_top1 = bool(cfg_hyb.get("rescue_top1", True))

    e_lut = _prepare_emb_lut(cands, pools_by_unit, emb_lut_or_enc, fallback_cands=fallback_cands)
    sig_cache: dict[str, dict] = {}
    scored = _score_consensus_cands(cands, pools_by_unit, gen_keys, gen_shifts, w_ag, e_lut, sig_cache)

    tier1 = [x for x in scored if x["gen"] == "v9L" and x["s_nli_adj"] >= tau_std]
    tier1.sort(key=lambda z: (round(z["s_comp"], 8), round(z["s_nli_adj"], 8), -int(z["pos"])), reverse=True)

    kept: list[dict] = []
    for it in tier1:
        if len(kept) >= top_k:
            break
        if not _is_redundant_chapter(it, kept, e_lut):
            kept.append(it)

    if len(kept) < top_k:
        tier2 = [
            x
            for x in scored
            if x["gen"] in ("v6", "v8L") and x["s_nli_adj"] >= tau_sup_nli and x["s_agree"] >= tau_sup_agree
        ]
        tier2.sort(
            key=lambda z: (round(z["s_comp"], 8), round(z["s_nli_adj"], 8), GEN_PRIO_V6B.get(z["gen"], 0), -int(z["pos"])),
            reverse=True,
        )
        for it in tier2:
            if len(kept) >= top_k:
                break
            e_it = e_lut[it["kalimat"]]
            sig_it = it["_sig"]
            dup = False
            for prev in kept:
                cos_sim = float(e_lut[prev["kalimat"]] @ e_it)
                if int(it["unit"]) == int(prev["unit"]):
                    subj_it = sig_it.get("subj", "")
                    subj_prev = prev["_sig"].get("subj", "")
                    if not (subj_it and subj_prev and subj_it != subj_prev and cos_sim < 0.45):
                        dup = True
                        break
                else:
                    if cos_sim >= 0.80:
                        dup = True
                        break
            if not dup:
                kept.append(it)

    if not kept and rescue_top1:
        if scored:
            kept = [scored[0]]
        elif fallback_cands:
            scored_fb = _score_consensus_cands(fallback_cands, pools_by_unit, gen_keys, gen_shifts, w_ag, e_lut, sig_cache)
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

    assert normalisasi_partikel_tokoh_v6b("설민수은 한성옥는 집에 간다.") == "설민수는 한성옥은 집에 간다."
    assert normalisasi_partikel_tokoh_v6b("지수원과 김인섭은 학교에 간다.") == "지수원과 김인섭은 학교에 간다."
    print("Normalisasi partikel test: OK", flush=True)

    df_dlg = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df_dlg["teks"] = df_dlg["teks"].astype(str).str.replace("\n", " ")
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_U4.KB_MODEL, "tokenizer.json"))
    tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")

    st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device="cuda", local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    pv6b = PenyaringV6b(tokoh["pembicara"].tolist(), enc)

    R_at = pd.read_csv("acuan/adegan_latih_atomik.csv", encoding="utf-8-sig")
    assert len(R_at) == 806

    gold_rej_extra = Counter()
    gold_rej_full = Counter()
    total_gold_sents = 0
    ch_ctx_cache = {}
    unit_map_all = {}

    for c, g in R_at.groupby("chapter", sort=False):
        d_ch = df_dlg[df_dlg["chapter"] == c]
        ch_ctx = pv6b.prepare_chapter(d_ch)
        ch_ctx_cache[c] = ch_ctx
        U = adegan.unit_chapter(d_ch, tok_seg)
        for r in g.itertuples():
            uno = int(r.unit)
            u_df = U[uno - 1]
            unit_map_all[(c, uno)] = u_df
            for s in SPLIT(str(r.ringkasan_ko)):
                total_gold_sents += 1
                sn = normalisasi_partikel_tokoh_v6b(s)
                lo5, _, _, _ = pv6b.cek_satu_v5(sn, ch_ctx)
                lo6b, al6b, _, _ = pv6b.cek_satu_v6b(s, ch_ctx, u_df=u_df)
                if not lo6b:
                    gold_rej_full[al6b.split(":")[0]] += 1
                    if lo5:
                        gold_rej_extra[al6b.split(":")[0]] += 1

    print(f"Total gold sents: {total_gold_sents}")
    print(f"gold_rejections (extra v6b over v5): {sum(gold_rej_extra.values())} {dict(gold_rej_extra)}")
    print(f"gold_rejections (full cek_satu_v6b): {sum(gold_rej_full.values())} {dict(gold_rej_full)}")
    assert sum(gold_rej_extra.values()) == 0, f"Extra v6b rejections on gold: {gold_rej_extra}"

    d6 = json.loads(Path("evaluasi_manusia/opsi_c_tahap6/data_nli_v6.json").read_text(encoding="utf-8"))
    val_uji = [ex for ex in d6["examples"] if ex["split"] == "val_uji"]
    v5_ok = [ex for ex in val_uji if ex.get("lolos_v5", True)]
    for ex in val_uji:
        c = ex["chapter"]
        uno = int(ex["unit"])
        if c not in ch_ctx_cache:
            d_ch = df_dlg[df_dlg["chapter"] == c]
            ch_ctx_cache[c] = pv6b.prepare_chapter(d_ch)
            for ui, u_df in enumerate(adegan.unit_chapter(d_ch, tok_seg), 1):
                unit_map_all[(c, ui)] = u_df
    uji_rej_extra = Counter()
    uji_v6b_ok = 0
    for ex in v5_ok:
        c = ex["chapter"]
        uno = int(ex["unit"])
        lo6b, al6b, _, _ = pv6b.cek_satu_v6b(ex["kalimat"], ch_ctx_cache[c], u_df=unit_map_all[(c, uno)])
        if lo6b:
            uji_v6b_ok += 1
        else:
            uji_rej_extra[al6b.split(":")[0]] += 1
    print(f"VAL_UJI_10 lolos_v5={len(v5_ok)} | lolos_v6b={uji_v6b_ok} | extra_rejections={dict(uji_rej_extra)}")
    assert uji_v6b_ok == len(v5_ok), f"Extra rejections on VAL_UJI_10: {uji_rej_extra}"


if __name__ == "__main__":
    _self_verify()
