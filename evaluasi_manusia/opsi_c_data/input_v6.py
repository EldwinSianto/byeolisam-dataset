"""input_v6.py — Praproses masukan deterministik v6 (100% Non-LLM):
- Fix tag (내레이션) bagi narasi oleh tokoh bernama
- Pemetaan label keluarga (X's mom/dad -> X 엄마/아빠) & anon_cNNN -> 인물A/B/...
- Pemisah lompatan panel (---) saat jarak panel >= 3
- Header aktif tokoh & alias per unit: [등장: ...]
- Estimasi lawan bicara presisi tinggi (A→B:) berbasis vokatif & ping-pong 2 tokoh
"""
from collections import Counter
import importlib.util
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if not Path("data/dialog.csv").exists():
    os.chdir(ROOT)

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_U4 = _load_mod("_v6_u4", ROOT / "evaluasi_manusia/uji_latih_terbaik_v4/util_v4.py")

KB_MODEL = _U4.KB_MODEL
T5_BASE_MODEL = _U4.T5_BASE_MODEL
DILARANG = _U4.DILARANG
TOKO_NAMA = _U4.TOKO_NAMA
SPLIT = _U4.SPLIT
is_pure_noise = _U4.is_pure_noise
normalisasi_teks_v3 = _U4.normalisasi_teks_v3
_norm_cmp = _U4._norm_cmp

ALIAS_TO_FULL = {
    "지수": "지수원",
    "얼빵이": "지수원",
    "설효": "설효림",
    "오노": "오인호",
    "빡미": "박미진",
    "섭섭이": "김인섭",
    "레골라스": "송세나",
    "하랑": "김하랑",
    "하랑이": "김하랑",
    "진우": "최진우",
}
FULL_TO_ALIASES: dict[str, list[str]] = {}
for _al, _full in ALIAS_TO_FULL.items():
    FULL_TO_ALIASES.setdefault(_full, []).append(_al)

AMBIG_SHORT2 = {"우리", "수정"}

_RE_NAMED_KOR = re.compile(r"[가-힣]{2,4}")
_RE_FAMILY = re.compile(r"^([가-힣]{2,4})'s\s+(mom|dad)$")
_RE_TYPO_V6 = [
    (re.compile(r"말씨움"), "말싸움"),
    (re.compile(r"상딩한"), "상당한"),
]
_PARTICLES_AFTER_ALIAS = r"(?:아|야|이|가|은|는|을|를|의|에게|한테|와|과|랑|도|만)?(?![가-힣])"


def normalisasi_teks_v6(teks: str) -> str:
    s = normalisasi_teks_v3(teks)
    for pat, rep in _RE_TYPO_V6:
        s = pat.sub(rep, s)
    return s


def nama_kr_v6(sp: str, anon_map: dict[str, str]) -> tuple[str, bool]:
    """Kembalikan (nama_tampil, is_named_actor)."""
    sp = str(sp).strip()
    if _RE_NAMED_KOR.fullmatch(sp):
        return sp, True
    if sp == "Narration":
        return "내레이션", False
    m = _RE_FAMILY.fullmatch(sp)
    if m:
        rel = "엄마" if m.group(2) == "mom" else "아빠"
        return f"{m.group(1)} {rel}", True
    if sp.startswith("anon_c"):
        if sp not in anon_map:
            idx = len(anon_map)
            suf = chr(ord("A") + idx) if idx < 26 else f"_{idx + 1}"
            anon_map[sp] = f"인물{suf}"
        return anon_map[sp], False
    return "누군가", False


def _alias_in_blob(alias: str, blob: str) -> bool:
    return bool(re.search(rf"(?<![가-힣]){re.escape(alias)}{_PARTICLES_AFTER_ALIAS}", blob))


def _terms_for_actor(nm: str, short2_count: Counter) -> list[str]:
    terms = [nm]
    for al in FULL_TO_ALIASES.get(nm, []):
        if al not in terms:
            terms.append(al)
    if _RE_NAMED_KOR.fullmatch(nm) and len(nm) == 3:
        s2 = nm[1:]
        if s2 not in AMBIG_SHORT2 and short2_count.get(s2, 0) == 1 and s2 not in terms:
            terms.append(s2)
    return sorted(terms, key=len, reverse=True)


def format_unit_v6_lines(u, include_header: bool = True, return_meta: bool = False):
    """Bangun daftar baris input_v6 deterministik untuk 1 unit adegan."""
    anon_map: dict[str, str] = {}
    rows: list[dict] = []

    for r in u.itertuples():
        raw_t = re.sub(r"\s+", " ", str(r.teks).replace("\n", " ")).strip()
        if is_pure_noise(raw_t):
            continue
        t = normalisasi_teks_v6(raw_t)
        if is_pure_noise(t):
            continue

        nm, is_named = nama_kr_v6(r.pembicara, anon_map)
        tag = "" if nm == "내레이션" else {
            "pikiran": "(속마음)",
            "narasi": "(내레이션)",
            "tulisan": "(글)",
        }.get(r.tipe, "")
        panel = int(r.panel)
        key = (str(r.pembicara), str(r.tipe))
        nc = _norm_cmp(t)

        if rows and rows[-1]["key"] == key:
            np_ = _norm_cmp(rows[-1]["isi"])
            panel_diff = panel - rows[-1]["last_panel"]
            if str(r.pembicara) != "Unknown" and panel_diff < 3:
                if len(nc) >= 3 and (nc == np_ or (len(nc) >= 5 and nc in np_)):
                    rows[-1]["last_panel"] = max(rows[-1]["last_panel"], panel)
                    continue
                if len(np_) >= 5 and np_ in nc:
                    rows[-1]["isi"] = t
                else:
                    rows[-1]["isi"] += " " + t
                rows[-1]["last_panel"] = max(rows[-1]["last_panel"], panel)
                continue
            if str(r.pembicara) == "Unknown" and len(nc) >= 12 and nc == np_:
                continue

        gap_before = bool(rows) and (panel - rows[-1]["last_panel"] >= 3)
        rows.append(
            {
                "key": key,
                "nm": nm,
                "is_named": is_named,
                "tipe": str(r.tipe),
                "tag": tag,
                "isi": t,
                "first_panel": panel,
                "last_panel": panel,
                "gap_before": gap_before,
            }
        )

    if not rows:
        fallback = adegan.teks_unit(u).splitlines()
        return (fallback, {"n_rows": len(fallback), "fallback": True}) if return_meta else fallback

    active_actors = list(dict.fromkeys(r["nm"] for r in rows if r["is_named"]))
    unit_blob = " ".join(r["isi"] for r in rows)
    short2_count = Counter(nm[1:] for nm in active_actors if _RE_NAMED_KOR.fullmatch(nm) and len(nm) == 3)

    # Header tokoh & alias aktif
    header = None
    if include_header and active_actors:
        entries = []
        for nm in active_actors:
            als = []
            for al in FULL_TO_ALIASES.get(nm, []):
                if _alias_in_blob(al, unit_blob) and al not in als:
                    als.append(al)
            if _RE_NAMED_KOR.fullmatch(nm) and len(nm) == 3:
                s2 = nm[1:]
                if s2 not in AMBIG_SHORT2 and short2_count[s2] == 1 and s2 not in als and _alias_in_blob(s2, unit_blob):
                    als.append(s2)
            als = als[:2]
            entries.append(f"{nm}({','.join(als)})" if als else nm)
        header = f"[등장: {', '.join(entries)}]"

    # Precompile pola vokatif per tokoh aktif
    voc_pats: dict[str, re.Pattern] = {}
    for nm in active_actors:
        terms = _terms_for_actor(nm, short2_count)
        pat = "|".join(re.escape(x) for x in terms)
        voc_pats[nm] = re.compile(rf"(?<![가-힣])(?:야\s+)?(?:{pat})(?:아|야)?(?=[,!?\s.~]|$)")

    # Tentukan chunk batas '---' dan indeks giliran ucapan lokal
    chunk_id = 0
    for idx, r in enumerate(rows):
        if r["gap_before"]:
            chunk_id += 1
        r["chunk"] = chunk_id

    out_lines: list[str] = []
    if header:
        out_lines.append(header)

    n_nar_tag = 0
    n_gap = 0
    n_arrow = 0
    n_family = sum(1 for nm in active_actors if " 엄마" in nm or " 아빠" in nm)
    n_anon = sum(1 for r in rows if r["nm"].startswith("인물"))

    for i, r in enumerate(rows):
        if r["gap_before"]:
            out_lines.append("---")
            n_gap += 1
        if r["tag"] == "(내레이션)":
            n_nar_tag += 1

        addressee = None
        if r["is_named"] and r["tipe"] == "ucapan":
            # Aturan 1: vokatif eksplisit unik
            cands = [b for b in active_actors if b != r["nm"] and voc_pats[b].search(r["isi"])]
            if len(cands) == 1:
                addressee = cands[0]
            else:
                # Aturan 2: ping-pong lokal 2 tokoh ketat sejak '---' terakhir (maks 4 giliran ucapan)
                cur_chunk = r["chunk"]
                speech_win = [
                    rows[k]
                    for k in range(i + 1)
                    if rows[k]["chunk"] == cur_chunk and rows[k]["tipe"] == "ucapan"
                ][-4:]
                if len(speech_win) >= 2:
                    prev_sp = speech_win[-2]
                    if (
                        prev_sp["is_named"]
                        and prev_sp["nm"] != r["nm"]
                        and (r["first_panel"] - prev_sp["last_panel"] <= 2)
                        and all(x["is_named"] and x["nm"] in {r["nm"], prev_sp["nm"]} for x in speech_win)
                    ):
                        addressee = prev_sp["nm"]

        if addressee:
            n_arrow += 1
            out_lines.append(f"{r['nm']}→{addressee}: {r['isi']}")
        else:
            out_lines.append(f"{r['nm']}{r['tag']}: {r['isi']}")

    if return_meta:
        meta = {
            "n_lines": len(out_lines),
            "n_nar_tag": n_nar_tag,
            "n_gap": n_gap,
            "n_arrow": n_arrow,
            "n_family": n_family,
            "n_anon": n_anon,
            "has_header": header is not None,
            "fallback": False,
        }
        return out_lines, meta
    return out_lines


def format_unit_v6(u, include_header: bool = True) -> str:
    return "\n".join(format_unit_v6_lines(u, include_header=include_header))


def _self_test():
    import numpy as np
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from transformers import PreTrainedTokenizerFast

    sys.stdout.reconfigure(encoding="utf-8")
    df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan")
    ad = pd.read_csv("acuan/adegan_latih.csv", encoding="utf-8-sig")
    met = pd.read_csv("ringkasan/metrik.csv", encoding="utf-8-sig")
    setel_chs = sorted(met[met["set"] == "setel"]["nama"].unique().tolist())

    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(KB_MODEL, "tokenizer.json"))
    tok_t5 = PreTrainedTokenizerFast(
        tokenizer_file=hf_hub_download(T5_BASE_MODEL, "tokenizer.json"),
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )

    lens = []
    empty = 0
    stats = {"nar_tag": 0, "gap": 0, "arrow": 0, "family": 0, "anon": 0, "arrow_cnt": 0}
    examples: dict[str, tuple[str, int, str]] = {}

    for grp_name, ch_units in [
        ("adegan_latih", list(ad.groupby("chapter"))),
        ("setel", [(c, None) for c in setel_chs]),
    ]:
        for c, g in ch_units:
            U = adegan.unit_chapter(df[df["chapter"] == c], tok_seg)
            targets = [(int(r.unit), U[r.unit - 1]) for r in g.itertuples()] if g is not None else [(i + 1, u) for i, u in enumerate(U)]
            for uno, u in targets:
                lines, meta = format_unit_v6_lines(u, include_header=True, return_meta=True)
                txt = "\n".join(lines)
                if not txt.strip():
                    empty += 1
                n_tok = len([i for i in tok_t5(txt)["input_ids"] if i != 1]) + 1
                if grp_name == "adegan_latih":
                    lens.append(n_tok)
                    stats["nar_tag"] += int(meta["n_nar_tag"] > 0)
                    stats["gap"] += int(meta["n_gap"] > 0)
                    stats["arrow"] += int(meta["n_arrow"] > 0)
                    stats["arrow_cnt"] += meta["n_arrow"]
                    stats["family"] += int(meta["n_family"] > 0)
                    stats["anon"] += int(meta["n_anon"] > 0)
                    if "nar_tag" not in examples and meta["n_nar_tag"] > 0 and n_tok <= 450:
                        examples["nar_tag"] = (c, uno, txt)
                    if "gap" not in examples and meta["n_gap"] > 0 and n_tok <= 450:
                        examples["gap"] = (c, uno, txt)
                    if "family_alias" not in examples and (meta["n_family"] > 0 or ("(" in lines[0] and lines[0].startswith("[등장:"))) and n_tok <= 450:
                        examples["family_alias"] = (c, uno, txt)
                    if "arrow2" not in examples and meta["n_arrow"] >= 3 and meta["n_gap"] == 0 and n_tok <= 450:
                        examples["arrow2"] = (c, uno, txt)

    arr = np.array(lens)
    over_1000 = int((arr > 1000).sum())
    print(f"Total unit adegan_latih: {len(arr)} | unit kosong: {empty}")
    print(
        f"Panjang token T5 (806 latih): median={np.median(arr):.1f}, p95={np.percentile(arr, 95):.1f}, "
        f"p99={np.percentile(arr, 99):.1f}, max={arr.max()}, >1000={over_1000} ({over_1000/len(arr):.2%})"
    )
    print(
        f"Cakupan fitur v6 (806 unit): (내레이션)={stats['nar_tag']} ({stats['nar_tag']/len(arr):.1%}), "
        f"gap '---'={stats['gap']} ({stats['gap']/len(arr):.1%}), unit bertanda '→'={stats['arrow']} ({stats['arrow']/len(arr):.1%}, total {stats['arrow_cnt']} baris), "
        f"keluarga={stats['family']}, anon={stats['anon']}"
    )
    for tag, (c, uno, txt) in examples.items():
        print(f"\n=== CONTOH [{tag}] {c} unit {uno} ===")
        print(txt)

    assert empty == 0, "Ada unit kosong!"
    assert over_1000 / len(arr) < 0.05, f"Terlalu banyak >1000 token: {over_1000}"


if __name__ == "__main__":
    _self_test()
