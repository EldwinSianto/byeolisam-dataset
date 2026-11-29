"""input_v6.py — Pemformat masukan & pemuat dataset standalone untuk summarization Byeolisam-shop.

Hanya bergantung pada pustaka standar Python + pandas + numpy (tanpa dependensi skrip eksperimen lain).
Fitur praproses deterministik v6:
- Menandai (내레이션) [narasi], (속마음) [pikiran batin], dan (글) [tulisan] bagi tokoh bernama
- Memetakan label keluarga (X's mom/dad -> X 엄마/아빠) & figuran anon_cNNN -> 인물A/B/...
- Menyisipkan pemisah lompatan panel (---) saat jarak panel >= 3
- Menambahkan header tokoh aktif & alias per unit: [등장: ...]
- Mengestimasi lawan bicara presisi tinggi (A→B:) berbasis vokatif & ping-pong 2 tokoh
"""
from collections import Counter
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

BUANG_SP = {"SFX", "Komik dalam komik"}
TIPE_OK = {"ucapan", "pikiran", "narasi", "tulisan"}

POLA_WAKTU = re.compile(
    r"요일|날|시각|시점|아침|점심|저녁|밤|새벽|방과|다음|\d+년|\d+월|\d+일|집|학교|교실|건물|공원|병원|가게|^\(.*\)$"
)
JEDA, MIN_BALON, MAKS_TOK = 2.5, 6, 700

RE_PURE_NOISE = re.compile(r"[\s.,!?~…;:\-'\"·•()\[\]<>♡♥☆★ㅋㅎㅠㅜㅡ_+=/*#@$%^&|\\zZ]+")
RE_CREDIT = re.compile(
    r"글\s*/?\s*그림\s*[:：]?\s*여노|글/그림|채색\s*도움|별이삼[샵삽삼]|naver\.com|instagram|^\s*작가님",
    re.I,
)
SPLIT = lambda t: [k.strip() for k in re.split(r"(?<=[.!?])\s+", str(t).strip()) if k.strip()]

OCR_SLANG_RULES = [
    (re.compile(r"이\s*ㅅㄲ들"), "이 녀석들"),
    (re.compile(r"저\s*ㅅㄲ들"), "저 녀석들"),
    (re.compile(r"그\s*ㅅㄲ들"), "그 녀석들"),
    (re.compile(r"이\s*ㅅㄲ"), "이 녀석"),
    (re.compile(r"저\s*ㅅㄲ"), "저 녀석"),
    (re.compile(r"그\s*ㅅㄲ"), "그 녀석"),
    (re.compile(r"개\s*ㅅㄲ"), "녀석"),
    (re.compile(r"ㅅㄲ들"), "녀석들"),
    (re.compile(r"(?<![가-힣])ㅅㄲ(?=[가이의을를도은는와과랑한테])"), "녀석"),
    (re.compile(r"ㅈㄴ"), "엄청"),
    (re.compile(r"(?<![가-힣])ㅈㄹ"), "난리"),
    (re.compile(r"(?<![가-힣])ㅈㅂ(?![가-힣])"), "제발"),
    (re.compile(r"쩐ㄸ|찐ㄸ|ㅉ따"), "찐따"),
    (re.compile(r"야ㄷ(?=[을이은는도\s,.?!]|$)"), "야동"),
    (re.compile(r"피ㅅ(?=\s*붙)"), "피스"),
    (re.compile(r"ㅂㅅ들"), "너희들"),
    (re.compile(r"(?<![가-힣])(ㅂㅅ아|ㅅㄲ야|ㅅ꺄|ㅅ까|ㅅ카|ㅆ아|새꺄|붕신아|봉신아)(?![가-힣])"), ""),
    (re.compile(r"(?<![가-힣])(ㅅㅂ|ㅆㅂ|ㅆ발|ㅆㅂㄹ|ㅅㅂㄹ|ㅆㅂㄴ|ㅆㄴ|ㅈ까)(?![가-힣])"), ""),
    (re.compile(r"(?<![가-힣])개(?=(네|랑|도|한테|\s*친구|\s*귀엽|\s*중딩|가\s*언제))"), "걔"),
    (re.compile(r"김스"), "깁스"),
    (re.compile(r"강\s*가자"), "걍 가자"),
    (re.compile(r"강애(?=\s*좀)"), "걍 애"),
    (re.compile(r"강\s*버티자"), "걍 버티자"),
    (re.compile(r"(?<![가-힣])강가(?=[.,\s?!]|$)"), "걍 가"),
    (re.compile(r"(?<![가-힣])쌈(?=들|\s*진짜)"), "쌤"),
    (re.compile(r"울해(?=\s*신설)"), "올해"),
    (re.compile(r"미를(?=\s*순)"), "미룰"),
    (re.compile(r"인났(?=더니|다)"), "일어났"),
    (re.compile(r"줄려"), "졸려"),
    (re.compile(r"줄리네"), "졸리네"),
]

_RE_CMP_STRIP = re.compile(r"[\s.,!?~…\"'·]+")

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


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    return BASE_DIR / p


def is_pure_noise(teks: str) -> bool:
    s = str(teks).strip()
    return len(RE_PURE_NOISE.sub("", s)) == 0 or bool(RE_CREDIT.search(s))


def normalisasi_teks_v3(teks: str) -> str:
    s = re.sub(r"\s+", " ", str(teks).replace("\n", " ")).strip()
    for pat, rep in OCR_SLANG_RULES:
        s = pat.sub(rep, s)
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"\s+([,.?!])", r"\1", s)
    s = re.sub(r"^\s*[,]+\s*", "", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def normalisasi_teks_v6(teks: str) -> str:
    s = normalisasi_teks_v3(teks)
    for pat, rep in _RE_TYPO_V6:
        s = pat.sub(rep, s)
    return s


def _norm_cmp(s: str) -> str:
    return _RE_CMP_STRIP.sub("", str(s))


def nama_kr(sp) -> str:
    return sp if re.fullmatch(r"[가-힣]{2,4}", str(sp)) else {"Narration": "내레이션"}.get(sp, "누군가")


def baris(r) -> str:
    nm = nama_kr(r.pembicara)
    if nm != "내레이션":
        nm += {"pikiran": "(속마음)", "tulisan": "(글)"}.get(r.tipe, "")
    return f"{nm}: {str(r.teks).replace(chr(10), ' ')}"


def teks_unit(u: pd.DataFrame) -> str:
    return "\n".join(baris(r) for r in u.itertuples())


def _panjang(d: pd.DataFrame, tok=None) -> int:
    if tok is None:
        return sum(max(1, len(baris(r)) // 2) for r in d.itertuples())
    if hasattr(tok, "tokenize"):
        return sum(len(tok.tokenize(baris(r))) + 1 for r in d.itertuples())
    return sum(len(tok(baris(r))) + 1 for r in d.itertuples())


def _potong(d: pd.DataFrame, tok=None, maks_tok: int = MAKS_TOK) -> list[pd.DataFrame]:
    if len(d) < 2 * MIN_BALON or _panjang(d, tok) <= maks_tok:
        return [d]
    g = d.posisi_persen.diff().fillna(0).values
    tengah = len(d) / 2
    skor = [g[i] - 0.01 * abs(i - tengah) if MIN_BALON <= i <= len(d) - MIN_BALON else -1e9 for i in range(len(d))]
    i = int(np.argmax(skor))
    return _potong(d.iloc[:i], tok, maks_tok) + _potong(d.iloc[i:], tok, maks_tok)


def unit_chapter(d: pd.DataFrame, tok=None, maks_tok: int = MAKS_TOK) -> list[pd.DataFrame]:
    """Memecah 1 chapter dialog (urut baca) menjadi daftar DataFrame per unit adegan."""
    d = d[d.tipe.isin(TIPE_OK) & ~d.pembicara.isin(BUANG_SP)].reset_index(drop=True)
    if d.empty:
        return []
    g = d.posisi_persen.diff().fillna(99).values
    cap = (
        d.pembicara.eq("Narration")
        & d.teks.astype(str).str.len().le(20)
        & d.teks.astype(str).str.contains(POLA_WAKTU)
    ).values
    b = (g >= JEDA) | cap
    for i in range(1, len(b)):
        if cap[i] and cap[i - 1] and g[i] < JEDA:
            b[i] = False
    sid = np.cumsum(b) - 1
    grup = [d[sid == k] for k in np.unique(sid)]
    gab: list[pd.DataFrame] = []
    for x in grup:
        if gab and len(x) < MIN_BALON:
            gab[-1] = pd.concat([gab[-1], x])
        elif gab and len(gab[-1]) < MIN_BALON:
            gab[-1] = pd.concat([gab[-1], x])
        else:
            gab.append(x)
    hasil: list[pd.DataFrame] = []
    for x in gab:
        hasil += _potong(x, tok, maks_tok)
    return hasil


def nama_kr_v6(sp, anon_map: dict[str, str]) -> tuple[str, bool]:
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


def format_unit_v6_lines(u: pd.DataFrame, include_header: bool = True, return_meta: bool = False):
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
        fallback = teks_unit(u).splitlines()
        return (fallback, {"n_rows": len(fallback), "fallback": True}) if return_meta else fallback

    active_actors = list(dict.fromkeys(r["nm"] for r in rows if r["is_named"]))
    unit_blob = " ".join(r["isi"] for r in rows)
    short2_count = Counter(nm[1:] for nm in active_actors if _RE_NAMED_KOR.fullmatch(nm) and len(nm) == 3)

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

    voc_pats: dict[str, re.Pattern] = {}
    for nm in active_actors:
        terms = _terms_for_actor(nm, short2_count)
        pat = "|".join(re.escape(x) for x in terms)
        voc_pats[nm] = re.compile(rf"(?<![가-힣])(?:야\s+)?(?:{pat})(?:아|야)?(?=[,!?\s.~]|$)")

    chunk_id = 0
    for r in rows:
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
            cands = [b for b in active_actors if b != r["nm"] and voc_pats[b].search(r["isi"])]
            if len(cands) == 1:
                addressee = cands[0]
            else:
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


def format_unit_v6(u: pd.DataFrame, include_header: bool = True) -> str:
    return "\n".join(format_unit_v6_lines(u, include_header=include_header))


def ambil_unit(df_dialog: pd.DataFrame, chapter: str, balon_awal: str, balon_akhir: str) -> pd.DataFrame:
    """Ambil potongan DataFrame dialog terfilter untuk 1 unit berdasarkan bubble_id inklusif."""
    ch_df = df_dialog[df_dialog["chapter"] == chapter].sort_values("urutan")
    filt = ch_df[ch_df["tipe"].isin(TIPE_OK) & ~ch_df["pembicara"].isin(BUANG_SP)].reset_index(drop=True)
    id_to_idx = {str(bid): idx for idx, bid in enumerate(filt["bubble_id"].tolist())}
    i0 = id_to_idx[str(balon_awal)]
    i1 = id_to_idx[str(balon_akhir)]
    if i1 < i0:
        raise ValueError(f"Indeks balon terbalik pada {chapter}: {balon_awal} ({i0}) > {balon_akhir} ({i1})")
    return filt.iloc[i0 : i1 + 1].reset_index(drop=True)


def muat_dataset_latih(
    dialog_path: str | Path = "data/dialog.csv",
    target_path: str | Path = "acuan/adegan_latih_atomik.csv",
    splits_path: str | Path = "splits.json",
    include_header: bool = True,
) -> pd.DataFrame:
    """Muat pasangan (input_v6, target_atomik, target_lama) lengkap dengan split train/val."""
    df_dialog = pd.read_csv(_resolve_path(dialog_path), encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df_target = pd.read_csv(_resolve_path(target_path), encoding="utf-8-sig")
    with open(_resolve_path(splits_path), encoding="utf-8") as f:
        splits = json.load(f)

    train_set = set(splits["train_at_chs"])
    val_set = set(splits["val_chs"])

    by_ch: dict[str, tuple[pd.DataFrame, dict[str, int]]] = {}
    for ch, g in df_dialog.groupby("chapter", sort=False):
        filt = g[g["tipe"].isin(TIPE_OK) & ~g["pembicara"].isin(BUANG_SP)].reset_index(drop=True)
        id_to_idx = {str(bid): idx for idx, bid in enumerate(filt["bubble_id"].tolist())}
        by_ch[str(ch)] = (filt, id_to_idx)

    records = []
    for r in df_target.itertuples():
        ch = str(r.chapter)
        if ch in train_set:
            sp_name = "train"
        elif ch in val_set:
            sp_name = "val"
        else:
            sp_name = "other"

        filt, id_to_idx = by_ch[ch]
        i0 = id_to_idx[str(r.balon_awal)]
        i1 = id_to_idx[str(r.balon_akhir)]
        u = filt.iloc[i0 : i1 + 1]
        records.append(
            {
                "chapter": ch,
                "unit": int(r.unit),
                "split": sp_name,
                "n_balon": int(r.n_balon),
                "input_v6": format_unit_v6(u, include_header=include_header),
                "target_atomik": str(r.ringkasan_ko),
                "target_lama": str(r.ringkasan_lama),
            }
        )

    return pd.DataFrame(records, columns=["chapter", "unit", "split", "n_balon", "input_v6", "target_atomik", "target_lama"])


if __name__ == "__main__":
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ds = muat_dataset_latih()
    n_tot = len(ds)
    n_tr = int((ds["split"] == "train").sum())
    n_va = int((ds["split"] == "val").sum())
    n_empty_x = int((ds["input_v6"].str.strip() == "").sum())
    n_empty_y = int((ds["target_atomik"].str.strip() == "").sum())

    print(f"Total unit: {n_tot} | train: {n_tr} | val: {n_va} | empty_x: {n_empty_x} | empty_y: {n_empty_y}")
    assert n_tot == 806, f"Expected 806 units, got {n_tot}"
    assert n_tr == 743, f"Expected 743 train units, got {n_tr}"
    assert n_va == 63, f"Expected 63 val units, got {n_va}"
    assert n_empty_x == 0 and n_empty_y == 0

    ex = ds[(ds["chapter"] == "ch017") & (ds["unit"] == 1)].iloc[0]
    print("\n=== CONTOH ch017 Unit 1 ===")
    print("[INPUT_V6]\n" + ex["input_v6"])
    print("\n[TARGET_ATOMIK]\n" + ex["target_atomik"])
