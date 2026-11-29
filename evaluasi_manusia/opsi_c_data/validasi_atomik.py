"""validasi_atomik.py — Validator ketat target fakta atomik untuk acuan/adegan_latih_atomik.csv (Tahap 1 Opsi C)."""
import argparse
import importlib.util
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if not Path("data/dialog.csv").exists():
    os.chdir(ROOT)

import pandas as pd
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_IV6 = _load_mod("_va_iv6", Path(__file__).resolve().parent / "input_v6.py")
_P5 = _load_mod("_va_p5", ROOT / "evaluasi_manusia/uji_opsi_a_15ch/pipeline_v5.py")
_U4 = _IV6._U4

DILARANG = _IV6.DILARANG
REM15 = {
    "ch146", "ch164", "ch169", "ch171", "ch173",
    "ch176", "ch182", "ch184", "ch189", "ch191",
    "ch196", "ch203", "ch207", "ch211", "ch216",
}
CADANGAN8 = {"ch158", "ch165", "ch172", "ch177", "ch181", "ch188", "ch204", "ch208"}

TOKO_NAMA = sorted(_IV6.TOKO_NAMA, key=len, reverse=True)
KNOWN_NAMES_CORRUPT = set(TOKO_NAMA) | {n[1:] for n in TOKO_NAMA if len(n) == 3} | _U4.HUMAN_GENERIC

RE_JAMO = re.compile(r"[ㄱ-ㅎㅏ-ㅣ]")
RE_COMPOUND_SUBJ2 = re.compile(
    r"(?<!상지)(?<!구달)(?<!계정)(?<!봤)(?:고|며|면서|자|지만|는데|으나|더니|다가)\s+"
    r"(?![가-힣]{1,3}(?:다|라)는\s)[가-힣]{2,4}(?:은|는|이|가)\s"
)
RE_COMPOUND_CONN = re.compile(r"(?:하자|지만|는데|으나|더니|며|면서|다가)\s")
RE_CONJ_START = re.compile(r"(?<![가-힣])(?:그리고|그러나|하지만|그런데)\s")
RE_HAGO_CONN = re.compile(r"하고\s+(?!있다|있었|있|싶|있으|말|계)")
RE_PRONOUN = re.compile(r"(?<![가-힣])(그는|그녀는|그가|그녀가|그를|그녀를|그에게|그녀에게|그의|그녀의)(?![가-힣])")

SHORT_ALIASES = [
    "설효", "효림", "인섭", "수원", "진수", "민수", "리나", "진경", "미진",
    "기량", "애라", "희준", "대규", "광운", "한결", "준현", "시후", "철규",
    "수지", "지성", "창범", "용진", "이안", "인호", "오노", "얼빵이", "빡미",
    "섭섭이", "레골라스", "범준", "성옥", "세나", "혁주",
]
_SHORT_ALT = "|".join(re.escape(x) for x in sorted(SHORT_ALIASES, key=len, reverse=True))
RE_SHORT_ALIAS = re.compile(rf"(?<![가-힣])({_SHORT_ALT})(?=(?:은|는|이|가|을|를|의|에게|한테|와|과|랑|도|야|아)?(?:[\s.]|$))")

GENERIC_ACTORS = (
    "선생님", "학주", "담임", "친구들", "아이들", "학생들", "선배들", "후배들",
    "남자애들", "여자애들", "사람들", "모두", "누군가", "내레이션", "진행자",
    "부모님", "남매", "형들", "일행", "상지고", "구달고",
    "학생주임", "선생", "미술 선생님", "문학 선생님", "체육 선생님",
    "여학생", "여학생들", "남학생", "남학생들", "반 친구", "반 친구들",
    "신입생", "다른 신입생", "친구", "후배", "선배", "한 아이",
    "가게 주인", "다른 손님", "주위 사람들", "주변 아이들", "다른 반 아이들",
    "1학년 아이들", "나국중 후배들", "구달공고", "구달", "학교 방송",
    "두 사람", "세 사람", "한 가족", "박상화", "김광철", "밍키", "슈퍼상지어",
)
TIME_LOC_PREFIXES = sorted(
    [
        "5월에", "다음 날", "일요일에", "주말에", "토요일에", "시험 기간에", "수학여행에서",
        "중학교 때", "과거에", "밤에", "저녁에", "아침에", "급식 시간에", "야자 시간에",
        "자습 시간에", "체육 시간에", "방과 후에", "병원에서", "집에서", "학교에서",
        "공원에서", "매점에서", "수선집에서", "빙수집에서", "오락실에서", "노래방에서",
        "화장실에서", "계단에서",
    ],
    key=len,
    reverse=True,
)
_TOKO_ALT = "|".join(re.escape(x) for x in TOKO_NAMA)
_GEN_ALT = "|".join(re.escape(x) for x in sorted(GENERIC_ACTORS, key=len, reverse=True))
_TIME_ALT = "|".join(re.escape(x) for x in TIME_LOC_PREFIXES)

_SUBJ_TOKEN = rf"(?:{_TOKO_ALT}|[가-힣]{{2,4}}\s+(?:엄마|아빠)|인물[A-Z]|{_GEN_ALT})"
RE_START_SUBJ = re.compile(rf"^{_SUBJ_TOKEN}(?:은|는|이|가|과|와|랑|도|의|들)?(?![가-힣])")
RE_START_TIME = re.compile(rf"^(?:{_TIME_ALT})(?:\s+|,\s*)")
RE_SUBJ_ANYWHERE = re.compile(rf"(?<![가-힣]){_SUBJ_TOKEN}(?:은|는|이|가|과|와|랑|도)")

RE_START_NAMED = re.compile(rf"^({_TOKO_ALT}|[가-힣]{{2,4}}\s+(?:엄마|아빠))(?:은|는|이|가|도)?(?![가-힣])")
RE_SPOKEN_TO_OTHER = re.compile(
    r"(?:에게|한테)\s+.*(?:말한다|묻는다|답한다|소리친다|따진다|물어본다|부탁한다|경고한다|권한다|제안한다)\."
)
RE_THOUGHT_END = re.compile(r"속으로\s+생각한다\.")


def make_ch_ctx(d_ch: pd.DataFrame) -> dict:
    ch_sp3 = {
        str(n).strip()
        for n in d_ch["pembicara"].unique()
        if len(str(n).strip()) == 3 and re.fullmatch(r"[가-힣]{3}", str(n).strip())
    }
    ch_voc = {nm[1:] + suf for nm in ch_sp3 for suf in ("아", "야")}
    ch_blob = " ".join(d_ch["teks"].astype(str).tolist())
    return {"ch_sp3": ch_sp3, "ch_voc": ch_voc, "ch_blob": ch_blob}


def validate_row(
    ringkasan_atomik: str,
    u_df: pd.DataFrame,
    known_names: set[str],
    tok_t5,
    d_ch: pd.DataFrame | None = None,
    ch_ctx: dict | None = None,
) -> list[str]:
    errs: list[str] = []
    txt = str(ringkasan_atomik or "").strip()
    if not txt:
        return ["empty"]

    sents = _IV6.SPLIT(txt)
    if len(sents) < 1 or len(sents) > 4:
        errs.append(f"n_sents:{len(sents)}")

    n_tok = len(tok_t5(txt)["input_ids"])
    if n_tok > 124:
        errs.append(f"max_tok:{n_tok}")

    if ch_ctx is None:
        ch_ctx = make_ch_ctx(d_ch if d_ch is not None else u_df)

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

    for si, s in enumerate(sents, 1):
        if len(s) < 10 or len(s) > 95:
            errs.append(f"s{si}_len:{len(s)}")
        if not s.endswith(".") or s.endswith("?.") or s.endswith("!."):
            errs.append(f"s{si}_end")
        if s.endswith("?") or s.endswith("!"):
            errs.append(f"s{si}_qex")
        if RE_JAMO.search(s):
            errs.append(f"s{si}_jamo")
        if re.search(r"(?<!\d):(?!\d)|:\s", s):
            errs.append(f"s{si}_colon")
        if "," in s:
            errs.append(f"s{si}_comma")
        if RE_COMPOUND_SUBJ2.search(s):
            errs.append(f"s{si}_compound_subj2")
        if RE_COMPOUND_CONN.search(s):
            errs.append(f"s{si}_compound_conn")
        if RE_CONJ_START.search(s):
            errs.append(f"s{si}_conj")
        if RE_HAGO_CONN.search(s):
            errs.append(f"s{si}_hago_conn")
        mp = RE_PRONOUN.search(s)
        if mp:
            errs.append(f"s{si}_pronoun:{mp.group(1)}")

        s_mask = s.replace("수원역", "역사앞").replace("기량껏", "최선껏")
        ma = RE_SHORT_ALIAS.search(s_mask)
        if ma:
            errs.append(f"s{si}_short_alias:{ma.group(1)}")

        # Cek nama korup / vokatif berpartikel seperti PenyaringV5
        for mc in _P5.RE_CAND_TOK.finditer(s):
            tok = mc.group(1)
            if tok in known_names or tok in KNOWN_NAMES_CORRUPT:
                continue
            if len(tok) == 4 and tok[:3] in KNOWN_NAMES_CORRUPT and tok[3] in ("만", "도", "랑", "와", "과"):
                continue
            if tok in ch_ctx["ch_voc"]:
                errs.append(f"s{si}_voc_corrupt:{tok}")
                break
            if tok not in ch_ctx["ch_blob"] and len(tok) in (3, 4) and any(_P5.lev1(tok, nm) for nm in ch_ctx["ch_sp3"]):
                errs.append(f"s{si}_lev1_corrupt:{tok}")
                break

        # Subjek eksplisit di awal atau setelah keterangan waktu/tempat singkat
        if not RE_START_SUBJ.match(s):
            mt = RE_START_TIME.match(s)
            if not (mt and RE_SUBJ_ANYWHERE.search(s[mt.end() :])):
                errs.append(f"s{si}_no_explicit_subj")

        # Konsistensi ucapan vs pikiran/narasi
        mn = RE_START_NAMED.match(s)
        if mn:
            subj = mn.group(1)
            if subj not in ucapan_sp and subj in internal_sp and RE_SPOKEN_TO_OTHER.search(s):
                errs.append(f"s{si}_speech_mismatch:{subj}")
            if subj not in internal_sp and subj in ucapan_sp and RE_THOUGHT_END.search(s):
                errs.append(f"s{si}_thought_mismatch:{subj}")

    return errs


def _prepare_resources():
    df_d = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan")
    ad_orig = pd.read_csv("acuan/adegan_latih.csv", encoding="utf-8-sig")
    met = pd.read_csv("ringkasan/metrik.csv", encoding="utf-8-sig")
    uji_chs = set(met[met["set"] == "uji"]["nama"].unique())
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_IV6.KB_MODEL, "tokenizer.json"))
    tok_t5 = PreTrainedTokenizerFast(
        tokenizer_file=hf_hub_download(_IV6.T5_BASE_MODEL, "tokenizer.json"),
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )

    unit_map: dict[tuple[str, int], tuple[pd.DataFrame, pd.DataFrame, dict]] = {}
    for c, g in ad_orig.groupby("chapter"):
        d_ch = df_d[df_d["chapter"] == c]
        U = adegan.unit_chapter(d_ch, tok_seg)
        ctx = make_ch_ctx(d_ch)
        for r in g.itertuples():
            u = U[int(r.unit) - 1]
            assert (u.bubble_id.iloc[0], u.bubble_id.iloc[-1]) == (r.balon_awal, r.balon_akhir), (c, r.unit)
            unit_map[(c, int(r.unit))] = (u, d_ch, ctx)
    return ad_orig, uji_chs, tok_t5, unit_map


def cmd_cek_csv(csv_path: Path, audit_mode: bool = False):
    ad_orig, uji_chs, tok_t5, unit_map = _prepare_resources()
    df_in = pd.read_csv(csv_path, encoding="utf-8-sig")
    assert len(df_in) == 806, f"Jumlah baris bukan 806: {len(df_in)}"
    key_cols = ["chapter", "unit", "balon_awal", "balon_akhir", "n_balon"]
    assert df_in[key_cols].equals(ad_orig[key_cols]), "Kolom identitas unit tidak identik 1-ke-1 dengan adegan_latih.csv!"
    leaked = set(df_in["chapter"]) & (DILARANG | uji_chs | REM15 | CADANGAN8)
    assert not leaked, f"Kebocoran chapter terlarang: {sorted(leaked)}"

    cnt = Counter()
    bad_rows = []
    sent_counts = []
    for r in df_in.itertuples():
        u, d_ch, ctx = unit_map[(r.chapter, int(r.unit))]
        txt = str(r.ringkasan_ko)
        sent_counts.append(len(_IV6.SPLIT(txt)))
        errs = validate_row(txt, u, KNOWN_NAMES_CORRUPT, tok_t5, d_ch=d_ch, ch_ctx=ctx)
        if errs:
            bad_rows.append((f"{r.chapter}#{r.unit}", errs, txt))
            for e in errs:
                tag = e.split(":", 1)[0]
                tag = re.sub(r"^s\d+_", "", tag)
                cnt[tag] += 1

    print(
        f"{'[AUDIT ASLI]' if audit_mode else '[VALIDASI CSV]'} {csv_path}: total=806, lulus={806 - len(bad_rows)} "
        f"({(806 - len(bad_rows))/806:.1%}), gagal={len(bad_rows)}, rata_kal={sum(sent_counts)/len(sent_counts):.2f}"
    )
    print("Rincian jenis pelanggaran:", dict(cnt.most_common()))
    for k, es, txt in bad_rows[:10]:
        print(f"  - {k}: {es[:4]} | {txt[:110]}")
    if not audit_mode and bad_rows:
        sys.exit(1)


def cmd_cek_json_dir(json_dir: Path, out_fail: Path | None):
    ad_orig, uji_chs, tok_t5, unit_map = _prepare_resources()
    assert not (set(ad_orig["chapter"]) & (DILARANG | uji_chs | REM15 | CADANGAN8))

    merged: dict[str, str] = {}
    for jp in sorted(json_dir.glob("out_*.json")):
        obj = json.loads(jp.read_text(encoding="utf-8"))
        for it in obj.get("items", []):
            merged[str(it["key"])] = str(it["ringkasan_atomik"])

    fails = []
    cnt = Counter()
    for r in ad_orig.itertuples():
        key = f"{r.chapter}#{int(r.unit)}"
        u, d_ch, ctx = unit_map[(r.chapter, int(r.unit))]
        draft = merged.get(key, "")
        errs = ["missing"] if not draft else validate_row(draft, u, KNOWN_NAMES_CORRUPT, tok_t5, d_ch=d_ch, ch_ctx=ctx)
        if errs:
            fails.append({"key": key, "draft_gagal": draft, "errors": errs})
            for e in errs:
                tag = re.sub(r"^s\d+_", "", e.split(":", 1)[0])
                cnt[tag] += 1

    print(f"[CEK JSON DIR] terisi={len(merged)}/806, lulus={806 - len(fails)}/806, gagal={len(fails)} | {dict(cnt.most_common())}")
    if out_fail:
        out_fail.write_text(json.dumps({"total_fail": len(fails), "fails": fails}, ensure_ascii=False, indent=2), encoding="utf-8")
    if fails:
        sys.exit(2)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-asli", action="store_true")
    ap.add_argument("--cek", type=Path, default=None)
    ap.add_argument("--cek-json-dir", type=Path, default=None)
    ap.add_argument("--out-fail", type=Path, default=None)
    args = ap.parse_args()
    if args.audit_asli:
        cmd_cek_csv(Path("acuan/adegan_latih.csv"), audit_mode=True)
    elif args.cek:
        cmd_cek_csv(args.cek, audit_mode=False)
    elif args.cek_json_dir:
        cmd_cek_json_dir(args.cek_json_dir, args.out_fail)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
