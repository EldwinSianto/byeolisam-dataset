"""bersih_dan_entitas.py — utilitas bersama B+C v2: bersih_gabung_v2, batchim entity swap, pembalik negasi, & premise NLI."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

import adegan

KB_MODEL = "EbanLee/kobart-summary-v3"
T5_BASE_MODEL = "dudcjs2779/dialogue-summarization-T5"
T5_LARGE_MODEL = "lcw99/t5-large-korean-text-summary"
NLI_BASE_MODEL = "Huffon/klue-roberta-base-nli"

DILARANG = {f"ch{i:03d}" for i in range(1, 17)} | {"ch173"}
VAL_CHS = {"ch017", "ch041", "ch042", "ch066", "ch094", "ch114", "ch117", "ch142", "ch163", "ch178", "ch206", "ch217"}

RE_PURE_NOISE = re.compile(r"[\s.,!?~…;:\-'\"·•()\[\]<>♡♥☆★ㅋㅎㅠㅜㅡ_+=/*#@$%^&|\\zZ]+")
RE_CREDIT = re.compile(
    r"글\s*/?\s*그림\s*[:：]?\s*여노|글/그림|채색\s*도움|별이삼[샵삽삼]|naver\.com|instagram|^\s*작가님",
    re.I,
)
SPLIT = lambda t: [k.strip() for k in re.split(r"(?<=[.!?])\s+", str(t).strip()) if k.strip()]


def split_clauses(sent: str) -> list[str]:
    """Pecah kalimat majemuk menjadi klausa hanya jika tiap potongan >= 8 karakter."""
    parts = [p.strip() for p in re.split(r"(?<=고),\s+|(?<=며)\s+|(?<=지만),\s+|(?<=는데),\s+|(?<=자),\s+", sent.strip()) if p.strip()]
    if len(parts) >= 2 and all(len(p) >= 8 for p in parts):
        return parts
    return [sent.strip()]


def has_batchim(ch: str) -> bool:
    code = ord(ch)
    if 0xAC00 <= code <= 0xD7A3:
        return ((code - 0xAC00) % 28) != 0
    return False


def is_pure_noise(teks: str) -> bool:
    s = str(teks).strip()
    return len(RE_PURE_NOISE.sub("", s)) == 0 or bool(RE_CREDIT.search(s))


def bersih_gabung_v2_lines(u) -> list[str]:
    """Pembersihan konservatif (buang noise + kredit komik) & gabung balon berurutan (kecuali Unknown)."""
    rows = []
    for r in u.itertuples():
        t = re.sub(r"\s+", " ", str(r.teks).replace("\n", " ")).strip()
        if is_pure_noise(t):
            continue
        nm = adegan.nama_kr(r.pembicara)
        tag = "" if nm == "내레이션" else {"pikiran": "(속마음)", "tulisan": "(글)"}.get(r.tipe, "")
        key = (r.pembicara, r.tipe)
        if rows and rows[-1][0] == key and r.pembicara != "Unknown":
            rows[-1][2] += " " + t
        else:
            rows.append([key, nm + tag, t])
    if not rows:
        return adegan.teks_unit(u).splitlines()
    return [f"{lbl}: {isi}" for _, lbl, isi in rows]


def bersih_gabung_v2(u) -> str:
    return "\n".join(bersih_gabung_v2_lines(u))


# Pool nama Korea sintetis (disjoint dengan tokoh Byeolisam, dikelompokkan per panjang & batchim)
_RAW_P3_BAT = [
    "강태훈", "고현민", "곽도윤", "구본혁", "권민준", "남궁찬", "노재원", "도성민", "류건우", "문시형",
    "민경석", "박지훈", "배준영", "백승현", "변우진", "서정훈", "손민혁", "송현석", "신동현", "심재현",
    "안태영", "엄기훈", "오세훈", "우태민", "유성민", "윤재훈", "이서준", "임도현", "장민석", "전우성",
    "정하준", "조성민", "주현우", "차민준", "최강민", "탁영훈", "표시환", "한도윤", "허준혁", "홍석민",
    "강서연", "고은진", "권수연", "나예진", "문채원", "박하은", "서지민", "송다은", "신유진", "윤서현",
]
_RAW_P3_NOBAT = [
    "강민서", "고은우", "구시우", "권지후", "남유나", "노하린", "도윤아", "류지호", "문서아", "민시우",
    "박도하", "배수아", "백지우", "변서하", "서이수", "손유주", "송지아", "신하늘", "심채아", "안소율",
    "양다혜", "어지유", "오연우", "우서연", "유하윤", "윤지후", "이시우", "임하리", "장서아", "전유리",
    "정서우", "조아라", "주예나", "차은우", "최리아", "탁소희", "표지유", "한지아", "허유나", "홍서희",
    "강유나", "고다희", "권시아", "남지유", "문하윤", "박소미", "서하린", "송채아", "신지우", "윤아라",
]
_RAW_P2_BAT = ["가을", "겨울", "다온", "도원", "라온", "미르", "바다", "보람", "산들", "시온", "연우", "예찬", "이든", "주원", "하율", "한결"]
_RAW_P2_NOBAT = ["가희", "나리", "다래", "도아", "라미", "모아", "보라", "사라", "소라", "수아", "아라", "연아", "유나", "지아", "하늬", "하루"]

tk_df = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
TOKO_NAMA = sorted(
    {str(n) for n in tk_df[tk_df["jenis"] == "tokoh bernama"]["pembicara"] if re.fullmatch(r"[가-힣]{2,4}", str(n))},
    key=len,
    reverse=True,
)
TOKO_SET = set(TOKO_NAMA) | {n[1:] for n in TOKO_NAMA if len(n) == 3}

POOL3_BAT = [n for n in _RAW_P3_BAT if has_batchim(n[-1]) and n not in TOKO_SET and n[1:] not in TOKO_SET]
POOL3_NOBAT = [n for n in _RAW_P3_NOBAT if not has_batchim(n[-1]) and n not in TOKO_SET and n[1:] not in TOKO_SET]
POOL2_BAT = [n for n in _RAW_P2_BAT if has_batchim(n[-1]) and n not in TOKO_SET]
POOL2_NOBAT = [n for n in _RAW_P2_NOBAT if not has_batchim(n[-1]) and n not in TOKO_SET]
ALL_POOL_NAMES = set(TOKO_NAMA) | set(POOL3_BAT) | set(POOL3_NOBAT) | set(POOL2_BAT) | set(POOL2_NOBAT)

SKIP_GIVEN = {"우리", "수정", "한결", "기량"}
ALIAS_CHAR = {
    "설효": "설효림",
    "지수": "지수원",
    "오노": "오인호",
    "빡미": "박미진",
    "섭섭이": "김인섭",
    "하랑이": "김하랑",
    "하랑": "김하랑",
    "진우": "최진우",
}


def build_swap_map(x_text: str, y_text: str, rng) -> dict[str, str]:
    gab = x_text + "\n" + y_text
    ada = [nm for nm in TOKO_NAMA if nm in gab]
    for al, full in ALIAS_CHAR.items():
        if al in gab and full not in ada and full in TOKO_NAMA:
            ada.append(full)
    if not ada:
        return {}
    p3b, p3n = list(POOL3_BAT), list(POOL3_NOBAT)
    p2b, p2n = list(POOL2_BAT), list(POOL2_NOBAT)
    rng.shuffle(p3b); rng.shuffle(p3n); rng.shuffle(p2b); rng.shuffle(p2n)
    mapping = {}
    for nm in ada:
        bat = has_batchim(nm[-1])
        if len(nm) == 2:
            rep = (p2b if bat else p2n).pop()
        else:
            rep = (p3b if bat else p3n).pop()
        mapping[nm] = rep
    return mapping


def apply_swap(text: str, mapping: dict[str, str]) -> str:
    if not mapping:
        return text
    tok_map = dict(mapping)
    for full, rep in mapping.items():
        if len(full) == 3 and len(rep) == 3:
            g = full[1:]
            if g not in SKIP_GIVEN and g not in tok_map:
                tok_map[g] = rep[1:]
    if "설효림" in mapping:
        tok_map["설효"] = mapping["설효림"][:2]
    if "지수원" in mapping:
        tok_map["지수"] = mapping["지수원"][:2]
    if "오인호" in mapping:
        tok_map["오노"] = mapping["오인호"][1:]
    if "박미진" in mapping:
        tok_map["빡미"] = mapping["박미진"][1:]
    if "김인섭" in mapping:
        tok_map["섭섭이"] = mapping["김인섭"][1:] + ("이" if has_batchim(mapping["김인섭"][-1]) else "")
    if "김하랑" in mapping:
        tok_map["하랑이"] = mapping["김하랑"][1:] + ("이" if has_batchim(mapping["김하랑"][-1]) else "")
        tok_map["하랑"] = mapping["김하랑"][1:]
    if "최진우" in mapping:
        tok_map["진우"] = mapping["최진우"][1:]
    keys = sorted(tok_map.keys(), key=len, reverse=True)
    pat = re.compile(r"(?<![가-힣])(" + "|".join(map(re.escape, keys)) + r")")
    return pat.sub(lambda m: tok_map[m.group(1)], text)


PARTICLE_BAT_TO_NOBAT = {"은": "는", "이": "가", "을": "를", "과": "와", "이랑": "랑", "아": "야"}
PARTICLE_NOBAT_TO_BAT = {v: k for k, v in PARTICLE_BAT_TO_NOBAT.items()}


def replace_names_with_particles(text: str, rep_dict: dict[str, str]) -> str:
    keys = sorted(rep_dict.keys(), key=len, reverse=True)
    pat = re.compile(r"(?<![가-힣])(" + "|".join(map(re.escape, keys)) + r")(이랑|은|는|이|가|을|를|과|와|랑|아|야)?")

    def _sub(m):
        old_n = m.group(1)
        part = m.group(2) or ""
        new_n = rep_dict[old_n]
        if part:
            b_old = has_batchim(old_n[-1])
            b_new = has_batchim(new_n[-1])
            if b_old and not b_new:
                part = PARTICLE_BAT_TO_NOBAT.get(part, part)
            elif not b_old and b_new:
                part = PARTICLE_NOBAT_TO_BAT.get(part, part)
        return new_n + part

    return pat.sub(_sub, text)


def extract_names_in_text(text: str, cand_names) -> list[str]:
    if not cand_names:
        return []
    pat = re.compile(r"(?<![가-힣])(" + "|".join(map(re.escape, sorted(cand_names, key=len, reverse=True))) + r")")
    seen = []
    for m in pat.finditer(text):
        nm = m.group(1)
        if nm not in seen:
            seen.append(nm)
    return seen


NEG_PAIRS = [
    (re.compile(r"(?<![가-힣])안\s+([가-힣]{1,6})"), r"\1"),
    (re.compile(r"(?<![가-힣])못\s+([가-힣]{1,6})"), r"\1"),
    (re.compile(r"지\s+않는다"), "는다"),
    (re.compile(r"지\s+않았다"), "았다"),
    (re.compile(r"지\s+않는다고"), "는다고"),
    (re.compile(r"하지\s+않"), "하"),
    (re.compile(r"하지\s+못"), "하"),
    (re.compile(r"(?<![가-힣])없다(?=[.\s]|$)"), "있다"),
    (re.compile(r"(?<![가-힣])없다고"), "있다고"),
    (re.compile(r"(?<![가-힣])없어"), "있어"),
    (re.compile(r"(?<![가-힣])있다(?=[.\s]|$)"), "없다"),
    (re.compile(r"(?<![가-힣])있다고"), "없다고"),
    (re.compile(r"한다고"), "안 한다고"),
    (re.compile(r"한다(?=[.,\s]|$)"), "안 한다"),
    (re.compile(r"했다(?=[.,\s]|$)"), "안 했다"),
    (re.compile(r"간다(?=[.,\s]|$)"), "안 간다"),
    (re.compile(r"갔다(?=[.,\s]|$)"), "안 갔다"),
    (re.compile(r"온다(?=[.,\s]|$)"), "안 온다"),
    (re.compile(r"왔다(?=[.,\s]|$)"), "안 왔다"),
    (re.compile(r"좋아한다"), "좋아하지 않는다"),
    (re.compile(r"사귄다"), "사귀지 않는다"),
    (re.compile(r"만난다"), "만나지 않는다"),
    (re.compile(r"받는다"), "받지 않는다"),
    (re.compile(r"준다(?=[.,\s]|$)"), "주지 않는다"),
    (re.compile(r"믿는다"), "믿지 않는다"),
    (re.compile(r"싶어한다"), "싶어하지 않는다"),
    (re.compile(r"한다며"), "안 한다며"),
]


def flip_negation(sent: str) -> str | None:
    """Membalik polaritas negasi secara konservatif pada satu kalimat ringkasan Korea."""
    for pat, rep in NEG_PAIRS:
        if pat.search(sent):
            cand = pat.sub(rep, sent, count=1)
            if cand != sent:
                return re.sub(r"\s{2,}", " ", cand).strip()
    return None


def make_premise(sent: str, line_pool: list[str], E_pool, enc, top_k: int = 8) -> str:
    """Ambil top-k baris paling mirip dari line_pool menjaga urutan kronologis."""
    if not line_pool:
        return ""
    e = enc([sent])[0]
    sim = E_pool @ e
    k = min(top_k, len(line_pool))
    top_idx = sorted(np.argsort(-sim)[:k].tolist())
    return "\n".join(line_pool[j] for j in top_idx)
