"""glosarium_bertahap.py — Generator glosarium karakter, julukan otomatis (4 gerbang),
dan pemantau evolusi sikap bertahap per chapter (100% tanpa LLM besar & bebas kamus komik).

Fitur utama:
  1. Nol hardcode tokoh/alias: daftar tokoh & romanisasi diturunkan otomatis dari kolom pembicara.
  2. Deteksi julukan kausal 4 gerbang (Kiwi POS + kemurnian target & lintas-chapter + bukti Jamo/pihak ke-3
     + pemisahan "Julukan Umum" vs "Panggilan Khusus"). Julukan hanya aktif sejak chapter pengunciannya.
  3. Snapshot sikap bertahap ch001..chN menggunakan KLUE-NLI & KR-SBERT pada jendela bergeser (sliding window)
     20 chapter terakhir (atau 15 balon terakhir bila jarang bertemu) sehingga bebas spoiler cerita ke depan.

Contoh pemakaian:
  python glosarium_bertahap.py
  python glosarium_bertahap.py --sampai ch035
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

import numpy as np
import pandas as pd
import torch
from kiwipiepy import Kiwi
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEV = "cuda" if torch.cuda.is_available() else "cpu"
NLI_MODEL = "Huffon/klue-roberta-base-nli"
SBERT_MODEL = "snunlp/KR-SBERT-V40K-klueNLI-augSTS"

BUKAN = {"Unknown", "Narration", "SFX", "Komik dalam komik", "?", "nan", ""}

MIN_PAIR_CUM = 6
MIN_CHAR_CUM = 10
WINDOW_CHAPTERS = 20
WINDOW_MIN_TEXTS = 12
WINDOW_FALLBACK_TEXTS = 15

SOPAN_RE = re.compile(r"(?:요|니다|니까|세요|죠|시오)[.!?~…\s]*$")
MAKI_RE = re.compile(r"ㅅㅂ|ㅆㅂ|씨발|시발|ㅂㅅ|병신|붕신|봉신|새끼|새꺄|새키|존나|좆|ㅈㄴ|ㅈㄹ|ㅆ발|ㅅㄲ|개새")
RAGU_RE = re.compile(r"\.\.|…")
TAWA_RE = re.compile(r"[ㅋㅎ]{2,}")

LEX_SUKA = re.compile(r"좋아하|좋아해|예쁘|이쁘|귀엽|설레|사랑|멋지|멋있|잘생|첫사랑|반하|흑기사|여신|사귀")
LEX_PEDULI = re.compile(r"미안|고맙|감사|괜찮|걱정|도와|챙기|조심|위로|다치|아프")
LEX_KESAL = re.compile(r"짜증|싫어|싫다|빡치|열받|화나|양아치|소름|닥치|꺼지|죽을래|뒤질|찢어|한심|변태|역겹|쓰레기|꺼져")
LEX_TAKUT = re.compile(r"무섭|무서|쫄|살벌|불안|긴장|떨리|도망|눈치|죄송")

NLI_HYPOS = {
    "nli_suka": "화자는 상대방을 좋아하거나 애정을 느낀다.",
    "nli_kesal": "화자는 상대방에게 화가 나거나 적대적이다.",
    "nli_hormat": "화자는 상대방에게 예의를 갖추어 정중하게 대한다.",
    "nli_peduli": "화자는 상대방을 걱정하거나 미안해하며 배려한다.",
    "nli_akrab": "화자는 상대방과 편하게 농담하고 친밀하다.",
    "nli_takut": "화자는 상대방을 무서워하거나 주눅 들어 있다.",
}

VOCATIVE_HINTS_GENERIC = [
    ("선배님", "kakak kelas terhormat"),
    ("선배", "kakak kelas (senior)"),
    ("형님", "abang / bos (sopan-akrab)"),
    ("선생님", "guru / Bapak-Ibu Guru (hormat)"),
    ("쌤", "guru (santai)"),
    ("형", "abang (kakak laki-laki)"),
    ("오빠", "oppa / kakak laki-laki"),
    ("누나", "nuna / kakak perempuan"),
    ("언니", "eonni / kakak perempuan"),
    ("야", "hei / eh (informal sebaya)"),
    ("임마", "hei bocah / brengsek akrab"),
    ("새끼", "brengsek / bangsat (kasar)"),
    ("ㅅㄲ", "brengsek / bocah (kasar disensor)"),
    ("찐따", "cupu / pecundang (ejekan)"),
    ("친구", "teman (canggung/menyindir)"),
    ("너", "kamu (informal)"),
    ("니", "lo / kau (kasar informal)"),
]

STOP_VOC = {
    "야", "너", "니", "임마", "인마", "얌마", "새끼", "새꺄", "새키", "미친놈", "미친년", "병신", "찐따",
    "바보", "멍청이", "친구", "형", "형님", "오빠", "누나", "언니", "선배", "선배님", "선생님", "쌤",
    "엄마", "아빠", "어머니", "아버지", "아저씨", "아줌마", "할머니", "할아버지", "얘", "쟤", "걔",
    "저기", "여기", "거기", "진짜", "아니", "아냐", "맞아", "잠깐", "설마", "근데", "그래서", "우리",
    "너네", "여러분", "애들", "인간", "놈", "년", "자식", "녀석", "대박", "헐", "뭐야", "뭔데",
    "어이", "이봐", "잠만", "미안", "고마워", "감사", "안녕", "제발", "빨리", "그만", "오늘", "내일",
    "지금", "어제", "누구", "어디", "언제", "무슨", "그래", "그럼", "역시", "혹시", "일단", "그냥",
}

CHOSUNG = ["g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h"]
JUNGSUNG = [
    "a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae",
    "oe", "yo", "u", "wo", "we", "wi", "yu", "eu", "ui", "i",
]
JONGSUNG = [
    "", "k", "k", "ks", "n", "nj", "nh", "t", "l", "lk", "lm", "lb", "ls", "lt",
    "lp", "lh", "m", "p", "ps", "t", "t", "ng", "t", "t", "k", "t", "p", "t",
]
SURNAME_MAP = {
    "김": "Kim", "이": "Lee", "박": "Park", "최": "Choi", "정": "Jung", "강": "Kang",
    "조": "Jo", "윤": "Yoon", "장": "Jang", "임": "Lim", "한": "Han", "오": "Oh",
    "서": "Seo", "신": "Shin", "권": "Kwon", "황": "Hwang", "안": "An", "송": "Song",
    "전": "Jeon", "홍": "Hong", "유": "Yoo", "고": "Ko", "문": "Moon", "양": "Yang",
    "손": "Son", "배": "Bae", "백": "Baek", "허": "Heo", "남": "Nam", "심": "Shim",
    "노": "Noh", "하": "Ha", "곽": "Kwak", "성": "Sung", "차": "Cha", "주": "Joo",
    "우": "Woo", "구": "Koo", "마": "Ma", "설": "Seol", "원": "Won", "지": "Ji",
}

PREF_VOC = r"(?:^(?:야|어이|어|오|아)[,\s]+|^)"
PAT_VOC_PART = re.compile(PREF_VOC + r"([가-힣]{2,4})(아|야)(?=[,\!\?\~…\s]|$)")
PAT_BARE_PUNC = re.compile(PREF_VOC + r"([가-힣]{2,5})(?=[,\!\?~]+(?:\s|$))")
PAT_3RD = re.compile(r"(?<![가-힣])([가-힣]{2,5})(은|는|이|가|한테|랑|도)(?=[,\s.?!~]|$)")

# Pola umum bahasa Korea untuk deteksi relasi sosial (100% tanpa kamus tokoh)
COMMON_SHORT_STOP = {
    "우리", "하나", "사랑", "하늘", "하루", "미래", "여름", "가을", "겨울", "바다", "소리", "마음", "기쁨", "행복",
}
_SAFE_SHORT_CACHE: dict[str, bool] = {}

PAT_VOC_PARENT = re.compile(r"(?:^(?:엄마|어머니|아빠|아버지)(?=[,!\?~…]+(?:\s|$)|$)|[,\s](?:엄마|어머니|아빠|아버지)(?=[!\?~….]+$|$))")
PAT_CHILD_CALL = re.compile(r"(?:^우리\s*(?:딸|아들)(?=[,!\?~…\s]|$)|^(?:아들|딸)(?=[,!\?~…]+(?:\s|$)|$)|[,\s](?:아들|딸)(?=[!\?~….]+$|$))")
PAT_SIB_EXPLICIT = re.compile(r"남매|친오빠|친형|친누나|친언니|친동생")
PAT_HOME_FAMILY = re.compile(
    r"우리\s*집|우리집|우리\s*엄마|우리\s*오빠|우리\s*형|우리\s*누나|우리\s*언니|엄마가|엄마는|엄마도|엄마한테|아빠가|아빠는|여동생|남동생|동생한테"
)
PAT_VOC_ELDER = re.compile(r"(?:^|[,\s\"'.…])(오빠|형|형님|누나|언니)(?=(?:[,\s.?!~…]|$|(?:아|야)(?=[,\s.?!~…]|$)))(?!가|는|은|를|도|의|한테|들)")
PAT_VOC_SENIOR = re.compile(r"(?:^|[,\s\"'.…])(선배님|선배)(?=[,\s.?!~…]|$)")
PAT_PARENT_TAG = re.compile(r"^(.+?)'s\s+(mom|dad)$")
PAT_PARENT_KR_TAG = re.compile(r"^(.+?)\s+(어머니|엄마|아버지|아빠)$")

PAT_COUPLE_1P = re.compile(
    r"우리\s*사귀|우리사귀|사귀기로\s*했|너랑\s*사귀고\s*싶|잘\s*사귀고\s*있는\s*우리|우리도?\s*커플링|사랑해\s*여보|이제\s*(?:남친|여친)인데|사귀잖아"
)
PAT_LOVE_ONLY = re.compile(r"사랑해")
PAT_PROPOSAL = re.compile(r"내\s*(?:여친|남친|여자친구|남자친구)\s*해줄래|나랑\s*사귀자")
PAT_PK_CRUSH = re.compile(r"예쁘|이쁘|귀엽|설레|반하|첫사랑|사랑에\s*빠진|좋아\s*죽겠|두근|커플룩|커플록")
PAT_COUPLE_LOOK_PK = re.compile(r"커플룩|커플록")
PAT_BREAKUP_PAIR = re.compile(r"우리\s*헤어지|헤어지자|우린\s*헤어졌|나랑\s*헤어지|사랑은\s*그런\s*형태로\s*끝")
PAT_ROM_PREFILTER = re.compile(r"사귀|커플|남친|여친|첫사랑|좋아해|짝사랑|헤어|결별|깨졌|사랑")


def has_batchim(ch: str) -> bool:
    code = ord(ch) - 0xAC00
    return (code % 28) != 0 if 0 <= code < 11172 else False


def romanize_hangul_syllables(text: str) -> str:
    out = []
    for ch in text:
        code = ord(ch) - 0xAC00
        if 0 <= code < 11172:
            cho = code // 588
            jung = (code % 588) // 28
            jong = code % 28
            out.append(CHOSUNG[cho] + JUNGSUNG[jung] + JONGSUNG[jong])
        else:
            out.append(ch)
    return "".join(out)


def romanize_korean_name(name: str) -> str:
    s = str(name).strip()
    if not s:
        return s
    if "'s " in s:
        head, tail = s.split("'s ", 1)
        return f"{romanize_korean_name(head)}'s {tail}"
    if re.fullmatch(r"[가-힣]{2,4}", s) and s[0] in SURNAME_MAP:
        surname = SURNAME_MAP[s[0]]
        given = romanize_hangul_syllables(s[1:])
        return f"{surname} {given.capitalize()}"
    if re.search(r"[가-힣]", s):
        rom = romanize_hangul_syllables(s)
        return rom.capitalize()
    return s


def to_jamo(s: str) -> list[tuple[str, int]]:
    out = []
    fortis = {1: 0, 4: 3, 8: 7, 10: 9, 13: 12}
    for ch in s:
        code = ord(ch) - 0xAC00
        if 0 <= code < 11172:
            cho = code // 588
            jung = (code % 588) // 28
            jong = code % 28
            out.append(("C", fortis.get(cho, cho)))
            out.append(("V", jung))
            if jong:
                out.append(("J", jong))
    return out


def jamo_sim(cand: str, full_name: str) -> float:
    stem = re.sub(r"(쓰|이|아|야)$", "", cand)
    if len(stem) < 2:
        stem = cand
    jc, jf = set(to_jamo(stem)), set(to_jamo(full_name))
    return len(jc & jf) / len(jc) if jc and jf else 0.0


def is_safe_short_name(sh: str, kiwi: Kiwi) -> bool:
    if sh in _SAFE_SHORT_CACHE:
        return _SAFE_SHORT_CACHE[sh]
    if sh in COMMON_SHORT_STOP:
        _SAFE_SHORT_CACHE[sh] = False
        return False
    toks = kiwi.tokenize(sh)
    if len(toks) == 1 and toks[0].tag in {"NP", "NR", "MAG", "MAJ", "MM", "IC"}:
        _SAFE_SHORT_CACHE[sh] = False
        return False
    _SAFE_SHORT_CACHE[sh] = True
    return True


def infer_named_speakers(df: pd.DataFrame) -> set[str]:
    named = set()
    for spk in df["pembicara"].dropna().astype(str).unique():
        s = spk.strip()
        if s in BUKAN or s.startswith("anon_") or re.fullmatch(r".*\d+$", s):
            continue
        named.add(s)
    return named


def infer_persona_traits(g: dict, rata: dict, pikir_pct: float) -> tuple[str, str]:
    traits = []
    if pikir_pct >= 20.0:
        traits.append("Tokoh Sudut Pandang (banyak monolog batin)")
    if g["sopan"] >= max(12.0, rata["sopan"] * 1.8):
        traits.append("Sopan & menjaga etika")
    elif g["sopan"] <= max(1.0, rata["sopan"] * 0.4) and g["maki"] >= rata["maki"] * 1.3:
        traits.append("Ceplas-ceplos / keras")
    if g["ragu"] >= max(30.0, rata["ragu"] * 1.35):
        traits.append("Peragu / mudah gugup")
    if g["maki"] >= max(6.0, rata["maki"] * 1.5):
        traits.append("Kasar / temperamental")
    elif g["maki"] <= 1.2:
        traits.append("Halus / jarang memaki")
    if g["tawa"] >= max(10.0, rata["tawa"] * 1.35):
        traits.append("Ekspresif & suka bercanda")
    if g["seru"] >= max(20.0, rata["seru"] * 1.35):
        traits.append("Berapi-api / lantang")
    if not traits:
        traits.append("Gaya bicara seimbang / natural")

    if g["sopan"] >= 15.0 and g["maki"] < 1.5:
        default_reg = "Sopan / menghormati ('saya - Kak/Bapak/Ibu')"
    elif g["maki"] >= 6.0:
        default_reg = "Kasar / blak-blakan ('gue - lo')"
    else:
        default_reg = "Santai akrab sebaya ('aku - kamu' / 'gue - lo' ringan)"
    return "; ".join(traits), default_reg


def classify_attitude(feat: dict) -> tuple[str, str]:
    nli_vals = [feat[k] for k in NLI_HYPOS]
    nli_mean = float(np.mean(nli_vals))
    rel = {k: feat[k] - nli_mean for k in NLI_HYPOS}

    s_suka = (
        feat["lex_suka_pk"] * 12.0
        + feat["lex_suka"] * 3.0
        + max(0.0, rel["nli_suka"]) * 1.1
        - feat["lex_kesal_pk"] * 8.0
        - max(0.0, feat["delta_maki"]) * 0.08
    )
    s_peduli = feat["lex_peduli"] * 10.0 + feat["lex_peduli_pk"] * 6.0 + max(0.0, rel["nli_peduli"]) * 1.2
    s_kesal = (
        feat["lex_kesal"] * 11.0
        + feat["lex_kesal_pk"] * 9.0
        + max(0.0, rel["nli_kesal"]) * 1.1
        + max(0.0, feat["delta_maki"]) * 0.08
    )
    s_takut = (
        feat["lex_takut"] * 12.0
        + feat["lex_takut_pk"] * 12.0
        + max(0.0, rel["nli_takut"]) * 1.0
        + (0.18 if (feat["delta_ragu"] >= 6.0 and feat["rasio_pikiran"] >= 0.25) else 0.0)
    )
    s_akrab = (
        max(0.0, feat["delta_tawa"]) * 0.06
        + feat["tawa"] * 0.03
        + max(0.0, rel["nli_akrab"]) * 1.1
        - feat["lex_kesal"] * 5.0
    )

    alasan = []
    if feat["sopan"] >= 20.0:
        if s_takut >= 0.32 or feat["delta_ragu"] >= 5.0:
            label = "Hormat tapi Sungkan / Terintimidasi"
        elif s_suka >= 0.45 or s_peduli >= 0.45:
            label = "Hormat & Hangat (Junior ke Senior)"
        else:
            label = "Hormat / Formal"
        alasan.append(f"sopan={feat['sopan']:.1f}%")
    elif feat["delta_maki"] >= 4.0 and feat["delta_tawa"] >= 5.0 and feat["maki"] >= 10.0:
        label = "Suka Menggoda / Menekan Kasar"
        alasan.append(f"maki={feat['maki']:.1f}%, tawa={feat['tawa']:.1f}%")
    elif (s_takut >= 0.35 and s_kesal >= 0.30) or (feat["lex_takut_pk"] >= 0.03 and feat["rasio_pikiran"] >= 0.25):
        label = "Tertekan / Kesal Diam-diam"
        alasan.append(f"takut={s_takut:.2f}, kesal={s_kesal:.2f}")
    elif s_kesal >= 0.45 and s_peduli >= 0.38:
        label = "Ketus tapi Peduli (Tsundere / Campur)"
        alasan.append(f"kesal={s_kesal:.2f}, peduli={s_peduli:.2f}")
    elif s_kesal >= max(0.50, s_suka + 0.15) or (feat["delta_maki"] >= 3.5 and feat["tawa"] < 9.0):
        label = "Ketus / Bermusuhan"
        alasan.append(f"kesal={s_kesal:.2f}, d_maki={feat['delta_maki']:+.1f}%")
    elif feat["lex_suka_pk"] >= 0.04 and s_suka >= max(0.55, s_kesal + 0.15, s_takut + 0.15):
        label = "Gugup / Mengagumi (Suka)" if (feat["delta_ragu"] >= 2.0 or feat["ragu"] >= 35.0) else "Menyukai / Hangat"
        alasan.append(f"suka_pk={feat['lex_suka_pk']:.2f}, d_ragu={feat['delta_ragu']:+.1f}%")
    elif s_suka >= 0.72 and feat["maki"] <= 2.0 and s_suka >= max(s_kesal, s_akrab) + 0.20:
        label = "Gugup / Mengagumi (Suka)" if feat["delta_ragu"] >= 3.0 else "Menyukai / Hangat"
        alasan.append(f"suka={s_suka:.2f}")
    elif s_takut >= 0.42:
        label = "Sungkan / Waspada"
        alasan.append(f"takut={s_takut:.2f}")
    elif feat["sopan"] >= 8.0 and feat["maki"] < 1.5 and feat["lex_peduli"] >= 0.02:
        label = "Sopan & Peduli"
        alasan.append(f"sopan={feat['sopan']:.1f}%, peduli={s_peduli:.2f}")
    elif s_akrab >= 0.38 or (feat["tawa"] >= 9.0 and feat["lex_kesal"] < 0.03 and feat["delta_maki"] < 3.0):
        label = "Akrab & Suka Bercanda"
        alasan.append(f"tawa={feat['tawa']:.1f}%, d_tawa={feat['delta_tawa']:+.1f}%")
    elif s_peduli >= 0.45:
        label = "Peduli / Mendukung"
        alasan.append(f"peduli={s_peduli:.2f}")
    else:
        label = "Teman Biasa / Netral"
        alasan.append("pola seimbang")

    return label, "; ".join(alasan)


def recommend_register(sp_ab: float, sp_ba: float | None, maki_ab: float, role_ab: str = "") -> str:
    if role_ab == "orang_tua":
        return "Keluarga: Orang Tua -> Anak ('Ibu/Ayah - kamu/Nak')"
    if role_ab == "anak":
        return "Keluarga: Anak -> Orang Tua ('aku - Ibu/Mama/Ayah')"
    if role_ab == "adik_ke_kakak":
        return "Saudara Kandung: Adik -> Kakak ('aku/gue - Bang/Kak')"
    if role_ab == "kakak_ke_adik":
        return "Saudara Kandung: Kakak -> Adik ('abang/kakak - kamu/lo')"
    if role_ab == "saudara":
        return "Saudara Kandung ('aku/gue - Kak/kamu')"
    if role_ab == "pasangan":
        return "Pasangan / Pacar ('aku - kamu / Kak' akrab-romantis)"
    if sp_ab >= 20.0:
        return "Hormat -> Akrab/Senior ('saya - Kak/Senior')"
    if sp_ba is not None and sp_ba >= 20.0 and sp_ab < 8.0:
        return "Senior/Lebih Tinggi -> Sopan ('aku/gue - kamu/dik')"
    if maki_ab >= 7.0:
        return "Kasar / Ketus ('gue - lo' keras)"
    if maki_ab <= 1.2 and sp_ab >= 5.0:
        return "Santai Sopan ('aku - kamu')"
    return "Santai Akrab ('aku - kamu' / 'gue - lo' ringan)"


def extract_vocatives_causal(texts: list[str], target_kr: str, target_aliases: list[str]) -> str:
    if not texts:
        return "-"
    joined = "\n".join(texts)
    found = []
    kinship = {"형", "오빠", "누나", "언니", "선배", "선배님", "형님", "쌤", "선생님"}
    for tok, gl in VOCATIVE_HINTS_GENERIC:
        if tok in kinship:
            cnt = sum(
                1 for t in texts
                if re.search(rf"(?:^|[,\s\"']){re.escape(tok)}(?=[,\s.?!~]|$|아|야|님)", t)
                and not re.search(rf"{re.escape(tok)}(?:가|는|은|를|도|의|한테)", t)
            )
        elif tok in {"친구", "임마", "야", "너", "니"}:
            cnt = len(re.findall(rf"(?<![가-힣]){re.escape(tok)}(?=[가-힣\s,.?!~]|$)", joined))
        else:
            cnt = len(re.findall(re.escape(tok), joined))
        if cnt >= 2:
            found.append((cnt, f"{tok} [{gl}] ({cnt}×)"))

    for al in target_aliases:
        cnt_al = len(re.findall(rf"(?<![가-힣]){re.escape(al)}(?:[아아야이은는가가]|\s|[,.?!~]|$)", joined))
        if cnt_al >= 2:
            found.append((cnt_al, f"{al} [julukan terdeteksi] ({cnt_al}×)"))

    if len(target_kr) == 3:
        short = target_kr[1:]
        cnt_call = len(re.findall(rf"(?<![가-힣])(?:{re.escape(target_kr)}|{re.escape(short)})(?:아|야|이)(?=[,\s.?!~]|$)", joined))
        if cnt_call >= 2:
            found.append((cnt_call, f"{short}아/야 [panggilan akrab] ({cnt_call}×)"))

    found.sort(key=lambda x: -x[0])
    return "; ".join(x[1] for x in found[:4]) if found else "-"


@torch.no_grad()
def batch_nli_contrast(premises: list[str], hypotheses: list[str], tok, mdl, bs: int = 128) -> list[float]:
    if not premises:
        return []
    scores = []
    for i in range(0, len(premises), bs):
        inp = tok(
            premises[i : i + bs],
            hypotheses[i : i + bs],
            padding=True,
            truncation=True,
            max_length=220,
            return_token_type_ids=False,
            return_tensors="pt",
        ).to(DEV)
        pr = torch.softmax(mdl(**inp).logits, dim=-1).cpu().numpy()
        scores.extend((pr[:, 0] - pr[:, 2]).tolist())
    return [float(x) for x in scores]


def causal_discovery_and_resolution(df: pd.DataFrame, named_all: set[str], rom_map: dict[str, str], kiwi: Kiwi):
    """Pindai ch001..chN secara kausal: deteksi julukan 4 gerbang & resolusi target tanpa membocorkan chapter depan."""
    chs = sorted(df["chapter"].unique())
    ch_to_idx = {c: i for i, c in enumerate(chs)}
    pos_cache: dict[str, tuple[bool, bool, list[str]]] = {}

    def check_gate1_pos(cw: str, jsim: float) -> tuple[bool, list[str]]:
        if cw not in pos_cache:
            part_topic = "은" if has_batchim(cw[-1]) else "는"
            toks = [tk for tk in kiwi.tokenize(cw + part_topic) if tk.form != part_topic]
            tags = [tk.tag for tk in toks]
            bad_pos = any(tg.startswith(("VV", "VA", "VX", "MAG", "MAJ", "IC", "EF", "EC", "EP", "NP", "MM")) for tg in tags)
            ends_particle = cw[-1] in ("은", "는", "가", "도", "만", "랑", "을", "를", "에", "서")
            pos_cache[cw] = (bad_pos, ends_particle, tags)
        bad_pos, ends_particle, tags = pos_cache[cw]
        if cw.endswith("쓰") and jsim >= 0.75:
            bad_pos = False
        return ((not bad_pos) and (not ends_particle)), tags

    seen_chars: set[str] = set()
    active_aliases: dict[str, str] = {}
    cand_targets: dict[str, Counter] = defaultdict(Counter)
    cand_chapters: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    cand_speakers: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    first_seen_ch: dict[str, str] = {}
    n_3rd_cum: Counter = Counter()
    nick_ledger: dict[str, dict] = {}

    debut_by_ch: dict[str, list[str]] = {}
    seen_count_by_ch: dict[str, int] = {}
    unlocked_by_ch: dict[str, list[str]] = {}
    aliases_snap_by_ch: dict[str, dict[str, str]] = {}
    seen_snap_by_ch: dict[str, set[str]] = {}
    lawan_arr = [None] * len(df)

    # Indeks baris per chapter
    ch_groups = {c: grp for c, grp in df.groupby("chapter", sort=False)}

    for ch in chs:
        cdf = ch_groups[ch]
        idxs = cdf.index.to_numpy()
        spks = cdf["pembicara"].astype(str).tolist()
        tpps = cdf["tipe"].astype(str).tolist()
        pnls = cdf["panel"].to_numpy()
        txts = cdf["teks"].astype(str).tolist()

        # a) Tokoh debut di chapter ini
        ch_named = {s for s in spks if s in named_all}
        new_chars = sorted(ch_named - seen_chars, key=lambda x: rom_map.get(x, x))
        seen_chars.update(ch_named)
        debut_by_ch[ch] = new_chars
        seen_count_by_ch[ch] = len(seen_chars)

        # b) Pindai acuan orang ke-3 secara kausal pada chapter ini
        for t in txts:
            for m3 in PAT_3RD.finditer(t):
                stem3, suf3 = m3.group(1), m3.group(2)
                if stem3 in STOP_VOC:
                    continue
                hb = has_batchim(stem3[-1])
                if suf3 in ("은", "이") and not hb:
                    continue
                if suf3 in ("는", "가") and hb:
                    continue
                n_3rd_cum[stem3] += 1

        # c) Pindai panggilan vokatif & responden panel berdekatan dalam chapter ini
        touched_cands: set[str] = set()
        n_c = len(cdf)
        for i in range(n_c):
            spk = spks[i]
            if spk not in seen_chars or tpps[i] not in ("ucapan", "tulisan"):
                continue
            t = txts[i].strip()
            extracted: set[str] = set()
            m1 = PAT_VOC_PART.match(t)
            if m1:
                stem, part = m1.group(1), m1.group(2)
                if (part == "아" and has_batchim(stem[-1])) or (part == "야" and not has_batchim(stem[-1])):
                    extracted.add(stem)
            m2 = PAT_BARE_PUNC.match(t)
            if m2:
                w2 = m2.group(1)
                if not (
                    len(w2) >= 3
                    and ((w2[-1] == "아" and has_batchim(w2[-2])) or (w2[-1] == "야" and not has_batchim(w2[-2])))
                ):
                    extracted.add(w2)
            if not extracted:
                continue

            nxt_spk = None
            for j in (i + 1, i + 2, i - 1):
                if 0 <= j < n_c and abs(pnls[j] - pnls[i]) <= 1:
                    s2 = spks[j]
                    if s2 in seen_chars and s2 != spk and tpps[j] in ("ucapan", "tulisan"):
                        nxt_spk = s2
                        break
            if not nxt_spk:
                continue

            for cw in extracted:
                if cw in STOP_VOC or cw in seen_chars:
                    continue
                if any(len(nm) == 3 and cw in (nm[1:], nm[1:] + "이") for nm in seen_chars):
                    continue
                if cw not in first_seen_ch:
                    first_seen_ch[cw] = ch
                cand_targets[cw][nxt_spk] += 1
                cand_chapters[cw][nxt_spk].add(ch)
                cand_speakers[cw][nxt_spk].add(spk)
                touched_cands.add(cw)

        # d) Evaluasi 4 Gerbang Verifikasi Julukan di akhir chapter ini
        newly_unlocked: list[str] = []
        for cw in sorted(set(touched_cands) | set(active_aliases)):
            if cw not in cand_targets:
                continue
            if cw in seen_chars or any(len(nm) == 3 and cw in (nm[1:], nm[1:] + "이") for nm in seen_chars):
                continue
            cnts = cand_targets[cw]
            tot = sum(cnts.values())
            best_t, best_n = cnts.most_common(1)[0]
            purity = best_n / tot
            n_ch_cand = len(cand_chapters[cw][best_t])
            n_spk_cand = len(cand_speakers[cw][best_t])
            jsim = jamo_sim(cw, best_t)
            n3 = int(n_3rd_cum[cw])

            # Gerbang 1..3
            ok_pos, _tags = check_gate1_pos(cw, jsim)
            gate2 = (best_n >= 3) and (n_ch_cand >= 2) and (purity >= 0.65)
            gate3 = (jsim >= 0.65) or (n3 >= 2) or cw.endswith(("이", "쓰", "보", "쟁이"))

            # Gerbang 4: Label Kategori
            if n_spk_cand >= 2 or (jsim >= 0.65 and n3 >= 5):
                kat = "Julukan Umum"
            else:
                sole = sorted(cand_speakers[cw][best_t])[0]
                kat = f"Panggilan Khusus dari {rom_map.get(sole, sole)}"

            sp_list_rom = "; ".join(rom_map.get(s, s) for s in sorted(cand_speakers[cw][best_t]))

            if cw in active_aliases:
                rec = nick_ledger[cw]
                rec["n_panggilan_vokatif"] = int(best_n)
                rec["total_kandidat"] = int(tot)
                rec["kemurnian"] = round(purity, 2)
                rec["n_chapter"] = int(n_ch_cand)
                rec["n_pembicara"] = int(n_spk_cand)
                rec["acuan_orang_ke3"] = n3
                rec["kategori_akhir"] = kat
                rec["daftar_pembicara"] = sp_list_rom
            elif ok_pos and gate2 and gate3:
                active_aliases[cw] = best_t
                newly_unlocked.append(f"{cw} -> {rom_map.get(best_t, best_t)} [{kat}]")
                nick_ledger[cw] = {
                    "julukan": cw,
                    "target": best_t,
                    "target_romawi": rom_map.get(best_t, best_t),
                    "ch_pertama_muncul": first_seen_ch[cw],
                    "ch_sah_terkunci": ch,
                    "n_panggilan_vokatif": int(best_n),
                    "total_kandidat": int(tot),
                    "kemurnian": round(purity, 2),
                    "n_chapter": int(n_ch_cand),
                    "n_pembicara": int(n_spk_cand),
                    "kemiripan_jamo": round(jsim, 2),
                    "acuan_orang_ke3": n3,
                    "kategori_awal_saat_terkunci": kat,
                    "kategori_akhir": kat,
                    "daftar_pembicara": sp_list_rom,
                }

        unlocked_by_ch[ch] = newly_unlocked
        aliases_snap_by_ch[ch] = dict(active_aliases)
        seen_snap_by_ch[ch] = set(seen_chars)

        # e) Resolusi target A -> B dalam chapter ini hanya menggunakan nama & julukan <= ch
        short_map: dict[str, list[str]] = defaultdict(list)
        for nm in seen_chars:
            if re.fullmatch(r"[가-힣]{3}", nm) and is_safe_short_name(nm[1:], kiwi):
                short_map[nm[1:]].append(nm)
        uniq_shorts = {sh: lst[0] for sh, lst in short_map.items() if len(lst) == 1}
        ambig_shorts = {sh: lst for sh, lst in short_map.items() if len(lst) > 1}

        m_terms = sorted(list(seen_chars) + list(active_aliases) + list(short_map), key=len, reverse=True)
        m_pat = re.compile(r"(?<![가-힣])(?:" + "|".join(re.escape(x) for x in m_terms) + r")") if m_terms else None

        for i in range(n_c):
            if tpps[i] not in ("ucapan", "tulisan", "pikiran") or spks[i] not in seen_chars:
                continue
            A = spks[i]
            resolved = None
            if m_pat is not None:
                hits: set[str] = set()
                for mh in m_pat.findall(txts[i]):
                    if mh in seen_chars and mh != A:
                        hits.add(mh)
                    elif mh in active_aliases and active_aliases[mh] != A:
                        hits.add(active_aliases[mh])
                    elif mh in uniq_shorts and uniq_shorts[mh] != A and uniq_shorts[mh] in ch_named:
                        hits.add(uniq_shorts[mh])
                    elif mh in ambig_shorts:
                        cands = [cand for cand in ambig_shorts[mh] if cand in ch_named and cand != A]
                        if len(cands) == 1:
                            hits.add(cands[0])
                if len(hits) == 1:
                    resolved = next(iter(hits))

            if resolved is None:
                order = (i + 1, i - 1, i + 2, i - 2) if tpps[i] != "pikiran" else (i - 1, i + 1, i - 2)
                for j in order:
                    if 0 <= j < n_c and abs(pnls[j] - pnls[i]) <= 1:
                        s2 = spks[j]
                        if s2 != A and s2 in seen_chars and tpps[j] in ("ucapan", "tulisan"):
                            resolved = s2
                            break
            lawan_arr[idxs[i]] = resolved

    return {
        "chs": chs,
        "ch_to_idx": ch_to_idx,
        "lawan_arr": lawan_arr,
        "debut_by_ch": debut_by_ch,
        "seen_count_by_ch": seen_count_by_ch,
        "unlocked_by_ch": unlocked_by_ch,
        "aliases_snap_by_ch": aliases_snap_by_ch,
        "seen_snap_by_ch": seen_snap_by_ch,
        "nick_ledger": nick_ledger,
    }


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Glosarium & sikap karakter bertahap per chapter (tanpa LLM besar).")
    ap.add_argument("--dialog", default="data/dialog.csv", help="Path ke CSV dialog manhwa.")
    ap.add_argument("--out", default="glosarium/bertahap", help="Folder keluaran utama.")
    ap.add_argument("--sampai", default=None, help="Batas chapter anti-spoiler (misal ch035).")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = out_dir / "contoh_snapshot"
    snap_dir.mkdir(parents=True, exist_ok=True)
    if args.sampai and args.out == "glosarium/bertahap":
        csv_out_dir = out_dir / f"cuplikan_{args.sampai}"
        csv_out_dir.mkdir(parents=True, exist_ok=True)
    else:
        csv_out_dir = out_dir

    print(f"1) Memuat {args.dialog} (batas={args.sampai or 'penuh'})...", flush=True)
    df = pd.read_csv(args.dialog, encoding="utf-8-sig")
    if args.sampai:
        df = df[df["chapter"] <= args.sampai].copy()
    df = df.sort_values("urutan").reset_index(drop=True)
    df["teks"] = df["teks"].astype(str).str.replace("\n", " ").str.strip()

    named_all = infer_named_speakers(df)
    rom_map = {spk: romanize_korean_name(spk) for spk in named_all}
    print(f"   {len(df)} balon, {len(named_all)} tokoh otomatis terdeteksi di {df['chapter'].nunique()} chapter.", flush=True)

    print("2) Menjalankan penemuan julukan kausal 4 gerbang & resolusi target A -> B...", flush=True)
    kiwi = Kiwi()
    c_info = causal_discovery_and_resolution(df, named_all, rom_map, kiwi)
    df["lawan"] = c_info["lawan_arr"]
    chs = c_info["chs"]
    ch_to_idx = c_info["ch_to_idx"]
    print(f"   {len(c_info['nick_ledger'])} julukan lolos verifikasi 4 gerbang tanpa kamus bawaan.", flush=True)

    # Fitur gaya & leksikon tervektorisasi di seluruh DataFrame
    df["panjang"] = df["teks"].str.len().astype(np.float32)
    df["is_uc"] = df["tipe"].isin(["ucapan", "tulisan"]).to_numpy(dtype=np.float32)
    df["is_pk"] = (df["tipe"] == "pikiran").to_numpy(dtype=np.float32)
    df["sopan"] = (df["teks"].map(lambda t: 100.0 if SOPAN_RE.search(t) else 0.0)).to_numpy(dtype=np.float32)
    df["tanya"] = (df["teks"].map(lambda t: 100.0 if "?" in t else 0.0)).to_numpy(dtype=np.float32)
    df["seru"] = (df["teks"].map(lambda t: 100.0 if "!" in t else 0.0)).to_numpy(dtype=np.float32)
    df["ragu"] = (df["teks"].map(lambda t: 100.0 if RAGU_RE.search(t) else 0.0)).to_numpy(dtype=np.float32)
    df["tawa"] = (df["teks"].map(lambda t: 100.0 if TAWA_RE.search(t) else 0.0)).to_numpy(dtype=np.float32)
    df["maki"] = (df["teks"].map(lambda t: 100.0 if MAKI_RE.search(t) else 0.0)).to_numpy(dtype=np.float32)
    df["l_suka"] = (df["teks"].map(lambda t: 1.0 if LEX_SUKA.search(t) else 0.0)).to_numpy(dtype=np.float32)
    df["l_peduli"] = (df["teks"].map(lambda t: 1.0 if LEX_PEDULI.search(t) else 0.0)).to_numpy(dtype=np.float32)
    df["l_kesal"] = (df["teks"].map(lambda t: 1.0 if LEX_KESAL.search(t) else 0.0)).to_numpy(dtype=np.float32)
    df["l_takut"] = (df["teks"].map(lambda t: 1.0 if LEX_TAKUT.search(t) else 0.0)).to_numpy(dtype=np.float32)
    df["ch_idx"] = df["chapter"].map(ch_to_idx).to_numpy(dtype=np.int32)

    # Pasangan yang pernah mencapai >= MIN_PAIR_CUM hingga batas akhir
    inter_mask = df["lawan"].notna() & df["pembicara"].isin(named_all) & df["tipe"].isin(["ucapan", "tulisan", "pikiran"])
    inter_idx = np.where(inter_mask)[0]
    pair_total_counts: Counter = Counter()
    for r_i in inter_idx:
        pair_total_counts[(df["pembicara"].iat[r_i], df["lawan"].iat[r_i])] += 1
    qual_pairs = {p for p, c in pair_total_counts.items() if c >= MIN_PAIR_CUM}

    print(f"3) Memuat {SBERT_MODEL} & {NLI_MODEL}, lalu menghitung NLI per chunk (ch, A, B)...", flush=True)
    st = SentenceTransformer(SBERT_MODEL, device=DEV, local_files_only=True)
    nli_tok = AutoTokenizer.from_pretrained(NLI_MODEL, local_files_only=True)
    nli_mdl = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL, local_files_only=True).to(DEV).eval()

    # Kelompokkan baris interaksi menjadi chunk (ch_idx, A, B) untuk pasangan yang lolos
    chunk_rows: dict[tuple[int, str, str], list[int]] = defaultdict(list)
    for r_i in inter_idx:
        A = df["pembicara"].iat[r_i]
        B = df["lawan"].iat[r_i]
        if (A, B) in qual_pairs:
            chunk_rows[(int(df["ch_idx"].iat[r_i]), A, B)].append(int(r_i))

    # Pilih maksimal 4 kalimat substantif per chunk via panjang / KR-SBERT sentroid jika > 4
    teks_col = df["teks"].tolist()
    tipe_col = df["tipe"].tolist()
    subst_texts = set()
    chunk_subst: dict[tuple[int, str, str], list[int]] = {}
    for key, rlist in chunk_rows.items():
        s_idxs = [
            ri for ri in rlist
            if len(teks_col[ri]) >= 8 and not re.fullmatch(r"[어아응으엥음뭐왜?!.\s~ㅋㅎ]+", teks_col[ri])
        ]
        if len(s_idxs) > 4:
            for ri in s_idxs:
                subst_texts.add(teks_col[ri])
        chunk_subst[key] = s_idxs

    emb_map: dict[str, np.ndarray] = {}
    if subst_texts:
        sorted_sub = sorted(subst_texts)
        embs = st.encode(sorted_sub, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        emb_map = {tx: embs[k] for k, tx in enumerate(sorted_sub)}

    nli_keys: list[tuple[int, str, str]] = []
    nli_weights: list[int] = []
    nli_prems: list[str] = []
    nli_hyps: list[str] = []
    nli_spans: list[tuple[int, int]] = []

    for key, rlist in chunk_rows.items():
        ci, A, B = key
        s_idxs = chunk_subst[key]
        if len(s_idxs) > 4:
            vecs = np.stack([emb_map[teks_col[ri]] for ri in s_idxs])
            cent = vecs.mean(axis=0)
            nrm = np.linalg.norm(cent)
            if nrm > 0:
                cent = cent / nrm
            sims = vecs @ cent
            order = np.argsort(-sims)[:4]
            picked = sorted(s_idxs[o] for o in order)
            w_ch = len(s_idxs)
        elif s_idxs:
            picked = s_idxs
            w_ch = len(s_idxs)
        else:
            picked = sorted(rlist, key=lambda ri: -len(teks_col[ri]))[:3]
            w_ch = 1

        rom_a = rom_map.get(A, A)
        prem = "\n".join(f"{rom_a} ({tipe_col[ri]}): {teks_col[ri]}" for ri in picked)
        s0 = len(nli_prems)
        for htxt in NLI_HYPOS.values():
            nli_prems.append(prem)
            nli_hyps.append(htxt)
        nli_spans.append((s0, len(nli_prems)))
        nli_keys.append(key)
        nli_weights.append(w_ch)

    raw_nli = batch_nli_contrast(nli_prems, nli_hyps, nli_tok, nli_mdl, bs=128)
    nli_keys_hyp = list(NLI_HYPOS.keys())
    ch_nli: dict[tuple[int, str, str], tuple[dict[str, float], int]] = {}
    for key, w_ch, (sa, sb) in zip(nli_keys, nli_weights, nli_spans):
        ch_nli[key] = (dict(zip(nli_keys_hyp, raw_nli[sa:sb])), w_ch)
    print(f"   Skor NLI selesai untuk {len(ch_nli)} segmen (chapter, A, B).", flush=True)

    # Ekstrak numpy array kolom untuk agregasi cepat pada simulasi bertahap
    arr_uc = df["is_uc"].to_numpy()
    arr_pk = df["is_pk"].to_numpy()
    arr_sopan = df["sopan"].to_numpy()
    arr_ragu = df["ragu"].to_numpy()
    arr_tawa = df["tawa"].to_numpy()
    arr_maki = df["maki"].to_numpy()
    arr_seru = df["seru"].to_numpy()
    arr_lsuka = df["l_suka"].to_numpy()
    arr_lpeduli = df["l_peduli"].to_numpy()
    arr_lkesal = df["l_kesal"].to_numpy()
    arr_ltakut = df["l_takut"].to_numpy()
    arr_ch = df["ch_idx"].to_numpy()
    arr_spk = df["pembicara"].astype(str).tolist()
    arr_law = df["lawan"].tolist()
    arr_pan = df["panel"].to_numpy()

    # Tentukan chapter snapshot target
    if args.sampai:
        snapshot_targets = {args.sampai} if args.sampai in ch_to_idx else {chs[-1]}
    else:
        wanted = {"ch005", "ch016", "ch055", "ch074", "ch127", "ch144", chs[-1]}
        snapshot_targets = {c for c in wanted if c in ch_to_idx}

    print("4) Menjalankan langkah kausal ch001 -> akhir, relasi sosial dua arah & snapshot...", flush=True)
    # Keadaan kumulatif per pembicara dan global (ucapan/tulisan)
    glob_uc_cnt = 0
    glob_sums = dict(sopan=0.0, ragu=0.0, tawa=0.0, maki=0.0, seru=0.0)
    spk_total_cnt: Counter = Counter()
    spk_uc_cnt: Counter = Counter()
    spk_pk_cnt: Counter = Counter()
    spk_ch_set: dict[str, set[str]] = defaultdict(set)
    spk_first_ch: dict[str, str] = {}
    spk_sums: dict[str, dict[str, float]] = defaultdict(lambda: dict(sopan=0.0, ragu=0.0, tawa=0.0, maki=0.0, seru=0.0))

    pair_hist: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    pair_uc_cnt: Counter = Counter()
    pair_sopan_sum: Counter = Counter()
    pair_maki_sum: Counter = Counter()
    last_state: dict[tuple[str, str], tuple[str, int]] = {}
    latest_pair_row: dict[tuple[str, str], dict] = {}

    # Keadaan kausal sinyal relasi sosial (100% bebas spoiler chapter depan)
    parent_tags_pending: dict[str, str] = {}
    parent_of: dict[str, set[str]] = defaultdict(set)
    spouses: set[tuple[str, str]] = set()
    voc_parent_cnt: Counter = Counter()
    child_call_cnt: Counter = Counter()
    sib_explicit_cnt: Counter = Counter()
    home_family_cnt: Counter = Counter()
    voc_kin_elder: Counter = Counter()
    voc_kin_sen: Counter = Counter()
    sib_pairs: set[tuple[str, str]] = set()

    couple_3rd_cnt: Counter = Counter()
    crush_named_cnt: Counter = Counter()
    breakup_named_cnt: Counter = Counter()
    pk_crush_cnt: Counter = Counter()
    couple_1p_cnt: Counter = Counter()
    mutual_love_cnt: Counter = Counter()
    proposal_cnt: Counter = Counter()
    ever_coupled_ch: dict[tuple[str, str], str] = {}
    broken_after_couple: set[tuple[str, str]] = set()
    active_partner: dict[str, str] = {}

    social_last: dict[tuple[str, str], str] = {}
    social_history: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    locked_senior: dict[tuple[str, str], tuple[str, str]] = {}
    known_unord_pairs: set[tuple[str, str]] = set()

    cached_term_sig = (-1, -1)
    cached_name_pats: dict[str, str] = {}
    cached_all_terms_pat = None
    cached_term_owner: dict[str, list[str]] = {}

    ch_row_indices = {i: np.where(arr_ch == i)[0] for i in range(len(chs))}
    timeline_rows = []
    history_rows = []
    snapshot_cache: dict[str, dict] = {}

    def refresh_name_patterns(seen_now: set[str], aliases_now: dict[str, str]):
        nonlocal cached_term_sig, cached_name_pats, cached_all_terms_pat, cached_term_owner
        sig = (len(seen_now), len(aliases_now))
        if sig == cached_term_sig:
            return
        cached_term_sig = sig
        short_cnt: Counter = Counter()
        for nm in seen_now:
            if re.fullmatch(r"[가-힣]{3}", nm) and is_safe_short_name(nm[1:], kiwi):
                short_cnt[nm[1:]] += 1
        by_char: dict[str, set[str]] = defaultdict(set)
        owner: dict[str, list[str]] = defaultdict(list)
        for nm in seen_now:
            if "'s " in nm or not re.search(r"[가-힣]", nm):
                continue
            by_char[nm].add(nm)
            owner[nm].append(nm)
            if re.fullmatch(r"[가-힣]{3}", nm) and is_safe_short_name(nm[1:], kiwi) and short_cnt[nm[1:]] == 1:
                by_char[nm].add(nm[1:])
                owner[nm[1:]].append(nm)
        for al, tg in aliases_now.items():
            if tg in seen_now:
                by_char[tg].add(al)
                owner[al].append(tg)
        cached_name_pats = {
            ch_nm: "|".join(re.escape(v) for v in sorted(vals, key=len, reverse=True))
            for ch_nm, vals in by_char.items()
        }
        all_terms = sorted(owner.keys(), key=len, reverse=True)
        cached_all_terms_pat = re.compile(r"(?<![가-힣])(?:" + "|".join(re.escape(x) for x in all_terms) + r")") if all_terms else None
        cached_term_owner = dict(owner)

    def get_base_a(A: str, rata_g: dict[str, float]) -> dict[str, float]:
        nu = spk_uc_cnt[A]
        if nu == 0:
            return dict(rata_g)
        sa = spk_sums[A]
        prior_n = 15.0
        return {k: (sa[k] + prior_n * rata_g[k]) / (nu + prior_n) for k in ("sopan", "ragu", "tawa", "maki", "seru")}

    def aggregate_nli(ch_ids: set[int], A: str, B: str) -> dict[str, float]:
        acc = {k: 0.0 for k in nli_keys_hyp}
        w_tot = 0
        for ci in ch_ids:
            entry = ch_nli.get((ci, A, B))
            if entry is None:
                continue
            nd, w = entry
            for k in nli_keys_hyp:
                acc[k] += nd[k] * w
            w_tot += w
        if w_tot == 0:
            return {k: 0.0 for k in nli_keys_hyp}
        return {k: acc[k] / w_tot for k in nli_keys_hyp}

    def eval_slice(idxs: np.ndarray, ch_ids: set[int], A: str, B: str, base_a: dict[str, float]) -> tuple[str, str, dict]:
        n_tot = len(idxs)
        uc_m = arr_uc[idxs] > 0.5
        pk_m = arr_pk[idxs] > 0.5
        n_uc = int(uc_m.sum())
        n_pk = int(pk_m.sum())
        st_idx = idxs[uc_m] if n_uc > 0 else idxs
        sopan_v = float(arr_sopan[st_idx].mean())
        ragu_v = float(arr_ragu[st_idx].mean())
        tawa_v = float(arr_tawa[st_idx].mean())
        maki_v = float(arr_maki[st_idx].mean())
        seru_v = float(arr_seru[st_idx].mean())

        nd = aggregate_nli(ch_ids, A, B)
        feat = dict(
            n_ucapan=n_uc,
            n_pikiran=n_pk,
            rasio_pikiran=float(n_pk / max(1, n_tot)),
            sopan=sopan_v,
            ragu=ragu_v,
            tawa=tawa_v,
            maki=maki_v,
            seru=seru_v,
            delta_ragu=ragu_v - base_a["ragu"],
            delta_tawa=tawa_v - base_a["tawa"],
            delta_maki=maki_v - base_a["maki"],
            delta_seru=seru_v - base_a["seru"],
            lex_suka=float(arr_lsuka[idxs].mean()),
            lex_peduli=float(arr_lpeduli[idxs].mean()),
            lex_kesal=float(arr_lkesal[idxs].mean()),
            lex_takut=float(arr_ltakut[idxs].mean()),
            lex_suka_pk=float(arr_lsuka[idxs[pk_m]].mean()) if n_pk else 0.0,
            lex_peduli_pk=float(arr_lpeduli[idxs[pk_m]].mean()) if n_pk else 0.0,
            lex_kesal_pk=float(arr_lkesal[idxs[pk_m]].mean()) if n_pk else 0.0,
            lex_takut_pk=float(arr_ltakut[idxs[pk_m]].mean()) if n_pk else 0.0,
            **nd,
        )
        lbl, det = classify_attitude(feat)
        return lbl, det, feat

    def get_dir_attitude(A: str, B: str, t_idx: int, rata_g: dict[str, float]) -> tuple[str, float, float]:
        hist = pair_hist.get((A, B))
        if not hist:
            return "Teman Biasa / Netral", 0.0, 0.0
        base_a = get_base_a(A, rata_g)
        win_list = [h for h in hist if h[0] >= t_idx - (WINDOW_CHAPTERS - 1)]
        if len(win_list) < WINDOW_MIN_TEXTS:
            win_list = hist[-WINDOW_FALLBACK_TEXTS:]
        win_idxs = np.array([h[1] for h in win_list], dtype=np.int32)
        lbl, _, feat = eval_slice(win_idxs, {h[0] for h in win_list}, A, B, base_a)
        return lbl, feat["sopan"], feat["maki"]

    def infer_social_relation(
        A: str, B: str, ch: str, t_idx: int, sikap_ab: str, sikap_ba: str, maki_ab: float, maki_ba: float, update_state: bool = True
    ) -> tuple[str, str, str]:
        """Tentukan status relasi sosial kausal u=(A,B) beserta peran arah (role_ab, role_ba)."""
        u = tuple(sorted([A, B]))
        rom_a, rom_b = rom_map.get(A, A), rom_map.get(B, B)

        uc_ab = pair_uc_cnt[(A, B)]
        uc_ba = pair_uc_cnt[(B, A)]
        sp_ab = pair_sopan_sum[(A, B)] / uc_ab if uc_ab else 0.0
        sp_ba = pair_sopan_sum[(B, A)] / uc_ba if uc_ba else 0.0

        # 1. Orang Tua - Anak
        is_ab_parent = B in parent_of.get(A, set())
        is_ba_parent = A in parent_of.get(B, set())
        if not is_ab_parent and not is_ba_parent:
            if (voc_parent_cnt[(A, B)] >= 3 and voc_parent_cnt[(A, B)] / max(1, uc_ab) >= 0.05 and sp_ba < 10.0) or (
                voc_parent_cnt[(A, B)] >= 2 and child_call_cnt[(B, A)] >= 1 and sp_ba < 10.0
            ):
                is_ba_parent = True
            elif (voc_parent_cnt[(B, A)] >= 3 and voc_parent_cnt[(B, A)] / max(1, uc_ba) >= 0.05 and sp_ab < 10.0) or (
                voc_parent_cnt[(B, A)] >= 2 and child_call_cnt[(A, B)] >= 1 and sp_ab < 10.0
            ):
                is_ab_parent = True
        if is_ab_parent:
            return "Orang Tua - Anak", "orang_tua", "anak"
        if is_ba_parent:
            return "Orang Tua - Anak", "anak", "orang_tua"

        # 2. Suami - Istri (Orang Tua)
        if u in spouses:
            return "Suami - Istri (Orang Tua)", "pasangan_ortu", "pasangan_ortu"

        # 3. Kakak-Adik Kandung
        share_parent = any((A in ch_set and B in ch_set) for ch_set in parent_of.values())
        same_ko_surname = (
            re.fullmatch(r"[가-힣]{2,4}", A)
            and re.fullmatch(r"[가-힣]{2,4}", B)
            and A[0] == B[0]
        )
        kin_ab, kin_ba = voc_kin_elder[(A, B)], voc_kin_elder[(B, A)]
        is_sib = (u in sib_pairs) or share_parent or (
            same_ko_surname and (sib_explicit_cnt[u] >= 1 or ((kin_ab + kin_ba) >= 2 and home_family_cnt[u] >= 1))
        )
        if is_sib:
            if update_state:
                sib_pairs.add(u)
                for p_spk, ch_set in list(parent_of.items()):
                    if A in ch_set or B in ch_set:
                        ch_set.update([A, B])
            if kin_ab > kin_ba:
                return f"Kakak-Adik Kandung ({rom_b} [Kakak] - {rom_a} [Adik])", "adik_ke_kakak", "kakak_ke_adik"
            if kin_ba > kin_ab:
                return f"Kakak-Adik Kandung ({rom_a} [Kakak] - {rom_b} [Adik])", "kakak_ke_adik", "adik_ke_kakak"
            return "Kakak-Adik Kandung", "saudara", "saudara"

        # 4. Pasangan / Mantan Pacar
        maki_cum_ab = 100.0 * pair_maki_sum[(A, B)] / max(1, len(pair_hist.get((A, B), [])))
        maki_cum_ba = 100.0 * pair_maki_sum[(B, A)] / max(1, len(pair_hist.get((B, A), [])))
        crush_ab = (crush_named_cnt[(A, B)] >= 1) or (proposal_cnt[(A, B)] >= 1) or (pk_crush_cnt[(A, B)] >= 3 and maki_cum_ab < 5.0)
        crush_ba = (crush_named_cnt[(B, A)] >= 1) or (proposal_cnt[(B, A)] >= 1) or (pk_crush_cnt[(B, A)] >= 3 and maki_cum_ba < 5.0)

        is_coupled_now = (
            (couple_3rd_cnt[u] >= 1)
            or (mutual_love_cnt[u] >= 1)
            or (couple_1p_cnt[u] >= 2)
            or (couple_1p_cnt[u] >= 1 and (crush_ab or crush_ba))
        )
        if update_state and is_coupled_now and u not in ever_coupled_ch:
            ever_coupled_ch[u] = ch
            for x, y in ((A, B), (B, A)):
                old_p = active_partner.get(x)
                if old_p is not None and old_p != y:
                    old_u = tuple(sorted([x, old_p]))
                    if old_u in ever_coupled_ch:
                        broken_after_couple.add(old_u)
                active_partner[x] = y

        if u in ever_coupled_ch:
            if (u in broken_after_couple) or (breakup_named_cnt[u] >= 1):
                return "Mantan Pacar", "mantan", "mantan"
            return "Berpacaran (Pasangan)", "pasangan", "pasangan"

        # 5. Saling Menyukai / Gebetan
        if crush_ab and crush_ba:
            return "Saling Menyukai / Pendekatan", "pendekatan", "pendekatan"
        if crush_ab:
            return f"Gebetan / Cinta Sepihak ({rom_a} -> {rom_b})", "gebetan_sub", "gebetan_obj"
        if crush_ba:
            return f"Gebetan / Cinta Sepihak ({rom_b} -> {rom_a})", "gebetan_obj", "gebetan_sub"

        # 6. Senior - Junior (Kakak-Adik Kelas)
        tot_two = len(pair_hist.get((A, B), [])) + len(pair_hist.get((B, A), []))
        if u in locked_senior:
            s_kr, j_kr = locked_senior[u]
            r_s, r_j = rom_map.get(s_kr, s_kr), rom_map.get(j_kr, j_kr)
            if A == s_kr:
                return f"Senior - Junior ({r_s} [Senior] - {r_j} [Junior])", "senior", "junior"
            return f"Senior - Junior ({r_s} [Senior] - {r_j} [Junior])", "junior", "senior"

        asym_polite_ab = (
            (uc_ab >= 5 and uc_ba >= 5 and sp_ab >= 20.0 and (sp_ab - sp_ba) >= 15.0)
            or (uc_ab >= 6 and sp_ab >= 25.0 and uc_ba >= 3 and sp_ba < 8.0)
        )
        asym_polite_ba = (
            (uc_ab >= 5 and uc_ba >= 5 and sp_ba >= 20.0 and (sp_ba - sp_ab) >= 15.0)
            or (uc_ba >= 6 and sp_ba >= 25.0 and uc_ab >= 3 and sp_ab < 8.0)
        )
        sen_ab = asym_polite_ab or voc_kin_sen[(A, B)] >= 2 or (kin_ab >= 4 and kin_ba == 0)
        sen_ba = asym_polite_ba or voc_kin_sen[(B, A)] >= 2 or (kin_ba >= 4 and kin_ab == 0)
        if sen_ab and not sen_ba:
            if update_state and tot_two >= 15:
                locked_senior[u] = (B, A)
            return f"Senior - Junior ({rom_b} [Senior] - {rom_a} [Junior])", "junior", "senior"
        if sen_ba and not sen_ab:
            if update_state and tot_two >= 15:
                locked_senior[u] = (A, B)
            return f"Senior - Junior ({rom_a} [Senior] - {rom_b} [Junior])", "senior", "junior"

        # 7. Peer Relationships
        hostile_set = {"Ketus / Bermusuhan", "Tertekan / Kesal Diam-diam", "Suka Menggoda / Menekan Kasar"}
        warm_set = {
            "Akrab & Suka Bercanda",
            "Peduli / Mendukung",
            "Menyukai / Hangat",
            "Gugup / Mengagumi (Suka)",
            "Ketus tapi Peduli (Tsundere / Campur)",
            "Sopan & Peduli",
        }
        if (sikap_ab in hostile_set and sikap_ba in hostile_set) or (
            (sikap_ab == "Ketus / Bermusuhan" and maki_ab >= 8.0 and sikap_ba not in warm_set)
            or (sikap_ba == "Ketus / Bermusuhan" and maki_ba >= 8.0 and sikap_ab not in warm_set)
        ):
            return "Rival / Konflik", "rival", "rival"

        if social_last.get(u) == "Sahabat Dekat":
            return "Sahabat Dekat", "sahabat", "sahabat"

        friend_min = 30 if t_idx < 25 else 50
        if tot_two >= friend_min and sikap_ab != "Ketus / Bermusuhan" and sikap_ba != "Ketus / Bermusuhan" and (
            sikap_ab in warm_set or sikap_ba in warm_set
        ):
            return "Sahabat Dekat", "sahabat", "sahabat"
        return "Teman / Kenalan Sebaya", "teman", "teman"

    for t_idx, ch in enumerate(chs):
        rows_ch = ch_row_indices[t_idx]
        active_ch_chars = set()
        active_ch_pairs: Counter = Counter()
        touched_u_ch: set[tuple[str, str]] = set()
        seen_now = c_info["seen_snap_by_ch"][ch]
        aliases_now = c_info["aliases_snap_by_ch"][ch]
        refresh_name_patterns(seen_now, aliases_now)

        # Registrasi tag orang tua / pasangan orang tua yang terlihat hingga ch
        for spk_d in c_info["debut_by_ch"][ch]:
            m_en = PAT_PARENT_TAG.match(spk_d)
            m_kr = PAT_PARENT_KR_TAG.match(spk_d)
            if m_en:
                parent_tags_pending[spk_d] = m_en.group(1)
            elif m_kr:
                parent_tags_pending[spk_d] = m_kr.group(1)
        for p_spk, child_nm in list(parent_tags_pending.items()):
            if child_nm in seen_now:
                parent_of[p_spk].add(child_nm)
                for u_s in sib_pairs:
                    if child_nm in u_s:
                        parent_of[p_spk].update(u_s)
                mom_k, dad_k = f"{child_nm}'s mom", f"{child_nm}'s dad"
                if mom_k in seen_now and dad_k in seen_now:
                    spouses.add(tuple(sorted([mom_k, dad_k])))

        # 0) Pemindai 3rd-person coupling / named crush / named breakup (khusus baris kandidat)
        handled_proposal_rows: set[int] = set()
        if cached_all_terms_pat is not None:
            for ri in rows_ch:
                txt = teks_col[ri]
                if not PAT_ROM_PREFILTER.search(txt):
                    continue
                mentioned: set[str] = set()
                for m_str in cached_all_terms_pat.findall(txt):
                    owners = [o for o in cached_term_owner.get(m_str, []) if o in seen_now]
                    if len(owners) == 1:
                        mentioned.add(owners[0])
                spk = arr_spk[ri]
                if spk in seen_now:
                    for mx in list(mentioned):
                        if mx == spk:
                            continue
                        pat_x = cached_name_pats.get(mx)
                        if not pat_x:
                            continue
                        if "?" not in txt and "누가" not in txt and "모든 인간" not in txt:
                            if re.search(
                                rf"(?:{pat_x})(?:이는|는|을|를|이)?\s*(?:내\s*첫사랑|좋아해|짝사랑)|나\s*(?:{pat_x})\s*좋아해|나랑\s*사귀자,\s*(?:{pat_x})",
                                txt,
                            ):
                                crush_named_cnt[(spk, mx)] += 1
                                touched_u_ch.add(tuple(sorted([spk, mx])))
                                if "나랑" in txt and "사귀자" in txt:
                                    handled_proposal_rows.add(int(ri))
                        if re.search(rf"(?:{pat_x})(?:의|와|과)?\s*사랑은.*끝", txt):
                            u_bx = tuple(sorted([spk, mx]))
                            breakup_named_cnt[u_bx] += 1
                            touched_u_ch.add(u_bx)
                            if u_bx in ever_coupled_ch:
                                broken_after_couple.add(u_bx)

                m_list = sorted(mentioned)
                if len(m_list) >= 2:
                    for idx1 in range(len(m_list)):
                        for idx2 in range(idx1 + 1, len(m_list)):
                            x1, x2 = m_list[idx1], m_list[idx2]
                            p1, p2 = cached_name_pats.get(x1), cached_name_pats.get(x2)
                            if not p1 or not p2:
                                continue
                            u_12 = tuple(sorted([x1, x2]))
                            if re.search(
                                rf"(?:{p1})(?:이랑|랑|하고)\s*(?:{p2})(?:이랑|랑|가|는)?\s*사귀"
                                rf"|(?:{p2})(?:이랑|랑|하고)\s*(?:{p1})(?:이랑|랑|가|는)?\s*사귀"
                                rf"|(?:{p1})\s*(?:남친|여친|남자친구|여자친구)\s*(?:{p2})"
                                rf"|(?:{p2})\s*(?:남친|여친|남자친구|여자친구)\s*(?:{p1})",
                                txt,
                            ):
                                couple_3rd_cnt[u_12] += 1
                                touched_u_ch.add(u_12)
                            if re.search(
                                rf"(?:{p1})(?:이랑|랑|하고)\s*(?:{p2})(?:이랑|랑|가|는)?\s*(?:헤어졌|깨졌|결별)"
                                rf"|(?:{p2})(?:이랑|랑|하고)\s*(?:{p1})(?:이랑|랑|가|는)?\s*(?:헤어졌|깨졌|결별)",
                                txt,
                            ):
                                breakup_named_cnt[u_12] += 1
                                touched_u_ch.add(u_12)
                                if u_12 in ever_coupled_ch:
                                    broken_after_couple.add(u_12)

        # 1) Perbarui statistik pembicara, histori pasangan, & sinyal langsung di chapter t_idx
        rows_ch_pos = {int(ri): k_pos for k_pos, ri in enumerate(rows_ch)}
        for k_pos, ri in enumerate(rows_ch):
            spk = arr_spk[ri]
            if spk in named_all:
                active_ch_chars.add(spk)
                spk_total_cnt[spk] += 1
                spk_ch_set[spk].add(ch)
                if spk not in spk_first_ch:
                    spk_first_ch[spk] = ch
                if arr_uc[ri] > 0.5:
                    glob_uc_cnt += 1
                    spk_uc_cnt[spk] += 1
                    for key_m, arr_m in (
                        ("sopan", arr_sopan), ("ragu", arr_ragu), ("tawa", arr_tawa), ("maki", arr_maki), ("seru", arr_seru)
                    ):
                        v = float(arr_m[ri])
                        glob_sums[key_m] += v
                        spk_sums[spk][key_m] += v
                elif arr_pk[ri] > 0.5:
                    spk_pk_cnt[spk] += 1

                law = arr_law[ri]
                if law is not None and pd.notna(law):
                    u = tuple(sorted([spk, law]))
                    pair_hist[(spk, law)].append((t_idx, int(ri)))
                    if arr_maki[ri] > 0.5:
                        pair_maki_sum[(spk, law)] += 1
                    if (spk, law) in qual_pairs:
                        active_ch_pairs[(spk, law)] += 1
                    touched_u_ch.add(u)

                    txt = teks_col[ri]
                    if arr_uc[ri] > 0.5:
                        pair_uc_cnt[(spk, law)] += 1
                        pair_sopan_sum[(spk, law)] += float(arr_sopan[ri])
                        if PAT_VOC_PARENT.search(txt) and not re.search(r"엄마야", txt):
                            voc_parent_cnt[(spk, law)] += 1
                        if PAT_CHILD_CALL.search(txt):
                            child_call_cnt[(spk, law)] += 1
                        if PAT_VOC_ELDER.search(txt):
                            voc_kin_elder[(spk, law)] += 1
                        if PAT_VOC_SENIOR.search(txt):
                            voc_kin_sen[(spk, law)] += 1
                        if PAT_LOVE_ONLY.search(txt):
                            for back in range(1, 4):
                                if k_pos - back >= 0:
                                    rk = rows_ch[k_pos - back]
                                    if arr_spk[rk] == law and arr_uc[rk] > 0.5 and PAT_LOVE_ONLY.search(teks_col[rk]):
                                        mutual_love_cnt[u] += 1
                                        break
                    if PAT_SIB_EXPLICIT.search(txt):
                        sib_explicit_cnt[u] += 1
                    if PAT_HOME_FAMILY.search(txt):
                        home_family_cnt[u] += 1
                    if arr_pk[ri] > 0.5:
                        if PAT_PK_CRUSH.search(txt):
                            pk_crush_cnt[(spk, law)] += 1
                        if PAT_COUPLE_LOOK_PK.search(txt):
                            pat_law = cached_name_pats.get(law)
                            if pat_law and re.search(pat_law, txt):
                                couple_1p_cnt[u] += 1

                    if int(ri) not in handled_proposal_rows and PAT_ROM_PREFILTER.search(txt):
                        has_3rd_dative = False
                        if cached_all_terms_pat is not None:
                            for m_str in cached_all_terms_pat.findall(txt):
                                for own in cached_term_owner.get(m_str, []):
                                    if own not in (spk, law) and re.search(rf"{re.escape(m_str)}한테", txt):
                                        has_3rd_dative = True
                                        break
                        if PAT_COUPLE_1P.search(txt) and not has_3rd_dative:
                            couple_1p_cnt[u] += 1
                        if PAT_PROPOSAL.search(txt) and not has_3rd_dative:
                            # Pastikan bukan latihan dialog/skrip ke pihak ketiga
                            rehearse = False
                            for b_k in range(max(0, k_pos - 2), min(len(rows_ch), k_pos + 2)):
                                rk = rows_ch[b_k]
                                if arr_spk[rk] == spk and re.search(r"멘트|고백할\s*때|싸가지\s*없", teks_col[rk]):
                                    rehearse = True
                                    break
                            if not rehearse:
                                proposal_cnt[(spk, law)] += 1
                        if u in ever_coupled_ch and "안 헤어" not in txt and PAT_BREAKUP_PAIR.search(txt):
                            broken_after_couple.add(u)

        rata_g = (
            {k: glob_sums[k] / glob_uc_cnt for k in glob_sums}
            if glob_uc_cnt > 0
            else {k: 0.0 for k in glob_sums}
        )

        # 2) Pembaruan status relasi sosial dua arah (A <-> B) di chapter ch ini
        known_unord_pairs.update(touched_u_ch)
        rel_cache_ch: dict[tuple[str, str], tuple[str, str, str, str, str]] = {}
        social_shifts_ch: list[str] = []

        eval_u_set = set(touched_u_ch) | (set(ever_coupled_ch.keys()) & broken_after_couple)
        for u in sorted(eval_u_set):
            X, Y = u[0], u[1]
            tot_u = len(pair_hist.get((X, Y), [])) + len(pair_hist.get((Y, X), []))
            if tot_u < 6 and (X not in parent_of and Y not in parent_of) and u not in spouses:
                continue
            sikap_xy, _, maki_xy = get_dir_attitude(X, Y, t_idx, rata_g)
            sikap_yx, _, maki_yx = get_dir_attitude(Y, X, t_idx, rata_g)
            rel_lbl, role_xy, role_yx = infer_social_relation(X, Y, ch, t_idx, sikap_xy, sikap_yx, maki_xy, maki_yx, update_state=True)
            rel_cache_ch[u] = (rel_lbl, role_xy, role_yx, sikap_xy, sikap_yx)

            prev_rel = social_last.get(u)
            if rel_lbl != prev_rel:
                is_struct = (
                    rel_lbl.startswith(("Orang Tua", "Suami", "Kakak-Adik", "Berpacaran", "Mantan", "Gebetan", "Saling", "Senior"))
                    or tot_u >= 10
                )
                if is_struct:
                    if prev_rel is not None:
                        social_shifts_ch.append(f"{rom_map.get(X, X)} <-> {rom_map.get(Y, Y)}: {prev_rel} => {rel_lbl}")
                    social_last[u] = rel_lbl
                    social_history[u].append((ch, rel_lbl))

        # 3) Evaluasi pasangan yang aktif berinteraksi pada chapter ch ini
        alias_by_target: dict[str, list[str]] = defaultdict(list)
        for al, tg in aliases_now.items():
            alias_by_target[tg].append(al)

        shifts_ch: list[str] = []
        for (A, B), n_ch_ab in active_ch_pairs.items():
            hist = pair_hist[(A, B)]
            n_cum = len(hist)
            if n_cum < MIN_PAIR_CUM or spk_total_cnt[A] < MIN_CHAR_CUM:
                continue

            base_a = get_base_a(A, rata_g)

            # Jendela bergeser 20 chapter terakhir, atau 15 balon terakhir
            win_list = [h for h in hist if h[0] >= t_idx - (WINDOW_CHAPTERS - 1)]
            if len(win_list) < WINDOW_MIN_TEXTS:
                win_list = hist[-WINDOW_FALLBACK_TEXTS:]
            win_idxs = np.array([h[1] for h in win_list], dtype=np.int32)
            win_chs = {h[0] for h in win_list}

            cum_idxs = np.array([h[1] for h in hist], dtype=np.int32)
            cum_chs = {h[0] for h in hist}

            sikap_win, _, feat_win = eval_slice(win_idxs, win_chs, A, B, base_a)
            sikap_cum, _, _ = eval_slice(cum_idxs, cum_chs, A, B, base_a)

            u = tuple(sorted([A, B]))
            if u in rel_cache_ch:
                rel_lbl, role_01, role_10, _, _ = rel_cache_ch[u]
                role_ab = role_01 if A == u[0] else role_10
            else:
                rel_lbl = social_last.get(u, "Teman / Kenalan Sebaya")
                role_ab = ""

            rev_hist = pair_hist.get((B, A))
            sp_ba = None
            if rev_hist:
                rev_idxs = np.array([h[1] for h in rev_hist], dtype=np.int32)
                rev_uc = rev_idxs[arr_uc[rev_idxs] > 0.5]
                if len(rev_uc):
                    sp_ba = float(arr_sopan[rev_uc].mean())
            reg_id = recommend_register(feat_win["sopan"], sp_ba, feat_win["maki"], role_ab=role_ab)

            # Panggilan terdeteksi s/d ch (termasuk julukan yg baru terkunci <= ch)
            uc_cum_idxs = cum_idxs[arr_uc[cum_idxs] > 0.5]
            voc_texts = [teks_col[ri] for ri in (uc_cum_idxs if len(uc_cum_idxs) else cum_idxs)]
            panggilan_str = extract_vocatives_causal(voc_texts, B, alias_by_target.get(B, []))

            prev_info = last_state.get((A, B))
            prev_lbl = prev_info[0] if prev_info else "-"
            berubah = False
            if prev_info is not None and prev_info[1] >= 8 and n_ch_ab >= 2 and sikap_win != prev_info[0]:
                berubah = True
                shifts_ch.append(f"{rom_map.get(A, A)} -> {rom_map.get(B, B)}: {prev_info[0]} => {sikap_win}")
            last_state[(A, B)] = (sikap_win, n_cum)

            # Kutipan terbaik di chapter ini
            ch_ab_idxs = [h[1] for h in hist if h[0] == t_idx]
            subst_ch = [ri for ri in ch_ab_idxs if len(teks_col[ri]) >= 8]
            pick_ev = sorted(subst_ch if subst_ch else ch_ab_idxs, key=lambda ri: -len(teks_col[ri]))[:2]
            bukti_ch = " || ".join(f"[{tipe_col[ri]}] {teks_col[ri]}" for ri in pick_ev)

            row_rec = dict(
                chapter=ch,
                pembicara=A,
                pembicara_romawi=rom_map.get(A, A),
                target=B,
                target_romawi=rom_map.get(B, B),
                teks_ch_ini=int(n_ch_ab),
                teks_jendela=int(len(win_idxs)),
                teks_kumulatif=int(n_cum),
                status_relasi_sosial=rel_lbl,
                sikap_terkini=sikap_win,
                sikap_kumulatif=sikap_cum,
                sikap_sebelumnya=prev_lbl,
                berubah_di_ch_ini=berubah,
                register_id=reg_id,
                panggilan_sd_ch=panggilan_str,
                sopan_jendela_pct=round(feat_win["sopan"], 1),
                ragu_jendela_pct=round(feat_win["ragu"], 1),
                tawa_jendela_pct=round(feat_win["tawa"], 1),
                maki_jendela_pct=round(feat_win["maki"], 1),
                bukti_ch_ini=bukti_ch,
            )
            history_rows.append(row_rec)
            latest_pair_row[(A, B)] = row_rec

        # 4) Baris ringkasan linimasa per chapter
        if active_ch_pairs:
            top_pair, top_n = active_ch_pairs.most_common(1)[0]
            sorotan_str = f"{rom_map.get(top_pair[0], top_pair[0])} -> {rom_map.get(top_pair[1], top_pair[1])} ({top_n} teks)"
            top_idxs = [h[1] for h in pair_hist[top_pair] if h[0] == t_idx]
            s_top = [ri for ri in top_idxs if len(teks_col[ri]) >= 8]
            ev_ri = sorted(s_top if s_top else top_idxs, key=lambda ri: -len(teks_col[ri]))[:1]
            kutip_sorotan = f"[{tipe_col[ev_ri[0]]}] {teks_col[ev_ri[0]]}" if ev_ri else "-"
        else:
            sorotan_str, kutip_sorotan = "-", "-"

        deb_list = c_info["debut_by_ch"][ch]
        deb_str = "; ".join(f"{rom_map.get(d, d)} ({d})" for d in deb_list) if deb_list else "-"
        unl_list = c_info["unlocked_by_ch"][ch]
        unl_str = "; ".join(unl_list) if unl_list else "-"

        timeline_rows.append(
            dict(
                chapter=ch,
                n_balon=int(len(rows_ch)),
                n_tokoh_aktif_ch=int(len(active_ch_chars)),
                tokoh_debut_ch=deb_str,
                n_tokoh_tercatat_sd_ch=c_info["seen_count_by_ch"][ch],
                julukan_baru_terkunci_ch=unl_str,
                n_julukan_terkunci_sd_ch=len(aliases_now),
                n_perubahan_sikap_ch=len(shifts_ch),
                daftar_perubahan_sikap_ch=" | ".join(shifts_ch) if shifts_ch else "-",
                n_perubahan_relasi_sosial_ch=len(social_shifts_ch),
                daftar_perubahan_relasi_sosial_ch=" | ".join(social_shifts_ch) if social_shifts_ch else "-",
                sorotan_pasangan_ch=sorotan_str,
                kutipan_sorotan_ch=kutip_sorotan,
            )
        )

        # Helper untuk ringkasan relasi sosial dua arah (dipakai untuk snapshot & ekspor akhir)
        def build_bidirectional_table() -> list[dict]:
            bidir = []
            for u in sorted(known_unord_pairs):
                X, Y = u[0], u[1]
                n_xy = len(pair_hist.get((X, Y), []))
                n_yx = len(pair_hist.get((Y, X), []))
                tot_two = n_xy + n_yx
                if tot_two < 8 or max(spk_total_cnt[X], spk_total_cnt[Y]) < MIN_CHAR_CUM:
                    continue
                if n_yx > n_xy:
                    A, B = Y, X
                    n_ab, n_ba = n_yx, n_xy
                else:
                    A, B = X, Y
                    n_ab, n_ba = n_xy, n_yx
                sikap_ab, sp_w_ab, mk_w_ab = get_dir_attitude(A, B, t_idx, rata_g)
                sikap_ba, sp_w_ba, mk_w_ba = get_dir_attitude(B, A, t_idx, rata_g)
                rel_lbl, role_ab, role_ba = infer_social_relation(
                    A, B, ch, t_idx, sikap_ab, sikap_ba, mk_w_ab, mk_w_ba, update_state=False
                )
                reg_ab = recommend_register(sp_w_ab, sp_w_ba if n_ba else None, mk_w_ab, role_ab=role_ab)
                reg_ba = recommend_register(sp_w_ba, sp_w_ab if n_ab else None, mk_w_ba, role_ab=role_ba)
                hist_str = " -> ".join(f"{r_lbl} ({r_ch})" for r_ch, r_lbl in social_history.get(u, [])) or rel_lbl
                active_u = (active_ch_pairs[(A, B)] + active_ch_pairs[(B, A)]) > 0 or (u in touched_u_ch)
                bidir.append(
                    dict(
                        tokoh_1=A,
                        tokoh_1_romawi=rom_map.get(A, A),
                        tokoh_2=B,
                        tokoh_2_romawi=rom_map.get(B, B),
                        total_teks_dua_arah=int(tot_two),
                        aktif_di_ch=bool(active_u),
                        status_relasi_sosial=rel_lbl,
                        riwayat_perubahan_status=hist_str,
                        sikap_1_ke_2=sikap_ab if n_ab >= 3 else "-",
                        sikap_2_ke_1=sikap_ba if n_ba >= 3 else "-",
                        register_1_ke_2=reg_ab,
                        register_2_ke_1=reg_ba,
                    )
                )
            bidir.sort(key=lambda r: (-int(r["aktif_di_ch"]), -r["total_teks_dua_arah"]))
            return bidir

        # 5) Tangkap keadaan lengkap snapshot pada milestone / target chapter (100% bebas spoiler > ch)
        if ch in snapshot_targets:
            chars_snap = []
            for spk in sorted(c_info["seen_snap_by_ch"][ch], key=lambda x: -spk_total_cnt[x]):
                n_t = spk_total_cnt[spk]
                if n_t < 3:
                    continue
                base_s = get_base_a(spk, rata_g)
                pk_pct = 100.0 * spk_pk_cnt[spk] / max(1, n_t)
                traits_s, def_reg_s = infer_persona_traits(base_s, rata_g, pk_pct)
                chars_snap.append(
                    dict(
                        pembicara=spk,
                        nama_romawi=rom_map.get(spk, spk),
                        aktif_di_chapter=spk in active_ch_chars,
                        baru_debut=spk in deb_list,
                        total_teks=int(n_t),
                        persen_pikiran=round(pk_pct, 1),
                        jumlah_chapter=len(spk_ch_set[spk]),
                        debut_chapter=spk_first_ch.get(spk, ch),
                        sifat_otomatis=traits_s,
                        register_default=def_reg_s,
                    )
                )

            pairs_snap = []
            for (A, B), hist in pair_hist.items():
                if len(hist) < MIN_PAIR_CUM or spk_total_cnt[A] < MIN_CHAR_CUM:
                    continue
                if (A, B) in latest_pair_row and active_ch_pairs[(A, B)] > 0:
                    rec_s = dict(latest_pair_row[(A, B)])
                else:
                    base_a = get_base_a(A, rata_g)
                    win_list = [h for h in hist if h[0] >= t_idx - (WINDOW_CHAPTERS - 1)]
                    if len(win_list) < WINDOW_MIN_TEXTS:
                        win_list = hist[-WINDOW_FALLBACK_TEXTS:]
                    win_idxs = np.array([h[1] for h in win_list], dtype=np.int32)
                    cum_idxs = np.array([h[1] for h in hist], dtype=np.int32)
                    sikap_win, _, feat_win = eval_slice(win_idxs, {h[0] for h in win_list}, A, B, base_a)
                    sikap_cum, _, _ = eval_slice(cum_idxs, {h[0] for h in hist}, A, B, base_a)
                    sikap_rev, sp_ba_w, maki_ba_w = get_dir_attitude(B, A, t_idx, rata_g)
                    rel_lbl, role_ab, _ = infer_social_relation(
                        A, B, ch, t_idx, sikap_win, sikap_rev, feat_win["maki"], maki_ba_w, update_state=False
                    )
                    rev_hist = pair_hist.get((B, A))
                    sp_ba = None
                    if rev_hist:
                        ri_v = np.array([h[1] for h in rev_hist], dtype=np.int32)
                        ru_v = ri_v[arr_uc[ri_v] > 0.5]
                        if len(ru_v):
                            sp_ba = float(arr_sopan[ru_v].mean())
                    uc_cum_idxs = cum_idxs[arr_uc[cum_idxs] > 0.5]
                    voc_texts = [teks_col[ri] for ri in (uc_cum_idxs if len(uc_cum_idxs) else cum_idxs)]
                    rec_s = dict(
                        chapter=chs[hist[-1][0]],
                        pembicara=A,
                        pembicara_romawi=rom_map.get(A, A),
                        target=B,
                        target_romawi=rom_map.get(B, B),
                        teks_ch_ini=int(active_ch_pairs[(A, B)]),
                        teks_jendela=int(len(win_idxs)),
                        teks_kumulatif=int(len(hist)),
                        status_relasi_sosial=rel_lbl,
                        sikap_terkini=sikap_win,
                        sikap_kumulatif=sikap_cum,
                        sikap_sebelumnya=last_state.get((A, B), ("-", 0))[0],
                        berubah_di_ch_ini=False,
                        register_id=recommend_register(feat_win["sopan"], sp_ba, feat_win["maki"], role_ab=role_ab),
                        panggilan_sd_ch=extract_vocatives_causal(voc_texts, B, alias_by_target.get(B, [])),
                        sopan_jendela_pct=round(feat_win["sopan"], 1),
                        ragu_jendela_pct=round(feat_win["ragu"], 1),
                        tawa_jendela_pct=round(feat_win["tawa"], 1),
                        maki_jendela_pct=round(feat_win["maki"], 1),
                        bukti_ch_ini="-",
                    )
                pairs_snap.append(rec_s)
            pairs_snap.sort(key=lambda r: (-int(r["teks_ch_ini"] > 0), -r["teks_kumulatif"]))

            nicks_snap = []
            for al in sorted(aliases_now):
                lk = c_info["nick_ledger"][al]
                nicks_snap.append(
                    dict(
                        julukan=al,
                        target=lk["target"],
                        target_romawi=lk["target_romawi"],
                        ch_pertama_muncul=lk["ch_pertama_muncul"],
                        ch_sah_terkunci=lk["ch_sah_terkunci"],
                        kategori=lk["kategori_awal_saat_terkunci"] if ch == lk["ch_sah_terkunci"] else lk["kategori_akhir"],
                    )
                )

            snapshot_cache[ch] = dict(
                chapter=ch,
                timeline=timeline_rows[-1],
                active_ch_chars=sorted(active_ch_chars, key=lambda x: -spk_total_cnt[x]),
                chars=chars_snap,
                bidirectional_relations=build_bidirectional_table(),
                pairs=pairs_snap,
                nicks=nicks_snap,
                shifts_ch=shifts_ch,
                social_shifts_ch=social_shifts_ch,
                aliases_now=dict(aliases_now),
            )

        if t_idx == len(chs) - 1:
            final_bidir_rows = build_bidirectional_table()

    # Simpan berkas CSV utama
    df_tl = pd.DataFrame(timeline_rows)
    df_hist = pd.DataFrame(history_rows)
    df_rel = pd.DataFrame(
        [
            {
                "tokoh_1": r["tokoh_1"],
                "tokoh_1_romawi": r["tokoh_1_romawi"],
                "tokoh_2": r["tokoh_2"],
                "tokoh_2_romawi": r["tokoh_2_romawi"],
                "total_teks_dua_arah": r["total_teks_dua_arah"],
                "status_relasi_akhir": r["status_relasi_sosial"],
                "riwayat_perubahan_status": r["riwayat_perubahan_status"],
                "sikap_1_ke_2": r["sikap_1_ke_2"],
                "sikap_2_ke_1": r["sikap_2_ke_1"],
                "register_1_ke_2": r["register_1_ke_2"],
                "register_2_ke_1": r["register_2_ke_1"],
            }
            for r in sorted(final_bidir_rows, key=lambda x: -x["total_teks_dua_arah"])
        ]
    )
    nick_rows = sorted(
        c_info["nick_ledger"].values(),
        key=lambda x: (x["ch_sah_terkunci"], -x["n_panggilan_vokatif"]),
    )
    df_nick = pd.DataFrame(nick_rows)

    df_tl.to_csv(csv_out_dir / "linimasa_chapter.csv", index=False, encoding="utf-8-sig")
    df_hist.to_csv(csv_out_dir / "riwayat_sikap_bertahap.csv", index=False, encoding="utf-8-sig")
    df_rel.to_csv(csv_out_dir / "relasi_sosial_dua_arah.csv", index=False, encoding="utf-8-sig")
    df_nick.to_csv(csv_out_dir / "julukan_otomatis_bertahap.csv", index=False, encoding="utf-8-sig")

    # Ekspor contoh snapshot Markdown & JSON
    json_wanted = snapshot_targets if args.sampai else {"ch016", "ch144", chs[-1]}
    for ch_s in sorted(snapshot_cache):
        sc = snapshot_cache[ch_s]
        tl = sc["timeline"]
        md_lines = [
            f"# Snapshot Glosarium Bertahap — s/d `{ch_s}` *(100% Bebas Spoiler)*",
            "",
            f"- **Tokoh dikenal s/d `{ch_s}`:** `{tl['n_tokoh_tercatat_sd_ch']}` tokoh bernama (`{tl['n_tokoh_aktif_ch']}` aktif di `{ch_s}`).",
            f"- **Tokoh baru debut di `{ch_s}`:** {tl['tokoh_debut_ch']}",
            f"- **Julukan baru terkunci di `{ch_s}`:** {tl['julukan_baru_terkunci_ch']}",
            f"- **Total julukan terverifikasi s/d `{ch_s}`:** `{tl['n_julukan_terkunci_sd_ch']}` julukan.",
            f"- **Sorotan pasangan di `{ch_s}`:** {tl['sorotan_pasangan_ch']}",
            f"  - *Kutipan sorotan:* `{tl['kutipan_sorotan_ch']}`",
            "",
            f"## Perubahan Relasi & Sikap yang Terjadi di `{ch_s}`",
        ]
        if sc["social_shifts_ch"]:
            for sh_r in sc["social_shifts_ch"]:
                md_lines.append(f"- **[Relasi Sosial]** **{sh_r}**")
        if sc["shifts_ch"]:
            for sh_item in sc["shifts_ch"]:
                md_lines.append(f"- **[Sikap]** **{sh_item}**")
        if not sc["social_shifts_ch"] and not sc["shifts_ch"]:
            md_lines.append(f"- Tidak ada pergeseran relasi sosial atau label sikap besar pada `{ch_s}`.")

        md_lines += ["", f"## Julukan Terverifikasi s/d `{ch_s}` (Nol Kamus Bawaan)"]
        if sc["nicks"]:
            md_lines += [
                "| Julukan | Pemilik | Mulai Muncul | Sah Terkunci | Status |",
                "|---|---|---|---|---|",
            ]
            for nk in sc["nicks"]:
                md_lines.append(
                    f"| **{nk['julukan']}** | {nk['target_romawi']} ({nk['target']}) | `{nk['ch_pertama_muncul']}` | `{nk['ch_sah_terkunci']}` | {nk['kategori']} |"
                )
        else:
            md_lines.append(f"- Belum ada julukan yang memenuhi 4 gerbang verifikasi s/d `{ch_s}`.")

        md_lines += [
            "",
            f"## Ringkasan Relasi Sosial Dua Arah (`A <-> B`) s/d `{ch_s}`",
            "| Pasangan Tokoh (`A <-> B`) | Teks Dua Arah | Status Relasi Sosial | Sikap `A -> B` | Sikap `B -> A` | Panduan Sapaan Indonesia |",
            "|---|---:|---|---|---|---|",
        ]
        for br in sc["bidirectional_relations"][:35]:
            md_lines.append(
                f"| **{br['tokoh_1_romawi']} <-> {br['tokoh_2_romawi']}** | {br['total_teks_dua_arah']} | "
                f"**{br['status_relasi_sosial']}** | {br['sikap_1_ke_2']} | {br['sikap_2_ke_1']} | {br['register_1_ke_2']} |"
            )

        md_lines += [
            "",
            f"## Tokoh Aktif & Profil Komunikasi s/d `{ch_s}`",
            "| Tokoh | Debut | Total Teks s/d Ini | % Batin | Aktif di Chapter Ini? | Sifat Otomatis |",
            "|---|---|---:|---:|:---:|---|",
        ]
        for ch_obj in sc["chars"][:25]:
            stat_ch = "Baru Debut" if ch_obj["baru_debut"] else ("Ya" if ch_obj["aktif_di_chapter"] else "-")
            md_lines.append(
                f"| **{ch_obj['nama_romawi']}** ({ch_obj['pembicara']}) | `{ch_obj['debut_chapter']}` | "
                f"{ch_obj['total_teks']} | {ch_obj['persen_pikiran']:.1f}% | {stat_ch} | {ch_obj['sifat_otomatis']} |"
            )

        md_lines += [
            "",
            f"## Peta Sikap Terkini (`A -> B`) s/d `{ch_s}` *(Jendela 20 Chapter / 15 Balon Terakhir)*",
            "| Pembicara (`A`) | Target (`B`) | Teks (`ch` / Kumulatif) | Status Relasi Sosial | Sikap Terkini | Sikap Kumulatif | Panggilan Terdeteksi | Register Indonesia |",
            "|---|---|---:|---|---|---|---|---|",
        ]
        for pr in sc["pairs"][:40]:
            md_lines.append(
                f"| **{pr['pembicara_romawi']}** | **{pr['target_romawi']}** | {pr['teks_ch_ini']} / {pr['teks_kumulatif']} | "
                f"{pr['status_relasi_sosial']} | **{pr['sikap_terkini']}** | {pr['sikap_kumulatif']} | {pr['panggilan_sd_ch']} | {pr['register_id']} |"
            )

        (snap_dir / f"snapshot_{ch_s}.md").write_text("\n".join(md_lines), encoding="utf-8")
        if ch_s in json_wanted:
            (snap_dir / f"snapshot_{ch_s}.json").write_text(
                json.dumps(sc, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    # Tulis README utama saat run penuh (atau di csv_out_dir saat run berbatas)
    if not args.sampai or args.out != "glosarium/bertahap":
        def pick_pair(ch_s: str, a_kr: str, b_kr: str) -> str:
            sc = snapshot_cache.get(ch_s)
            if not sc:
                return "-"
            rel_s = "-"
            for br in sc["bidirectional_relations"]:
                if {br["tokoh_1"], br["tokoh_2"]} == {a_kr, b_kr}:
                    rel_s = br["status_relasi_sosial"]
                    break
            for pr in sc["pairs"]:
                if pr["pembicara"] == a_kr and pr["target"] == b_kr:
                    return f"[{rel_s}] **{pr['sikap_terkini']}** (`{pr['teks_kumulatif']}` teks, panggilan: {pr['panggilan_sd_ch']})"
            return "Belum cukup interaksi"

        readme_lines = [
            "# Glosarium Bertahap Per Chapter *(Zero-Hardcode, Relasi Sosial & Anti-Spoiler)*",
            "",
            f"Dihasilkan otomatis pada **`{len(chs)}` chapter (`{chs[0]}..{chs[-1]}`)** menggunakan [glosarium_bertahap.py](../../glosarium_bertahap.py) **100% tanpa LLM generatif besar** dan **tanpa daftar alias/tokoh bawaan komik**.",
            "",
            "## 1. Berkas Utama",
            "- [relasi_sosial_dua_arah.csv](relasi_sosial_dua_arah.csv) — peta status relasi sosial dua arah (`A <-> B`: *Orang Tua-Anak, Kakak-Adik Kandung, Berpacaran, Mantan Pacar, Gebetan, Senior-Junior, Sahabat Dekat, Rival*) beserta riwayat perubahannya.",
            "- [linimasa_chapter.csv](linimasa_chapter.csv) — linimasa per chapter (tokoh debut, julukan yang terkunci, serta perubahan relasi sosial dan sikap).",
            "- [riwayat_sikap_bertahap.csv](riwayat_sikap_bertahap.csv) — log lengkap setiap pembaruan sikap & register `(A -> B)` menggunakan jendela bergeser (*sliding window*) `20` chapter / `15` balon terakhir.",
            "- [julukan_otomatis_bertahap.csv](julukan_otomatis_bertahap.csv) — daftar julukan terverifikasi otomatis oleh **4 gerbang** beserta chapter penguncian kausalnya.",
            "- `contoh_snapshot/` — contoh hasil akhir *snapshot* bebas spoiler per titik baca:",
        ]
        for ch_s in sorted(snapshot_cache):
            readme_lines.append(f"  - [snapshot_{ch_s}.md](contoh_snapshot/snapshot_{ch_s}.md)")

        if len(df_rel):
            readme_lines += [
                "",
                "## 2. Contoh Relasi Sosial Kunci yang Terdeteksi Otomatis (Nol Hardcode)",
                "| Pasangan (`A <-> B`) | Total Teks | Status Akhir | Riwayat Perubahan Kausal |",
                "|---|---:|---|---|",
            ]
            shown = 0
            for rr in df_rel.itertuples():
                st = rr.status_relasi_akhir
                if shown < 18 and (
                    st.startswith(("Orang Tua", "Suami", "Kakak-Adik", "Berpacaran", "Mantan", "Gebetan", "Saling", "Senior"))
                    or rr.total_teks_dua_arah >= 400
                ):
                    readme_lines.append(
                        f"| **{rr.tokoh_1_romawi} <-> {rr.tokoh_2_romawi}** | {rr.total_teks_dua_arah} | **{st}** | {rr.riwayat_perubahan_status} |"
                    )
                    shown += 1

        if len(df_nick):
            readme_lines += [
                "",
                "## 3. Julukan Otomatis yang Berhasil Diverifikasi (Nol Kamus Manual)",
                "| Julukan | Target | Muncul Pertama | Sah Terkunci | Kemurnian | Jamo | Orang ke-3 | Kategori Akhir |",
                "|---|---|---|---:|---:|---:|---:|---|",
            ]
            for nr in df_nick.itertuples():
                readme_lines.append(
                    f"| **{nr.julukan}** | {nr.target_romawi} ({nr.target}) | `{nr.ch_pertama_muncul}` | `{nr.ch_sah_terkunci}` | "
                    f"{nr.kemurnian:.2f} (`{nr.n_panggilan_vokatif}/{nr.total_kandidat}`) | {nr.kemiripan_jamo:.2f} | {nr.acuan_orang_ke3}× | {nr.kategori_akhir} |"
                )

        if "ch016" in snapshot_cache and chs[-1] in snapshot_cache:
            readme_lines += [
                "",
                "## 4. Contoh Evolusi Relasi & Sikap Lintas Snapshot",
                "| Titik Baca | Seol Hyorim -> Ji Suwon | Park Dong -> Lee Rina |",
                "|---|---|---|",
            ]
            for mc in ("ch005", "ch016", "ch055", "ch074", "ch127", "ch144", chs[-1]):
                if mc in snapshot_cache:
                    readme_lines.append(
                        f"| `{mc}` | {pick_pair(mc, '설효림', '지수원')} | {pick_pair(mc, '박동', '이리나')} |"
                    )

        readme_lines += [
            "",
            "## 5. Pemakaian untuk Batas Baca Tertentu / Komik Baru",
            "```bash",
            "python glosarium_bertahap.py --sampai ch035",
            "python glosarium_bertahap.py --dialog data_komik_baru.csv --out hasil_baru --sampai ch020",
            "```",
        ]
        (csv_out_dir / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")

    tot_shifts = int(df_tl["n_perubahan_sikap_ch"].sum())
    tot_rel_shifts = int(df_tl["n_perubahan_relasi_sosial_ch"].sum())
    print(
        f"Selesai dalam {time.time() - t0:.1f} dtk: {len(df_tl)} chapter, {len(df_rel)} relasi dua arah ({tot_rel_shifts} transisi sosial), "
        f"{len(df_nick)} julukan terverifikasi, {len(df_hist)} entri pembaruan sikap ({tot_shifts} transisi sikap) -> {csv_out_dir}/",
        flush=True,
    )


if __name__ == "__main__":
    main()
