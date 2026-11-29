"""glosarium_karakter.py — Ekstraksi otomatis glosarium tokoh & sikap terarah (A -> B) tanpa LLM besar.

Menghasilkan di folder `glosarium/`:
  - glosarium_tokoh.csv     : profil gaya bicara, sifat otomatis (Indonesia), kata khas & glosa
  - sikap_relasi.csv        : sikap terarah A -> B, panggilan khas, register bahasa Indonesia, bukti kutipan
  - evolusi_sikap.csv       : dinamika perubahan sikap A -> B per arc cerita (bebas spoiler)
  - glosarium_aplikasi.json : struktur JSON siap pakai untuk aplikasi & penerjemah
  - kartu/*.md & README.md  : kartu glosarium berbahasa Indonesia untuk setiap tokoh
"""
import json
import math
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

OUT = Path("glosarium")
KARTU_DIR = OUT / "kartu"
OUT.mkdir(exist_ok=True)
KARTU_DIR.mkdir(exist_ok=True)

MIN_TEKS = 30
MIN_PAIR_TEKS = 12
MIN_ARC_TEKS = 8
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NLI_MODEL = "Huffon/klue-roberta-base-nli"
SBERT_MODEL = "snunlp/KR-SBERT-V40K-klueNLI-augSTS"

BUKAN = {"Unknown", "Narration", "SFX", "Komik dalam komik"}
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

SOPAN_RE = re.compile(r"(?:요|니다|니까|세요|죠|시오)[.!?~…\s]*$")
MAKI_RE = re.compile(r"ㅅㅂ|ㅆㅂ|씨발|시발|ㅂㅅ|병신|붕신|봉신|새끼|새꺄|새키|존나|좆|ㅈㄴ|ㅈㄹ|ㅆ발|ㅅㄲ|개새")
RAGU_RE = re.compile(r"\.\.|…")
TAWA_RE = re.compile(r"[ㅋㅎ]{2,}")

VOCATIVE_HINTS = [
    ("선배님", "kakak kelas terhormat"),
    ("선배", "kakak kelas (senior)"),
    ("형님", "abang / bos (sopan-akrab)"),
    ("선생님", "guru / Bapak-Ibu Guru (hormat)"),
    ("쌤", "guru (santai)"),
    ("형", "abang (kakak laki-laki)"),
    ("오빠", "oppa / kakak laki-laki"),
    ("누나", "nuna / kakak perempuan"),
    ("언니", "eonni / kakak perempuan"),
    ("얼빵이", "si bengong / polos"),
    ("야동", "Yadon / si cabul (ejekan akrab)"),
    ("설효", "Seolhyo (panggilan singkat akrab)"),
    ("오노", "Ono (julukan Oh Inho)"),
    ("빡미", "Ppakmi (julukan Park Mijin)"),
    ("진우", "Jinu"),
    ("야", "hei / eh (informal ke sebaya/bawah)"),
    ("임마", "hei bocah / brengsek akrab (kasar santai)"),
    ("새끼", "brengsek / bangsat (kasar)"),
    ("ㅅㄲ", "brengsek / bocah (kasar disensor)"),
    ("찐따", "cupu / pecundang (ejekan)"),
    ("친구", "teman (canggung/menyindir)"),
    ("너", "kamu (informal)"),
    ("니", "lo / kau (kasar informal)"),
]

GLOS_KATA = {
    "응": "iya / ya (santai)",
    "으응": "eh, iya (ragu)",
    "엉": "iya (logat santai)",
    "어": "eh / iya",
    "아": "ah / aduh",
    "아냐": "bukan / nggak kok",
    "아니": "nggak / bukan",
    "야": "hei",
    "진짜": "beneran / sungguh",
    "그냥": "cuma / gitu aja",
    "그림": "gambar",
    "만화": "komik / manhwa",
    "연습장": "buku sketsa",
    "미안": "maaf",
    "미안하다": "minta maaf",
    "고맙다": "terima kasih",
    "화": "amarah",
    "화내다": "marah",
    "예쁘다": "cantik",
    "귀엽다": "imut / lucu",
    "좋아하다": "suka / menyukai",
    "사랑": "cinta",
    "양아치": "preman / berandalan",
    "생각": "pikiran",
    "상상": "khayalan",
    "담배": "rokok",
    "머리": "rambut / kepala",
    "학교": "sekolah",
    "친구": "teman",
    "선배": "kakak kelas",
    "오빠": "kakak cowok",
    "형": "abang / kakak cowok",
    "누나": "kakak cewek",
    "언니": "kakak cewek",
    "노래방": "karaoke",
    "급식실": "kantin sekolah",
    "매점": "kantin kecil / koperasi",
    "헤헤": "hehe (tawa canggung)",
    "윽": "ukh (kaget/tertekan)",
    "하아": "hahh (menghela napas)",
    "시끄럽다": "berisik",
    "꺼지다": "enyah / pergi sana",
    "짜증": "kesal / jengkel",
    "재밌다": "seru / lucu",
    "재미": "keseruan",
    "괜찮다": "tidak apa-apa",
    "걱정": "khawatir",
    "무섭다": "takut / seram",
    "설효림": "Seol Hyorim",
    "지수원": "Ji Suwon",
    "박동": "Park Dong",
    "양진수": "Yang Jinsu",
    "이리나": "Lee Rina",
    "김인섭": "Kim Inseop",
    "이준현": "Lee Junhyeon",
    "오인호": "Oh Inho",
    "최진우": "Choi Jinu",
    "김진경": "Kim Jingyeong",
}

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


def load_arcs(chs_all: list[str]) -> list[tuple[str, str, str]]:
    arc_df = pd.read_csv("arc.csv", encoding="utf-8-sig")
    arcs = [(r.arc, r.dari, r.sampai) for r in arc_df.itertuples()]
    arcs.append(("시즌 2 / Musim 2", "ch145", max(chs_all)))
    return arcs


def map_chapter_to_arc(ch: str, arcs: list[tuple[str, str, str]]) -> str:
    for nm, a, b in arcs:
        if a <= ch <= b:
            return nm
    return "Lainnya"


def extract_vocab_and_glos(word_counts: list[tuple[str, float, int]], limit: int = 8) -> str:
    parts = []
    for w, z, n in word_counts[:limit]:
        gl = GLOS_KATA.get(w, "")
        parts.append(f"{w} [{gl}] ({n}×)" if gl else f"{w} ({n}×)")
    return ", ".join(parts) if parts else "-"


def fightin_words(a: Counter, b: Counter, prior: dict, top: int = 15, min_n: int = 3):
    na, nb, a0 = sum(a.values()), sum(b.values()), sum(prior.values()) + 1
    out = []
    for w, ya in a.items():
        if ya < min_n:
            continue
        aw, yb = prior[w], b.get(w, 0)
        d = math.log((ya + aw) / (na + a0 - ya - aw)) - math.log((yb + aw) / (nb + a0 - yb - aw))
        out.append((w, d / math.sqrt(1 / (ya + aw) + 1 / (yb + aw)), ya))
    return sorted(out, key=lambda x: -x[1])[:top]


def compute_style_metrics(sub_df: pd.DataFrame) -> dict:
    if not len(sub_df):
        return dict(n=0, panjang=0.0, sopan=0.0, tanya=0.0, seru=0.0, ragu=0.0, tawa=0.0, maki=0.0)
    return dict(
        n=int(len(sub_df)),
        panjang=float(sub_df["panjang"].mean()),
        sopan=float(sub_df["% sopan"].mean()),
        tanya=float(sub_df["% tanya"].mean()),
        seru=float(sub_df["% seru"].mean()),
        ragu=float(sub_df["% ragu (...)"].mean()),
        tawa=float(sub_df["% ㅋ/ㅎ"].mean()),
        maki=float(sub_df["% makian"].mean()),
    )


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


def extract_vocatives(texts: list[str], target_kr: str) -> str:
    joined = "\n".join(texts)
    found = []
    kinship = {"형", "오빠", "누나", "언니", "선배", "선배님", "형님", "쌤", "선생님"}
    for tok, gl in VOCATIVE_HINTS:
        if tok in kinship:
            # Hanya hitung jika di posisi vokatif (awal kalimat, atau diikuti koma/tanya/seru/panggilan, bukan "오빠가/형이...")
            cnt = 0
            for t in texts:
                if re.search(rf"(?:^|[,\s\"']){re.escape(tok)}(?=[,\s.?!~]|$|아|야|님)", t) and not re.search(rf"{re.escape(tok)}(?:가|는|은|를|도|의|한테)", t):
                    cnt += 1
        elif tok in {"친구", "임마", "야", "너", "니"}:
            cnt = len(re.findall(rf"(?<![가-힣]){re.escape(tok)}(?=[가-힣\s,.?!~]|$)", joined))
        else:
            cnt = len(re.findall(re.escape(tok), joined))
        if cnt >= 2:
            found.append((cnt, f"{tok} [{gl}] ({cnt}×)"))
    if len(target_kr) == 3:
        short = target_kr[1:]
        cnt_call = len(re.findall(rf"(?<![가-힣])(?:{re.escape(target_kr)}|{re.escape(short)})(?:아|야|이)(?=[,\s.?!~]|$)", joined))
        if cnt_call >= 2:
            found.append((cnt_call, f"{short}아/야 [panggilan akrab] ({cnt_call}×)"))
    found.sort(key=lambda x: -x[0])
    return "; ".join(x[1] for x in found[:4]) if found else "-"


def recommend_register(sp_ab: float, sp_ba: float | None, maki_ab: float, n_sopan: int) -> tuple[str, str]:
    if sp_ab >= 20.0:
        return "Hormat -> Akrab/Senior ('saya - Kak/Senior')", "Pemakai bahasa hormat (Jondaetmal)"
    if sp_ba is not None and sp_ba >= 20.0 and sp_ab < 8.0:
        return "Senior/Lebih Tinggi -> Sopan ('aku/gue - kamu/dik')", "Bicara santai kepada yang berbahasa hormat"
    if maki_ab >= 7.0:
        return "Kasar / Ketus ('gue - lo' keras)", "Bahasa santai penuh makian"
    if maki_ab <= 1.2 and sp_ab >= 5.0:
        return "Santai Sopan ('aku - kamu')", "Sebaya namun relatif halus"
    return "Santai Akrab ('aku - kamu' / 'gue - lo' ringan)", "Bahasa sebaya santai (Banmal)"


def select_representative_indices(grp: pd.DataFrame, vecs: np.ndarray) -> list[int]:
    """Pilih maksimal 5 balon representatif yang substantif (menghindari isian pendek '어?/응')."""
    txs = grp["teks"].tolist()
    tps = grp["tipe"].tolist()
    subst_mask = np.array([len(t) >= 8 and not re.fullmatch(r"[어아응으엥음뭐왜?!.\s~ㅋㅎ]+", t) for t in txs])
    cands_idx = np.where(subst_mask)[0] if subst_mask.sum() >= 3 else np.arange(len(txs))

    sub_vecs = vecs[cands_idx]
    centroid = sub_vecs.mean(axis=0)
    nrm = np.linalg.norm(centroid)
    if nrm > 0:
        centroid = centroid / nrm
    sims = vecs @ centroid

    uc_cands = [int(i) for i in cands_idx[np.argsort(-sims[cands_idx])] if tps[i] != "pikiran"][:3]
    pk_cands = [int(i) for i in cands_idx[np.argsort(-sims[cands_idx])] if tps[i] == "pikiran"][:2]
    picked = sorted(set(uc_cands + pk_cands))
    if not picked:
        picked = sorted(cands_idx[np.argsort(-sims[cands_idx])[:5]].tolist())
    return picked


def classify_attitude(feat: dict) -> tuple[str, str]:
    """Klasifikasi sikap terarah kompetitif berbasis leksikon batin/ucapan, kontras NLI, & delta pembicara."""
    nli_vals = [feat[k] for k in NLI_HYPOS]
    nli_mean = float(np.mean(nli_vals))
    rel = {k: feat[k] - nli_mean for k in NLI_HYPOS}

    # Pisahkan kata pujian/kagum murni agar obrolan gosip '누구 좋아하냐' antar-teman tidak salah dikira suka ke lawan bicara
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
        alasan.append(f"maki={feat['maki']:.1f}%, tawa={feat['tawa']:.1f}% (d_tawa={feat['delta_tawa']:+.1f}%)")
    elif (s_takut >= 0.35 and s_kesal >= 0.30) or (feat["lex_takut_pk"] >= 0.03 and feat["rasio_pikiran"] >= 0.25):
        label = "Tertekan / Kesal Diam-diam"
        alasan.append(f"takut={s_takut:.2f}, kesal={s_kesal:.2f}, d_ragu={feat['delta_ragu']:+.1f}%")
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
        alasan.append(f"suka={s_suka:.2f} (pk={feat['lex_suka_pk']:.2f})")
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

    detail = (
        f"ucap={feat['n_ucapan']}, pikir={feat['n_pikiran']}, sopan={feat['sopan']:.0f}%, "
        f"ragu={feat['ragu']:.0f}% ({feat['delta_ragu']:+.0f}), tawa={feat['tawa']:.0f}%, "
        f"maki={feat['maki']:.0f}% ({feat['delta_maki']:+.0f}) | "
        + "; ".join(alasan)
    )
    return label, detail


@torch.no_grad()
def batch_nli_contrast(premises: list[str], hypotheses: list[str], tok, mdl, bs: int = 64) -> list[float]:
    if not premises:
        return []
    scores = []
    for i in range(0, len(premises), bs):
        inp = tok(
            premises[i : i + bs],
            hypotheses[i : i + bs],
            padding=True,
            truncation=True,
            max_length=508,
            return_token_type_ids=False,
            return_tensors="pt",
        ).to(DEV)
        pr = torch.softmax(mdl(**inp).logits, dim=-1).cpu().numpy()
        # Entailment minus contradiction (memanfaatkan penuh skala NLI 3-kelas)
        scores.extend((pr[:, 0] - pr[:, 2]).tolist())
    return [float(x) for x in scores]


def main():
    t0 = time.time()
    print("1) Memuat data/dialog.csv, data/tokoh.csv, dan arc.csv...", flush=True)
    df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df["teks"] = df["teks"].astype(str).str.replace("\n", " ").str.strip()
    tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")

    nama_rom = dict(zip(tokoh["pembicara"], tokoh["pembicara_romawi"]))
    bernama_set = set(tokoh[tokoh["jenis"] == "tokoh bernama"]["pembicara"])
    daftar_tokoh = [
        p for p in tokoh["pembicara"]
        if p not in BUKAN and p in bernama_set and (df["pembicara"] == p).sum() >= MIN_TEKS
    ]
    all_chs = sorted(df["chapter"].unique())
    arcs = load_arcs(all_chs)
    df["arc"] = df["chapter"].map(lambda c: map_chapter_to_arc(c, arcs))

    # Fitur gaya per baris
    df["panjang"] = df["teks"].str.len().astype(float)
    df["% sopan"] = df["teks"].map(lambda t: 100.0 * bool(SOPAN_RE.search(t)))
    df["% tanya"] = df["teks"].map(lambda t: 100.0 * ("?" in t))
    df["% seru"] = df["teks"].map(lambda t: 100.0 * ("!" in t))
    df["% ragu (...)"] = df["teks"].map(lambda t: 100.0 * bool(RAGU_RE.search(t)))
    df["% ㅋ/ㅎ"] = df["teks"].map(lambda t: 100.0 * bool(TAWA_RE.search(t)))
    df["% makian"] = df["teks"].map(lambda t: 100.0 * bool(MAKI_RE.search(t)))

    print("2) Tokenisasi Kiwi (morfem isi) & pengenalan panggilan tokoh...", flush=True)
    kiwi = Kiwi()
    short_map = defaultdict(list)
    for nm in bernama_set:
        if re.fullmatch(r"[가-힣]{3}", nm):
            short_map[nm[1:]].append(nm)
    uniq_shorts = {sh: lst[0] for sh, lst in short_map.items() if len(lst) == 1}
    ambig_shorts = {sh: lst for sh, lst in short_map.items() if len(lst) > 1}

    for w in set(bernama_set) | set(ALIAS_TO_FULL) | set(uniq_shorts):
        if re.fullmatch(r"[가-힣]{2,4}", str(w)):
            kiwi.add_user_word(str(w), "NNP")

    KEEP = {"NNG", "NNP", "VV", "VA", "MAG", "IC", "XR"}
    df["kata"] = [
        [x.form + ("다" if x.tag in ("VV", "VA") else "") for x in kiwi.tokenize(t) if x.tag in KEEP and len(x.form) > 0]
        for t in df["teks"]
    ]

    # Indeks cepat chapter -> set tokoh aktif per chapter
    ch_speakers = df[df["pembicara"].isin(bernama_set)].groupby("chapter")["pembicara"].apply(set).to_dict()
    mention_terms = sorted(list(bernama_set) + list(ALIAS_TO_FULL) + list(short_map), key=len, reverse=True)
    mention_pat = re.compile("|".join(re.escape(x) for x in mention_terms))

    def detect_mentioned_target(txt: str, ch: str, speaker: str) -> str | None:
        ch_sp = ch_speakers.get(ch, set())
        hits = set()
        for m in mention_pat.findall(txt):
            if m in bernama_set and m != speaker:
                hits.add(m)
            elif m in ALIAS_TO_FULL and ALIAS_TO_FULL[m] != speaker:
                hits.add(ALIAS_TO_FULL[m])
            elif m in uniq_shorts and uniq_shorts[m] != speaker and uniq_shorts[m] in ch_sp:
                hits.add(uniq_shorts[m])
            elif m in ambig_shorts:
                cands = [cand for cand in ambig_shorts[m] if cand in ch_sp and cand != speaker]
                if len(cands) == 1:
                    hits.add(cands[0])
        if len(hits) == 1:
            return next(iter(hits))
        return None

    # 3. Atribusi target B untuk ucapan/tulisan dan pikiran
    print("3) Memetakan interaksi terarah & monolog batin (A -> B)...", flush=True)
    sub_int = df[df["tipe"].isin(["ucapan", "tulisan", "pikiran"]) & ~df["pembicara"].isin(BUKAN)].reset_index(drop=True)
    n_rows = len(sub_int)
    sp_arr = sub_int["pembicara"].tolist()
    tp_arr = sub_int["tipe"].tolist()
    ch_arr = sub_int["chapter"].tolist()
    pn_arr = sub_int["panel"].tolist()
    tx_arr = sub_int["teks"].tolist()

    targets = [None] * n_rows
    for i in range(n_rows):
        A = sp_arr[i]
        ch = ch_arr[i]
        tp = tp_arr[i]
        t_explicit = detect_mentioned_target(tx_arr[i], ch, A)
        if t_explicit is not None:
            targets[i] = t_explicit
            continue
        # Cari pembicara ucapan terdekat di panel berdekatan
        order = (i + 1, i - 1, i + 2, i - 2) if tp != "pikiran" else (i - 1, i + 1, i - 2)
        for j in order:
            if 0 <= j < n_rows and ch_arr[j] == ch and abs(pn_arr[j] - pn_arr[i]) <= 1:
                if sp_arr[j] != A and sp_arr[j] in bernama_set and tp_arr[j] in ("ucapan", "tulisan"):
                    targets[i] = sp_arr[j]
                    break

    sub_int["lawan"] = targets
    inter = sub_int.dropna(subset=["lawan"]).copy()

    # 4. Bangun glosarium per tokoh
    print("4) Menyusun glosarium per tokoh...", flush=True)
    bicara_all = df[df["tipe"].isin(["ucapan", "tulisan"])]
    rata_global = compute_style_metrics(bicara_all)
    semua_kata = Counter(w for ws in df["kata"] for w in ws)
    prior = defaultdict(lambda: 0.01, {w: 0.01 * n for w, n in semua_kata.items()})

    tokoh_rows = []
    tokoh_stats_map = {}
    for p in daftar_tokoh:
        s_all = df[df["pembicara"] == p]
        uc = s_all[s_all["tipe"].isin(["ucapan", "tulisan"])]
        pk = s_all[s_all["tipe"] == "pikiran"]
        gm = compute_style_metrics(uc)
        tokoh_stats_map[p] = gm
        pikir_pct = 100.0 * len(pk) / max(1, len(s_all))
        traits, def_reg = infer_persona_traits(gm, rata_global, pikir_pct)

        lain_uc = Counter(w for ws in bicara_all[bicara_all["pembicara"] != p]["kata"] for w in ws)
        fw_uc = fightin_words(Counter(w for ws in uc["kata"] for w in ws), lain_uc, prior, top=10, min_n=3)
        kata_khas_str = extract_vocab_and_glos(fw_uc, limit=8)

        cu = Counter(w for ws in uc["kata"] for w in ws)
        cp = Counter(w for ws in pk["kata"] for w in ws)
        fw_pk = fightin_words(cp, cu, prior, top=8, min_n=3) if len(pk) >= 15 else []
        kata_batin_str = extract_vocab_and_glos([x for x in fw_pk if x[1] > 0.8], limit=6)

        tokoh_rows.append(
            dict(
                pembicara=p,
                nama_romawi=nama_rom.get(p, p),
                total_teks=int(len(s_all)),
                n_ucapan=int(len(uc)),
                n_pikiran=int(len(pk)),
                persen_pikiran=round(pikir_pct, 1),
                jumlah_chapter=int(s_all["chapter"].nunique()),
                chapter_pertama=s_all["chapter"].min(),
                chapter_terakhir=s_all["chapter"].max(),
                sopan_pct=round(gm["sopan"], 1),
                ragu_pct=round(gm["ragu"], 1),
                tawa_pct=round(gm["tawa"], 1),
                seru_pct=round(gm["seru"], 1),
                tanya_pct=round(gm["tanya"], 1),
                maki_pct=round(gm["maki"], 1),
                sifat_otomatis=traits,
                gaya_bahasa_id=def_reg,
                kata_khas=kata_khas_str,
                kata_batin=kata_batin_str,
            )
        )

    df_tokoh_glos = pd.DataFrame(tokoh_rows)
    df_tokoh_glos.to_csv(OUT / "glosarium_tokoh.csv", index=False, encoding="utf-8-sig")

    # 5. Muat KR-SBERT & KLUE-NLI untuk representasi & skor sikap non-LLM pada pasangan (A, B)
    print(f"5) Memuat {SBERT_MODEL} & {NLI_MODEL} (offline cache)...", flush=True)
    st = SentenceTransformer(SBERT_MODEL, device=DEV)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    nli_tok = AutoTokenizer.from_pretrained(NLI_MODEL, local_files_only=True)
    nli_mdl = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL, local_files_only=True).to(DEV).eval()

    # Kumpulkan pasangan (A, B) yang memenuhi ambang >= MIN_PAIR_TEKS
    pair_groups = []
    pair_lookup = {}
    for (A, B), grp in inter.groupby(["pembicara", "lawan"]):
        if A in daftar_tokoh and len(grp) >= MIN_PAIR_TEKS:
            pair_groups.append((A, B, grp))
            pair_lookup[(A, B)] = grp

    print(f"   Total pasangan terarah (A -> B) >= {MIN_PAIR_TEKS} teks: {len(pair_groups)}", flush=True)

    # Embed seluruh teks unik dari pasangan yang lolos dalam satu batch
    all_pair_texts = sorted(set(t for _, _, grp in pair_groups for t in grp["teks"].tolist()))
    E_all = enc(all_pair_texts)
    emb_idx = {t: i for i, t in enumerate(all_pair_texts)}

    pair_contexts = []
    nli_prems = []
    nli_hyps = []
    nli_spans = []

    def build_features(grp_df: pd.DataFrame, nd: dict, base_a: dict) -> dict:
        uc = grp_df[grp_df["tipe"].isin(["ucapan", "tulisan"])]
        pk = grp_df[grp_df["tipe"] == "pikiran"]
        m_sub = compute_style_metrics(uc if len(uc) else grp_df)
        tx_all = grp_df["teks"].tolist()
        tx_pk = pk["teks"].tolist()
        rate = lambda pat, arr: float(np.mean([bool(pat.search(t)) for t in arr])) if arr else 0.0
        return dict(
            n_ucapan=int(len(uc)),
            n_pikiran=int(len(pk)),
            rasio_pikiran=float(len(pk) / max(1, len(grp_df))),
            sopan=m_sub["sopan"],
            ragu=m_sub["ragu"],
            tawa=m_sub["tawa"],
            maki=m_sub["maki"],
            seru=m_sub["seru"],
            delta_ragu=m_sub["ragu"] - base_a["ragu"],
            delta_tawa=m_sub["tawa"] - base_a["tawa"],
            delta_maki=m_sub["maki"] - base_a["maki"],
            delta_seru=m_sub["seru"] - base_a["seru"],
            lex_suka=rate(LEX_SUKA, tx_all),
            lex_peduli=rate(LEX_PEDULI, tx_all),
            lex_kesal=rate(LEX_KESAL, tx_all),
            lex_takut=rate(LEX_TAKUT, tx_all),
            lex_suka_pk=rate(LEX_SUKA, tx_pk),
            lex_peduli_pk=rate(LEX_PEDULI, tx_pk),
            lex_kesal_pk=rate(LEX_KESAL, tx_pk),
            lex_takut_pk=rate(LEX_TAKUT, tx_pk),
            **nd,
        )

    for A, B, grp in pair_groups:
        ts = grp["teks"].tolist()
        vecs = np.array([E_all[emb_idx[t]] for t in ts])
        top_pos = select_representative_indices(grp, vecs)
        prem = "\n".join(f"{nama_rom.get(A, A)} ({grp.iloc[k]['tipe']}): {ts[k]}" for k in top_pos)
        st_i = len(nli_prems)
        for hkey, htxt in NLI_HYPOS.items():
            nli_prems.append(prem)
            nli_hyps.append(htxt)
        nli_spans.append((st_i, len(nli_prems)))
        pair_contexts.append((A, B, grp, top_pos))

    nli_all_scores = batch_nli_contrast(nli_prems, nli_hyps, nli_tok, nli_mdl, bs=64)

    # Hitung sikap per pasangan & kata khas pasangan
    pair_rows = []
    user_kata_uc = {
        p: Counter(w for ws in inter[(inter["pembicara"] == p)]["kata"] for w in ws)
        for p in daftar_tokoh
    }

    for idx_p, ((A, B, grp, top_pos), (sa, sb)) in enumerate(zip(pair_contexts, nli_spans)):
        sc_slice = nli_all_scores[sa:sb]
        nli_dict = dict(zip(NLI_HYPOS.keys(), sc_slice))

        uc_ab = grp[grp["tipe"].isin(["ucapan", "tulisan"])]
        base_a = tokoh_stats_map.get(A, rata_global)
        rev_grp = pair_lookup.get((B, A))
        sp_ba = (
            float(rev_grp[rev_grp["tipe"].isin(["ucapan", "tulisan"])]["% sopan"].mean())
            if (rev_grp is not None and len(rev_grp[rev_grp["tipe"].isin(["ucapan", "tulisan"])]))
            else None
        )

        feat = build_features(grp, nli_dict, base_a)
        sikap_lbl, alasan_det = classify_attitude(feat)
        reg_id, kesopanan_desc = recommend_register(feat["sopan"], sp_ba, feat["maki"], feat["n_ucapan"])
        panggilan = extract_vocatives(uc_ab["teks"].tolist() if len(uc_ab) else grp["teks"].tolist(), B)

        # Kata khas pasangan A -> B dibanding A -> tokoh lain
        c_ab = Counter(w for ws in grp["kata"] for w in ws)
        c_a_other = user_kata_uc.get(A, Counter()) - c_ab
        fw_ab = fightin_words(c_ab, c_a_other, prior, top=6, min_n=2)
        kata_rel_str = extract_vocab_and_glos([x for x in fw_ab if x[1] > 0.7], limit=5)

        ev_rows = grp.iloc[top_pos[:2]]
        bukti_str = " || ".join(f"[{r.chapter}, {r.bubble_id}, {r.tipe}] {r.teks}" for r in ev_rows.itertuples())

        pair_rows.append(
            dict(
                pembicara=A,
                pembicara_romawi=nama_rom.get(A, A),
                target=B,
                target_romawi=nama_rom.get(B, B),
                total_teks=int(len(grp)),
                n_ucapan=feat["n_ucapan"],
                n_pikiran=feat["n_pikiran"],
                chapter_pertama=grp["chapter"].min(),
                chapter_terakhir=grp["chapter"].max(),
                sikap_utama=sikap_lbl,
                register_id=reg_id,
                arah_kesopanan=kesopanan_desc,
                panggilan_khas=panggilan,
                sopan_pct=round(feat["sopan"], 1),
                sopan_balasan_pct=round(sp_ba, 1) if sp_ba is not None else np.nan,
                ragu_pct=round(feat["ragu"], 1),
                delta_ragu=round(feat["delta_ragu"], 1),
                tawa_pct=round(feat["tawa"], 1),
                maki_pct=round(feat["maki"], 1),
                nli_suka=round(nli_dict["nli_suka"], 3),
                nli_kesal=round(nli_dict["nli_kesal"], 3),
                nli_hormat=round(nli_dict["nli_hormat"], 3),
                nli_peduli=round(nli_dict["nli_peduli"], 3),
                nli_akrab=round(nli_dict["nli_akrab"], 3),
                nli_takut=round(nli_dict["nli_takut"], 3),
                kata_khas_relasi=kata_rel_str,
                bukti_kutipan=bukti_str,
                alasan_sinyal=alasan_det,
            )
        )

    df_pairs = pd.DataFrame(pair_rows).sort_values(["pembicara", "total_teks"], ascending=[True, False])
    df_pairs.to_csv(OUT / "sikap_relasi.csv", index=False, encoding="utf-8-sig")

    # 6. Dinamika evolusi sikap per arc (hanya untuk pasangan yang muncul >= MIN_ARC_TEKS di >= 2 arc)
    print("6) Mengekstrak evolusi sikap per arc (bebas spoiler)...", flush=True)
    arc_order = {nm: idx for idx, (nm, _, _) in enumerate(arcs, 1)}
    arc_bounds = {nm: (a, b) for nm, a, b in arcs}

    arc_cands = []
    arc_prems, arc_hyps, arc_spans = [], [], []
    for (A, B), grp in inter.groupby(["pembicara", "lawan"]):
        if A not in daftar_tokoh or (A, B) not in pair_lookup:
            continue
        arc_counts = grp.groupby("arc").size()
        valid_arcs = [anm for anm, cnt in arc_counts.items() if cnt >= MIN_ARC_TEKS]
        if len(valid_arcs) < 2:
            continue
        for anm in sorted(valid_arcs, key=lambda x: arc_order.get(x, 99)):
            ga = grp[grp["arc"] == anm]
            ts = ga["teks"].tolist()
            vecs = np.array([E_all[emb_idx[t]] for t in ts])
            top_pos = select_representative_indices(ga, vecs)
            prem = "\n".join(f"{nama_rom.get(A, A)} ({ga.iloc[k]['tipe']}): {ts[k]}" for k in top_pos)
            s_i = len(arc_prems)
            for htxt in NLI_HYPOS.values():
                arc_prems.append(prem)
                arc_hyps.append(htxt)
            arc_spans.append((s_i, len(arc_prems)))
            arc_cands.append((A, B, anm, ga, top_pos))

    arc_nli_scores = batch_nli_contrast(arc_prems, arc_hyps, nli_tok, nli_mdl, bs=64)
    evo_rows = []
    for (A, B, anm, ga, top_pos), (sa, sb) in zip(arc_cands, arc_spans):
        nd = dict(zip(NLI_HYPOS.keys(), arc_nli_scores[sa:sb]))
        base_a = tokoh_stats_map.get(A, rata_global)
        feat_a = build_features(ga, nd, base_a)
        sikap_a, _ = classify_attitude(feat_a)
        a_ch, b_ch = arc_bounds[anm]
        ex_row = ga.iloc[top_pos[0]]
        evo_rows.append(
            dict(
                pembicara=A,
                pembicara_romawi=nama_rom.get(A, A),
                target=B,
                target_romawi=nama_rom.get(B, B),
                urutan_arc=arc_order.get(anm, 99),
                arc=anm,
                dari_chapter=a_ch,
                sampai_chapter=b_ch,
                total_teks=int(len(ga)),
                sopan_pct=round(feat_a["sopan"], 1),
                ragu_pct=round(feat_a["ragu"], 1),
                tawa_pct=round(feat_a["tawa"], 1),
                maki_pct=round(feat_a["maki"], 1),
                sikap_arc=sikap_a,
                contoh_kutipan=f"[{ex_row.chapter}, {ex_row.tipe}] {ex_row.teks}",
            )
        )

    df_evo = pd.DataFrame(evo_rows).sort_values(["pembicara", "target", "urutan_arc"])
    if len(df_evo):
        shift_map = (
            df_evo.groupby(["pembicara", "target"])["sikap_arc"]
            .apply(lambda s: s.nunique() >= 2)
            .to_dict()
        )
        df_evo["berubah_antar_arc"] = [shift_map.get((r.pembicara, r.target), False) for r in df_evo.itertuples()]
    df_evo.to_csv(OUT / "evolusi_sikap.csv", index=False, encoding="utf-8-sig")

    # 7. Ekspor JSON siap pakai untuk aplikasi & tulis kartu markdown Indonesia
    app_json = {}
    for r in df_tokoh_glos.itertuples():
        p = r.pembicara
        p_pairs = df_pairs[df_pairs["pembicara"] == p]
        p_evo = df_evo[df_evo["pembicara"] == p] if len(df_evo) else pd.DataFrame()
        app_json[p] = {
            "nama_romawi": r.nama_romawi,
            "kemunculan": {
                "total_teks": int(r.total_teks),
                "jumlah_chapter": int(r.jumlah_chapter),
                "rentang": f"{r.chapter_pertama}..{r.chapter_terakhir}",
                "persen_pikiran": float(r.persen_pikiran),
            },
            "sifat_otomatis": r.sifat_otomatis,
            "gaya_bahasa_id": r.gaya_bahasa_id,
            "kata_khas": r.kata_khas,
            "relasi": [
                {
                    "target_kr": pr.target,
                    "target_romawi": pr.target_romawi,
                    "total_teks": int(pr.total_teks),
                    "sikap_utama": pr.sikap_utama,
                    "register_id": pr.register_id,
                    "panggilan_khas": pr.panggilan_khas,
                    "kata_khas_relasi": pr.kata_khas_relasi,
                    "evolusi_per_arc": [
                        {
                            "arc": er.arc,
                            "sampai_chapter": er.sampai_chapter,
                            "sikap": er.sikap_arc,
                            "n": int(er.total_teks),
                        }
                        for er in p_evo[p_evo["target"] == pr.target].itertuples()
                    ] if len(p_evo) else [],
                }
                for pr in p_pairs.itertuples()
            ],
        }
    (OUT / "glosarium_aplikasi.json").write_text(json.dumps(app_json, ensure_ascii=False, indent=2), encoding="utf-8")

    # Tulis kartu markdown per tokoh
    idx_lines = [
        "# Glosarium Karakter & Peta Sikap Otomatis (*Byeolisam*)",
        "",
        "Dihasilkan otomatis **tanpa LLM generatif besar** menggunakan profil stilometrik, *Fightin' Words*, "
        "ekstraksi panggilan (*vocative*), dan verifikator NLI (`KLUE-NLI`).",
        "",
        "| Tokoh | Total Teks | % Batin | Sifat Otomatis | Jumlah Relasi (`>=12` teks) | Kartu |",
        "|---|---:|---:|---|---:|---|",
    ]
    for r in df_tokoh_glos.itertuples():
        p = r.pembicara
        fn = f"{r.nama_romawi.replace(' ', '_')}.md"
        p_pairs = df_pairs[df_pairs["pembicara"] == p]
        p_in = df_pairs[df_pairs["target"] == p].sort_values("total_teks", ascending=False)
        p_evo = df_evo[df_evo["pembicara"] == p] if len(df_evo) else pd.DataFrame()

        L = [
            f"# Glosarium Karakter: {r.nama_romawi} ({p})",
            "",
            "## 1. Profil Singkat & Gaya Bicara",
            f"- **Kemunculan:** **{r.total_teks} teks** di **{r.jumlah_chapter} chapter** (`{r.chapter_pertama}` – `{r.chapter_terakhir}`), porsi batin (**`{r.persen_pikiran:.1f}%`**).",
            f"- **Sifat komunikasi otomatis:** {r.sifat_otomatis}",
            f"- **Rekomendasi register Indonesia default:** {r.gaya_bahasa_id}",
            f"- **Statistik ucapan:** sopan `{r.sopan_pct:.1f}%` (rata-rata `{rata_global['sopan']:.1f}%`), "
            f"ragu `...` `{r.ragu_pct:.1f}%` (rata `{rata_global['ragu']:.1f}%`), "
            f"tawa `{r.tawa_pct:.1f}%`, makian `{r.maki_pct:.1f}%`.",
            f"- **Kata khas ucapan:** {r.kata_khas}",
        ]
        if r.kata_batin != "-":
            L.append(f"- **Kata khas di dalam hati (*pikiran*):** {r.kata_batin}")
        L.append("")

        if len(p_pairs):
            L += [
                "## 2. Sikap Karakter Ini Terhadap Tokoh Lain (`A -> B`)",
                "| Lawan / Target | Teks (Ucap / Batin) | Sikap Terdeteksi | Panggilan Khas | Register Indonesia |",
                "|---|---:|---|---|---|",
            ]
            for pr in p_pairs.itertuples():
                L.append(
                    f"| **{pr.target_romawi}** ({pr.target}) | {pr.total_teks} ({pr.n_ucapan}/{pr.n_pikiran}) | "
                    f"**{pr.sikap_utama}** | {pr.panggilan_khas} | {pr.register_id} |"
                )
            L += ["", "### Bukti Interaksi & Kata Khas Relasi Teratas"]
            for pr in p_pairs.head(6).itertuples():
                L.append(f"- **Terhadap {pr.target_romawi}** ({pr.sikap_utama}):")
                L.append(f"  - *Sinyal:* {pr.alasan_sinyal}")
                if pr.kata_khas_relasi != "-":
                    L.append(f"  - *Kata khas berdua:* {pr.kata_khas_relasi}")
                L.append(f"  - *Bukti kutipan:* `{pr.bukti_kutipan}`")
            L.append("")

        if len(p_in):
            L += [
                "## 3. Sikap Tokoh Lain Terhadap Karakter Ini (`B -> A`)",
                "| Tokoh | Teks | Sikap ke Dia | Panggilan yang Dipakai |",
                "|---|---:|---|---|",
            ]
            for ir in p_in.head(6).itertuples():
                L.append(f"| **{ir.pembicara_romawi}** | {ir.total_teks} | {ir.sikap_utama} | {ir.panggilan_khas} |")
            L.append("")

        if len(p_evo):
            L += [
                "## 4. Perubahan Sikap Per Arc Cerita *(Anti-Spoiler)*",
                "| Target | Arc | Rentang | Teks | Sopan / Ragu / Maki | Sikap pada Arc Tersebut | Contoh |",
                "|---|---|---|---:|---|---|---|",
            ]
            for er in p_evo.itertuples():
                L.append(
                    f"| {er.target_romawi} | {er.arc} | `{er.dari_chapter}..{er.sampai_chapter}` | {er.total_teks} | "
                    f"{er.sopan_pct:.0f}% / {er.ragu_pct:.0f}% / {er.maki_pct:.0f}% | **{er.sikap_arc}** | `{er.contoh_kutipan[:65]}` |"
                )
            L.append("")

        (KARTU_DIR / fn).write_text("\n".join(L), encoding="utf-8")
        idx_lines.append(
            f"| **{r.nama_romawi}** ({p}) | {r.total_teks} | {r.persen_pikiran:.1f}% | {r.sifat_otomatis} | {len(p_pairs)} | [{fn}](kartu/{fn}) |"
        )

    idx_lines += [
        "",
        "## Berkas Data Pendukung",
        "- [glosarium_tokoh.csv](glosarium_tokoh.csv)",
        "- [sikap_relasi.csv](sikap_relasi.csv)",
        "- [evolusi_sikap.csv](evolusi_sikap.csv)",
        "- [glosarium_aplikasi.json](glosarium_aplikasi.json)",
    ]
    (OUT / "README.md").write_text("\n".join(idx_lines), encoding="utf-8")

    n_shifts = int(df_evo[df_evo["berubah_antar_arc"]][["pembicara", "target"]].drop_duplicates().shape[0]) if len(df_evo) else 0
    print(
        f"Selesai dalam {time.time() - t0:.1f} dtk: {len(df_tokoh_glos)} tokoh, "
        f"{len(df_pairs)} relasi terarah (>= {MIN_PAIR_TEKS} teks), "
        f"{len(df_evo)} entri arc ({n_shifts} pasangan berubah sikap antar-arc) -> {OUT}/",
        flush=True,
    )


if __name__ == "__main__":
    main()
