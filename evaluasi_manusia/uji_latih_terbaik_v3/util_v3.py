"""util_v3.py — Normalisasi OCR/slang webtoon Korea, filter linguistik & atribusi v3, dan reranker Manhwa-NLI."""
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import adegan
import cek_atribusi as C

KB_MODEL = "EbanLee/kobart-summary-v3"
NLI_BASE_MODEL = "Huffon/klue-roberta-base-nli"

RE_PURE_NOISE = re.compile(r"[\s.,!?~…;:\-'\"·•()\[\]<>♡♥☆★ㅋㅎㅠㅜㅡ_+=/*#@$%^&|\\zZ]+")
RE_CREDIT = re.compile(
    r"글\s*/?\s*그림\s*[:：]?\s*여노|글/그림|채색\s*도움|별이삼[샵삽삼]|naver\.com|instagram|^\s*작가님",
    re.I,
)
SPLIT = lambda t: [k.strip() for k in re.split(r"(?<=[.!?])\s+", str(t).strip()) if k.strip()]

# 1. Aturan umum normalisasi OCR & slang jamo dialog webtoon Korea
OCR_SLANG_RULES = [
    # Kata tunjuk + ㅅㄲ -> 녀석 (agar referen orang tidak hilang / bocor jadi jamo)
    (re.compile(r"이\s*ㅅㄲ들"), "이 녀석들"),
    (re.compile(r"저\s*ㅅㄲ들"), "저 녀석들"),
    (re.compile(r"그\s*ㅅㄲ들"), "그 녀석들"),
    (re.compile(r"이\s*ㅅㄲ"), "이 녀석"),
    (re.compile(r"저\s*ㅅㄲ"), "저 녀석"),
    (re.compile(r"그\s*ㅅㄲ"), "그 녀석"),
    (re.compile(r"개\s*ㅅㄲ"), "녀석"),
    (re.compile(r"ㅅㄲ들"), "녀석들"),
    (re.compile(r"(?<![가-힣])ㅅㄲ(?=[가이의을를도은는와과랑한테])"), "녀석"),
    # Slang singkatan konsonan umum
    (re.compile(r"ㅈㄴ"), "엄청"),
    (re.compile(r"(?<![가-힣])ㅈㄹ"), "난리"),
    (re.compile(r"(?<![가-힣])ㅈㅂ(?![가-힣])"), "제발"),
    (re.compile(r"쩐ㄸ|찐ㄸ|ㅉ따"), "찐따"),
    (re.compile(r"야ㄷ(?=[을이은는도\s,.?!]|$)"), "야동"),
    (re.compile(r"피ㅅ(?=\s*붙)"), "피스"),
    (re.compile(r"ㅂㅅ들"), "너희들"),
    # Makian vokatif / interjeksi jamo murni dihapus agar tidak merusak batas klausa
    (re.compile(r"(?<![가-힣])(ㅂㅅ아|ㅅㄲ야|ㅅ꺄|ㅅ까|ㅅ카|ㅆ아|새꺄|붕신아|봉신아)(?![가-힣])"), ""),
    (re.compile(r"(?<![가-힣])(ㅅㅂ|ㅆㅂ|ㅆ발|ㅆㅂㄹ|ㅅㅂㄹ|ㅆㅂㄴ|ㅆㄴ|ㅈ까)(?![가-힣])"), ""),
    # Salah baca huruf vokal/konsonan OCR yang berulang di korpus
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


def is_pure_noise(teks: str) -> bool:
    s = str(teks).strip()
    return len(RE_PURE_NOISE.sub("", s)) == 0 or bool(RE_CREDIT.search(s))


def normalisasi_teks_v3(teks: str) -> str:
    s = re.sub(r"\s+", " ", str(teks).replace("\n", " ")).strip()
    for pat, rep in OCR_SLANG_RULES:
        s = pat.sub(rep, s)
    # Rapikan tanda baca ganda akibat penghapusan makian sisipan
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"\s+([,.?!])", r"\1", s)
    s = re.sub(r"^\s*[,]+\s*", "", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def bersih_gabung_v3_lines(u) -> list[str]:
    """Pembersihan OCR/slang v3 & penggabungan balon berurutan (kecuali Unknown)."""
    rows = []
    for r in u.itertuples():
        raw_t = re.sub(r"\s+", " ", str(r.teks).replace("\n", " ")).strip()
        if is_pure_noise(raw_t):
            continue
        t = normalisasi_teks_v3(raw_t)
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


def split_clauses(sent: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=고),\s+|(?<=며)\s+|(?<=지만),\s+|(?<=는데),\s+|(?<=자),\s+", sent.strip()) if p.strip()]
    if len(parts) >= 2 and all(len(p) >= 8 for p in parts):
        return parts
    return [sent.strip()]


def salvage_second_clause(sent: str, known_names: set[str]) -> str | None:
    """Jika kalimat majemuk 'A고, B.' punya klausa ke-2 mandiri bersubjek tokoh eksplisit, ekstrak klausa ke-2."""
    parts = [p.strip() for p in re.split(r"(?<=고),\s+|(?<=자),\s+", sent.strip()) if p.strip()]
    if len(parts) == 2:
        c2 = parts[1]
        m = re.match(r"^([가-힣]{2,4})(?:은|는|이|가)\s+.+다\.$", c2)
        if m and len(c2) >= 14 and m.group(1) in known_names:
            return c2
    return None


def make_premise(sent: str, line_pool: list[str], E_pool, enc, top_k: int = 8) -> str:
    if not line_pool:
        return ""
    e = enc([sent])[0]
    sim = E_pool @ e
    k = min(top_k, len(line_pool))
    top_idx = sorted(np.argsort(-sim)[:k].tolist())
    return "\n".join(line_pool[j] for j in top_idx)


# 2. Penyaring v3: cek_atribusi + filter format/jamo/tautologi + anti-jebakan vokatif Unknown
HUMAN_GENERIC = {
    "선생", "선생님", "교사", "엄마", "아빠", "부모님", "친구", "친구들", "학생", "학생들",
    "아이들", "애들", "사람들", "누군가", "내레이션", "그", "그녀", "남자", "여자",
    "형", "오빠", "언니", "누나", "동생", "아저씨", "아줌마", "할머니", "할아버지",
    "주인", "알바", "선배", "후배", "반장", "팀장", "팀장님", "둘", "모두",
}

RE_JAMO = re.compile(r"[\u1100-\u11FF\u3130-\u318F]")
RE_PRON = re.compile(r"(?<![가-힣])(내가|나는|나도|나를|너는|너가|니가|너네|니네)(?=[가-힣\s,.?!])")
RE_COLON = re.compile(r"^[가-힣A-Za-z0-9_()\s]{1,12}:\s")
RE_SURNAME_SSI = re.compile(r"(?<![가-힣])[가-힣]\s*씨[는이가은도]")
RE_TAUT = re.compile(r"([가-힣]{2,})[을를]?\s+하고\s+\1")
RE_SELF_SUBJ = re.compile(r"^([가-힣]{2,4})[은는]\s+\1[이가]\s+")
RE_SPEECH_SUBJ = re.compile(
    r"^([가-힣]{2,4})(?:은|는|이|가)\s+.*(?:말한다|말했다|생각한다|생각했다|묻는다|물었다|답한다|답했다|소리친다|경고한다|조언한다|불평한다|다짐한다)\.$"
)


def bersihkan_kalimat_keluaran(s: str) -> str:
    s = re.sub(r"#Person\d+#", "", str(s)).strip()
    s = re.sub(r"^내레이션:\s*", "", s).strip()
    s = re.sub(r"\s{2,}", " ", s)
    return s


class PenyaringV3:
    def __init__(self, nama_tokoh: list[str], encode):
        self.pn = C.Penyaring(nama_tokoh, encode)
        self.encode = encode
        self.known_names = (
            set(self.pn.kunci.keys())
            | {n[1:] for n in self.pn.kunci.keys() if len(n) == 3}
            | HUMAN_GENERIC
        )

    def prepare_chapter(self, d_ch):
        b = d_ch[d_ch.tipe.isin(["ucapan", "pikiran", "narasi", "tulisan"])].copy()
        b["teks_norm"] = b["teks"].astype(str).apply(normalisasi_teks_v3)
        sp = b["pembicara"].astype(str).tolist()
        txt_raw = b["teks"].astype(str).tolist()
        txt_norm = b["teks_norm"].tolist()
        E_raw = self.encode(txt_raw) if len(b) else None
        E_norm = self.encode(txt_norm) if len(b) else None
        return dict(b=b, sp=sp, txt_raw=txt_raw, txt_norm=txt_norm, E_raw=E_raw, E_norm=E_norm)

    def cek_satu(self, s: str, ch_ctx: dict) -> tuple[bool, str, bool]:
        """Return (lolos_v3, alasan, terverifikasi_positif)."""
        s = bersihkan_kalimat_keluaran(s)
        if self.pn.rusak(s):
            return False, "rusak", False
        if RE_JAMO.search(s):
            return False, "jamo", False
        if RE_COLON.search(s):
            return False, "colon", False
        if s.endswith("?") or s.endswith("!"):
            return False, "punct_quote", False
        if RE_PRON.search(s):
            return False, "pron12", False
        if RE_SURNAME_SSI.search(s):
            return False, "x_ssi", False
        if RE_TAUT.search(s):
            return False, "taut", False
        if RE_SELF_SUBJ.search(s):
            return False, "self_subj", False

        m = RE_SPEECH_SUBJ.match(s)
        if m and m.group(1) not in self.known_names:
            return False, f"bad_subj:{m.group(1)}", False

        kla = self.pn.klausa(s)
        if not kla or ch_ctx["E_norm"] is None:
            return True, "", False

        sp = ch_ctx["sp"]
        txt_raw = ch_ctx["txt_raw"]
        verif_any = False
        for nm, isi in kla:
            e_isi = self.encode([isi])[0]
            # Periksa atribusi pada teks ternormalisasi maupun teks mentah
            for E_mat in (ch_ctx["E_norm"], ch_ctx["E_raw"]):
                sim = E_mat @ e_isi
                o = np.argsort(-sim)
                top_sp = sp[o[0]]
                top_sim = float(sim[o[0]])
                if top_sim >= C.AMBANG and top_sp == "Unknown":
                    short = nm[1:] if len(nm) == 3 else nm
                    btxt = txt_raw[o[0]].strip()
                    if re.search(rf"(^|\s)(야\s*,?\s*)?{re.escape(short)}[아아야,\s?!]", btxt):
                        return False, f"voc_unknown:{nm}", False
                if top_sp in C.TAK_CEK or top_sim < C.AMBANG:
                    continue
                dekat = {sp[j] for j in o[:5] if sim[j] >= top_sim - C.SELISIH}
                if nm not in dekat:
                    return False, f"atribusi:{nm}->{top_sp}", False
                verif_any = True
        return True, "", verif_any


@torch.no_grad()
def batch_manhwa_nli(prems: list[str], hyps: list[str], tok, mdl, dev: str, bs: int = 32) -> list[float]:
    if not hyps:
        return []
    out = []
    for i in range(0, len(hyps), bs):
        inp = tok(
            prems[i : i + bs],
            hyps[i : i + bs],
            padding=True,
            truncation=True,
            max_length=508,
            return_token_type_ids=False,
            return_tensors="pt",
        ).to(dev)
        pr = torch.softmax(mdl(**inp).logits, dim=-1).cpu().numpy()
        out.extend(pr[:, 1].tolist())
    return [float(x) for x in out]
