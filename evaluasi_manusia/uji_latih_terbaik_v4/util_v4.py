"""util_v4.py — Utilitas v4: dedup penjaga, premis jendela dialog, filter PenyaringV4, salvage dua klausa, hard negatives v4, & inferensi NLI terkalibrasi."""
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if not Path("data/tokoh.csv").exists():
    os.chdir(ROOT)

import adegan
import cek_atribusi as C


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_U3 = _load_mod("_v4_u3", ROOT / "evaluasi_manusia/uji_latih_terbaik_v3/util_v3.py")
_BE = _load_mod("_v4_be", ROOT / "evaluasi_manusia/uji_latih_terbaik_v2/bersih_dan_entitas.py")

KB_MODEL = "EbanLee/kobart-summary-v3"
T5_BASE_MODEL = "dudcjs2779/dialogue-summarization-T5"
NLI_ROBERTA_MODEL = "Huffon/klue-roberta-base-nli"
NLI_MDEBERTA_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
NLI_ROBERTA_LARGE_MODEL = "klue/roberta-large"

DILARANG = _BE.DILARANG
VAL_CHS = _BE.VAL_CHS
SPLIT = _U3.SPLIT
RE_PURE_NOISE = _U3.RE_PURE_NOISE
RE_CREDIT = _U3.RE_CREDIT
OCR_SLANG_RULES = _U3.OCR_SLANG_RULES
HUMAN_GENERIC = _U3.HUMAN_GENERIC
RE_JAMO = _U3.RE_JAMO
RE_PRON = _U3.RE_PRON
RE_COLON = _U3.RE_COLON
RE_SURNAME_SSI = _U3.RE_SURNAME_SSI
RE_TAUT = _U3.RE_TAUT
RE_SELF_SUBJ = _U3.RE_SELF_SUBJ

TOKO_NAMA = _BE.TOKO_NAMA
TOKO_SET = _BE.TOKO_SET
POOL3_BAT = _BE.POOL3_BAT
POOL3_NOBAT = _BE.POOL3_NOBAT
POOL2_BAT = _BE.POOL2_BAT
POOL2_NOBAT = _BE.POOL2_NOBAT
ALL_POOL_NAMES = _BE.ALL_POOL_NAMES

is_pure_noise = _U3.is_pure_noise
normalisasi_teks_v3 = _U3.normalisasi_teks_v3
bersihkan_kalimat_keluaran = _U3.bersihkan_kalimat_keluaran
split_clauses = _U3.split_clauses
make_premise_top8 = _U3.make_premise

has_batchim = _BE.has_batchim
build_swap_map = _BE.build_swap_map
apply_swap = _BE.apply_swap
replace_names_with_particles = _BE.replace_names_with_particles
extract_names_in_text = _BE.extract_names_in_text

_RE_CMP_STRIP = re.compile(r"[\s.,!?~…\"'·]+")


def _norm_cmp(s: str) -> str:
    return _RE_CMP_STRIP.sub("", str(s))


def bersih_gabung_v4_lines(u) -> list[str]:
    """Pembersihan OCR/slang v3 + penjaga dedup berurutan + penggabungan balon (kecuali Unknown)."""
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
        nc = _norm_cmp(t)
        if rows and rows[-1][0] == key:
            np_ = _norm_cmp(rows[-1][2])
            if r.pembicara != "Unknown":
                if len(nc) >= 3 and (nc == np_ or (len(nc) >= 5 and nc in np_)):
                    continue
                if len(np_) >= 5 and np_ in nc:
                    rows[-1][2] = t
                else:
                    rows[-1][2] += " " + t
                continue
            elif len(nc) >= 12 and nc == np_:
                continue
        rows.append([key, nm + tag, t])
    if not rows:
        return adegan.teks_unit(u).splitlines()
    return [f"{lbl}: {isi}" for _, lbl, isi in rows]


def bersih_gabung_v4(u) -> str:
    return "\n".join(bersih_gabung_v4_lines(u))


def select_window_indices(sim: np.ndarray, seed_k: int = 5, radius: int = 1, max_lines: int = 12) -> list[int]:
    """Pilih seed_k baris paling mirip + tetangga j-radius..j+radius secara kronologis."""
    n = len(sim)
    if n == 0:
        return []
    order = np.argsort(-sim).tolist()
    seeds = order[: min(seed_k, n)]
    picked = set(seeds)
    for j in seeds:
        if len(picked) >= max_lines:
            break
        for d in range(1, radius + 1):
            for nb in (j - d, j + d):
                if 0 <= nb < n and nb not in picked:
                    picked.add(nb)
                    if len(picked) >= max_lines:
                        break
            if len(picked) >= max_lines:
                break
    return sorted(picked)


def make_premise_window(
    sent: str,
    line_pool: list[str],
    E_pool: np.ndarray,
    enc,
    seed_k: int = 5,
    radius: int = 1,
    max_lines: int = 12,
) -> str:
    if not line_pool:
        return ""
    e = enc([sent])[0]
    sim = E_pool @ e
    idx = select_window_indices(sim, seed_k=seed_k, radius=radius, max_lines=max_lines)
    return "\n".join(line_pool[j] for j in idx)


# 3. Filter Linguistik & Atribusi v4
RE_SPEECH_SUBJ_V4 = re.compile(
    r"^([가-힣]{2,4})(?:은|는|이|가)\s+.*(?:"
    r"말한다|말했다|생각한다|생각했다|묻는다|물었다|답한다|답했다|"
    r"소리친다|경고한다|조언한다|불평한다|다짐한다|"
    r"라고 한다|라고 했다|다고 한다|다고 했다|냐고 한다|냐고 했다|자고 한다|자고 했다"
    r")\.$"
)
RE_NARR_START = re.compile(r"^내레이션(?:은|이)\s+")
RE_NARR_VERBS = re.compile(
    r"(?:설명한다|설명했다|전한다|전했다|회상한다|회상했다|보여준다|알린다|소개한다|묘사한다|강조한다|밝힌다|언급한다)"
)


class PenyaringV4:
    """Filter linguistik, anti-subjek-asing/narasi-palsu, dan cek atribusi berbasis v3."""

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
        if RE_NARR_START.match(s) and not RE_NARR_VERBS.search(s):
            return False, "bad_narration_agent", False

        m = RE_SPEECH_SUBJ_V4.match(s)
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


# 4. Bidirectional Clause Salvage
_RE_SALVAGE_SPLIT = re.compile(r"(?<=고),\s+|(?<=자),\s+|(?<=지만),\s+|(?<=는데),\s+")
_RE_CLAUSE_SUBJ = re.compile(r"^([가-힣]{2,4})(?:은|는|이|가)\s+")
_RE_CLAUSE2_FULL = re.compile(r"^([가-힣]{2,4})(?:은|는|이|가)\s+.+다\.$")
_C1_ENDINGS = [
    ("다고 하고", "다고 한다."),
    ("라고 하고", "라고 한다."),
    ("냐고 하고", "냐고 한다."),
    ("자고 하고", "자고 한다."),
    ("물어보고", "물어본다."),
    ("생각하고", "생각한다."),
    ("부탁하고", "부탁한다."),
    ("제안하고", "제안한다."),
    ("고백하고", "고백한다."),
    ("약속하고", "약속한다."),
    ("사과하고", "사과한다."),
    ("경고하고", "경고한다."),
    ("조언하고", "조언한다."),
    ("불평하고", "불평한다."),
    ("다짐하고", "다짐한다."),
    ("말하고", "말한다."),
    ("답하고", "답한다."),
    ("놀리고", "놀린다."),
    ("때리고", "때린다."),
    ("묻고", "묻는다."),
    ("있고", "있다."),
    ("없고", "없다."),
    ("하고", "한다."),
]


def salvage_clauses(sent: str, known_names: set[str]) -> list[str]:
    """Pecah kalimat majemuk 2-klausa dan selamatkan klausa ke-1 dan/atau ke-2 yang mandiri."""
    parts = [p.strip() for p in _RE_SALVAGE_SPLIT.split(sent.strip()) if p.strip()]
    if len(parts) != 2 or not all(len(p) >= 10 for p in parts):
        return []
    c1_raw, c2 = parts[0], parts[1]
    out = []

    c1_clean = c1_raw.rstrip(", ").strip()
    m1 = _RE_CLAUSE_SUBJ.match(c1_clean)
    if m1 and m1.group(1) in known_names:
        c1_fixed = None
        for suf, rep in _C1_ENDINGS:
            if c1_clean.endswith(suf):
                c1_fixed = c1_clean[: -len(suf)] + rep
                break
        if c1_fixed and len(c1_fixed) >= 12:
            out.append(c1_fixed)

    m2 = _RE_CLAUSE2_FULL.match(c2)
    if m2 and m2.group(1) in known_names and len(c2) >= 12 and c2 not in out:
        out.append(c2)

    return out


# 5. Hard Negative Generators v4
_MOOD_PAIRS = [
    (re.compile(r"달라고\s+부탁한다"), "주겠다고 한다"),
    (re.compile(r"주겠다고\s+한다"), "달라고 부탁한다"),
    (re.compile(r"지\s+말라고\s+한다"), "자고 한다"),
    (re.compile(r"자고\s+한다"), "지 말라고 한다"),
    (re.compile(r"하냐고\s+묻는다"), "한다고 말한다"),
    (re.compile(r"하냐고\s+물었다"), "한다고 말했다"),
    (re.compile(r"냐고\s+묻는다"), "다고 말한다"),
    (re.compile(r"냐고\s+물었다"), "다고 말했다"),
    (re.compile(r"인지\s+물어본다"), "라고 말한다"),
    (re.compile(r"인지\s+묻는다"), "라고 말한다"),
    (re.compile(r"고\s+묻자"), "고 말하자"),
    (re.compile(r"한다고\s+말한다"), "하냐고 묻는다"),
    (re.compile(r"한다고\s+말했다"), "하냐고 물었다"),
    (re.compile(r"다고\s+말한다"), "냐고 묻는다"),
    (re.compile(r"라고\s+말한다"), "냐고 묻는다"),
    (re.compile(r"다고\s+한다"), "냐고 묻는다"),
]


def flip_mood(sent: str) -> str | None:
    """Membalik pertanyaan <-> pernyataan serta ajakan <-> larangan/janji."""
    for pat, rep in _MOOD_PAIRS:
        if pat.search(sent):
            cand = pat.sub(rep, sent, count=1)
            cand = re.sub(r"\s{2,}", " ", cand).strip()
            if cand != sent:
                return cand
    return None


_EXTRA_NEG_PAIRS = [
    (re.compile(r"하지\s+말라고"), "하라고"),
    (re.compile(r"(?<=[가-힣\s])하라고"), "하지 말라고"),
    (re.compile(r"싫어한다"), "좋아한다"),
    (re.compile(r"거절한다"), "수락한다"),
    (re.compile(r"수락한다"), "거절한다"),
    (re.compile(r"말한다(?=[.,\s]|$)"), "말하지 않는다"),
    (re.compile(r"말했다(?=[.,\s]|$)"), "말하지 않았다"),
    (re.compile(r"생각한다(?=[.,\s]|$)"), "생각하지 않는다"),
    (re.compile(r"생각했다(?=[.,\s]|$)"), "생각하지 않았다"),
    (re.compile(r"부탁한다(?=[.,\s]|$)"), "부탁하지 않는다"),
    (re.compile(r"제안한다(?=[.,\s]|$)"), "제안하지 않는다"),
    (re.compile(r"고백한다(?=[.,\s]|$)"), "고백하지 않는다"),
    (re.compile(r"사과한다(?=[.,\s]|$)"), "사과하지 않는다"),
    (re.compile(r"경고한다(?=[.,\s]|$)"), "경고하지 않는다"),
    (re.compile(r"답한다(?=[.,\s]|$)"), "답하지 않는다"),
    (re.compile(r"물어본다(?=[.,\s]|$)"), "물어보지 않는다"),
    (re.compile(r"묻는다(?=[.,\s]|$)"), "묻지 않는다"),
    (re.compile(r"(?<![가-힣])한다(?=[.,\s]|$)"), "안 한다"),
    (re.compile(r"(?<![가-힣])했다(?=[.,\s]|$)"), "안 했다"),
]


def flip_negation_v4(sent: str) -> str | None:
    """Perluasan flip_negation dengan larangan, penolakan, dan ketidaksukaan."""
    for pat, rep in _EXTRA_NEG_PAIRS:
        if pat.search(sent):
            cand = pat.sub(rep, sent, count=1)
            cand = re.sub(r"\s{2,}", " ", cand).strip()
            if cand != sent:
                return cand
    return _BE.flip_negation(sent)


def swap_direction(sent: str, unit_names: list[str], active_names: list[str], rng) -> str | None:
    """Balik arah pelaku->penerima (A이/가/은/는 ... B에게) atau ganti penerima B."""
    cands = sorted(set(active_names) | set(unit_names), key=len, reverse=True)
    if not cands:
        return None
    npat = "|".join(map(re.escape, cands))
    m = re.search(rf"(?<![가-힣])({npat})(?:은|는|이|가)\s+[^.!?]*?(?<![가-힣])({npat})에게", sent)
    if not m:
        return None
    a, b = m.group(1), m.group(2)
    if a == b:
        return None
    c_pool = [n for n in unit_names if n not in (a, b)]
    if c_pool and rng.random() < 0.35:
        c = rng.choice(c_pool)
        cand = replace_names_with_particles(sent, {b: c})
    else:
        cand = replace_names_with_particles(sent, {a: b, b: a})
    return cand if cand != sent else None


def make_voc_unknown_neg(sent: str, unit_lines: list[str], active_names: list[str], rng) -> str | None:
    """Hard negative berbasis jebakan vokatif pada baris pembicara Unknown."""
    unk_lines = [ln for ln in unit_lines if ln.startswith("누군가:") or ln.startswith("누군가(")]
    if not unk_lines:
        return None
    unk_blob = "\n".join(unk_lines)
    voc_targets = []
    for nm in active_names:
        short = nm[1:] if len(nm) == 3 and nm[1:] not in _BE.SKIP_GIVEN else nm
        if re.search(rf"(?<![가-힣])(?:{re.escape(nm)}|{re.escape(short)})(?:아|야|,|\s|$|[?!])", unk_blob):
            if nm not in voc_targets:
                voc_targets.append(nm)

    unit_names = extract_names_in_text("\n".join(unit_lines), active_names)
    sent_names = extract_names_in_text(sent, active_names)

    if "누군가" in sent:
        cands = voc_targets if voc_targets else unit_names
        if cands:
            cand = replace_names_with_particles(sent, {"누군가": rng.choice(cands)})
            if cand != sent:
                return cand
    elif voc_targets and sent_names:
        alt = [x for x in voc_targets if x not in sent_names]
        if alt:
            cand = replace_names_with_particles(sent, {sent_names[0]: rng.choice(alt)})
            if cand != sent:
                return cand
        else:
            cand = replace_names_with_particles(sent, {sent_names[0]: "누군가"})
            if cand != sent:
                return cand
    return None


# 6. Inferensi NLI (support RoBERTa & mDeBERTa + kalibrasi suhu)
def tokenize_nli_pairs(tok, prems: list[str], hyps: list[str], max_length: int, model_type: str):
    kw = dict(padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    if "roberta" in (model_type or "").lower():
        kw["return_token_type_ids"] = False
    return tok(prems, hyps, **kw)


@torch.no_grad()
def batch_nli_probs(
    prems: list[str],
    hyps: list[str],
    tok,
    mdl,
    dev: str,
    bs: int = 32,
    max_length: int = 508,
    temperature: float = 1.0,
) -> tuple[list[float], list[float]]:
    """Kembalikan (p_calibrated, p_raw) untuk kelas FACTUAL (index 1)."""
    if not hyps:
        return [], []
    mt = (getattr(mdl.config, "model_type", "") or "").lower()
    t_val = max(1e-3, float(temperature))
    out_cal, out_raw = [], []
    for i in range(0, len(hyps), bs):
        inp = tokenize_nli_pairs(tok, prems[i : i + bs], hyps[i : i + bs], max_length=max_length, model_type=mt).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            logits = mdl(**inp).logits.float()
        raw = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        cal = torch.softmax(logits / t_val, dim=-1)[:, 1].cpu().numpy()
        out_raw.extend(raw.tolist())
        out_cal.extend(cal.tolist())
    return [float(x) for x in out_cal], [float(x) for x in out_raw]


def load_nli_temperature(model_dir: Path) -> float:
    p = Path(model_dir) / "calibration.json"
    if p.exists():
        return float(json.loads(p.read_text(encoding="utf-8")).get("temperature", 1.0))
    return 1.0
