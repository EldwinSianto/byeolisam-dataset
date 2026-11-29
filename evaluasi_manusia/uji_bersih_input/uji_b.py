"""uji_b.py — Uji pembersihan & penggabungan balon berurutan (Opsi B, zero-training) pada set setel ch001-ch016.

Menguji 3 kondisi input pada 3 model kecil yang sudah ada:
  - kobart   : EbanLee/kobart-summary-v3 (tanpa fine-tune)
  - t5_base  : model/t5_806_s0
  - t5_large : model/t5L_teks_806_s0

Kondisi input:
  1. asli          : adegan.teks_unit(u) persis seperti pipeline saat ini
  2. bersih_gabung : buang balon noise non-leksikal + gabung balon berurutan (pembicara & tipe sama, kecuali Unknown)
  3. bersih_ketat  : bersih_gabung + buang balon suara/tawa murni & rapikan tawa/tanda baca berlebih inline

Seluruh evaluasi dijalankan di set setel (ch001-ch016) agar 26 chapter uji tidak tersentuh.
"""
import csv
import gc
import os
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from kiwipiepy import Kiwi
from scipy.stats import wilcoxon
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, BartForConditionalGeneration, PreTrainedTokenizerFast

import adegan
import cek_atribusi as C

OUT = Path("evaluasi_manusia/uji_bersih_input")
KELUARAN = OUT / "keluaran"
OUT.mkdir(parents=True, exist_ok=True)
KELUARAN.mkdir(parents=True, exist_ok=True)

CHS = [f"ch{i:03d}" for i in range(1, 17)]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
KB_MODEL = "EbanLee/kobart-summary-v3"
T5_BASE_DIR = "model/t5_806_s0"
T5_LARGE_DIR = "model/t5L_teks_806_s0"

RE_PURE_NOISE = re.compile(
    r"[\s.,!?~…;:\-'\"·•()\[\]<>♡♥☆★ㅋㅎㅠㅜㅡ_+=/*#@$%^&|\\zZ]+"
)
RE_REAKSI_SUARA = re.compile(
    r"^(?:하+|헤+|히+|호+|후+|푸하+|꺄하+|크하+|으하+|흐+|크흠+|끄응+|으악+|아악+|꺄악+|우왁+|우웨+엑?|우욱+|쿨럭+|하암+|쿠울+|윽+|헉+|어억+|우으+|켁+|컥+|에휴+|휴+|칫+|흥+)$"
)
RE_INLINE_JAMO = re.compile(r"[ㅋㅎㅠㅜ]{2,}")


def is_pure_noise(teks):
    core = RE_PURE_NOISE.sub("", str(teks).strip())
    return len(core) == 0


def bersihkan_teks_ketat(teks):
    s = re.sub(r"\s+", " ", str(teks).replace("\n", " ")).strip()
    if is_pure_noise(s):
        return ""
    core_kata = re.sub(r"[\s.,!?~…;:\-'\"·•()\[\]<>♡♥☆★ㅋㅎㅠㅜㅡ]+", "", s)
    if RE_REAKSI_SUARA.fullmatch(core_kata):
        return ""
    # Hapus deretan jamo tawa/tangis inline hanya jika masih menyisakan huruf Hangul/angka lain
    if re.search(r"[가-힣0-9A-Za-z]", RE_INLINE_JAMO.sub("", s)):
        s = RE_INLINE_JAMO.sub(" ", s)
    s = re.sub(r"\.{2,}", ".", s)
    s = re.sub(r"!{2,}", "!", s)
    s = re.sub(r"\?{2,}", "?", s)
    s = re.sub(r"^\.+\s*(?=[가-힣])", "", s)
    s = re.sub(r"\s+([.,!?])", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    if is_pure_noise(s):
        return ""
    return s


def format_unit(u, mode):
    """Kembalikan (teks_unit, n_balon_awal, n_dibuang, n_gabung)."""
    n_awal = len(u)
    if mode == "asli":
        return adegan.teks_unit(u), n_awal, 0, 0
    rows = []
    n_dibuang = 0
    n_gabung = 0
    for r in u.itertuples():
        raw_t = re.sub(r"\s+", " ", str(r.teks).replace("\n", " ")).strip()
        if mode == "bersih_gabung":
            t = "" if is_pure_noise(raw_t) else raw_t
        elif mode == "bersih_ketat":
            t = bersihkan_teks_ketat(raw_t)
        else:
            raise ValueError(mode)
        if not t:
            n_dibuang += 1
            continue
        nm = adegan.nama_kr(r.pembicara)
        tag = "" if nm == "내레이션" else {"pikiran": "(속마음)", "tulisan": "(글)"}.get(r.tipe, "")
        key = (r.pembicara, r.tipe)
        if rows and rows[-1][0] == key and r.pembicara != "Unknown":
            rows[-1][2] += " " + t
            n_gabung += 1
        else:
            rows.append([key, nm + tag, t])
    if not rows:
        return adegan.teks_unit(u), n_awal, 0, 0
    return "\n".join(f"{lbl}: {isi}" for _, lbl, isi in rows), n_awal, n_dibuang, n_gabung


# 1. Muat data dan pecah unit adegan per chapter (identik antar kondisi)
df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
df["teks"] = df["teks"].astype(str).str.replace("\n", " ")
tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
tok_kb = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(KB_MODEL, "tokenizer.json"))

units_per_ch = {c: adegan.unit_chapter(df[df["chapter"] == c], tok_kb) for c in CHS}
MODES = ["asli", "bersih_gabung", "bersih_ketat"]

stat_rows = []
inputs_cache = {}
for mode in MODES:
    tot_baris = tot_tok = tot_awal = tot_buang = tot_gabung = 0
    inputs_cache[mode] = {}
    for c in CHS:
        u_texts = []
        for u in units_per_ch[c]:
            txt, na, nb, ng = format_unit(u, mode)
            u_texts.append(txt)
            tot_awal += na
            tot_buang += nb
            tot_gabung += ng
            tot_baris += len(txt.splitlines())
            tot_tok += len(tok_kb.tokenize(txt))
        inputs_cache[mode][c] = u_texts
    stat_rows.append(
        dict(
            mode=mode,
            total_balon_awal=tot_awal,
            total_baris=tot_baris,
            baris_per_ch=tot_baris / len(CHS),
            total_token_kobart=tot_tok,
            token_per_ch=tot_tok / len(CHS),
            balon_dibuang=tot_buang,
            balon_digabung=tot_gabung,
        )
    )

st_df = pd.DataFrame(stat_rows)
base_b = st_df.loc[st_df["mode"] == "asli", "total_baris"].iloc[0]
base_t = st_df.loc[st_df["mode"] == "asli", "total_token_kobart"].iloc[0]
st_df["turun_baris_pct"] = (1 - st_df["total_baris"] / base_b) * 100
st_df["turun_token_pct"] = (1 - st_df["total_token_kobart"] / base_t) * 100
st_df.round(2).to_csv(OUT / "statistik_input.csv", index=False, encoding="utf-8-sig")
print("=== STATISTIK INPUT ch001-ch016 ===")
print(st_df.round(2).to_string(index=False))

print("\n=== CONTOH UNIT ch001 UNIT 2 (asli vs bersih_gabung vs bersih_ketat) ===")
for mode in MODES:
    print(f"\n--- {mode} ---")
    print(inputs_cache[mode]["ch001"][1][:900])


# 2. Inferensi 3 model kecil (satu per satu di GPU)
SPLIT = lambda t: [k for k in re.split(r"(?<=[.!?])\s+", t) if k.strip()]


def run_kobart():
    mdl = BartForConditionalGeneration.from_pretrained(KB_MODEL).to(DEV).eval()
    bos, eos, pad = mdl.config.bos_token_id, mdl.config.eos_token_id, mdl.config.pad_token_id
    for mode in MODES:
        d_out = KELUARAN / f"kobart_{mode}"
        d_out.mkdir(parents=True, exist_ok=True)
        for c in CHS:
            pots = inputs_cache[mode][c]
            kal = []
            for i in range(0, len(pots), 4):
                ids = [[bos] + tok_kb(p)["input_ids"][:1020] + [eos] for p in pots[i : i + 4]]
                n = max(map(len, ids))
                x = torch.tensor([s + [pad] * (n - len(s)) for s in ids], device=DEV)
                am = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in ids], device=DEV)
                with torch.no_grad():
                    g = mdl.generate(
                        input_ids=x, attention_mask=am, num_beams=4, max_length=128, no_repeat_ngram_size=3, early_stopping=True
                    )
                for txt in tok_kb.batch_decode(g, skip_special_tokens=True):
                    kal.extend(SPLIT(txt.strip()))
            (d_out / f"{c}.md").write_text(
                f"# {c} — kobart_{mode} ({len(kal)} kalimat dari {len(pots)} unit adegan)\n\n"
                + "\n".join(f"- {k}" for k in kal)
                + "\n",
                encoding="utf-8",
            )
    del mdl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_t5(folder, prefix):
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(Path(folder) / "tokenizer.json"), eos_token="</s>", pad_token="<pad>", unk_token="<unk>"
    )
    mdl = AutoModelForSeq2SeqLM.from_pretrained(folder).to(DEV).eval()
    bs = 2 if "large" in prefix else 4
    for mode in MODES:
        d_out = KELUARAN / f"{prefix}_{mode}"
        d_out.mkdir(parents=True, exist_ok=True)
        for c in CHS:
            pots = inputs_cache[mode][c]
            kal = []
            for i in range(0, len(pots), bs):
                ids = [[j for j in tok(p)["input_ids"] if j != 1][:999] + [1] for p in pots[i : i + bs]]
                n = max(map(len, ids))
                x = torch.tensor([s + [0] * (n - len(s)) for s in ids], device=DEV)
                am = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in ids], device=DEV)
                with torch.no_grad():
                    g = mdl.generate(
                        input_ids=x, attention_mask=am, num_beams=4, max_length=128, no_repeat_ngram_size=3, early_stopping=True
                    )
                for dec in g:
                    r = tok.decode(dec, skip_special_tokens=False).replace("<pad>", "").replace("</s>", "").strip()
                    r = re.sub(r"#Person\d+#", "", r).strip()
                    kal.extend(SPLIT(r))
            (d_out / f"{c}.md").write_text(
                f"# {c} — {prefix}_{mode} ({len(kal)} kalimat dari {len(pots)} unit adegan)\n\n"
                + "\n".join(f"- {k}" for k in kal)
                + "\n",
                encoding="utf-8",
            )
    del mdl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


print("\nMenjalankan inferensi KoBART...", flush=True)
run_kobart()
print("Menjalankan inferensi T5 base...", flush=True)
run_t5(T5_BASE_DIR, "t5_base")
print("Menjalankan inferensi T5-large...", flush=True)
run_t5(T5_LARGE_DIR, "t5_large")


# 3. Evaluasi otomatis (cek atribusi v2, nama asing, proxy salinan, ROUGE & sim_kal terkalibrasi)
kiwi = Kiwi()
KEEP = ("NNG", "NNP", "VV", "VA", "XR", "MAG", "SL")


def morf(t):
    return [tok.form + ("다" if tok.tag in ("VV", "VA") else "") for tok in kiwi.tokenize(t) if tok.tag.startswith(KEEP)]


ACUAN = {r["nama"]: r["ringkasan_ko"] for r in csv.DictReader(open("acuan/ringkasan_acuan.csv", encoding="utf-8-sig"))}
ACUAN_CH = sorted([k for k in ACUAN if re.fullmatch(r"ch\d{3}", k)])

st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device=DEV)
enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
Pn = C.Penyaring(tokoh["pembicara"].tolist(), enc)

NAMA = {}
for s in tokoh[tokoh["jenis"] == "tokoh bernama"]["pembicara"]:
    if re.fullmatch(r"[가-힣]{2,4}", str(s)):
        NAMA[s] = s
        if len(s) == 3:
            NAMA[s[1:]] = s
POLA_NAMA = re.compile("|".join(sorted(NAMA, key=len, reverse=True)))
RE_SALINAN_PREFIX = re.compile(r"^[가-힣 ]{2,6}(?:\(속마음\))?\s?:")

_KA = {}
for nm in ACUAN_CH:
    t = ACUAN[nm]
    ka = [k for k in SPLIT(t) if k.strip()]
    _KA[nm] = (morf(t), enc(ka))


def _f(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def _lcs(x, y):
    d = [0] * (len(y) + 1)
    for a_ in x:
        prev = 0
        for j, b_ in enumerate(y):
            cur = d[j + 1]
            d[j + 1] = prev + 1 if a_ == b_ else max(d[j + 1], d[j])
            prev = cur
    return d[-1]


def skor_acuan(s_morf, Es, nama_ref):
    r_morf, Ea = _KA[nama_ref]
    cs_ = Counter(s_morf)
    cr = Counter(r_morf)
    ov = sum((cs_ & cr).values())
    r1 = _f(ov / max(sum(cs_.values()), 1), ov / max(sum(cr.values()), 1))
    l = _lcs(s_morf, r_morf)
    rl = _f(l / max(len(s_morf), 1), l / max(len(r_morf), 1))
    if len(Es) == 0:
        sa = 0.0
    else:
        S = Es @ Ea.T
        sa = _f(float(S.max(1).mean()), float(S.max(0).mean()))
    return r1, rl, sa


def hitung_kalibrasi(kal, c):
    if not kal:
        return dict(rouge1=0.0, rougeL=0.0, sim_acuan=0.0, rouge1_kal=0.0, rougeL_kal=0.0, sim_kal=0.0)
    s_morf = morf(" ".join(kal))
    Es = enc(kal)
    r1, rl, sa = skor_acuan(s_morf, Es, c)
    lain = [skor_acuan(s_morf, Es, oc) for oc in ACUAN_CH if oc != c]
    r1_l = float(np.mean([x[0] for x in lain]))
    rl_l = float(np.mean([x[1] for x in lain]))
    sa_l = float(np.mean([x[2] for x in lain]))
    return dict(
        rouge1=r1,
        rougeL=rl,
        sim_acuan=sa,
        rouge1_kal=r1 - r1_l,
        rougeL_kal=rl - rl_l,
        sim_kal=sa - sa_l,
    )


def hitung_nama_asing(kal, d_ch):
    sumber = " ".join(d_ch["teks"].astype(str)) + " " + " ".join(d_ch["pembicara"].astype(str))
    nm = [NAMA[x] for t in kal for x in POLA_NAMA.findall(t)]
    return sum(1 for x in nm if x not in sumber and x[1:] not in sumber) / len(nm) if nm else 0.0


def is_salinan_proxy(k, dialog_set):
    if RE_SALINAN_PREFIX.match(k):
        return True
    inti = re.sub(r"^[가-힣]+(?:은|는|이|가)\s+", "", k).rstrip(".?!")
    return len(inti) >= 8 and any(inti in t for t in dialog_set)


per_ch_rows = []
for mdl_name in ("kobart", "t5_base", "t5_large"):
    for mode in MODES:
        tag = f"{mdl_name}_{mode}"
        for c in CHS:
            kal = [
                ln[2:].strip()
                for ln in (KELUARAN / tag / f"{c}.md").read_text(encoding="utf-8").splitlines()
                if ln.startswith("- ")
            ]
            d_ch = df[df["chapter"] == c]
            d_isi = d_ch[d_ch["tipe"].isin(["ucapan", "pikiran", "narasi", "tulisan"]) & ~d_ch["pembicara"].isin(adegan.BUANG_SP)]
            dialog_texts = d_isi["teks"].astype(str).tolist()
            lol, al = Pn.saring(kal, d_ch)
            chk = sum(1 for k in kal if Pn.klausa(k))
            ver = sum(1 for k, a in zip(kal, al) if Pn.klausa(k) and a == "")
            rej_rusak = sum(1 for a in al if a in ("rusak", "kembar"))
            rej_atr = sum(1 for a in al if a.startswith("atribusi"))
            sal_n = sum(1 for k in kal if is_salinan_proxy(k, dialog_texts))

            met_semua = hitung_kalibrasi(kal, c)
            met_cek = hitung_kalibrasi(lol, c)

            for saring_nm, subset, met in (("semua", kal, met_semua), ("+ cek", lol, met_cek)):
                per_ch_rows.append(
                    dict(
                        model=mdl_name,
                        mode=mode,
                        saring=saring_nm,
                        chapter=c,
                        n_kalimat=len(subset),
                        bisa_dicek=chk if saring_nm == "semua" else ver,
                        terverifikasi=ver,
                        lolos_dr_yg_dicek=(ver / chk) if chk else np.nan,
                        ditolak_rusak=rej_rusak,
                        ditolak_atribusi=rej_atr,
                        salinan_proxy_pct=(sum(1 for k in subset if is_salinan_proxy(k, dialog_texts)) / len(subset)) if subset else 0.0,
                        nama_asing=hitung_nama_asing(subset, d_ch),
                        **met,
                    )
                )

P_df = pd.DataFrame(per_ch_rows)
P_df.round(4).to_csv(OUT / "hasil_per_ch.csv", index=False, encoding="utf-8-sig")

summary = (
    P_df.groupby(["model", "mode", "saring"], sort=False)
    .agg(
        kalimat_per_ch=("n_kalimat", "mean"),
        terverifikasi_per_ch=("terverifikasi", "mean"),
        bisa_dicek_per_ch=("bisa_dicek", "mean"),
        lolos_dr_yg_dicek=("lolos_dr_yg_dicek", "mean"),
        ditolak_rusak_ch=("ditolak_rusak", "mean"),
        ditolak_atribusi_ch=("ditolak_atribusi", "mean"),
        salinan_proxy_pct=("salinan_proxy_pct", "mean"),
        nama_asing=("nama_asing", "mean"),
        rouge1=("rouge1", "mean"),
        rougeL=("rougeL", "mean"),
        sim_acuan=("sim_acuan", "mean"),
        rouge1_kal=("rouge1_kal", "mean"),
        rougeL_kal=("rougeL_kal", "mean"),
        sim_kal=("sim_kal", "mean"),
    )
    .reset_index()
)
summary.round(4).to_csv(OUT / "hasil_otomatis.csv", index=False, encoding="utf-8-sig")

print("\n=== HASIL OTOMATIS ch001-ch016 ===")
print(summary.round(3).to_string(index=False))

print("\n=== UJI WILCOXON PER CHAPTER (bersih vs asli, n=16) ===")
for mdl_name in ("kobart", "t5_base", "t5_large"):
    for saring_nm in ("semua", "+ cek"):
        base_ch = P_df[(P_df["model"] == mdl_name) & (P_df["mode"] == "asli") & (P_df["saring"] == saring_nm)].set_index("chapter").loc[CHS]
        for mode in ("bersih_gabung", "bersih_ketat"):
            cur_ch = P_df[(P_df["model"] == mdl_name) & (P_df["mode"] == mode) & (P_df["saring"] == saring_nm)].set_index("chapter").loc[CHS]
            for metric in ("lolos_dr_yg_dicek", "terverifikasi", "rougeL_kal", "sim_kal"):
                if saring_nm == "+ cek" and metric in ("lolos_dr_yg_dicek", "terverifikasi"):
                    continue
                d = (cur_ch[metric] - base_ch[metric]).dropna()
                p = float(wilcoxon(cur_ch.loc[d.index, metric], base_ch.loc[d.index, metric]).pvalue) if (d != 0).any() else 1.0
                print(f"{mdl_name:8s} [{saring_nm:5s}] {mode:13s} - asli | {metric:17s}: {d.mean():+.4f} (menang {int((d>0).sum())}/{len(d)}, p={p:.3f})")
