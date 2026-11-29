"""hibrid.py — uji pipeline 2 tahap: pemilih balon (pemilih.py, terlatih) -> peringkas abstraktif per adegan. Jalankan dari folder utama repo.

Tahap 1: tiap unit adegan, simpan f x jumlah balon dengan skor pemilih tertinggi (minimal 3), urutan asli dipertahankan.
Tahap 2: KoBART (tanpa fine-tune) atau T5 hasil fine-tune 806 unit (seed 0) meringkas teks yang sudah disaring.
Kondisi: penuh (tanpa saring), pemilih f=0,5 / 0,3, dan KONTROL acak dengan f yang sama (seed 0).
Chapter: 26 chapter uji (tidak ada yang termasuk 77 chapter latih pemilih; dicek di bawah). Indikator = cek atribusi v2 (BUKAN penilaian fakta).
Keluaran: ringkasan/hibrid_{gen}_{kondisi}/chNNN.md dan evaluasi_manusia/uji_hibrid/hasil.csv"""
import re, sys, math
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, BartForConditionalGeneration, PreTrainedTokenizerFast
import adegan, cek_atribusi as C
from pemilih import Pemilih

dev = "cuda"
UJI = "ch020,ch030,ch040,ch050,ch058,ch063,ch068,ch073,ch076,ch080,ch084,ch087,ch092,ch102,ch112,ch122,ch130,ch135,ch139,ch143,ch150,ch160,ch170,ch185,ch195,ch210".split(",")
assert not set(UJI) & set(pd.read_csv("acuan/adegan_penting.csv", encoding="utf-8-sig").chapter), "chapter uji ada di data latih pemilih"
df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan"); df["teks"] = df.teks.astype(str).str.replace("\n", " ")
tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
KB = "EbanLee/kobart-summary-v3"
tok_kb = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(KB, "tokenizer.json"))
st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device=dev); enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
P = C.Penyaring(tokoh.pembicara.tolist(), enc)
PM = Pemilih(d_semua=df)
split = lambda t: [k for k in re.split(r"(?<=[.!?])\s+", t) if k.strip()]

kb = BartForConditionalGeneration.from_pretrained(KB).to(dev).eval()
t5dir = "model/t5_806_s0"; tok_t5 = PreTrainedTokenizerFast(tokenizer_file=f"{t5dir}/tokenizer.json", eos_token="</s>", pad_token="<pad>", unk_token="<unk>")
t5 = AutoModelForSeq2SeqLM.from_pretrained(t5dir).to(dev).eval()


def gen_kobart(teks):
    ids = torch.tensor([[kb.config.bos_token_id] + tok_kb(teks)["input_ids"][:1020] + [kb.config.eos_token_id]], device=dev)
    with torch.no_grad():
        g = kb.generate(input_ids=ids, num_beams=4, max_length=128, no_repeat_ngram_size=3, early_stopping=True)
    return tok_kb.decode(g[0], skip_special_tokens=True).strip()


def gen_t5(teks):
    ids = torch.tensor([[i for i in tok_t5(teks)["input_ids"] if i != 1][:999] + [1]], device=dev)
    with torch.no_grad():
        g = t5.generate(input_ids=ids, attention_mask=torch.ones_like(ids), num_beams=4, max_length=128, no_repeat_ngram_size=3, early_stopping=True)
    r = tok_t5.decode(g[0], skip_special_tokens=False).replace("<pad>", "").replace("</s>", "").strip()
    return re.sub(r"#Person\d+#", "", r).strip()


GEN = {"kobart": gen_kobart, "t5ft806": gen_t5}
KOND = [("penuh", None, None), ("pemilih50", "pemilih", 0.5), ("acak50", "acak", 0.5), ("pemilih30", "pemilih", 0.3), ("acak30", "acak", 0.3)]


def saring(u, p, mode, f, rng):
    k = min(len(u), max(3, math.ceil(f * len(u))))
    idx = np.argsort(-p)[:k] if mode == "pemilih" else rng.choice(len(u), k, replace=False)
    return u.iloc[sorted(idx)]


rng = np.random.default_rng(0)
unit_cache = {}
for c in UJI:  # satu kali: unit + skor pemilih (balon diurutkan sama dengan unit)
    d = df[df.chapter == c]; U = adegan.unit_chapter(d, tok_kb); B = PM.skor(d)
    assert len(B) == sum(len(u) for u in U), c
    ps, o = [], 0
    for u in U: ps.append(B.p.values[o:o + len(u)]); o += len(u)
    unit_cache[c] = (U, ps)
print("unit & skor pemilih siap:", sum(len(v[0]) for v in unit_cache.values()), "unit", flush=True)

rows = []
for g, fn in GEN.items():
    for kn, mode, f in KOND:
        nama = f"hibrid_{g}_{kn}"; D = Path("ringkasan") / nama; D.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(0); tot = ok = ver = chk = nb_in = nb_all = 0
        for c in UJI:
            U, ps = unit_cache[c]; kal = []
            for u, p in zip(U, ps):
                v = u if mode is None else saring(u, p, mode, f, rng)
                nb_in += len(v); nb_all += len(u)
                kal += split(fn(adegan.teks_unit(v)))
            (D / f"{c}.md").write_text(f"# {c} — {nama} ({len(kal)} kalimat dari {len(U)} unit adegan)\n\n" + "\n".join(f"- {k}" for k in kal) + "\n", encoding="utf-8")
            lol, al = P.saring(kal, df[df.chapter == c]); tot += len(kal); ok += len(lol)
            for x, a_ in zip(kal, al):
                if P.klausa(x): chk += 1; ver += a_ == ""
        n = len(UJI)
        r = dict(generator=g, kondisi=kn, balon_dipakai=round(nb_in / nb_all, 3), kalimat_per_ch=tot / n, lolos_per_ch=ok / n, terverifikasi_per_ch=ver / n,
                 bisa_dicek_per_ch=chk / n, lolos_dr_yg_dicek=ver / max(1, chk))
        rows.append(r); print(r, flush=True)
        pd.DataFrame(rows).round(4).to_csv("evaluasi_manusia/uji_hibrid/hasil.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(rows).round(3).to_string())
