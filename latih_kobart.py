"""
latih_kobart.py — fine-tune KoBART (EbanLee/kobart-summary-v3) dari dialog chapter -> ringkasan acuan.

  python latih_kobart.py                      # hasil: model/kobart_ft/ (+ log_latih.json)

Data:
  latih     acuan/ringkasan_latih.csv  (61 chapter; tidak bertetangga dengan chapter uji)
  validasi  acuan/ringkasan_acuan.csv, chapter set setel ch001-ch016 -> memilih epoch (loss validasi terkecil)
  uji       chapter acuan lainnya TIDAK dipakai di sini sama sekali (dinilai di ringkasan.py)
Input = padat.padatkan(): baris "Nama: teks" satu chapter, dipadatkan TextRank sampai <= --max_in token.
Augmentasi: tiap epoch sebagian kecil baris (--aug) dibuang acak sebelum dipadatkan, jadi input tiap epoch sedikit beda.
"""
import argparse, csv, json, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import BartForConditionalGeneration, PreTrainedTokenizerFast

from padat import baris_chapter, padatkan

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="EbanLee/kobart-summary-v3")
ap.add_argument("--out", default="model/kobart_ft")
ap.add_argument("--epoch", type=int, default=12)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--max_in", type=int, default=1000)
ap.add_argument("--max_out", type=int, default=320)
ap.add_argument("--aug", type=float, default=0.1, help="proporsi baris yang dibuang acak per epoch")
ap.add_argument("--setel", default="ch001-ch016")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan")
BARIS = {c: baris_chapter(g) for c, g in df.groupby("chapter")}
latih = [(r["nama"], r["ringkasan_ko"]) for r in csv.DictReader(open("acuan/ringkasan_latih.csv", encoding="utf-8-sig"))]
lo, _, hi = a.setel.partition("-")
val = [(r["nama"], r["ringkasan_ko"]) for r in csv.DictReader(open("acuan/ringkasan_acuan.csv", encoding="utf-8-sig"))
       if r["tingkat"] == "chapter" and lo <= r["nama"] <= hi]
assert not {c for c, _ in latih} & {c for c, _ in val}

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(a.base, "tokenizer.json"))
mdl = BartForConditionalGeneration.from_pretrained(a.base).to(dev)
bos, eos, pad = mdl.config.bos_token_id, mdl.config.eos_token_id, mdl.config.pad_token_id


def contoh(pasangan, aug):
    X, Y = [], []
    for c, ref in pasangan:
        b = BARIS[c]
        buang = set(random.sample(range(len(b)), int(aug * len(b)))) if aug else None
        X.append([bos] + tok(padatkan(b, tok, a.max_in, buang))["input_ids"][:a.max_in] + [eos])
        Y.append(tok(ref)["input_ids"][:a.max_out - 1] + [eos])
    return X, Y


def batch(X, Y):
    n, m = max(map(len, X)), max(map(len, Y))
    x = torch.tensor([s + [pad] * (n - len(s)) for s in X], device=dev)
    am = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in X], device=dev)
    y = torch.tensor([s + [-100] * (m - len(s)) for s in Y], device=dev)
    return x, am, y


def loss_val(Xv, Yv):
    mdl.eval(); tot = 0.0
    with torch.no_grad():
        for i in range(0, len(Xv), a.bs):
            x, am, y = batch(Xv[i:i + a.bs], Yv[i:i + a.bs])
            tot += mdl(input_ids=x, attention_mask=am, labels=y).loss.item() * len(x)
    return tot / len(Xv)


Xv, Yv = contoh(val, 0)
opt = torch.optim.AdamW(mdl.parameters(), lr=a.lr, weight_decay=0.01)
langkah = a.epoch * ((len(latih) + a.bs - 1) // a.bs)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, langkah // 10)) * max(0.0, 1 - s / langkah))
log, terbaik = [{"epoch": 0, "loss_val": round(loss_val(Xv, Yv), 4)}], None
print(log[-1], flush=True)
for ep in range(1, a.epoch + 1):
    t0 = time.time(); mdl.train()
    X, Y = contoh(latih, a.aug)
    urut = list(range(len(X))); random.shuffle(urut); tl = []
    for i in range(0, len(urut), a.bs):
        j = urut[i:i + a.bs]
        x, am, y = batch([X[k] for k in j], [Y[k] for k in j])
        loss = mdl(input_ids=x, attention_mask=am, labels=y).loss
        loss.backward(); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(); tl.append(loss.item())
    lv = loss_val(Xv, Yv)
    log.append({"epoch": ep, "loss_latih": round(float(np.mean(tl)), 4), "loss_val": round(lv, 4), "detik": round(time.time() - t0, 1)})
    print(log[-1], flush=True)
    if terbaik is None or lv < terbaik:
        terbaik = lv
        Path(a.out).mkdir(parents=True, exist_ok=True)
        mdl.save_pretrained(a.out)
        (Path(a.out) / "tokenizer.json").write_bytes(Path(hf_hub_download(a.base, "tokenizer.json")).read_bytes())
        log[-1]["disimpan"] = True
json.dump({"argumen": vars(a), "n_latih": len(latih), "n_val": len(val), "log": log,
           "epoch_terbaik": min((r for r in log if "loss_latih" in r), key=lambda r: r["loss_val"])["epoch"]},
          open(Path(a.out) / "log_latih.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("selesai; epoch terbaik:", json.load(open(Path(a.out) / "log_latih.json", encoding="utf-8"))["epoch_terbaik"])
