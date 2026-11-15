"""
latih_adegan.py — percobaan kecil: fine-tune KoBART per ADEGAN (bukan per chapter), lalu meringkas chapter bertingkat.

  python latih_adegan.py latih                       # model/kobart_adegan/ (+ log_latih.json)
  python latih_adegan.py ringkas --ch ch001-ch016    # ringkasan/kobart_adegan_ft/ dan ringkasan/kobart_adegan_dasar/

Data latih : acuan/adegan_latih.csv (31 chapter, 163 unit adegan; ditulis Claude dengan gaya "aman": kalimat pendek,
             satu kejadian, nama lengkap, tanpa menebak alasan, tiap kalimat dengan nomor balon bukti)
Validasi   : unit dari --val (default 4 chapter dari 31 itu) -> memilih epoch (loss validasi terkecil)
Tidak dipakai sama sekali: arc 1 (ch001-ch016, set setel, untuk menilai), 26 chapter uji, ch173.
Unit adegan & format input: adegan.py (sama persis saat melatih dan meringkas).
Meringkas: tiap unit -> 1-2 kalimat; ringkasan chapter = gabungan kalimat semua unit (urut cerita).
  kobart_adegan_ft    = model hasil latih ini
  kobart_adegan_dasar = EbanLee/kobart-summary-v3 tanpa latih, pada unit yang sama (pembanding)
"""
import argparse, json, random, re, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import BartForConditionalGeneration, PreTrainedTokenizerFast

import adegan

ap = argparse.ArgumentParser()
ap.add_argument("perintah", choices=["latih", "ringkas"])
ap.add_argument("--base", default="EbanLee/kobart-summary-v3")
ap.add_argument("--out", default="model/kobart_adegan")
ap.add_argument("--val", default="ch042,ch114,ch163,ch206")
ap.add_argument("--epoch", type=int, default=15)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--max_in", type=int, default=1000)
ap.add_argument("--max_out", type=int, default=128)
ap.add_argument("--aug", type=float, default=0.1, help="proporsi baris yang dibuang acak per epoch")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--ch", default="ch001-ch016", help="ringkas: rentang chapter")
a = ap.parse_args()
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
TOK_BASE = hf_hub_download(a.base, "tokenizer.json")
tok = PreTrainedTokenizerFast(tokenizer_file=TOK_BASE)
df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan")
DILARANG = {f"ch{i:03d}" for i in range(1, 17)} | {"ch173"}


def unit_ch(c):
    return adegan.unit_chapter(df[df.chapter == c], tok)


def enc(teks):
    return [bos] + tok(teks)["input_ids"][:a.max_in] + [eos]


if a.perintah == "latih":
    mdl = BartForConditionalGeneration.from_pretrained(a.base).to(dev)
    bos, eos, pad = mdl.config.bos_token_id, mdl.config.eos_token_id, mdl.config.pad_token_id
    R = pd.read_csv("acuan/adegan_latih.csv", encoding="utf-8-sig")
    uji = set(pd.read_csv("ringkasan/metrik.csv", encoding="utf-8-sig").query("set == 'uji'").nama)
    assert not (set(R.chapter) & (DILARANG | uji)), "data latih bocor ke set setel/uji"
    val = set(a.val.split(","))
    data = {"latih": [], "val": []}
    for c, g in R.groupby("chapter"):
        U = unit_ch(c)
        for r in g.itertuples():
            u = U[r.unit - 1]
            assert (u.bubble_id.iloc[0], u.bubble_id.iloc[-1]) == (r.balon_awal, r.balon_akhir), (c, r.unit)
            data["val" if c in val else "latih"].append((u, r.ringkasan_ko))
    print({k: len(v) for k, v in data.items()}, flush=True)

    def contoh(pasangan, aug):
        X, Y = [], []
        for u, ref in pasangan:
            if aug and len(u) > 8:
                u = u.drop(u.index[random.sample(range(len(u)), int(aug * len(u)))])
            X.append(enc(adegan.teks_unit(u)))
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

    Xv, Yv = contoh(data["val"], 0)
    opt = torch.optim.AdamW(mdl.parameters(), lr=a.lr, weight_decay=0.01)
    langkah = a.epoch * ((len(data["latih"]) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, langkah // 10)) * max(0.0, 1 - s / langkah))
    log, terbaik = [{"epoch": 0, "loss_val": round(loss_val(Xv, Yv), 4)}], None
    print(log[-1], flush=True)
    for ep in range(1, a.epoch + 1):
        t0 = time.time(); mdl.train()
        X, Y = contoh(data["latih"], a.aug)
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
            (Path(a.out) / "tokenizer.json").write_bytes(Path(TOK_BASE).read_bytes())
            log[-1]["disimpan"] = True
    ep_best = min((r for r in log if "loss_latih" in r), key=lambda r: r["loss_val"])["epoch"]
    json.dump({"argumen": vars(a), "n": {k: len(v) for k, v in data.items()}, "log": log, "epoch_terbaik": ep_best},
              open(Path(a.out) / "log_latih.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("selesai; epoch terbaik:", ep_best)

else:  # ringkas
    lo, _, hi = a.ch.partition("-")
    chs = [c for c in sorted(df.chapter.unique()) if lo <= c <= (hi or lo)]
    for nama, folder in (("kobart_adegan_ft", a.out), ("kobart_adegan_dasar", a.base)):
        tj = Path(folder) / "tokenizer.json"
        tk = PreTrainedTokenizerFast(tokenizer_file=str(tj) if tj.exists() else TOK_BASE)
        mdl = BartForConditionalGeneration.from_pretrained(folder).to(dev).eval()
        bos, eos, pad = mdl.config.bos_token_id, mdl.config.eos_token_id, mdl.config.pad_token_id
        D = Path("ringkasan") / nama; D.mkdir(parents=True, exist_ok=True)
        for c in chs:
            U = unit_ch(c)
            ids = [[bos] + tk(adegan.teks_unit(u))["input_ids"][:a.max_in] + [eos] for u in U]
            keluar = []
            for i in range(0, len(ids), 8):
                b = ids[i:i + 8]; n = max(map(len, b))
                x = torch.tensor([s + [pad] * (n - len(s)) for s in b], device=dev)
                m = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in b], device=dev)
                with torch.no_grad():
                    g = mdl.generate(input_ids=x, attention_mask=m, num_beams=4, max_length=a.max_out,
                                     no_repeat_ngram_size=3, early_stopping=True)
                keluar += [t.strip() for t in tk.batch_decode(g, skip_special_tokens=True)]
            kal = [k for t in keluar for k in re.split(r"(?<=[.!?])\s+", t) if k.strip()]
            (D / f"{c}.md").write_text(f"# {c} — {nama} ({len(kal)} kalimat dari {len(U)} unit adegan)\n\n"
                                       + "\n".join(f"- {k}" for k in kal) + "\n", encoding="utf-8")
        print(nama, "selesai:", len(chs), "chapter", flush=True)
