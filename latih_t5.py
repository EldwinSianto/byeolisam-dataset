"""
latih_t5.py — fine-tune T5 peringkas dialog Korea (dudcjs2779/dialogue-summarization-T5) pada ringkasan per ADEGAN buatan Claude.

  python latih_t5.py latih  --mode tag  --out model/t5_adegan_tag     # nama pembicara -> #PersonN# (format DialogSum)
  python latih_t5.py latih  --mode nama --out model/t5_adegan_nama    # nama asli di masukan dan keluaran
  python latih_t5.py ringkas --mode tag --out model/t5_adegan_tag --nama t5_unit_ft_tag --ch ch001-ch016
  python latih_t5.py ringkas --mode tag --base dudcjs2779/dialogue-summarization-T5 --nama t5_unit_dasar_tag --ch ch001-ch016

Data latih sama dengan latih_adegan.py (acuan/adegan_latih.csv: 31 chapter, 163 unit; tanpa arc 1, 26 chapter uji, ch173).
Mode tag: model asal dilatih pada DialogSum-Korea yang menyamarkan nama jadi #Person1#..; di sini pembicara tiap unit dipetakan ke
#PersonN# (pikiran/tulisan tokoh yang sama memakai tag yang sama) dan nama pada ringkasan acuan juga diganti tag; setelah
meringkas, tag dikembalikan ke nama. Unit dengan > 9 pembicara: pembicara ke-10 dst. tetap bernama asli.
Keluaran ringkas: ringkasan/<nama>/chNNN.md (format sama dengan metode lain; bisa dihitung `ringkasan.py --dari_berkas`).
"""
import argparse, json, random, re, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSeq2SeqLM, PreTrainedTokenizerFast

import adegan

ap = argparse.ArgumentParser()
ap.add_argument("perintah", choices=["latih", "ringkas"])
ap.add_argument("--mode", choices=["tag", "nama"], default="tag")
ap.add_argument("--base", default="dudcjs2779/dialogue-summarization-T5")
ap.add_argument("--out", default="model/t5_adegan_tag")
ap.add_argument("--nama", default="t5_unit_ft_tag", help="ringkas: nama folder keluaran di ringkasan/")
ap.add_argument("--val", default="ch042,ch114,ch163,ch206")
ap.add_argument("--epoch", type=int, default=12)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--max_in", type=int, default=1000)
ap.add_argument("--max_out", type=int, default=128)
ap.add_argument("--aug", type=float, default=0.1)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--ch", default="ch001-ch016")
ap.add_argument("--lora", type=int, default=0, help="latih: peringkat LoRA r (0 = fine-tune penuh); bobot dasar dibeku, adaptor digabung ke model saat selesai")
ap.add_argument("--optim", choices=["adamw", "adafactor"], default="adamw", help="latih: adafactor = hemat memori (model large)")
ap.add_argument("--mb", type=int, default=0, help="latih: ukuran micro-batch (akumulasi gradien sampai --bs); 0 = sama dengan --bs")
ap.add_argument("--bf16", action="store_true", help="forward/backward dalam autocast bfloat16 (bobot tetap fp32)")
ap.add_argument("--gc", action="store_true", help="latih: gradient checkpointing (hemat memori aktivasi)")
ap.add_argument("--sabar", type=int, default=0, help="latih: berhenti bila loss val tidak membaik selama N epoch; 0 = tidak")
ap.add_argument("--n_latih", type=int, default=0, help="latih: pakai hanya n unit latih (acak, menurut --seed); 0 = semua (kurva data)")
a = ap.parse_args()
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
EOS, PAD = 1, 0
from contextlib import nullcontext
AC = lambda: torch.autocast("cuda", dtype=torch.bfloat16) if a.bf16 else nullcontext()


def muat_tok(folder):
    tj = Path(folder) / "tokenizer.json"
    return PreTrainedTokenizerFast(tokenizer_file=str(tj) if tj.exists() else hf_hub_download(folder, "tokenizer.json"),
                                   eos_token="</s>", pad_token="<pad>", unk_token="<unk>")


tok = muat_tok(a.out if a.perintah == "ringkas" and "dasar" not in a.nama and Path(a.out, "tokenizer.json").exists() else a.base)
# batas unit adegan memakai tokenizer KoBART (panjang token), sama dengan acuan/adegan_latih.csv dan metode kobart_unit
tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download("EbanLee/kobart-summary-v3", "tokenizer.json"))
df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan")
DILARANG = {f"ch{i:03d}" for i in range(1, 17)} | {"ch173"}
BASE = re.compile(r"\((속마음|글)\)$")


def dasar(x):
    return BASE.sub("", x)


def tandai(teks):
    """'Nama: isi' per baris -> (teks bertag, {tag: nama}) ; mode nama: teks apa adanya."""
    if a.mode == "nama":
        return teks, {}
    baris = teks.split("\n")
    sp = list(dict.fromkeys(dasar(b.split(":")[0]) for b in baris))
    peta = {s: f"#Person{k + 1}#" for k, s in enumerate(sp[:9])}
    out = []
    for b in baris:
        nm, _, isi = b.partition(":")
        out.append(f"{peta.get(dasar(nm), dasar(nm))}:{isi}")
    return "\n".join(out), {v: k for k, v in peta.items()}


def acuan_ke_tag(ref, balik):
    for tag, nama in sorted(balik.items(), key=lambda kv: -len(kv[1])):
        ref = ref.replace(nama, tag)
    return ref


def kembalikan(r, balik):
    for tag, nama in balik.items():
        r = r.replace(tag, nama)
    return re.sub(r"#Person\d+#", "", r).strip()


def enc_x(teks):
    return [i for i in tok(teks)["input_ids"] if i != EOS][:a.max_in - 1] + [EOS]


def enc_y(teks):
    return [i for i in tok(teks)["input_ids"] if i != EOS][:a.max_out - 1] + [EOS]


def batch(X, Y=None):
    n = max(map(len, X))
    x = torch.tensor([s + [PAD] * (n - len(s)) for s in X], device=dev)
    am = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in X], device=dev)
    if Y is None:
        return x, am
    m = max(map(len, Y))
    return x, am, torch.tensor([s + [-100] * (m - len(s)) for s in Y], device=dev)


if a.perintah == "latih":
    mdl = AutoModelForSeq2SeqLM.from_pretrained(a.base).to(dev)
    if a.gc:
        mdl.gradient_checkpointing_enable(); mdl.config.use_cache = False
    if a.lora:
        from peft import LoraConfig, get_peft_model
        mdl = get_peft_model(mdl, LoraConfig(task_type="SEQ_2_SEQ_LM", r=a.lora, lora_alpha=2 * a.lora, lora_dropout=0.05, target_modules="all-linear"))
        n_tr = sum(p.numel() for p in mdl.parameters() if p.requires_grad); n_all = sum(p.numel() for p in mdl.parameters())
        print(f"LoRA r={a.lora}: parameter terlatih {n_tr / 1e6:.2f} juta dari {n_all / 1e6:.1f} juta ({n_tr / n_all:.2%})", flush=True)
    R = pd.read_csv("acuan/adegan_latih.csv", encoding="utf-8-sig")
    uji = set(pd.read_csv("ringkasan/metrik.csv", encoding="utf-8-sig").query("set == 'uji'").nama)
    assert not (set(R.chapter) & (DILARANG | uji)), "data latih bocor ke set setel/uji"
    val = set(a.val.split(","))
    data = {"latih": [], "val": []}
    for c, g in R.groupby("chapter"):
        U = adegan.unit_chapter(df[df.chapter == c], tok_seg)
        for r in g.itertuples():
            u = U[r.unit - 1]
            assert (u.bubble_id.iloc[0], u.bubble_id.iloc[-1]) == (r.balon_awal, r.balon_akhir), (c, r.unit)
            data["val" if c in val else "latih"].append((u, r.ringkasan_ko))
    if a.n_latih:
        data["latih"] = random.Random(a.seed).sample(data["latih"], a.n_latih)
    print({k: len(v) for k, v in data.items()}, "mode", a.mode, flush=True)

    def contoh(pas, aug):
        X, Y = [], []
        for u, ref in pas:
            if aug and len(u) > 8:
                u = u.drop(u.index[random.sample(range(len(u)), int(aug * len(u)))])
            x, balik = tandai(adegan.teks_unit(u))
            X.append(enc_x(x)); Y.append(enc_y(acuan_ke_tag(ref, balik) if a.mode == "tag" else ref))
        return X, Y

    def loss_val(Xv, Yv):
        mdl.eval(); tot = 0.0
        with torch.no_grad():
            for i in range(0, len(Xv), MB):
                x, am, y = batch(Xv[i:i + MB], Yv[i:i + MB])
                with AC():
                    tot += mdl(input_ids=x, attention_mask=am, labels=y).loss.item() * len(x)
        return tot / len(Xv)

    MB = a.mb or a.bs
    Xv, Yv = contoh(data["val"], 0)
    par = [p for p in mdl.parameters() if p.requires_grad]
    if a.optim == "adafactor":
        from transformers.optimization import Adafactor
        opt = Adafactor(par, lr=a.lr, scale_parameter=False, relative_step=False, warmup_init=False)
    else:
        opt = torch.optim.AdamW(par, lr=a.lr, weight_decay=0.01)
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
            lb = 0.0
            for m0 in range(0, len(j), MB):  # akumulasi gradien: hasil sama dengan satu batch berukuran len(j)
                jj = j[m0:m0 + MB]
                x, am, y = batch([X[k] for k in jj], [Y[k] for k in jj])
                with AC():
                    loss = mdl(input_ids=x, attention_mask=am, labels=y).loss * len(jj) / len(j)
                loss.backward(); lb += loss.item()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(); tl.append(lb)
        lv = loss_val(Xv, Yv)
        log.append({"epoch": ep, "loss_latih": round(float(np.mean(tl)), 4), "loss_val": round(lv, 4), "detik": round(time.time() - t0, 1)})
        print(log[-1], flush=True)
        if terbaik is None or lv < terbaik:
            terbaik = lv
            Path(a.out).mkdir(parents=True, exist_ok=True)
            mdl.save_pretrained(a.out + ("_adaptor" if a.lora else ""))
            tok.backend_tokenizer.save(str(Path(a.out) / "tokenizer.json"))
            log[-1]["disimpan"] = True
        elif a.sabar and ep - min((r for r in log if "loss_latih" in r), key=lambda r: r["loss_val"])["epoch"] >= a.sabar:
            print(f"berhenti dini: loss val tidak membaik {a.sabar} epoch", flush=True); break
    ep_best = min((r for r in log if "loss_latih" in r), key=lambda r: r["loss_val"])["epoch"]
    json.dump({"argumen": vars(a), "n": {k: len(v) for k, v in data.items()}, "log": log, "epoch_terbaik": ep_best},
              open(Path(a.out) / "log_latih.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if a.lora:  # gabungkan adaptor terbaik ke model dasar -> folder a.out berisi model biasa (dipakai perintah ringkas)
        from peft import PeftModel
        gab = PeftModel.from_pretrained(AutoModelForSeq2SeqLM.from_pretrained(a.base), a.out + "_adaptor").merge_and_unload()
        gab.save_pretrained(a.out)
    print("selesai; epoch terbaik:", ep_best)

else:
    folder = a.out if Path(a.out, "config.json").exists() and a.nama.find("dasar") < 0 else a.base
    mdl = AutoModelForSeq2SeqLM.from_pretrained(folder).to(dev).eval()
    if "," in a.ch:
        chs = [c for c in sorted(df.chapter.unique()) if c in set(a.ch.split(","))]
    else:
        lo, _, hi = a.ch.partition("-")
        chs = [c for c in sorted(df.chapter.unique()) if lo <= c <= (hi or lo)]
    D = Path("ringkasan") / a.nama; D.mkdir(parents=True, exist_ok=True)
    for c in chs:
        U = adegan.unit_chapter(df[df.chapter == c], tok_seg)
        kal = []
        for u in U:
            x, balik = tandai(adegan.teks_unit(u))
            ids, am = batch([enc_x(x)])
            with torch.no_grad(), AC():
                g = mdl.generate(input_ids=ids, attention_mask=am, num_beams=4, max_length=a.max_out, no_repeat_ngram_size=3,
                                 early_stopping=True)
            r = tok.decode(g[0], skip_special_tokens=False).replace("<pad>", "").replace("</s>", "").strip()
            kal += [k for k in re.split(r"(?<=[.!?])\s+", kembalikan(r, balik)) if k.strip()]
        (D / f"{c}.md").write_text(f"# {c} — {a.nama} ({len(kal)} kalimat dari {len(U)} unit adegan)\n\n"
                                   + "\n".join(f"- {k}" for k in kal) + "\n", encoding="utf-8")
    print(a.nama, "selesai:", len(chs), "chapter; model:", folder, flush=True)
