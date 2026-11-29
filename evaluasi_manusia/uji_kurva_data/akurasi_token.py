"""Akurasi token (teacher forcing) + loss + perplexity T5 pada data latih & validasi. Argumen: folder model. Mode nama, tanpa augmentasi."""
import sys, math
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, ".")
import pandas as pd, torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSeq2SeqLM, PreTrainedTokenizerFast
import adegan
M = sys.argv[1]; dev = "cuda"
tok = PreTrainedTokenizerFast(tokenizer_file=f"{M}/tokenizer.json", eos_token="</s>", pad_token="<pad>", unk_token="<unk>")
tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download("EbanLee/kobart-summary-v3", "tokenizer.json"))
df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan")
R = pd.read_csv("acuan/adegan_latih.csv", encoding="utf-8-sig"); VAL = {"ch042", "ch114", "ch163", "ch206"}
mdl = AutoModelForSeq2SeqLM.from_pretrained(M).to(dev).eval()
enc_x = lambda t: [i for i in tok(t)["input_ids"] if i != 1][:999] + [1]
enc_y = lambda t: [i for i in tok(t)["input_ids"] if i != 1][:127] + [1]
S = {"latih": [0, 0, 0.0, 0], "val": [0, 0, 0.0, 0]}  # benar, total token, jumlah loss, unit
for c, g in R.groupby("chapter"):
    U = adegan.unit_chapter(df[df.chapter == c], tok_seg); k = "val" if c in VAL else "latih"
    for r in g.itertuples():
        x = torch.tensor([enc_x(adegan.teks_unit(U[r.unit - 1]))], device=dev); y = torch.tensor([enc_y(r.ringkasan_ko)], device=dev)
        with torch.no_grad(): o = mdl(input_ids=x, attention_mask=torch.ones_like(x), labels=y)
        S[k][0] += (o.logits.argmax(-1) == y).sum().item(); S[k][1] += y.numel(); S[k][2] += o.loss.item() * y.numel(); S[k][3] += 1
for k, (b, n, l, u) in S.items(): print(f"{k}: {u} unit, {n} token, akurasi token {b / n:.3f}, loss {l / n:.3f}, perplexity {math.exp(l / n):.2f}")
