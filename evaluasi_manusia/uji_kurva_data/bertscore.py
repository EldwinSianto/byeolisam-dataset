"""BERTScore (F1, bert-base-multilingual-cased lapisan 9, tanpa rescale) tiap metode vs ringkasan acuan chapter. Dua angka:
 mentah = F1 hipotesis vs acuan chapternya; kalibrasi = mentah - rata-rata F1 hipotesis vs acuan chapter LAIN (seperti sim_kal; menahan kemiripan umum antar chapter)."""
import sys, glob, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, torch
from bert_score import BERTScorer
UJI = "ch020,ch030,ch040,ch050,ch058,ch063,ch068,ch073,ch076,ch080,ch084,ch087,ch092,ch102,ch112,ch122,ch130,ch135,ch139,ch143,ch150,ch160,ch170,ch185,ch195,ch210".split(",")
SETEL = [f"ch{i:03d}" for i in range(1, 17)]
ac = pd.read_csv("acuan/ringkasan_acuan.csv", encoding="utf-8-sig").set_index("nama").ringkasan_ko
sc = BERTScorer(model_type="bert-base-multilingual-cased", num_layers=9, batch_size=32, device="cuda")
def baca(d, c):
    p = f"ringkasan/{d}/{c}.md"
    return " ".join(l[2:] for l in open(p, encoding="utf-8").read().splitlines() if l.startswith("- ")) if os.path.exists(p) else None
rows = []
for himp, chs in (("uji", UJI), ("setel", SETEL)):
    refs = [ac[c] for c in chs]; n = len(chs)
    for d in sorted(x for x in os.listdir("ringkasan") if os.path.isdir(f"ringkasan/{x}") and not x.startswith("arc")):
        H = [baca(d, c) for c in chs]
        if any(h is None or not h.strip() for h in H): continue
        cands = [h for h in H for _ in range(n)]; rr = refs * n
        F = sc.score(cands, rr)[2].numpy().reshape(n, n)  # F[i, j]: hipotesis chapter i vs acuan chapter j
        own = np.diag(F); lain = (F.sum(1) - own) / (n - 1)
        rows.append(dict(set=himp, metode=d, bertscore_f1=own.mean(), bertscore_lain=lain.mean(), bertscore_kal=(own - lain).mean()))
R = pd.DataFrame(rows).round(4); R.to_csv("evaluasi_manusia/uji_kurva_data/bertscore.csv", index=False, encoding="utf-8-sig")
for s in ("uji", "setel"): print(s); print(R[R.set == s].sort_values("bertscore_kal", ascending=False).drop(columns="set").to_string(index=False))
