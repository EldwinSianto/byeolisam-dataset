"""Cetak dialog chapter + kalimat lembar buta (tanpa kunci). python lihat_buta.py ch020,ch030"""
import os, sys, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
R = "C:/ManhwaBubbleDataset/byeolisam-dataset/"
df = pd.read_csv(R + "data/dialog.csv", encoding="utf-8-sig").sort_values("urutan")
L = pd.read_csv(R + os.environ.get("BUTA_DIR", "evaluasi_manusia/uji_model_besar/buta") + "/lembar.csv", encoding="utf-8-sig")
for c in sys.argv[1].split(","):
    d = df[(df.chapter == c) & df.tipe.isin(["ucapan", "pikiran", "narasi", "tulisan"])]
    print(f"===== {c} DIALOG")
    for r in d.itertuples():
        t = {"pikiran": "(속)", "tulisan": "(글)", "narasi": "(N)"}.get(r.tipe, "")
        sp = "N" if r.pembicara == "Narration" else r.pembicara
        print(f"p{int(r.panel)} {sp}{t}: {str(r.teks).replace(chr(10), ' ')}")
    print(f"===== {c} KALIMAT")
    for r in L[L.chapter == c].itertuples(): print(f"{r.id}: {r.kalimat}")
