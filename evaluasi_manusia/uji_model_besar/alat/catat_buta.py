"""stdin: id|penilaian|jenis|catatan  (penilaian: B=Benar, S=Sebagian salah, X=Salah, T=Tak bermakna) -> buta/penilaian.csv (append, id unik)"""
import sys, os, csv, pandas as pd
sys.stdin.reconfigure(encoding="utf-8"); sys.stdout.reconfigure(encoding="utf-8")
R = "C:/ManhwaBubbleDataset/byeolisam-dataset/" + os.environ.get("BUTA_DIR", "evaluasi_manusia/uji_model_besar/buta") + "/"
P = R + "penilaian.csv"; M = {"B": "Benar", "S": "Sebagian salah", "X": "Salah", "T": "Tak bermakna"}
L = set(pd.read_csv(R + "lembar.csv", encoding="utf-8-sig").id)
old = pd.read_csv(P, encoding="utf-8-sig") if os.path.exists(P) else pd.DataFrame(columns=["id", "penilaian", "jenis", "catatan"])
new = []
for ln in sys.stdin:
    ln = ln.strip()
    if not ln: continue
    p = ln.split("|"); p += [""] * (4 - len(p))
    assert p[0] in L, p[0]; assert p[1] in M, ln
    new.append(dict(id=p[0], penilaian=M[p[1]], jenis=p[2], catatan=p[3]))
N = pd.DataFrame(new); out = pd.concat([old[~old.id.isin(N.id)], N]).sort_values("id")
out.to_csv(P, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
print("tercatat", len(N), "| total", len(out), "dari", len(L))
