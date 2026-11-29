"""kurva_lora.py — melengkapi uji kurva data dengan seluruh acuan adegan (806 unit, 3 seed). Jalankan dari folder utama repo.
   Sama dengan kurva.py (T5 mode nama, 8 epoch, evaluasi set setel ch001-016 dengan cek atribusi v2), hasil ditambahkan ke hasil.csv."""
import os, sys, json, shutil, subprocess
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer
import cek_atribusi as C
st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device="cuda"); enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig"); tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig"); P = C.Penyaring(tokoh.pembicara.tolist(), enc)
chs = [f"ch{i:03d}" for i in range(1, 17)]
ac = pd.read_csv("acuan/ringkasan_acuan.csv", encoding="utf-8-sig").set_index("nama").ringkasan_ko; Er = enc([ac[c] for c in chs])
UJI = "ch020,ch030,ch040,ch050,ch058,ch063,ch068,ch073,ch076,ch080,ch084,ch087,ch092,ch102,ch112,ch122,ch130,ch135,ch139,ch143,ch150,ch160,ch170,ch185,ch195,ch210".split(",")
def evaluasi_uji(v):
    tot = ok = ver = chk = 0
    for c in UJI:
        S_ = [l[2:] for l in open(f"ringkasan/{v}/{c}.md", encoding="utf-8").read().splitlines() if l.startswith("- ")]
        lol, al = P.saring(S_, df[df.chapter == c]); tot += len(S_); ok += len(lol)
        for x, a in zip(S_, al):
            if P.klausa(x): chk += 1; ver += a == ""
    n = len(UJI); return dict(uji_kalimat_per_ch=tot / n, uji_lolos_per_ch=ok / n, uji_terverifikasi_per_ch=ver / n, uji_lolos_dr_yg_dicek=ver / max(1, chk))
def evaluasi(v):
    kal = []; tot = ok = ver = chk = 0
    for i, c in enumerate(chs):
        S_ = [l[2:] for l in open(f"ringkasan/{v}/{c}.md", encoding="utf-8").read().splitlines() if l.startswith("- ")]
        if not S_: continue
        e = enc([" ".join(S_)])[0]; s = Er @ e; kal.append(s[i] - np.delete(s, i).mean())
        lol, al = P.saring(S_, df[df.chapter == c]); tot += len(S_); ok += len(lol)
        for x, a in zip(S_, al):
            if P.klausa(x): chk += 1; ver += a == ""
    return dict(kalimat_per_ch=tot / 16, lolos_per_ch=ok / 16, terverifikasi_per_ch=ver / 16, lolos_dr_yg_dicek=ver / max(1, chk), sim_kal=float(np.mean(kal)))
rows = []
for r_, seed in [(r_, s_) for r_ in (8, 16) for s_ in (0, 1, 2)]:
    out = f"model/t5_lora{r_}_s{seed}"; nama = f"t5_lora{r_}_s{seed}"
    r = subprocess.run([sys.executable, "latih_t5.py", "latih", "--mode", "nama", "--out", out, "--seed", str(seed), "--epoch", "8", "--lora", str(r_), "--lr", "1e-3"], capture_output=True, text=True, encoding="utf-8")
    if not os.path.exists(out + "/log_latih.json"): print(r.stdout[-2000:], r.stderr[-2000:]); raise SystemExit("latih gagal")
    lg = json.load(open(out + "/log_latih.json", encoding="utf-8"))
    subprocess.run([sys.executable, "latih_t5.py", "ringkas", "--mode", "nama", "--out", out, "--nama", nama, "--ch", "ch001-ch016"], capture_output=True, text=True, encoding="utf-8")
    subprocess.run([sys.executable, "latih_t5.py", "ringkas", "--mode", "nama", "--out", out, "--nama", nama, "--ch", ",".join(UJI)], capture_output=True, text=True, encoding="utf-8")
    row = dict(lora_r=r_, n_unit=lg["n"]["latih"], seed=seed, epoch_terbaik=lg["epoch_terbaik"], loss_val=min(x["loss_val"] for x in lg["log"] if "loss_latih" in x), **evaluasi(nama), **evaluasi_uji(nama)); rows.append(row); print(row, flush=True)
    if seed:
        shutil.rmtree(out, ignore_errors=True); shutil.rmtree(out + '_adaptor', ignore_errors=True)
    pd.DataFrame(rows).round(4).to_csv('evaluasi_manusia/uji_kurva_data/hasil_lora.csv', index=False, encoding='utf-8-sig')
print(pd.DataFrame(rows).round(3).to_string())
