"""besar.py — uji model peringkas yang lebih besar (pko-t5-large, ~820 juta parameter) vs T5 base (275 juta). Jalankan dari folder utama repo.

  python evaluasi_manusia/uji_model_besar/besar.py nol  --base <id>  --nama <pendek>   # tanpa fine-tune, ch001-016 + 26 uji
  python evaluasi_manusia/uji_model_besar/besar.py latih --base <id> --nama <pendek> --seed 0 [--lr 1e-4]

Fine-tune: data & pembagian sama dengan T5 base 806 unit (781 latih / 25 val, mode nama, 8 epoch maks, epoch terbaik menurut loss val),
tetapi hemat memori untuk GPU 16 GB: Adafactor, micro-batch 1 (akumulasi ke batch 4), autocast bf16, gradient checkpointing, berhenti dini 2 epoch.
Indikator = cek atribusi v2 (BUKAN penilaian fakta); hasil ditambahkan ke evaluasi_manusia/uji_model_besar/hasil.csv."""
import argparse, json, os, shutil, subprocess, sys, time
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, ".")
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("aksi", choices=["nol", "latih"])
ap.add_argument("--base", required=True)
ap.add_argument("--nama", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--simpan", action="store_true", help="jangan hapus model setelah dievaluasi")
a = ap.parse_args()

UJI = "ch020,ch030,ch040,ch050,ch058,ch063,ch068,ch073,ch076,ch080,ch084,ch087,ch092,ch102,ch112,ch122,ch130,ch135,ch139,ch143,ch150,ch160,ch170,ch185,ch195,ch210"
PY = sys.executable


def jalan(arg):
    t0 = time.time()
    r = subprocess.run([PY, "latih_t5.py", *arg], capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit("gagal: " + " ".join(arg[:2]))
    return r, time.time() - t0


if a.aksi == "nol":
    nama = f"{a.nama}_dasar"; out = "model/_tidak_ada"; row = dict(model=a.nama, base=a.base, fine_tune=False, seed=-1)
    for ch in ("ch001-ch016", UJI):
        _, dt = jalan(["ringkas", "--mode", "nama", "--base", a.base, "--out", out, "--nama", nama, "--ch", ch])
else:
    nama = f"{a.nama}_806_s{a.seed}"; out = f"model/{nama}"
    r, dt = jalan(["latih", "--mode", "nama", "--base", a.base, "--out", out, "--seed", str(a.seed), "--epoch", "8", "--lr", str(a.lr),
                   "--optim", "adafactor", "--mb", "1", "--bf16", "--gc", "--sabar", "2"])
    lg = json.load(open(out + "/log_latih.json", encoding="utf-8"))
    for x in lg["log"]: print(x, flush=True)
    row = dict(model=a.nama, base=a.base, fine_tune=True, seed=a.seed, lr=a.lr, n_latih=lg["n"]["latih"], epoch_terbaik=lg["epoch_terbaik"],
               loss_val=min(x["loss_val"] for x in lg["log"] if "loss_latih" in x), menit_latih=round(dt / 60, 1))
    for ch in ("ch001-ch016", UJI):
        jalan(["ringkas", "--mode", "nama", "--out", out, "--nama", nama, "--ch", ch])

# evaluasi: sama dengan kurva806.py
from sentence_transformers import SentenceTransformer
import cek_atribusi as C
st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device="cuda"); enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig"); tokoh = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig"); P = C.Penyaring(tokoh.pembicara.tolist(), enc)
ac = pd.read_csv("acuan/ringkasan_acuan.csv", encoding="utf-8-sig").set_index("nama").ringkasan_ko


def kal(v, c):
    return [l[2:] for l in open(f"ringkasan/{v}/{c}.md", encoding="utf-8").read().splitlines() if l.startswith("- ")]


def nilai(v, chs, pre):
    tot = ok = ver = chk = 0; sk = []; Er = enc([ac[c] for c in chs])
    for i, c in enumerate(chs):
        S_ = kal(v, c)
        if S_:
            s = Er @ enc([" ".join(S_)])[0]; sk.append(s[i] - np.delete(s, i).mean())
        lol, al = P.saring(S_, df[df.chapter == c]); tot += len(S_); ok += len(lol)
        for x, a_ in zip(S_, al):
            if P.klausa(x): chk += 1; ver += a_ == ""
    n = len(chs)
    return {f"{pre}kalimat_per_ch": tot / n, f"{pre}lolos_per_ch": ok / n, f"{pre}terverifikasi_per_ch": ver / n,
            f"{pre}lolos_dr_yg_dicek": ver / max(1, chk), f"{pre}sim_kal": float(np.mean(sk))}


row.update(nilai(nama, [f"ch{i:03d}" for i in range(1, 17)], "")); row.update(nilai(nama, UJI.split(","), "uji_")); row["ringkasan"] = nama
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
H = "evaluasi_manusia/uji_model_besar/hasil.csv"
baru = pd.DataFrame([row])
(pd.concat([pd.read_csv(H, encoding="utf-8-sig"), baru]) if os.path.exists(H) else baru).round(4).to_csv(H, index=False, encoding="utf-8-sig")
if a.aksi == "latih" and a.seed and not a.simpan:
    shutil.rmtree(out, ignore_errors=True)
