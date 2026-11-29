"""analisis_bc2.py — buka kunci penilaian buta buta_bc2/ (6 chapter set setel) & evaluasi T5-large B+C v2 + Manhwa-NLI."""
import csv
import json
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sentence_transformers import SentenceTransformer
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import cek_atribusi as C
from bersih_dan_entitas import make_premise, split_clauses

BASE = Path("evaluasi_manusia/uji_latih_terbaik_v2")
B = BASE / "buta_bc2"
NLI_BASE_MODEL = "Huffon/klue-roberta-base-nli"
MOD_MNLI = Path("model/manhwa_nli_s0")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SK = {"Benar": 1.0, "Sebagian salah": 0.5, "Salah": 0.0, "Tak bermakna": 0.0}

L = pd.read_csv(B / "lembar.csv", encoding="utf-8-sig")
K = pd.read_csv(B / "kunci.csv", encoding="utf-8-sig")
P = pd.read_csv(B / "penilaian.csv", encoding="utf-8-sig")
assert len(L) == len(K) == len(P) == 240, (len(L), len(K), len(P))
assert set(L.id) == set(K.id) == set(P.id)

D = L.merge(K, on="id").merge(P, on="id")
D["jenis"] = D["jenis"].fillna("")
D["catatan"] = D["catatan"].fillna("")
D["skor"] = D["penilaian"].map(SK)
assert not D["skor"].isna().any(), D[D["skor"].isna()][["id", "penilaian"]]
D["sumber_list"] = D["sumber"].astype(str).str.split(";")
CHS = sorted(D["chapter"].unique())
n_ch = len(CHS)

print(f"Loaded buta_bc2: {len(D)} kalimat unik di {n_ch} chapter ({','.join(CHS)})", flush=True)
print("Distribusi penilaian global (unik):", D["penilaian"].value_counts().to_dict(), flush=True)
print("Distribusi jenis kesalahan global (unik):", D["jenis"].value_counts().to_dict(), flush=True)

# 1. Muat verifier non-LLM: KR-SBERT + cek_atribusi + KLUE-NLI + Manhwa-NLI
try:
    st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device=DEV)
except Exception:
    st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device="cpu")
enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)

df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig")
tk = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
Pn = C.Penyaring(tk["pembicara"].tolist(), enc)

klue_tok = AutoTokenizer.from_pretrained(NLI_BASE_MODEL, local_files_only=True)
klue_mdl = AutoModelForSequenceClassification.from_pretrained(NLI_BASE_MODEL, local_files_only=True).to(DEV).eval()
assert klue_mdl.config.id2label[0].upper().startswith("ENTAIL") and klue_mdl.config.id2label[2].upper().startswith("CONTRA")

mnli_tok = AutoTokenizer.from_pretrained(MOD_MNLI)
mnli_mdl = AutoModelForSequenceClassification.from_pretrained(MOD_MNLI).to(DEV).eval()

ch_lines_map = json.loads((BASE / "ch16_t5L_lines.json").read_text(encoding="utf-8"))
ch_emb_map = {c: enc(ch_lines_map[c]) for c in CHS}


def score_all(kal, c):
    if not kal:
        return [], [], [], []
    lol, al = Pn.saring(list(kal), df[df["chapter"] == c])
    s = set(lol)
    cek_res = [
        (k in s, "tak bisa dicek" if not Pn.klausa(k) else ("terverifikasi" if a == "" else "diberi peringatan"))
        for k, a in zip(kal, al)
    ]

    ch_lines = ch_lines_map[c]
    E_ch = ch_emb_map[c]
    prems3 = [make_premise(k, ch_lines, E_ch, enc, top_k=3) for k in kal]
    prems8 = [make_premise(k, ch_lines, E_ch, enc, top_k=8) for k in kal]

    klue_res = []
    for i in range(0, len(kal), 16):
        inp = klue_tok(
            prems3[i : i + 16],
            list(kal[i : i + 16]),
            padding=True,
            truncation=True,
            max_length=508,
            return_token_type_ids=False,
            return_tensors="pt",
        ).to(DEV)
        with torch.no_grad():
            pr = torch.softmax(klue_mdl(**inp).logits, dim=-1).cpu().numpy()
        for p in pr:
            klue_res.append((float(p[0]), float(p[1]), float(p[2])))

    pf_full = []
    for i in range(0, len(kal), 16):
        inp = mnli_tok(
            prems8[i : i + 16],
            list(kal[i : i + 16]),
            padding=True,
            truncation=True,
            max_length=508,
            return_token_type_ids=False,
            return_tensors="pt",
        ).to(DEV)
        with torch.no_grad():
            pr = torch.softmax(mnli_mdl(**inp).logits, dim=-1).cpu().numpy()
        pf_full.extend(pr[:, 1].tolist())

    all_cl, spans = [], []
    for k in kal:
        cs = split_clauses(k)
        st_i = len(all_cl)
        all_cl.extend(cs)
        spans.append((st_i, len(all_cl)))
    prems_cl = [make_premise(cl, ch_lines, E_ch, enc, top_k=8) for cl in all_cl]
    pf_cl = []
    for i in range(0, len(all_cl), 16):
        inp = mnli_tok(
            prems_cl[i : i + 16],
            all_cl[i : i + 16],
            padding=True,
            truncation=True,
            max_length=508,
            return_token_type_ids=False,
            return_tensors="pt",
        ).to(DEV)
        with torch.no_grad():
            pr = torch.softmax(mnli_mdl(**inp).logits, dim=-1).cpu().numpy()
        pf_cl.extend(pr[:, 1].tolist())
    pf_cl_min = [float(min(pf_cl[a:b])) for a, b in spans]

    return cek_res, klue_res, pf_full, pf_cl_min


SRCS = [
    ("kobart_asli", Path("evaluasi_manusia/uji_bersih_input/keluaran/kobart_asli")),
    ("t5L_lama", Path("evaluasi_manusia/uji_bersih_input/keluaran/t5_large_asli")),
    ("t5_bc_beam", Path("evaluasi_manusia/uji_latih_terbaik/keluaran/t5_bc_beam")),
    ("t5L_bc_beam", BASE / "keluaran/t5L_bc_beam"),
]

rows = []
for src, sdir in SRCS:
    dup_cnt = 0
    for c in CHS:
        kal = [
            ln[2:].strip()
            for ln in (sdir / f"{c}.md").read_text(encoding="utf-8").splitlines()
            if ln.startswith("- ")
        ]
        if len(kal) != len(set(kal)):
            dup_cnt += len(kal) - len(set(kal))
        sub = D[(D["chapter"] == c) & D["sumber_list"].apply(lambda xs: src in xs)].set_index("kalimat")
        assert set(kal) == set(sub.index), (src, c, set(kal) ^ set(sub.index))
        cek_res, klue_res, pf_full, pf_cl_min = score_all(kal, c)
        for no, (k, (lo, ck), (pe, pn, pc), pff, pfcm) in enumerate(
            zip(kal, cek_res, klue_res, pf_full, pf_cl_min), 1
        ):
            r = sub.loc[k]
            if isinstance(r, pd.DataFrame):
                r = r.iloc[0]
            rows.append(
                dict(
                    id=r["id"],
                    sumber=src,
                    chapter=c,
                    no=no,
                    kalimat=k,
                    skor=float(r["skor"]),
                    penilaian=r["penilaian"],
                    jenis=r["jenis"],
                    catatan=r["catatan"],
                    lolos=bool(lo),
                    cek=ck,
                    p_entail=pe,
                    p_neutral=pn,
                    p_contra=pc,
                    p_fact_full=float(pff),
                    p_fact_clause_min=float(pfcm),
                    lolos_klue=bool(lo and (pc < 0.5)),
                    lolos_mnli_80=bool(lo and (pff >= 0.80)),
                    lolos_mnli_96=bool(lo and (pff >= 0.96)),
                    lolos_mnli_97=bool(lo and (pff >= 0.97)),
                )
            )
    if dup_cnt:
        print(f"Catatan: {src} punya {dup_cnt} kalimat duplikat dalam chapter yang sama.", flush=True)

R = pd.DataFrame(rows)
R.to_csv(B / "kalimat_dinilai.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)


def ringkas(x):
    ch_sc = x.groupby("chapter")["skor"].mean()
    return pd.Series(
        {
            "n_kalimat": int(len(x)),
            "kalimat_per_ch": len(x) / n_ch,
            "skor_fakta": x["skor"].mean(),
            "skor_fakta_ch": ch_sc.mean(),
            "benar_pct": (x["penilaian"] == "Benar").mean(),
            "benar_non_salinan_pct": ((x["penilaian"] == "Benar") & (x["jenis"] != "Salinan dialog")).mean(),
            "benar_per_ch": (x["penilaian"] == "Benar").sum() / n_ch,
            "benar_bukan_salinan_per_ch": ((x["penilaian"] == "Benar") & (x["jenis"] != "Salinan dialog")).sum() / n_ch,
            "sebagian_pct": (x["penilaian"] == "Sebagian salah").mean(),
            "salah_pct": x["penilaian"].isin(["Salah", "Tak bermakna"]).mean(),
            "tokoh_tertukar_pct": (x["jenis"] == "Tokoh tertukar").mean(),
            "hubungan_salah_pct": (x["jenis"] == "Hubungan/alasan salah").mean(),
            "kejadian_dikarang_pct": (x["jenis"] == "Kejadian dikarang").mean(),
            "salinan_dialog_pct": (x["jenis"] == "Salinan dialog").mean(),
            "format_rusak_pct": (x["jenis"] == "Format rusak").mean(),
            "mean_p_fact": x["p_fact_full"].mean(),
            "mean_p_contra": x["p_contra"].mean(),
        }
    )


GATES = [
    ("semua", pd.Series(True, index=R.index)),
    ("+ cek", R["lolos"]),
    ("+ cek + klue_nli", R["lolos_klue"]),
    ("+ cek + manhwa_nli (0.80)", R["lolos_mnli_80"]),
    ("+ cek + manhwa_nli (0.96)", R["lolos_mnli_96"]),
    ("+ cek + manhwa_nli (0.97)", R["lolos_mnli_97"]),
]

T_parts = []
for gname, mask in GATES:
    sub_g = R[mask]
    for src, _ in SRCS:
        xs = sub_g[sub_g["sumber"] == src]
        if len(xs):
            row = ringkas(xs).to_dict()
        else:
            row = {k: 0.0 for k in ringkas(R.iloc[:1]).index}
            row["n_kalimat"] = 0
        row["sumber"] = src
        row["saring"] = gname
        T_parts.append(row)

T = pd.DataFrame(T_parts)
col_order = [
    "sumber",
    "saring",
    "n_kalimat",
    "kalimat_per_ch",
    "skor_fakta",
    "skor_fakta_ch",
    "benar_pct",
    "benar_non_salinan_pct",
    "benar_per_ch",
    "benar_bukan_salinan_per_ch",
    "sebagian_pct",
    "salah_pct",
    "tokoh_tertukar_pct",
    "hubungan_salah_pct",
    "kejadian_dikarang_pct",
    "salinan_dialog_pct",
    "format_rusak_pct",
    "mean_p_fact",
    "mean_p_contra",
]
T = T[col_order]
T.round(4).to_csv(B / "hasil_buta_bc2.csv", index=False, encoding="utf-8-sig")

print("\n=== HASIL PENILAIAN BUTA B+C v2 (6 CHAPTER SET SETEL — PENILAI LLM BUKAN MANUSIA) ===")
cols_show = [
    "sumber",
    "saring",
    "n_kalimat",
    "kalimat_per_ch",
    "skor_fakta",
    "skor_fakta_ch",
    "benar_pct",
    "benar_per_ch",
    "benar_bukan_salinan_per_ch",
    "sebagian_pct",
    "salah_pct",
    "tokoh_tertukar_pct",
    "salinan_dialog_pct",
    "mean_p_fact",
]
print(T[cols_show].round(3).to_string(index=False))

print("\n=== TABEL SILANG PENILAIAN & JENIS PER METODE (SEMUA KALIMAT) ===")
print(pd.crosstab(R["sumber"], R["penilaian"], margins=True).to_string())
print()
print(pd.crosstab(R["sumber"], R["jenis"].replace("", "(Kosong/Benar non-salinan)"), margins=True).to_string())

print("\n=== PERBANDINGAN BERPASANGAN PER CHAPTER (n=6) ===")
PAIRS = [
    ("t5L_bc_beam", "t5_bc_beam"),
    ("t5L_bc_beam", "t5L_lama"),
    ("t5L_bc_beam", "kobart_asli"),
    ("t5_bc_beam", "t5L_lama"),
]
for m_new, m_ref in PAIRS:
    print(f"\n-- {m_new} vs {m_ref} --")
    for sar, mk in (
        ("semua", pd.Series(True, index=R.index)),
        ("+ cek", R["lolos"]),
        ("+ cek + klue_nli", R["lolos_klue"]),
        ("+ cek + manhwa_nli (0.80)", R["lolos_mnli_80"]),
        ("+ cek + manhwa_nli (0.96)", R["lolos_mnli_96"]),
    ):
        X = R[mk]
        xa = X[X["sumber"] == m_ref]
        xb = X[X["sumber"] == m_new]
        for nm, fn in (
            ("skor_fakta", lambda x: x["skor"].mean() if len(x) else np.nan),
            ("benar_per_ch", lambda x: float((x["penilaian"] == "Benar").sum())),
            ("benar_non_salinan", lambda x: float(((x["penilaian"] == "Benar") & (x["jenis"] != "Salinan dialog")).sum())),
            ("tokoh_tertukar", lambda x: float((x["jenis"] == "Tokoh tertukar").mean()) if len(x) else np.nan),
        ):
            va = np.array([fn(xa[xa["chapter"] == c]) for c in CHS])
            vb = np.array([fn(xb[xb["chapter"] == c]) for c in CHS])
            d = vb - va
            valid = ~np.isnan(d)
            d_v = d[valid]
            p_w = float(wilcoxon(vb[valid], va[valid]).pvalue) if (len(d_v) > 0 and (d_v != 0).any()) else 1.0
            print(
                f"  [{sar:25s}] {nm:17s}: {np.nanmean(va):.3f} -> {np.nanmean(vb):.3f} "
                f"(selisih {np.nanmean(d):+.3f}, menang {int((d_v>0).sum())}, seri {int((d_v==0).sum())}, kalah {int((d_v<0).sum())}, wilcoxon p={p_w:.3f})"
            )

print("\n=== DIAGNOSTIK MANHWA-NLI vs KLUE-NLI (ROC-AUC & PRECISION-COVERAGE) ===")
for gnm, G in [
    ("t5L_bc_beam (semua)", R[R["sumber"] == "t5L_bc_beam"]),
    ("t5L_bc_beam (+ cek)", R[(R["sumber"] == "t5L_bc_beam") & R["lolos"]]),
    ("t5_bc_beam (+ cek)", R[(R["sumber"] == "t5_bc_beam") & R["lolos"]]),
    ("Semua 4 metode (semua)", R),
    ("Semua 4 metode (+ cek)", R[R["lolos"]]),
]:
    bs = G[G["penilaian"].isin(["Benar", "Salah"])]
    bst = G[G["penilaian"].isin(["Benar", "Salah", "Tak bermakna"])]
    y_bs = (bs["penilaian"] == "Benar").astype(int)
    y_bst = (bst["penilaian"] == "Benar").astype(int)
    y_all = (G["penilaian"] == "Benar").astype(int)
    print(f"\n[{gnm}] (N={len(G)}, Benar={(G['penilaian']=='Benar').sum()}, Sebagian={(G['penilaian']=='Sebagian salah').sum()}, Salah/T={G['penilaian'].isin(['Salah','Tak bermakna']).sum()})")
    for sc_nm, col, flip in [
        ("KLUE-NLI (1-p_contra)", "p_contra", True),
        ("KLUE-NLI (p_entail)", "p_entail", False),
        ("Manhwa-NLI p_fact_full", "p_fact_full", False),
        ("Manhwa-NLI p_fact_cl_min", "p_fact_clause_min", False),
    ]:
        s_bs = (1 - bs[col]) if flip else bs[col]
        s_bst = (1 - bst[col]) if flip else bst[col]
        s_all = (1 - G[col]) if flip else G[col]
        auc_bs = roc_auc_score(y_bs, s_bs) if y_bs.nunique() == 2 else np.nan
        auc_bst = roc_auc_score(y_bst, s_bst) if y_bst.nunique() == 2 else np.nan
        auc_all = roc_auc_score(y_all, s_all) if y_all.nunique() == 2 else np.nan
        print(f"  {sc_nm:25s}: AUC(B vs S)={auc_bs:.3f} | AUC(B vs S+T)={auc_bst:.3f} | AUC(B vs all)={auc_all:.3f}")

for src_curve in ("t5L_bc_beam", "t5_bc_beam"):
    print(f"\n-- Kurva Precision-Coverage pada {src_curve} (+ cek, 6 chapter) --")
    G = R[(R["sumber"] == src_curve) & R["lolos"]]
    for tau in (0.50, 0.70, 0.80, 0.85, 0.90, 0.92, 0.95, 0.96, 0.97, 0.98):
        sub = G[G["p_fact_full"] >= tau]
        if not len(sub):
            print(f"  p_fact_full>={tau:.2f}: n=0")
            continue
        bn = (sub["penilaian"] == "Benar").mean()
        sb = (sub["penilaian"] == "Sebagian salah").mean()
        sl = sub["penilaian"].isin(["Salah", "Tak bermakna"]).mean()
        tt = (sub["jenis"] == "Tokoh tertukar").mean()
        print(
            f"  p_fact_full>={tau:.2f}: n={len(sub):2d} ({len(sub)/n_ch:.2f}/ch) | skor={sub['skor'].mean():.3f} | "
            f"benar={bn:.1%} | sebagian={sb:.1%} | salah+T={sl:.1%} | tertukar={tt:.1%}"
        )
    print(f"-- Kurva pakai p_fact_clause_min pada {src_curve} (+ cek, 6 chapter) --")
    for tau in (0.80, 0.90, 0.95, 0.96, 0.97):
        sub = G[G["p_fact_clause_min"] >= tau]
        if not len(sub):
            print(f"  p_fact_cl_min>={tau:.2f}: n=0")
            continue
        bn = (sub["penilaian"] == "Benar").mean()
        sl = sub["penilaian"].isin(["Salah", "Tak bermakna"]).mean()
        tt = (sub["jenis"] == "Tokoh tertukar").mean()
        print(
            f"  p_fact_cl_min>={tau:.2f}: n={len(sub):2d} ({len(sub)/n_ch:.2f}/ch) | skor={sub['skor'].mean():.3f} | "
            f"benar={bn:.1%} | salah+T={sl:.1%} | tertukar={tt:.1%}"
        )

print("\n=== CONTOH KONKRET BERPASANGAN (ch001, ch004, ch016) ===")
for c in ("ch001", "ch004", "ch016"):
    print(f"\n--- [{c}] ---")
    for src in ("kobart_asli", "t5L_lama", "t5_bc_beam", "t5L_bc_beam"):
        sub = R[(R["sumber"] == src) & (R["chapter"] == c)]
        print(f"  [{src}] ({len(sub)} kal, mean_skor={sub['skor'].mean():.3f}):")
        for _, r in sub.iterrows():
            print(
                f"    #{r['no']:02d} | {r['penilaian']:14s} | {r['jenis'] or '-':21s} | lolos={str(r['lolos']):5s} | "
                f"pf={r['p_fact_full']:.3f} cl={r['p_fact_clause_min']:.3f} pc={r['p_contra']:.2f} | {r['kalimat']} || {r['catatan']}"
            )
