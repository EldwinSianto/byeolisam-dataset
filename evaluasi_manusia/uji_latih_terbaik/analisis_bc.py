"""analisis_bc.py — buka kunci penilaian buta buta_bc/ (6 chapter set setel) dan evaluasi KLUE-NLI."""
import csv
import json
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import cek_atribusi as C

BASE = Path("evaluasi_manusia/uji_latih_terbaik")
B = BASE / "buta_bc"
NLI_MODEL = "Huffon/klue-roberta-base-nli"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SK = {"Benar": 1.0, "Sebagian salah": 0.5, "Salah": 0.0, "Tak bermakna": 0.0}

L = pd.read_csv(B / "lembar.csv", encoding="utf-8-sig")
K = pd.read_csv(B / "kunci.csv", encoding="utf-8-sig")
P = pd.read_csv(B / "penilaian.csv", encoding="utf-8-sig")
assert len(L) == len(K) == len(P) == 209, (len(L), len(K), len(P))
assert set(L.id) == set(K.id) == set(P.id)

D = L.merge(K, on="id").merge(P, on="id")
D["jenis"] = D["jenis"].fillna("")
D["catatan"] = D["catatan"].fillna("")
D["skor"] = D["penilaian"].map(SK)
assert not D["skor"].isna().any(), D[D["skor"].isna()][["id", "penilaian"]]
D["sumber_list"] = D["sumber"].astype(str).str.split(";")
CHS = sorted(D["chapter"].unique())
n_ch = len(CHS)

print(f"Loaded buta_bc: {len(D)} kalimat unik di {n_ch} chapter ({','.join(CHS)})", flush=True)
print("Distribusi penilaian global (unik):", D["penilaian"].value_counts().to_dict(), flush=True)
print("Distribusi jenis kesalahan global (unik):", D["jenis"].value_counts().to_dict(), flush=True)

# 1. Muat verifier non-LLM: KR-SBERT + cek_atribusi + KLUE-NLI
try:
    st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device=DEV)
except Exception:
    st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device="cpu")
enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)

df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig")
tk = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
Pn = C.Penyaring(tk["pembicara"].tolist(), enc)

nli_tok = AutoTokenizer.from_pretrained(NLI_MODEL)
nli_mdl = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).to(DEV).eval()
assert nli_mdl.config.id2label[0].upper().startswith("ENTAIL") and nli_mdl.config.id2label[2].upper().startswith("CONTRA")

units_data = json.loads((BASE / "beams_16ch.json").read_text(encoding="utf-8"))


def lolos_dan_nli(kal, c):
    if not kal:
        return [], []
    lol, al = Pn.saring(list(kal), df[df["chapter"] == c])
    s = set(lol)
    cek_res = [
        (k in s, "tak bisa dicek" if not Pn.klausa(k) else ("terverifikasi" if a == "" else "diberi peringatan"))
        for k, a in zip(kal, al)
    ]

    ch_lines = [ln for lines, _ in units_data[c] for ln in lines]
    E_ch = enc(ch_lines)
    Es = enc(kal)
    prems = []
    for e in Es:
        sim = E_ch @ e
        top_idx = sorted(np.argsort(-sim)[:3].tolist())
        prems.append("\n".join(ch_lines[j] for j in top_idx))

    nli_res = []
    for i in range(0, len(kal), 16):
        inp = nli_tok(
            prems[i : i + 16],
            list(kal[i : i + 16]),
            padding=True,
            truncation=True,
            max_length=508,
            return_token_type_ids=False,
            return_tensors="pt",
        ).to(DEV)
        with torch.no_grad():
            probs = torch.softmax(nli_mdl(**inp).logits, dim=-1).cpu().numpy()
        for p in probs:
            nli_res.append((float(p[0]), float(p[1]), float(p[2])))
    return cek_res, nli_res


SRCS = [
    ("kobart_asli", Path("evaluasi_manusia/uji_bersih_input/keluaran/kobart_asli")),
    ("t5_base_lama", Path("evaluasi_manusia/uji_bersih_input/keluaran/t5_base_asli")),
    ("t5_bc_beam", BASE / "keluaran/t5_bc_beam"),
    ("t5_bc_rerank", BASE / "keluaran/t5_bc_rerank"),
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
        cek_res, nli_res = lolos_dan_nli(kal, c)
        for no, (k, (lo, ck), (pe, pn, pc)) in enumerate(zip(kal, cek_res, nli_res), 1):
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
                    lolos_nli=bool(lo and (pc < 0.5)),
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
            "benar_per_ch": (x["penilaian"] == "Benar").sum() / n_ch,
            "benar_bukan_salinan_per_ch": ((x["penilaian"] == "Benar") & (x["jenis"] != "Salinan dialog")).sum() / n_ch,
            "sebagian_pct": (x["penilaian"] == "Sebagian salah").mean(),
            "salah_pct": x["penilaian"].isin(["Salah", "Tak bermakna"]).mean(),
            "tokoh_tertukar_pct": (x["jenis"] == "Tokoh tertukar").mean(),
            "hubungan_salah_pct": (x["jenis"] == "Hubungan/alasan salah").mean(),
            "salinan_dialog_pct": (x["jenis"] == "Salinan dialog").mean(),
            "format_rusak_pct": (x["jenis"] == "Format rusak").mean(),
            "mean_p_entail": x["p_entail"].mean(),
            "mean_p_contra": x["p_contra"].mean(),
        }
    )


T = pd.concat(
    [
        R.groupby("sumber", sort=False).apply(ringkas).assign(saring="semua"),
        R[R["lolos"]].groupby("sumber", sort=False).apply(ringkas).assign(saring="+ cek"),
        R[R["lolos_nli"]].groupby("sumber", sort=False).apply(ringkas).assign(saring="+ cek + nli"),
    ]
).reset_index()
T.round(4).to_csv(B / "hasil_buta_bc.csv", index=False, encoding="utf-8-sig")

print("\n=== HASIL PENILAIAN BUTA B+C (6 CHAPTER SET SETEL — PENILAI LLM BUKAN MANUSIA) ===")
cols_show = [
    "sumber",
    "saring",
    "n_kalimat",
    "kalimat_per_ch",
    "skor_fakta",
    "skor_fakta_ch",
    "benar_per_ch",
    "benar_bukan_salinan_per_ch",
    "sebagian_pct",
    "salah_pct",
    "tokoh_tertukar_pct",
    "hubungan_salah_pct",
    "salinan_dialog_pct",
]
print(T[cols_show].round(3).to_string(index=False))

print("\n=== TABEL SILANG PENILAIAN & JENIS PER METODE (SEMUA KALIMAT) ===")
print(pd.crosstab(R["sumber"], R["penilaian"], margins=True).to_string())
print()
print(pd.crosstab(R["sumber"], R["jenis"].replace("", "(Kosong/Benar non-salinan)"), margins=True).to_string())

print("\n=== PERBANDINGAN BERPASANGAN PER CHAPTER (n=6) ===")
PAIRS = [
    ("t5_bc_beam", "t5_base_lama"),
    ("t5_bc_rerank", "t5_base_lama"),
    ("t5_bc_rerank", "kobart_asli"),
    ("t5_bc_beam", "kobart_asli"),
]
for m_new, m_ref in PAIRS:
    print(f"\n-- {m_new} vs {m_ref} --")
    for sar, X in (("semua", R), ("+ cek", R[R["lolos"]]), ("+ cek + nli", R[R["lolos_nli"]])):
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
                f"  [{sar:11s}] {nm:17s}: {np.nanmean(va):.3f} -> {np.nanmean(vb):.3f} "
                f"(selisih {np.nanmean(d):+.3f}, menang {int((d_v>0).sum())}, seri {int((d_v==0).sum())}, kalah {int((d_v<0).sum())}, wilcoxon p={p_w:.3f})"
            )

print("\n=== DIAGNOSTIK KLUE-NLI: APAKAH MEMISAHKAN BENAR VS SALAH? ===")
R["klue_bucket"] = np.where(
    R["p_contra"] >= 0.5,
    "Contra>=0.5",
    np.where(R["p_entail"] >= 0.5, "Entail>=0.5", "Neutral/Lain"),
)
R["klue_pass"] = R["p_contra"] < 0.5

for grup_nm, G in [
    ("Semua T5 (base_lama + bc_beam + bc_rerank)", R[R["sumber"] != "kobart_asli"]),
    ("Hanya T5 B+C (bc_beam + bc_rerank)", R[R["sumber"].isin(["t5_bc_beam", "t5_bc_rerank"])]),
    ("KoBART asli", R[R["sumber"] == "kobart_asli"]),
    ("Semua T5 (+ cek saja)", R[(R["sumber"] != "kobart_asli") & R["lolos"]]),
    ("KoBART asli (+ cek saja)", R[(R["sumber"] == "kobart_asli") & R["lolos"]]),
]:
    print(f"\n[{grup_nm}] (N={len(G)})")
    print("  1) Mean skor NLI per label penilaian:")
    print(
        G.groupby("penilaian")[["p_entail", "p_neutral", "p_contra", "skor"]]
        .agg(["count", "mean"])
        .round(3)
        .to_string()
    )
    print("  2) Cutoff p_contra < 0.5 vs >= 0.5:")
    print(
        G.groupby("klue_pass")
        .agg(
            n=("skor", "size"),
            skor_fakta=("skor", "mean"),
            benar_pct=("penilaian", lambda s: (s == "Benar").mean()),
            sebagian_pct=("penilaian", lambda s: (s == "Sebagian salah").mean()),
            salah_pct=("penilaian", lambda s: s.isin(["Salah", "Tak bermakna"]).mean()),
        )
        .round(3)
        .to_string()
    )
    print("  3) 3-bucket (Entail>=0.5 / Neutral / Contra>=0.5):")
    print(
        G.groupby("klue_bucket")
        .agg(
            n=("skor", "size"),
            skor_fakta=("skor", "mean"),
            benar_pct=("penilaian", lambda s: (s == "Benar").mean()),
            salah_pct=("penilaian", lambda s: s.isin(["Salah", "Tak bermakna"]).mean()),
        )
        .round(3)
        .to_string()
    )

# 2. Analisis seberapa sering t5_bc_rerank memilih beam berbeda dari beam 0
all_16_chs = sorted(units_data.keys())
n_units_16 = 0
n_diff_16 = 0
n_units_6 = 0
n_diff_6 = 0
unit_diffs_6 = []

for c in all_16_chs:
    for u_idx, (lines, beams) in enumerate(units_data[c], 1):
        # Ambil hasil terpilih rerank di keluaran tidak cukup karena digabung per chapter; hitung ulang beam index dgn skor yg sama atau cocokan per unit
        n_units_16 += 1
        if c in CHS:
            n_units_6 += 1

# Cocokkan urutan kalimat keluaran t5_bc_rerank per unit secara eksak memakai DP/rekursi bermemoisasi
def match_beams(units_c, kal_rr):
    dead = set()

    def dfs(u_i, pos):
        if u_i == len(units_c):
            return [] if pos == len(kal_rr) else None
        if (u_i, pos) in dead:
            return None
        _, beams = units_c[u_i]
        for b_i, sents in enumerate(beams):
            nxt = pos + len(sents)
            if nxt <= len(kal_rr) and sents == kal_rr[pos:nxt]:
                tail = dfs(u_i + 1, nxt)
                if tail is not None:
                    return [b_i] + tail
        dead.add((u_i, pos))
        return None

    return dfs(0, 0)


rerank_choice_counts = {0: 0, 1: 0, 2: 0, 3: 0}
rerank_choice_counts_6 = {0: 0, 1: 0, 2: 0, 3: 0}
for c in all_16_chs:
    kal_rr = [
        ln[2:].strip()
        for ln in (BASE / "keluaran/t5_bc_rerank" / f"{c}.md").read_text(encoding="utf-8").splitlines()
        if ln.startswith("- ")
    ]
    chosen = match_beams(units_data[c], kal_rr)
    assert chosen is not None, (c, len(kal_rr))
    for u_idx, ((lines, beams), chosen_idx) in enumerate(zip(units_data[c], chosen), 1):
        rerank_choice_counts[chosen_idx] = rerank_choice_counts.get(chosen_idx, 0) + 1
        if chosen_idx != 0:
            n_diff_16 += 1
        if c in CHS:
            rerank_choice_counts_6[chosen_idx] = rerank_choice_counts_6.get(chosen_idx, 0) + 1
            if chosen_idx != 0:
                n_diff_6 += 1
                sub_b0 = R[(R["sumber"] == "t5_bc_beam") & (R["chapter"] == c)]
                sub_rr = R[(R["sumber"] == "t5_bc_rerank") & (R["chapter"] == c)]
                b0_rows = sub_b0[sub_b0["kalimat"].isin(beams[0])]
                rr_rows = sub_rr[sub_rr["kalimat"].isin(beams[chosen_idx])]
                unit_diffs_6.append(
                    (
                        c,
                        u_idx,
                        chosen_idx,
                        beams[0],
                        float(b0_rows["skor"].mean()) if len(b0_rows) else np.nan,
                        beams[chosen_idx],
                        float(rr_rows["skor"].mean()) if len(rr_rows) else np.nan,
                        lines,
                    )
                )

print(
    f"\n=== EFEK RERANKER BEAM (16 ch vs 6 ch buta) ===",
)
print(f"16 ch ({n_units_16} unit): beam!=0 sebanyak {n_diff_16}/{n_units_16} ({n_diff_16/n_units_16:.1%}), distribusi beam: {rerank_choice_counts}")
print(f" 6 ch ({n_units_6} unit): beam!=0 sebanyak {n_diff_6}/{n_units_6} ({n_diff_6/n_units_6:.1%}), distribusi beam: {rerank_choice_counts_6}")
if unit_diffs_6:
    sc_b0 = [x[4] for x in unit_diffs_6 if not np.isnan(x[4]) and not np.isnan(x[6])]
    sc_rr = [x[6] for x in unit_diffs_6 if not np.isnan(x[4]) and not np.isnan(x[6])]
    wins = sum(1 for a, b in zip(sc_b0, sc_rr) if b > a)
    losses = sum(1 for a, b in zip(sc_b0, sc_rr) if b < a)
    ties = sum(1 for a, b in zip(sc_b0, sc_rr) if b == a)
    print(
        f"Pada {len(sc_b0)} unit 6-ch di mana rerank memilih beam!=0: mean skor beam0={np.mean(sc_b0):.3f} vs rerank={np.mean(sc_rr):.3f} "
        f"(rerank menang {wins}, seri {ties}, kalah {losses})"
    )

print("\n=== CONTOH KONKRET BERPASANGAN (ch001, ch004, ch016) ===")
for c in ("ch001", "ch004", "ch016"):
    print(f"\n--- [{c}] ---")
    for src in ("t5_base_lama", "t5_bc_beam", "t5_bc_rerank", "kobart_asli"):
        sub = R[(R["sumber"] == src) & (R["chapter"] == c)]
        print(f"  [{src}] ({len(sub)} kal, mean_skor={sub['skor'].mean():.3f}):")
        for _, r in sub.iterrows():
            print(
                f"    #{r['no']:02d} | {r['penilaian']:14s} | {r['jenis'] or '-':21s} | lolos={str(r['lolos']):5s} | "
                f"pc={r['p_contra']:.2f} pe={r['p_entail']:.2f} | {r['kalimat']} || {r['catatan']}"
            )

if unit_diffs_6:
    print("\n=== CONTOH UNIT DI MANA RERANK MEMILIH BEAM != 0 (6 ch) ===")
    for c, u_idx, bi, b0, sb0, brr, srr, lines in unit_diffs_6[:8]:
        print(f"[{c} unit {u_idx}] rerank pilih beam {bi} (skor beam0={sb0:.2f} -> rerank={srr:.2f})")
        print("  dialog (ringkas):", " / ".join(lines[:4]))
        print("  beam0 :", " ".join(b0))
        print("  rerank:", " ".join(brr))
