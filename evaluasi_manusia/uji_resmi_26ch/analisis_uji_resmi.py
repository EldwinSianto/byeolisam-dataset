import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

BASE = Path("evaluasi_manusia/uji_resmi_26ch")
BUTA = BASE / "buta_resmi"
BUTA2_PATH = Path("evaluasi_manusia/uji_model_besar/buta2/kalimat_dinilai.csv")

SKOR_MAP = {
    "Benar": 1.0,
    "Sebagian salah": 0.5,
    "Salah": 0.0,
    "Tak bermakna": 0.0,
}

# 1. Muat & validasi integritas buta_resmi
lembar = pd.read_csv(BUTA / "lembar.csv", dtype=str).fillna("")
kunci = pd.read_csv(BUTA / "kunci.csv", dtype=str).fillna("")
penilaian = pd.read_csv(BUTA / "penilaian.csv", dtype=str).fillna("")

assert len(lembar) == len(kunci) == len(penilaian) == 394, (
    f"Jumlah baris tidak 394: {len(lembar)}, {len(kunci)}, {len(penilaian)}"
)
assert set(lembar["id"]) == set(kunci["id"]) == set(penilaian["id"]), "ID tidak cocok!"
assert penilaian["penilaian"].isin(["Benar", "Sebagian salah", "Salah"]).all(), "Nilai penilaian tidak valid!"

df_blind = (
    lembar.merge(kunci, on=["id", "chapter"], validate="one_to_one")
    .merge(penilaian, on="id", validate="one_to_one")
)
df_blind["is_anchor"] = df_blind["is_anchor"].astype(int)
df_blind["skor"] = df_blind["penilaian"].map(SKOR_MAP)
assert df_blind["skor"].notna().all()

UJI_CH = sorted(df_blind["chapter"].unique().tolist())
assert len(UJI_CH) == 26, f"Jumlah chapter bukan 26: {len(UJI_CH)}"

meta = json.loads((BASE / "meta_26ch_final.json").read_text(encoding="utf-8"))
VARIANTS = ["t5_bc_final_beam0", "t5_bc_final_salvage", "t5_ens_final_rerank"]

# Indeks metadata unik per (chapter, kalimat)
gen_meta_map: dict[tuple[str, str], dict] = {}
for vname in VARIANTS:
    for c in UJI_CH:
        for item in meta["variants"][vname][c]:
            k = (c, item["kalimat"])
            if k not in gen_meta_map:
                gen_meta_map[k] = item
            else:
                # Pastikan metadata identik lintas varian
                assert abs(gen_meta_map[k]["v2e_comb"] - item["v2e_comb"]) < 1e-6

anc_meta_map: dict[tuple[str, str], dict] = {}
for c in UJI_CH:
    for s, item in meta["anchors"][c].items():
        anc_meta_map[(c, s)] = item

# Gabungkan skor penilaian ke lookup
score_lookup = df_blind.set_index(["chapter", "kalimat"])[
    ["id", "penilaian", "jenis", "catatan", "skor", "sumber", "is_anchor"]
].to_dict("index")

# 2. Simpan buta_resmi/kalimat_dinilai_26ch.csv
b2 = pd.read_csv(BUTA2_PATH, dtype=str).fillna("")
b2["skor_b2"] = b2["penilaian"].map(SKOR_MAP)
b2_lookup = {}
for _, r in b2.iterrows():
    b2_lookup[(r["chapter"], r["kalimat"])] = r.to_dict()

full_rows = []
for _, r in df_blind.iterrows():
    key = (r["chapter"], r["kalimat"])
    srcs = set(r["sumber"].split(";"))
    m = gen_meta_map.get(key) or anc_meta_map.get(key)
    assert m is not None, f"Metadata hilang untuk {key}"
    b2r = b2_lookup.get(key)
    full_rows.append(
        {
            "id": r["id"],
            "chapter": r["chapter"],
            "is_anchor": r["is_anchor"],
            "sumber": r["sumber"],
            "in_beam0": int("t5_bc_final_beam0" in srcs),
            "in_salvage": int("t5_bc_final_salvage" in srcs),
            "in_rerank": int("t5_ens_final_rerank" in srcs),
            "kalimat": r["kalimat"],
            "penilaian": r["penilaian"],
            "skor": r["skor"],
            "jenis": r["jenis"],
            "catatan": r["catatan"],
            "lolos_final": bool(m["lolos_final"]),
            "alasan_saring": m["alasan"],
            "verif_atribusi": bool(m["verif"]),
            "klue_pe": m["klue_pe"],
            "klue_pc": m["klue_pc"],
            "v1_ch": m["v1_ch"],
            "v1_cl": m["v1_cl"],
            "v1_unit": m.get("v1_unit", np.nan),
            "v1_comb": m["v1_comb"],
            "v2r_ch": m["v2r_ch"],
            "v2r_cl": m["v2r_cl"],
            "v2r_unit": m.get("v2r_unit", np.nan),
            "v2r_comb": m["v2r_comb"],
            "v2e_ch": m["v2e_ch"],
            "v2e_cl": m["v2e_cl"],
            "v2e_unit": m.get("v2e_unit", np.nan),
            "v2e_comb": m["v2e_comb"],
            "buta2_sumber": b2r["sumber"] if b2r else "",
            "buta2_penilaian": b2r["penilaian"] if b2r else "",
            "buta2_skor": b2r["skor_b2"] if b2r else np.nan,
            "buta2_jenis": b2r["jenis"] if b2r else "",
        }
    )

df_full = pd.DataFrame(full_rows)
df_full.to_csv(BUTA / "kalimat_dinilai_26ch.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

# 3. Audit 52 jangkar kalibrasi vs buta2
anc_df = df_full[df_full["is_anchor"] == 1].copy()
assert len(anc_df) == 52, f"Jangkar bukan 52: {len(anc_df)}"
assert anc_df["buta2_penilaian"].ne("").all(), "Ada jangkar yang gagal cocok dengan buta2!"

audit_rows = []
for grp_name, sub in [
    ("semua_52", anc_df),
    ("anchor_kobart_26", anc_df[anc_df["sumber"].str.contains("anchor_kobart")]),
    ("anchor_t5_26", anc_df[anc_df["sumber"].str.contains("anchor_t5")]),
]:
    y_b2 = sub["buta2_penilaian"].values
    y_re = sub["penilaian"].values
    s_b2 = sub["buta2_skor"].astype(float).values
    s_re = sub["skor"].astype(float).values
    kap_unw = float(cohen_kappa_score(y_b2, y_re))
    kap_lin = float(cohen_kappa_score(y_b2, y_re, labels=["Salah", "Sebagian salah", "Benar"], weights="linear"))
    kap_quad = float(cohen_kappa_score(y_b2, y_re, labels=["Salah", "Sebagian salah", "Benar"], weights="quadratic"))
    audit_rows.append(
        {
            "kelompok": grp_name,
            "n": len(sub),
            "skor_buta2": float(s_b2.mean()),
            "skor_buta_resmi": float(s_re.mean()),
            "delta_skor": float(s_re.mean() - s_b2.mean()),
            "abs_delta_skor": float(abs(s_re.mean() - s_b2.mean())),
            "persen_sama_persis": float((y_b2 == y_re).mean()),
            "persen_selisih_maks_05": float((np.abs(s_b2 - s_re) <= 0.5).mean()),
            "kappa_unweighted": kap_unw,
            "kappa_linear": kap_lin,
            "kappa_quadratic": kap_quad,
            "lolos_ambang_pra_daftar": bool(abs(s_re.mean() - s_b2.mean()) <= 0.12 and kap_unw >= 0.50),
        }
    )

df_audit = pd.DataFrame(audit_rows)
df_audit.round(4).to_csv(BASE / "audit_jangkar_buta2.csv", index=False, encoding="utf-8-sig")

print("=== AUDIT KALIBRASI 52 JANGKAR (buta2 vs buta_resmi) ===")
print(df_audit.round(4).to_string(index=False))
print("\nMatriks konfusi 52 jangkar (baris=buta2, kolom=buta_resmi):")
print(pd.crosstab(anc_df["buta2_penilaian"], anc_df["penilaian"], margins=True))
diff_anc = anc_df[anc_df["skor"] != anc_df["buta2_skor"]]
print(f"\nJangkar dengan perbedaan skor: {len(diff_anc)}/52")
for _, dr in diff_anc.iterrows():
    print(f"  [{dr['id']}|{dr['sumber']}] b2={dr['buta2_penilaian']} ({dr['buta2_jenis']}) -> resmi={dr['penilaian']} ({dr['jenis']}) | {dr['kalimat']}")

# 4. Evaluasi semua varian & penyaring pre-registered pada 26 chapter
def apply_gate(items: list[dict], tau: float | None, min_keep: int = 0, col: str = "v1_ch", fb_col: str | None = None) -> list[dict]:
    valid = [x for x in items if x["lolos_final"]]
    kept = valid if tau is None else [x for x in valid if x[col] >= tau]
    if len(kept) < min_keep and len(valid) > len(kept):
        sc_col = fb_col or col
        top_set = {x["kalimat"] for x in sorted(valid, key=lambda z: z[sc_col], reverse=True)[:min_keep]}
        kept = [x for x in valid if (x in kept) or (x["kalimat"] in top_set)]
    return kept


GATE_SPECS = [
    ("semua", None, 0, "v1_ch", None),
    ("+ saring_final", "saring", 0, "v1_ch", None),
    ("+ v1(0.96)", 0.96, 0, "v1_ch", None),
    ("+ v1(0.96)+fb2", 0.96, 2, "v1_ch", "v1_comb"),
    ("+ v1(0.97)", 0.97, 0, "v1_ch", None),
    ("+ v1(0.97)+fb2", 0.97, 2, "v1_ch", "v1_comb"),
    ("+ v2_rob(0.80)", 0.80, 0, "v2r_comb", None),
    ("+ v2_rob(0.80)+fb2", 0.80, 2, "v2r_comb", None),
    ("+ v2_ens(0.80)", 0.80, 0, "v2e_comb", None),
    ("+ v2_ens(0.80)+fb2", 0.80, 2, "v2e_comb", None),
    ("+ v2_ens(0.83)", 0.83, 0, "v2e_comb", None),
    ("+ v2_ens(0.83)+fb2", 0.83, 2, "v2e_comb", None),
]


def get_variant_gate_df(vname: str, gname: str) -> pd.DataFrame:
    spec = [g for g in GATE_SPECS if g[0] == gname][0]
    _, tau, mk, col, fb_col = spec
    rows = []
    for c in UJI_CH:
        items = meta["variants"][vname][c]
        if tau is None and gname == "semua":
            sub = items
        elif tau == "saring":
            sub = apply_gate(items, None, 0)
        else:
            sub = apply_gate(items, float(tau), mk, col, fb_col)
        for x in sub:
            sc = score_lookup[(c, x["kalimat"])]
            rows.append(
                {
                    "chapter": c,
                    "kalimat": x["kalimat"],
                    "penilaian": sc["penilaian"],
                    "skor": sc["skor"],
                    "jenis": sc["jenis"],
                }
            )
    return pd.DataFrame(rows)


def summarize_config(df_cfg: pd.DataFrame, sumber_label: str, metode: str, saring: str) -> dict:
    n = len(df_cfg)
    ch_counts = df_cfg.groupby("chapter").size().reindex(UJI_CH, fill_value=0)
    zero_ch = int((ch_counts == 0).sum())
    if n == 0:
        return dict(kel_studi=sumber_label, metode=metode, saring=saring, n=0, kal_per_ch=0.0, zero_ch=26)
    ch_scores = df_cfg.groupby("chapter")["skor"].mean()
    return {
        "kel_studi": sumber_label,
        "metode": metode,
        "saring": saring,
        "n": n,
        "kal_per_ch": float(n / 26.0),
        "min_kal_ch": int(ch_counts.min()),
        "zero_ch": zero_ch,
        "skor_fakta": float(df_cfg["skor"].mean()),
        "skor_fakta_ch": float(ch_scores.mean()),
        "skor_fakta_ch26_zero0": float(df_cfg.groupby("chapter")["skor"].mean().reindex(UJI_CH, fill_value=0.0).mean()),
        "benar_per_ch": float((df_cfg["penilaian"] == "Benar").sum() / 26.0),
        "sebagian_per_ch": float((df_cfg["penilaian"] == "Sebagian salah").sum() / 26.0),
        "benar_pct": float((df_cfg["penilaian"] == "Benar").mean()),
        "sebagian_pct": float((df_cfg["penilaian"] == "Sebagian salah").mean()),
        "salah_pct": float(df_cfg["penilaian"].isin(["Salah", "Tak bermakna"]).mean()),
        "tokoh_tertukar_pct": float((df_cfg["jenis"] == "Tokoh tertukar").mean()),
        "nama_tidak_dikenal_pct": float((df_cfg["jenis"] == "Nama tidak dikenal").mean()),
        "kejadian_dikarang_pct": float((df_cfg["jenis"] == "Kejadian dikarang").mean()),
        "hubungan_salah_pct": float((df_cfg["jenis"] == "Hubungan/alasan salah").mean()),
        "format_rusak_pct": float((df_cfg["jenis"] == "Format rusak").mean()),
        "salinan_dialog_pct": float((df_cfg["jenis"] == "Salinan dialog").mean()),
    }


auto_df = pd.read_csv(BASE / "hasil_otomatis_26ch.csv")
auto_lookup = auto_df.set_index(["metode", "saring"])[["rouge1_kal", "rougeL_kal", "sim_kal"]].to_dict("index")

main_rows = []
cfg_cache: dict[tuple[str, str], pd.DataFrame] = {}

for vname in VARIANTS:
    for gname, *_ in GATE_SPECS:
        sub_df = get_variant_gate_df(vname, gname)
        cfg_cache[(vname, gname)] = sub_df
        row = summarize_config(sub_df, "uji_resmi_26ch", vname, gname)
        ak = auto_lookup.get((vname, gname), {})
        row["rouge1_kal"] = ak.get("rouge1_kal", np.nan)
        row["rougeL_kal"] = ak.get("rougeL_kal", np.nan)
        row["sim_kal"] = ak.get("sim_kal", np.nan)
        main_rows.append(row)

# Tambahkan baseline buta2 (pada 26 chapter yang persis sama)
b2["skor"] = b2["penilaian"].map(SKOR_MAP)
b2["lolos_bool"] = b2["lolos"].astype(str).str.lower() == "true"
for m_b2 in ["KoBART per adegan", "T5-large", "T5 base"]:
    for s_lbl, mask in [("semua", b2["metode"] == m_b2), ("+ cek", (b2["metode"] == m_b2) & b2["lolos_bool"])]:
        sub_b2 = b2[mask][["chapter", "kalimat", "penilaian", "skor", "jenis"]].copy()
        cfg_cache[(f"buta2::{m_b2}", s_lbl)] = sub_b2
        row = summarize_config(sub_b2, "buta2_baseline", f"buta2::{m_b2}", s_lbl)
        row["rouge1_kal"] = np.nan
        row["rougeL_kal"] = np.nan
        row["sim_kal"] = np.nan
        main_rows.append(row)

df_main = pd.DataFrame(main_rows)
df_main.round(4).to_csv(BASE / "hasil_uji_resmi_26ch.csv", index=False, encoding="utf-8-sig")

print("\n=== TABEL UTAMA 26 CHAPTER (buta_resmi vs buta2 baseline) ===")
cols_show = [
    "metode", "saring", "n", "kal_per_ch", "zero_ch", "skor_fakta", "skor_fakta_ch",
    "benar_per_ch", "benar_pct", "sebagian_pct", "salah_pct", "tokoh_tertukar_pct", "rouge1_kal", "sim_kal",
]
print(df_main[cols_show].round(4).to_string(index=False))

# 5. Uji statistik berpasangan per chapter (Wilcoxon + Bootstrap 5000 CI + Holm-Bonferroni)
def per_ch_vec(sub: pd.DataFrame, fn) -> np.ndarray:
    return np.array([fn(sub[sub["chapter"] == c]) for c in UJI_CH], dtype=float)


def holm_bonferroni(df_u: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    df_u = df_u.copy()
    df_u["p_holm"] = np.nan
    for _, idx in df_u.groupby(group_cols).groups.items():
        sub = df_u.loc[idx].dropna(subset=["p_wilcoxon"]).sort_values("p_wilcoxon")
        m = len(sub)
        maks = 0.0
        for r, i in enumerate(sub.index):
            maks = max(maks, min(1.0, (m - r) * float(df_u.loc[i, "p_wilcoxon"])))
            df_u.loc[i, "p_holm"] = maks
    return df_u


METRICS_STAT = [
    ("skor_fakta", lambda x: float(x["skor"].mean()) if len(x) else np.nan),
    ("benar_per_ch", lambda x: float((x["penilaian"] == "Benar").sum())),
    ("tokoh_tertukar_pct", lambda x: float((x["jenis"] == "Tokoh tertukar").mean()) if len(x) else np.nan),
]

COMPARISONS = [
    # Keluarga A: Pipeline final vs KoBART (+ cek) terbaik dari buta2
    ("vs_buta2_kobart_cek", ("t5_bc_final_beam0", "semua"), ("buta2::KoBART per adegan", "+ cek")),
    ("vs_buta2_kobart_cek", ("t5_bc_final_beam0", "+ saring_final"), ("buta2::KoBART per adegan", "+ cek")),
    ("vs_buta2_kobart_cek", ("t5_bc_final_beam0", "+ v1(0.96)+fb2"), ("buta2::KoBART per adegan", "+ cek")),
    ("vs_buta2_kobart_cek", ("t5_bc_final_beam0", "+ v2_ens(0.80)+fb2"), ("buta2::KoBART per adegan", "+ cek")),
    ("vs_buta2_kobart_cek", ("t5_bc_final_salvage", "+ saring_final"), ("buta2::KoBART per adegan", "+ cek")),
    ("vs_buta2_kobart_cek", ("t5_bc_final_salvage", "+ v2_ens(0.80)+fb2"), ("buta2::KoBART per adegan", "+ cek")),
    ("vs_buta2_kobart_cek", ("t5_ens_final_rerank", "semua"), ("buta2::KoBART per adegan", "+ cek")),
    ("vs_buta2_kobart_cek", ("t5_ens_final_rerank", "+ v1(0.96)"), ("buta2::KoBART per adegan", "+ cek")),
    ("vs_buta2_kobart_cek", ("t5_ens_final_rerank", "+ v2_ens(0.80)+fb2"), ("buta2::KoBART per adegan", "+ cek")),
    # Keluarga B: Pipeline final vs baseline T5 & KoBART (semua)
    ("vs_buta2_lain", ("t5_bc_final_beam0", "semua"), ("buta2::T5 base", "semua")),
    ("vs_buta2_lain", ("t5_bc_final_beam0", "+ v2_ens(0.80)+fb2"), ("buta2::T5 base", "semua")),
    ("vs_buta2_lain", ("t5_bc_final_beam0", "+ v2_ens(0.80)+fb2"), ("buta2::T5 base", "+ cek")),
    ("vs_buta2_lain", ("t5_bc_final_salvage", "+ v2_ens(0.80)+fb2"), ("buta2::T5-large", "semua")),
    ("vs_buta2_lain", ("t5_ens_final_rerank", "+ v1(0.96)"), ("buta2::T5-large", "semua")),
    ("vs_buta2_lain", ("t5_ens_final_rerank", "+ v2_ens(0.80)+fb2"), ("buta2::T5-large", "semua")),
    ("vs_buta2_lain", ("t5_bc_final_salvage", "+ v2_ens(0.80)+fb2"), ("buta2::KoBART per adegan", "semua")),
    ("vs_buta2_lain", ("t5_ens_final_rerank", "+ v1(0.96)"), ("buta2::KoBART per adegan", "semua")),
    # Keluarga C: Ablasi internal dalam uji resmi 26 chapter
    ("ablasi_internal", ("t5_bc_final_beam0", "+ saring_final"), ("t5_bc_final_beam0", "semua")),
    ("ablasi_internal", ("t5_bc_final_beam0", "+ v1(0.96)+fb2"), ("t5_bc_final_beam0", "+ saring_final")),
    ("ablasi_internal", ("t5_bc_final_beam0", "+ v2_rob(0.80)+fb2"), ("t5_bc_final_beam0", "+ saring_final")),
    ("ablasi_internal", ("t5_bc_final_beam0", "+ v2_ens(0.80)+fb2"), ("t5_bc_final_beam0", "+ saring_final")),
    ("ablasi_internal", ("t5_bc_final_beam0", "+ v2_ens(0.80)+fb2"), ("t5_bc_final_beam0", "+ v1(0.96)+fb2")),
    ("ablasi_internal", ("t5_bc_final_salvage", "+ v2_ens(0.80)+fb2"), ("t5_bc_final_salvage", "+ saring_final")),
    ("ablasi_internal", ("t5_bc_final_salvage", "+ v2_ens(0.80)+fb2"), ("t5_bc_final_salvage", "+ v1(0.96)+fb2")),
    ("ablasi_internal", ("t5_bc_final_salvage", "semua"), ("t5_bc_final_beam0", "semua")),
    ("ablasi_internal", ("t5_bc_final_salvage", "+ v2_ens(0.80)+fb2"), ("t5_bc_final_beam0", "+ v2_ens(0.80)+fb2")),
    ("ablasi_internal", ("t5_ens_final_rerank", "semua"), ("t5_bc_final_beam0", "semua")),
    ("ablasi_internal", ("t5_ens_final_rerank", "+ v1(0.96)"), ("t5_bc_final_beam0", "+ v1(0.96)+fb2")),
    ("ablasi_internal", ("t5_ens_final_rerank", "+ v2_ens(0.80)+fb2"), ("t5_bc_final_beam0", "+ v2_ens(0.80)+fb2")),
]

rng = np.random.default_rng(20261126)
stat_rows = []
for kel, key_a, key_b in COMPARISONS:
    df_a = cfg_cache[key_a]
    df_b = cfg_cache[key_b]
    for nm, fn in METRICS_STAT:
        A = per_ch_vec(df_a, fn)
        B = per_ch_vec(df_b, fn)
        m = ~np.isnan(A) & ~np.isnan(B)
        d = (A - B)[m]
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)])
        p = float(wilcoxon(A[m], B[m]).pvalue) if len(d) >= 5 and (d != 0).any() else 1.0
        stat_rows.append(
            {
                "kelompok": kel,
                "metode_a": key_a[0],
                "saring_a": key_a[1],
                "metode_b": key_b[0],
                "saring_b": key_b[1],
                "ukuran": nm,
                "n_ch": int(m.sum()),
                "rata_a": float(A[m].mean()),
                "rata_b": float(B[m].mean()),
                "selisih": float(d.mean()),
                "ci_bawah": float(np.percentile(bs, 2.5)),
                "ci_atas": float(np.percentile(bs, 97.5)),
                "menang_a": int((d > 0).sum()),
                "kalah_a": int((d < 0).sum()),
                "seri": int((d == 0).sum()),
                "p_wilcoxon": p,
            }
        )

df_stat = holm_bonferroni(pd.DataFrame(stat_rows), ["kelompok", "ukuran"])
df_stat.round(4).to_csv(BASE / "uji_statistik_26ch.csv", index=False, encoding="utf-8-sig")

print("\n=== UJI STATISTIK BERPASANGAN PER CHAPTER (WILCOXON + BOOTSTRAP 5000 + HOLM) ===")
print(df_stat.round(4).to_string(index=False))

# 6. Bake-off 4 Verifikator NLI (ROC-AUC + PR-AUC + Bootstrap CI)
df_gen = df_full[df_full["is_anchor"] == 0].copy()
df_gen["klue_margin"] = df_gen["klue_pe"] - df_gen["klue_pc"]
df_gen["lolos_num"] = df_gen["lolos_final"].astype(float)

df_full_v = df_full.copy()
df_full_v["klue_margin"] = df_full_v["klue_pe"] - df_full_v["klue_pc"]
df_full_v["lolos_num"] = df_full_v["lolos_final"].astype(float)

VERIF_COLS = [
    "lolos_num",
    "klue_pe",
    "klue_margin",
    "v1_ch",
    "v1_cl",
    "v1_unit",
    "v1_comb",
    "v2r_ch",
    "v2r_cl",
    "v2r_unit",
    "v2r_comb",
    "v2e_ch",
    "v2e_cl",
    "v2e_unit",
    "v2e_comb",
]


def eval_roc_set(sub_df: pd.DataFrame, subset_name: str, target_col: str, target_name: str) -> list[dict]:
    y = sub_df[target_col].astype(int).values
    out = []
    rng_auc = np.random.default_rng(42)
    # Indeks bootstrap stratified sederhana
    bs_idx = [rng_auc.integers(0, len(y), len(y)) for _ in range(2000)]
    for col in VERIF_COLS:
        sc = sub_df[col].astype(float).values
        ok = ~np.isnan(sc)
        yk, sk = y[ok], sc[ok]
        auc = float(roc_auc_score(yk, sk))
        ap = float(average_precision_score(yk, sk))
        aucs_bs = []
        for idx in bs_idx:
            yi, si = yk[idx[idx < len(yk)]], sk[idx[idx < len(yk)]]
            if len(np.unique(yi)) == 2:
                aucs_bs.append(roc_auc_score(yi, si))
        out.append(
            {
                "subset": subset_name,
                "n": int(ok.sum()),
                "pos": int(yk.sum()),
                "target": target_name,
                "verifikator": col,
                "roc_auc": auc,
                "ci_bawah": float(np.percentile(aucs_bs, 2.5)),
                "ci_atas": float(np.percentile(aucs_bs, 97.5)),
                "pr_auc": ap,
                "rata_pos": float(sk[yk == 1].mean()),
                "rata_neg": float(sk[yk == 0].mean()),
            }
        )
    return out


df_gen["y_benar"] = (df_gen["penilaian"] == "Benar").astype(int)
df_gen["y_non_salah"] = (df_gen["skor"] >= 0.5).astype(int)
df_gen_saring = df_gen[df_gen["lolos_final"]].copy()

auc_rows = []
for sname, sdf in [
    ("generated_342", df_gen),
    ("generated_lolos_final", df_gen_saring),
    ("beam0_204", df_gen[df_gen["in_beam0"] == 1]),
    ("salvage_204", df_gen[df_gen["in_salvage"] == 1]),
    ("rerank_173", df_gen[df_gen["in_rerank"] == 1]),
]:
    auc_rows.extend(eval_roc_set(sdf, sname, "y_benar", "Benar (vs Sebagian/Salah)"))
    auc_rows.extend(eval_roc_set(sdf, sname, "y_non_salah", "Non-Salah (skor>=0.5 vs Salah)"))

df_auc = pd.DataFrame(auc_rows)
df_auc.round(4).to_csv(BASE / "auc_verifikator_26ch.csv", index=False, encoding="utf-8-sig")

print("\n=== BAKE-OFF VERIFIKATOR (ROC-AUC pada generated_342 & generated_lolos_final) ===")
print(
    df_auc[df_auc["subset"].isin(["generated_342", "generated_lolos_final"])]
    .round(4)
    .to_string(index=False)
)

# Uji perbedaan AUC berpasangan antar verifikator utama pada generated_342
print("\n=== UJI SELISIH ROC-AUC ANTAR VERIFIKATOR (generated_342, bootstrap 5000) ===")
rng_cmp = np.random.default_rng(123)
for tcol, tname in [("y_benar", "Benar"), ("y_non_salah", "Non-Salah")]:
    y = df_gen[tcol].values
    print(f"Target={tname} (n={len(y)}, pos={y.sum()}):")
    for va, vb in [
        ("v2e_comb", "v1_comb"),
        ("v2r_comb", "v1_comb"),
        ("v2e_comb", "v2r_comb"),
        ("v1_comb", "klue_pe"),
        ("v2e_comb", "klue_pe"),
        ("v1_ch", "v2e_comb"),
    ]:
        sa = df_gen[va].values
        sb = df_gen[vb].values
        obs = roc_auc_score(y, sa) - roc_auc_score(y, sb)
        diffs = []
        for _ in range(5000):
            idx = rng_cmp.integers(0, len(y), len(y))
            yi = y[idx]
            if len(np.unique(yi)) < 2:
                continue
            diffs.append(roc_auc_score(yi, sa[idx]) - roc_auc_score(yi, sb[idx]))
        diffs = np.array(diffs)
        p_two = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
        print(
            f"  {va} vs {vb}: diff={obs:+.4f}, 95% CI [{np.percentile(diffs,2.5):+.4f}, {np.percentile(diffs,97.5):+.4f}], p_boot={p_two:.4f}"
        )

# 7. Ekspor kandidat_manusia_mini.csv (40 kalimat terstratifikasi lintas chapter & penilaian)
rng_samp = np.random.default_rng(20261126)
# Target proporsional per penilaian ~ 13 Benar, 13 Sebagian salah, 14 Salah, mencakup sebanyak mungkin chapter (26/26)
selected_ids = []
used_chs_by_verdict = {"Benar": set(), "Sebagian salah": set(), "Salah": set()}

# Langkah 1: Pastikan semua 26 chapter terwakili minimal 1 kalimat, berputar antar label penilaian
verdict_cycle = ["Benar", "Sebagian salah", "Salah"]
for i, ch in enumerate(UJI_CH):
    v_pref = verdict_cycle[i % 3]
    cand = df_gen[(df_gen["chapter"] == ch) & (df_gen["penilaian"] == v_pref)]
    if cand.empty:
        cand = df_gen[df_gen["chapter"] == ch]
    pick = cand.sample(n=1, random_state=int(rng_samp.integers(0, 10**6))).iloc[0]
    selected_ids.append(pick["id"])
    used_chs_by_verdict[pick["penilaian"]].add(ch)

# Langkah 2: Lengkapi hingga 40 agar seimbang ~13/13/14 dan mencakup beam0, salvage, rerank
cur_df = df_gen[df_gen["id"].isin(selected_ids)]
targets = {"Benar": 13, "Sebagian salah": 13, "Salah": 14}
for verd, tgt in targets.items():
    need = tgt - int((cur_df["penilaian"] == verd).sum())
    if need > 0:
        pool = df_gen[(df_gen["penilaian"] == verd) & (~df_gen["id"].isin(selected_ids))].copy()
        # Prioritaskan chapter yang belum punya kalimat dengan label ini
        pool["prio"] = (~pool["chapter"].isin(used_chs_by_verdict[verd])).astype(int)
        pool = pool.sample(frac=1.0, random_state=int(rng_samp.integers(0, 10**6))).sort_values("prio", ascending=False)
        for _, rr in pool.head(need).iterrows():
            selected_ids.append(rr["id"])
            used_chs_by_verdict[verd].add(rr["chapter"])

mini = df_gen[df_gen["id"].isin(selected_ids)].sort_values(["chapter", "id"]).reset_index(drop=True)
assert len(mini) == 40

mini_blind = pd.DataFrame(
    {
        "no": range(1, 41),
        "id": mini["id"],
        "chapter": mini["chapter"],
        "kalimat": mini["kalimat"],
        "penilaian_manusia": "",
        "jenis_manusia": "",
        "catatan_manusia": "",
    }
)
mini_blind.to_csv(BASE / "kandidat_manusia_mini.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

mini_key = mini[
    [
        "id",
        "chapter",
        "sumber",
        "kalimat",
        "lolos_final",
        "v1_comb",
        "v2e_comb",
        "penilaian",
        "jenis",
        "catatan",
    ]
].rename(columns={"penilaian": "penilaian_llm", "jenis": "jenis_llm", "catatan": "catatan_llm"})
mini_key.to_csv(BASE / "kandidat_manusia_mini_kunci.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

print(
    f"\nDiekspor kandidat_manusia_mini.csv: {len(mini)} kalimat ({mini['chapter'].nunique()} chapter, "
    f"distribusi LLM={mini['penilaian'].value_counts().to_dict()})"
)
