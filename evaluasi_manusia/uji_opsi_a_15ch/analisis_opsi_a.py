"""analisis_opsi_a.py — Analisis statistik resmi terpasangan Opsi A pada 15 chapter baru (rem15)."""
import csv
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student_t, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = Path("evaluasi_manusia/uji_opsi_a_15ch")
BUTA = BASE / "buta_opsi_a"

SKOR_MAP = {
    "Benar": 1.0,
    "Sebagian salah": 0.5,
    "Salah": 0.0,
    "Tak bermakna": 0.0,
}

# 1. Validasi integritas lembar, kunci, & penilaian buta
lembar = pd.read_csv(BUTA / "lembar.csv", dtype=str, encoding="utf-8-sig").fillna("")
kunci = pd.read_csv(BUTA / "kunci.csv", dtype=str, encoding="utf-8-sig").fillna("")
penilaian = pd.read_csv(BUTA / "penilaian.csv", dtype=str, encoding="utf-8-sig").fillna("")

assert len(lembar) == len(kunci) == len(penilaian) == 137, (
    len(lembar),
    len(kunci),
    len(penilaian),
)
assert set(lembar["id"]) == set(kunci["id"]) == set(penilaian["id"]), "ID tidak cocok!"
assert penilaian["penilaian"].isin(SKOR_MAP).all(), "Penilaian tidak valid!"

df_blind = (
    lembar.merge(kunci, on=["id", "chapter"], validate="one_to_one")
    .merge(penilaian, on="id", validate="one_to_one")
)
df_blind["skor"] = df_blind["penilaian"].map(SKOR_MAP)
REM15 = sorted(df_blind["chapter"].unique().tolist())
assert len(REM15) == 15, f"Jumlah chapter bukan 15: {len(REM15)}"

# 2. Muat metadata & bangun kalimat_dinilai_15ch.csv
meta = json.loads((BASE / "meta_15ch_opsi_a.json").read_text(encoding="utf-8"))
VARIANTS = ["control_v3_rerank", "opsi_a_joint_rerank"]

meta_lookup: dict[tuple[str, str], dict] = {}
for vname in VARIANTS:
    for c in REM15:
        for item in meta["variants"][vname][c]:
            k = (c, item["kalimat"])
            if k not in meta_lookup:
                meta_lookup[k] = item
            else:
                assert abs(meta_lookup[k]["v2e_comb"] - item["v2e_comb"]) < 1e-6

full_rows = []
for _, r in df_blind.iterrows():
    key = (r["chapter"], r["kalimat"])
    srcs = set(r["sumber"].split(";"))
    m = meta_lookup[key]
    full_rows.append(
        {
            "id": r["id"],
            "chapter": r["chapter"],
            "sumber": r["sumber"],
            "in_control": int("control_v3_rerank" in srcs),
            "in_opsi_a": int("opsi_a_joint_rerank" in srcs),
            "kalimat": r["kalimat"],
            "penilaian": r["penilaian"],
            "skor": float(r["skor"]),
            "jenis": r["jenis"],
            "catatan": r["catatan"],
            "lolos_final": bool(m["lolos_final"]),
            "alasan_final": m["alasan_final"],
            "lolos_v5": bool(m["lolos_v5"]),
            "alasan_v5": m["alasan_v5"],
            "verif_any": bool(m["verif_any"]),
            "verif_all": bool(m["verif_all"]),
            "is_single": bool(m["is_single"]),
            "v1_ch": float(m["v1_ch"]),
            "v1_cl": float(m["v1_cl"]),
            "v1_unit": float(m["v1_unit"]),
            "v1_comb": float(m["v1_comb"]),
            "v2r_ch": float(m["v2r_ch"]),
            "v2r_cl": float(m["v2r_cl"]),
            "v2r_unit": float(m["v2r_unit"]),
            "v2r_comb": float(m["v2r_comb"]),
            "v2e_ch": float(m["v2e_ch"]),
            "v2e_cl": float(m["v2e_cl"]),
            "v2e_unit": float(m["v2e_unit"]),
            "v2e_comb": float(m["v2e_comb"]),
        }
    )

df_full = pd.DataFrame(full_rows)
df_full["joint_cl"] = 0.5 * df_full["v1_cl"] + 0.5 * df_full["v2e_cl"]
df_full.to_csv(BUTA / "kalimat_dinilai_15ch.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
print(f"Disimpan kalimat_dinilai_15ch.csv: {len(df_full)} kalimat unik di {len(REM15)} chapter.")

score_lookup = df_full.set_index(["chapter", "kalimat"])[
    ["id", "penilaian", "skor", "jenis", "catatan"]
].to_dict("index")


# 3. 9 konfigurasi pre-registered Opsi A vs Control
def select_items(vname: str, gname: str, items: list[dict]) -> list[dict]:
    if vname == "control_v3_rerank":
        if gname == "semua":
            return list(items)
        valid = [x for x in items if x["lolos_final"]]
        if gname == "+ v1(0.96)":
            return [x for x in valid if x["v1_ch"] >= 0.96]
        if gname == "+ v1(0.97)+fb2":
            kept = [x for x in valid if x["v1_ch"] >= 0.97]
            if len(kept) < 2 and len(valid) > len(kept):
                top_set = {x["kalimat"] for x in sorted(valid, key=lambda z: z["v1_comb"], reverse=True)[:2]}
                kept = [x for x in valid if (x in kept) or (x["kalimat"] in top_set)]
            return kept
        if gname == "+ rag_strict":
            return [x for x in valid if x["verif_any"] and x["v1_cl"] >= 0.97 and x["v2e_cl"] >= 0.80]
    elif vname == "opsi_a_joint_rerank":
        if gname == "semua":
            return list(items)
        valid = [x for x in items if x["lolos_v5"]]
        if gname == "+ v1_cl(0.97)+verif+fb2":
            kept = [x for x in valid if x["verif_any"] and x["v1_cl"] >= 0.97]
            if len(kept) < 2 and len(valid) > len(kept):
                kept_s = {x["kalimat"] for x in kept}
                extra = sorted(
                    [z for z in valid if z["kalimat"] not in kept_s],
                    key=lambda z: (z["verif_any"], z["v1_cl"]),
                    reverse=True,
                )[: 2 - len(kept)]
                kept_s |= {x["kalimat"] for x in extra}
                kept = [x for x in valid if x["kalimat"] in kept_s]
            return kept
        if gname == "+ double_gate_fb2":
            kept = [x for x in valid if x["verif_any"] and x["v1_cl"] >= 0.97 and x["v2e_cl"] >= 0.78]
            if len(kept) < 2 and len(valid) > len(kept):
                kept_s = {x["kalimat"] for x in kept}
                extra = sorted(
                    [z for z in valid if z["kalimat"] not in kept_s],
                    key=lambda z: 0.5 * z["v1_cl"] + 0.5 * z["v2e_cl"] + 0.08 * z["verif_all"],
                    reverse=True,
                )[: 2 - len(kept)]
                kept_s |= {x["kalimat"] for x in extra}
                kept = [x for x in valid if x["kalimat"] in kept_s]
            return kept
        if gname == "+ rag_strict":
            return [x for x in valid if x["verif_any"] and x["v1_cl"] >= 0.97 and x["v2e_cl"] >= 0.80]
        if gname == "+ rag_ultra":
            return [x for x in valid if x["verif_any"] and x["v1_cl"] >= 0.97 and x["v2e_comb"] >= 0.82 and x["is_single"]]
    raise ValueError((vname, gname))


CONFIGS = [
    ("control_v3_rerank", "semua"),
    ("control_v3_rerank", "+ v1(0.96)"),
    ("control_v3_rerank", "+ v1(0.97)+fb2"),
    ("control_v3_rerank", "+ rag_strict"),
    ("opsi_a_joint_rerank", "semua"),
    ("opsi_a_joint_rerank", "+ v1_cl(0.97)+verif+fb2"),
    ("opsi_a_joint_rerank", "+ double_gate_fb2"),
    ("opsi_a_joint_rerank", "+ rag_strict"),
    ("opsi_a_joint_rerank", "+ rag_ultra"),
]

rng_moe = np.random.default_rng(20261127)
BOOT_CH_IDX = rng_moe.integers(0, len(REM15), size=(5000, len(REM15)))


def build_cfg_df(vname: str, gname: str) -> pd.DataFrame:
    rows = []
    for c in REM15:
        kept = select_items(vname, gname, meta["variants"][vname][c])
        for x in kept:
            sc = score_lookup[(c, x["kalimat"])]
            rows.append(
                {
                    "chapter": c,
                    "kalimat": x["kalimat"],
                    "penilaian": sc["penilaian"],
                    "skor": sc["skor"],
                    "jenis": sc["jenis"],
                    "verif_any": bool(x["verif_any"]),
                    "verif_all": bool(x["verif_all"]),
                    "is_single": bool(x["is_single"]),
                    "v1_cl": float(x["v1_cl"]),
                    "v2e_cl": float(x["v2e_cl"]),
                }
            )
    return pd.DataFrame(rows)


def cluster_boot_moe(df_cfg: pd.DataFrame) -> dict:
    # Kelompokkan skor per chapter agar cluster-bootstrap 5000x sangat cepat
    by_ch_sum = np.zeros(len(REM15), dtype=float)
    by_ch_n = np.zeros(len(REM15), dtype=float)
    by_ch_mean = np.full(len(REM15), np.nan, dtype=float)
    for i, c in enumerate(REM15):
        sub = df_cfg[df_cfg["chapter"] == c] if not df_cfg.empty else df_cfg
        if len(sub) > 0:
            by_ch_sum[i] = float(sub["skor"].sum())
            by_ch_n[i] = float(len(sub))
            by_ch_mean[i] = by_ch_sum[i] / by_ch_n[i]

    nonempty = ~np.isnan(by_ch_mean)
    k_ne = int(nonempty.sum())
    if k_ne >= 2:
        sd_ch = float(np.nanstd(by_ch_mean, ddof=1))
        t_crit = float(student_t.ppf(0.975, df=k_ne - 1))
        moe_t = t_crit * sd_ch / np.sqrt(k_ne)
    else:
        sd_ch = np.nan
        moe_t = np.nan

    # Cluster bootstrap 5000x (resampling chapter)
    sums_b = by_ch_sum[BOOT_CH_IDX].sum(axis=1)
    ns_b = by_ch_n[BOOT_CH_IDX].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        micro_b = np.where(ns_b > 0, sums_b / ns_b, np.nan)
        macro_b = np.nanmean(by_ch_mean[BOOT_CH_IDX], axis=1)
    micro_ok = micro_b[~np.isnan(micro_b)]
    macro_ok = macro_b[~np.isnan(macro_b)]
    mi_lo, mi_hi = np.percentile(micro_ok, [2.5, 97.5])
    ma_lo, ma_hi = np.percentile(macro_ok, [2.5, 97.5])
    return {
        "sd_ch": sd_ch,
        "moe95_macro_t": float(moe_t),
        "ci95_micro_lo": float(mi_lo),
        "ci95_micro_hi": float(mi_hi),
        "moe95_micro_boot": float((mi_hi - mi_lo) / 2.0),
        "ci95_macro_lo": float(ma_lo),
        "ci95_macro_hi": float(ma_hi),
        "moe95_macro_boot": float((ma_hi - ma_lo) / 2.0),
    }


cfg_cache: dict[tuple[str, str], pd.DataFrame] = {}
main_rows = []
for vname, gname in CONFIGS:
    df_c = build_cfg_df(vname, gname)
    cfg_cache[(vname, gname)] = df_c
    n = len(df_c)
    ch_counts = df_c.groupby("chapter").size().reindex(REM15, fill_value=0) if n else pd.Series(0, index=REM15)
    zero_ch = int((ch_counts == 0).sum())
    if n == 0:
        main_rows.append(dict(metode=vname, saring=gname, n=0, kal_per_ch=0.0, zero_ch=15, nonempty_ch=0))
        continue
    ch_scores = df_c.groupby("chapter")["skor"].mean()
    moe = cluster_boot_moe(df_c)
    main_rows.append(
        {
            "metode": vname,
            "saring": gname,
            "n": n,
            "kal_per_ch": float(n / 15.0),
            "min_kal_ch": int(ch_counts.min()),
            "max_kal_ch": int(ch_counts.max()),
            "zero_ch": zero_ch,
            "nonempty_ch": 15 - zero_ch,
            "skor_fakta": float(df_c["skor"].mean()),
            "skor_fakta_ch": float(ch_scores.mean()),
            "skor_fakta_ch15_zero0": float(ch_scores.reindex(REM15, fill_value=0.0).mean()),
            **moe,
            "benar_per_ch": float((df_c["penilaian"] == "Benar").sum() / 15.0),
            "sebagian_per_ch": float((df_c["penilaian"] == "Sebagian salah").sum() / 15.0),
            "salah_per_ch": float((df_c["penilaian"] == "Salah").sum() / 15.0),
            "benar_pct": float((df_c["penilaian"] == "Benar").mean()),
            "sebagian_pct": float((df_c["penilaian"] == "Sebagian salah").mean()),
            "salah_pct": float(df_c["penilaian"].isin(["Salah", "Tak bermakna"]).mean()),
            "tokoh_tertukar_pct": float((df_c["jenis"] == "Tokoh tertukar").mean()),
            "nama_tidak_dikenal_pct": float((df_c["jenis"] == "Nama tidak dikenal").mean()),
            "kejadian_dikarang_pct": float((df_c["jenis"] == "Kejadian dikarang").mean()),
            "hubungan_salah_pct": float((df_c["jenis"] == "Hubungan/alasan salah").mean()),
            "format_rusak_pct": float((df_c["jenis"] == "Format rusak").mean()),
            "salinan_dialog_pct": float((df_c["jenis"] == "Salinan dialog").mean()),
        }
    )

df_main = pd.DataFrame(main_rows)
df_main.round(4).to_csv(BASE / "hasil_opsi_a_15ch.csv", index=False, encoding="utf-8-sig")

print("\n=== TABEL UTAMA 15 CHAPTER BARU (rem15): CONTROL v3 vs OPSI A ===")
cols_show = [
    "metode", "saring", "n", "kal_per_ch", "zero_ch", "skor_fakta", "moe95_micro_boot",
    "skor_fakta_ch", "moe95_macro_t", "benar_per_ch", "benar_pct", "sebagian_pct",
    "salah_pct", "tokoh_tertukar_pct", "nama_tidak_dikenal_pct",
]
print(df_main[cols_show].round(4).to_string(index=False))

# Cek syarat re-plan: opsi_a_joint_rerank + rag_strict < 10 kalimat?
n_rag_strict = int(df_main.loc[(df_main["metode"] == "opsi_a_joint_rerank") & (df_main["saring"] == "+ rag_strict"), "n"].iloc[0])
print(f"\nCek jumlah kalimat opsi_a_joint_rerank + rag_strict: {n_rag_strict} (ambang re-plan >= 10)")

# 4. Diagnostik filter v5, klausa tunggal, & stratum verif_any/verif_all pada 137 kalimat unik
print("\n=== TANGKAPAN KHUSUS PenyaringV5 PADA KALIMAT HASIL CONTROL v3 ===")
caught_v5 = df_full[df_full["lolos_final"] & ~df_full["lolos_v5"]]
print(f"Total kalimat lolos_final namun ditolak PenyaringV5: {len(caught_v5)}")
for _, r in caught_v5.iterrows():
    print(f"  [{r['id']}] alasan_v5={r['alasan_v5']} | nilai={r['penilaian']} ({r['jenis']}) | {r['kalimat']}")

print("\n=== DIAGNOSTIK OUT-OF-SAMPLE STRATUM (137 KALIMAT UNIK rem15) ===")
for name, sub in [
    ("Semua unik", df_full),
    ("lolos_final=True", df_full[df_full["lolos_final"]]),
    ("lolos_v5=True", df_full[df_full["lolos_v5"]]),
    ("lolos_v5=False", df_full[~df_full["lolos_v5"]]),
    ("is_single=True (lolos_v5)", df_full[df_full["lolos_v5"] & df_full["is_single"]]),
    ("is_single=False (lolos_v5)", df_full[df_full["lolos_v5"] & ~df_full["is_single"]]),
    ("verif=(True, True) (lolos_v5)", df_full[df_full["lolos_v5"] & df_full["verif_any"] & df_full["verif_all"]]),
    ("verif=(True, False) (lolos_v5)", df_full[df_full["lolos_v5"] & df_full["verif_any"] & ~df_full["verif_all"]]),
    ("verif=(False, False) (lolos_v5)", df_full[df_full["lolos_v5"] & ~df_full["verif_any"]]),
]:
    if len(sub) == 0:
        continue
    print(
        f"  {name:32s}: n={len(sub):3d} | skor={sub['skor'].mean():.3f} | "
        f"Benar={(sub['penilaian']=='Benar').mean():.3f} | Salah={(sub['penilaian']=='Salah').mean():.3f} | "
        f"Tokoh={(sub['jenis']=='Tokoh tertukar').mean():.3f}"
    )


# 5. Uji statistik berpasangan per chapter (n_ch = 15, Wilcoxon + Bootstrap 5000 CI + Holm-Bonferroni)
def per_ch_vec(sub: pd.DataFrame, fn) -> np.ndarray:
    if sub.empty:
        return np.array([fn(sub) for _ in REM15], dtype=float)
    return np.array([fn(sub[sub["chapter"] == c]) for c in REM15], dtype=float)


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
    ("salah_pct", lambda x: float((x["penilaian"] == "Salah").mean()) if len(x) else np.nan),
    ("tokoh_tertukar_pct", lambda x: float((x["jenis"] == "Tokoh tertukar").mean()) if len(x) else np.nan),
]

COMPARISONS = [
    ("opsi_a_vs_control", ("opsi_a_joint_rerank", "semua"), ("control_v3_rerank", "semua")),
    ("opsi_a_vs_control", ("opsi_a_joint_rerank", "+ v1_cl(0.97)+verif+fb2"), ("control_v3_rerank", "+ v1(0.97)+fb2")),
    ("opsi_a_vs_control", ("opsi_a_joint_rerank", "+ double_gate_fb2"), ("control_v3_rerank", "+ v1(0.97)+fb2")),
    ("opsi_a_vs_control", ("opsi_a_joint_rerank", "+ rag_strict"), ("control_v3_rerank", "+ rag_strict")),
    ("opsi_a_vs_control", ("opsi_a_joint_rerank", "+ rag_strict"), ("control_v3_rerank", "+ v1(0.97)+fb2")),
    ("opsi_a_vs_control", ("opsi_a_joint_rerank", "+ rag_ultra"), ("control_v3_rerank", "+ v1(0.97)+fb2")),
    ("ablasi_opsi_a", ("opsi_a_joint_rerank", "+ v1_cl(0.97)+verif+fb2"), ("opsi_a_joint_rerank", "semua")),
    ("ablasi_opsi_a", ("opsi_a_joint_rerank", "+ double_gate_fb2"), ("opsi_a_joint_rerank", "semua")),
    ("ablasi_opsi_a", ("opsi_a_joint_rerank", "+ double_gate_fb2"), ("opsi_a_joint_rerank", "+ v1_cl(0.97)+verif+fb2")),
    ("ablasi_opsi_a", ("opsi_a_joint_rerank", "+ rag_strict"), ("opsi_a_joint_rerank", "+ double_gate_fb2")),
    ("ablasi_opsi_a", ("opsi_a_joint_rerank", "+ rag_ultra"), ("opsi_a_joint_rerank", "+ rag_strict")),
]

rng_stat = np.random.default_rng(20261127)
stat_rows = []
for kel, key_a, key_b in COMPARISONS:
    df_a = cfg_cache[key_a]
    df_b = cfg_cache[key_b]
    for nm, fn in METRICS_STAT:
        A = per_ch_vec(df_a, fn)
        B = per_ch_vec(df_b, fn)
        m = ~np.isnan(A) & ~np.isnan(B)
        d = (A - B)[m]
        if len(d) == 0:
            continue
        bs = np.array([d[rng_stat.integers(0, len(d), len(d))].mean() for _ in range(5000)])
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
df_stat.round(4).to_csv(BASE / "uji_statistik_opsi_a.csv", index=False, encoding="utf-8-sig")

print("\n=== UJI STATISTIK BERPASANGAN PER CHAPTER (n_ch <= 15, WILCOXON + BOOTSTRAP 5000 + HOLM) ===")
print(df_stat.round(4).to_string(index=False))

# 6. Evaluasi ROC-AUC & PR-AUC Verifikator cepat (rankdata, 5000 bootstrap)
def fast_auc(y_bin: np.ndarray, sc: np.ndarray) -> float:
    n1 = int(y_bin.sum())
    n0 = len(y_bin) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(sc, method="average")
    u1 = float(r[y_bin == 1].sum()) - n1 * (n1 + 1) / 2.0
    return u1 / (n1 * n0)


df_full["y_benar"] = (df_full["penilaian"] == "Benar").astype(int)
df_full["y_non_salah"] = (df_full["skor"] >= 0.5).astype(int)
for col_b in ["lolos_final", "lolos_v5", "verif_any", "verif_all", "is_single"]:
    df_full[f"{col_b}_num"] = df_full[col_b].astype(float)

VERIF_COLS = [
    "lolos_final_num",
    "lolos_v5_num",
    "verif_any_num",
    "verif_all_num",
    "is_single_num",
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
    "joint_cl",
]

# Verifikasi fast_auc identik dengan sklearn roc_auc_score
assert abs(fast_auc(df_full["y_benar"].values, df_full["joint_cl"].values) - roc_auc_score(df_full["y_benar"].values, df_full["joint_cl"].values)) < 1e-12

rng_auc = np.random.default_rng(42)
auc_rows = []
for sname, sdf in [
    ("semua_137", df_full),
    ("lolos_v5", df_full[df_full["lolos_v5"]]),
    ("control_v3", df_full[df_full["in_control"] == 1]),
    ("opsi_a", df_full[df_full["in_opsi_a"] == 1]),
]:
    bs_idx = rng_auc.integers(0, len(sdf), size=(5000, len(sdf)))
    for tcol, tname in [("y_benar", "Benar (vs Sebagian/Salah)"), ("y_non_salah", "Non-Salah (skor>=0.5 vs Salah)")]:
        y = sdf[tcol].astype(int).values
        for vcol in VERIF_COLS:
            sc = sdf[vcol].astype(float).values
            auc = fast_auc(y, sc)
            ap = float(average_precision_score(y, sc))
            aucs_b = []
            for idx in bs_idx:
                yi, si = y[idx], sc[idx]
                a = fast_auc(yi, si)
                if not np.isnan(a):
                    aucs_b.append(a)
            auc_rows.append(
                {
                    "subset": sname,
                    "n": len(sdf),
                    "pos": int(y.sum()),
                    "target": tname,
                    "verifikator": vcol,
                    "roc_auc": float(auc),
                    "ci_bawah": float(np.percentile(aucs_b, 2.5)),
                    "ci_atas": float(np.percentile(aucs_b, 97.5)),
                    "pr_auc": ap,
                    "rata_pos": float(sc[y == 1].mean()),
                    "rata_neg": float(sc[y == 0].mean()),
                }
            )

df_auc = pd.DataFrame(auc_rows)
df_auc.round(4).to_csv(BASE / "auc_verifikator_15ch.csv", index=False, encoding="utf-8-sig")

print("\n=== BAKE-OFF VERIFIKATOR PADA 137 KALIMAT UNIK (semua_137) ===")
print(df_auc[df_auc["subset"] == "semua_137"].round(4).to_string(index=False))

print("\n=== UJI SELISIH ROC-AUC ANTAR VERIFIKATOR (semua_137, bootstrap 5000) ===")
bs_idx_all = np.random.default_rng(123).integers(0, len(df_full), size=(5000, len(df_full)))
for tcol, tname in [("y_benar", "Benar"), ("y_non_salah", "Non-Salah")]:
    y = df_full[tcol].values
    print(f"Target={tname} (n={len(y)}, pos={y.sum()}):")
    for va, vb in [
        ("v2e_cl", "v1_cl"),
        ("v2e_comb", "v1_comb"),
        ("joint_cl", "v1_comb"),
        ("joint_cl", "v1_cl"),
        ("joint_cl", "v2e_cl"),
        ("v1_cl", "v1_ch"),
        ("v2e_cl", "v2e_ch"),
    ]:
        sa = df_full[va].values
        sb = df_full[vb].values
        obs = fast_auc(y, sa) - fast_auc(y, sb)
        diffs = []
        for idx in bs_idx_all:
            yi = y[idx]
            a = fast_auc(yi, sa[idx])
            b = fast_auc(yi, sb[idx])
            if not (np.isnan(a) or np.isnan(b)):
                diffs.append(a - b)
        diffs = np.array(diffs)
        p_two = 2.0 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean()))
        print(
            f"  {va} vs {vb}: diff={obs:+.4f}, 95% CI [{np.percentile(diffs,2.5):+.4f}, {np.percentile(diffs,97.5):+.4f}], p_boot={p_two:.4f}"
        )

# 7. Inspeksi berdampingan ch173 (target pemicu Gated Story RAG v2)
print("\n=== PERBANDINGAN BERDAMPINGAN CHAPTER PEMICU GATED STORY RAG (ch173) ===")
rows_173 = []
for vname, gname in [
    ("control_v3_rerank", "semua"),
    ("control_v3_rerank", "+ v1(0.97)+fb2"),
    ("control_v3_rerank", "+ rag_strict"),
    ("opsi_a_joint_rerank", "semua"),
    ("opsi_a_joint_rerank", "+ double_gate_fb2"),
    ("opsi_a_joint_rerank", "+ rag_strict"),
    ("opsi_a_joint_rerank", "+ rag_ultra"),
]:
    items_k = select_items(vname, gname, meta["variants"][vname]["ch173"])
    print(f"\n[{vname} | {gname}] ({len(items_k)} kalimat):")
    if not items_k:
        print("  (kosong / 0 kalimat lolos)")
    for x in items_k:
        sc = score_lookup[("ch173", x["kalimat"])]
        tag = f"{sc['id']}:{sc['penilaian']}" + (f"/{sc['jenis']}" if sc["jenis"] else "")
        print(
            f"  - [{tag}] (v5={x['lolos_v5']}, va={x['verif_any']}, vall={x['verif_all']}, "
            f"sg={x['is_single']}, v1cl={x['v1_cl']:.3f}, v2ecl={x['v2e_cl']:.3f}) | {x['kalimat']}"
        )
        rows_173.append(
            {
                "metode": vname,
                "saring": gname,
                "id": sc["id"],
                "penilaian": sc["penilaian"],
                "skor": sc["skor"],
                "jenis": sc["jenis"],
                "lolos_v5": x["lolos_v5"],
                "verif_any": x["verif_any"],
                "verif_all": x["verif_all"],
                "is_single": x["is_single"],
                "v1_cl": x["v1_cl"],
                "v2e_cl": x["v2e_cl"],
                "v2e_comb": x["v2e_comb"],
                "kalimat": x["kalimat"],
                "catatan": sc["catatan"],
            }
        )

pd.DataFrame(rows_173).round(4).to_csv(BASE / "perbandingan_ch173.csv", index=False, encoding="utf-8-sig")
print("\nSELESAI analisis_opsi_a.py!")
