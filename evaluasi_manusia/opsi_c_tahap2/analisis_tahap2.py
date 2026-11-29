"""analisis_tahap2.py — Audit kalibrasi 20 jangkar + analisis statistik berpasangan Tahap 2 pada rem15."""
import csv
import importlib.util
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student_t, wilcoxon
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "evaluasi_manusia/opsi_c_tahap2"
BUTA = BASE / "buta_t2"
OPSI_A_BASE = ROOT / "evaluasi_manusia/uji_opsi_a_15ch"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_VA = _load_mod("_t2_va", ROOT / "evaluasi_manusia/opsi_c_data/validasi_atomik.py")

SKOR_MAP = {
    "Benar": 1.0,
    "Sebagian salah": 0.5,
    "Salah": 0.0,
    "Tak bermakna": 0.0,
}
LABEL_ORDER = ["Benar", "Sebagian salah", "Salah"]


def is_compound_sent(s: str) -> bool:
    s = str(s or "").strip()
    return bool(
        "," in s
        or _VA.RE_COMPOUND_SUBJ2.search(s)
        or _VA.RE_COMPOUND_CONN.search(s)
        or _VA.RE_CONJ_START.search(s)
        or _VA.RE_HAGO_CONN.search(s)
    )


# 1. Validasi integritas lembar, kunci, & penilaian buta Tahap 2
lembar = pd.read_csv(BUTA / "lembar.csv", dtype=str, encoding="utf-8-sig").fillna("")
kunci = pd.read_csv(BUTA / "kunci.csv", dtype=str, encoding="utf-8-sig").fillna("")
penilaian = pd.read_csv(BUTA / "penilaian.csv", dtype=str, encoding="utf-8-sig").fillna("")

assert len(lembar) == len(kunci) == len(penilaian) == 226, (
    len(lembar),
    len(kunci),
    len(penilaian),
)
assert set(lembar["id"]) == set(kunci["id"]) == set(penilaian["id"]), "ID buta_t2 tidak cocok!"
assert penilaian["penilaian"].isin(SKOR_MAP).all(), "Nilai penilaian tidak valid!"

df_all = (
    lembar.merge(kunci, on=["id", "chapter"], validate="one_to_one")
    .merge(penilaian, on="id", validate="one_to_one")
)
df_all["skor"] = df_all["penilaian"].map(SKOR_MAP)
REM15 = sorted(df_all["chapter"].unique().tolist())
assert len(REM15) == 15, f"Jumlah chapter bukan 15: {len(REM15)}"

# 2. Audit kalibrasi 20 jangkar (buta_t2 vs buta_opsi_a)
df_anchor = df_all[df_all["is_anchor"] == "1"].copy()
df_t2 = df_all[df_all["is_anchor"] == "0"].copy()
assert len(df_anchor) == 20, f"Jumlah jangkar bukan 20: {len(df_anchor)}"
assert len(df_t2) == 206, f"Jumlah kalimat unik Tahap 2 bukan 206: {len(df_t2)}"

df_oa = pd.read_csv(
    OPSI_A_BASE / "buta_opsi_a/kalimat_dinilai_15ch.csv",
    dtype=str,
    encoding="utf-8-sig",
).fillna("")
for num_col in ["in_control", "in_opsi_a", "skor", "v1_ch", "v1_cl", "v1_unit", "v1_comb"]:
    df_oa[num_col] = df_oa[num_col].astype(float)
for bool_col in ["lolos_final", "lolos_v5", "verif_any", "verif_all", "is_single"]:
    df_oa[bool_col] = df_oa[bool_col].astype(str).str.lower().isin({"true", "1"})

oa_by_id = df_oa.set_index("id").to_dict("index")
anchor_rows = []
for _, r in df_anchor.iterrows():
    assert r["sumber"].startswith("anchor::"), r["sumber"]
    aid = r["sumber"].split("::", 1)[1]
    oa = oa_by_id[aid]
    assert oa["kalimat"] == r["kalimat"], (aid, oa["kalimat"], r["kalimat"])
    anchor_rows.append(
        {
            "id_t2": r["id"],
            "id_opsi_a": aid,
            "chapter": r["chapter"],
            "penilaian_opsi_a": oa["penilaian"],
            "skor_opsi_a": float(oa["skor"]),
            "jenis_opsi_a": oa["jenis"],
            "penilaian_t2": r["penilaian"],
            "skor_t2": float(r["skor"]),
            "jenis_t2": r["jenis"],
            "delta_skor": float(r["skor"]) - float(oa["skor"]),
            "sama_persis": int(r["penilaian"] == oa["penilaian"]),
            "kalimat": r["kalimat"],
            "catatan_opsi_a": oa["catatan"],
            "catatan_t2": r["catatan"],
        }
    )

df_audit_anchor = pd.DataFrame(anchor_rows)
df_audit_anchor.to_csv(BASE / "audit_jangkar_t2.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

y_a = df_audit_anchor["penilaian_opsi_a"].tolist()
y_b = df_audit_anchor["penilaian_t2"].tolist()
rata_oa = float(df_audit_anchor["skor_opsi_a"].mean())
rata_t2 = float(df_audit_anchor["skor_t2"].mean())
delta_anchor = rata_t2 - rata_oa
pct_exact = float(df_audit_anchor["sama_persis"].mean())
kappa_unw = float(cohen_kappa_score(y_a, y_b, labels=LABEL_ORDER))
kappa_lin = float(cohen_kappa_score(y_a, y_b, labels=LABEL_ORDER, weights="linear"))
kappa_quad = float(cohen_kappa_score(y_a, y_b, labels=LABEL_ORDER, weights="quadratic"))
replan_kalibrasi = (abs(delta_anchor) > 0.12) or (kappa_unw < 0.50)

print("=== AUDIT KALIBRASI 20 JANGKAR (buta_t2 vs buta_opsi_a) ===")
print(f"n_jangkar       : {len(df_audit_anchor)}")
print(f"Rata skor OpsiA : {rata_oa:.4f}")
print(f"Rata skor T2    : {rata_t2:.4f}")
print(f"Delta (T2 - OA) : {delta_anchor:+.4f} (ambang |delta| <= 0.12)")
print(f"Sama persis     : {int(df_audit_anchor['sama_persis'].sum())}/20 ({pct_exact:.1%})")
print(f"Kappa unweighted: {kappa_unw:.4f} (ambang >= 0.50)")
print(f"Kappa linear    : {kappa_lin:.4f}")
print(f"Kappa quadratic : {kappa_quad:.4f}")
print(f"Trigger re-plan?: {replan_kalibrasi}")
print("\nMatriks konfusi jangkar (baris=OpsiA, kolom=Tahap2):")
print(pd.crosstab(df_audit_anchor["penilaian_opsi_a"], df_audit_anchor["penilaian_t2"]).reindex(index=LABEL_ORDER, columns=LABEL_ORDER, fill_value=0))
print("\nJangkar yang bergeser label:")
shifted = df_audit_anchor[df_audit_anchor["sama_persis"] == 0]
for _, sr in shifted.iterrows():
    print(f"  [{sr['id_t2']} / {sr['id_opsi_a']}] {sr['penilaian_opsi_a']} -> {sr['penilaian_t2']} | {sr['kalimat']}")
    print(f"     OA: {sr['catatan_opsi_a']}")
    print(f"     T2: {sr['catatan_t2']}")

# 3. Muat metadata & bangun kalimat_dinilai_t2_15ch.csv (206 kalimat unik Tahap 2)
meta_t2 = json.loads((BASE / "meta_t2_15ch.json").read_text(encoding="utf-8"))
meta_oa = json.loads((OPSI_A_BASE / "meta_15ch_opsi_a.json").read_text(encoding="utf-8"))

T2_VARIANTS = ["v6_atomik_beam0", "v6_atomik_v1rerank"]
meta_lookup_t2: dict[tuple[str, str], dict] = {}
for vname in T2_VARIANTS:
    for c in REM15:
        for item in meta_t2["variants"][vname][c]:
            k = (c, item["kalimat"])
            if k not in meta_lookup_t2:
                meta_lookup_t2[k] = item
            else:
                assert abs(meta_lookup_t2[k]["v1_comb"] - item["v1_comb"]) < 1e-6

rows_t2_full = []
for _, r in df_t2.iterrows():
    key = (r["chapter"], r["kalimat"])
    srcs = set(r["sumber"].split(";"))
    m = meta_lookup_t2[key]
    kal = r["kalimat"]
    rows_t2_full.append(
        {
            "id": r["id"],
            "chapter": r["chapter"],
            "sumber": r["sumber"],
            "in_beam0": int("v6_atomik_beam0" in srcs),
            "in_v1rerank": int("v6_atomik_v1rerank" in srcs),
            "kalimat": kal,
            "penilaian": r["penilaian"],
            "skor": float(r["skor"]),
            "jenis": r["jenis"],
            "catatan": r["catatan"],
            "lolos_v5": bool(m["lolos_v5"]),
            "alasan_v5": m["alasan_v5"],
            "verif_any": bool(m["verif_any"]),
            "verif_all": bool(m["verif_all"]),
            "is_single": bool(m["is_single"]),
            "is_compound": is_compound_sent(kal),
            "has_pronoun": bool(_VA.RE_PRONOUN.search(kal)),
            "has_short_alias": bool(_VA.RE_SHORT_ALIAS.search(kal.replace("수원역", "역사앞").replace("기량껏", "최선껏"))),
            "v1_ch": float(m["v1_ch"]),
            "v1_cl": float(m["v1_cl"]),
            "v1_unit": float(m["v1_unit"]),
            "v1_comb": float(m["v1_comb"]),
        }
    )

df_t2_full = pd.DataFrame(rows_t2_full)
df_t2_full.to_csv(BUTA / "kalimat_dinilai_t2_15ch.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
print(f"\nDisimpan kalimat_dinilai_t2_15ch.csv: {len(df_t2_full)} kalimat unik Tahap 2 di {len(REM15)} chapter.")

score_lookup_t2 = df_t2_full.set_index(["chapter", "kalimat"])[
    ["id", "penilaian", "skor", "jenis", "catatan"]
].to_dict("index")
score_lookup_oa = df_oa.set_index(["chapter", "kalimat"])[
    ["id", "penilaian", "skor", "jenis", "catatan"]
].to_dict("index")

# 4. Konfigurasi evaluasi rem15 (Control v3 vs Tahap 2 beam0 & v1rerank)
def select_items(vname: str, gname: str, items: list[dict]) -> list[dict]:
    if vname == "control_v3_rerank":
        if gname == "semua":
            return list(items)
        valid = [x for x in items if x["lolos_final"]]
        if gname == "+ v1(0.97)+fb2":
            kept = [x for x in valid if x["v1_ch"] >= 0.97]
            if len(kept) < 2 and len(valid) > len(kept):
                top_set = {x["kalimat"] for x in sorted(valid, key=lambda z: z["v1_comb"], reverse=True)[:2]}
                kept = [x for x in valid if (x in kept) or (x["kalimat"] in top_set)]
            return kept
        if gname == "+ rag_strict":
            return [x for x in valid if x["verif_any"] and x["v1_cl"] >= 0.97 and x["v2e_cl"] >= 0.80]
    elif vname in ("v6_atomik_beam0", "v6_atomik_v1rerank"):
        if gname == "semua":
            return list(items)
        valid = [x for x in items if x["lolos_v5"]]
        if gname == "+ v5":
            return valid
        if gname == "+ v5+v1(0.96)":
            return [x for x in valid if x["v1_ch"] >= 0.96]
        if gname == "+ v5+v1(0.97)+fb2":
            kept = [x for x in valid if x["v1_ch"] >= 0.97]
            if len(kept) < 2 and len(valid) > len(kept):
                top_set = {x["kalimat"] for x in sorted(valid, key=lambda z: z["v1_comb"], reverse=True)[:2]}
                kept = [x for x in valid if (x in kept) or (x["kalimat"] in top_set)]
            return kept
        if gname == "+ v5+v1_unit(0.96)+verif":
            return [x for x in valid if x["verif_any"] and x["v1_unit"] >= 0.96]
        if gname == "+ v5+v1_cl(0.97)+verif":
            return [x for x in valid if x["verif_any"] and x["v1_cl"] >= 0.97]
    raise ValueError((vname, gname))


CONFIGS = [
    ("control_v3_rerank", "semua"),
    ("control_v3_rerank", "+ v1(0.97)+fb2"),
    ("control_v3_rerank", "+ rag_strict"),
    ("v6_atomik_beam0", "semua"),
    ("v6_atomik_beam0", "+ v5"),
    ("v6_atomik_beam0", "+ v5+v1(0.96)"),
    ("v6_atomik_beam0", "+ v5+v1(0.97)+fb2"),
    ("v6_atomik_beam0", "+ v5+v1_unit(0.96)+verif"),
    ("v6_atomik_beam0", "+ v5+v1_cl(0.97)+verif"),
    ("v6_atomik_v1rerank", "semua"),
    ("v6_atomik_v1rerank", "+ v5"),
    ("v6_atomik_v1rerank", "+ v5+v1(0.96)"),
    ("v6_atomik_v1rerank", "+ v5+v1(0.97)+fb2"),
    ("v6_atomik_v1rerank", "+ v5+v1_unit(0.96)+verif"),
    ("v6_atomik_v1rerank", "+ v5+v1_cl(0.97)+verif"),
]

rng_moe = np.random.default_rng(20261127)
BOOT_CH_IDX = rng_moe.integers(0, len(REM15), size=(5000, len(REM15)))


def build_cfg_df(vname: str, gname: str) -> pd.DataFrame:
    is_ctrl = vname == "control_v3_rerank"
    meta_src = meta_oa if is_ctrl else meta_t2
    sc_src = score_lookup_oa if is_ctrl else score_lookup_t2
    rows = []
    for c in REM15:
        kept = select_items(vname, gname, meta_src["variants"][vname][c])
        for x in kept:
            sc = sc_src[(c, x["kalimat"])]
            kal = x["kalimat"]
            rows.append(
                {
                    "chapter": c,
                    "kalimat": kal,
                    "penilaian": sc["penilaian"],
                    "skor": sc["skor"],
                    "jenis": sc["jenis"],
                    "verif_any": bool(x["verif_any"]),
                    "verif_all": bool(x["verif_all"]),
                    "is_single": bool(x["is_single"]),
                    "is_compound": is_compound_sent(kal),
                    "has_short_alias": bool(_VA.RE_SHORT_ALIAS.search(kal.replace("수원역", "역사앞").replace("기량껏", "최선껏"))),
                    "v1_ch": float(x["v1_ch"]),
                    "v1_cl": float(x["v1_cl"]),
                    "v1_unit": float(x["v1_unit"]),
                }
            )
    return pd.DataFrame(rows)


def cluster_boot_moe(df_cfg: pd.DataFrame) -> dict:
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
            "compound_pct": float(df_c["is_compound"].mean()),
            "short_alias_pct": float(df_c["has_short_alias"].mean()),
        }
    )

df_main = pd.DataFrame(main_rows)
df_main.round(4).to_csv(BASE / "hasil_tahap2_15ch.csv", index=False, encoding="utf-8-sig")

# Pastikan control_v3_rerank identik persis dengan hasil_opsi_a_15ch.csv
df_ctrl_ref = pd.read_csv(OPSI_A_BASE / "hasil_opsi_a_15ch.csv", encoding="utf-8-sig")
for saring_chk in ["semua", "+ v1(0.97)+fb2", "+ rag_strict"]:
    r_new = df_main[(df_main["metode"] == "control_v3_rerank") & (df_main["saring"] == saring_chk)].iloc[0]
    r_ref = df_ctrl_ref[(df_ctrl_ref["metode"] == "control_v3_rerank") & (df_ctrl_ref["saring"] == saring_chk)].iloc[0]
    assert int(r_new["n"]) == int(r_ref["n"])
    assert abs(float(r_new["skor_fakta"]) - float(r_ref["skor_fakta"])) < 1e-4
    assert abs(float(r_new["skor_fakta_ch"]) - float(r_ref["skor_fakta_ch"])) < 1e-4

print("\n=== TABEL UTAMA rem15: CONTROL v3 vs TAHAP 2 (v6_atomik_beam0 & v6_atomik_v1rerank) ===")
cols_show = [
    "metode", "saring", "n", "kal_per_ch", "zero_ch", "skor_fakta", "moe95_micro_boot",
    "skor_fakta_ch", "moe95_macro_t", "benar_per_ch", "benar_pct", "sebagian_pct",
    "salah_pct", "tokoh_tertukar_pct", "nama_tidak_dikenal_pct", "compound_pct",
]
print(df_main[cols_show].round(4).to_string(index=False))

# 5. Diagnostik stratum out-of-sample (206 kalimat unik Tahap 2) & efek beam rerank
print("\n=== DIAGNOSTIK STRATUM (206 KALIMAT UNIK TAHAP 2 rem15) ===")
for name, sub in [
    ("Semua unik T2", df_t2_full),
    ("beam0", df_t2_full[df_t2_full["in_beam0"] == 1]),
    ("v1rerank", df_t2_full[df_t2_full["in_v1rerank"] == 1]),
    ("lolos_v5=True", df_t2_full[df_t2_full["lolos_v5"]]),
    ("lolos_v5=False", df_t2_full[~df_t2_full["lolos_v5"]]),
    ("is_compound=True", df_t2_full[df_t2_full["is_compound"]]),
    ("is_compound=False", df_t2_full[~df_t2_full["is_compound"]]),
    ("verif=(True, True) (lolos_v5)", df_t2_full[df_t2_full["lolos_v5"] & df_t2_full["verif_any"] & df_t2_full["verif_all"]]),
    ("verif=(True, False) (lolos_v5)", df_t2_full[df_t2_full["lolos_v5"] & df_t2_full["verif_any"] & ~df_t2_full["verif_all"]]),
    ("verif=(False, False) (lolos_v5)", df_t2_full[df_t2_full["lolos_v5"] & ~df_t2_full["verif_any"]]),
]:
    if len(sub) == 0:
        continue
    print(
        f"  {name:32s}: n={len(sub):3d} | skor={sub['skor'].mean():.3f} | "
        f"Benar={(sub['penilaian']=='Benar').mean():.3f} | Salah={(sub['penilaian']=='Salah').mean():.3f} | "
        f"Tokoh={(sub['jenis']=='Tokoh tertukar').mean():.3f}"
    )

print("\nAlasan penolakan PenyaringV5 pada 206 kalimat Tahap 2:")
rej = df_t2_full[~df_t2_full["lolos_v5"]]
for _, rr in rej.iterrows():
    print(f"  [{rr['id']}] alasan={rr['alasan_v5']} | nilai={rr['penilaian']} ({rr['jenis']}) | {rr['kalimat']}")

# 6. Uji statistik berpasangan per chapter (n_ch <= 15, Wilcoxon + Bootstrap 5000 + Holm-Bonferroni)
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
    ("t2_vs_control", ("v6_atomik_beam0", "semua"), ("control_v3_rerank", "semua")),
    ("t2_vs_control", ("v6_atomik_v1rerank", "semua"), ("control_v3_rerank", "semua")),
    ("t2_vs_control", ("v6_atomik_beam0", "+ v5+v1(0.97)+fb2"), ("control_v3_rerank", "+ v1(0.97)+fb2")),
    ("t2_vs_control", ("v6_atomik_v1rerank", "+ v5+v1(0.97)+fb2"), ("control_v3_rerank", "+ v1(0.97)+fb2")),
    ("t2_vs_control", ("v6_atomik_beam0", "+ v5+v1_unit(0.96)+verif"), ("control_v3_rerank", "+ rag_strict")),
    ("t2_vs_control", ("v6_atomik_v1rerank", "+ v5+v1_unit(0.96)+verif"), ("control_v3_rerank", "+ rag_strict")),
    ("t2_vs_control", ("v6_atomik_beam0", "+ v5+v1_cl(0.97)+verif"), ("control_v3_rerank", "+ rag_strict")),
    ("t2_vs_control", ("v6_atomik_v1rerank", "+ v5+v1_cl(0.97)+verif"), ("control_v3_rerank", "+ rag_strict")),
    ("t2_vs_control", ("v6_atomik_v1rerank", "+ v5+v1_cl(0.97)+verif"), ("control_v3_rerank", "+ v1(0.97)+fb2")),
    ("ablasi_t2", ("v6_atomik_v1rerank", "semua"), ("v6_atomik_beam0", "semua")),
    ("ablasi_t2", ("v6_atomik_v1rerank", "+ v5+v1(0.97)+fb2"), ("v6_atomik_beam0", "+ v5+v1(0.97)+fb2")),
    ("ablasi_t2", ("v6_atomik_v1rerank", "+ v5"), ("v6_atomik_v1rerank", "semua")),
    ("ablasi_t2", ("v6_atomik_v1rerank", "+ v5+v1(0.97)+fb2"), ("v6_atomik_v1rerank", "+ v5")),
    ("ablasi_t2", ("v6_atomik_v1rerank", "+ v5+v1_unit(0.96)+verif"), ("v6_atomik_v1rerank", "+ v5+v1(0.97)+fb2")),
    ("ablasi_t2", ("v6_atomik_v1rerank", "+ v5+v1_cl(0.97)+verif"), ("v6_atomik_v1rerank", "+ v5+v1(0.97)+fb2")),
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
df_stat.round(4).to_csv(BASE / "uji_statistik_tahap2.csv", index=False, encoding="utf-8-sig")

print("\n=== UJI STATISTIK BERPASANGAN PER CHAPTER (WILCOXON + BOOTSTRAP 5000 + HOLM) ===")
print(df_stat.round(4).to_string(index=False))

# 7. Evaluasi ROC-AUC & PR-AUC Verifikator Manhwa-NLI v1 pada output atomik baru
def fast_auc(y_bin: np.ndarray, sc: np.ndarray) -> float:
    n1 = int(y_bin.sum())
    n0 = len(y_bin) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(sc, method="average")
    u1 = float(r[y_bin == 1].sum()) - n1 * (n1 + 1) / 2.0
    return u1 / (n1 * n0)


for df_x in [df_t2_full, df_oa]:
    df_x["y_benar"] = (df_x["penilaian"] == "Benar").astype(int)
    df_x["y_non_salah"] = (df_x["skor"] >= 0.5).astype(int)
    for col_b in ["lolos_v5", "verif_any", "verif_all", "is_single"]:
        df_x[f"{col_b}_num"] = df_x[col_b].astype(float)

VERIF_COLS = [
    "lolos_v5_num",
    "verif_any_num",
    "verif_all_num",
    "is_single_num",
    "v1_ch",
    "v1_cl",
    "v1_unit",
    "v1_comb",
]

assert abs(fast_auc(df_t2_full["y_benar"].values, df_t2_full["v1_cl"].values) - roc_auc_score(df_t2_full["y_benar"].values, df_t2_full["v1_cl"].values)) < 1e-12

rng_auc = np.random.default_rng(42)
auc_rows = []
for sname, sdf in [
    ("t2_semua_206", df_t2_full),
    ("t2_lolos_v5", df_t2_full[df_t2_full["lolos_v5"]]),
    ("t2_beam0", df_t2_full[df_t2_full["in_beam0"] == 1]),
    ("t2_v1rerank", df_t2_full[df_t2_full["in_v1rerank"] == 1]),
    ("ctrl_v3_102", df_oa[df_oa["in_control"] == 1]),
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
                    "rata_pos": float(sc[y == 1].mean()) if (y == 1).any() else np.nan,
                    "rata_neg": float(sc[y == 0].mean()) if (y == 0).any() else np.nan,
                }
            )

df_auc = pd.DataFrame(auc_rows)
df_auc.round(4).to_csv(BASE / "auc_v1_tahap2.csv", index=False, encoding="utf-8-sig")

print("\n=== ROC-AUC & PR-AUC VERIFIKATOR v1 PADA OUTPUT ATOMIK BARU (t2_semua_206 & ctrl_v3_102) ===")
print(df_auc[df_auc["subset"].isin(["t2_semua_206", "t2_lolos_v5", "ctrl_v3_102"])].round(4).to_string(index=False))

print("\n=== UJI SELISIH ROC-AUC v1 PADA 206 KALIMAT TAHAP 2 (bootstrap 5000) ===")
bs_idx_all = np.random.default_rng(123).integers(0, len(df_t2_full), size=(5000, len(df_t2_full)))
for tcol, tname in [("y_benar", "Benar"), ("y_non_salah", "Non-Salah")]:
    y = df_t2_full[tcol].values
    print(f"Target={tname} (n={len(y)}, pos={y.sum()}):")
    for va, vb in [("v1_cl", "v1_ch"), ("v1_unit", "v1_ch"), ("v1_comb", "v1_ch"), ("v1_unit", "v1_cl")]:
        sa = df_t2_full[va].values
        sb = df_t2_full[vb].values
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

# 8. Inspeksi berdampingan ch173 (target pemicu Gated Story RAG)
print("\n=== PERBANDINGAN BERDAMPINGAN ch173 (CONTROL v3 vs TAHAP 2) ===")
rows_173 = []
for vname, gname in [
    ("control_v3_rerank", "semua"),
    ("control_v3_rerank", "+ v1(0.97)+fb2"),
    ("control_v3_rerank", "+ rag_strict"),
    ("v6_atomik_beam0", "semua"),
    ("v6_atomik_beam0", "+ v5+v1(0.97)+fb2"),
    ("v6_atomik_v1rerank", "semua"),
    ("v6_atomik_v1rerank", "+ v5+v1(0.97)+fb2"),
    ("v6_atomik_v1rerank", "+ v5+v1_unit(0.96)+verif"),
    ("v6_atomik_v1rerank", "+ v5+v1_cl(0.97)+verif"),
]:
    is_ctrl = vname == "control_v3_rerank"
    items_k = select_items(vname, gname, (meta_oa if is_ctrl else meta_t2)["variants"][vname]["ch173"])
    sc_src = score_lookup_oa if is_ctrl else score_lookup_t2
    print(f"\n[{vname} | {gname}] ({len(items_k)} kalimat):")
    if not items_k:
        print("  (kosong / 0 kalimat lolos)")
    for x in items_k:
        sc = sc_src[("ch173", x["kalimat"])]
        tag = f"{sc['id']}:{sc['penilaian']}" + (f"/{sc['jenis']}" if sc["jenis"] else "")
        print(
            f"  - [{tag}] (v5={x['lolos_v5']}, va={x['verif_any']}, vall={x['verif_all']}, "
            f"v1ch={x['v1_ch']:.3f}, v1cl={x['v1_cl']:.3f}, v1u={x['v1_unit']:.3f}) | {x['kalimat']}"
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
                "v1_ch": x["v1_ch"],
                "v1_cl": x["v1_cl"],
                "v1_unit": x["v1_unit"],
                "v1_comb": x["v1_comb"],
                "kalimat": x["kalimat"],
                "catatan": sc["catatan"],
            }
        )

pd.DataFrame(rows_173).round(4).to_csv(BASE / "perbandingan_ch173_t2.csv", index=False, encoding="utf-8-sig")
print("\nSELESAI analisis_tahap2.py!")
