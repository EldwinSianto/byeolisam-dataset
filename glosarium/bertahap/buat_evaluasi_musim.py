"""buat_evaluasi_musim.py — Membuat perbandingan & lembar evaluasi Musim 1 (tokoh lama <= ch144)
vs Musim 2 (tokoh baru >= ch145) serta uji ekuivalensi kausal anti-spoiler.
"""
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(__file__).resolve().parent
ROOT = BASE.parent.parent
os.chdir(ROOT)

import pandas as pd


def main():
    dialog = pd.read_csv("data/dialog.csv", usecols=["chapter", "pembicara"], encoding="utf-8-sig")
    debut_map = dialog.groupby("pembicara")["chapter"].min().to_dict()

    rel = pd.read_csv(BASE / "relasi_sosial_dua_arah.csv", encoding="utf-8-sig")
    hist = pd.read_csv(BASE / "riwayat_sikap_bertahap.csv", encoding="utf-8-sig")
    tl_full = pd.read_csv(BASE / "linimasa_chapter.csv", encoding="utf-8-sig")
    nick = pd.read_csv(BASE / "julukan_otomatis_bertahap.csv", encoding="utf-8-sig")

    # Bukti kutipan terbaru untuk setiap pasangan tak berarah
    latest_ev = {}
    for r in hist.itertuples():
        u = tuple(sorted([r.pembicara, r.target]))
        b = str(r.bukti_ch_ini).strip()
        if b and b != "-" and b != "nan":
            latest_ev[u] = f"[{r.chapter}, {r.pembicara_romawi} -> {r.target_romawi}] {b[:110]}"

    rel["debut_1"] = rel["tokoh_1"].map(lambda x: debut_map.get(x, "?"))
    rel["debut_2"] = rel["tokoh_2"].map(lambda x: debut_map.get(x, "?"))
    rel["kelompok"] = rel.apply(
        lambda r: "Musim 2 (tokoh baru >= ch145)"
        if (r["debut_1"] >= "ch145" or r["debut_2"] >= "ch145")
        else "Musim 1 (tokoh lama <= ch144)",
        axis=1,
    )
    rel["contoh_bukti"] = rel.apply(
        lambda r: latest_ev.get(tuple(sorted([r["tokoh_1"], r["tokoh_2"]])), "-"),
        axis=1,
    )

    m1 = rel[rel["kelompok"] == "Musim 1 (tokoh lama <= ch144)"].copy()
    m2 = rel[rel["kelompok"] == "Musim 2 (tokoh baru >= ch145)"].copy()

    # Pilih Top 25 M1 + seluruh relasi non-sebaya M1 + seluruh M2 ke lembar evaluasi
    peer_set = {"Teman / Kenalan Sebaya", "Sahabat Dekat", "Rival / Konflik"}
    m1_top25 = m1.head(25)
    m1_spec = m1[~m1["status_relasi_akhir"].isin(peer_set)]
    m1_eval = pd.concat([m1_top25, m1_spec]).drop_duplicates(subset=["tokoh_1", "tokoh_2"]).sort_values("total_teks_dua_arah", ascending=False)
    eval_df = pd.concat([m1_eval, m2], ignore_index=True)

    cols = [
        "kelompok",
        "tokoh_1",
        "tokoh_1_romawi",
        "debut_1",
        "tokoh_2",
        "tokoh_2_romawi",
        "debut_2",
        "total_teks_dua_arah",
        "status_relasi_akhir",
        "riwayat_perubahan_status",
        "sikap_1_ke_2",
        "sikap_2_ke_1",
        "contoh_bukti",
    ]
    eval_df = eval_df[cols].copy()
    eval_df["penilaian_manusia"] = ""
    eval_df["catatan_manusia"] = ""
    eval_path = BASE / "lembar_evaluasi_musim1_vs_musim2.csv"
    eval_df.to_csv(eval_path, index=False, encoding="utf-8-sig")

    # Uji Ekuivalensi Kausal Anti-Spoiler: penuh <= ch035 vs cuplikan_ch035
    tl35 = pd.read_csv(BASE / "cuplikan_ch035/linimasa_chapter.csv", encoding="utf-8-sig")
    hist35 = pd.read_csv(BASE / "cuplikan_ch035/riwayat_sikap_bertahap.csv", encoding="utf-8-sig")
    tl_full_35 = tl_full[tl_full["chapter"] <= "ch035"].reset_index(drop=True)
    hist_full_35 = hist[hist["chapter"] <= "ch035"].reset_index(drop=True)

    tl_cols_cmp = [c for c in tl35.columns if c in tl_full_35.columns]
    tl_match = bool(tl35[tl_cols_cmp].fillna("").equals(tl_full_35[tl_cols_cmp].fillna("")))

    # Samakan urutan key untuk riwayat_sikap_bertahap
    key_cols = ["chapter", "pembicara", "target"]
    m_hist = hist_full_35.merge(
        hist35,
        on=key_cols,
        how="outer",
        suffixes=("_penuh", "_potong"),
        indicator=True,
    )
    n_both = int((m_hist["_merge"] == "both").sum())
    n_tot_union = int(len(m_hist))
    same_sikap = int((m_hist["sikap_terkini_penuh"] == m_hist["sikap_terkini_potong"]).sum())
    same_rel = int((m_hist["status_relasi_sosial_penuh"] == m_hist["status_relasi_sosial_potong"]).sum())

    # Ringkasan distribusi kategori Musim 1 vs Musim 2
    def bucket(st: str) -> str:
        if st.startswith("Orang Tua") or st.startswith("Suami"):
            return "Keluarga (Orang Tua - Anak)"
        if st.startswith("Kakak-Adik"):
            return "Kakak-Adik Kandung"
        if st == "Berpacaran (Pasangan)":
            return "Berpacaran (Pasangan)"
        if st == "Mantan Pacar":
            return "Mantan Pacar"
        if st.startswith("Gebetan") or st.startswith("Saling"):
            return "Gebetan / Pendekatan"
        if st.startswith("Senior"):
            return "Senior - Junior"
        return st

    m1_dist = m1["status_relasi_akhir"].map(bucket).value_counts()
    m2_dist = m2["status_relasi_akhir"].map(bucket).value_counts()
    all_cats = sorted(set(m1_dist.index) | set(m2_dist.index))

    lines = [
        "# Evaluasi Uji Pisah Musim (`Musim 1` Tokoh Lama vs `Musim 2` Tokoh Baru)",
        "",
        "Tujuan berkas ini adalah menguji konsistensi aturan deteksi relasi sosial & glosarium **tanpa kamus bawaan**:",
        f"- **Kelompok Musim 1 (`<= ch144`):** **`{len(m1)}` pasangan** di mana kedua tokoh sudah muncul pada Musim 1.",
        f"- **Kelompok Musim 2 (`>= ch145`, simulasi tokoh baru tak terlihat):** **`{len(m2)}` pasangan** yang melibatkan tokoh yang baru debut pada Musim 2 (`An Sihu`, `Ma Hangyeol`, `Woo Beomjun`, `Han Seongok`, `Song Sena`, `Kwon Hyeokju`, `Kim Daseul`, `Lim Jiae`, `Jo Yeongsu`, dll.).",
        "",
        "## 1. Perbandingan Distribusi Kategori Relasi (`Musim 1` vs `Musim 2`)",
        "| Kategori Relasi | Musim 1 (Jumlah & %) | Musim 2 Tokoh Baru (Jumlah & %) |",
        "|---|---:|---:|",
    ]
    for cat in all_cats:
        c1 = int(m1_dist.get(cat, 0))
        c2 = int(m2_dist.get(cat, 0))
        p1 = 100.0 * c1 / max(1, len(m1))
        p2 = 100.0 * c2 / max(1, len(m2))
        lines.append(f"| {cat} | {c1} ({p1:.1f}%) | {c2} ({p2:.1f}%) |")

    lines += [
        "",
        "## 2. Uji Ekuivalensi Kausal Anti-Spoiler (`ch001..ch035` Penuh vs `--sampai ch035`)",
        f"- **Kesamaan identik `linimasa_chapter.csv` (`35` baris awal):** `{'100% IDENTIK' if tl_match else 'ADA SELISIH'}`",
        f"- **Kesamaan baris `riwayat_sikap_bertahap.csv` (`<= ch035`):** `{n_both}/{n_tot_union}` pasangan-chapter cocok tepat ({100.0*n_both/max(1,n_tot_union):.1f}%)",
        f"- **Kesamaan label `sikap_terkini`:** `{same_sikap}/{n_tot_union}` ({100.0*same_sikap/max(1,n_tot_union):.1f}%)",
        f"- **Kesamaan label `status_relasi_sosial`:** `{same_rel}/{n_tot_union}` ({100.0*same_rel/max(1,n_tot_union):.1f}%)",
        "",
        f"## 3. Seluruh Pasangan Tokoh Baru Musim 2 (`{len(m2)}` Pasangan)",
        "| Tokoh 1 (Debut) | Tokoh 2 (Debut) | Teks | Status Relasi Akhir | Sikap `1 -> 2` | Sikap `2 -> 1` |",
        "|---|---|---:|---|---|---|",
    ]
    for r in m2.itertuples():
        lines.append(
            f"| **{r.tokoh_1_romawi}** (`{r.debut_1}`) | **{r.tokoh_2_romawi}** (`{r.debut_2}`) | {r.total_teks_dua_arah} | "
            f"**{r.status_relasi_akhir}** | {r.sikap_1_ke_2} | {r.sikap_2_ke_1} |"
        )

    lines += [
        "",
        "## 4. 25 Pasangan Teratas Tokoh Musim 1",
        "| Tokoh 1 (Debut) | Tokoh 2 (Debut) | Teks | Status Relasi Akhir | Sikap `1 -> 2` | Sikap `2 -> 1` |",
        "|---|---|---:|---|---|---|",
    ]
    for r in m1.head(25).itertuples():
        lines.append(
            f"| **{r.tokoh_1_romawi}** (`{r.debut_1}`) | **{r.tokoh_2_romawi}** (`{r.debut_2}`) | {r.total_teks_dua_arah} | "
            f"**{r.status_relasi_akhir}** | {r.sikap_1_ke_2} | {r.sikap_2_ke_1} |"
        )

    lines += [
        "",
        "## 5. Cara Mengisi Lembar Audit Manual",
        f"Buka [lembar_evaluasi_musim1_vs_musim2.csv](lembar_evaluasi_musim1_vs_musim2.csv) (`{len(eval_df)}` baris), lalu isi kolom `penilaian_manusia` dengan:",
        "- `B` = Benar",
        "- `T` = Jenis relasi benar tapi terlalu lambat / sempat keliru",
        "- `S` = Salah",
    ]
    (BASE / "ringkasan_evaluasi_musim1_vs_musim2.md").write_text("\n".join(lines), encoding="utf-8")

    print(
        f"Selesai: Musim 1={len(m1)} pasangan, Musim 2={len(m2)} pasangan | "
        f"Lembar audit={len(eval_df)} baris -> {eval_path.name}"
    )
    print(
        f"Uji kausal <=ch035: linimasa={'IDENTIK' if tl_match else 'BEDA'}, "
        f"riwayat={n_both}/{n_tot_union}, sikap={same_sikap}/{n_tot_union}, relasi={same_rel}/{n_tot_union}"
    )


if __name__ == "__main__":
    main()
