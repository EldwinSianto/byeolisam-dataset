"""paket_memori_nonllm.py — Membangun paket memori anti-spoiler (100% Non-LLM):
gabungan ringkasan v3 (`t5_bc_s0` + `PenyaringV3` + `manhwa_nli_s0`) untuk beberapa chapter
terakhir sebelum target DAN glosarium bertahap kausal (`snapshot_chNNN.json`).

Contoh pemakaian:
  python paket_memori_nonllm.py --target ch173 --prev 3
"""
import argparse
import gc
import json
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluasi_manusia" / "uji_latih_terbaik_v3"))

import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedTokenizerFast,
)

import adegan
from util_v3 import (
    KB_MODEL,
    SPLIT,
    PenyaringV3,
    batch_manhwa_nli,
    bersih_gabung_v3_lines,
    bersihkan_kalimat_keluaran,
    make_premise,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EOS = 1


def main():
    ap = argparse.ArgumentParser(description="Buat paket memori Non-LLM (ringkasan v3 + glosarium kausal) sebelum chapter target.")
    ap.add_argument("--target", default="ch173", help="Chapter target yang akan diterjemahkan (bebas spoiler dari chapter ini).")
    ap.add_argument("--prev", type=int, default=3, help="Jumlah chapter sebelum target yang diringkas.")
    ap.add_argument("--snapshot", default="", help="Path opsional ke snapshot_chNNN.json.")
    ap.add_argument("--out", default="", help="Path opsional JSON keluaran.")
    args = ap.parse_args()

    df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan").reset_index(drop=True)
    df["teks"] = df["teks"].astype(str).str.replace("\n", " ")

    all_chs = sorted(df["chapter"].unique())
    prev_chs = [c for c in all_chs if c < args.target][-args.prev :]
    if not prev_chs:
        raise ValueError(f"Tidak ada chapter sebelum {args.target}")
    cutoff_ch = prev_chs[-1]

    snap_path = Path(args.snapshot) if args.snapshot else Path(f"glosarium/bertahap/contoh_snapshot/snapshot_{cutoff_ch}.json")
    if not snap_path.exists():
        raise FileNotFoundError(f"Snapshot {snap_path} belum ada; jalankan dulu `python glosarium_bertahap.py --sampai {cutoff_ch}`.")
    out_path = Path(args.out) if args.out else Path(f"glosarium/bertahap/paket_memori_sebelum_{args.target}.json")

    print(f"1) Menyiapkan unit adegan untuk {prev_chs} (target={args.target}, cutoff={cutoff_ch})...", flush=True)
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(KB_MODEL, "tokenizer.json"))
    units_by_ch = {}
    for c in prev_chs:
        U = adegan.unit_chapter(df[df["chapter"] == c], tok_seg)
        units_by_ch[c] = [{"lines": bersih_gabung_v3_lines(u), "sents": []} for u in U]

    print("2) Membangkitkan ringkasan beam-0 v3 menggunakan model/t5_bc_s0 (Non-LLM 275M)...", flush=True)
    mod_t5 = Path("model/t5_bc_s0")
    tok_b = PreTrainedTokenizerFast(
        tokenizer_file=str(mod_t5 / "tokenizer.json"), eos_token="</s>", pad_token="<pad>", unk_token="<unk>"
    )
    mdl_b = AutoModelForSeq2SeqLM.from_pretrained(mod_t5).to(DEV).eval()
    mdl_b.config.use_cache = True
    for c in prev_chs:
        for item in units_by_ch[c]:
            x_txt = "\n".join(item["lines"])
            ids = torch.tensor([[i for i in tok_b(x_txt)["input_ids"] if i != EOS][:999] + [EOS]], device=DEV)
            with torch.no_grad():
                g = mdl_b.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    num_beams=6,
                    num_return_sequences=1,
                    max_length=128,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
            dec_txt = tok_b.decode(g[0], skip_special_tokens=False).replace("<pad>", "").replace("</s>", "").strip()
            item["sents"] = [bersihkan_kalimat_keluaran(s) for s in SPLIT(dec_txt) if bersihkan_kalimat_keluaran(s)]
    del mdl_b
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("3) Menyaring fakta dengan PenyaringV3 & model/manhwa_nli_s0 (Non-LLM 110M)...", flush=True)
    st = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS", device=DEV, local_files_only=True)
    enc = lambda t: st.encode(list(t), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    past_speakers = df[df["chapter"] <= cutoff_ch]["pembicara"].dropna().astype(str).unique().tolist()
    pv3 = PenyaringV3(past_speakers, enc)

    mod_mnli = Path("model/manhwa_nli_s0")
    mnli_tok = AutoTokenizer.from_pretrained(mod_mnli, local_files_only=True)
    mnli_mdl = AutoModelForSequenceClassification.from_pretrained(mod_mnli, local_files_only=True).to(DEV).eval()

    summaries = []
    for c in prev_chs:
        d_ch = df[df["chapter"] == c]
        ch_ctx = pv3.prepare_chapter(d_ch)
        ch_lines = [ln for u in units_by_ch[c] for ln in u["lines"]]
        E_ch = enc(ch_lines) if ch_lines else None

        ordered_cands = []
        seen_s = set()
        for u in units_by_ch[c]:
            for s in u["sents"]:
                if s not in seen_s:
                    seen_s.add(s)
                    ordered_cands.append(s)

        if ordered_cands and E_ch is not None:
            prems = [make_premise(s, ch_lines, E_ch, enc, top_k=8) for s in ordered_cands]
            pfs = batch_manhwa_nli(prems, ordered_cands, mnli_tok, mnli_mdl, DEV)
        else:
            pfs = [0.0] * len(ordered_cands)

        scored = []
        for idx_s, (s, pf) in enumerate(zip(ordered_cands, pfs)):
            lo, alasan, verif = pv3.cek_satu(s, ch_ctx)
            scored.append({"idx": idx_s, "teks": s, "pf_ch": float(pf), "lolos_v3": lo, "alasan": alasan})

        picked = [x for x in scored if x["lolos_v3"] and x["pf_ch"] >= 0.96]
        mode_pick = "mnli>=0.96"
        if not picked:
            v3_ok = sorted([x for x in scored if x["lolos_v3"]], key=lambda x: -x["pf_ch"])[:2]
            picked = sorted(v3_ok, key=lambda x: x["idx"])
            mode_pick = "fb2_v3"
        if not picked and scored:
            picked = sorted(scored, key=lambda x: -x["pf_ch"])[:1]
            mode_pick = "fb1_any"

        summaries.append(
            {
                "chapter": c,
                "mode": mode_pick,
                "kalimat": [{"teks": x["teks"], "pf_ch": round(x["pf_ch"], 4)} for x in picked],
            }
        )

    del mnli_mdl, st
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"4) Menggabungkan dengan snapshot kausal {snap_path}...", flush=True)
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    bundle = {
        "target_chapter": args.target,
        "cutoff_chapter": cutoff_ch,
        "ringkasan_sebelumnya": summaries,
        "julukan_terverifikasi": snap["nicks"],
        "tokoh": snap["chars"],
        "relasi_dua_arah": snap["bidirectional_relations"],
    }
    out_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Ringkasan Non-LLM Terpilih ===")
    for ch_obj in summaries:
        print(f"[{ch_obj['chapter']} | {ch_obj['mode']}]")
        for k_obj in ch_obj["kalimat"]:
            print(f"  - ({k_obj['pf_ch']:.3f}) {k_obj['teks']}")
    print(f"\nTersimpan paket memori gabungan -> {out_path}")


if __name__ == "__main__":
    main()
