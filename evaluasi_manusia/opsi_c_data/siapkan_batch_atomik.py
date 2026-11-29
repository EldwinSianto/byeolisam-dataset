"""siapkan_batch_atomik.py — Ekspor 33 batch JSON dari 806 unit adegan_latih dengan format dialog input_v6."""
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import pandas as pd
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast

import adegan


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_IV6 = _load_mod("_sb_iv6", Path(__file__).resolve().parent / "input_v6.py")

SCRATCH_BATCH = Path(r"C:\Users\user\.gemini\antigravity\brain\699d5335-6e37-4910-a949-4b79a6aa9446\scratch\opsi_c\batches")
SCRATCH_OUT = Path(r"C:\Users\user\.gemini\antigravity\brain\699d5335-6e37-4910-a949-4b79a6aa9446\scratch\opsi_c\out")
SCRATCH_BATCH.mkdir(parents=True, exist_ok=True)
SCRATCH_OUT.mkdir(parents=True, exist_ok=True)

MAX_DIALOG_CHARS = 2200


def trim_dialog(txt: str, max_chars: int = MAX_DIALOG_CHARS) -> str:
    if len(txt) <= max_chars:
        return txt
    lines = txt.splitlines()
    # Pertahankan baris header & baris awal/akhir agar konteks pembuka dan penutup tetap utuh
    head = lines[:1]
    body = lines[1:] if (lines and lines[0].startswith("[등장:")) else lines
    if not lines[0].startswith("[등장:"):
        head = []
    avail = max_chars - (len(head[0]) + 10 if head else 0)
    half = max(400, avail // 2 - 12)
    body_txt = "\n".join(body)
    if len(body_txt) <= avail:
        return txt
    kept = body_txt[:half].rstrip() + "\n...(potong tengah)...\n" + body_txt[-half:].lstrip()
    return "\n".join(head + [kept]) if head else kept


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    df_d = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan")
    ad_orig = pd.read_csv("acuan/adegan_latih.csv", encoding="utf-8-sig")
    tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(_IV6.KB_MODEL, "tokenizer.json"))

    items = []
    trimmed_cnt = 0
    for c, g in ad_orig.groupby("chapter", sort=False):
        U = adegan.unit_chapter(df_d[df_d["chapter"] == c], tok_seg)
        for r in g.itertuples():
            u = U[int(r.unit) - 1]
            assert (u.bubble_id.iloc[0], u.bubble_id.iloc[-1]) == (r.balon_awal, r.balon_akhir), (c, r.unit)
            d6 = _IV6.format_unit_v6(u, include_header=True)
            d6_trim = trim_dialog(d6)
            if len(d6_trim) < len(d6):
                trimmed_cnt += 1
            items.append(
                {
                    "key": f"{r.chapter}#{int(r.unit)}",
                    "chapter": str(r.chapter),
                    "unit": int(r.unit),
                    "balon_awal": str(r.balon_awal),
                    "balon_akhir": str(r.balon_akhir),
                    "n_balon": int(r.n_balon),
                    "ringkasan_lama": str(r.ringkasan_ko),
                    "dialog_v6": d6_trim,
                }
            )

    assert len(items) == 806, len(items)
    n_batches = 33
    q, rem = divmod(len(items), n_batches)
    pos = 0
    for b_idx in range(n_batches):
        sz = q + (1 if b_idx < rem else 0)
        chunk = items[pos : pos + sz]
        pos += sz
        out_p = SCRATCH_BATCH / f"batch_{b_idx:02d}.json"
        out_p.write_text(json.dumps(chunk, ensure_ascii=False, indent=2), encoding="utf-8")
    assert pos == len(items)
    print(f"Disimpan {n_batches} batch ke {SCRATCH_BATCH} (total {len(items)} unit; dipotong>{MAX_DIALOG_CHARS}ch={trimmed_cnt}).")


if __name__ == "__main__":
    main()
