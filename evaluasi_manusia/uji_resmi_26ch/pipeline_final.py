"""pipeline_final.py — Modul pipeline non-LLM terkunci untuk uji resmi 26 chapter (berbasis pemenang v3 + perbaikan deterministik v4)."""
import importlib.util
import os
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if not Path("data/tokoh.csv").exists():
    os.chdir(ROOT)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_U4 = _load_mod("_final_u4", ROOT / "evaluasi_manusia/uji_latih_terbaik_v4/util_v4.py")

KB_MODEL = _U4.KB_MODEL
T5_BASE_MODEL = _U4.T5_BASE_MODEL
NLI_ROBERTA_MODEL = _U4.NLI_ROBERTA_MODEL
SPLIT = _U4.SPLIT

bersih_gabung_final_lines = _U4.bersih_gabung_v4_lines
bersih_gabung_final = _U4.bersih_gabung_v4
bersihkan_kalimat_keluaran = _U4.bersihkan_kalimat_keluaran
split_clauses = _U4.split_clauses
salvage_clauses = _U4.salvage_clauses
make_premise_top8 = _U4.make_premise_top8
make_premise_window = _U4.make_premise_window
batch_nli_probs = _U4.batch_nli_probs
load_nli_temperature = _U4.load_nli_temperature

RE_NARR_ANY = re.compile(r"(?<![가-힣])내레이션(?:은|이)\s+")


class PenyaringFinal(_U4.PenyaringV4):
    """Penyaring linguistik & atribusi final: PenyaringV4 + cek '내레이션은/이' lintas klausa."""

    def cek_satu(self, s: str, ch_ctx: dict) -> tuple[bool, str, bool]:
        s_clean = bersihkan_kalimat_keluaran(s)
        lo, al, ver = super().cek_satu(s_clean, ch_ctx)
        if not lo:
            return lo, al, ver
        if RE_NARR_ANY.search(s_clean) and not _U4.RE_NARR_VERBS.search(s_clean):
            return False, "bad_narration_agent", False
        return True, "", ver


@torch.no_grad()
def batch_klue_zero_shot(prems: list[str], hyps: list[str], tok, mdl, dev: str, bs: int = 32) -> tuple[list[float], list[float]]:
    """Skor zero-shot KLUE-NLI (p_entail, p_contra) memakai id2label model secara dinamis."""
    if not hyps:
        return [], []
    id2lbl = {int(k): str(v).lower() for k, v in (getattr(mdl.config, "id2label", {}) or {}).items()}
    ent_idx = next((idx for idx, nm in id2lbl.items() if "entail" in nm), 0)
    con_idx = next((idx for idx, nm in id2lbl.items() if "contra" in nm), 2)
    mt = (getattr(mdl.config, "model_type", "") or "").lower()

    pe_all, pc_all = [], []
    for i in range(0, len(hyps), bs):
        inp = _U4.tokenize_nli_pairs(tok, prems[i : i + bs], hyps[i : i + bs], max_length=508, model_type=mt).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            logits = mdl(**inp).logits.float()
        pr = torch.softmax(logits, dim=-1).cpu().numpy()
        pe_all.extend(pr[:, ent_idx].tolist())
        pc_all.extend(pr[:, con_idx].tolist())
    return [float(x) for x in pe_all], [float(x) for x in pc_all]
