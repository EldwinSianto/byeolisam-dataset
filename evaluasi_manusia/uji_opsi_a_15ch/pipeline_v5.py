"""pipeline_v5.py — Modul pipeline Opsi A (100% Non-LLM): PenyaringV5 (anti nama korup & verif_all) + ekspor ulang pipeline_final."""
import importlib.util
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if not Path("data/tokoh.csv").exists():
    os.chdir(ROOT)

import cek_atribusi as C


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_PF = _load_mod("_v5_pf", ROOT / "evaluasi_manusia/uji_resmi_26ch/pipeline_final.py")

KB_MODEL = _PF.KB_MODEL
T5_BASE_MODEL = _PF.T5_BASE_MODEL
NLI_ROBERTA_MODEL = _PF.NLI_ROBERTA_MODEL
SPLIT = _PF.SPLIT

bersih_gabung_final_lines = _PF.bersih_gabung_final_lines
bersih_gabung_final = _PF.bersih_gabung_final
bersihkan_kalimat_keluaran = _PF.bersihkan_kalimat_keluaran
split_clauses = _PF.split_clauses
salvage_clauses = _PF.salvage_clauses
make_premise_top8 = _PF.make_premise_top8
make_premise_window = _PF.make_premise_window
batch_nli_probs = _PF.batch_nli_probs
load_nli_temperature = _PF.load_nli_temperature
PenyaringFinal = _PF.PenyaringFinal

RE_COMPOUND = re.compile(r",|하고 |하자 |며 ")
RE_CAND_TOK = re.compile(
    r"(?<![가-힣])([가-힣]{2,4})(?:은|는|이|가|에게|한테|을|를|와|과|의)(?=[\s,.?!]|$)"
)


def lev1(a: str, b: str) -> bool:
    """True jika jarak Levenshtein tepat 1 antara string a dan b."""
    if abs(len(a) - len(b)) > 1 or a == b:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b):
        a, b = b, a
    i = j = diff = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diff += 1
            j += 1
            if diff > 1:
                return False
    return True


class PenyaringV5(PenyaringFinal):
    """PenyaringFinal + detektor nama korup/vokatif berpartikel + cek verif_all lintas klausa."""

    def prepare_chapter(self, d_ch):
        ch_ctx = super().prepare_chapter(d_ch)
        ch_sp3 = {
            str(n).strip()
            for n in d_ch["pembicara"].unique()
            if len(str(n).strip()) == 3 and re.fullmatch(r"[가-힣]{3}", str(n).strip())
        }
        ch_voc = {nm[1:] + suf for nm in ch_sp3 for suf in ("아", "야")}
        ch_blob = " ".join(d_ch["teks"].astype(str).tolist())
        ch_ctx["ch_sp3"] = ch_sp3
        ch_ctx["ch_voc"] = ch_voc
        ch_ctx["ch_blob"] = ch_blob
        return ch_ctx

    def cek_satu_v5(self, s: str, ch_ctx: dict) -> tuple[bool, str, bool, bool]:
        """Kembalikan (lolos, alasan, verif_any, verif_all)."""
        s_clean = bersihkan_kalimat_keluaran(s)
        lo, al, ver_any = super().cek_satu(s_clean, ch_ctx)
        if not lo:
            return False, al, False, False

        ch_voc = ch_ctx.get("ch_voc", set())
        ch_blob = ch_ctx.get("ch_blob", "")
        ch_sp3 = ch_ctx.get("ch_sp3", set())
        for m in RE_CAND_TOK.finditer(s_clean):
            tok = m.group(1)
            if tok in self.known_names:
                continue
            if tok in ch_voc:
                return False, f"voc_corrupt:{tok}", False, False
            if tok not in ch_blob and len(tok) in (3, 4) and any(lev1(tok, nm) for nm in ch_sp3):
                return False, f"lev1_corrupt:{tok}", False, False

        kla = self.pn.klausa(s_clean)
        if not kla or ch_ctx["E_norm"] is None:
            return True, "", bool(ver_any), False

        sp = ch_ctx["sp"]
        all_ok = True
        for _, isi in kla:
            e_isi = self.encode([isi])[0]
            cl_ok = False
            for E_mat in (ch_ctx["E_norm"], ch_ctx["E_raw"]):
                sim = E_mat @ e_isi
                o = np.argsort(-sim)
                top_sp = sp[o[0]]
                top_sim = float(sim[o[0]])
                if top_sim >= C.AMBANG and top_sp not in C.TAK_CEK:
                    cl_ok = True
                    break
            if not cl_ok:
                all_ok = False
                break

        return True, "", bool(ver_any), bool(all_ok)
