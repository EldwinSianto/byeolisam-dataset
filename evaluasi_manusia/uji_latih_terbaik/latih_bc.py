"""latih_bc.py — Training terbaik T5 base (275M) non-LLM:
  1. Input bersih & digabung per giliran (bersih_gabung, selaras antara train & inferensi).
  2. Batchim-matched Entity Swapping per epoch (p=0.8) agar model membaca dialog, bukan menghafal tokoh.
  3. Contrastive Speaker-Swap Hard-Negative Margin Loss (menghukum tokoh tertukar langsung).
  4. Regularisasi lebih kuat (dropout=0.15, label_smoothing=0.1, weight_decay=0.05, cosine LR 5e-5) +
     validasi 12 chapter tersebar & early stopping berdasarkan rata-rata val_loss orig+swap.
"""
import csv
import json
import os
import random
import re
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModelForSeq2SeqLM, PreTrainedTokenizerFast
from transformers.modeling_outputs import BaseModelOutput

import adegan

OUT_MODEL = Path("model/t5_bc_s0")
OUT_LOG_DIR = Path("evaluasi_manusia/uji_latih_terbaik")
OUT_MODEL.mkdir(parents=True, exist_ok=True)
OUT_LOG_DIR.mkdir(parents=True, exist_ok=True)

BASE_MODEL = "dudcjs2779/dialogue-summarization-T5"
KB_MODEL = "EbanLee/kobart-summary-v3"
DILARANG = {f"ch{i:03d}" for i in range(1, 17)} | {"ch173"}
VAL_CHS = {"ch017", "ch041", "ch042", "ch066", "ch094", "ch114", "ch117", "ch142", "ch163", "ch178", "ch206", "ch217"}

SEED = 0
EPOCHS = 12
PATIENCE = 3
BS = 4
LR = 5e-5
WD = 0.05
DROPOUT = 0.15
LABEL_SMOOTH = 0.1
CON_WEIGHT = 0.5
CON_MARGIN = 0.25
CON_TEMP = 2.0
P_SWAP = 0.8
AUG = 0.05
MAX_IN = 1000
MAX_OUT = 128

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EOS, PAD = 1, 0

RE_PURE_NOISE = re.compile(r"[\s.,!?~…;:\-'\"·•()\[\]<>♡♥☆★ㅋㅎㅠㅜㅡ_+=/*#@$%^&|\\zZ]+")


def has_batchim(ch):
    code = ord(ch)
    if 0xAC00 <= code <= 0xD7A3:
        return ((code - 0xAC00) % 28) != 0
    return False


def is_pure_noise(teks):
    return len(RE_PURE_NOISE.sub("", str(teks).strip())) == 0


def bersih_gabung(u):
    """Pembersihan konservatif + gabung balon berurutan (pembicara & tipe sama, kecuali Unknown)."""
    rows = []
    for r in u.itertuples():
        t = re.sub(r"\s+", " ", str(r.teks).replace("\n", " ")).strip()
        if is_pure_noise(t):
            continue
        nm = adegan.nama_kr(r.pembicara)
        tag = "" if nm == "내레이션" else {"pikiran": "(속마음)", "tulisan": "(글)"}.get(r.tipe, "")
        key = (r.pembicara, r.tipe)
        if rows and rows[-1][0] == key and r.pembicara != "Unknown":
            rows[-1][2] += " " + t
        else:
            rows.append([key, nm + tag, t])
    if not rows:
        return adegan.teks_unit(u)
    return "\n".join(f"{lbl}: {isi}" for _, lbl, isi in rows)


# Pool nama Korea acak (disjoint dengan seluruh tokoh Byeolisam, dikelompokkan menurut panjang & batchim)
POOL3_BAT = [
    "강태훈", "고현민", "곽도윤", "구본혁", "권민준", "남궁찬", "노재원", "도성민", "류건우", "문시형",
    "민경석", "박지훈", "배준영", "백승현", "변우진", "서정훈", "손민혁", "송현석", "신동현", "심재현",
    "안태영", "엄기훈", "오세훈", "우태민", "유성민", "윤재훈", "이서준", "임도현", "장민석", "전우성",
    "정하준", "조성민", "주현우", "차민준", "최강민", "탁영훈", "표시환", "한도윤", "허준혁", "홍석민",
    "강서연", "고은진", "권수연", "나예진", "문채원", "박하은", "서지민", "송다은", "신유진", "윤서현",
]
POOL3_NOBAT = [
    "강민서", "고은우", "구시우", "권지후", "남유나", "노하린", "도윤아", "류지호", "문서아", "민시우",
    "박도하", "배수아", "백지우", "변서하", "서이수", "손유주", "송지아", "신하늘", "심채아", "안소율",
    "양다혜", "어지유", "오연우", "우서연", "유하윤", "윤지후", "이시우", "임하리", "장서아", "전유리",
    "정서우", "조아라", "주예나", "차은우", "최리아", "탁소희", "표지유", "한지아", "허유나", "홍서희",
    "강유나", "고다희", "권시아", "남지유", "문하윤", "박소미", "서하린", "송채아", "신지우", "윤아라",
]
# Catatan: pastikan bebas batchim & tidak bertabrakan dengan tokoh.csv
POOL3_NOBAT = [n for n in POOL3_NOBAT if not has_batchim(n[-1])]
POOL3_BAT = [n for n in POOL3_BAT if has_batchim(n[-1])]
POOL2_BAT = ["가을", "겨울", "다온", "도원", "라온", "미르", "바다", "보람", "산들", "시온", "연우", "예찬", "이든", "주원", "하율", "한결"]
POOL2_BAT = [n for n in POOL2_BAT if has_batchim(n[-1])]
POOL2_NOBAT = ["가희", "나리", "다래", "도아", "라미", "모아", "보라", "사라", "소라", "수아", "아라", "연아", "유나", "지아", "하늬", "하루"]
POOL2_NOBAT = [n for n in POOL2_NOBAT if not has_batchim(n[-1])]

tk = pd.read_csv("data/tokoh.csv", encoding="utf-8-sig")
TOKO_NAMA = sorted(
    {str(n) for n in tk[tk["jenis"] == "tokoh bernama"]["pembicara"] if re.fullmatch(r"[가-힣]{2,4}", str(n))},
    key=len,
    reverse=True,
)
TOKO_SET = set(TOKO_NAMA) | {n[1:] for n in TOKO_NAMA if len(n) == 3}
POOL3_BAT = [n for n in POOL3_BAT if n not in TOKO_SET and n[1:] not in TOKO_SET]
POOL3_NOBAT = [n for n in POOL3_NOBAT if n not in TOKO_SET and n[1:] not in TOKO_SET]
POOL2_BAT = [n for n in POOL2_BAT if n not in TOKO_SET]
POOL2_NOBAT = [n for n in POOL2_NOBAT if n not in TOKO_SET]
assert len(POOL3_BAT) >= 35 and len(POOL3_NOBAT) >= 35 and len(POOL2_BAT) >= 10 and len(POOL2_NOBAT) >= 10

SKIP_GIVEN = {"우리", "수정", "한결", "기량"}
ALIAS_CHAR = {
    "설효": "설효림",
    "지수": "지수원",
    "오노": "오인호",
    "빡미": "박미진",
    "섭섭이": "김인섭",
    "하랑이": "김하랑",
    "하랑": "김하랑",
    "진우": "최진우",
}


def build_swap_map(x_text, y_text, rng):
    gab = x_text + "\n" + y_text
    ada = [nm for nm in TOKO_NAMA if nm in gab]
    for al, full in ALIAS_CHAR.items():
        if al in gab and full not in ada and full in TOKO_NAMA:
            ada.append(full)
    if not ada:
        return {}
    p3b, p3n = list(POOL3_BAT), list(POOL3_NOBAT)
    p2b, p2n = list(POOL2_BAT), list(POOL2_NOBAT)
    rng.shuffle(p3b); rng.shuffle(p3n); rng.shuffle(p2b); rng.shuffle(p2n)
    mapping = {}
    for nm in ada:
        bat = has_batchim(nm[-1])
        if len(nm) == 2:
            rep = (p2b if bat else p2n).pop()
        else:
            rep = (p3b if bat else p3n).pop()
        mapping[nm] = rep
    return mapping


def apply_swap(text, mapping):
    if not mapping:
        return text
    tok_map = dict(mapping)
    # Panggilan/nama depan 2-suku kata untuk tokoh 3-suku kata (hindari kata umum)
    for full, rep in mapping.items():
        if len(full) == 3 and len(rep) == 3:
            g = full[1:]
            if g not in SKIP_GIVEN and g not in tok_map:
                tok_map[g] = rep[1:]
    # Alias khusus
    if "설효림" in mapping:
        tok_map["설효"] = mapping["설효림"][:2]
    if "지수원" in mapping:
        tok_map["지수"] = mapping["지수원"][:2]
    if "오인호" in mapping:
        tok_map["오노"] = mapping["오인호"][1:]
    if "박미진" in mapping:
        tok_map["빡미"] = mapping["박미진"][1:]
    if "김인섭" in mapping:
        tok_map["섭섭이"] = mapping["김인섭"][1:] + ("이" if has_batchim(mapping["김인섭"][-1]) else "")
    if "김하랑" in mapping:
        tok_map["하랑이"] = mapping["김하랑"][1:] + ("이" if has_batchim(mapping["김하랑"][-1]) else "")
        tok_map["하랑"] = mapping["김하랑"][1:]
    if "최진우" in mapping:
        tok_map["진우"] = mapping["최진우"][1:]

    keys = sorted(tok_map.keys(), key=len, reverse=True)
    # Jangan cocokkan jika tepat di depan ada Hangul (mis. kata majemuk)
    pat = re.compile(r"(?<![가-힣])(" + "|".join(map(re.escape, keys)) + r")")
    return pat.sub(lambda m: tok_map[m.group(1)], text)


PARTICLE_BAT_TO_NOBAT = {"은": "는", "이": "가", "을": "를", "과": "와", "이랑": "랑", "아": "야"}
PARTICLE_NOBAT_TO_BAT = {v: k for k, v in PARTICLE_BAT_TO_NOBAT.items()}


def replace_names_with_particles(text, rep_dict):
    """Ganti nama serentak dan sesuaikan partikel Korea langsung di belakangnya bila batchim berubah."""
    keys = sorted(rep_dict.keys(), key=len, reverse=True)
    pat = re.compile(r"(?<![가-힣])(" + "|".join(map(re.escape, keys)) + r")(이랑|은|는|이|가|을|를|과|와|랑|아|야)?")

    def _sub(m):
        old_n = m.group(1)
        part = m.group(2) or ""
        new_n = rep_dict[old_n]
        if part:
            b_old = has_batchim(old_n[-1])
            b_new = has_batchim(new_n[-1])
            if b_old and not b_new:
                part = PARTICLE_BAT_TO_NOBAT.get(part, part)
            elif not b_old and b_new:
                part = PARTICLE_NOBAT_TO_BAT.get(part, part)
        return new_n + part

    return pat.sub(_sub, text)


def extract_names_in_text(text, cand_names):
    pat = re.compile(r"(?<![가-힣])(" + "|".join(map(re.escape, sorted(cand_names, key=len, reverse=True))) + r")")
    seen = []
    for m in pat.finditer(text):
        nm = m.group(1)
        if nm not in seen:
            seen.append(nm)
    return seen


def buat_negatif(x_text, y_text, active_names, rng):
    """Buat hard negative dengan menukar dua tokoh di y_text, atau ganti satu tokoh dari x_text."""
    y_names = extract_names_in_text(y_text, active_names)
    if len(y_names) >= 2:
        # Utamakan pasangan dengan batchim sama jika ada
        same_bat = [(a, b) for i, a in enumerate(y_names) for b in y_names[i + 1 :] if has_batchim(a[-1]) == has_batchim(b[-1])]
        if same_bat:
            a, b = rng.choice(same_bat)
        else:
            a, b = rng.sample(y_names, 2)
        y_neg = replace_names_with_particles(y_text, {a: b, b: a})
        return y_neg if y_neg != y_text else None
    elif len(y_names) == 1:
        a = y_names[0]
        x_names = [n for n in extract_names_in_text(x_text, active_names) if n != a]
        if not x_names:
            return None
        same_bat = [b for b in x_names if has_batchim(b[-1]) == has_batchim(a[-1])]
        b = rng.choice(same_bat if same_bat else x_names)
        y_neg = replace_names_with_particles(y_text, {a: b})
        return y_neg if y_neg != y_text else None
    return None


# Muat data & validasi bebas kebocoran
df = pd.read_csv("data/dialog.csv", encoding="utf-8-sig").sort_values("urutan")
R = pd.read_csv("acuan/adegan_latih.csv", encoding="utf-8-sig")
uji = set(pd.read_csv("ringkasan/metrik.csv", encoding="utf-8-sig").query("set == 'uji'")["nama"])
assert not (set(R["chapter"]) & (DILARANG | uji)), "data latih bocor ke set setel/uji"

tok_seg = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(KB_MODEL, "tokenizer.json"))
tok = PreTrainedTokenizerFast(
    tokenizer_file=hf_hub_download(BASE_MODEL, "tokenizer.json"), eos_token="</s>", pad_token="<pad>", unk_token="<unk>"
)

data = {"latih": [], "val": []}
for c, g in R.groupby("chapter"):
    U = adegan.unit_chapter(df[df["chapter"] == c], tok_seg)
    for r in g.itertuples():
        u = U[r.unit - 1]
        assert (u.bubble_id.iloc[0], u.bubble_id.iloc[-1]) == (r.balon_awal, r.balon_akhir), (c, r.unit)
        data["val" if c in VAL_CHS else "latih"].append((u, r.ringkasan_ko))

print({"latih": len(data["latih"]), "val": len(data["val"]), "val_chs": len(VAL_CHS)}, flush=True)

ALL_POOL_NAMES = set(TOKO_NAMA) | set(POOL3_BAT) | set(POOL3_NOBAT) | set(POOL2_BAT) | set(POOL2_NOBAT)


def enc_x(teks):
    return [i for i in tok(teks)["input_ids"] if i != EOS][: MAX_IN - 1] + [EOS]


def enc_y(teks):
    return [i for i in tok(teks)["input_ids"] if i != EOS][: MAX_OUT - 1] + [EOS]


def build_examples(pairs, p_swap, aug, seed_val):
    rng = random.Random(seed_val)
    out = []
    for u, ref in pairs:
        if aug and len(u) > 8:
            u = u.drop(u.index[rng.sample(range(len(u)), max(1, int(aug * len(u))))])
        x_txt = bersih_gabung(u)
        y_txt = str(ref).strip()
        cand_names = list(TOKO_NAMA)
        if p_swap > 0 and rng.random() < p_swap:
            mp = build_swap_map(x_txt, y_txt, rng)
            if mp:
                x_txt = apply_swap(x_txt, mp)
                y_txt = apply_swap(y_txt, mp)
                cand_names = sorted(set(mp.values()) | set(TOKO_NAMA), key=len, reverse=True)
        y_neg = buat_negatif(x_txt, y_txt, cand_names, rng)
        out.append((x_txt, y_txt, y_neg, enc_x(x_txt), enc_y(y_txt), enc_y(y_neg) if y_neg else None))
    return out


# Verifikasi 2 contoh visual entity swap + hard negative
sample_sw = build_examples(data["latih"][:2], p_swap=1.0, aug=0.0, seed_val=42)
print("\n=== VERIFIKASI ENTITY SWAP + HARD NEGATIVE ===")
for idx, (xt, yt, yn, _, _, _) in enumerate(sample_sw, 1):
    print(f"[Contoh {idx}]")
    print("  X (awal):", xt[:160].replace("\n", " // "))
    print("  Y_pos   :", yt)
    print("  Y_neg   :", yn)

val_orig = build_examples(data["val"], p_swap=0.0, aug=0.0, seed_val=100)
val_swap = build_examples(data["val"], p_swap=1.0, aug=0.0, seed_val=2026)


def make_batch(items):
    X = [it[3] for it in items]
    Y = [it[4] for it in items]
    n = max(map(len, X))
    x = torch.tensor([s + [PAD] * (n - len(s)) for s in X], device=DEV)
    am = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in X], device=DEV)
    m = max(map(len, Y))
    y = torch.tensor([s + [-100] * (m - len(s)) for s in Y], device=DEV)

    neg_idx = [i for i, it in enumerate(items) if it[5] is not None]
    if neg_idx:
        Yn = [items[i][5] for i in neg_idx]
        mn = max(map(len, Yn))
        yn = torch.tensor([s + [-100] * (mn - len(s)) for s in Yn], device=DEV)
    else:
        yn = None
    return x, am, y, neg_idx, yn


def seq_logprob(logits, labels):
    lp = F.log_softmax(logits.float(), dim=-1)
    mask = labels != -100
    safe = labels.masked_fill(~mask, 0)
    tok_lp = lp.gather(-1, safe.unsqueeze(-1)).squeeze(-1) * mask
    return tok_lp.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)


def eval_val(mdl, items):
    mdl.eval()
    tot_nll, tot_tok = 0.0, 0
    hits = []
    margins = []
    with torch.no_grad():
        for i in range(0, len(items), BS):
            x, am, y, neg_idx, yn = make_batch(items[i : i + BS])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                enc_out = mdl.get_encoder()(input_ids=x, attention_mask=am)
                out_p = mdl(encoder_outputs=enc_out, attention_mask=am, labels=y)
            nll_p = F.cross_entropy(out_p.logits.float().view(-1, out_p.logits.size(-1)), y.view(-1), ignore_index=-100, reduction="sum")
            n_tok = int((y != -100).sum().item())
            tot_nll += float(nll_p.item())
            tot_tok += n_tok
            if neg_idx:
                s_pos = seq_logprob(out_p.logits[neg_idx], y[neg_idx])
                enc_sub = BaseModelOutput(last_hidden_state=enc_out.last_hidden_state[neg_idx])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out_n = mdl(encoder_outputs=enc_sub, attention_mask=am[neg_idx], labels=yn)
                s_neg = seq_logprob(out_n.logits, yn)
                diff = (s_pos - s_neg).cpu().numpy()
                hits.extend((diff > 0).tolist())
                margins.extend(diff.tolist())
    return tot_nll / max(1, tot_tok), float(np.mean(hits)) if hits else 0.0, float(np.mean(margins)) if margins else 0.0


cfg = AutoConfig.from_pretrained(BASE_MODEL)
cfg.dropout_rate = DROPOUT
mdl = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL, config=cfg).to(DEV)

opt = torch.optim.AdamW(mdl.parameters(), lr=LR, weight_decay=WD)
steps_per_ep = (len(data["latih"]) + BS - 1) // BS
tot_steps = EPOCHS * steps_per_ep
warm_steps = max(1, int(0.1 * tot_steps))


def lr_lambda(step):
    if step < warm_steps:
        return (step + 1) / warm_steps
    prog = (step - warm_steps) / max(1, tot_steps - warm_steps)
    return 0.5 * (1.0 + np.cos(np.pi * prog))


sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

vl0, va0, vm0 = eval_val(mdl, val_orig)
vls0, vas0, vms0 = eval_val(mdl, val_swap)
log = [
    dict(
        epoch=0,
        loss_latih=None,
        loss_ce=None,
        loss_con=None,
        val_loss_orig=round(vl0, 4),
        val_loss_swap=round(vls0, 4),
        val_loss_gab=round(0.5 * (vl0 + vls0), 4),
        val_acc_orig=round(va0, 4),
        val_acc_swap=round(vas0, 4),
        margin_orig=round(vm0, 4),
        margin_swap=round(vms0, 4),
        detik=0.0,
    )
]
print("\n=== MULAI PELATIHAN ===", flush=True)
print(log[-1], flush=True)

terbaik = None
ep_best = 0
for ep in range(1, EPOCHS + 1):
    t0 = time.time()
    mdl.train()
    ep_items = build_examples(data["latih"], p_swap=P_SWAP, aug=AUG, seed_val=SEED + ep * 1000)
    random.Random(SEED + ep).shuffle(ep_items)
    tl, tce, tcon = [], [], []
    for i in range(0, len(ep_items), BS):
        batch_items = ep_items[i : i + BS]
        x, am, y, neg_idx, yn = make_batch(batch_items)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc_out = mdl.get_encoder()(input_ids=x, attention_mask=am)
            out_p = mdl(encoder_outputs=enc_out, attention_mask=am, labels=y)
        loss_ce = F.cross_entropy(
            out_p.logits.float().view(-1, out_p.logits.size(-1)),
            y.view(-1),
            ignore_index=-100,
            label_smoothing=LABEL_SMOOTH,
        )
        if neg_idx:
            s_pos = seq_logprob(out_p.logits[neg_idx], y[neg_idx])
            enc_sub = BaseModelOutput(last_hidden_state=enc_out.last_hidden_state[neg_idx])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_n = mdl(encoder_outputs=enc_sub, attention_mask=am[neg_idx], labels=yn)
            s_neg = seq_logprob(out_n.logits, yn)
            loss_con = F.softplus(CON_TEMP * (CON_MARGIN - (s_pos - s_neg))).mean()
        else:
            loss_con = torch.zeros((), device=DEV)
        loss = loss_ce + CON_WEIGHT * loss_con
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        tl.append(float(loss.item()))
        tce.append(float(loss_ce.item()))
        tcon.append(float(loss_con.item()))

    vl, va, vm = eval_val(mdl, val_orig)
    vls, vas, vms = eval_val(mdl, val_swap)
    vg = 0.5 * (vl + vls)
    row = dict(
        epoch=ep,
        loss_latih=round(float(np.mean(tl)), 4),
        loss_ce=round(float(np.mean(tce)), 4),
        loss_con=round(float(np.mean(tcon)), 4),
        val_loss_orig=round(vl, 4),
        val_loss_swap=round(vls, 4),
        val_loss_gab=round(vg, 4),
        val_acc_orig=round(va, 4),
        val_acc_swap=round(vas, 4),
        margin_orig=round(vm, 4),
        margin_swap=round(vms, 4),
        detik=round(time.time() - t0, 1),
    )
    if terbaik is None or vg < terbaik:
        terbaik = vg
        ep_best = ep
        mdl.save_pretrained(OUT_MODEL)
        tok.backend_tokenizer.save(str(OUT_MODEL / "tokenizer.json"))
        row["disimpan"] = True
    log.append(row)
    print(row, flush=True)
    if ep - ep_best >= PATIENCE:
        print(f"berhenti dini di epoch {ep} (terbaik: epoch {ep_best})", flush=True)
        break

pd.DataFrame(log).to_csv(OUT_LOG_DIR / "log_latih_bc.csv", index=False, encoding="utf-8-sig")
json.dump(
    {"base": BASE_MODEL, "val_chs": sorted(VAL_CHS), "epoch_terbaik": ep_best, "log": log},
    open(OUT_MODEL / "log_latih.json", "w", encoding="utf-8"),
    ensure_ascii=False,
    indent=1,
)
print(f"selesai latih! model disimpan di {OUT_MODEL}, epoch terbaik: {ep_best}", flush=True)
