import os,sys,re,json,subprocess,shutil; sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0,".")
import numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer
import cek_atribusi as C
S=os.environ["S"]
st=SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS",device="cuda"); enc=lambda t:st.encode(list(t),batch_size=64,normalize_embeddings=True,show_progress_bar=False)
df=pd.read_csv("data/dialog.csv",encoding="utf-8-sig"); tokoh=pd.read_csv("data/tokoh.csv",encoding="utf-8-sig"); P=C.Penyaring(tokoh.pembicara.tolist(),enc)
chs=[f"ch{i:03d}" for i in range(1,17)]
ac=pd.read_csv("acuan/ringkasan_acuan.csv",encoding="utf-8-sig").set_index("nama").ringkasan_ko; Er=enc([ac[c] for c in chs])
def evaluasi(v):
    kal=[];tot=ok=ver=chk=0
    for i,c in enumerate(chs):
        S_=[l[2:] for l in open(f"ringkasan/{v}/{c}.md",encoding="utf-8").read().splitlines() if l.startswith("- ")]
        if not S_: continue
        e=enc([" ".join(S_)])[0]; s=Er@e; kal.append(s[i]-np.delete(s,i).mean())
        lol,al=P.saring(S_,df[df.chapter==c]); tot+=len(S_); ok+=len(lol)
        for x,a in zip(S_,al):
            if P.klausa(x): chk+=1; ver+= a==""
    return dict(kalimat_per_ch=tot/16,lolos_per_ch=ok/16,terverifikasi_per_ch=ver/16,lolos_dr_yg_dicek=ver/max(1,chk),sim_kal=float(np.mean(kal)))
rows=[]
F=["python","latih_t5.py"]
for n in (35,69,138):
    for seed in (0,1):
        out=f"model/t5_kurva_{n}_{seed}"; nama=f"t5_kurva_{n}_{seed}"
        r=subprocess.run([sys.executable,"latih_t5.py","latih","--mode","nama","--out",out,"--n_latih",str(n),"--seed",str(seed),"--epoch","8"],capture_output=True,text=True,encoding="utf-8")
        lg=json.load(open(out+"/log_latih.json",encoding="utf-8")); 
        subprocess.run([sys.executable,"latih_t5.py","ringkas","--mode","nama","--out",out,"--nama",nama,"--ch","ch001-ch016"],capture_output=True,text=True,encoding="utf-8")
        row=dict(n_unit=n,seed=seed,epoch_terbaik=lg["epoch_terbaik"],loss_val=min(x["loss_val"] for x in lg["log"] if "loss_latih" in x),**evaluasi(nama)); rows.append(row); print(row,flush=True)
        shutil.rmtree("ringkasan/"+nama,ignore_errors=True); shutil.rmtree(out,ignore_errors=True)
rows.append(dict(n_unit=0,seed=-1,epoch_terbaik=0,loss_val=np.nan,**evaluasi("kobart_unit")))  # pembanding: KoBART tanpa fine-tune
R=pd.DataFrame(rows); R.round(4).to_csv(S+"/fk/kurva.csv",index=False)
print(R.groupby("n_unit")[["loss_val","lolos_per_ch","terverifikasi_per_ch","lolos_dr_yg_dicek","sim_kal"]].mean().round(3).to_string())
