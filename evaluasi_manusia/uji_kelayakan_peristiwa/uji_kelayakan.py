import os,re,sys; sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
S=os.environ["S"]
sm=pd.read_csv(S+"/fk/sample.csv",encoding="utf-8-sig"); lb=pd.read_csv(S+"/fk/labels.csv",encoding="utf-8-sig")
sm=sm.merge(lb[["id","label"]],on="id"); sm["CR"]=sm.label.isin(["C","R"])
st=SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS",device="cuda")
def feat(t):
    L=[l.split(": ",1)[-1] for l in t.split("\n") if len(l.strip())>=3] or [t]
    E=st.encode(L,normalize_embeddings=True,show_progress_bar=False); return np.concatenate([E.mean(0),E.max(0)])
X=np.stack([feat(t) for t in sm.teks])
txt=sm.teks.str.replace(r"^[^:\n]{1,12}(\(속마음\))?: ","",regex=True).tolist()
KW={"F":r"때리|맞았|주먹|싸우|싸움|맞짱|죽여|뒤질|패","P":r"사귀|사겨|여친|남친|커플|연애","CR":r"좋아해|고백|사귈래|사귀자|싫어|거절"}
res=[]
for cls,col in (("F","F"),("P","P"),("CR","CR")):
    y=(sm.label==col).values if cls!="CR" else sm.CR.values
    ch=sm.chapter.values; sc_e=np.zeros(len(sm)); sc_t=np.zeros(len(sm))
    for c in np.unique(ch):
        te=ch==c; tr=~te
        if y[tr].sum()<2: continue
        m=LogisticRegression(C=0.5,class_weight="balanced",max_iter=2000).fit(X[tr],y[tr]); sc_e[te]=m.predict_proba(X[te])[:,1]
        tv=TfidfVectorizer(analyzer="char_wb",ngram_range=(1,2),min_df=2,sublinear_tf=True).fit([txt[i] for i in np.where(tr)[0]])
        m2=LogisticRegression(C=2,class_weight="balanced",max_iter=2000).fit(tv.transform([txt[i] for i in np.where(tr)[0]]),y[tr]); sc_t[te]=m2.predict_proba(tv.transform([txt[i] for i in np.where(te)[0]]))[:,1]
    kw=np.array([len(re.findall(KW[cls],t)) for t in sm.teks],float)
    n=int(y.sum())
    for nama,s in (("embedding+LR",sc_e),("char-TFIDF+LR",sc_t),("kata kunci",kw+1e-6*np.random.RandomState(0).rand(len(kw)))):
        top=np.argsort(-s)[:n]
        res.append(dict(kelas=cls,positif=n,total=len(y),metode=nama,AP=average_precision_score(y,s),AUC=roc_auc_score(y,s),presisi_di_k=y[top].mean()))
R=pd.DataFrame(res); R["prevalensi"]=R.positif/R.total; R.round(4).to_csv(os.path.join(S,"fk","hasil.csv"),index=False,encoding="utf-8-sig")
pd.set_option("display.width",200); print(R.round(3).to_string(index=False))
# subset acak saja (distribusi tanpa oversampling)
a=sm.strata.values=="acak"; print("\nchapter acak: positif F=%d P=%d CR=%d dari %d adegan"%((sm.label[a]=="F").sum(),(sm.label[a]=="P").sum(),sm.CR[a].sum(),a.sum()))
