"""Episode recall with every model raising alarms on the same share (3%) of test events (descriptive)."""
import pickle
from pipeline import *
D=build(90,10,30); P=pickle.load(open('results/preds.pkl','rb')); te=D['idx']['test']; ev=D['ev'][te]; lead=D['lead'][te]; y=D['y'][te]
rows=[]
for n,runs in P.items():
    r=[]
    for _,p in runs:
        al=np.zeros(len(p),bool); al[np.argsort(-p,kind='stable')[:int(.03*len(p))]]=True
        hit={}
        for e,a,l in zip(ev,al,lead):
            if e>=0: hit[e]=max(hit.get(e,0),l if a else 0)
        h=[v for v in hit.values() if v>0]; r.append((len(h)/len(hit),y[al].mean(),np.median(h) if h else 0))
    m=np.mean(r,0); rows.append(dict(model=n,recall=m[0],precision=m[1],lead=m[2])); print(rows[-1])
pd.DataFrame(rows).to_csv('results/matched.csv',index=False)
