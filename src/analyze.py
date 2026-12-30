import pickle,matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from pipeline import *
D=build(90,10,30); P=pickle.load(open('results/preds.pkl','rb'))
te,va=D['idx']['test'],D['idx']['val']; y=D['y'][te]; yv=D['y'][va]
stock=D['stock'][te]; ev=D['ev'][te]; lead=D['lead'][te]
def event_stats(pv,pt,budget=0.05):
    thr=np.quantile(pv,1-budget); al=pt>thr
    hit={}
    for e,a,l in zip(ev,al,lead):
        if e>=0:
            hit.setdefault(e,0)
            if a: hit[e]=max(hit[e],l)
    h=[v for v in hit.values() if v>0]
    return len(h)/len(hit),(np.median(h) if h else 0),al.mean(),(y[al].mean() if al.any() else 0)
rows=[]
for n,runs in P.items():
    ap=[average_precision_score(y,p) for _,p in runs]; auc=[roc_auc_score(y,p) for _,p in runs]
    ws=[np.mean([roc_auc_score(y[stock==k],p[stock==k]) for k in range(5)]) for _,p in runs]
    es=np.mean([event_stats(v,p) for v,p in runs],0)
    val=[average_precision_score(yv,v) for v,_ in runs]
    days=[np.mean([average_precision_score(D['y'][D['idx'][d]],p[np.searchsorted(te,D['idx'][d])]) for _,p in runs]) for d in ('d8','d9','d10')]
    rows.append(dict(model=n,runs=len(runs),val_ap=np.mean(val),ap=np.mean(ap),ap_sd=np.std(ap),auc=np.mean(auc),within_stock_auc=np.mean(ws),
        event_recall=es[0],median_lead=es[1],alarm_rate=es[2],precision_at_alarm=es[3],ap_d8=days[0],ap_d9=days[1],ap_d10=days[2]))
R=pd.DataFrame(rows).sort_values('ap',ascending=False); R.to_csv('results/main_table.csv',index=False)
print(R.round(4).to_string(index=False)); print('base rate',y.mean())
# block bootstrap: blocks = stock x day x 2000 events, paired against current-state logit
block=np.unique(np.c_[stock,D['split'][te]=='d9',D['split'][te]=='d10',te//2000].astype(int),axis=0,return_inverse=True)[1].ravel()
ids=[np.where(block==b)[0] for b in range(block.max()+1)]
rng=np.random.default_rng(0); samples=[np.concatenate([ids[j] for j in rng.integers(0,len(ids),len(ids))]) for _ in range(400)]
def boot(runs):  # mean AP across seeds, per resample
    return np.array([np.mean([average_precision_score(y[s],p[s]) for _,p in runs]) for s in samples])
ref=boot(P['Current-state logit']); B=[]
for n in P:
    b=boot(P[n]); d=b-ref
    B.append(dict(model=n,ap_lo=np.quantile(b,.025),ap_hi=np.quantile(b,.975),diff=d.mean(),diff_lo=np.quantile(d,.025),diff_hi=np.quantile(d,.975)))
    print(B[-1],flush=True)
pd.DataFrame(B).to_csv('results/bootstrap.csv',index=False); print('blocks',len(ids))
# Liquidity Fragility Index: causal rolling z-score of the logit, within segment
L=[]
for n in ['Current-state logit','TCN+LSTM+Attention','LSTM','XGBoost']:
    res=[]
    for _,p in P[n]:
        z=pd.Series(np.log(np.clip(p,1e-7,1-1e-7)/(1-np.clip(p,1e-7,1-1e-7))),index=te)
        g=z.groupby(D['seg'][te])
        l=g.transform(lambda s:(s-s.shift(1).rolling(100,min_periods=20).mean())/(s.shift(1).rolling(100,min_periods=20).std()+1e-6)).fillna(0).values
        res.append((average_precision_score(y,p),average_precision_score(y,l),roc_auc_score(y,p),roc_auc_score(y,l),np.mean(l>2)))
    r=np.mean(res,0); L.append(dict(model=n,ap_prob=r[0],ap_lfi=r[1],auc_prob=r[2],auc_lfi=r[3],share_lfi_gt2=r[4])); print(L[-1])
pd.DataFrame(L).to_csv('results/lfi.csv',index=False)
# figures
plt.rcParams.update({'font.family':'serif','font.size':9})
show=['Current-state logit','Self-exciting (Hawkes-type) logit','XGBoost','LSTM','TCN+LSTM+Attention','DeepLOB']
fig,ax=plt.subplots(figsize=(6,4))
for n in show:
    pr,rc,_=precision_recall_curve(y,P[n][0][1]); ax.plot(rc,pr,label=n,lw=1.2)
ax.axhline(y.mean(),c='k',ls=':',lw=.8,label='No skill'); ax.set(xlabel='Recall',ylabel='Precision',ylim=(0,.4)); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig('results/fig_pr.png',dpi=250)
S=R.set_index('model'); Bm=pd.DataFrame(B).set_index('model')
order=R.model[::-1]
fig,ax=plt.subplots(figsize=(6,4.2))
for i,n in enumerate(order):
    ax.plot([Bm.ap_lo[n],Bm.ap_hi[n]],[i,i],c='#456',lw=1); ax.plot(S.ap[n],i,'o',c='#185FA5')
ax.axvline(y.mean(),c='k',ls=':',lw=.8); ax.set_yticks(range(len(order)),order); ax.set_xlabel('Test AUC-PR (95% block-bootstrap interval); dotted line = no skill')
fig.tight_layout(); fig.savefig('results/fig_ci.png',dpi=250)
