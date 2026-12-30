"""(1) Protocol audit: what common evaluation shortcuts do to scores. (2) Leave-one-stock-out transfer."""
import sys
from pipeline import *
D=build(90,10,30); th=thresholds(90,10); H=30
# loose labels: 'any collapse state in the next H samples', scored everywhere (incl. during a collapse)
yl=[];okl=[]
for split,key in FILES:
    for stock,X in segments(split,key):
        _,c=seg_features(X,th[stock]); n=len(X)
        fut=pd.Series(c.astype(float))[::-1].shift(1).rolling(H,min_periods=1).max()[::-1].fillna(0).values
        yl.append(fut.astype(np.int8)); okl.append((np.arange(n)>=100+T)&(np.arange(n)<n-H))
yl=np.concatenate(yl); okl=np.concatenate(okl)
loose=dict(D,y=yl)
chrono={k:np.where(okl&(D['split']==k))[0] for k in('train','val')}; chrono['test']=np.where(okl&np.isin(D['split'],['d8','d9','d10']))[0]
allidx=np.where(okl)[0]; perm=np.random.default_rng(0).permutation(allidx); n=len(perm)
shuf={'train':np.sort(perm[:int(.7*n)]),'val':np.sort(perm[int(.7*n):int(.8*n)]),'test':np.sort(perm[int(.8*n):])}
rows=[]
def run(name,E):
    te=E['idx']['test']; y=E['y'][te]
    res={k:[v[1]] for k,v in baselines(E,['Current-state logit','XGBoost']).items()}
    res['TCN+LSTM+Attention']=[train_net(E,'TCN+LSTM+Attention',s)[1] for s in range(3)]
    for m,ps in res.items():
        r=dict(protocol=name,model=m,base=y.mean(),ap=np.mean([average_precision_score(y,p) for p in ps]),auc=np.mean([roc_auc_score(y,p) for p in ps]))
        rows.append(r); print(r,flush=True)
    pd.DataFrame(rows).to_csv('results/audit.csv',index=False)
run('strict',D)
run('loose target',dict(loose,idx=chrono))
run('loose target + shuffled split',dict(loose,idx=shuf))
rows=[]
for k in range(5):
    idx={s:D['idx'][s][D['stock'][D['idx'][s]]!=k] for s in('train','val')}
    idx['test']=D['idx']['test'][D['stock'][D['idx']['test']]==k]
    mu=D['F'][idx['train']].mean(0); sd=D['F'][idx['train']].std(0)+1e-6
    E=dict(D,idx=idx,Z=np.clip((D['F']-mu)/sd,-8,8).astype(np.float32)); y=D['y'][idx['test']]
    res={m:[v[1]] for m,v in baselines(E,['Current-state logit','Microstructure logit','XGBoost']).items()}
    res['TCN+LSTM+Attention']=[train_net(E,'TCN+LSTM+Attention',s)[1] for s in range(3)]
    for m,ps in res.items():
        r=dict(stock=k+1,model=m,base=y.mean(),ap=np.mean([average_precision_score(y,p) for p in ps]),auc=np.mean([roc_auc_score(y,p) for p in ps]))
        rows.append(r); print(r,flush=True)
    pd.DataFrame(rows).to_csv('results/loso.csv',index=False)
print('DONE')
