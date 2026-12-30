"""Run after run_main: (1) post-hoc residual hybrid, (2) sensitivity to collapse definition and horizon."""
import pickle,time
from pipeline import *

def hybrid(D,seed,epochs=15,patience=4):
    """logit(p) = current-state logistic logit + zero-initialised network correction."""
    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    c=cols(D,lambda c:c in('s','d')); tr,va,te=(D['idx'][k] for k in ('train','val','test'))
    lr=LogisticRegression(C=0.1,max_iter=3000).fit(D['Z'][tr][:,c],D['y'][tr])
    off=lr.decision_function(D['Z'][:,c]).astype(np.float32)
    m=Net(D['Z'].shape[1]); nn.init.zeros_(m.head[1].weight); nn.init.zeros_(m.head[1].bias)
    def pred(i):
        m.eval()
        with torch.no_grad(): return 1/(1+np.exp(-np.concatenate([(m(windows(D['Z'],i[j:j+2048])).numpy()+off[i[j:j+2048]]) for j in range(0,len(i),2048)])))
    P,N=tr[D['y'][tr]==1],tr[D['y'][tr]==0]
    opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=5e-2)
    best=average_precision_score(D['y'][va],pred(va)); st=copy.deepcopy(m.state_dict()); bad=0
    for ep in range(epochs):
        m.train(); i=np.r_[P,rng.choice(N,min(len(N),4*len(P)),replace=False)]; rng.shuffle(i)
        shift=np.log(len(N)/min(len(N),4*len(P)))  # correct for negative subsampling
        for j in range(0,len(i),256):
            b=i[j:j+256]; opt.zero_grad()
            z=m(windows(D['Z'],b))+torch.from_numpy(off[b])+float(shift)
            nn.functional.binary_cross_entropy_with_logits(z,torch.from_numpy(D['y'][b].astype(np.float32))).backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
        ap=average_precision_score(D['y'][va],pred(va))
        if ap>best: best,st,bad=ap,copy.deepcopy(m.state_dict()),0
        else: bad+=1
        if bad>=patience: break
    m.load_state_dict(st); return pred(va),pred(te),best

D=build(90,10,30)
P=pickle.load(open('results/preds.pkl','rb'))
P['Hybrid (post-hoc)']=[]
for s in range(5):
    pv,pt,best=hybrid(D,s); P['Hybrid (post-hoc)'].append((pv,pt))
    print('hybrid',s,'val',round(best,4),'test',round(average_precision_score(D['y'][D['idx']['test']],pt),4),flush=True)
pickle.dump(P,open('results/preds.pkl','wb'))

rows=[]
for qs,qd,H in [(95,5,30),(85,15,30),(80,20,30),(90,10,10),(90,10,100)]:
    D=build(qs,qd,H); te=D['idx']['test']; y=D['y'][te]
    ev=len(set(D['ev'][te])-{-1})
    res={}
    for n,o in baselines(D,['Current-state logit','HAR logit','Self-exciting (Hawkes-type) logit','XGBoost']).items():
        res[n]=[o[1]]
    res['TCN+LSTM+Attention']=[train_net(D,'TCN+LSTM+Attention',s)[1] for s in range(3)]
    for n,ps in res.items():
        r=dict(qs=qs,qd=qd,H=H,model=n,events=ev,base_rate=y.mean(),
               ap=np.mean([average_precision_score(y,p) for p in ps]),auc=np.mean([roc_auc_score(y,p) for p in ps]))
        rows.append(r); print(r,flush=True)
    pd.DataFrame(rows).to_csv('results/sensitivity.csv',index=False)
print('DONE')
