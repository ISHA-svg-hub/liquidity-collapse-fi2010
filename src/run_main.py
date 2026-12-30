import time,pickle,os
from pipeline import *
os.makedirs('results',exist_ok=True)
D=build(90,10,30)
for k,i in D['idx'].items(): print(k,len(i),'positives',int(D['y'][i].sum()),'events',len(set(D['ev'][i])-{-1}),flush=True)
P={}
def save(): pickle.dump(P,open('results/preds.pkl','wb'))
for n in ['Current-state rule','Current-state logit','HAR logit','Self-exciting (Hawkes-type) logit','Microstructure logit','Random forest','XGBoost','XGBoost without spread/depth state']:
    P[n]=[baselines(D,[n])[n]]; save()
    print(n,average_precision_score(D['y'][D['idx']['test']],P[n][0][1]),flush=True)
for kind in ['TCN+LSTM+Attention','LSTM','LSTM+Attention','TCN+LSTM','TCN','DeepLOB']:
    for seed in range(3 if kind=='DeepLOB' else 5):
        t=time.time(); pv,pt,ep,npar=train_net(D,kind,seed)
        P.setdefault(kind,[]).append((pv,pt)); save()
        print(kind,seed,'val',round(average_precision_score(D['y'][D['idx']['val']],pv),4),'test',round(average_precision_score(D['y'][D['idx']['test']],pt),4),ep,npar,round(time.time()-t),'s',flush=True)
print('DONE')
