"""Liquidity-collapse onset prediction on FI-2010 (DecPre, no auction). All features are causal."""
import numpy as np,pandas as pd,torch,torch.nn as nn,json,sys,time,copy
from scipy.signal import lfilter
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,average_precision_score
import xgboost as xgb
from common import *
T,GAP,VALFRAC=50,30,0.15
torch.set_num_threads(2)

def thresholds(qs,qd):
    """Per-stock spread/depth thresholds and LOB scaling from the fitting part (first 85%) of training data."""
    segs=list(segments(*FILES[0])); out={}
    for k in range(5):
        X=np.vstack([x for s,x in segs if s==k]); n=int(len(X)*(1-VALFRAC))
        st=[state(x) for s,x in segs if s==k]
        sp=np.r_[tuple(a[1] for a in st)][:n]; d=np.r_[tuple(a[2] for a in st)][:n]
        out[k]=dict(ts=np.percentile(sp,qs),td=np.nanpercentile(d,qd),mu=X[:n].mean(0),sd=X[:n].std(0)+1e-12,n_fit=n)
    return out

def seg_features(X,th):
    mid,sp,d=state(X); c=(sp>th['ts'])&(d<th['td'])
    a,av,b,bv=X[:,0],X[:,1],X[:,2],X[:,3]
    av5,bv5=X[:,1:20:4].sum(1),X[:,3:20:4].sum(1)
    roll=lambda v,w:pd.Series(v).rolling(w,min_periods=1)
    s=sp/th['ts']; dr=np.nan_to_num(d,nan=1.0)
    d5=(av5+bv5)/pd.Series(av5+bv5).shift(1).rolling(100,min_periods=1).mean().bfill().values
    ofi=np.zeros(len(X))
    ofi[1:]=((b[1:]>=b[:-1])*bv[1:]-(b[1:]<=b[:-1])*bv[:-1]-(a[1:]<=a[:-1])*av[1:]+(a[1:]>=a[:-1])*av[:-1])
    ofi=ofi/(roll(av+bv,100).mean().values)
    ret=np.r_[0,np.diff(np.log(mid))]*1e4
    base={'s':s,'d':dr,'d5':d5,'imb1':(bv-av)/(bv+av),'imb5':(bv5-av5)/(bv5+av5),'ofi':np.clip(ofi,-10,10),
          'ret':ret,'absret':np.abs(ret),'dspread':np.r_[0,np.diff(s)]}
    F=dict(base)
    for w in (10,50,500):
        for k in ('s','d','d5','imb1','ofi','absret'):
            F[f'{k}_m{w}']=roll(base[k],w).mean().values
        F[f's_max{w}']=roll(s,w).max().values; F[f'd_min{w}']=roll(dr,w).min().values
    # self-excitation terms (Hawkes-type exponential kernels)
    for name,ev in (('col',c),('wide',sp>th['ts']),('thin',dr<th['td'])):
        for tau in (10,100,1000):
            F[f'hk_{name}{tau}']=np.log1p(lfilter([1],[1,-np.exp(-1/tau)],ev.astype(float)))
    return pd.DataFrame(F),c

def build(qs,qd,H):
    th=thresholds(qs,qd); parts=[]; offset=0
    for split,key in FILES:
        seen={k:0 for k in range(5)}
        for stock,X in segments(split,key):
            F,c=seg_features(X,th[stock]); n=len(X)
            onset=c&(pd.Series(c.astype(float)).shift(1).rolling(GAP,min_periods=1).max().fillna(0).values==0)
            y=np.zeros(n,np.int8); ev=np.full(n,-1); lead=np.zeros(n,int)
            for o in np.where(onset)[0]:
                lo=max(0,o-H); y[lo:o]=1; ev[lo:o]=offset+o; lead[lo:o]=o-np.arange(lo,o)
            recent=pd.Series(c.astype(float)).rolling(GAP,min_periods=1).max().values>0
            ok=(~recent)&(np.arange(n)>=100)&(np.arange(n)<n-H)
            pos=seen[stock]+np.arange(n); seen[stock]+=n
            sp=np.full(n,split,object)
            if split=='train':
                sp=np.where(pos<th[stock]['n_fit'],'train','val').astype(object)
                ok&=~((pos>=th[stock]['n_fit']-H)&(pos<th[stock]['n_fit']))  # purge
            raw=((X[:,:40]-th[stock]['mu'][:40])/th[stock]['sd'][:40]).astype(np.float32)
            parts.append(dict(F=F.values.astype(np.float32),raw=raw,y=y,ev=ev,lead=lead,ok=ok,split=sp,
                              stock=np.full(n,stock),seg=np.full(n,len(parts)),cols=list(F.columns)))
            offset+=n
    D={k:np.concatenate([p[k] for p in parts]) for k in parts[0] if k!='cols'}
    D['cols']=parts[0]['cols']
    start=np.zeros(len(D['y']),int); s=D['seg']; first=np.r_[0,np.where(np.diff(s))[0]+1]
    for f in first: start[s==s[f]]=f
    ok=D['ok']&(np.arange(len(s))-start>=T-1)
    D['idx']={k:np.where(ok&(D['split']==k))[0] for k in ('train','val','d8','d9','d10')}
    D['idx']['test']=np.r_[D['idx']['d8'],D['idx']['d9'],D['idx']['d10']]
    mu=D['F'][D['idx']['train']].mean(0); sd=D['F'][D['idx']['train']].std(0)+1e-6
    D['Z']=np.clip((D['F']-mu)/sd,-8,8).astype(np.float32)
    D['rawz']=np.clip(D['raw'],-8,8)
    return D

# ---------- baselines ----------
def cols(D,pred): return [i for i,c in enumerate(D['cols']) if pred(c)]
def baselines(D,which,seed=0):
    tr,va,te=(D['idx'][k] for k in ('train','val','test')); y=D['y'][tr]
    sets={'Current-state logit':cols(D,lambda c:c in('s','d')),
          'HAR logit':cols(D,lambda c:c in('s','d','s_m10','d_m10','s_m50','d_m50','s_m500','d_m500')),
          'Self-exciting (Hawkes-type) logit':cols(D,lambda c:c.startswith('hk_') or c in('s','d')),
          'Microstructure logit':list(range(len(D['cols'])))}
    out={}
    for name in which:
        if name=='Current-state rule':
            p=D['F'][:,D['cols'].index('s')]-D['F'][:,D['cols'].index('d')]
            out[name]=(p[va],p[te]); continue
        if name in sets:
            c=sets[name]; m=LogisticRegression(C=0.1,max_iter=3000).fit(D['Z'][tr][:,c],y)
            out[name]=(m.predict_proba(D['Z'][va][:,c])[:,1],m.predict_proba(D['Z'][te][:,c])[:,1]); continue
        c=list(range(len(D['cols'])))
        if name=='XGBoost without spread/depth state':
            c=cols(D,lambda c:c.split('_')[0] in('imb1','imb5','ofi','ret','absret'))
        if name=='Random forest':
            m=RandomForestClassifier(300,min_samples_leaf=200,max_features='sqrt',n_jobs=2,random_state=seed)
        else:
            m=xgb.XGBClassifier(n_estimators=600,max_depth=3,learning_rate=0.02,subsample=0.8,colsample_bytree=0.7,
                min_child_weight=50,reg_lambda=10,eval_metric='aucpr',early_stopping_rounds=50,n_jobs=2,random_state=seed)
        kw={} if name=='Random forest' else dict(eval_set=[(D['F'][va][:,c],D['y'][va])],verbose=False)
        m.fit(D['F'][tr][:,c],y,**kw)
        out[name]=(m.predict_proba(D['F'][va][:,c])[:,1],m.predict_proba(D['F'][te][:,c])[:,1])
    return out

# ---------- deep models ----------
class CausalConv(nn.Module):
    def __init__(s,i,o,dil):
        super().__init__(); s.pad=2*dil; s.c=nn.Conv1d(i,o,3,dilation=dil)
    def forward(s,x): return torch.relu(s.c(nn.functional.pad(x,(s.pad,0))))
class Net(nn.Module):
    def __init__(s,nf,tcn=True,lstm=True,att=True,h=48):
        super().__init__()
        s.tcn=nn.Sequential(CausalConv(nf,32,1),CausalConv(32,32,2),CausalConv(32,32,4)) if tcn else None
        ci=32 if tcn else nf
        s.lstm=nn.LSTM(ci,h,batch_first=True) if lstm else None
        o=h if lstm else ci
        s.att=nn.Sequential(nn.Linear(o,32),nn.Tanh(),nn.Linear(32,1,bias=False)) if att else None
        s.head=nn.Sequential(nn.Dropout(0.3),nn.Linear(o*(2 if att else 1),1))
    def forward(s,x):
        if s.tcn is not None: x=s.tcn(x.transpose(1,2)).transpose(1,2)
        if s.lstm is not None: x,_=s.lstm(x)
        last=x[:,-1]
        if s.att is not None:
            w=torch.softmax(s.att(x),1); last=torch.cat([(w*x).sum(1),last],1)
        return s.head(last).squeeze(-1)
class DeepLOB(nn.Module):
    """Zhang, Zohren & Roberts (2019) architecture with a binary output, 40 raw LOB inputs."""
    def __init__(s):
        super().__init__()
        act=lambda c:nn.Sequential(nn.LeakyReLU(0.01),nn.BatchNorm2d(c))
        def block(i,k,st):
            return nn.Sequential(nn.Conv2d(i,16,k,st),act(16),nn.Conv2d(16,16,(4,1),padding='same'),act(16),
                                 nn.Conv2d(16,16,(4,1),padding='same'),act(16))
        s.c=nn.Sequential(block(1,(1,2),(1,2)),block(16,(1,2),(1,2)),block(16,(1,10),1))
        br=lambda k:nn.Sequential(nn.Conv2d(16,32,1),act(32),nn.Conv2d(32,32,(k,1),padding='same'),act(32))
        s.i1,s.i2=br(3),br(5)
        s.i3=nn.Sequential(nn.MaxPool2d((3,1),1,(1,0)),nn.Conv2d(16,32,1),act(32))
        s.lstm=nn.LSTM(96,64,batch_first=True); s.head=nn.Linear(64,1)
    def forward(s,x):
        x=s.c(x.unsqueeze(1)); x=torch.cat([s.i1(x),s.i2(x),s.i3(x)],1).squeeze(-1).transpose(1,2)
        return s.head(s.lstm(x)[0][:,-1]).squeeze(-1)

def windows(A,i): return torch.from_numpy(A[i[:,None]+np.arange(-T+1,1)[None,:]])
def predict(m,A,i):
    m.eval()
    with torch.no_grad(): return np.concatenate([torch.sigmoid(m(windows(A,i[j:j+2048]))).numpy() for j in range(0,len(i),2048)])
def train_net(D,kind,seed,epochs=15,patience=4):
    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    A=D['rawz'] if kind=='DeepLOB' else D['Z']; nf=A.shape[1]
    m={'DeepLOB':lambda:DeepLOB(),'LSTM':lambda:Net(nf,False,True,False),'TCN':lambda:Net(nf,True,False,False),
       'LSTM+Attention':lambda:Net(nf,False,True,True),'TCN+LSTM':lambda:Net(nf,True,True,False),
       'TCN+LSTM+Attention':lambda:Net(nf)}[kind]()
    tr,va,te=(D['idx'][k] for k in ('train','val','test'))
    P,N=tr[D['y'][tr]==1],tr[D['y'][tr]==0]
    opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-2); best=-1; bad=0
    for ep in range(epochs):
        m.train()
        i=np.r_[P,rng.choice(N,min(len(N),4*len(P)),replace=False)]; rng.shuffle(i)
        for j in range(0,len(i),256):
            b=i[j:j+256]; opt.zero_grad()
            loss=nn.functional.binary_cross_entropy_with_logits(m(windows(A,b)),torch.from_numpy(D['y'][b].astype(np.float32)))
            loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
        ap=average_precision_score(D['y'][va],predict(m,A,va))
        if ap>best: best,state_,bad=ap,copy.deepcopy(m.state_dict()),0
        else: bad+=1
        if bad>=patience: break
    m.load_state_dict(state_)
    return predict(m,A,va),predict(m,A,te),ep+1,sum(p.numel() for p in m.parameters())
