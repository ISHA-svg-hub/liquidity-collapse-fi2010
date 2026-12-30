import sys,pickle,matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import precision_recall_curve
from pipeline import *
D=build(90,10,30); P=pickle.load(open('results/preds.pkl','rb'))
te=D['idx']['test']; y=D['y'][te]; ev=D['ev'][te]; lead=D['lead'][te]; stock=D['stock'][te]
models=['Current-state logit','Microstructure logit','XGBoost','LSTM','TCN+LSTM+Attention']
rows=[]
for k in range(5):
    m=stock==k; r=dict(stock=k+1,base=y[m].mean(),episodes=len(set(ev[m])-{-1}))
    for n in models: r[n]=np.mean([average_precision_score(y[m],p[m]) for _,p in P[n]])
    rows.append(r)
pd.DataFrame(rows).to_csv('results/stock.csv',index=False); print(pd.DataFrame(rows).round(3).to_string())
def recall_at(p,rate):
    al=np.zeros(len(p),bool); al[np.argsort(-p,kind='stable')[:int(rate*len(p))]]=True
    hit=set(ev[al&(ev>=0)]); return len(hit)/len(set(ev[ev>=0]))
rates=[.005,.01,.02,.03,.05,.075,.1,.15,.2]
op=pd.DataFrame({n:[np.mean([recall_at(p,r) for _,p in P[n]]) for r in rates] for n in models},index=rates); op.to_csv('results/operating.csv'); print(op.round(2))
plt.rcParams.update({'font.family':'Liberation Serif','font.size':8,'axes.spines.top':False,'axes.spines.right':False})
lab={'TCN+LSTM+Attention':'TCN+LSTM+Attention (proposed)'}
sty=dict(zip(models,[('#08306b','-','o'),('#2171b5','--','s'),('#238b45','-.','^'),('#d94801',':','D'),('#cb181d','-','v')]))
def save(fig,n): fig.tight_layout(pad=0.3); fig.savefig(f'results/{n}.png',dpi=400); plt.close(fig)
fig,ax=plt.subplots(figsize=(3.4,2.5))
for n in models:
    c,ls,mk=sty[n]; ax.plot([100*r for r in rates],100*op[n],c=c,ls=ls,marker=mk,ms=3,lw=1.1,label=lab.get(n,n))
ax.set(xlabel='Share of samples raising an alarm (%)',ylabel='Collapse episodes detected (%)',ylim=(0,100)); ax.legend(fontsize=6,frameon=False,loc='lower right'); save(fig,'op')
fig,ax=plt.subplots(figsize=(3.4,2.5))
for n in models:
    pr,rc,_=precision_recall_curve(y,P[n][0][1]); c,ls,_=sty[n]; ax.plot(rc,pr,c=c,ls=ls,lw=1,label=lab.get(n,n))
ax.axhline(y.mean(),c='k',lw=.6,ls=':',label='No skill'); ax.set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,.4)); ax.legend(fontsize=6,frameon=False); save(fig,'pr_paper')
# an actual test episode, chosen by a fixed rule: the first test onset with 80 samples of history and 30 after
c_sp,c_d=D['cols'].index('s'),D['cols'].index('d')
for o in sorted(set(ev[ev>=0])):
    if D['seg'][o-80]==D['seg'][o+30]: break
x=np.arange(-80,31); fig,a=plt.subplots(2,1,figsize=(3.4,2.5),sharex=True)
for ax,col,name in ((a[0],c_sp,'Spread / threshold'),(a[1],c_d,'Depth ratio')):
    ax.plot(x,D['F'][o+x,col],c='#08306b',lw=1); ax.axvline(0,c='#cb181d',lw=.8); ax.axvspan(-30,0,color='#cb181d',alpha=.08); ax.set_ylabel(name)
a[0].axhline(1,c='k',ls=':',lw=.7); s=int(D['stock'][o]); th=thresholds(90,10)[s]; a[1].axhline(th['td'],c='k',ls=':',lw=.7)
a[1].set_xlabel('Samples relative to collapse onset'); save(fig,'episode'); print('episode stock',s+1)
# pipeline diagram (single column)
fig,ax=plt.subplots(figsize=(3.4,2.9)); ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis('off')
boxes=['Limit order book: 10 price levels per side (FI-2010)','Causal features; thresholds from training data only','Onset labels: new collapse within the next 30 samples','Models: state, HAR and self-exciting logits,\ntree ensembles, deep networks','Evaluation: AUC-PR, episode recall,\nblock-bootstrap intervals']
for i,t in enumerate(boxes):
    y0=83-i*20; ax.add_patch(FancyBboxPatch((3,y0),94,12,boxstyle='round,pad=1',fc='#eef3fa',ec='#08306b',lw=.8))
    ax.text(50,y0+6,t,ha='center',va='center',fontsize=7.5)
    if i<4: ax.annotate('',xy=(50,y0-6.8),xytext=(50,y0-1.2),arrowprops=dict(arrowstyle='->',lw=.8))
save(fig,'pipe')
