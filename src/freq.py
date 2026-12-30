from common import *
segs=list(segments(*FILES[0]))
assert max(s for s,_ in segs)==4
for qs,qd in [(95,5),(90,10),(85,15),(80,20)]:
    tot=on=ep=0
    for k in range(5):
        S=[state(X) for s,X in segs if s==k]
        ts=np.percentile(np.r_[tuple(x[1] for x in S)],qs); dd=np.r_[tuple(x[2] for x in S)]; td=np.nanpercentile(dd,qd)
        for _,sp,d in S:
            c=(sp>ts)&(d<td); tot+=len(c); on+=c.sum()
            prev=pd.Series(c.astype(float)).shift(1).rolling(30,min_periods=1).max().fillna(0).values
            ep+=(c&(prev==0)).sum()
    print(qs,qd,f'state {on} ({on/tot:.2%}) onsets {ep}')
