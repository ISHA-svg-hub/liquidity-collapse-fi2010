import numpy as np,glob,pandas as pd
def load(n): return np.load(glob.glob(f'data/{n}*.npy')[0])
for n in ['Train','Test_Dst_NoAuction_DecPre_CF_7','Test_Dst_NoAuction_DecPre_CF_8','Test_Dst_NoAuction_DecPre_CF_9']:
    X=load(n); a,av,b=X[:,0],X[:,1],X[:,2]; mid=(a+b)/2
    r=np.abs(np.diff(mid)/mid[:-1]); j=np.where(r>0.008)[0]+1
    print(n,len(X))
    s=[0,*j,len(X)]
    for i in range(len(s)-1):
        m=slice(s[i],s[i+1]); sp=(a[m]-b[m])/mid[m]*1e4; d=X[m,1]+X[m,3]
        print(f'  {s[i]:7d} len {s[i+1]-s[i]:6d} mid {mid[m].mean():.4f} spread med {np.median(sp):.1f} p95 {np.percentile(sp,95):.1f} depth med {np.median(d):.4f} jump {r[s[i]-1] if i else 0:.3f}')
