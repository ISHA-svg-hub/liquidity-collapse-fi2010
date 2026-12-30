import numpy as np,glob,pandas as pd
FILES=[('train','Train'),('d8','Test_Dst_NoAuction_DecPre_CF_7'),('d9','Test_Dst_NoAuction_DecPre_CF_8'),('d10','Test_Dst_NoAuction_DecPre_CF_9')]
def segments(split,key):
    """yield (stock, X[n,40]) contiguous segments. Price jumps >20% = new stock, >0.8% = session break."""
    X=np.load(glob.glob(f'data/{key}*.npy')[0]); mid=(X[:,0]+X[:,2])/2
    r=np.r_[0,np.abs(np.diff(mid)/mid[:-1])]
    cuts=[0,*np.where(r>0.008)[0],len(X)]; stock=0
    for a,b in zip(cuts[:-1],cuts[1:]):
        if a and r[a]>0.2: stock+=1
        yield stock,X[a:b]
def state(X):
    mid=(X[:,0]+X[:,2])/2; spread=(X[:,0]-X[:,2])/mid*1e4
    top=pd.Series(X[:,1]+X[:,3])
    d=(top/top.shift(1).rolling(100,min_periods=100).mean()).values
    return mid,spread,d
