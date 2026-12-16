"""Check of the pooled standard error of the replicate certificate.

Fixes the 60 k-means units of the group-sample regime, re-partitions every unit into bags 200 times and
compares the error of the mean replicate value on a random half of the bags with its pooled standard error.
Writes results/E15_se_check.csv.
"""
import os, sys
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'experiments')); sys.path.insert(0, ROOT)
rows = []
import run_sampling as R
from llpcp.bags import pool_embedding
from llpcp import sampling as S
from sklearn.cluster import MiniBatchKMeans
for name in ['satimage','covertype','pendigits']:
    d=R.get_model_probs(name,seed=0); Z=pool_embedding(d['X']); y=d['y']; P=d['P']; K=int(d['K'])
    g=MiniBatchKMeans(60,random_state=0,n_init=3).fit_predict(Z)
    s=1-P[np.arange(len(y)),y]; lam=np.quantile(s,0.9)
    inset=(1-P<=lam); 
    for n in [8,32]:
        est=[];se=[];tru=[]
        for rep in range(200):
            rng=np.random.default_rng(rep)
            A=[];B=[];U=[];cov=[]
            for u in range(60):
                idx=rng.permutation(np.where(g==u)[0]); nb=len(idx)//n
                nb=nb//2  # calibration half
                for b in range(nb):
                    ii=idx[b*n:(b+1)*n]
                    A.append(inset[ii].sum(0)); B.append(np.bincount(y[ii],minlength=K)); U.append(u)
                    cov.append(inset[ii,y[ii]].mean())
            A=np.array(A);B=np.array(B);U=np.array(U)
            psi,ok=S.rc_values(A,B,n,U)
            # design target: weighted unit coverage
            w=np.bincount(U[ok],minlength=60); cu=np.array([inset[g==u,y[g==u]].mean() for u in range(60)])
            tru.append((w*cu).sum()/w.sum())
            est.append(psi[ok].mean()); se.append(psi[ok].std(ddof=1)/np.sqrt(ok.sum()))
        est=np.array(est);tru=np.array(tru);se=np.array(se)
        zz=(est-tru)/se
        rows.append(dict(dataset=name, n=n, bias=(est-tru).mean(), sd_err=(est-tru).std(), mean_se=se.mean(), exceed=(zz>1.2816).mean(), bags=int(ok.sum())))
        print(name,n,'bias %.4f'%(est-tru).mean(),'sd(err) %.4f'%(est-tru).std(),'mean se %.4f'%se.mean(),'P(z>1.28) %.3f'%(zz>1.2816).mean(), 'm_ok',ok.sum())
pd.DataFrame(rows).to_csv(os.path.join(ROOT, 'results', 'E15_se_check.csv'), index=False)
