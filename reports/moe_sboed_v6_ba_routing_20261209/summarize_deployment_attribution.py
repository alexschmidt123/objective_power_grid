import numpy as np
from pathlib import Path
from scipy.stats import spearmanr
p=Path(__file__).parent; r=np.load(p/'diagnostic.npz')
def stat(x):
 x=np.asarray(x); return np.round([x.mean(),x.std(ddof=1)/np.sqrt(len(x))],5)
names=('learned','learned_fixed','neutral_noise','learned_mean','independent_uniform')
for k in names:
 print(k,'EIG+MCSE',stat(r[k][:,-1]))
for i,j in [('learned','independent_uniform'),('learned','learned_fixed'),('learned_fixed','independent_uniform'),('learned','neutral_noise'),('neutral_noise','learned_fixed'),('learned_mean','learned_fixed'),('learned','learned_mean')]:
 d=r[i]-r[j]
 print(i,'minus',j,'terminal',stat(d[:,-1]),'by stages 5..30',np.round(d[:,4::5].mean(0),4))
for k in ['learned','independent_uniform']:
 z=r[k][:,-1]; geom=r[k+'_geometry']; far=geom[:,1]; eigmin=geom[:,2]; ba=r[k+'_posterior']
 edges=np.quantile(far,[0,.25,.5,.75,1]); q=np.searchsorted(edges[1:-1],far)
 print(k,'max of closest distances edges',edges)
 for group in range(4):
  mask=q==group;print('quartile',group, 'EIG',stat(z[mask]),'stages',np.round(r[k][mask,4::5].mean(0),3),'frac below10',np.mean(z[mask]<10),'weakest Fisher eigenvalue (median)',np.median(eigmin[mask]))
 print('below10, medianEIG, within.1 cap',np.mean(z<10),np.median(z),np.mean(z>np.log(1000001)-.1))
 print('group with eig<10 contribution normalized',np.maximum(0,13-z[z<10]).sum()/len(z))
 print('BA mean, median label shift, mean label-sym score boost',ba[:,0].mean(),np.median(abs(ba[:,0]-ba[:,1])),(np.logaddexp(ba[:,0],ba[:,1])-np.log(2)-ba.mean(1)).mean())
 print('corr far vs eig',spearmanr(far,z).statistic)
m=r['mean_logits'];sig=.15
for lo,hi in [(0,15),(15,20),(20,30)]:
 v=m[:,lo:hi].var(0).mean();print('stages',lo+1,hi,'case SD per route dim RMS',np.sqrt(v),'exploration SD',sig,'case-share',v/(v+sig*sig))
f=r['learned_geometry'][:,1]-r['independent_uniform_geometry'][:,1]; dz=r['learned'][:,-1]-r['independent_uniform'][:,-1]
print('matched-cases spearman distance difference vs score difference',spearmanr(f,dz).statistic)
for mask in [f<np.quantile(f,.25),f>np.quantile(f,.75)]:
 print('quartile of distance difference',np.median(f[mask]),'gap',stat(dz[mask]))
th=r['truth'].reshape(-1,2,2)
radius=np.linalg.norm(th,axis=-1).max(-1)
sep=np.linalg.norm(th[:,0]-th[:,1],axis=-1)
for k in ('learned','independent_uniform'):
 far=r[k+'_geometry'][:,1]; z=r[k][:,-1]
 groups=[np.argsort(far)[:500],np.argsort(far)[-500:]]
 for mask in groups:
  print(k,'near/far radius,source separation,BA,EIG',np.round([radius[mask].mean(),sep[mask].mean(),r[k+'_posterior'][mask,0].mean(),z[mask].mean()],3))
 # Compare the better/worse approached halves within cells of similar source radius and separation.
 bins=lambda x:np.searchsorted(np.quantile(x,[.25,.5,.75]),x)
 cell=bins(radius)*4+bins(sep)
 contrast=0
 for c in np.unique(cell):
  ids=np.flatnonzero(cell==c); ids=ids[np.argsort(far[ids])]
  n=len(ids)//2
  if n:contrast+=len(ids)/len(z)*(z[ids[:n]].mean()-z[ids[-n:]].mean())
 print(k,'near minus far EIG adjusted for radius/separation quartiles',contrast)
