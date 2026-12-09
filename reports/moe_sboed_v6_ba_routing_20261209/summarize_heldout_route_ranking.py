import numpy as np
from pathlib import Path
a=np.load(Path(__file__).with_name('audit.npz'))
rng=np.random.default_rng(91744720)
n=len(a['ess'])
resamples=rng.integers(n,size=(10000,n))
def report(key,x):
    x=np.asarray(x)
    print(key,round(x.mean(),5),'95% CI',np.round(np.quantile(x[resamples].mean(1),[.025,.975]),5))
print('prefix ESS [min, median, max]',np.quantile(a['ess'],[0,.5,1]))
for k in range(2):
    delta=a['outcomes'][k,0]-a['outcomes'][k,1]
    print(['native','deliberate'][k],'median design displacement',np.median(a['shift'][k]),'distance quantiles',np.quantile(a['shift'][k],[.25,.75,.95]))
    first,second=(x.mean(1) for x in np.split(delta,2,axis=1))
    tie=lambda x:(np.sign(x)+1)/2
    def agree(x,y):return (1+np.sign(x)*np.sign(y))/2
    report('cross-fit BA choice vs sPCE choice',.5*(agree(first[:,0],second[:,1])+agree(second[:,0],first[:,1])))
    report('cross-fit sPCE choice vs sPCE choice',agree(first[:,1],second[:,1]))
    report('cross-fit BA preferred minus BA rejected, sPCE nats',.5*(np.sign(first[:,0])*second[:,1]+np.sign(second[:,0])*first[:,1]))
    report('cross-fit sPCE preferred minus sPCE rejected, sPCE nats',.5*(np.sign(first[:,1])*second[:,1]+np.sign(second[:,1])*first[:,1]))
    report('same continuation BA/sPCE agreement',agree(delta[:,:,0],delta[:,:,1]).mean(1))
    print('median abs mean paired difference (BA,sPCE)',np.median(np.abs(delta.mean(1)),axis=0))
