"""Plot recorded prefix scores; no model execution."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
q=Path.home()/'information_experts_1202'
fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True,constrained_layout=True)
for hi,h in enumerate([15,30]):
    ax=axs[hi]
    for learned in (True,False):
        i=2*hi+int(not learned)
        for cur in (True,False):
            p=(q/'batched') if cur else (Path.home()/'channel_information_1201')
            d=Path((p/f'full-{i}').read_text().strip())
            y=np.load(d/'canonical_curves.npy').mean(0)
            ax.plot(range(1,h+1),y,color='#09678a' if learned else '#ae552c',ls='-' if cur else '--',lw=2,
                    label=('Current' if cur else 'Previous')+(' learned' if learned else ' uniform'))
    ax.set(xlabel='Completed designs',title=f'T = {h}',xlim=(1,h),ylim=(0,12))
    ax.grid(axis='y',alpha=.24)
axs[0].set_ylabel('Mean cumulative sPCE (nats)')
axs[0].legend(fontsize=8)
fig.savefig(q/'posthoc_prefixes.png',dpi=160)
