"""Scientific summary figures from completed, frozen paired comparisons."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from xrdbench.io import read_json

p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();root=Path(a.root)
out=root/'reference_comparison';pairs=read_json(root/'paired_comparisons.json')
configs=[('rutile','calibrated','R-C'),('rutile','blind','R-B'),('zno','calibrated','Z-C'),('zno','blind','Z-B')]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,2,figsize=(10,7.2))
for ax,(task,track,label) in zip(axs.flat,configs):
    for mode,color,marker in [('raw','#36454f','o'),('svgd5','#438e9e','o'),('svgd10','#076b87','s'),
                              ('gd10','#b87532','^'),('topk','#b14c45','x'),('numerical','#5d4884','*')]:
        path=(root/'evaluation'/task/track/'reference'/'test'/'numerical' if mode=='numerical' else
              root/'evaluation'/task/track/'p2_step0.03'/'test'/'cvae'/mode)
        r=read_json(path/'metrics.json')['groups']['v2'];x=r['empirical_es'];y=r['coverage90']
        err=np.array([[x['mean']-x['ci95'][0]],[x['ci95'][1]-x['mean']]])
        ax.errorbar(x['mean'],y['mean'],xerr=err,fmt=marker,color=color,capsize=2,label=mode,
                    markersize=8 if mode=='numerical' else 6,alpha=.9)
    ax.axhline(90,color='#777777',linestyle='--',linewidth=.8)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    ax.set_title(label);ax.set_xlabel('Empirical ES (lower is better)');ax.set_ylabel('Marginal C90 (%)')
axs[0,0].legend(fontsize=8,ncol=2,loc='best')
fig.suptitle('cVAE proposal: distribution score and coverage on physics128 v2',fontsize=12)
fig.tight_layout();fig.savefig(out/'score_coverage.png',dpi=180);fig.savefig(out/'score_coverage.pdf');plt.close(fig)

fig,axs=plt.subplots(1,4,figsize=(11,3.6),sharey=True)
for ax,(task,track,label) in zip(axs,configs):
    for i,method in enumerate(('mdn','nsf','cvae','p1')):
        r=next(x for x in pairs if x['task']==task and x['track']==track and x['stage']=='P2' and
               x['method']==method and x['mode']=='svgd10' and Path(x['against']).name=='raw')['differences']['v2']['empirical_es']
        ax.errorbar(r['mean'],i,xerr=np.array([[r['mean']-r['ci95'][0]],[r['ci95'][1]-r['mean']]]),
                    fmt='o',color='#076b87',capsize=3)
    ax.axvline(0,color='#777777',linewidth=.8);ax.set_title(label);ax.set_yticks(range(4),['MDN','NSF','cVAE','P1'])
    ax.set_xlabel('SVGD10 − raw ES');ax.ticklabel_format(axis='x',style='sci',scilimits=(-2,2))
axs[0].invert_yaxis();fig.suptitle('Paired structure bootstrap: 95% intervals (single training seed)',fontsize=11)
fig.tight_layout();fig.savefig(out/'paired_svgd.png',dpi=180);fig.savefig(out/'paired_svgd.pdf');plt.close(fig)
print(dict(figures=['score_coverage','paired_svgd']))
