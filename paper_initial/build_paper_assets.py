"""Build paper tables/figures from the frozen report and local result archives.

Run with Python and the documented paper dependencies. No training is performed.
"""
import csv
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / 'reports' / 'physics_pilot'
OUT = ROOT / 'generated'
OUT.mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'review' / 'mpl_cache'))
CONFIGS = [('rutile', 'blind', 'R-B'), ('rutile', 'calibrated', 'R-C'),
           ('zno', 'blind', 'Z-B'), ('zno', 'calibrated', 'Z-C')]
REPORT = (RESULTS / 'baseline_tables.tex').read_text()
MATRIX = list(csv.DictReader((RESULTS / 'matrix.csv').open()))
PAIRS = json.loads((RESULTS / 'paired_comparisons.json').read_text())
REFPAIRS = json.loads((RESULTS / 'reference_comparison/paired.json').read_text())


def report_table(label):
    start = REPORT.index('\\label{' + label + '}')
    start = REPORT.index('\\midrule', start) + len('\\midrule')
    stop = REPORT.index('\\bottomrule', start)
    rows = []
    for line in REPORT[start:stop].splitlines():
        if ' & ' not in line:
            continue
        cells = [re.sub(r'\\textbf\{([^}]+)\}', r'\1', c.strip())
                 for c in line.replace('\\\\', '').split('&')]
        rows.append(cells)
    return rows


def write_rows(name, rows):
    lines = []
    last_group = None
    for row in rows:
        if row[0] and last_group is not None and row[0] != last_group:
            lines.append(r'\addlinespace[2pt]')
        if row[0]: last_group = row[0]
        lines.append(' & '.join(row) + r' \\')
    (OUT / name).write_text('\n'.join(lines) + '\n')


def entry(task, track, stage, method, mode='raw'):
    matches = [r for r in MATRIX if r['task'] == task and r['track'] == track
               and r['stage'] == stage and r['method'] == method and r['mode'] == mode]
    assert len(matches) == 1, (task, track, stage, method, mode)
    return matches[0]


def pair(task, track, method, mode, against, stage='P2', metric='empirical_es'):
    r = [r for r in PAIRS if r['task'] == task and r['track'] == track
         and r['stage'] == stage and r['method'] == method and r['mode'] == mode
         and r['against'].endswith('/' + against)]
    assert len(r) == 1
    return r[0]['differences']['v2'][metric]


def interval(v, digits=5):
    return f"{v['mean']:+.{digits}f} [{v['ci95'][0]:+.{digits}f}, {v['ci95'][1]:+.{digits}f}]"


fair = report_table('tab:fair_v02')
assert len(fair) == 16
names = {'ConvNeXt1D': 'Point regressor', 'ConvNeXt-MDN8': 'MDN',
         'ConvNeXt-NSF': 'NSF', 'ConvNeXt-cVAE': 'cVAE'}
rows = []
for cfg in [c[2] for c in CONFIGS]:
    block = [r for r in fair if r[0] == cfg]
    min_mre = min(float(r[2]) for r in block)
    min_es = min(float(r[5]) for r in block if r[5] != 'n/a')
    for n, r in enumerate(block):
        mre = f'{float(r[2]):.3f}'
        es = '--' if r[5] == 'n/a' else f'{float(r[5]):.5f}'
        if float(r[2]) == min_mre: mre = r'\textbf{' + mre + '}'
        if r[5] != 'n/a' and float(r[5]) == min_es: es = r'\textbf{' + es + '}'
        rows.append([cfg if n == 0 else '', names[r[1]], mre, es,
                     '--' if r[6] == 'n/a' else f'{float(r[6]):.2f}',
                     '--' if r[7] == 'n/a' else f'{float(r[7]):.2f}'])
write_rows('fair_rows.tex', rows)

rows = []
for task, track, cfg in CONFIGS:
    for n, (mode, label) in enumerate([('raw', 'cVAE'), ('svgd10', '+ SVGD10'),
                                      ('reference', 'Numerical reference')]):
        r = (entry(task, track, 'reference', 'numerical') if mode == 'reference'
             else entry(task, track, 'P2', 'cvae', mode))
        rows.append([cfg if n == 0 else '', label, f"{float(r['v2_mre_percent']):.3f}",
                     f"{float(r['v2_empirical_es']):.5f}",
                     f"{float(r['v2_coverage90']):.2f}", f"{float(r['v2_width90']):.2f}"])
write_rows('refinement_rows.tex', rows)

rows = []
for task, track, cfg in CONFIGS:
    for method in ['mdn', 'nsf', 'cvae', 'p1']:
        raw = entry(task, track, 'P2', method)
        svgd = entry(task, track, 'P2', method, 'svgd10')
        v = pair(task, track, method, 'svgd10', 'raw')
        assert v['ci95'][1] < 0
        rows.append([cfg, {'mdn':'MDN', 'nsf':'NSF', 'cvae':'cVAE', 'p1':'Training-selected cVAE'}[method],
                     f"{float(raw['v2_empirical_es']):.5f}", f"{float(svgd['v2_empirical_es']):.5f}",
                     interval(v), f"{float(raw['v2_coverage90']):.2f} / {float(svgd['v2_coverage90']):.2f}"])
write_rows('paired_rows.tex', rows)

rows=[]
for task,track,cfg in CONFIGS:
    cells=[cfg]
    for method in ['mdn','nsf','cvae']:
        v=pair(task,track,method,'svgd10','raw')
        cells.append(f"{1000*v['mean']:+.2f} [{1000*v['ci95'][0]:+.2f}, {1000*v['ci95'][1]:+.2f}]")
    rows.append(cells)
write_rows('baseline_paired_rows.tex',rows)

rows = []
for task, track, cfg in CONFIGS:
    rows.append([cfg] + [f"{float(entry(task,track,'P1',m)['v2_official_iid_es']):.5f} / "
                        f"{float(entry(task,track,'P1',m)['v2_coverage90']):.2f}"
                        for m in ['base','feedback','vi','feedback_vi','naive','feedback_vi_01']])
write_rows('training_rows.tex', rows)
rows=[]
for method,label in [('base','Continuation'),('feedback','Feedback'),('vi','VI .01'),
                     ('feedback_vi','Feedback + VI .01'),('naive','Feedback + likelihood .01'),
                     ('feedback_vi_01','Feedback + VI .1')]:
    rows.append([label]+[f"{float(entry(task,track,'P1',method)['v2_official_iid_es']):.5f} / "
                         f"{float(entry(task,track,'P1',method)['v2_coverage90']):.2f}"
                         for task,track,_ in CONFIGS])
write_rows('training_transposed_rows.tex',rows)
selected = {('rutile','blind'):'vi', ('rutile','calibrated'):'feedback_vi',
            ('zno','blind'):'feedback_vi', ('zno','calibrated'):'feedback_vi'}
rows = []
for task, track, cfg in CONFIGS:
    m = selected[task, track]
    v = pair(task, track, m, 'raw', 'base', stage='P1', metric='official_iid_es')
    rows.append([cfg, 'VI' if m == 'vi' else 'Feedback + VI', interval(v),
                 f"{float(entry(task,track,'P1','base')['v2_coverage90']):.2f} / "
                 f"{float(entry(task,track,'P1',m)['v2_coverage90']):.2f}"])
write_rows('training_selected_rows.tex', rows)

rows = []
for task, track, cfg in CONFIGS:
    for n, mode in enumerate(['raw','svgd5','svgd10','gd10','topk']):
        r = entry(task, track, 'P2', 'cvae', mode)
        rows.append([cfg if n == 0 else '', {'raw':'Raw','svgd5':'SVGD5','svgd10':'SVGD10',
                    'gd10':'Gradient only','topk':'Top-K'}[mode]] +
                    [f"{float(r[k]):.{d}f}" for k,d in [('v2_mre_percent',3),('v2_empirical_es',5),
                       ('v2_coverage90',2),('v2_width90',2)]])
write_rows('control_rows.tex', rows)

rows=[]
for task,track,cfg in CONFIGS:
    raw=entry(task,track,'P2','cvae')
    secs=[]
    for mode in ['raw','svgd5','svgd10','gd10','topk']:
        s=float(entry(task,track,'P2','cvae',mode)['seconds'])
        if mode not in ['raw','topk']: s+=float(raw['seconds'])
        secs.append(f'{s:.2f}')
    rows.append([cfg]+secs)
write_rows('timing_rows.tex', rows)

rows=[]
for task,track,cfg in CONFIGS:
    r=[r for r in REFPAIRS if r['task']==task and r['track']==track
       and r['method']=='p2_step0.03__test__cvae__svgd10'][0]
    rows.append([cfg,interval(r['certified_differences']['energy_distance']),str(len(r['excluded_ids']))])
write_rows('distance_rows.tex',rows)

# Posterior geometry: per-observation widths projected on reference axes.
# Reuse archived diagnostics and restrict each mean to certified mixed cases.
import numpy as np
rows=[]
geometry_audit=[]
for task,track,cfg in CONFIGS:
    widths=[]
    for mode in ['raw','svgd10']:
        path=RESULTS/'reference_comparison'/f'{task}_{track}_p2_step0.03__test__cvae__{mode}.npz'
        with np.load(path,allow_pickle=False) as d:
            mask=d['certified'] & np.char.startswith(d['condition'].astype(str),'hard_mixed')
            values=[float(d[k][mask].mean()) for k in
                    ['narrow_direction_width_ratio','ridge_direction_width_ratio']]
        widths.append(values)
        geometry_audit.append({'config':cfg,'mode':mode,'observations':int(mask.sum()),
                              'narrow_width_ratio':values[0],'ridge_width_ratio':values[1]})
    rows.append([cfg]+[f'{widths[m][axis]:.2f}' for axis in [0,1] for m in [0,1]])
write_rows('geometry_rows.tex',rows)
(OUT/'geometry_audit.json').write_text(json.dumps(geometry_audit,indent=2)+'\n')

# A compact two-panel scientific figure: observation design and paired gains.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'pdf.fonttype':42, 'ps.fonttype':42})
fig,(bx,ax)=plt.subplots(1,2,figsize=(7.1,2.9),gridspec_kw={'width_ratios':[1.28,1]})
physical=[r for r in report_table('tab:p128_decomp') if r[1]=='BayesPosterior']
for i,r in enumerate(physical):
    one=float(r[2].split('/')[0]); two=float(r[3].split('/')[0])
    ax.plot([i,i],[one,two],color='#c8ccd0',lw=2,zorder=1)
    ax.scatter(i,one,color='#9a6035',marker='o',s=30,label='Single window' if i==0 else None,zorder=3)
    ax.scatter(i,two,color='#24658b',marker='s',s=27,label='Two windows' if i==0 else None,zorder=3)
ax.set_xticks(range(4),[x[2] for x in CONFIGS]); ax.set_yscale('log')
ax.set_ylim(.03,2.4); ax.set_ylabel('Numerical-reference MRE (%)')
ax.set_title('(b) A second observation window',loc='left',fontsize=10)
ah,al=ax.get_legend_handles_labels()
ax.legend(ah,['One window','Two windows'],frameon=False,fontsize=8.5,ncol=2,
          loc='upper center',bbox_to_anchor=(.5,-.26),columnspacing=.8)
ax.grid(axis='y',alpha=.15)
colors={'mdn':'#8a6947','nsf':'#4d7660','cvae':'#24658b'}
for i,(task,track,cfg) in enumerate(CONFIGS):
    for j,method in enumerate(['mdn','nsf','cvae']):
        v=pair(task,track,method,'svgd10','raw')
        y=3*i+j; value=1000*v['mean']; lo,hi=[1000*x for x in v['ci95']]
        bx.errorbar(value,y,xerr=[[value-lo],[hi-value]],fmt='o',markersize=3.5,
                    color=colors[method],lw=1.1,capsize=2,label=method.upper() if i==0 else None)
    if i<3: bx.axhline(3*i+2.5,color='#dddddd',lw=.6)
bx.axvline(0,color='#777777',lw=.8,ls='--')
bx.set_yticks([1,4,7,10],[x[2] for x in CONFIGS]);bx.invert_yaxis()
bx.set_xlim(-6.5,.4);bx.set_xlabel(r'Paired $\Delta$ES $\times 10^3$ (SVGD10 $-$ raw)')
bx.set_title('(a) Shared physical refinement',loc='left',fontsize=10)
handles,labels=bx.get_legend_handles_labels()
bx.legend(handles,['MDN','NSF','cVAE'],frameon=False,fontsize=8.5,ncol=3,
          loc='upper center',bbox_to_anchor=(.48,-.24),columnspacing=1.2)
fig.subplots_adjust(left=.085,right=.995,bottom=.28,top=.86,wspace=.37)
fig.savefig(OUT/'information_and_refinement.pdf',bbox_inches='tight',pad_inches=.035)
fig.savefig(OUT/'information_and_refinement.png',dpi=200,bbox_inches='tight',pad_inches=.035)
plt.close(fig)

# Reuse three plot areas from the preselected archived example. All plotted
# points and axis limits are unchanged; outer labels are typeset at paper size.
import fitz
source=fitz.open(RESULTS/'reference_comparison/ridge_zno_calibrated_q50.pdf')
out=fitz.open(); page=out.new_page(width=396,height=141)
words=source[0].get_text('words')
for i,(left,label) in enumerate([(45.20211,'Raw cVAE'),(431.72125,'SVGD10'),(818.24042,'Top-K')]):
    clip=fitz.Rect(left,43.96780,left+169.95958,190.59789)
    x=32+i*126
    dest=fitz.Rect(x,22,x+104,22+104*clip.height/clip.width)
    page.show_pdf_page(dest,source,0,clip=clip)
    page.insert_text((x+52-fitz.get_text_length(label,fontsize=9)/2,14),label,fontsize=9)
    for x0,y0,x1,y1,word,*_ in words:
        if word not in ['0.2','0.4','0.6','0.8','1.0']: continue
        if y0>190 and left<x0<left+170:
            cx=x+((x0+x1)/2-left)*104/clip.width
            page.insert_text((cx-fitz.get_text_length(word,fontsize=7)/2,dest.y1+10),word,fontsize=7)
        if i==0 and x1<40 and 34<y0<190:
            cy=dest.y0+((y0+y1)/2-clip.y0)*dest.height/clip.height
            page.insert_text((28-fitz.get_text_length(word,fontsize=7),cy+2.5),word,fontsize=7)
label='a (prior-normalized)'
page.insert_text((210-fitz.get_text_length(label,fontsize=8)/2,136),label,fontsize=8)
page.insert_text((9,100),'c (prior-normalized)',fontsize=8,rotate=90)
out.save(OUT/'posterior_geometry.pdf')
out[0].get_pixmap(matrix=fitz.Matrix(1.4,1.4)).save(OUT/'posterior_geometry.png')
out.close();source.close()

(OUT/'asset_manifest.json').write_text(json.dumps({
    'table_sources':['reports/physics_pilot/matrix.csv','reports/physics_pilot/paired_comparisons.json',
        'reports/physics_pilot/reference_comparison/paired.json','reports/physics_pilot/baseline_tables.tex'],
    'main_paired_comparisons':12,'all_paired_comparisons':16,
    'geometry_source':'reports/physics_pilot/reference_comparison/ridge_zno_calibrated_q50.pdf',
    'geometry_selection':'Certified ZnO/calibrated single-window exposure-300 observation at median reference elongation',
    'geometry_observation_id':'zno:test:00000183:hard_mixed_e300:1'
},indent=2)+'\n')
print('Generated paper tables and figures in',OUT)
