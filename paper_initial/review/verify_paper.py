"""Check paper structure, archived numerical claims, and compiled layout."""
import csv
import hashlib
import json
import re
from pathlib import Path
import fitz
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT.parent / 'reports' / 'physics_pilot'
main = (ROOT/'report.tex').read_text()
appendix = (ROOT/'appendix.tex').read_text()
aux = (ROOT/'report.aux').read_text()
log = (ROOT/'report.log').read_text()
sections = re.findall(r'\\section\{([^\n]+)\}', main)
assert sections == ['Introduction', 'Method and Benchmark', 'Results', 'Future Work',
                    r'Contribution Statement \& Use of AI Statement'], sections
main_pages = int(re.search(r'\\newlabel\{main:end\}\{\{[^}]*\}\{(\d+)\}',aux).group(1))
assert main_pages <= 6, main_pages
assert not re.search(r'Overfull|undefined|multiply defined|LaTeX Warning|Package .* Warning',log)
assert not any(x in main for x in [r'\geometry',r'\textheight',r'\textwidth=',r'\fontsize'])
style_hashes=json.loads((ROOT/'before_method_revision_20261204/style_hashes.json').read_text())
assert all(hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==v for k,v in style_hashes.items())
bib=(ROOT/'references.bib').read_text()
keys=set(re.findall(r'@\w+\{([^,]+),',bib))
cited=set(k.strip() for group in re.findall(r'\\cite\w*\{([^}]+)\}',main+'\n'+appendix) for k in group.split(','))
assert cited<=keys, cited-keys

rows=list(csv.DictReader((RESULTS/'matrix.csv').open()))
pairs=json.loads((RESULTS/'paired_comparisons.json').read_text())
rpairs=json.loads((RESULTS/'reference_comparison/paired.json').read_text())
configs=[('rutile','blind','R-B'),('rutile','calibrated','R-C'),('zno','blind','Z-B'),('zno','calibrated','Z-C')]
def row(task,track,mode,method='cvae',stage='P2'):
    matches=[r for r in rows if (r['task'],r['track'],r['mode'],r['method'],r['stage'])==(task,track,mode,method,stage)]
    assert len(matches)==1
    return matches[0]
selected_pairs=[r for r in pairs if r['stage']=='P2' and r['method'] in ['mdn','nsf','cvae'] and r['mode']=='svgd10' and r['against'].endswith('/raw')]
assert len(selected_pairs)==12
assert all(r['differences']['v2']['empirical_es']['ci95'][1]<0 for r in selected_pairs)
gains={}
timings={}
geometry={}
refinement_lines=[s for s in (ROOT/'generated/refinement_rows.tex').read_text().splitlines() if '&' in s]
assert len(refinement_lines)==12
for i,(task,track,cfg) in enumerate(configs):
    raw=row(task,track,'raw'); svgd=row(task,track,'svgd10'); gd=row(task,track,'gd10')
    gains[cfg]=100*(1-float(svgd['v2_empirical_es'])/float(raw['v2_empirical_es']))
    assert float(svgd['v2_mre_percent'])<float(raw['v2_mre_percent'])
    assert float(svgd['v2_empirical_es'])<float(gd['v2_empirical_es'])
    assert float(svgd['v2_coverage90'])>float(gd['v2_coverage90'])
    ref=row(task,track,'raw','numerical','reference')
    for j,r in enumerate([raw,svgd,ref]):
        cells=[c.strip() for c in refinement_lines[i*3+j].replace('\\\\','').split('&')]
        for k,(field,digits) in enumerate([('v2_mre_percent',3),('v2_empirical_es',5),('v2_coverage90',2),('v2_width90',2)]):
            assert cells[k+2]==f'{float(r[field]):.{digits}f}', (cfg,j,field,cells)
    paired=[r for r in rpairs if r['task']==task and r['track']==track and r['method']=='p2_step0.03__test__cvae__svgd10']
    assert len(paired)==1 and paired[0]['certified_differences']['energy_distance']['ci95'][1]<0
    timings[cfg]=float(raw['seconds'])+float(svgd['seconds'])
    geom=[]
    for mode in ['raw','svgd10']:
        with np.load(RESULTS/'reference_comparison'/f'{task}_{track}_p2_step0.03__test__cvae__{mode}.npz',allow_pickle=False) as d:
            mask=d['certified'] & np.char.startswith(d['condition'].astype(str),'hard_mixed')
            assert set(d['group_ids'][mask]).__len__()==128
            geom.append([float(d[k][mask].mean()) for k in ['narrow_direction_width_ratio','ridge_direction_width_ratio']])
    geometry[cfg]=geom
    assert geom[1][0]/geom[0][0] < geom[1][1]/geom[0][1] < 1
    expected=' & '.join([cfg]+[f'{geom[m][axis]:.2f}' for axis in [0,1] for m in [0,1]])
    assert expected in (ROOT/'generated/geometry_rows.tex').read_text()
assert [round(gains[k],1) for k in ['R-B','R-C','Z-B','Z-C']]==[5.0,9.2,3.9,6.0]
assert f"{float(row('rutile','calibrated','topk')['v2_coverage90']):.2f}"=='74.67'
assert f"{geometry['Z-C'][0][0]:.2f}"=='11.62'
assert f"{geometry['Z-C'][1][0]:.2f}"=='4.36'

pdf=fitz.open(ROOT/'report.pdf')
texts=[p.get_text() for p in pdf]
assert all('�' not in t and '??' not in t for t in texts)
assert 'REFERENCES' in texts[main_pages]
assert 'BENCHMARK AND MODEL DETAILS' in texts[main_pages+1]
assert 'CONTRIBUTION STATEMENT' in texts[main_pages-1]
violations=[]
for n,page in enumerate(pdf,1):
    for b in page.get_text('dict')['blocks']:
        for line in b.get('lines',[]):
            for s in line['spans']:
                x0,y0,x1,y1=s['bbox']
                if s['text'].strip() and (x0<102 or x1>510 or y0<20 or y1>770):
                    violations.append({'page':n,'text':s['text'],'bbox':s['bbox']})
assert not violations,violations
out=dict(main_pages=main_pages,reference_pages=1,appendix_pages=len(pdf)-main_pages-1,total_pages=len(pdf),
         sections=sections,cited_references=len(cited),unresolved_references_or_citations=False,overfull_boxes=False,
         conference_style_unchanged=True,baseline_svgd_pairs=len(selected_pairs),all_paired_es_intervals_below_zero=True,
         cvae_es_reductions_percent=gains,cvae_svgd10_batch_seconds=timings,
         certified_geometry_width_ratios=geometry,text_outside_margin_tolerance=violations,
         pdf_sha256=hashlib.sha256((ROOT/'report.pdf').read_bytes()).hexdigest(),
         review_scope='Claims and numbers checked against archived experiments; formulas checked against particle_refinement.py; all pages rendered for visual review.')
(ROOT/'review/verification.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
