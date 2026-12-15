"""Pilot-only tables, caveats and a TeX appendix from completed artifacts."""
import argparse,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from xrdbench.io import read_json,write_json,file_hash,manifest,load_npz
from xrdbench.metrics import cluster_ci


def validation_budget_plot(root,out):
    records=[]
    for path in sorted((root/'pilot_svgd_validation').glob('*/*/*/metrics.json')):
        result=read_json(path);m=result['metadata'];g=result['groups']['v2']
        records.append(dict(task=path.parts[-4],track=path.parts[-3],tag=path.parts[-2],
            kernel=m['kernel_type'],schedule=m['schedule'],steps=m['steps'],
            likelihood_forwards=m['forward_calls'],empirical_es=g['empirical_es']['mean'],
            coverage90=g['coverage90']['mean'],width90=g['width90']['mean'],
            mre_percent=g['mre_percent']['mean']))
    assert len(records)==36,'The fixed validation grid must be complete'
    with open(out/'validation_budget_curve.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    fig,axes=plt.subplots(4,2,figsize=(10,11))
    styles=[('joint','constant','#1b78a8','-'),('joint','inverse_sqrt_10','#1b78a8','--'),
            ('block_product','constant','#ad3653','-'),('block_product','inverse_sqrt_10','#ad3653','--')]
    for row,(task,track,label) in enumerate([('rutile','calibrated','R-C'),('rutile','blind','R-B'),
                                            ('zno','calibrated','Z-C'),('zno','blind','Z-B')]):
        for kernel,schedule,color,style in styles:
            rr=sorted([r for r in records if (r['task'],r['track'],r['kernel'],r['schedule'])==
                       (task,track,kernel,schedule)],key=lambda r:r['steps'])
            if not rr:continue
            for col,key in enumerate(('empirical_es','coverage90')):
                axes[row,col].plot([r['steps'] for r in rr],[r[key] for r in rr],
                    'o'+style,color=color,ms=4,label=kernel+'/'+schedule)
        for col,key in enumerate(('Validation V-ES','Validation C90 (%)')):
            axes[row,col].set(xlabel='Steps (256 particles)',ylabel=key,title=label,xticks=[5,10,20])
            axes[row,col].axvline(10,color='.75',lw=.7)
        if track=='blind':axes[row,1].axhspan(89,91,color='#237d44',alpha=.10)
    handles,labels=axes[1,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,fontsize=8)
    fig.suptitle('Fixed validation grid: 5/20 steps diagnostic; 10 steps locked for the equal-budget board')
    fig.tight_layout(rect=(0,.055,1,.975));fig.savefig(out/'validation_budget_curve.pdf');plt.close(fig)


def review_tables(root, out, appendix, tex):
    """Readable distributions, paired OOD effects and fallback, without new fits."""
    analysis=root/'pilot_analysis'
    geometry=read_json(analysis/'paired_reference_geometry.json')
    boundary=read_json(analysis/'ood_boundary_paired.json')
    fallback=read_json(analysis/'public_fallback.json')
    configs=[('R-C','rutile','calibrated'),('R-B','rutile','blind'),
             ('Z-C','zno','calibrated'),('Z-B','zno','blind')]
    distributions=[];calibration=[];fallback_summary=[]
    appendix += [r'\subsection{分布形状、数值参考与覆盖率}',
      r'以下均使用相同 physics128 视图。数值参考是有限网格或 SMC 的经验分布；V-ES 与原生 iid ES 的估计口径不同。',
      r'\begin{table}[H]\centering\footnotesize\begin{tabular}{llrrrr}\toprule',
      r'配置 & cVAE 模式/参考 & V-ES & $C_{90}(\%)$ & $W_{90}(\%)$ & 耗时 (ms/谱) \\ \midrule']
    for label,task,track in configs:
        for mode in ('raw','svgd10','gd10','topk','numerical'):
            path=(analysis/task/track/'cvae/numerical/metrics.json' if mode=='numerical'
                  else root/'pilot_audit'/task/track/'cvae'/mode/'native/metrics.json')
            result=read_json(path);g=result['groups']['v0.2']
            costs=result['metadata'].get('condition_cost',{})
            vc=[v for k,v in costs.items() if k.startswith('hard_')]
            ms=1000*sum(v['seconds'][mode] for v in vc)/sum(v['rows'] for v in vc) if vc else None
            row=dict(config=label,mode=mode,loaded_pipeline_ms_per_observation=ms)
            for key in ('empirical_es','coverage90','width90','mre_percent'):
                row[key]=g[key]['mean'];row[key+'_ci_low'],row[key+'_ci_high']=g[key]['ci95']
            distributions.append(row)
            appendix.append(' & '.join([label,tex(mode),f"{row['empirical_es']:.6f}",
                f"{row['coverage90']:.3f}",f"{row['width90']:.3f}",
                '--' if ms is None else f'{ms:.2f}'])+r' \\')
            for domain,stats in result['groups'].items():
                for level,c in stats['coverage_curve'].items():
                    calibration.append(dict(config=label,mode=mode,domain=domain,nominal=float(level),
                        coverage_a=c['mean_by_parameter'][0],coverage_c=c['mean_by_parameter'][1],
                        macro_coverage=c['macro_cluster']['mean'],
                        macro_ci_low=c['macro_cluster']['ci95'][0],macro_ci_high=c['macro_cluster']['ci95'][1]))
    appendix += [r'\bottomrule\end{tabular}\end{table}',
      r'耗时为已加载模型与算子到返回样本的实测路径，含物理输入准备和传输，不含加载、文件读写与评分。单卡 B4 的实测耗时与模型误差分开呈现；相同似然前向数不代表相同墙钟成本。',
      r'\begin{table}[H]\centering\footnotesize\begin{tabular}{lll}\toprule',
      r'配置 & 模式减 raw & $\Delta$Energy Distance [95\% CI] \\ \midrule']
    for label,task,track in configs:
        for mode in ('svgd10','gd10','topk'):
            r=next(x for x in geometry if (x['task'],x['track'],x['method'],x['mode'],x['reference_subset'])==
                (task,track,'cvae',mode,'certified_only'))
            d=r['energy_distance']
            appendix.append(' & '.join([label,tex(mode),f"{d['mean']:+.6f} [{d['ci95'][0]:+.6f}, {d['ci95'][1]:+.6f}]"])+r' \\')
    appendix += [r'\bottomrule\end{tabular}\end{table}',
      r'能量距离表仅使用已认证的名义数值参考；完整结果及全体参考的敏感性对照均保留。距离下降不等价于覆盖率达到目标。',
      r'\subsection{非空 OOD 与无信号回退}',
      r'\begin{table}[H]\centering\scriptsize\begin{tabular}{lllr}\toprule',
      r'配置 & OOD 条件 & cVAE SVGD10 $\Delta$V-ES [95\% CI] & $\Delta C_{90}$ (pp) \\ \midrule']
    names={'window26_30_stress':'26--30 deg','broad_ood':'Broadening',
           'voigt_ood':'Voigt','drop30_ood':'Missing 30\%'}
    for label,task,track in configs:
        for condition,name in names.items():
            r=next(x for x in boundary if (x['task'],x['track'],x['method'],x['mode'],x['condition'])==
                (task,track,'cvae','svgd10',condition))
            d=r['differences']['empirical_es'];c=r['differences']['coverage90']
            appendix.append(' & '.join([label,name,f"{d['mean']:+.6f} [{d['ci95'][0]:+.6f}, {d['ci95'][1]:+.6f}]",f"{c['mean']:+.3f}"])+r' \\')
        rr=[r for r in fallback if r['task']==task and r['track']==track]
        native=[r['no_signal']['coverage90']['mean'] for r in rr if r['wrapper']=='native']
        wrapped=[r['no_signal']['coverage90']['mean'] for r in rr if r['wrapper']=='fallback']
        assert np.ptp(wrapped)<1e-10,'Public fallback must be identical across proposals/modes'
        fallback_summary.append(dict(config=label,native_coverage_min=min(native),native_coverage_max=max(native),
            fallback_coverage=wrapped[0],empty_mask_observations=rr[0]['empty_mask_observations'],
            observed_zero_count_observations=rr[0]['zero_count_observations'],view='physics128'))
    appendix += [r'\bottomrule\end{tabular}\end{table}',
      r'上表为探索性逐条件对照，区间未作同时覆盖校正；全部模型的 GD10、Top-K 与 SVGD10 对照保存在 OOD 成对统计中。',
      r'\begin{table}[H]\centering\footnotesize\begin{tabular}{lrrr}\toprule',
      r'配置 & 原生各模式 $C_{90}$ 范围 (\%) & 公共回退 $C_{90}(\%)$ & 非空零计数条数 \\ \midrule']
    for r in fallback_summary:
        appendix.append(' & '.join([r['config'],f"{r['native_coverage_min']:.2f}--{r['native_coverage_max']:.2f}",
            f"{r['fallback_coverage']:.3f}",str(r['observed_zero_count_observations'])])+r' \\')
    appendix += [r'\bottomrule\end{tabular}\end{table}',
      r'公共回退使用由观测标识固定的 256 个独立均匀先验样本，并保留原生分数。有限测试集与有限样本区间使经验覆盖率不必恰为 90\%。非空零计数启发式的触发频率单独统计。']
    write_json(out/'fallback_summary.json',fallback_summary)
    for name,records in [('cvae_distribution_table',distributions),('cvae_calibration_curve',calibration)]:
        with open(out/(name+'.csv'),'w') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)


def point_geometry_table(root,out,appendix,tex):
    records=[]
    appendix += [r'\subsection{窄窗口中的点初值云与脊方向诊断}',
      r'以下仅比较预先关注的 hard\_mixed 条件，并使用已认证的数值参考。点模型的扰动云是诊断产物，最终仍只提交一个中位点。方差比为投影到数值参考最长主轴后的样本方差除以参考方差；参考自身为 1。此对照只能评价本次固定微扰与 GD10，不能证明所有点初值采样方法都无法恢复后验。',
      r'\begin{table}[H]\centering\footnotesize\begin{tabular}{llrr}\toprule',
      r'配置 & 产物 & 脊向方差比 & 脊向 Wasserstein \\ \midrule']
    for label,task,track in [('R-C','rutile','calibrated'),('R-B','rutile','blind'),
                             ('Z-C','zno','calibrated'),('Z-B','zno','blind')]:
        base=root/'pilot_analysis'/task/track
        cvae=load_npz(base/'cvae/svgd10_geometry.npz')
        selection=np.char.startswith(cvae['condition'],'hard_mixed')&cvae['certified']
        for name,path in [('Point cloud + GD10',base/'point_cloud_geometry.npz'),
                          ('cVAE raw',base/'cvae/raw_geometry.npz'),
                          ('cVAE + SVGD10',base/'cvae/svgd10_geometry.npz')]:
            values=load_npz(path);assert np.array_equal(values['ids'],cvae['ids'])
            metrics={k:cluster_ci(values[k][selection],values['group_ids'][selection])
                     for k in ('ridge_variance_ratio','ridge_wasserstein','energy_distance')}
            records.append(dict(config=label,method=name,domain='hard_mixed',reference_subset='certified_only',
                distribution_role='point_cloud_diagnostic' if name.startswith('Point') else 'learned_or_refined_approximation',
                iid=name=='cVAE raw',metrics=metrics))
            appendix.append(' & '.join([label,tex(name),f"{metrics['ridge_variance_ratio']['mean']:.3f}",
                f"{metrics['ridge_wasserstein']['mean']:.5f}"])+r' \\')
    appendix += [r'\bottomrule\end{tabular}\end{table}']
    write_json(out/'point_ridge_diagnostic.json',records)


def main():
    p=argparse.ArgumentParser();p.add_argument('--nas',required=True);a=p.parse_args()
    root=Path(a.nas)/'confirmation_20261204';out=root/'pilot_report';out.mkdir(exist_ok=True)
    analysis=root/'pilot_analysis';assert read_json(analysis/'complete.json')['complete']
    scope=read_json(root/'pilot_scope_override.json');assert scope['scope']=='pilot_only'
    stop=read_json(root/'pilot_p1_decision.json');selection=read_json(root/'pilot_svgd_selection.json')
    joint=read_json(root/'joint_head_selection.json');lock=read_json(root/'pilot_method_lock.json')
    validation_budget_plot(root,out)
    rows=[]
    for task in ('rutile','zno'):
        for track in ('calibrated','blind'):
            domains=manifest(Path(a.nas)/'benchmark_v0.2_pilot/data'/task/track/'v0.1+v0.2/public')['config']['evaluation_domains']
            label=('R' if task=='rutile' else 'Z')+('-C' if track=='calibrated' else '-B')
            for board,base in [('iid_full512',root/'pilot_iid_full'),('particle_physics128',root/'pilot_audit')]:
                for method in sorted((base/task/track).iterdir()):
                    assert read_json(method/'complete.json')
                    for path in sorted(method.rglob('metrics.json')):
                        result=read_json(path);parts=path.relative_to(method).parts
                        mode='raw' if board=='iid_full512' else parts[0]
                        wrapper=parts[0] if board=='iid_full512' else parts[1]
                        for domain,g in result['groups'].items():
                            row=dict(board=board,config=label,method=method.name,mode=mode,wrapper=wrapper,domain=domain)
                            for key in ('mre_percent','official_iid_es','empirical_es','coverage90','width90'):
                                if key in g:
                                    row[key]=g[key]['mean'];row[key+'_ci_low'],row[key+'_ci_high']=g[key]['ci95']
                                    row['structures']=g[key]['n_independent_structures']
                            costs=result['metadata'].get('condition_cost',{})
                            if costs and wrapper=='native':
                                conditions=(list(costs) if domain=='all' else domains.get(domain,[domain]))
                                selected_costs=[costs[c] for c in conditions if c in costs]
                                n=sum(c['rows'] for c in selected_costs)
                                if n:row['loaded_pipeline_ms_per_observation']=1000*sum(c['seconds'][mode] for c in selected_costs)/n
                            rows.append(row)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with open(out/'pilot_tables.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    diagnostics=[]
    for path in sorted((root/'pilot_runs').glob('*/*/p1_l64/gradient_probes.json')):
        for r in read_json(path):
            diagnostics.append(dict(task=path.parts[-4],track=path.parts[-3],epoch=r['epoch'],components=r['components'],
                visible_bins_mean=float(np.mean(r['visible_bins'])),**r['groups']['all']))
    assert len(diagnostics)==24
    write_json(out/'gradient_diagnostics.json',diagnostics)
    pairs=read_json(analysis/'pilot_exploratory_family.json')
    boundary=read_json(analysis/'ood_boundary_paired.json')
    for label,task,track in [('R-C','rutile','calibrated'),('R-B','rutile','blind'),('Z-C','zno','calibrated'),('Z-B','zno','blind')]:
        conditions=['window26_30_stress','broad_ood','voigt_ood','drop30_ood']
        fig,axes=plt.subplots(1,2,figsize=(10,3.5))
        for mode,offset,color in [('svgd10',-.18,'#1b78a8'),('gd10',0,'#d36a19'),('topk',.18,'#ad3653')]:
            subset=[next(r for r in boundary if (r['task'],r['track'],r['method'],r['mode'],r['condition'])==(task,track,'cvae',mode,c)) for c in conditions]
            for ax,key in zip(axes,['empirical_es','coverage90']):
                m=np.array([r['differences'][key]['mean'] for r in subset]);ci=np.array([r['differences'][key]['ci95'] for r in subset])
                ax.errorbar(np.arange(4)+offset,m,yerr=np.stack((m-ci[:,0],ci[:,1]-m)),fmt='o',ms=4,capsize=2,label=mode,color=color)
                ax.axhline(0,color='.6',lw=.8);ax.set_xticks(range(4),['Narrow window','Broadening','Voigt','Missing peaks'],rotation=15)
                ax.set_ylabel('Change in '+key+' versus raw')
        axes[0].legend(fontsize=8);fig.suptitle(label+' / cVAE: condition categories, not a continuous fidelity scale')
        fig.tight_layout();fig.savefig(out/(label+'_ood_boundary.pdf'));plt.close(fig)
    lines=['# Pilot cVAE + Physics follow-up','',
      'Scope: single-seed synthetic Pilot only. Main data, main numerical references, three-seed training and scaling curves were cancelled by the user. No main job was submitted.','',
      f"P1 L64 strict paired validation wins: {stop['corrected_wins']}/4. Stop exploration: {stop['freeze_p1_exploration']}. Further corrected fits allowed: 0. Selected representative: {lock['p1_representative']}.",
      f"Include the 7D no-physics family under the validation selection rule: {joint['include_joint']}. This selection does not establish a causal gain.",'',
      '## Locked validation settings','', '|Config|Kernel|Schedule|C90 (%)|Target feasible|','|---|---|---|---:|---|']
    for r in selection:lines.append(f"|{r['task']}/{r['track']}|{r['kernel_type']}|{r['schedule']}|{r['coverage90']:.3f}|{r['target_feasible']}|")
    lines+=['','## Raw iid board — full Pilot v2, 512 structures','',
      '|Config|Method|ES [structure-bootstrap 95% CI]|C90 (%)|MRE (%)|','|---|---|---:|---:|---:|']
    for r in rows:
        if r['board']=='iid_full512' and r['wrapper']=='native' and r['domain']=='v0.2':
            lines.append(f"|{r['config']}|{r['method']}|{r['official_iid_es']:.6f} [{r['official_iid_es_ci_low']:.6f}, {r['official_iid_es_ci_high']:.6f}]|{r['coverage90']:.3f}|{r['mre_percent']:.4f}|")
    lines+=['','## Particle board — physics128 v2, 2,560 likelihood forwards','',
      '|Config|Method|Mode|V-ES|C90 (%)|MRE (%)|','|---|---|---|---:|---:|---:|']
    for r in rows:
        if r['board']=='particle_physics128' and r['wrapper']=='native' and r['domain']=='v0.2':
            lines.append(f"|{r['config']}|{r['method']}|{r['mode']}|{r['empirical_es']:.6f}|{r['coverage90']:.3f}|{r['mre_percent']:.4f}|")
    lines+=['','## Point versus generative physics control — physics128 v2','',
      '|Config|ConvNeXt raw MRE (%)|ConvNeXt GD10 MRE (%)|Paired change [95% CI]|','|---|---:|---:|---|']
    point_control=read_json(analysis/'point_physics_control.json')
    for r in point_control:
        if r['domain']=='v0.2':
            d=r['delta_mre'];lines.append(f"|{r['task']}/{r['track']}|{r['raw_mre']['mean']:.4f}|{r['gd10_mre']['mean']:.4f}|{d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]|")
    lines+=['','## Interpretation limits','',
      '- Confidence intervals resample structure clusters, conditional on one trained seed. No seed standard deviation is reported.',
      '- Pilot results had already been inspected. The 16 Holm-adjusted SVGD/raw comparisons are exploratory, not independent confirmation.',
      '- Empty masks imply the prior exactly. Observed zero counts retain Poisson information; their prior fallback is a declared heuristic.',
      '- SVGD, GD, Top-K and SMC reference particles are not relabelled as iid neural posterior samples. Their rank histograms are descriptive.',
      '- Calibrated broadening exposes the true width; Blind broadening may violate nuisance support. Voigt and unmasked missing peaks test different forms of nominal-model mismatch.',
      '- Numerical convergence certification does not certify model adequacy. Geometry results include all references and a certified-only sensitivity analysis.',
      '- The R-C reference archive retained its all-certified export and aggregate convergence audit, but not its row-level diagnostics. Certification uses both retained records and reports this provenance explicitly.',
      '- Point refinement exports one median point. Its perturbed cloud is not a posterior, and no universal impossibility claim is made about point-based initialization.',
      '- GD10 uses the same transformed logit target, uniform-prior Jacobian and step schedule, but applies individual particle gradients without either kernel averaging or repulsion. It is not a converged MAP solution or an isolation of the repulsive term alone.',
      '- Continuation adapters route observations outside the exact public v2 mask/exposure designs to the frozen initial cVAE. Their non-v2 OOD rows therefore audit the deployed routing plus P2, not generalization of the continued P1/7D head itself; repeated identical rows are not independent evidence.',
      '- The missing historical supplemental_scan CSV is outside the official current analysis scope.',
      '- Latency measures the loaded model/operator path through returned samples, including physical input preparation and transfers; model loading, file I/O and scoring are excluded. Per-condition timings avoid pooling narrow-window and full-spectrum cost.',
      '- Full-view raw and particle-view raw use NPU batches of 32 and 2. They are not assumed bitwise identical: tiny numeric changes can occasionally switch an MDN categorical draw. Each particle comparison uses its own matched raw particles; the archive records common-view ES/coverage differences and verifies the ES displacement bound without altering either prediction file.',
      '- Hardware, immutable archives, input hashes and the exact validation selections are retained alongside results. v2 publication was not performed.','']
    lines += ['Two audit workers resumed after an overly strict support check rejected one finite NSF coordinate each (maximum excess 3.6e-7 of prior width). The scorer now matches the frozen adapter tolerance of 1e-6; original predictions are retained byte-for-byte, without clipping or model/hyperparameter changes. See pilot_scoring_compatibility.json.','']
    (out/'research_report.md').write_text('\n'.join(lines))
    def tex(x):return str(x).replace('_',r'\_').replace('%',r'\%')
    appendix=[r'\clearpage',r'\section{Pilot 方法定型、公共回退与物理失配审计}',
      r'按最新研究范围，本轮仅使用 seed=0 的 synthetic Pilot；main 数据、独立 main\_physics128、三种子训练与数据规模曲线已取消，未提交相关任务。完整 iid 表含 512 个测试结构；粒子、数值距离与 OOD 表使用共同 physics128。置信区间仅反映固定权重下的结构抽样不确定性，不能替代种子方差或独立确认性证据。',
      r'\subsection{P1 止损与 P2 验证集冻结}',
      f"L64 单次修正在 {stop['corrected_wins']}/4 个配置中达到预设的严格配对 ES 改善标准；后续修正训练次数为 0。最终代表为 {lock['p1_representative']}。",
      r'\begin{table}[H]\centering\footnotesize\begin{tabular}{llllr}\toprule',
      r'配置 & 核 & 步长计划 & 目标可达 & $C_{90}(\%)$ \\ \midrule']
    for r in selection:appendix.append(' & '.join([tex(r['task']+'/'+r['track']),tex(r['kernel_type']),tex(r['schedule']),str(r['target_feasible']),f"{r['coverage90']:.3f}"])+r' \\')
    appendix += [r'\bottomrule\end{tabular}\end{table}',
      r'\subsection{两种评分口径与结果归档}',
      r'原生 iid 使用官方独立配对 ES；相关粒子使用全配对 V 统计量 ES。SVGD、GD 与 Top-K 各使用 2,560 次后处理似然前向；反馈编码器自身的物理前向另计。主比较族的 Holm 校正仅作为探索性统计。',
      r'无观测掩码回退先验具有精确贝叶斯含义；有观测但零计数的回退属于启发式。Calibrated 峰展宽、Blind 干扰先验失配、Voigt 峰形失配与未掩码缺峰分别讨论，不能用单一连续“保真度”数值替代。数值参考的收敛认证亦不等于正向模型正确。',
      r'续训适配器仅在公开 mask/exposure 与 v0.2 设计精确匹配时使用新头；其他观测保留冻结起始 cVAE。因此非 v0.2 的 P1、二维续训和七维续训 OOD 行主要审计这一公开路由及 P2，不能据此声称新训练头本身具备 OOD 泛化能力，也不能把相同输出重复计为独立证据。',
      r'NSF 的两项完整导出各出现一个有限浮点坐标越界，最大为先验宽度的 $3.6\times10^{-7}$。评分容差已与既有 float32 NSF 接口的 $10^{-6}$ 一致；原始预测文件逐字节保留，不裁剪、不改模型或冻结超参数，越界计数与恢复过程单独归档。',
      r'完整分层结果、梯度范数与余弦、可靠性曲线、描述性 Rank 图、参考主轴几何、OOD 配对区间与公共回退分数见 \path{sources/confirmation_20261204/research_report.md} 及同目录 CSV/JSON/PDF。历史 supplemental\_scan 缺失 CSV 移出正式主线范围，v2 尚未发布。']
    appendix += [r'\subsection{梯度量级与匹配控制}',
      r'\begin{table}[H]\centering\footnotesize\begin{tabular}{llrrrr}\toprule',
      r'配置 & epoch & $L$ & NLL/ELBO & 熵/NLL & $\cos(\nabla NLL,\nabla[-H])$ \\ \midrule']
    for r in diagnostics:
        cosine=r['cosine']['weighted_nll__weighted_entropy']
        appendix.append(' & '.join([tex(r['task']+'/'+r['track']),str(r['epoch']),str(r['components']),
            f"{r['nll_to_elbo']:.3f}",f"{r['entropy_to_nll']:.4f}",'n/a' if cosine is None else f'{cosine:.3f}'])+r' \\')
    appendix += [r'\bottomrule\end{tabular}\end{table}',
      r'所有探针使用固定 16 条训练谱，并恢复 CPU/NPU 随机数状态；每个 epoch 在同一权重处比较 L16/L64。该诊断不读取测试标签，也不构成额外拟合。']
    contrasts=read_json(analysis/'confound_pairs.json')
    appendix += [r'\begin{table}[H]\centering\scriptsize\begin{tabular}{lllr}\toprule',
      r'配置 & 对照 & $\Delta$iid ES [95\% CI] & $\Delta C_{90}$ (pp) \\ \midrule']
    for r in contrasts:
        d=r['differences']['official_iid_es'];cov=r['differences']['coverage90']['mean']
        name='7D - 2D (512)' if r['contrast'].startswith('7d') else 'P1 - '+r['matched_control']+' (128)'
        appendix.append(' & '.join([tex(r['task']+'/'+r['track']),tex(name),
            f"{d['mean']:+.6f} [{d['ci95'][0]:+.6f}, {d['ci95'][1]:+.6f}]",f'{cov:+.3f}'])+r' \\')
    appendix += [r'\bottomrule\end{tabular}\end{table}',r'\subsection{Pilot 双榜}',
      r'\begin{table}[H]\centering\scriptsize\begin{tabular}{lllrr}\toprule',
      r'配置 & 原生模型 (512 结构) & iid ES [95\% CI] & $C_{90}(\%)$ & MRE(\%) \\ \midrule']
    for r in rows:
        if r['board']=='iid_full512' and r['wrapper']=='native' and r['domain']=='v0.2':
            appendix.append(' & '.join([r['config'],tex(r['method']),
                f"{r['official_iid_es']:.6f} [{r['official_iid_es_ci_low']:.6f}, {r['official_iid_es_ci_high']:.6f}]",
                f"{r['coverage90']:.3f}",f"{r['mre_percent']:.4f}"])+r' \\')
    appendix += [r'\bottomrule\end{tabular}\end{table}',
      r'\begin{table}[H]\centering\scriptsize\begin{tabular}{llrrlr}\toprule',
      r'配置 & 模型 (128 结构) & raw V-ES & SVGD10 V-ES & 成对差 [95\% CI] & Holm $p$ \\ \midrule']
    for r in pairs:
        config=('R' if r['task']=='rutile' else 'Z')+('-C' if r['track']=='calibrated' else '-B')
        scores={mode:next(x['empirical_es'] for x in rows if (x['board'],x['config'],x['method'],x['mode'],x['wrapper'],x['domain'])==
            ('particle_physics128',config,r['method'],mode,'native','v0.2')) for mode in ('raw','svgd10')}
        appendix.append(' & '.join([config,tex(r['method']),f"{scores['raw']:.6f}",f"{scores['svgd10']:.6f}",
            f"{r['mean']:+.6f} [{r['ci95'][0]:+.6f}, {r['ci95'][1]:+.6f}]",f"{r['holm_p_value']:.3g}"])+r' \\')
    appendix += [r'\bottomrule\end{tabular}\end{table}',r'\subsection{判别模型的同预算物理对照}']
    appendix += [r'\begin{table}[H]\centering\footnotesize\begin{tabular}{llrl}\toprule',
      r'配置 & 点模型模式 & MRE(\%) & 成对变化 [95\% CI] \\ \midrule']
    for r in point_control:
        if r['domain']=='v0.2':
            appendix.append(tex(r['task']+'/'+r['track'])+' & ConvNeXt raw & '+f"{r['raw_mre']['mean']:.4f}"+r' & -- \\')
            d=r['delta_mre']
            appendix.append(tex(r['task']+'/'+r['track'])+' & ConvNeXt + GD10 & '+f"{r['gd10_mre']['mean']:.4f}"+' & '+f"{d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"+r' \\')
    appendix += [r'\bottomrule\end{tabular}\end{table}']
    review_tables(root,out,appendix,tex)
    point_geometry_table(root,out,appendix,tex)
    (out/'appendix.tex').write_text('\n'.join(appendix)+'\n')
    hashes={str(p.relative_to(root)):file_hash(p) for p in root.rglob('best.pt')}
    write_json(out/'new_checkpoint_hashes.json',hashes)
    write_json(out/'complete.json',dict(complete=True,scope='pilot_only',rows=len(rows),
        method_lock_sha256=file_hash(root/'pilot_method_lock.json'),scope_sha256=file_hash(root/'pilot_scope_override.json')))


if __name__=='__main__':main()
