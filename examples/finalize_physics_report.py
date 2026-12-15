"""Render completed experiments into reviewable Markdown and a TeX appendix.

Does not edit the historical report. The rendered appendix is appended only
after results, protocol exports and input completeness have been inspected.
"""
import argparse
from pathlib import Path
import numpy as np
from xrdbench.io import read_json, write_json, file_hash


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();root=Path(a.root)
    configs=[('rutile','calibrated','R-C'),('rutile','blind','R-B'),('zno','calibrated','Z-C'),('zno','blind','Z-B')]
    variants=['base','feedback','vi','feedback_vi','naive','feedback_vi_01']
    methods=['mdn','nsf','cvae','p1'];modes=['raw','svgd5','svgd10','gd10','topk']
    pairs=read_json(root/'paired_comparisons.json')
    reference=read_json(root/'reference_comparison'/'metrics.json')
    refpairs=read_json(root/'reference_comparison'/'paired.json')
    def result(task,track,stage,method,mode=None):
        q=root/'evaluation'/task/track/stage/'test'/method
        if mode is not None:q=q/mode
        return read_json(q/'metrics.json')
    def means(r):return {k:v['mean'] for k,v in r['groups']['v2'].items()}
    def paired(task,track,stage,method,mode='raw',against='base'):
        return next(x for x in pairs if x['task']==task and x['track']==track and x['stage']==stage and
                    x['method']==method and x['mode']==mode and Path(x['against']).name==against)['differences']['v2']
    def ci(v):return f"{v['mean']:+.5f} [{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}]"
    inputs=[];training=[]
    for task,track,_ in configs:
        for variant in variants:
            r=root/'runs'/task/track/variant/'complete.json';training.append(read_json(r));inputs.append(r)
            inputs.append(root/'evaluation'/task/track/'p1'/'test'/variant/'metrics.json')
        for method in methods:
            for mode in modes:inputs.append(root/'evaluation'/task/track/'p2_step0.03'/'test'/method/mode/'metrics.json')
        inputs.append(root/'official_p1'/task/track/'manifest.json')
        inputs.append(root/'official_p1_score'/task/track/'metrics.json')
        inputs.append(root/'evaluation'/task/track/'reference'/'test'/'numerical'/'metrics.json')
    inputs.extend([root/'paired_comparisons.json',root/'reference_comparison'/'metrics.json',
                   root/'reference_comparison'/'paired.json',root/'reference_comparison'/'figures.json',
                   root/'debug'/'particle_device_gate.json',root/'execution_audit.json'])
    assert all(x.exists() for x in inputs), [str(x) for x in inputs if not x.exists()]
    assert len(training)==24 and all(x['epochs_completed']==30 for x in training)
    for task,track,_ in configs:
        scored=read_json(root/'official_p1_score'/task/track/'metrics.json')
        assert scored['validation']['passed']
    selected={}
    for task,track,label in configs:
        selected[label]=read_json(root/'evaluation'/task/track/'p1'/'selection.json')['selected_physics']
        official=read_json(root/'official_p1_score'/task/track/'metrics.json')['by_domain']['v0.2']['energy_score']
        exploratory=means(result(task,track,'p1',selected[label]))['official_iid_es']
        # Different CPU/NPU batch shapes may cause small floating-point changes.
        assert abs(official-exploratory)<5e-5, (label, official, exploratory)
    lines=['# cVAE + Physics P0–P2：完整单种子探索（2026-12-04）','',
           '已完成两种晶体 × 两条赛道的 24 次 P1 续训，以及 4 种提议模型 × 5 种模式 × 4 配置的 P2 对照；P3 按要求跳过。',
           '评测固定为 physics128 的 v2 子集：每配置 128 个结构、768 条谱。所有置信区间按结构聚簇 bootstrap（2,000 次）计算，只描述该 pilot 的样本变化，不包含训练种子方差，也未做多重比较校正。','',
           '配置缩写：R/Z 为 Rutile/ZnO，C/B 为 calibrated/blind。','',
           '## P0 与实验边界','',
           '- 纯 PyTorch 解析衍射算子；结构系数离线导出，原子散射因子、峰位、相对强度、归一化和峰形仍随参数计算。没有神经代理。原模拟器的阈值/并峰使算子分段可微。',
           '- CPU 独立谱与有限差分、联合头、SVGD 方向、SNIS 分母等 14 项测试通过；Ascend 双原型训练门禁通过。最大计数绝对误差分别约 8.68e-4 / 1.14e-3，不能称为零数值误差。',
           '- 两原型、2D/7D 的 5 步粒子轨迹通过 CPU/NPU 对照，最大先验单位坐标差约 5.43e-6。',
           '- Blind 输出 7 维联合分布，丢弃 5 维 nuisance 是对学习到的近似分布做边缘化。全部新 Blind 消融使用相同的训练集 nuisance 监督；旧模型没有该监督。验证/测试不恢复隐藏 nuisance。',
           '- 公平起跑线 cVAE 的完整 v2 覆盖率已为 91.39–93.31%，历史小模型的 70–83% 不再是本轮起点。',
           '- P1 从冻结的 100 epoch 基线继续训练 30 epoch，只用原有 5,000 条 v2 训练谱；3,072 条 v2 验证谱、256 固定样本选模。没有新增训练模拟；单种子。',
           '- VI 使用 16 个随机隐变量组成的有限混合 q_L，计算精确 log q_L；E KL(q_L||p) 是连续边缘 KL 的上界，并非其精确熵。物理 NLL 对可见 bin 求和，熵项与 NLL 同权。','',
           '## P1 消融','',
           '表格每格为“按官方 iid ES 公式计算的结果 / C90%”；base 是同预算续训对照。验证选中的四个模型另通过标准导出与评分复核。','',
           '| 配置 | base | feedback | vi .01 | feedback+vi .01 | naive .01 | feedback+vi .1 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    tex=[r'\clearpage',r'\section{cVAE + Physics 的 P0--P2 单种子探索}\label{sec:cvae_physics_p012}',
         '本轮完成两原型、双赛道的 24 次匹配续训与 80 组推理期分布对照，P3 按计划跳过。评测采用冻结的 '+r'\texttt{physics128}'+
         ' 中 v0.2 的 128 个结构、768 条谱/配置。起点为前节公平共享编码器 cVAE；其完整 v0.2 覆盖率已达 '+r'$91.39\%$--$93.31\%$'+
         '，因此本轮检验的是在保持校准的同时缩小摊销近似间隙。全部结果为 seed=0 的开发 pilot，结构聚簇置信区间不代表多种子确认性证据。',
         r'\subsection{P0 算子与联合概率头}',
         '实现纯 PyTorch 解析衍射算子与 Blind 七维联合解码头。仅固定结构系数离线导出，散射因子、峰位、强度、归一化与峰形在线计算；不存在神经代理。原模拟器的弱峰阈值、反射范围与并峰规则使其分段可微，不能声称全局光滑或零数值误差。CPU 独立谱、七维有限差分、联合头与粒子算法共 14 项测试通过；Ascend 上 Rutile/ZnO 的最大计数绝对偏差分别约为 '+r'$8.68\times10^{-4}$ / $1.14\times10^{-3}$'+
         '。Blind 所有新消融共享训练集 nuisance 监督，验证与测试不恢复隐藏干扰项；丢弃 nuisance 边缘化的是学习到的联合近似。',
         r'\subsection{P1：匹配续训与有限混合熵目标}',
         '从冻结的 100 epoch 基线继续训练 30 epoch：原有 5,000 条 v0.2 训练谱，3,072 条验证谱、256 固定样本按 ES 选模。VI 在先验 CDF 坐标中使用 16 个隐变量的有限混合 '+r'$q_L$'+
         '，最小化 '+r'$\mathbb E_{q_L}[-\log p(y\mid u)+\log q_L(u)]$'+
         '。随机有限混合 KL 的期望是连续边缘 KL 的上界；此近似、模型容量与有限优化均会影响结果，加入熵项并不保证覆盖率。',
         r'\begin{table}[H]\centering\footnotesize\setlength{\tabcolsep}{3pt}',
         r'\caption{P1 匹配消融：每格为官方 iid ES / $C_{90}(\%)$。base 为相同预算的监督续训。}',
         r'\begin{tabular}{lrrrrrr}\toprule',
         r'配置 & base & feedback & VI .01 & feedback+VI .01 & naive .01 & feedback+VI .1 \\ \midrule']
    for task,track,label in configs:
        cells=[]
        for v in variants:
            r=means(result(task,track,'p1',v));cells.append(f"{r['official_iid_es']:.5f} / {r['coverage90']:.2f}")
        lines.append('| '+label+' | '+' | '.join(cells)+' |');tex.append(label+' & '+' & '.join(cells)+r' \\')
    tex += [r'\bottomrule\end{tabular}\end{table}']
    lines+=['','验证选择仅在 vi、feedback_vi、feedback_vi_01 三个物理候选中进行；下表与 base 比较，负 ΔES 有利。','',
            '| 配置 | 验证选中 | Δ官方 ES [95% CI] | C90：base → 选中 |','|---|---|---|---|']
    tex += ['物理候选仅由完整 v0.2 验证 ES 选择，下表比较选中模型与相同预算的 base。',
            r'\begin{table}[H]\centering\footnotesize\setlength{\tabcolsep}{4pt}',
            r'\caption{P1 验证选中变体的同视图配对结果，差值为选中变体减 base。}',
            r'\begin{tabular}{lllr}\toprule',
            r'配置 & 选中变体 & $\Delta$ES [95\% CI] & $C_{90}$ base / 选中 \\ \midrule']
    p1_wins=0
    for task,track,label in configs:
        v=selected[label];b=means(result(task,track,'p1','base'));r=means(result(task,track,'p1',v));pair=paired(task,track,'P1',v)
        p1_wins+=pair['official_iid_es']['ci95'][1]<0
        lines.append(f"| {label} | {v} | {ci(pair['official_iid_es'])} | {b['coverage90']:.2f} → {r['coverage90']:.2f} |")
        tex.append(label+' & '+v.replace('_',r'\_')+' & '+ci(pair['official_iid_es'])+
                   f" & {b['coverage90']:.2f} / {r['coverage90']:.2f}"+r' \\')
    tex += [r'\bottomrule\end{tabular}\end{table}',
            f'在 {p1_wins}/4 个配置中，选中物理变体相对匹配 base 的配对 ES 区间严格小于零。该结果不代表跨种子或确认集结论。']
    lines+=['',f'验证选出的物理变体在 {p1_wins}/4 个配置中相对匹配 base 的 ΔES 区间严格小于零。应结合上表覆盖率和消融判断，不能据此声称所有配置均受益。',
            '选中的四个 P1 模型已通过未改动的 posterior 提交校验并正式评分；标准导出包含整个 physics128 视图。v2 之外按公开测量设计使用冻结原始 cVAE；未加入 P3 无信号回退。','',
            '熵项的直接消融：feedback_vi − naive（两者都有反馈、同样的 0.01 物理权重）。统计显著性与实际改善幅度应分开解释。','',
            '| 配置 | Δ官方 ES [95% CI] | ΔC90（百分点） |','|---|---|---:|']
    for task,track,label in configs:
        pair=paired(task,track,'P1','feedback_vi',against='naive')
        v=pair['official_iid_es'];interval=f"{v['mean']:+.7f} [{v['ci95'][0]:+.7f}, {v['ci95'][1]:+.7f}]"
        lines.append(f"| {label} | {interval} | {pair['coverage90']['mean']:+.3f} |")
    entropy_pairs=[paired(task,track,'P1','feedback_vi',against='naive') for task,track,_ in configs]
    max_es=max(abs(x['official_iid_es']['mean']) for x in entropy_pairs)
    max_cov=max(abs(x['coverage90']['mean']) for x in entropy_pairs)
    entropy_note=f'同为 0.01 权重时，反馈＋VI 与朴素物理损失的 ES 差异绝对值最多为 {max_es:.7f}，覆盖率差异最多为 {max_cov:.3f} 个百分点；本轮尚未展示有实际幅度的熵保护收益。更强物理权重在部分配置下使覆盖率明显下降。'
    lines+=['',entropy_note]
    tex.append(entropy_note)
    lines+=['','## P2 公共后处理','',
            '步长 0.03、256 粒子、5/10 步在测试前固定。10 步 SVGD、10 步 GD 与 Top-K(256/2560) 均为每谱额外 2,560 次后处理似然前向；不含提议器自身的反馈前向，且前两者另有反向与核计算，因此不宣称墙钟预算相等。',
            '粒子分布存在依赖，不作为 benchmark 的 iid posterior 提交。以下 ES 为经验分布的全配对 V 统计量；原始样本也用相同口径比较。旧 Blind 模型从独立公开 nuisance 先验初始化，Joint-cVAE 从联合分布初始化。','',
            '| 配置 | Proposal | raw ES | SVGD10 ES | ΔES [95% CI] | C90 raw → SVGD10 |','|---|---|---:|---:|---|---|']
    tex += [r'\subsection{P2：同前向预算的公共粒子精修}',
            '测试前固定步长 0.03、256 粒子与 5/10 步预算。10 步 SVGD、10 步无排斥 GD 和从 2,560 候选中选 256 个的 Top-K，各使用每谱额外 2,560 次后处理似然前向；不含提议器自身的反馈前向。SVGD/GD 另需反向，不能视为相同墙钟成本。旧 Blind 模型的 nuisance 独立从公开先验初始化，Joint-cVAE 使用联合预测。SVGD 粒子有依赖，本节使用经验分布全配对 ES，单独归档，不改变原 iid posterior 提交规则。',
            r'\begin{table}[H]\centering\footnotesize\setlength{\tabcolsep}{3pt}',
            r'\caption{P2 的 SVGD10 对 raw：经验分布 ES 及结构聚簇配对差值。}',
            r'\begin{tabular}{llrrll}\toprule',
            r'配置 & Proposal & raw ES & SVGD10 ES & $\Delta$ES [95\% CI] & $C_{90}$ raw / SVGD10 \\ \midrule']
    for task,track,label in configs:
        for method in methods:
            b=means(result(task,track,'p2_step0.03',method,'raw'));r=means(result(task,track,'p2_step0.03',method,'svgd10'))
            pair=paired(task,track,'P2',method,'svgd10','raw')
            lines.append(f"| {label} | {method} | {b['empirical_es']:.5f} | {r['empirical_es']:.5f} | {ci(pair['empirical_es'])} | {b['coverage90']:.2f} → {r['coverage90']:.2f} |")
            tex.append(f"{label} & {method} & {b['empirical_es']:.5f} & {r['empirical_es']:.5f} & {ci(pair['empirical_es'])} & {b['coverage90']:.2f} / {r['coverage90']:.2f}"+r' \\')
        if label!='Z-B':tex.append(r'\midrule')
    tex += [r'\bottomrule\end{tabular}\end{table}']
    p2_pairs=[x for x in pairs if x['stage']=='P2' and x['mode']=='svgd10' and Path(x['against']).name=='raw']
    p2_wins=sum(x['differences']['v2']['empirical_es']['ci95'][1]<0 for x in p2_pairs)
    headline=f'主要结论：P1 选中变体仅在 {p1_wins}/4 个配置的配对 ES 区间严格优于匹配续训基线；熵项的额外收益很小。P2 的 SVGD10 在 {p2_wins}/{len(p2_pairs)} 个模型与配置组合中取得严格小于零的配对 ES 区间，支持优先推进公共物理精修；但覆盖率、后验宽度和数值参考距离仍需分别检验，不能声称已恢复精确后验。'
    lines.insert(4,headline+'\n')
    tex.insert(3,headline)
    lines += ['','cVAE 上的完整模式对照（MRE/C90/W90 为百分数）：','',
              '| 配置 | 模式 | MRE | 经验 ES | C90 | W90 |','|---|---|---:|---:|---:|---:|']
    tex += [r'\begin{table}[H]\centering\footnotesize',r'\caption{cVAE 提议上的完整 P2 对照与同视图数值后验；ES 均为经验分布口径。}',
            r'\begin{tabular}{llrrrr}\toprule',r'配置 & 模式 & MRE (\%) & ES & $C_{90}$ (\%) & $W_{90}$ (\%) \\ \midrule']
    for task,track,label in configs:
        for mode in modes+['numerical']:
            r=means(result(task,track,'reference','numerical') if mode=='numerical' else result(task,track,'p2_step0.03','cvae',mode))
            cells=[f"{r[k]:.5f}" if k=='empirical_es' else f"{r[k]:.3f}" for k in ('mre_percent','empirical_es','coverage90','width90')]
            lines.append('| '+label+' | '+mode+' | '+' | '.join(cells)+' |');tex.append(label+' & '+mode+' & '+' & '.join(cells)+r' \\')
        if label!='Z-B':tex.append(r'\midrule')
    tex += [r'\bottomrule\end{tabular}\end{table}',r'\clearpage',r'\subsection{与数值后验参考的分布比较}']
    lines+=['','## 数值后验差距与脊形诊断','',
            '计算先验归一化坐标中的两经验分布 Energy Distance：2E‖X−Y‖−E‖X−X′‖−E‖Y−Y′‖。数值参考也是有限样本，距离含 Monte Carlo 误差；它不等于已证收敛的物理后验距离。','',
            '| 配置 | cVAE raw 距离 | SVGD10 距离 | Δ距离 [95% CI] | v2 未认证参考数 |',
            '|---|---:|---:|---|---:|']
    tex.append('以先验归一化坐标中的两经验分布能量距离直接衡量后验形状差距；数值参考含有限抽样误差。另按参考协方差主轴比较窄方向和脊方向的区间宽度。图例按已认证参考后验在 exposure=300 的 mixed 窗口中，其伸长率中位数与第 90 百分位固定选取，未按新方法表现选图。逐谱数值与参考认证敏感性分析均已归档。')
    for task,track,label in configs:
        def refrow(mode): return next(r for r in reference if r['task']==task and r['track']==track and r['method']==f'p2_step0.03__test__cvae__{mode}')
        raw,sv=refrow('raw'),refrow('svgd10');delta=next(r for r in refpairs if r['task']==task and r['track']==track and r['method']=='p2_step0.03__test__cvae__svgd10')['differences']['energy_distance']
        lines.append(f"| {label} | {raw['groups']['v2']['energy_distance']['mean']:.5f} | {sv['groups']['v2']['energy_distance']['mean']:.5f} | {ci(delta)} | {raw['uncertified_v2']} |")
    lines += ['','排除未认证观测后的 cVAE 配对 ΔEnergy Distance（SVGD10 − raw）：','',
              '| 配置 | Δ距离 [95% CI] | 排除观测数 |','|---|---|---:|']
    tex += [r'\begin{table}[H]\centering\footnotesize',
            r'\caption{仅保留已认证参考后的 cVAE 分布距离配对差：SVGD10 减 raw，负值有利。}',
            r'\begin{tabular}{llr}\toprule',
            r'配置 & $\Delta$Energy Distance [95\% CI] & 排除观测数 \\ \midrule']
    for task,track,label in configs:
        pair=next(r for r in refpairs if r['task']==task and r['track']==track and r['method']=='p2_step0.03__test__cvae__svgd10')
        delta=pair['certified_differences']['energy_distance']
        lines.append(f"| {label} | {ci(delta)} | {len(pair['excluded_ids'])} |")
        tex.append(label+' & '+ci(delta)+f" & {len(pair['excluded_ids'])}"+r' \\')
    tex.append(r'\bottomrule\end{tabular}\end{table}')
    certified_wins=sum(r['certified_differences']['energy_distance']['ci95'][1]<0 for r in refpairs
                       if r['method']=='p2_step0.03__test__cvae__svgd10')
    tex.append(f'本轮 v0.2 中 R-B 与 Z-B 各有一条历史数值参考未通过认证。排除这些观测后，cVAE 的 SVGD10 相对 raw 的能量距离改善在 {certified_wins}/4 个配置中仍具有严格小于零的配对区间；该敏感性结果单独归档。')
    lines+=['','图在 `reference_comparison/ridge_*`；同一图的灰点是数值参考，蓝点是对应方法。每配置给出参考伸长率中位数与第 90 百分位两例，未用真实参数或方法输赢挑图。仅靠 5–10 步和核排斥不能证明恢复全部后验、发现遗漏模式或达到名义覆盖。','',
            '## 成本、失败记录与复现','',
            f"24 次拟合记录的训练环节总时长 {sum(x['wall_seconds'] for x in training):.1f} 秒；不包括数据加载、排队和容器启动。物理训练前向样本总计 {sum(x['forward_samples'] for x in training):,}。逐组环境、历史、选模结果与源码/权重哈希保存在 runs/。",
            '- 训练与评测使用 Ascend910B2；逐任务执行记录保存在实验归档中。',
            '- A100 尝试在训练前因存储挂载不可用失败。没有 CUDA 训练结果；CUDA 路径不得视为已验证。',
            '- `matrix.csv`：108 行完整表；`paired_comparisons.json`：按结构配对的 P1/P2 和 SVGD/GD/Top-K 差值；`result_manifest.json`：输入哈希。',
            '- `official_p1/` 与 `official_p1_score/`：四个选定 P1 的标准导出、校验及评分；`reference_comparison/`：直接分布距离、认证敏感性和 PNG/PDF 图。',
            '- 原始历史基线与 benchmark 协议没有改动。尚未发布 v2；本轮不构成多种子或新确认集上的论文结论。','']
    lines += ['cVAE 的实测计算耗时（秒/768 谱，SVGD/GD 加上一次 raw 提议生成；Top-K 已含候选生成；不含加载、评分与写盘）：','',
              '| 配置 | raw | SVGD5 总计 | SVGD10 总计 | GD10 总计 | Top-K |','|---|---:|---:|---:|---:|---:|']
    for task,track,label in configs:
        timing={mode:result(task,track,'p2_step0.03','cvae',mode)['metadata']['inference_seconds'] for mode in modes}
        times=[timing['raw']]+[timing[m]+timing['raw'] for m in ('svgd5','svgd10','gd10')]+[timing['topk']]
        lines.append('| '+label+' | '+' | '.join(f'{x:.2f}' for x in times)+' |')
    lines += ['','## 下一轮建议','',
              '- 优先用多种子复核公共 SVGD 精修，并在验证集研究步数、Blind 覆盖率与 ES 的权衡。',
              '- P1 先诊断有限混合熵近似及各项梯度的相对尺度；现有证据不支持直接增大物理权重。',
              '- 增加相同续训轮数的二维头对照，以分离联合头、额外 nuisance 监督和续训本身的收益。','']
    tex += [r'\subsection{结论边界与产物}',
            'P1 的有限混合熵项与反馈结构必须根据上表实测消融判断，不能预设其消除欠覆盖。P2 也不因加入排斥项就自动成为校准后验；需要同时检查 ES、覆盖率、脊方向宽度和数值后验距离。所有四个选定 P1 已通过未修改的标准 posterior 导出校验与评分。后续应先针对被观测到的瓶颈改进，再做冻结确认集和多种子评测。',
            '下一轮优先检验公共 SVGD 精修的多种子可重复性，并用验证集选择步数以研究 Blind 覆盖率与 ES 的权衡。P1 应先诊断有限混合熵近似及各项梯度的相对尺度；本轮证据不支持直接继续增大物理权重。联合头自身的收益还需同预算的二维续训对照，以分离额外 nuisance 监督的影响。',
            r'{\sloppy 全部 24 个训练产物、80 个 P2 分布对照、4 个数值参考及成对统计保存在 \path{archive/cvae_physics_20261204}。独立源码仓库为 \path{xrd_inverse/cvae_physics_20261204}；完整 108 行表为 \path{matrix.csv}，详细说明为 \path{research_report.md}，图与直接后验距离为 \path{reference_comparison/}。A100 任务在训练前因 NAS 跨集群不兼容失败，已保留平台证据并改用 Ascend，不宣称 CUDA 路径通过验证。P3 未实施，v2 尚未发布。\par}']
    (root/'research_report.md').write_text('\n'.join(lines)+'\n')
    (root/'report_appendix.tex').write_text('\n'.join(tex)+'\n')
    write_json(root/'research_manifest.json',dict(inputs=[dict(path=str(x),sha256=file_hash(x)) for x in inputs],
        training_fits=24,p1_rows=24,p2_rows=80,reference_rows=4,selected=selected,
        p1_paired_es_ci_negative=p1_wins,training_seconds=sum(x['wall_seconds'] for x in training)))
    checkpoint_provenance=[]
    nas=root.parent
    for task,track,label in configs:
        for method in methods:
            if method=='p1': path=root/'runs'/task/track/selected[label]/'best.pt'
            elif method=='nsf': path=nas/'nsf_pilot_20261124'/'runs'/task/track/'seed0'/'best.pt'
            else: path=nas/'fair_startline_20261202'/'runs'/method/task/track/'seed0'/'best.pt'
            checkpoint_provenance.append(dict(task=task,track=track,method=method,path=str(path),sha256=file_hash(path)))
    write_json(root/'proposal_checkpoint_manifest.json',checkpoint_provenance)
    print(dict(report=str(root/'research_report.md'),appendix=str(root/'report_appendix.tex'),selected=selected))


if __name__=='__main__':main()
