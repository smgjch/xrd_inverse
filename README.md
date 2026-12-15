# PXRD-LatticeBench

统一的模拟粉末 XRD 晶格参数反演任务、baseline 接入与独立评测工具。已知晶体原型，估计连续晶格参数；全部数据为模拟数据。

v0.2 加入固定有限角度窗口、低计数与未知仪器参数，保留 v0.1。支持用**一份联合测试预测**分别汇报 v0.1、v0.2、等权联合成绩。

仓库提供统一评测工具、共享 ConvNeXt1D 编码器的点回归 / MDN8 / NSF / cVAE、纯 PyTorch 解析衍射算子，以及训练期物理融合和 SVGD / GD / Top-K 公共精修。

**当前阶段以单种子 synthetic Pilot 收尾。** main 数据、main_physics128、三种子训练及数据规模实验已取消。本仓库发布 v0.2 Pilot 代码、结果与阶段论文，不宣称完成独立确认实验或真实实验谱验证。

## 阶段论文与结果

[论文 PDF](paper_initial/report.pdf) · [LaTeX 源码与编译说明](paper_initial/README.md) · [P0–P2 完整结果](docs/cvae_physics_results_20261204.md) · [后续 Pilot 审计](docs/PILOT_FINDINGS.md)

论文 **Physics-Guided Generative Inference from Partial Powder Diffraction** 共 12 页（正文 6 页、参考文献 1 页、附录 5 页）。论文保留早期冻结的 P0–P2 结果；后续匹配续训、验证集校准、P3 与 OOD 审计单独归档，不能混用两版结果。

| 结果快照 | 数据与结论 | 可复查文件 |
| --- | --- | --- |
| 阶段论文 / P0–P2 | 四配置、seed 0；cVAE + SVGD10 的 V-ES 降低约 3.9%–9.2%，覆盖率仍有局限 | [数值表与配对统计](reports/physics_pilot/README.md) |
| 后续 Pilot 审计 | P1 唯一修正仅 2/4 配置严格改善，按止损规则冻结；补齐点模型精修、P3 和失配审计 | [完整汇总](reports/pilot_followup/README.md) |

原生 256 个 i.i.d. 样本使用官方独立配对 ES；精修粒子使用全配对 V-ES，并单列覆盖率、宽度和数值参考距离。SVGD10 / GD10 / Top-K 均匹配每谱 **2,560 次额外似然前向**，这不代表反向、核计算或墙钟耗时相同。结构聚簇 bootstrap 区间不代表训练种子方差。

## 数据与协议

**完整 pilot 数据（含 train / validation / test 和全部标签）已发布至 [Hugging Face](https://huggingface.co/datasets/smgjch/PXRD-LatticeBench)。** 数据版本为 `v0.2-pilot`，工具版本为 `0.2.1`。GitHub 保存源码与协议，数据文件从 Hugging Face 下载。

- [v0.2 实验协议与接入流程](docs/v0.2实验协议.md)
- [v0.1 完整实验协议、指标与方法迁移指南](docs/实验协议与接入指南.md)
- [ConvNeXt1D 回归基线：模型、训练与评测](docs/ConvNeXt基线.md)
- [ConvNeXt1D pilot 测试成绩与训练曲线](reports/convnext_pilot/README.md)
- [Conditional NSF / NPE：模型、训练与评测](docs/NSF基线.md)
- [NSF pilot：后验、点预测与配对比较](reports/nsf_pilot/README.md)
- [方法元数据模板](examples/method_metadata.json)
- [离线预测导出](examples/export_npz.py)
- [数据下载、字段说明与 Hugging Face 用法](docs/数据下载与使用.md)

## 安装

Python 3.11。仅评分可安装 `.[hub]`，无需 PyTorch；下面安装全部基线与测试依赖。原方法可以保留自己的训练环境。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test,hub,baseline]'
pytest -q
```

重建冻结的 Linux 评分依赖可用 `requirements-evaluator.lock.txt`。数据以协调者发布的文件和 dataset_id 为准，不要求合作者重复模拟。

## 下载统一数据

```bash
# 推荐：下载一个联合版本，包含训练、验证、测试谱及全部标签。
xrdbench download --task rutile --track blind --suite v0.1+v0.2 \
  --output data/rutile/blind/v0.1+v0.2

# 全部 12 个配置：2 原型 × 2 赛道 × 3 版本。
xrdbench download --all --output data
```

默认固定到本次发布的 Hugging Face commit，自动核对压缩包 SHA-256、manifest 指纹和每个原始文件的 SHA-256。可用 `--cache-dir` 指定云盘缓存。公开数据无需 token。下载失败可重新运行；已有且完整一致的目标目录会复用，不覆盖其他数据。

| 每个原型、赛道下的版本 | train 谱数 | validation 谱数 | test 谱数 |
| --- | ---: | ---: | ---: |
| v0.1 | 10,000 | 3,072 | 5,632 |
| v0.2 | 10,000 | 3,072 | 3,072 |
| v0.1+v0.2 | 10,000 | 6,144 | 8,704 |

每个配置均为 5,000 / 512 / 512 个独立结构。各版本与赛道共享部分结构或观测，不能将 12 个配置当成独立样本直接拼接。原始目录 `public/val` 对应 Hugging Face 的 `validation`；`private/test` 是兼容旧工具的目录名，其测试标签在本次发布中完全公开。训练与调参仍只使用 train/validation，test 仅供最终评估。

## 十分钟内验证接入

下面运行无谱 prior 对照，只验证流程，不产生已训练模型成绩。命令拒绝覆盖已有输出目录。

```bash
XRD_WORK="$PWD/outputs/demo-v02"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

xrdbench generate --task rutile --track blind --suite v0.1+v0.2 \
  --preset smoke --output "$XRD_WORK/data"
xrdbench audit --public "$XRD_WORK/data/public" --private "$XRD_WORK/data/private"
xrdbench run --public "$XRD_WORK/data/public" --adapter xrdbench.api:PriorSampler \
  --kind posterior --output "$XRD_WORK/prior_prediction"
xrdbench score --public "$XRD_WORK/data/public" --private "$XRD_WORK/data/private" \
  --submission "$XRD_WORK/prior_prediction" --output "$XRD_WORK/prior_score"
xrdbench summarize --scores "$XRD_WORK/prior_score" --output "$XRD_WORK/report"
```

报告生成 `report.md`、`matrix.csv`、`conditions.csv`、`results.json`。每份联合测试提交分成三个评测域，联合主成绩对旧/新 ID 条件各给 50% 权重；旧 OOD/stress 单列。

## 合作者流程

1. 用 `xrdbench download` 获取统一数据，记录 dataset_id；使用 train 训练，validation 选择超参数和 checkpoint。
2. 实现 `Adapter(context, checkpoint)`、`predict(batch, n_samples, seeds)` 和 `synchronize()`，或在原环境导出 NPZ。
3. 在对应原型/赛道的联合 public/test 上导出一次预测，用 `xrdbench validate` 检查。
4. 使用下载包中公开的 private/test 标签执行 `score`，再用 `summarize --scores ...` 汇总多方法、多种子结果。

预测类型为 point、posterior（256 个原始样本）或 candidates（64 个候选和选定点）。模型不能读取测试标签、干净谱或隐藏 nuisance。精修/重排后的集合不得冒充原始后验。

PyTorch 接线示例见 [torch_point_adapter.py](examples/torch_point_adapter.py)，它不是 DeepLPnet/AlphaDiffract 的复现。对输入、先验和输出约定有疑问时以协议文档为准。

## 数据与发布

```bash
# 维护者生成新版本时使用；标准比较请直接下载冻结发布，不重新生成测试数据。
python -m examples.generate_matrix --task rutile --preset pilot --output "$XRD_DATA_ROOT"
python -m examples.generate_matrix --task zno --preset pilot --output "$XRD_DATA_ROOT"
```

目录为 `<data-root>/<task>/<track>/<suite>/{public,private}`。三套训练配方都保持每结构两张谱；联合版各取一张旧/新域观测。比较训练配方是可选实验，不是生成三个测试分数的必要条件。

`.gitignore` 排除 NPZ/Parquet/Arrow 数据、压缩包、checkpoint、预测、环境、缓存、日志、密钥和私有部署记录；保留源码、文档和可公开的小型汇总 CSV/JSON。数据集沿用 Hugging Face 仓库的 Apache-2.0 许可证。仓库不包含训练权重或真实实验 XRD。

## 方法与复现入口

| 功能 | 实现 / 说明 |
| --- | --- |
| MDN8 与 cVAE 公平基线 | `xrdbench.train_mdn`、`xrdbench.train_cvae`，共享 ConvNeXt 编码器 |
| P0 解析物理与 Blind 联合头 | [torch_physics.py](xrdbench/torch_physics.py)、[physics_cvae.py](xrdbench/physics_cvae.py) |
| P1 反馈编码与有限混合 VI | [方法说明](docs/cvae_physics_p0_p2.md)、`xrdbench.train_physics_cvae` |
| P2 同预算粒子精修 | [particle_refinement.py](xrdbench/particle_refinement.py)、[study_inference.py](xrdbench/study_inference.py) |
| 数值后验与认证审计 | [bayes_posterior.py](xrdbench/bayes_posterior.py)、`examples.run_physics128_bayesian` |
| P3 与后续 Pilot | [public_fallback.py](xrdbench/public_fallback.py)、[执行与边界](docs/PILOT_EXECUTION.md) |

```bash
# 查看训练参数；默认设备为 NPU，CPU 调试需显式传 --device cpu。
python -m xrdbench.train_cvae --help
python -m xrdbench.train_mdn --help
python -m xrdbench.train_physics_cvae --help
```

实验编排脚本的 `--nas` 是由调用者提供的实验归档根目录，并非公共下载地址。完整重跑需要按脚本目录约定准备数据、重训权重和数值参考；本次 GitHub 发布不包含 checkpoint 或全量预测。论文图表的最小复现输入已随仓库提供，无需重新训练。

## 目录

| 路径 | 内容 |
| --- | --- |
| `xrdbench/` | 模拟器、协议、模型、物理算子和评分实现 |
| `examples/`、`tests/` | 接入与实验脚本、自动化验证 |
| `docs/` | 协议、方法、冻结规则及单种子研究边界 |
| `paper_initial/` | 当前阶段论文 PDF、LaTeX 与必要图表 |
| `reports/physics_pilot/` | 论文使用的冻结 P0–P2 统计与几何诊断 |
| `reports/pilot_followup/` | 后续 Pilot 审计及验证选型结果 |
| `reports/convnext_pilot/`、`reports/nsf_pilot/` | 较早基线结果，保留各自评测口径 |

## 边界

解析算子与原模拟器对齐，但阈值、并峰和归一化使其分段可微；有限精度计算不等于零误差。Blind 物理推断联合处理隐藏 nuisance，额外训练监督需与纯 2D 基线区分。

有限步 SVGD 不保证收敛、恢复遗漏模式或达到 90% 覆盖率；Top-K 可能降低 ES 同时严重欠覆盖。空掩码的先验回退是严格结论，可见零计数回退是另行声明的启发式。数值后验认证只检查名义模型的数值收敛，不能证明 OOD 下物理模型正确。

旧 CLI 的公共候选评分仍仅支持 calibrated；Blind 联合精修在独立研究管线中评估，不改变冻结的官方 posterior 提交规则。训练与轨迹门禁在 CPU / Ascend NPU 验证，CUDA 训练未验证。
