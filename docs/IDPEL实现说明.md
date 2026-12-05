# 第 3 步：IDPEL——从候选局部中选择身份证据

更新日期：2026-10-26。

## 一、这一步让模型多做什么

第 2 步的模型主要根据整张图像判断身份。现在，我们让它在保留整体信息的同时，再观察六个候选局部，并学习哪些局部更适合区分身份。

具体来说，模型先用 CLIP 提取全局特征和 Patch 特征。然后设置六个可学习的 Query：三个偏向图像上、中、下区域，另外三个偏向左、中、右区域。每个 Query 从 Patch 中汇集信息，形成一个局部特征。这里用位置偏置引导它关注对应区域，但没有把图像硬切开，区域以外的 Patch 仍然可以被访问。

这六个局部只是候选证据，不预先规定某个 Query 必须对应人的头部、车灯或动物斑纹。对于不同目标，它可以学习不同的关注内容。

接下来，评分器结合每个局部和整张图像的信息，为六个局部预测权重。六个权重相加为 1，表示当前图像中各局部的相对重要程度；它们不是经过标注校准的遮挡概率。

最后，由全局特征查询六个局部。在这次注意力计算中加入 `log(w + epsilon)`，使评分更高的局部更容易参与融合。融合结果与原有全局特征拼接、映射并归一化，得到最终检索向量 `z`。身份分类、Triplet 和测试检索都使用这条融合路径，测试时只输入图像。

## 二、如何教模型判断局部是否有用

第 3 步的默认配置不启用 Memory，所以比较对象只从当前训练 batch 中选择。第 4 步的配置会在此基础上加入可选的记忆监督。

对于一张训练图像，我们先选一张同身份的正样本，再选一张同类别、不同身份的困难负样本。正样本优先选全局特征相似度较低的观测，负样本则选相似度最高的其他身份。例如，对一张车辆图像，应寻找相似的其他车辆来比较，而不是用明显不同的海龟作为负样本。相同类别的比较对象可以来自不同训练数据源。

对每个局部，分别计算它与正、负样本的六个局部的软匹配程度，再求两者之差。如果某个局部既能与同身份保持相似，又能与相似的其他身份拉开差距，就给它更高的目标权重。匹配时不要求“上部只能和上部对应”，允许视角变化后在其他位置找到相似证据。

把这些差值通过 Softmax 转成目标分布 `t`，再用 `KL(t || w)` 监督评分器。计算 `t` 的整条分支停止梯度，Cue Loss 只能沿预测权重的路径反向传播，不能通过修改目标本身降低损失。软匹配采用按有效候选局部数量归一化的 LogSumExp。

第一版还采用以下具体约定：

- 自身、重复采样、同一原图的增强版本，不作为独立正样本。同一数据源中共享 `sample_id`、`source_image_id` 或 `group_id` 的观测被关联起来。
- 当前对 Cue 正样本采用跨采集组的保守设置：同一组 RGB/NIR/TIR 也不互相作为 Cue 正样本，应优先比较另一组观测。这是当前实现选择，后续可以设计对照；这些图像仍正常参与 ID 和 Triplet 学习。
- 找不到合法正样本，或找不到同类别负身份时，跳过该图像的 Cue 监督，不临时补造标签。日志记录实际有效和跳过的数量。
- 损失接口支持显式局部可见性掩码，但当前数据流程没有提供统一的可见性标注，因此默认使用六个局部，没有实现自动遮挡判定。

训练目标为 `ID Loss + Triplet Loss + cue_weight × Cue Loss`。默认先训练 5 个 epoch 的 ID 和 Triplet，第 6 个 epoch 开始加入 Cue。预热期间局部提取、评分与融合已经参与身份学习，只延迟 Cue 监督。默认温度 `tau_a=0.1`、`tau_c=0.1`、`tau_w=1.0`，Cue 系数为 1，这些都是初始实验设置。

## 三、代码入口与对照开关

| 内容 | 文件 |
| --- | --- |
| 六个 Query、区域偏置、可靠性评分、加权融合 | `model/idpel.py` |
| batch 内比较对象选择、软局部匹配、Cue Loss | `loss/idpel_loss.py` |
| Cue 预热和有效样本统计 | `processor/idpel.py` |
| 统一训练、恢复和测试入口 | `train_baseline.py` |
| IDPEL 参数 | `configs/object/clip_idpel.json` |
| 局部权重和注意力导出 | `processor/idpel_diagnostics.py` |

训练器继续使用第 1 步的联合数据清单；数据源的训练、测试角色不变。新增参数有独立优化器参数组，默认局部学习率与分类头相同。原全局基线的参数组和配置继续兼容。

提供三个模式，使用不同输出目录分别训练：

| 模式 | 使用内容 |
| --- | --- |
| `--idpel-mode global` | 第 2 步的全局基线 |
| `--idpel-mode parts` | 六个局部和普通融合注意力，关闭可靠性评分及 Cue，导出均匀权重 |
| `--idpel-mode idpel` | 完整 IDPEL，按预热设置启用 Cue |

如需单独观察“可靠性参与融合，但没有 Cue 监督”，可在 IDPEL 模式设置 `--cue-weight 0`。模型参数、温度、预热设置、标签映射和优化器状态均随 checkpoint 保存。续训沿用保存的模式和 Cue 参数；改变消融设置应重新开始一次实验。

## 四、运行方式

以下命令从项目根目录执行。Windows 本地可将 `python` 替换为 `.venv\Scripts\python.exe`。

本地短跑：明确把 Cue 预热设为 0，立即检查新增监督，同时执行三个小规模检索任务。

```bash
python -B train_baseline.py --config configs/object/clip_idpel.json --smoke --cue-warmup-epochs 0 --device cpu --output logs/step3_smoke
```

继续该短跑，检查模型和训练状态恢复：

```bash
python -B train_baseline.py --resume logs/step3_smoke/checkpoint_last.pth --device cpu --output logs/step3_resume
```

正式完整 IDPEL 训练使用原始 CLIP 权重重新初始化，保留默认预热；当前入口支持单进程、单设备。多卡支持按实施计划后续完成。

```bash
python train_baseline.py --config configs/object/clip_idpel.json --device cuda --output logs/clip_idpel --evaluate
```

两种基础对照：

```bash
python train_baseline.py --config configs/object/clip_idpel.json --idpel-mode global --device cuda --output logs/clip_global --evaluate
python train_baseline.py --config configs/object/clip_idpel.json --idpel-mode parts --device cuda --output logs/clip_parts --evaluate
```

测试同一个已完成训练的模型：

```bash
python train_baseline.py --resume logs/clip_idpel/checkpoint_last.pth --eval-only --device cuda --output logs/clip_idpel_test
```

正式训练应新开输出目录。短跑 checkpoint 的普通续训会继承短跑限制，不能把它当作已经完成正式训练的模型。服务器数据路径仍通过 `--manifests`、`--data-root`、`--pretrained` 或配置指定。

## 五、如何查看结果

`train_log.jsonl` 和 `training_report.json` 记录损失、Cue 是否启用、有效图像数、有效局部数及跳过数。`cue_loss` 是每个 batch 内有效图像的 KL 均值，再按 batch 图像数汇总；总损失还乘以配置的 Cue 系数。`cue_active=0` 表示预热或关闭；启用但有效图像数为 0 时，表示这批数据找不到合法关系。

`idpel_diagnostics.json` 保存固定一张真实测试图像的六个权重、局部特征范数、Patch 网格及实际融合注意力。`idpel_attention.svg` 展示六个 Query 的关注分布，每张热力图独立缩放颜色。热力图用于查看关注位置，不等同于目标分割。此过程只有前向计算，不用测试身份监督模型。

本地检查记录和限制见下方。第 3 步的配置只使用 batch 内 IDPEL；后续可选模块见 `docs/CMSEM实现说明.md` 和 `docs/FMEG实现说明.md`。实验有效性与性能提升仍需后续服务器完整训练和对照结果支持。

### 本地检查记录（2026-10-26）

- 使用用户提供的真实 `ViT-B-16.pt`，152/152 个视觉参数键加载成功，骨干未冻结。
- 第一轮短跑完成 2 次更新，8 张训练图像产生 8 个有效 Cue 样本、48 个受监督局部，Cue Loss 为 0.006886，无跳过或溢出更新。骨干、六个 Query、评分器和融合参数都有更新。
- checkpoint 重载后，检索向量、六个局部和可靠性权重的最大差值为 0。
- RGBNT201、Market-1501、GZGC 各执行了 2 张 query、8 张 gallery 的诊断检索。该小集合使用标签保证存在合法正例，只用于检查检索流程，不报告为正式性能。
- 从第 1 轮 checkpoint 恢复到第 2 轮，再完成 2 次更新，累计 4 次；第二轮另有 8 个有效 Cue 样本、48 个受监督局部，重载差值仍为 0。更新后的实现重新加载该 checkpoint，并再次通过三个小集合的推理检查。
- 全套 132 项自动测试通过，其中新增 45 项覆盖模型、Cue、训练接线、配置和诊断导出，包括梯度到达、可靠性实际改变融合、无有效样本、预热、消融及精确恢复。CPU float16/bfloat16 注意力和完整小模型 bfloat16 路径通过数值检查；当前环境没有 CUDA，服务器实际 CUDA/多卡检查仍待后续步骤。

完整检查命令：

```bash
python -B -m unittest discover -s tests
```

本次主要产物：`logs/step3_smoke/training_report.json`、`logs/step3_resume/training_report.json`、`logs/step3_verified/idpel_diagnostics.json` 和 `logs/step3_verified/idpel_attention.svg`。
