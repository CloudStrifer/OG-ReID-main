# 第 4 步：CMSEM——用历史身份关系指导局部证据选择

更新日期：2026-10-26。

## 一、这一步让模型多做什么

第 3 步已经让模型从六个候选局部中学习哪些更适合区分身份。但比较对象只来自当前 batch，数量比较有限。例如，当前这辆车真正相似的另一辆车，可能在之前的 batch 中出现过，这一批却没有它。

CMSEM 就是把之前见过的训练身份保存成特征记忆，让模型能够利用历史身份关系学习。这里保存的是特征原型，不是原始图像。每个原型可以理解为某个身份在训练过程中逐步积累的代表特征。

现在，模型为一张训练图像判断局部是否有用时，可以先从记忆中找到同类别的相似身份，再比较双方的局部证据。这样，记忆库直接参与局部权重的学习，而不只是多提供一些身份负样本。

## 二、记忆库保存哪些内容

每个训练身份有三类记忆：

| 记忆内容 | 保存什么 | 用来做什么 |
| --- | --- | --- |
| 身份原型 | 该身份的融合检索特征 `z` 的动量原型 | 寻找相似身份，并提供身份对比参考 |
| 身份—模态原型 | 真实存在的 RGB、NIR、TIR 等观测各自的 `z` 原型 | 学习同身份在不同真实模态下的对应关系 |
| 局部证据原型 | 六个 Part Query 对应的局部特征原型 | 为局部权重提供历史正、负证据 |

这里的身份原型使用最终融合特征 `z`。从记忆中检索相似身份时，也使用当前图像的 `z`，避免把原始 CLS、CLIP 的 512 维投影和融合特征混在一起比较。

所有身份、类别、模态和来源映射只从训练清单建立。当前清单有 1,632 个训练身份、2,384 个真实身份—模态组合。只有 RGB 的身份只注册 RGB，不为它创建虚构的 NIR/TIR 原型。已注册的原型在尚未收集到有效特征时仍是无效状态，不参与监督。

局部原型按六个 Query 分别积累，但比较两张图像的局部集合时，仍允许跨位置软匹配；不要求所有类别的同一个 Query 都代表相同的身体部位。

## 三、记忆如何参与训练

### 1. 用历史局部证据监督权重

对于当前图像，先根据 `z` 与身份原型的相似度，选出同类别、不同身份的 Top-K 困难负身份。默认最多选择 4 个，不足时使用实际可用数量。

同身份的有效局部原型组成正集合；这些困难负身份的有效局部原型组成负集合。对于当前的每个局部，分别计算与正、负集合的软匹配程度，再把两者之差转成目标权重。匹配按实际有效局部数量归一化，目标分布停止梯度，最后仍用 Cue Loss 监督当前评分器。

是否使用记忆，是按每张图像单独判断的：

- 记忆中有合法正、负局部证据，就使用记忆生成的 Cue 目标。
- 记忆不足，就为这张图像回退到第 3 步的 batch 内 Cue。
- 两种方式都缺少合法关系，就跳过它的 Cue。

每张有效图像只贡献一次 Cue，不把两套 Cue Loss 简单相加。记忆版 Cue 的困难负身份严格来自相同语义类别，不用明显不同的类别替代。

### 2. 用真实模态原型学习身份关系

另加入 Memory Loss，让当前图像的 `z` 接近同身份的有效模态原型，并与其他身份的原型区分。

正样本集合优先使用该身份所有已初始化的真实模态原型，包含可用的同模态和异模态正原型。若没有有效模态原型，但身份原型有效，则回退到身份原型。已有模态原型时，不再把身份原型重复计为正样本，避免 RGB 单模态身份被重复计数。

负样本包括最多 4 个同类别困难负身份，以及最多 2 个跨类别负身份，每个负身份只贡献一个身份原型。前者提供细粒度身份比较，后者保留统一空间中的类别间区分。当前身份始终排除；没有合法正原型或负原型时，跳过该图像的 Memory Loss。

损失采用多正样本的对比形式：分子是所有正原型相似度的指数和，分母是正、负原型的指数和。计算使用稳定的 LogSumExp。原型和困难身份选择都停止梯度，Memory Loss 的梯度回到当前 `z`。

总目标为：

```text
ID Loss + Triplet Loss + cue_weight × Cue Loss + memory_weight × Memory Loss
```

## 四、记忆何时收集，怎样更新

默认 `memory_warmup_epochs=5`。前 5 个 epoch 不查询、不收集记忆；从第 6 个 epoch 开始，在线逐步填充记忆库，不额外离线遍历整个训练集。

每个训练步骤按以下顺序执行：

1. 模型前向，得到当前 `z`、六个局部和可靠性评分。
2. 读取旧记忆，计算 Cue 和 Memory Loss，并与 ID/Triplet 一起反向传播。
3. 优化器成功更新参数。
4. 将本次前向得到的特征停止梯度，再写入记忆。

因此，第 6 个 epoch 的首批仍从空库开始；该批成功更新后，后面的 batch 才能查询到它留下的原型。若 AMP 溢出导致优化器跳过更新，记忆也不更新。更新使用本次前向的特征，不为写记忆再次前向。

同一身份、同一身份—模态组合，以及同一局部槽位，先聚合本批均值，再各执行一次 EMA。首次有效观测直接初始化，后续采用 `Norm(beta × old + (1-beta) × batch_mean)`，默认 `beta=0.9`。记忆以 FP32 保存，均值和范数使用 FP64 累积；零范数或相消结果不覆盖已有原型。

Cue 预热与记忆预热是独立参数。默认两者都为 5；预热期间，局部提取、评分和融合仍参与 ID/Triplet 学习。

## 五、保存、恢复和测试

模型仍沿用第 3 步的 IDPEL 结构，记忆是训练器之外的独立状态，不加入模型参数或优化器。checkpoint 在 `extra.cmsem_state` 中保存原型、有效状态、观测计数、更新次数及结构元信息。

训练恢复前先核对身份、类别、来源、真实身份—模态配对、维度和动量设置，再恢复模型、优化器与记忆。记忆缺失或元信息不一致时拒绝续训，不能静默用空记忆继续。增加训练数据、改变标签映射或更换消融设置，应开启新实验。

测试时只构建图像模型，不构建、查询或更新记忆库。测试身份不进入记忆，测试也不依赖已知类别或模态标签。checkpoint 虽包含训练记忆，提取测试特征的前向路径只使用图像。

分布式记忆更新已经支持跨 rank 汇集变长 batch，再统一聚合和 EMA；CPU 双进程 Gloo 检查通过，包括空 batch 和错误元信息的共同拒绝。完整多卡训练入口、梯度溢出时的跨 rank 协调和 CUDA 实测仍按第 7 步完成，当前入口继续限制单进程、单设备。

第 5 步已通过身份与模态屏蔽参数接入因子留出。类别/域任务屏蔽该条件全部身份；由于当前身份和局部原型聚合了多种模态，模态任务保守停用全部记忆监督，不声称已经重建不含该模态的聚合原型。详见 `docs/FMEG实现说明.md`。

## 六、代码和运行命令

| 内容 | 文件 |
| --- | --- |
| 稀疏原型、EMA、有效状态、严格恢复及分布式同步 | `model/cmsem.py` |
| 记忆版 Cue 和多正样本 Memory Loss | `loss/cmsem_loss.py` |
| 预热、逐图回退、优化后写入和训练数据检查 | `processor/cmsem.py` |
| 配置、checkpoint、训练与测试接线 | `train_baseline.py` |
| 默认参数 | `configs/object/clip_cmsem.json` |
| 真实跨模态历史关系检查 | `verify_cmsem.py` |

从项目根目录执行。Windows 本地可把 `python` 替换为 `.venv\Scripts\python.exe`。

普通短跑和恢复检查：

```bash
python -B train_baseline.py --config configs/object/clip_cmsem.json --smoke --cue-warmup-epochs 0 --memory-warmup-epochs 0 --device cpu --output logs/step4_smoke
python -B train_baseline.py --resume logs/step4_smoke/checkpoint_last.pth --device cpu --output logs/step4_resume
```

短跑只有两批，可能尚未重访同一个训练身份。此时 Memory Loss 为 0、Cue 使用 batch 监督是正常行为，不代表记忆没有保存。专门确认历史监督生效，可执行：

```bash
python -B verify_cmsem.py --device cpu
```

该检查从 RGBNT201 训练部分选两个身份，各取不同采集组的 RGB 和 NIR，共 4 张真实图像。固定这批图像执行两次更新，保证第二步存在历史正、负原型，并检查两类损失的梯度。它只是一项诊断，不改变正式联合采样器，也不产生论文性能指标。

正式训练保留默认预热，使用新输出目录：

```bash
python train_baseline.py --config configs/object/clip_cmsem.json --device cuda --output logs/clip_cmsem --evaluate
```

关闭 Memory Loss，但保留记忆指导 Cue；或完全关闭 CMSEM 回到第 3 步：

```bash
python train_baseline.py --config configs/object/clip_cmsem.json --memory-weight 0 --device cuda --output logs/cmsem_cue_only --evaluate
python train_baseline.py --config configs/object/clip_cmsem.json --no-cmsem --device cuda --output logs/idpel_without_memory --evaluate
```

测试固定 checkpoint：

```bash
python train_baseline.py --resume logs/clip_cmsem/checkpoint_last.pth --eval-only --device cuda --output logs/clip_cmsem_test
```

`--memory-weight 0` 仅关闭 Memory Loss，仍收集记忆并用于 Cue；`--no-cmsem` 才关闭整个模块。改动模式、动量、温度或预热时需重新开实验。服务器数据路径沿用 `--manifests`、`--data-root`、`--pretrained` 的设置方式，原有训练/测试角色不变。

日志中的 `cue_memory_valid_anchors`、`cue_batch_valid_anchors` 分别记录使用历史或 batch 关系的图像数，`mem_valid_anchors` 记录 Memory Loss 的有效图像数。`cue_loss`、`mem_loss` 先在每批有效图像中求均值，再按 batch 图像数汇总，不是整个 epoch 所有有效图像的加权均值。`memory_structure.json` 记录本次运行开始时的记忆结构和状态，`training_report.json` 记录结束状态；`update_steps` 是非空记忆更新调用的累计次数。

### 本地检查记录

- 使用真实 CLIP ViT-B/16，152/152 个视觉参数键成功加载。
- 普通联合采样短跑完成 2 次更新，记忆从 0 增至 4 个身份原型、4 个模态原型、24 个局部原型；模型重载差值为 0，记忆所有张量和元信息精确恢复。
- 固定真实 RGB/NIR 检查中，第一步 4 张图像使用 batch Cue；第二步 4 张图像全部使用记忆 Cue，同时 4 张图像产生有效 Memory Loss。第二步 Memory Loss 为 0.010138，Cue 为 0.004997；两条监督路径的输入梯度范数均大于 0，骨干参数也有更新。
- 普通短跑的 RGBNT201、Market-1501、GZGC 各执行 2 张 query、8 张 gallery 的诊断检索，不作为正式性能。
- 普通 checkpoint 恢复后从第 2 次更新继续到第 4 次，原记忆完整保留，结束时有 8 个身份原型、8 个模态原型和 48 个局部原型；模型重载差值仍为 0，记忆张量与元信息精确恢复。
- 使用恢复后的同一个 checkpoint 单独执行 `--eval-only`，三个诊断检索任务通过，不创建或查询记忆库。
- 全套 177 项自动测试通过，其中本步骤新增 45 项，覆盖数学公式、梯度、预热/回退、优化后更新、非法元数据在更新前拦截、精确续训和真实 CPU 双进程同步。当前只完成 CPU 实测，性能提升需服务器完整训练及消融实验验证。

完整自动检查命令：

```bash
python -B -m unittest discover -s tests
```

主要检查记录：`logs/step4_smoke/training_report.json`、`logs/step4_resume/training_report.json`、`logs/step4_real_relationships/verification.json` 和 `logs/step4_inference/smoke_retrieval.json`。
