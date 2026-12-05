# 第 5 步：FMEG——训练证据选择机制适应条件变化

更新日期：2026-10-26。

## 一、这一步让模型多做什么

前两项创新已经让模型学会提取局部证据，并利用历史身份关系判断哪些局部更有用。第 5 步进一步考虑：如果目标类别、成像模态或数据来源变了，这套证据选择方法还能不能发挥作用？

例如，一次训练中暂时留出海龟，只让模型用其他类别的样本做一次临时学习，再看它能否在海龟图像上区分身份、选择有效局部。下一次可以换成留出车辆、TIR 或某个训练来源。

这里的“留出”只发生在一次训练任务内部。内循环样本和留出样本都来自允许使用的源训练部分，不新增开发验证集，也不使用 Market-1501 等正式外部测试数据。海龟在这个例子中是模拟的新条件，不是从整个训练过程永久删除。

第 5 步增加的是训练过程，测试时仍然使用同一个 IDPEL 图像模型，单次前向输出检索向量。

## 二、如何构造真实的留出任务

每个 episode 分成内循环部分和留出部分。当前分别构造三种任务：

| 留出因子 | 内循环部分 | 留出部分 |
| --- | --- | --- |
| 类别 | 从其他训练类别采样 | 一个被留出的语义类别 |
| 模态 | 同一个真实训练来源、同一类别中，使用其他实际存在的模态 | 被留出的真实模态；两侧使用同一组训练身份 |
| 数据域 | 同一语义类别的其他训练来源 | 被留出的训练来源；不要求来源之间共享身份 |

例如，模态任务可以在 MSVR310 内使用 RGB/NIR 做临时学习，再用 TIR 检验；数据域任务可以从 MSVR310、VeRi 采车辆，再留出 RGBNT100 的车辆。当前行人训练域只有 RGBNT201，不能为了构造域任务而把 Market 的测试数据混进来。

采样器只建立实际可行的组合。当前数据可提供 6 个类别留出候选、9 个模态留出候选和 3 个数据域留出候选。不可行组合会记录原因，跳过该组合，不为只有 RGB 的动物生成虚构的 NIR/TIR。三个可用因子在 episode 序列中轮换，具体候选按固定种子采样。

默认一个 episode 共 32 张图像，两侧各 16 张；每侧 4 个身份，每身份 4 张。每侧身份必须至少有 2 个不同的真实观测，优先选不同采集组。真实观测数量不足 K 时，只能在已存在的观测耗尽后复用，不把同一原图的增强版本当成新增观测。

总 batch 大小必须至少为 `4×K`，并且能被 `2×K` 整除。本地短跑用 8 张、K=2。首版 episode 读取采用同步方式，`num_workers=0`；原有普通联合读取和旧 meta 入口不被替换。

## 三、临时内更新与真正的外更新

首先用原始参数在内循环样本上计算基础损失：

```text
L_inner = ID + Triplet + cue_weight × Cue + memory_weight × Mem
```

随后只对局部提取、可靠性评分和融合参数，计算一次临时更新：

```text
temporary = original - inner_lr × stop_gradient(inner_gradient)
```

骨干和分类头不参与临时适应。这里没有用新权重覆盖原模型，而是通过 `torch.func.functional_call` 使用临时参数进行留出前向。两次前向的 buffers 都克隆，临时状态不会污染原模型。

在留出样本内部计算：

```text
L_meta = heldout_Triplet + heldout_cue_weight × heldout_Cue
L_total = L_inner + meta_weight × L_meta
```

留出 Cue 只根据留出集合自己的同身份正样本和同类别负身份生成，不向内循环样本或记忆借比较对象；留出部分不计算身份分类 CE，也不使用 Memory Loss。

最后对总损失反向传播，并由正式优化器更新原始参数。临时参数与原始参数之间保留恒等梯度连接，只有内梯度停止梯度，因此忽略二阶项后，留出损失仍会实际更新原模型的证据机制。不是只计算一个 Meta Loss 写入日志。

骨干默认仍接收基础损失和留出损失的正常梯度，只是不做临时内更新；如需固定骨干，可用已有的 `--freeze-backbone`。分类头只接收内循环身份分类的监督。

同时提供 `--no-inner-loop` 对照：保持同一套 episode 采样和留出目标，但不执行临时参数更新。这样后续可以区分因子留出训练与元更新各自的作用。

## 四、怎样避免通过记忆提前看到留出条件

FMEG 不会原地删除或清零原型，而是为这一轮的记忆损失提供屏蔽条件：

- 类别留出：屏蔽该类别的所有训练身份记忆，包括本轮未采到的身份。
- 数据域留出：屏蔽该训练来源的所有身份记忆。
- 模态留出：当前身份和局部原型聚合了多种模态，无法安全地从中减去某个模态。因此这一轮保守停用全部记忆监督，内循环 Cue 回退到 batch 内关系，不把混合原型伪装成已隔离原型。

留出部分始终只计算自己的 Triplet/Cue，不读取记忆。临时适应过程中也不更新记忆。

只有正式外更新成功后，才把**原始参数内循环前向**产生的特征停止梯度，交给 CMSEM 更新。留出图像和临时适应后的特征都不写入本轮记忆；溢出或异常导致正式更新失败时不写入。

这种模态处理是第一版的保守实现。它保证当前任务不借聚合记忆读取被留出的模态，但尚未实现“重建不含留出模态的局部记忆”。这个限制会在实验设置中明确说明。

## 五、预热、恢复和日志

默认 `fmeg.warmup_epochs=5`。前 5 个 epoch 把 episode 两侧合在一起做普通源训练，不执行临时适应；第 6 个 epoch 开始执行因子留出元训练。Cue 和 Memory 各自的预热参数继续独立生效，默认也为 5。

初始配置为：内学习率 0.001、Meta 系数 1、留出 Cue 系数 1，使用一次一阶临时更新。为先保证数值正确，默认使用 FP32；实际 CUDA 和多卡运行仍在第 7 步检查。

episode 由 `seed + epoch + step` 确定，不另外维护容易丢失的采样 RNG。checkpoint 保存完整 FMEG 配置、临时适应参数名单和训练清单/候选配置指纹；恢复时先核对指纹和记忆结构，再恢复模型、优化器与 RNG。默认恢复到已完成 epoch 的下一轮，不提供尚未结束 epoch 内任意位置的恢复。

`episode_structure.json` 记录实际可行组合及跳过原因。`train_log.jsonl` 和 `training_report.json` 记录各因子任务数、Meta Loss、留出有效 Triplet/Cue 数量及临时参数最大变化，并保留每个 epoch 最先 3 个任务的留出值、身份和记忆屏蔽情况。

活动元训练中的 `samples` 是基础损失使用的内循环观测数，`meta_samples` 是留出观测数，`episode_observations` 是两侧总和。`memory_disabled_for_modality` 表示因模态聚合无法安全隔离而停用记忆的任务比例。某批缺少合法关系时仍按原规则跳过对应项，不补造 Cue 或原型。

代码实施的中断续接记录另存于 `docs/FMEG实施进度.md`。额度或会话中断后，先读取该文件，再检查其中的 checkpoint、日志和未完成事项，避免重复实现。

## 六、文件与命令

| 内容 | 文件 |
| --- | --- |
| 三类真实 episode 采样与同步读取 | `datasets/unified/episodes.py` |
| 函数式内更新、一阶连接、留出目标 | `processor/fmeg.py` |
| 因子检查、记忆屏蔽、外优化与统计 | `processor/fmeg_training.py` |
| 配置、恢复、清单指纹和统一入口 | `train_baseline.py` |
| 完整三模块配置 | `configs/object/clip_fmeg.json` |

以下命令在项目根目录执行，Windows 可把 `python` 换成 `.venv\Scripts\python.exe`。

本地短跑明确关闭三个预热，立即检查元训练。默认 3 个 episode，覆盖三个可行因子：

```bash
python -B train_baseline.py --config configs/object/clip_fmeg.json --smoke --fmeg-warmup-epochs 0 --cue-warmup-epochs 0 --memory-warmup-epochs 0 --device cpu --output logs/step5_smoke
python -B train_baseline.py --resume logs/step5_smoke/checkpoint_last.pth --device cpu --output logs/step5_resume
```

正式完整训练：

```bash
python train_baseline.py --config configs/object/clip_fmeg.json --device cuda --output logs/clip_fmeg --evaluate
```

相同因子留出、没有内循环的对照：

```bash
python train_baseline.py --config configs/object/clip_fmeg.json --no-inner-loop --device cuda --output logs/factor_holdout_no_inner --evaluate
```

完全关闭 FMEG，回到 IDPEL+CMSEM 的普通联合训练：

```bash
python train_baseline.py --config configs/object/clip_fmeg.json --no-fmeg --device cuda --output logs/cmsem_without_fmeg --evaluate
```

如需只研究某一种真实因子，可新开实验并加 `--fmeg-factors category`、`modality` 或 `domain`。改变内更新、Meta 权重、预热或因子设置时，应新开实验，不静默改变已有 checkpoint 的训练方式。

最终模型测试不进行临时更新，也不构造训练 episode 或记忆：

```bash
python train_baseline.py --resume logs/clip_fmeg/checkpoint_last.pth --eval-only --device cuda --output logs/clip_fmeg_test
```

原有训练来源、外部测试来源和待补充数据接口继续保持第 1 步的安排。

## 七、本地检查记录

- 全套 212 项自动检查通过，本步骤新增 35 项：11 项采样、6 项元目标、13 项集成、5 项配置。
- 检查了临时参数确实改变留出输出、原参数/buffers 不被覆盖、一阶梯度等于临时参数梯度、没有内梯度的安全处理，以及无内循环对照。
- 检查了整因子记忆屏蔽、模态停用记忆、成功后仅写内循环观测、失败不写、非法正式测试数据拒绝和精确续训。
- 真实 CLIP ViT-B/16 的 152/152 个视觉键加载成功，骨干未冻结。短跑三因子各 1 次，12 个留出有效 Triplet 和 12 个留出有效 Cue，Meta Loss 为 0.191647。
- 恢复后再做三因子各 1 次，累计 6 次正式更新，留出有效 Triplet/Cue 再各 12，Meta Loss 为 0.411037，最大临时参数变化约 `4.42136e-5`。两轮任务不同，这些损失数值只用于确认流程，不用于判断性能趋势。
- 模型重载最大差值为 0，记忆张量与元信息精确恢复；RGBNT201、Market-1501、GZGC 各执行 2 张 query、8 张 gallery 的诊断检索。
- 本地短跑只见过极少身份，Memory Loss 因历史正原型不足为 0 属于正常跳过；CMSEM 的有效历史监督已在第 4 步真实图像检查及本步骤带有效原型的集成检查中验证。
- 恢复后的同一个 checkpoint 已单独通过 `--eval-only` 三个诊断任务；该入口不构造训练 episode 或记忆。当前只有 CPU 实测，尚未执行完整 60 轮训练、完整论文对照或 CUDA/DDP 运行。

自动检查命令：

```bash
python -B -m unittest discover -s tests
```

主要记录在 `logs/step5_smoke`、`logs/step5_resume`、`logs/step5_inference`。
