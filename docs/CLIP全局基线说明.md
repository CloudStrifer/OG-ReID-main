# 第 2 步：CLIP 预训练与全局 ReID 基线

完成日期：2026-10-25。本步接入已提供的 CLIP 权重，使用第 1 步的统一数据入口，跑通全局身份学习、保存恢复和基础检索。当前没有加入 IDPEL、CMSEM 或 FMEG，也没有执行正式长训练。

## 一、模型现在如何工作

```text
单张 RGB/NIR/TIR 图像
  → CLIP ViT-B/16 视觉编码器
  → 投影前的全局 CLS 特征（768 维）
      ├─ 全局身份分类器 → ID Loss
      └─ L2 归一化 → Triplet Loss / 测试检索
```

训练和推理使用同一来源的全局特征，不需要测试对象类别标签。原始 CLIP 的 512 维投影层保留并加载，供原生输出核对；本基线的分类、Triplet 和检索使用其投影前特征，不使用文本分支或提示词。

编码器同时返回 Patch Tokens 与网格信息，后续第 3 步可以直接接入六个 Part Query。224×224 输入得到 14×14 网格；256×128 输入得到 16×8 网格。非原始尺寸只插值空间位置编码，CLS 的位置编码保留。

## 二、预训练权重核查

- 文件：`pretrain_model/ViT-B-16.pt`，350,837,078 字节。
- SHA256：`5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`。
- 已加载视觉参数键 **152 / 152**，参数元素 **86,192,640 / 86,192,640**，覆盖率 100%。缺失、额外视觉键或尺寸不符会报错。
- 与原始本地 CLIP TorchScript 视觉分支在相同 224 输入下比较，投影输出最大绝对差为 **1.43×10⁻⁶**，通过数值一致性检查。
- 256×128 矩形输入实际前向通过：全局 `[1,768]`、局部 `[1,128,768]`、投影输出 `[1,512]`。

结构和预处理依据 [CLIP 官方模型实现](https://github.com/openai/CLIP/blob/main/clip/model.py)及[加载实现](https://github.com/openai/CLIP/blob/main/clip/clip.py)。相关开源许可证保存在 `licenses/CLIP-LICENSE.txt`。

当前权重核对记录保存在 `logs/step2_verification/pretrained_verification.json`，可重新运行：

```bash
python verify_clip_pretrain.py --weights pretrain_model/ViT-B-16.pt
```

本机 torch 2.14.1+cpu 的 oneDNN 卷积出现兼容问题，因此 CPU 配置显式使用 `cpu_mkldnn=false`，采用原生 CPU 算子完成全部真实检查。设置记录在运行配置中；模型模块本身不修改全局后端，CUDA 路径不受该 CPU 选项影响。

## 三、输入和训练设置

配置入口：`configs/object/clip_global_baseline.json`。

- 默认输入 224×224，保留整个目标图像进行 bicubic resize；训练时随机水平翻转。没有默认中心裁掉目标边缘。
- 使用 CLIP 的均值 `(0.48145466, 0.4578275, 0.40821073)` 和标准差 `(0.26862954, 0.26130258, 0.27577711)`。
- 提供 `clip_center_crop` 参考模式，用于核对原始 CLIP 的预处理。它只支持方形目标尺寸；ReID 默认仍为整图 resize。
- 一个共享分类头覆盖 1,632 个当前训练身份；保持原有训练/测试角色，不另加开发验证集。
- 损失为 `ID Loss + Triplet Loss`。Triplet 在归一化全局特征上进行 batch-hard 挖掘，排除自身；缺少正样本或负样本的 anchor 不强行构造三元组。
- 正式默认设置为 60 轮、每批 64 张、每身份 4 张；AdamW，骨干学习率 1e-5，分类头学习率 3e-4，5 轮 warmup 后 cosine 调度。通过配置或命令行调整。
- 支持单进程单卡及 CPU，CUDA 可启用 AMP。多卡启动、完整消融和正式长训练按后续步骤处理。

## 四、如何运行

项目根目录执行。依赖见 `requirements-baseline.txt`；本地 `.venv` 已具备所需环境，PowerShell 可用 `.\.venv\Scripts\python.exe` 替代下面的 `python`。Ubuntu 上先按服务器 CUDA 环境准备 torch，再安装项目依赖。

### 本地短流程检查

```bash
python train_baseline.py --smoke --device cpu
```

默认只运行当前一个短轮次、2 次更新，每批 4 张；随后在 RGBNT201、Market-1501、GZGC 各选 2 个查询及最多 8 张图库图检查检索流程。子集保留合法正例及原图库相对顺序。

输出明确标记 `diagnostic_subset` 和 `limited_training`。这些数字用于检查程序，不是论文结果。计划总轮次仍保留配置中的 60，短运行不会改写正式学习率计划。

### 从真实 checkpoint 恢复本地短检查

```bash
python train_baseline.py --resume logs/step2_smoke/checkpoint_last.pth --device cpu
```

普通 resume 会继承原来短检查的步数限制，避免突然变成完整轮次。`--full-run` 可显式解除继承的短运行限制，但保留曾经短训练的来源标记；正式基线实验建议从原始 CLIP 权重新开输出目录。

### Ubuntu 上正式训练并测试

```bash
python train_baseline.py --config configs/object/clip_global_baseline.json --data-root /path/to/reid/data --device cuda --evaluate
```

必要时添加 `--manifests /path/to/manifests/step1`、`--pretrained /path/to/ViT-B-16.pt` 或 `--output /path/to/output`。所有训练来源联合训练一个模型；完成预定轮次后固定最终模型，分别测试当前可用的 16 个任务。

### 仅测试已训练模型

```bash
python train_baseline.py --eval-only --resume logs/clip_global_baseline/checkpoint_last.pth --data-root /path/to/reid/data --device cuda
```

可用 `--tasks rgbnt201/RGB_to_RGB market1501/RGB_to_RGB` 选择任务；不指定时评估全部可用任务。`--image-size 256 128` 可选择矩形输入。`--eval-max-queries` 和 `--eval-max-gallery` 必须同时设置，且会标记为诊断子集。

## 五、保存恢复和评测行为

每轮保存 `checkpoint_last.pth`，包含模型、优化器、学习率调度、AMP scaler、全局步数、配置、身份映射、随机数状态及 DataLoader 随机数状态。当前全模型 AdamW checkpoint 约 1.05 GB。

恢复时严格检查模型和身份映射、优化器类型及参数组顺序。恢复模型不需要再次读取原预训练文件；跨机器时覆盖数据、清单和输出路径即可。

训练记录写入 `train_log.jsonl`，另有 `run_config.json`、`pretrained_loading.json` 和 `training_report.json`。短检查会额外比较保存前后同一真实图像的特征；本机最大差为 0。

基础检索采用分块 cosine 排序，按清单规定过滤自身、相机、场景或同源图，输出 Rank-1/5/10、mAP、mINP。特征提取不更新参数或缓冲状态；不使用训练身份 Memory。

此处沿用第 1 步已明确的协议：ATRW 的官方时间近邻过滤仍待第 6 步补齐，iPanda/海龟/boat/GZGC 的自定义协议仍明确标记。基础指标入口已经可用，完整官方协议、汇总报表和消融实验继续留在第 6 步。

原有 ImageNet ViT 模型、配置和旧训练入口保留。本步验证的是新增 CLIP 基线，尚未提供 ImageNet 权重或运行两种预训练来源的性能对照。

## 六、本次实际完成的检查

- **87 项自动化测试通过**：包括原有数据检查，以及权重严格加载、矩形网格、梯度、CLIP 预处理、损失、检索过滤、状态恢复和命令行子集/续训规则。
- 使用完整真实 CLIP 权重，完成 2 次全骨干更新；从 checkpoint 恢复再更新 2 次，之后再恢复更新 1 次，总计 5 次更新。视觉 patch 卷积和分类头的参数均发生实际变化。
- 从新建模型加载 checkpoint 的仅测试流程通过；最新短检查中，保存前后同一真实图像特征最大差为 0。
- RGBNT201、Market-1501、GZGC 的诊断子集检索通过。测试来源没有进入参数学习。
- 尚未执行完整 60 轮训练、完整 16 任务性能评测、CUDA 或真实多卡训练；不会据此判断 CLIP 已提高论文性能。

真实检查产物在 `logs/step2_smoke`、`logs/step2_reload`、`logs/step2_resume` 和 `logs/step2_verification`。全局基线配置继续保留为对照；后续已完成的局部证据与结构化记忆模块分别见 `docs/IDPEL实现说明.md`、`docs/CMSEM实现说明.md`。
