# 九数据源联合训练与来源内测试

更新：2026-11-11。专用配置为 `configs/data/source9.json`，只包含 RGBNT201、WHU-MARS、RGBNT100、MSVR310、iPanda50、ATRW、VeRi、boat、SeaTurtleID2022。Market-1501、MSMT17、GZGC、Wildlife71、CUTE 均不在此清单中，不需要为这轮实验准备它们。

当前已支持九来源联合训练，固定同一个最终模型后分别测试全部九个来源。WHU-MARS 已补齐 query/gallery 和同相机排除规则；需要用更新后的配置重新生成清单，旧训练专用清单不会自动出现测试任务。

## 服务器目录与环境

在已安装适合服务器驱动的 CUDA 版 PyTorch 的 Python >= 3.10 环境执行。Windows 的虚拟环境不复制到 Ubuntu。

```bash
cd /path/to/OG-ReID-main
python -m pip install -r requirements-baseline.txt

export OGREID_DATA="$PWD/data"
export OGREID_WEIGHTS="$PWD/pretrain_model/ViT-B-16.pt"
export OGREID_MANIFESTS="$PWD/manifests/source9"
```

数据在其他磁盘时，调整 `OGREID_DATA`。确认真实 CLIP ViT-B/16 权重位于 `OGREID_WEIGHTS`，不要用随机初始化文件替代。

数据父目录下的实际子目录名需要与配置一致，Linux 区分大小写：

```text
RGBNT201/
WHU-MARS/
RGBNT100/
MSVR310/
iPanda50/
atrw/
VeRi/
boat/
SeaTurtleID2022/
```

例如论文中的 iPanda-50、VeRI-776、Boat，在本配置中分别读取 `iPanda50`、`VeRi`、`boat`。

iPanda 原数据若有中文描述或解压编码差异，可先复制已有显式映射到 `data/数据集核查/iPanda50文件名对应.json`，也可在服务器上用下面的标准库脚本生成对应表。它只接受同身份、同时间戳、同末尾序号和扩展名的唯一候选，不改名、不跳过图片；候选不唯一时停止。

```bash
python repair_ipanda_filenames.py --root "$OGREID_DATA/iPanda50"
```

生成后，现有读取器会自动使用对应表；再继续生成九来源清单。详细说明见 `docs/iPanda50文件名修复说明.md`。

## 生成九来源清单

```bash
python prepare_data.py \
  --config configs/data/source9.json \
  --data-root "$OGREID_DATA" \
  --output "$OGREID_MANIFESTS" \
  --smoke
```

生成成功后检查 `summary.json`：九个来源都应有训练记录，`pending` 应为空。若原八来源的数据版本和划分不变，加入 WHU-MARS 后预计为 186,142 条训练观测、2,132 个身份。当前工作目录只提供了 WHU-MARS 和 MSMT17，因此本次未在本机重新实测另外八个训练来源；以服务器实际汇总和预检查结果为准。

默认清单包含九个来源的 17 项同模态任务，以及 WHU-MARS 的混合模态 `ALL_to_ALL`，共 18 项。完整评测自动添加跨模态组合，共 42 项任务，覆盖全部九个来源；同一数据集的不同模态组合分行报告。

## 单卡预检查与短跑

```bash
CUDA_VISIBLE_DEVICES=0 python check_environment.py \
  --config configs/ablations/full_fmeg.json \
  --data-config configs/data/source9.json \
  --manifests "$OGREID_MANIFESTS" \
  --data-root "$OGREID_DATA" \
  --pretrained "$OGREID_WEIGHTS" \
  --device cuda --world-size 1 --decode-samples \
  --output logs/source9_preflight.json
```

确认输出 `READY` 且没有 `fatal_errors`，再执行短跑：

```bash
CUDA_VISIBLE_DEVICES=0 python train_baseline.py \
  --config configs/ablations/full_fmeg.json \
  --manifests "$OGREID_MANIFESTS" \
  --data-root "$OGREID_DATA" \
  --pretrained "$OGREID_WEIGHTS" \
  --device cuda --smoke --no-evaluate \
  --fmeg-warmup-epochs 0 --cue-warmup-epochs 0 --memory-warmup-epochs 0 \
  --output logs/source9_smoke
```

短跑默认执行三个 episode，检查真实类别/模态/域留出、优化和保存。`--no-evaluate` 关闭旧短跑默认选择的外部测试任务。检查日志及 `training_report.json` 中损失有限、参数发生变化、没有失败更新。此阶段用于验证服务器 CUDA 和实际显存，不作为正式训练。

随后用这个短跑模型检查九个来源的测试连接：

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --checkpoint logs/source9_smoke/checkpoint_last.pth \
  --manifests "$OGREID_MANIFESTS" \
  --data-root "$OGREID_DATA" \
  --device cuda --diagnostic \
  --output logs/source9_smoke/evaluation
```

该命令对全部 42 项任务使用小规模查询/图库，确认九个来源均能产生结果；诊断分数不作为论文成绩。

## 正式训练完整模型

```bash
CUDA_VISIBLE_DEVICES=0 python train_baseline.py \
  --config configs/ablations/full_fmeg.json \
  --manifests "$OGREID_MANIFESTS" \
  --data-root "$OGREID_DATA" \
  --pretrained "$OGREID_WEIGHTS" \
  --device cuda --evaluate \
  --output logs/source9_full
```

正式配置为 CLIP + IDPEL + CMSEM + FMEG，60 轮、总 batch 32、每身份 4 图、224×224、FP32。使用新的输出目录，不从短跑 checkpoint 恢复。`--evaluate` 会在训练完成后自动使用最终 checkpoint 分别测试九个来源；下面的独立评测命令可用于重新测试。

若需要双卡，先把预检查改为 `--world-size 2`，可见设备改为 `CUDA_VISIBLE_DEVICES=0,1`；短跑和正式训练的启动前缀均改为：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 train_baseline.py
```

后续参数保持相应短跑/正式命令一致，并分别使用新的双卡输出目录。当前默认总批量可用于单卡或双卡；各组实验固定卡数。双卡的本地 Triplet/Cue 与临时适应和单卡目标不完全一致。

## 固定最终模型，分别测试可用来源

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --checkpoint logs/source9_full/checkpoint_last.pth \
  --manifests "$OGREID_MANIFESTS" \
  --data-root "$OGREID_DATA" \
  --device cuda \
  --output logs/source9_full/evaluation
```

同一个最终模型会分别测试 RGBNT201、WHU-MARS、RGBNT100、MSVR310、iPanda50、ATRW、VeRi、boat 和 SeaTurtleID2022。输出为 `evaluation.json`、`results.csv`、`results.md`。不需要逐数据集重新训练，也不为不同数据集另选轮次。

WHU-MARS 输出三项同模态、六项跨模态及一项混合模态图库检索结果；使用 query/test，不将 querymm 额外加入查询。iPanda 的训练登记图库、海龟的身份重叠，以及 ATRW 等自定义协议的标记继续保留，解释结果时沿用原有实验设置。

## 正式训练中断后恢复

单卡示例：

```bash
CUDA_VISIBLE_DEVICES=0 python train_baseline.py \
  --resume logs/source9_full/checkpoint_last.pth \
  --manifests "$OGREID_MANIFESTS" \
  --data-root "$OGREID_DATA" \
  --device cuda --evaluate \
  --output logs/source9_full
```

双卡实验用原双卡启动方式、原输出路径恢复。保留原卡数、清单和训练参数，从最后完成的 epoch 之后继续。

## 当前验证范围

47 项本地检查通过；真实 WHU-MARS 的十项任务均完成正样本核查及小规模检索，训练清单字节哈希保持不变。九来源共享训练/评测连接也已用真实 WHU-MARS 和另外八来源的临时接口样例检查，通过三因子更新和 42 项结果输出。尚未在本机运行九个真实来源的完整 CUDA 训练；服务器按上面的完整数据预检查和短跑验收。
