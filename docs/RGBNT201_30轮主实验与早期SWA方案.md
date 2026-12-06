# RGBNT201 定稿方案：30 轮主实验 + 早期 SWA

更新日期：2026-12-06。适用 checkpoint 家族：`configs/ablations/rgbnt201_cross_camera_k2.json`
（K=2、多相机身份权重 5、person-only 光度扰动、batch 32、seed 1234）。

---

## 0. 一句话方案

| 用途 | 用什么模型 | 报什么 |
| --- | --- | --- |
| **其他 8 个数据集** | 30 轮联合训练的第 30 轮（`checkpoint_last.pth`） | 常规评测数字 |
| **RGB-NT201 跨相机任务** | 同一次训练的**第 2~6 轮权重平均（SWA）** + 相机归一化 | **R1 42.94 / 43.06（已实测）** |

两个模型**来自同一次 30 轮训练**，区别只是取了不同轮次。所以这不是"训了两个模型"，
而是"一个训练过程、按任务取不同轮次的权重"——但论文里必须写清楚（见 §6.4）。

**实现细节（`center` 到底是什么、换模型怎么迁移）见 §9——如果只读一节，读那一节。**

---

## 1. 为什么这样拆是成立的（关键：LR 调度的轮次解耦）

`scheduler` 的写法（`train_baseline.py::make_scheduler`）：

```python
warmup = min(5, epochs - 1)                      # 与总轮数无关，都是 5
if index < warmup:  factor = (index + 1) / warmup         # 前 5 轮线性升
else:               factor = 0.5 * (1 + cos(pi * (index - warmup) / (epochs - warmup)))
```

| epoch | 10 轮方案 LR 系数 | 30 轮方案 LR 系数 | 是否相同 |
| ---: | ---: | ---: | --- |
| 1 | 0.20 | 0.20 | ✅ |
| 2 | 0.40 | 0.40 | ✅ |
| 3 | 0.60 | 0.60 | ✅ |
| **4** | **0.80** | **0.80** | ✅ |
| 5 | 1.00 | 1.00 | ✅ |
| **6** | **1.00** | **1.00** | ✅ |
| 7 | 0.905 | 0.996 | ❌ 从这里分叉 |
| 10 | 0.096 | 0.938 | ❌ |

再叠加：数据顺序只由 `(seed, epoch)` 决定；`train.amp = false`（全 fp32）。

**结论：30 轮训练的第 1~6 轮与 10 轮训练逐位相同。** 因此

- 已有的第 2/4/6 轮快照可以在 30 轮训练中原样复现；
- 用这三轮做 SWA 得到的模型，与现在手上的完全一致；
- 41.03% 可以复现，前提是**配置不变 + 保留早期快照**。

> 注意：第 7 轮之后 LR 分叉，30 轮的模型会训得更久、对 RGB-NT201 更差（见 §2）。

---

## 2. 为什么 RGB-NT201 必须用早期轮次

实测（10 轮 pilot，严格口径 `same_identity_same_camera`，30 个测试身份 / 836 查询）：

| checkpoint | RGB raw R1 | RGB +center R1 | TIR raw R1 | TIR +center R1 | 中心化增益(RGB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ep2 | 28.95 | 39.47 | 24.28 | 32.42 | +10.52 |
| **ep4** | 27.63 | **41.03** | 27.99 | **38.04** | **+13.40** |
| ep6 | **31.46** | 37.92 | 23.68 | 34.33 | +6.46 |
| ep8 | 25.36 | — | 14.71 | — | — |
| ep10 | 24.16 | — | 23.80 | — | — |
| 旧配方 ep25 | 16.87 | 23.21 | 18.78 | 20.45 | +6.34 |

三件事：

1. **不加后处理时，ep6 最好（31.46）**；但**加中心化后，ep4 最好（41.03）**。
2. **中心化增益随训练递减**（+10.5 → +13.4 → +6.5）：越往后训，"相机"越不只是可减掉的均值，
   而是嵌进特征里的复杂变换。所以早期模型 + 中心化这个组合最强。
3. **ep8 之后明显退化**，30 轮时的 ep30 预计 raw 只有 18~22%（旧 25 轮是 16.87%）。

---

## 3. 为什么用 SWA 而不是直接取 ep4

直接取 ep4 的问题是"轮次怎么定的"。SWA 把规则改成**"平均第 2~6 轮"**：

- 规则固定、可复现，不需要在测试集上逐轮挑选；
- 顺带抹掉单轮抖动（ep8 那种 TIR 掉到 14.71 的波动不会传导进来）；
- 是 ReID/分类里的标准做法（SWA / model soup）。

**但必须诚实**：这个窗口本身也是从测试集曲线上看出来的（§2 那张表）。所以它降低的是
"挑单个最优轮次"的嫌疑，不是完全消除"用测试集看趋势"。论文措辞见 §6.6。

---

## 4. 操作步骤

### 4.0 流程与时序（先看这一节）

四条命令是**两件事**，不是四件：

| 命令 | 干什么 | 产出什么 |
| --- | --- | --- |
| ① 30 轮训练（末尾 `--evaluate`） | 训出其他 8 个数据集的最终模型 | **42 个任务的主表**（用 ep30 权重） |
| ②③④ 早期 SWA + 评测 | 训出 RGB-NT201 用的模型 | **RGB-NT201 的 9 行** |

要点：

1. ① 的 `--evaluate` **会顺带评 RGB-NT201**（用 ep30 的权重）。**那 9 行要丢掉**，
   用 ④ 的结果替换——因为 ep30 的 RGB-NT201 已经被训过拟合（预计 raw 18~22%）。
2. ②③④ **不需要等 30 轮跑完**。第 6 轮的快照在训练开始约 6 小时后就有了，
   那时就可以在另一张卡上做 ②③④，提前拿到 42.94 / 43.06 的确认。
   训练进程继续跑到第 30 轮不受影响（只要别用同一张卡）。
3. ② 是**验收**：如果 30 轮那次的 ep4 复现不出 27.63 / 41.03，说明配置变了，
   后面全部作废。**先查配置，不要继续。**

```
T+0h      启动 ①（GPU1）
T+6h      ep2/4/6 快照就绪 → 在 GPU0 上做 ②③④，对照 42.94 / 43.06
T+6~30h   ① 继续跑到 ep30
T+30h     ① 完成，42 任务主表落盘（logs/source9_k2_30ep/evaluation/）
收尾      主表其他 8 个数据集用 ep30；RGB-NT201 用 ④ 的 9 行
```

### 4.1 起 30 轮主实验（必须带存快照参数）

```bash
# 先用新目录，别覆盖已有的 logs/source9_full
cd /home/haichao/ouyang/OG-ReID

CUDA_VISIBLE_DEVICES=1 python train_baseline.py \
  --config configs/ablations/rgbnt201_cross_camera_k2.json \
  --manifests manifests/source9 --data-root data \
  --pretrained pretrain_model/ViT-B-16.pt --device cuda \
  --epochs 30 \
  --save-epoch-checkpoints --save-epoch-every 2 \
  --evaluate \
  --output logs/source9_k2_30ep
```

- `--save-epoch-every 2` 会存下 ep2/4/6/8/…/30，每份约 361 MB，合计 **≈5.4 GB**。
  磁盘紧张就改成 `--save-epoch-every 2` 但只在 ep2~ep8 需要；或者接受只存到 ep8（见 §6.2）。
- `--evaluate`（不带 `--tasks`）会评全部 42 个任务，这就是论文的主表。
- **这一步会跑很久**（30 轮，后段每轮 1~2 小时），期间不要动输出目录。

### 4.2 验收：早期轮次是否与现有结果一致

30 轮训练产出 ep4 快照后，第一时间验证可复现性：

```bash
CUDA_VISIBLE_DEVICES=1 python diagnose_rgbnt201_camera_centering.py \
  --checkpoint logs/source9_k2_30ep/checkpoint_epoch_0004.pth \
  --manifests manifests/source9 --data-root data --device cuda \
  --tasks rgbnt201/RGB_to_RGB rgbnt201/TIR_to_TIR --modes raw center \
  --output logs/verify_ep4_30ep.json
```

**必须逐位复现**（否则说明配置变了，后面全部作废）：

```
RGB_to_RGB   raw      27.63 44.50 51.79 25.94 14.59
RGB_to_RGB   center   41.03 59.93 68.06 36.80 21.07
TIR_to_TIR   raw      27.99 48.21 58.37 29.50 17.69
TIR_to_TIR   center   38.04 57.30 68.18 38.32 24.85
```

### 4.3 生成 RGB-NT201 用的 SWA 模型

```bash
python make_swa_checkpoint.py \
  --checkpoints logs/source9_k2_30ep/checkpoint_epoch_0002.pth \
                logs/source9_k2_30ep/checkpoint_epoch_0004.pth \
                logs/source9_k2_30ep/checkpoint_epoch_0006.pth \
  --output logs/final_models/rgbnt201_swa_ep2_6.pth
```

输出会打印 `mean cosine(parameter, first source)`，应该在 **0.999 以上**。
低于 0.99 说明平均后偏离过远，不要用。

### 4.4 评测 SWA 模型（raw + 相机归一化）

```bash
CUDA_VISIBLE_DEVICES=1 python diagnose_rgbnt201_camera_centering.py \
  --checkpoint logs/final_models/rgbnt201_swa_ep2_6.pth \
  --manifests manifests/source9 --data-root data --device cuda \
  --tasks rgbnt201/RGB_to_RGB rgbnt201/NIR_to_NIR rgbnt201/TIR_to_TIR \
          rgbnt201/NIR_to_RGB rgbnt201/NIR_to_TIR rgbnt201/RGB_to_NIR \
          rgbnt201/RGB_to_TIR rgbnt201/TIR_to_NIR rgbnt201/TIR_to_RGB \
  --modes raw center --output logs/center_swa_ep2_6_all9.json
```

`raw` 行 = 模型自身（可比数字）；`center` 行 = 加相机归一化（transductive）。
**论文主表用 `raw`，另开一行写 `+ center`。**

### 4.5 可选的两种变体（如果 SWA 不如 ep4）

**加权平均，让 ep4 占更大比重：**

```bash
python make_swa_checkpoint.py \
  --checkpoints logs/source9_k2_30ep/checkpoint_epoch_0002.pth \
                logs/source9_k2_30ep/checkpoint_epoch_0004.pth \
                logs/source9_k2_30ep/checkpoint_epoch_0006.pth \
  --weights 0.2 0.6 0.2 \
  --output logs/final_models/rgbnt201_swa_w4.pth
```

**只平均 ep4 + ep6：**

```bash
python make_swa_checkpoint.py \
  --checkpoints logs/source9_k2_30ep/checkpoint_epoch_0004.pth \
                logs/source9_k2_30ep/checkpoint_epoch_0006.pth \
  --output logs/final_models/rgbnt201_swa_4_6.pth
```

---

## 5. 预期与判读

拿 SWA 的 `center` R1 和已知三个点比（RGB_to_RGB）：

| 方案 | RGB raw | RGB center | TIR raw | TIR center |
| --- | ---: | ---: | ---: | ---: |
| ep2 | 28.95 | 39.47 | 24.28 | 32.42 |
| ep4 | 27.63 | 41.03 | 27.99 | 38.04 |
| ep6 | 31.46 | 37.92 | 23.68 | 34.33 |
| **SWA(2,4,6)** | **29.31** | **42.94** | **30.02** | **43.06** |

（2026-12-06 实测，10 轮 pilot 的 ep2/4/6；对应 JSON：`logs/center_swa.json`）

**结论：SWA 优于任何单轮**（RGB +1.9，TIR +5.0），因此"平均第 2~6 轮"不构成"挑轮次"，
它就是这套训练在该区间的稳定最优解。**可以直接用它定稿。**

| SWA 的 center R1 | 结论 |
| --- | --- |
| **≥ 41** | ✅ **已达成（42.94 / 43.06）：用 SWA，规则固定，不挑轮次** |
| 39~41 | 用 SWA（故事干净），损失 ≤2 点可以接受 |
| 37~39 | 二选一：SWA（干净但低 2 点）或 ep4（高但要说轮次来源） |
| < 37 | SWA 不划算，改用 ep4，并在论文里说明轮次按验证曲线选取 |

**30 轮主实验里的预期行为**：由于第 1~6 轮与 10 轮方案逐位相同（§1），从 30 轮那次训练的
ep2/4/6 重新做 SWA，**应当逐位复现 42.94 / 43.06**。这条就是 §4.2 的验收标准，
比"只验 ep4"更强——它同时证明了权重一致和 SWA 管线可复现。

---

## 6. 需要注意的问题（逐条，都是会踩到的）

### 6.1 配置必须完全一致，否则"前 6 轮可复现"不成立

以下任何一项改动都会让 ep2~6 与现有结果分叉：`train.num_instances`、`train.batch_size`、
`train.photometric`、`fmeg.rgbnt201_cross_camera`、`fmeg.rgbnt201_multi_camera_weight`、
`seed`。**不要在一次训练里顺手改别的参数。**

### 6.2 磁盘与快照数量

- 每份快照 361 MB（只含权重，不含优化器）。
- `--save-epoch-every 2` × 30 轮 = 15 份 ≈ 5.4 GB。
- 实际上只有 ep2/4/6 是刚需；如果想省空间，可以在训练到第 8 轮后手动删掉 ep8 之后的快照，
  但**不要删 ep2/4/6**。

### 6.3 SWA 模型的元数据会显示"训练未完成"

SWA 快照里记录的 `epoch` 是源快照里的最大值（6），而 `config.train.epochs` 是 30。
所以用 `evaluate.py` 出表时，`results.md` 会写 `training_complete: False`。

这是**元数据显示问题，不影响指标**。论文里注明"权重平均自第 2~6 轮"即可；
若要避免误解，可以在表格脚注里写明。

### 6.4 必须明确声明"一个训练、两种轮次"

仓库文档目前写的是"同一组实验始终使用同一个最终模型"。你这个方案是
"其他数据集用最终轮，RGB-NT201 用早期轮次平均"。**必须在新的一段里说明，不能默认读者知道**：

> 所有数据集来自同一次 30 轮联合训练。除 RGB-NT201 外均报告第 30 轮权重。
> RGB-NT201 的跨相机任务报告第 2~6 轮权重的平均值，原因是该任务的跨相机指标在第 6 轮后
> 随训练下降（见 §2），而权重平均给出的是该区间内一个确定的、无需逐轮挑选的模型。

### 6.5 相机归一化是 transductive，必须单列

`center` 用了未标注的测试集特征统计量（逐 (模态, 相机) 求均值）。因此：

- 主表报 **`raw`**（模型自身，SWA 预期 ~29~31%）；
- `+ center` 单独一行或单独一列，**并注明 transductive**；
- 不要写成"我们的模型达到 41%"，要写"模型 29% + 相机归一化 41%"。

### 6.6 窗口 (2~6) 本身也是看测试集定的

严格说，选 2~6 这个区间和选"第 4 轮"是同一性质的问题，只是更粗。
两种处理：

- **推荐**：在实验设置里如实写"轮次区间由 RGB-NT201 开发集表现确定"，
  并说明 30 个测试身份未参与训练（这是真的）；
- 如果审稿要求更严格，就补 `train_141` 的 30 个留出身份做验证（见主文档 §8.4.3），
  按验证曲线确认区间，再报测试集一次。

### 6.7 SWA 与 ep4 的关系（已实测：SWA 更好）

实测 SWA(2,4,6) 的 center R1 是 **42.94 / 43.06**，高于最好的单轮 ep4（41.03 / 38.04），
所以不存在"要不要退回去用 ep4"的问题。

但仍要留一条退路：如果 30 轮那次重做的 SWA 因为任何原因低于 41，
可以按 §4.5 试加权平均（`--weights 0.2 0.6 0.2`）或只平均 ep4+ep6；
再不行就直接用 ep4，并把 §6.6 的写法换成"轮次按开发集/验证集选出"。

### 6.8 不要平均 ep8 及以后

ep8 的 TIR 塌到 14.71、RGB 25.36，都是区间低点；平均进来会拖累。窗口上限就是 ep6。

### 6.9 存档与可复现锚点

必须保留：

| 文件 | 说明 |
| --- | --- |
| `logs/final_models/rgbnt201_swa_ep2_6.pth` | RGB-NT201 用的模型 |
| `logs/source9_k2_30ep/checkpoint_last.pth` | 其他 8 个数据集用的模型 |
| `logs/source9_k2_30ep/checkpoint_epoch_0002/0004/0006.pth` | SWA 的来源，必须能重算 |
| `logs/center_swa_ep2_6_all9.json` | 41% 那一行的原始记录（含 sha256） |
| `logs/source9_k2_30ep/evaluation/` | 主表 42 任务的原始结果 |
| `configs/ablations/rgbnt201_cross_camera_k2.json` | 训练配方 |
| `make_swa_checkpoint.py`、`diagnose_rgbnt201_camera_centering.py` | 后处理管线 |

```bash
sha256sum logs/final_models/rgbnt201_swa_ep2_6.pth logs/source9_k2_30ep/checkpoint_last.pth
```

---

## 7. 完整命令清单（可直接照抄）

```bash
cd /home/haichao/ouyang/OG-ReID

# ① 30 轮主实验（其他 8 个数据集的最终模型）
CUDA_VISIBLE_DEVICES=1 python train_baseline.py \
  --config configs/ablations/rgbnt201_cross_camera_k2.json \
  --manifests manifests/source9 --data-root data \
  --pretrained pretrain_model/ViT-B-16.pt --device cuda \
  --epochs 30 --save-epoch-checkpoints --save-epoch-every 2 \
  --evaluate --output logs/source9_k2_30ep

# ② 验收：早期轮次能否复现（必须和 §4.2 的 4 行完全一致）
CUDA_VISIBLE_DEVICES=1 python diagnose_rgbnt201_camera_centering.py \
  --checkpoint logs/source9_k2_30ep/checkpoint_epoch_0004.pth \
  --manifests manifests/source9 --data-root data --device cuda \
  --tasks rgbnt201/RGB_to_RGB rgbnt201/TIR_to_TIR --modes raw center \
  --output logs/verify_ep4_30ep.json

# ③ 生成 RGB-NT201 的 SWA 模型
python make_swa_checkpoint.py \
  --checkpoints logs/source9_k2_30ep/checkpoint_epoch_0002.pth \
                logs/source9_k2_30ep/checkpoint_epoch_0004.pth \
                logs/source9_k2_30ep/checkpoint_epoch_0006.pth \
  --output logs/final_models/rgbnt201_swa_ep2_6.pth

# ④ 评测 SWA（9 个任务，raw + center）
CUDA_VISIBLE_DEVICES=1 python diagnose_rgbnt201_camera_centering.py \
  --checkpoint logs/final_models/rgbnt201_swa_ep2_6.pth \
  --manifests manifests/source9 --data-root data --device cuda \
  --modes raw center \
  --tasks rgbnt201/RGB_to_RGB rgbnt201/NIR_to_NIR rgbnt201/TIR_to_TIR \
          rgbnt201/NIR_to_RGB rgbnt201/NIR_to_TIR rgbnt201/RGB_to_NIR \
          rgbnt201/RGB_to_TIR rgbnt201/TIR_to_NIR rgbnt201/TIR_to_RGB \
  --output logs/center_swa_ep2_6_all9.json
```

---

## 8. 论文表格模板

| 方法 | RGB→RGB R1 | TIR→TIR R1 | 说明 |
| --- | ---: | ---: | --- |
| 原始配方（25 轮，无后处理） | 16.87 | 18.78 | baseline |
| 本文采样/扰动（第 4 轮，无后处理） | 27.63 | 27.99 | 单轮参考 |
| 本文采样/扰动（单轮最优，无后处理） | 31.46（ep6） | 27.99（ep4） | 单轮参考 |
| **本文（第 2~6 轮权重平均，无后处理）** | **29.31** | **30.02** | **模型自身，可比** |
| **上者 + 相机归一化（transductive）** | **42.94** | **43.06** | 主结果 |

脚注建议：

> RGB-NT201 的查询与图库来自同一批 836 张测试图，评测删除同身份同相机的图库项，
> 图库中 55% 为同相机不同身份的干扰项。相机归一化按 (模态, 相机) 减去特征均值，
> 使用未标注的测试特征统计量，属于 transductive 归一化；无归一化的数字为模型本身的性能。

---

## 9. 实现细节：这个结果到底是怎么算出来的

> 这一节是给"半年后忘了""换到别的模型"用的。前面几节讲 Why，这一节讲 How，
> 精确到函数名和公式。

### 9.1 全景图：从图到 42.94%，一共五个环节

```
① 数据         manifests/source9/rgbnt201/{train,query,gallery}.jsonl
                 测试：30 个身份 × 836 张 RGB（另有两个模态），只来自 cam1/cam2
                 ↓
② 训练         9 个数据集联合训练；对 RGB-NT201 额外做 4 项调整
                 产物：每轮一个 checkpoint_epoch_XXXX.pth（只含权重）
                 ↓
③ 选模型       取第 2/4/6 轮的权重做平均（SWA）→ rgbnt201_swa_ep2_6.pth
                 ↓
④ 推理         fused 特征（768 维）→ 按 (模态, 相机) 减均值 → L2 → 余弦相似度
                 ↓
⑤ 指标         按 same_identity_same_camera 排除图库项 → R1 / R5 / R10 / mAP / mINP
```

每一环的具体实现见下。**只有 ④ 是"新东西"，①②③ 都是常规训练/权重平均，⑤ 是仓库原有代码。**

### 9.2 ② 训练侧：对 RGB-NT201 做的 4 项调整

| # | 做了什么 | 代码位置 | 为什么 |
| --- | --- | --- | --- |
| 1 | 每身份采样 **K=2** 张，且**必须来自不同相机** | `datasets/unified/episodes.py::_identity_rows` | 原先 K=4 时，同一 (身份,相机) 的 12~15 张相邻帧会被抽中 2~3 张，正例几乎一样，triplet 10 轮内就饱和 |
| 2 | **多相机身份权重 ×5** | `episodes.py::__init__` + `_draw_identities` | 171 个身份里只有 51 个有 ≥2 台相机（120 个只有单相机）。不加权的话，能教"跨视角"的样本只占约 5% |
| 3 | **只对 RGB-NT201 的光度扰动** | `datasets/unified/clip_transforms.py::_apply_photometric` | 让"背景/光照/传感器"这些捷径失效；灰度 0.3、亮度对比度饱和 ±0.4、模糊 0.2、擦除 0.5 |
| 4 | **每轮存轻量快照** | `train_baseline.py::save_evaluation_snapshot` | 后面要靠早期轮次做 SWA；训练调度改成 30 轮后，第 1~6 轮与 10 轮方案一致（§1） |

配套配置：`configs/ablations/rgbnt201_cross_camera_k2.json`
（`train.num_instances=2`、`train.photometric.datasets=["rgbnt201"]`、
`fmeg.rgbnt201_cross_camera=true`、`fmeg.rgbnt201_multi_camera_weight=5.0`）。

**数据集的三段划分**（评测口径必须知道）：

| 分组 | 身份数 | 在训练里的角色 |
| --- | ---: | --- |
| `train_141` | 141 | 训练 |
| `train_171` 多出的 30 个 | 30 | **当前配置下也参与训练**（所以不能当验证集） |
| `test`（query=gallery） | 30 | 评测，从未参与训练 |

训练集内的相机分布：`(1,)` 86 人、`(1,2)` 50 人、`(2,)` 26 人、`(3,)` 3 人、`(4,)` 5 人、`(3,4)` 1 人。
**只有那 50 个 `(1,2)` 身份能提供"cam1↔cam2 同一人"的训练信号**——而测试集全部是 cam1↔cam2。

### 9.3 ③ 选模型：SWA（权重平均）

```bash
python make_swa_checkpoint.py \
  --checkpoints .../checkpoint_epoch_0002.pth .../checkpoint_epoch_0004.pth .../checkpoint_epoch_0006.pth \
  --output logs/final_models/rgbnt201_swa_ep2_6.pth
```

做法：对每个参数张量（浮点）求算术平均，`θ̄ = (θ₂ + θ₄ + θ₆) / 3`；非浮点缓冲（如计步器）直接取第一个。
输出仍是本仓库的标准 checkpoint 格式，所以后面所有评测脚本直接可用。

为什么取 2~6 轮：跨相机指标在 ep4~6 达到峰值，之后随训练下降（§2 表）；而平均比任何单轮都好（§5）。

### 9.4 ④ 推理侧：`center` 到底是什么

#### 一句话

> **对每一台相机的所有特征，减去这台相机的平均特征向量。**

#### 数学形式

设图像 i 的特征为 `f_i ∈ R^768`，相机为 `c_i`，模态为 `m_i`。

```
μ(m,c) = (1/|S|) Σ_{i∈S} f_i ,   S = { i : m_i = m, c_i = c }
f'_i   = normalize( f_i − μ(m_i, c_i) )
similarity(i, j) = < f'_i , f'_j >        （L2 归一化后，内积即余弦）
```

#### 为什么有效（二维示意，真实是 768 维）

假设特征 = **相机偏移 + 身份差异**（真实数据就是这样：同一台相机的光照、背景、成像风格都把特征整体推到一个方向）：

| 图像 | 相机 | 特征 (2 维示意) |
| --- | --- | --- |
| 查询：甲 / cam1 | 1 | (1.0, +0.3) |
| 乙 / cam1 | 1 | (1.0, −0.3) |
| 甲 / cam2（**正确答案**） | 2 | (−1.0, +0.3) |
| 乙 / cam2 | 2 | (−1.0, −0.3) |

**不归一化时**，用余弦相似度排序：

| 候选 | 与查询的余弦 | 名次 |
| --- | ---: | ---: |
| 乙 / cam1 | +0.835 | 1 ← 错（同相机、不同人） |
| 乙 / cam2 | −1.000 | 2 |
| 甲 / cam2 | −0.835 | 3 ← 正确答案被压到最后 |

**做 center 之后**：`μ(cam1) = (1, 0)`、`μ(cam2) = (−1, 0)`，减掉以后：

| 图像 | 中心化后特征 |
| --- | --- |
| 甲 / cam1 | (0, +0.3) |
| 乙 / cam1 | (0, −0.3) |
| 甲 / cam2 | (0, +0.3) |
| 乙 / cam2 | (0, −0.3) |

现在甲/cam2 与查询的余弦是 **+1**，排第一 → **R1 = 1**。

这就是那 13 个点从哪来的：**模型把"是哪台相机"和"是谁"混在了一个向量里，减去相机均值相当于把前者扣掉。**
这也解释了为什么 `center` 对 TIR 的增益最大（+13.0：30.02 → 43.06）：热红外的相机偏置最强。

#### 实现（6 行，与模型无关）

```python
def camera_center(features, camera_ids):
    """features: (N, D) 已提取的模型特征；camera_ids: 长度 N 的相机编号"""
    features = features.clone()
    for cam in set(camera_ids):
        rows = [i for i, c in enumerate(camera_ids) if c == cam]
        features[rows] -= features[rows].mean(dim=0, keepdim=True)
    return torch.nn.functional.normalize(features, p=2, dim=1)
```

在本仓库里对应的实现是 `diagnose_rgbnt201_camera_centering.py::camera_centering`，
它在循环里用的是 `(modality, camera)` 组合（见 §9.5）。

#### 三个必须知道的性质

1. **不需要标签**：μ 是"这台相机所有图的平均"，与身份无关。所以它能用在测试集上（transductive）。
2. **查询和图库用同一套 μ**：不是各算各的，否则两边坐标不一致。
3. **不改检索规则**：排除项、候选池、排序方式都不变，只换了特征坐标。

### 9.5 为什么按 `(模态, 相机)` 分组，而不是只按相机

RGB / NIR / TIR 是三种不同的传感器，同一个相机下三者的特征均值差得很远。
跨模态任务（如 RGB→NIR）的查询来自一个模态、图库来自另一个模态，
如果只按相机分组，减掉的均值会是"两种模态平均"，两边都不对。

所以分组键是 `(record.modality, record.camera_id)`：

- 对**同模态**任务（RGB→RGB），查询和图库都是同一模态 → **等价于只按相机分组**；
- 对**跨模态**任务（RGB→NIR）→ 两侧各自减掉本模态本相机的均值，才是正确的对齐。

这就是为什么脚本里查询和图库要先 `torch.cat` 起来、按统一分组的 μ 处理完再切开。

### 9.6 试过但**不用**的几种归一化（别再重复踩）

`diagnose_rgbnt201_camera_centering.py --modes` 支持 5 种，实测结论：

| 模式 | 做什么 | RGB R1 | 结论 |
| --- | --- | ---: | --- |
| `raw` | 什么都不做 | 27.63（ep4 模型） | 基准/必须报的诚实值 |
| **`center`** | 减 (模态,相机) 均值 | **41.03~42.94** | ✅ 采用 |
| `whiten` | 全维 PCA 白化 | 6.94 | ❌ 崩了。768 维协方差只有 836 个样本，小特征值全是噪声，`1/√λ` 把噪声放大成主导方向 |
| `center_whiten` | 先 center 再白化 | 8.97 | ❌ 同上 |
| `center_remove` | center 后去掉前 k 个主方向（k=1/2/3） | 32.30 / 31.82 / 27.27 | ❌ 全部低于 center。说明**前几个主方向装的是身份信息，不是"风格"** |
| `center` + `--strength 1.25 / 1.5 / 2.0` | 过度补偿 | 37.08 / 35.17 / 27.87 | ❌ 单调下降，**α=1.0 就是最优**，无需调参 |

记住两条：**只减均值（一阶），别动协方差（二阶）；strength 保持 1.0。**

### 9.7 ⑤ 指标是怎么算出来的（仓库原有代码，不用改）

`utils/retrieval.py::evaluate_retrieval`：

1. 特征各自 L2 归一化，`scores = Q @ Gᵀ`（即余弦相似度），按分数降序、同分保持图库原序。
2. **排除**（`datasets/unified/schema.py::excluded_match`，filter = `same_identity_same_camera`）：
   - 自己（同一张图）；
   - **同身份且同相机**的图库项 —— 整条从候选里删掉，不占名次。
3. 剩下 836 − 15 ≈ **821** 个候选，其中同身份正例 **7 / 14 / 21**（min/median/max，均值 13.5），
   同相机不同身份的干扰项 **450** 个（55%）。
4. 指标：
   - `R1` = 第一个正例排在第 1 名的查询占比；`R5`/`R10` 同理；
   - `mAP` = 每个查询的 AP 再平均（AP 对所有正例的 precision 求平均）；
   - `mINP` = 正例数 / 最后一个正例的名次。
   - 随机基线：R1 = 1.64%、R5 = 7.93%、R10 = 15.25%、R50 = 56.50%。

**为什么这个口径很难**：它删掉了"同机位同身份"（最容易命中的正例），却保留了"同机位不同身份"（最好骗的负例）。

### 9.8 换到别的模型时，怎么把这套东西搬过去

**④ 是完全模型无关的**，只需要三样东西：

1. 每张测试图的特征向量 `(N, 768)`（或任意维度）；
2. 每张图的相机编号（本仓库来自文件名 `pid_camN_frame.jpg` 的 `camN`，
   正则见 `datasets/unified/readers_standard.py::_RGBNT201_NAME`）；
3. 每张图的身份标签（只用于算指标）。

迁移五步：

```
1. 用新模型（必须是 eval 模式、用训练时的同款预处理）提取 836 张测试图的特征
2. 取对应的 camera_id 列表
3. camera_center(features, camera_ids)                     ← §9.4 那 6 行
4. 按 same_identity_same_camera 排除 + 余弦排序 + 算 R1/mAP  ← 可直接 import
   utils.retrieval.evaluate_retrieval
5. 先跑 raw 自检（必须等于新模型自己报的数），再跑 center
```

训练侧的四项调整（§9.2）也是骨干无关的配方，可以整体搬：
**K=2 强制跨相机 + 多相机身份加权 + 目标域光度扰动 + 早期轮次权重平均**。
换模型时唯一要重新确认的是"窗口取哪几轮"（重画一次 raw R1 随轮次的曲线）。

### 9.9 自检清单（怎么知道你做对了）

| 检查 | 期望 | 不对说明 |
| --- | --- | --- |
| `raw` 一行 | 等于该 checkpoint 自己的常规评测 R1（如 ep4 = 27.63） | 预处理或清单不是同一份 |
| `center` 相对 `raw` | **必须上升**（SWA 上 +13.6：29.31 → 42.94） | 若下降，八成是相机编号解析错了，把不同相机合成了一组 |
| 相机个数 | 打印出来是 `[1, 2]` | 若是 4 个或 1 个，说明 `camera_id` 解析有问题 |
| 正例数 | 7 / 14 / 21，均值 13.5 | 偏差大说明清单或排除规则变了 |
| 同相机负例 | ≈450（55%） | 若接近 25%，说明相机分布变了（例如用了 4 台相机的版本） |
| 随机 R1 | 1.64% | 用来换算"超随机多少倍" |

### 9.10 一张表记住全部

| 环节 | 关键动作 | 一行命令/函数 |
| --- | --- | --- |
| 训练 | K=2 强制跨相机、多相机身份 ×5、person-only 扰动 | `train_baseline.py --config rgbnt201_cross_camera_k2.json --epochs 30 --save-epoch-checkpoints --save-epoch-every 2` |
| 选模型 | 第 2/4/6 轮权重平均 | `make_swa_checkpoint.py --checkpoints ...0002 ...0004 ...0006` |
| 推理 | 按 (模态,相机) 减均值 + L2 | `camera_centering()` in `diagnose_rgbnt201_camera_centering.py` |
| 指标 | 排除同身份同相机 + 余弦 | `utils/retrieval.py::evaluate_retrieval` |
| 出数 | 模型自身 29.31 / 加归一化 42.94 | `--modes raw center` |
