# MSMT17 V2 外部测试接入

更新日期：2026-11-11。MSMT17 按既定实验安排仅用于外部测试，不参加参数学习、Memory 更新或 FMEG episode。

## 本地格式与读取方式

根目录：`data/MSMT17_V2`。

```text
MSMT17_V2/
  mask_train_v2/<身份目录>/*.jpg
  mask_test_v2/<身份目录>/*.jpg
  list_train.txt
  list_val.txt
  list_query.txt
  list_gallery.txt
```

读取器为 `datasets/unified/readers_msmt17.py`，已注册到统一接口。联合配置 `configs/data/unified.json` 中，`msmt17` 的角色保持 `external`，根目录为 `MSMT17_V2`。独立检查配置为 `configs/data/msmt17.json`。

| 官方清单 | 对应图像目录 | 清单行数 | 身份数 | 本项目实际使用 |
| --- | --- | ---: | ---: | --- |
| list_train.txt | mask_train_v2 | 30,248 | 1,041 | 不读取 |
| list_val.txt | mask_train_v2 | 2,373 | 1,041 | 不读取 |
| list_query.txt | mask_test_v2 | 11,659 | 3,060 | query：11,658 张 |
| list_gallery.txt | mask_test_v2 | 82,161 | 3,060 | gallery：82,160 张 |

每行格式为 `相对图像路径 身份标签`，例如：

```text
0000/0000_000_01_0303morning_0015_0.jpg 0
```

以清单标签作为身份，并核对身份目录和文件名前缀；不为 query/gallery 分别重新编号。相机取文件名第三个下划线字段，例如 `01`，保留原始 1—15 编号。模态为 RGB，类别为 `person`。采集时段和文件名后缀作为元信息保留，不推算时间戳。

保留官方清单顺序及其中的 `_ex.jpg` 条目，仅排除下面明确列出的已知坏图；不把其他 `_ex` 当成可删除增强图，也不通过递归扫描重建划分。本地两份测试清单路径无交集，标签均为 0—3059。train/val 的数字标签另从 0 开始，本接口完全不读取它们。

测试任务为 `msmt17/RGB_to_RGB`，沿用现有 `same_identity_same_camera` 规则：排除同身份、同相机图库项，保留同相机不同身份的干扰项。V2 目录与相机解析方式也与 [FastReID 的 MSMT17 实现](https://github.com/JDAI-CV/fast-reid/blob/master/fastreid/data/datasets/msmt17.py) 一致。

## 已知坏图跳过规则

核对时，已解压目录比四份官方清单少 3 张图像，且这三张在现有 `data/MSMT17_V2.zip` 中均无法通过 CRC 校验：

| 所属划分 | 相对于 MSMT17_V2 的路径 |
| --- | --- |
| train | `mask_train_v2/1029/1029_018_13_0114afternoon_0972_0.jpg` |
| query | `mask_test_v2/2590/2590_006_07_0114noon_0223_2.jpg` |
| gallery | `mask_test_v2/2592/2592_003_07_0114noon_0229_0_ex.jpg` |

用户已确认在代码层面跳过这三张图片。读取器保存三个完整路径的固定例外列表；训练集图片原本就不进入外部测试接口，实际从查询集和图库各排除一张。同身份下的其他图片全部保留。

排除规则按完整路径匹配，即使强制解压留下了同名坏文件，也不会将其送入解码器。其他路径缺图仍然报错。原始清单和图像不改写，只在生成的清单中排除已确认的坏图。

生成协议保存 `known_corrupt_images`（三个例外路径）、`excluded_images`（本次实际排除的两张测试图及原因）和 `official_list_counts`（原始清单行数）。当前协议名为 `msmt17_v2_rgb_excluding_known_corrupt`，结果标记为 `custom`，用于区分原始完整测试范围；相机过滤规则不变。

## 使用方式

项目根目录执行，Python >= 3.10。清单生成只需标准库；图像加载和评测使用 `requirements-baseline.txt` 的依赖。

独立生成并抽样解码 MSMT17 清单：

```bash
python prepare_data.py --config configs/data/msmt17.json --output manifests/msmt17 --smoke
```

应得到 0 条训练记录、11,658 条 query、82,160 条 gallery，两个测试划分仍各覆盖 3,060 个身份。清单已经按此规则生成在 `manifests/msmt17`。空训练标签映射是外部测试配置的正常结果。

使用已有训练模型评测新接入的外部数据，直接调用独立评测入口；模型身份映射来自 checkpoint：

```bash
python evaluate.py --checkpoint /path/to/checkpoint_last.pth --manifests manifests/msmt17 --data-root data --datasets msmt17 --device cuda
```

先运行小规模连接检查，可以追加 `--diagnostic`；这不会给出完整数据集性能。

在完整数据父目录上重新生成联合清单后，MSMT17 也会成为联合评测中的一项外部测试：

```bash
python prepare_data.py --config configs/data/unified.json --output manifests/step1
```

仅修改配置不会自动更新已经保存的清单。已有 checkpoint 可以直接通过 `evaluate.py` 使用新外部测试清单；继续旧实验训练时保留其原清单，避免触发完整清单指纹不一致检查。

## 验证记录

```bash
python -B -m unittest discover -s tests -p test_msmt17.py -v
```

当前 19 项 MSMT17 检查，连同原有 12 项 WHU-MARS 检查，共 31 项全部通过。覆盖清单解析、稀疏身份标签、相机编号、`_ex` 文件、路径和标签校验、其他缺图拒绝、清单保存恢复、外部数据训练隔离及实际加载/检索过滤。新增检查确认只跳过确切坏图、同身份其他图片保留、坏文件存在时仍跳过，以及排除记录随协议保存。

已用真实图片完成 60 个代表样本的 CLIP 224×224 预处理检查，覆盖 query/gallery、15 个相机及有无 `_ex` 后缀。独立 `evaluate.py` 入口使用随机轻量 checkpoint 完成 2 查询/8 图库的检索诊断，MSMT17 没有改变 WHU-MARS 的任何训练标签映射。

本次按坏图排除规则重新生成清单，使用默认严格路径检查，并检查全部 11,658 条查询均有同身份、不同相机的合法正样本；真实样本加载检查保存在 `manifests/msmt17/smoke.json`。

日志位于 `logs/msmt17_check`。其中 `diagnostic_manifests` 与 `diagnostic_evaluation` 保留上次完整官方行数下的历史接口诊断；`validation_after_exclusions.json` 和 `evaluation_after_exclusions` 记录本次排除坏图后的检查。随机轻量模型的诊断结果不作为论文成绩。
