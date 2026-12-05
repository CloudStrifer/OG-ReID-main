# WHU-MARS 训练与测试接入

更新日期：2026-11-11。已接入 WHU-MARS 的官方训练部分及单图检索测试，沿用现有模型、损失、采样和训练入口。

## 数据读取

读取器：`datasets/unified/readers_whu_mars.py`，已注册到统一数据接口，并在 `configs/data/unified.json` 启用为 `source`。

| 原始目录 | 统一模态 | 训练观测数 |
| --- | --- | ---: |
| `WHU-MARS/train/RGB` | RGB | 30,711 |
| `WHU-MARS/train/IR` | NIR | 30,711 |
| `WHU-MARS/train/Thermal` | TIR | 30,711 |

本地训练部分共 **500 个身份、92,133 条单张模态观测**。类别为 `person`，来源域为 `whu_mars`。三模态共享身份，例如 `whu_mars:person:0005`。

本地另有 500 个与训练互斥的测试身份：`query` 每模态 2,135 张，合计 6,405 条查询；`test` 每模态 31,203 张，合计 93,609 条图库观测。

文件名 `0005_c1_m2_f000163.jpg` 表示身份 `0005`、相机 1、NIR 模态和帧号 163。保留身份前导零；帧号仅保存为元信息，不转换成时间戳。三模态根据身份、相机和帧号配对，使用同一个 `group_id`，每张实际模态图保留独立 `source_image_id` 和 `sample_id`。不会把文件名中的模态数字当成不同身份。

读取器检查配对缺失、重复观测、模态目录与文件名冲突、非法文件名及相机编号。存在 `test` 目录时，还检查训练/测试身份互斥；当前本地检查了 500 个测试身份，与训练无交集。允许仅提供训练目录，此时协议会明确记录未执行测试身份检查。

默认使用 `train` 训练、`query` 查询、`test` 图库，与[作者读取器](https://github.com/msm8976/WHU-MARS/blob/main/CVPR26_UAD/datasets/whu_mars.py)的目录选择一致。`query` 的各模态独立选帧，不强制一一配对；每条查询必须在对应模态图库中找到同一观测。查询副本和图库原图共享 `sample_id`，各自保留实际文件路径。

`querymm` 是可通过 `options.query_directory="querymm"` 明确选择的另一套查询，不能与 `query` 相加。训练和图库检查三模态配对；选择 querymm 时也检查查询配对。测试记录不参与身份映射、Memory 或 FMEG 训练。

评测使用新增的 `same_camera` 规则：排除该数据集内所有与查询同相机的图库图片，包括不同身份、不同模态的图片，与[作者评测代码](https://github.com/msm8976/WHU-MARS/blob/main/CVPR26_UAD/utils/metrics.py)的排除范围一致。需要所有查询/图库记录均有真实相机编号。其他数据集原有的同身份同相机、同场景等规则保持原行为。

默认清单包含 RGB→RGB、NIR→NIR、TIR→TIR 和 `ALL_to_ALL` 四项任务；统一评测再自动添加六个有方向的跨模态任务，共十项。每个单模态组合 Q/G 为 2,135 / 31,203，`ALL_to_ALL` 为 6,405 / 93,609。ALL_to_ALL 仍是每张图像单独提取特征，只是查询和图库都包含三种模态，不是三图融合输入。

## 生成训练清单

所有命令从项目根目录执行，Python >= 3.10。生成清单仅需标准库；图像加载与训练依赖见 `requirements-baseline.txt`。

只检查当前 WHU-MARS，不依赖其他数据集：

```bash
python prepare_data.py --config configs/data/whu_mars.json --output manifests/whu_mars
python prepare_data.py --load --output manifests/whu_mars --smoke --batch-size 8 --num-instances 2
```

输出包含完整 `whu_mars/train.jsonl`、`query.jsonl`、`gallery.jsonl`、协议、训练标签映射和汇总。需要迁移数据时，可通过 `--data-root /path/to/data` 指定包含 `WHU-MARS` 的父目录。若明确只需要训练数据，仍可在独立配置使用 `options.splits=["train"]`；当前三个正式数据配置均已启用 train/query/gallery。

其他已接入来源的数据也准备齐全后，重新生成联合清单：

```bash
python prepare_data.py --config configs/data/source9.json --output manifests/source9
```

`source9.json` 只包含用户指定的九个训练来源，均训练并分别测试，不包含外部测试集。训练读取生成的清单，因此仅更新配置不会自动改变旧清单。WHU-MARS 本次新增测试记录不改变其训练观测和身份映射；已有模型可通过 `evaluate.py --manifests` 使用新清单。完整清单指纹会随测试记录改变，继续旧训练实验时不要直接替换其原清单。

## 使用现有训练入口

以下是仅 WHU-MARS 的 CPU 短跑示例。将预训练路径替换为实际 CLIP ViT-B/16 权重；正式服务器可用 `--device cuda`。

全局基线：

```bash
python train_baseline.py --config configs/ablations/global.json --manifests manifests/whu_mars --data-root data --pretrained /path/to/ViT-B-16.pt --device cpu --smoke --no-evaluate --output logs/whu_mars_global_smoke
```

三个模块的训练连接：

```bash
python train_baseline.py --config configs/ablations/full_fmeg.json --manifests manifests/whu_mars --data-root data --pretrained /path/to/ViT-B-16.pt --device cpu --smoke --no-evaluate --fmeg-factors modality --fmeg-warmup-epochs 0 --cue-warmup-epochs 0 --memory-warmup-epochs 0 --output logs/whu_mars_fmeg_smoke
```

独立 WHU-MARS 只有一个类别和一个来源，因此短跑只选择真实模态留出。联合其他训练来源后，沿用原有类别/模态/域三因子配置。这里的 `--no-evaluate` 用于关闭短跑默认评测，避免请求不在独立清单中的其他数据集任务。

正式九来源联合训练使用原有 `configs/ablations/full_fmeg.json`，并指定 `--manifests manifests/source9`；先按 Ubuntu 运行说明完成环境检查和 GPU 短跑。

九来源联合实验改用 `manifests/source9`，完整服务器命令见 `docs/九数据源Ubuntu运行说明.md`。固定模型单独测试 WHU-MARS：

```bash
python evaluate.py --checkpoint /path/to/checkpoint_last.pth --manifests manifests/whu_mars --data-root data --datasets whu_mars --device cuda
```

## 本次验证

专项测试：

```bash
python -B -m unittest discover -s tests -p test_whu_mars.py -v
```

覆盖身份/模态/拍摄组、数据隔离、异常输入拒绝、清单保存恢复，以及现有模态留出采样。安装 torch 和 Pillow 后，还会执行轻量骨干下的实际图像加载、IDPEL+CMSEM 优化和 FMEG 临时适应检查；这不是正式 CLIP 性能实验。

当前 20 项 WHU-MARS 检查、8 项相机过滤检查和 19 项 MSMT17 检查，共 47 项全部通过。覆盖训练/测试隔离、不配对查询、querymm 选择、查询副本 ID、完整清单恢复、相机缺失拒绝，以及优化后的指标计算与共享过滤规则一致性。

已从本地真实数据重新生成 `manifests/whu_mars`，默认严格检查全部路径，并通过联合训练批次和四项默认测试任务的真实加载。汇总见 `manifests/whu_mars/summary.json`，加载记录见同目录 `smoke.json`。新增测试前后的训练 JSONL 字节哈希一致，训练清单没有变化。

另外，使用真实 WHU-MARS 图像和随机初始化的 8 维轻量骨干，沿用现有 IDPEL、CMSEM、FMEG 模块完成 2 次普通优化和 1 次模态留出优化，确认参数变化、历史记忆监督及临时适应生效；按完整清单注册了 500 个身份、1,500 个真实身份—模态组合。三种模态也通过了 CLIP 的 224×224 预处理。记录见 `logs/whu_mars_check/training_integration.json`。

验证环境为临时安装的 PyTorch 2.6.0+cpu。当前目录未提供 CLIP 预训练权重，因此没有执行完整 CLIP 模型训练；上述轻量检查不产生正式性能结论。

新增训练/评测连接检查记录在 `logs/whu_mars_eval_check`。真实 WHU-MARS 十项任务均通过完整查询正样本核查；63 张代表图覆盖 train/query/gallery、三模态和七个相机，并通过 224×224 预处理。独立评测入口的十项诊断均输出有效结果，没有待补充任务。

另用真实 WHU-MARS 加八来源临时接口样例完成九来源集成检查：三类因子各更新一次，同一个轻量模型输出九来源共 42 项诊断结果，评测未改变模型或 Memory。该检查不表示本机已运行另外八个真实数据集的完整训练和评测。
