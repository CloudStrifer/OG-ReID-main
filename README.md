# OG-ReID

Object-Generalized Re-Identification: A Step Towards Universal Instance Perception

## 本实验的实施计划与数据入口

实施顺序见 [实验实施步骤](docs/实验实施步骤.md)，数据接入和当前协议见 [数据接入说明](docs/数据接入说明.md)。
仅使用九个训练来源并分别测试这九个来源时，使用 `configs/data/source9.json`，运行命令见 [九数据源 Ubuntu 运行说明](docs/九数据源Ubuntu运行说明.md)。WHU-MARS 已支持 train/query/gallery；该专用配置不读取外部测试集。
IDPEL、CMSEM、FMEG、逐数据集评测与六组主要消融已经接入统一训练入口。
Ubuntu 安装、路径迁移、单卡/双卡短跑、正式训练和恢复见 [Ubuntu 正式运行说明](docs/Ubuntu正式运行说明.md)。

```bash
python prepare_data.py --config configs/data/unified.json --output manifests/step1
# 可选：安装数据加载依赖并抽样解码
python -m pip install -r requirements-data.txt
python prepare_data.py --load --skip-file-check --smoke
```

数据、身份映射和逐数据集任务配置使用新的统一接口。

## 统一训练与评测

已接入本地 `pretrain_model/ViT-B-16.pt`。细节见 [CLIP 全局基线说明](docs/CLIP全局基线说明.md)。

```bash
python -m pip install -r requirements-baseline.txt
# 先检查环境和真实数据，不启动训练
python check_environment.py --device cpu --decode-samples
# 只生成六组消融计划，不启动训练
python run_experiments.py --plan --evaluate
# Ubuntu 单 GPU 完整模型；先按服务器说明完成短跑
python train_baseline.py --config configs/ablations/full_fmeg.json --data-root /path/to/reid/data --device cuda --output logs/full_fmeg
# 固定最终模型分别评测各个数据集
python evaluate.py --checkpoint logs/full_fmeg/checkpoint_last.pth --data-root /path/to/reid/data --device cuda
```

逐数据集协议和消融表见 [评测与消融说明](docs/评测与消融说明.md)，配置位于 `configs/ablations/`。
`train_baseline.py` 支持单进程及 torchrun 单机多进程同步训练，`run_experiments.py --nproc-per-node 2` 可安排双卡实验；测试始终使用单进程。
旧 `train_meta.py` 和 YAML 配置作为原项目入口保留；修正后的 `dist_train_meta.sh` 使用统一 JSON 配置。
短跑分数用于检查程序。完整 60 轮训练、CUDA/NCCL 和正式性能以 Ubuntu 服务器实际记录为准。
