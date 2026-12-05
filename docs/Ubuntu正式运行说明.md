# 第 7 步：本地检查与 Ubuntu 正式运行

更新日期：2026-10-26。

2026-11-11 补充：当前只使用九个训练来源并分别测试这九个来源的命令，见 `docs/九数据源Ubuntu运行说明.md`；其中 WHU-MARS 已支持测试。下文保留原阶段的完整项目运行说明。

现在代码的运行顺序是：先检查环境和数据，再做几步短跑，确认模型能更新、保存和恢复，最后才开始正式 60 轮训练。训练结束后固定最终 checkpoint，分别测试训练来源的测试部分和外部数据。这个顺序不需要额外划分开发验证集。

这次先核对了网络中断前留下的文件。环境检查、运行信息记录、分布式采样和梯度同步已经存在，因此保留原实现；只补上主入口的保存/恢复和输出收尾、批量实验的多卡与路径参数，以及启动脚本和说明。

## 1. 目前本地已经检查到什么程度

- 已有环境报告在 `logs/step7_preflight/environment.json` 和 `environment_world2.json`，两个报告都通过。核对了 196,238 条记录，其中 94,009 条允许用于训练；按数据集、划分和模态实际解码了 46 张代表图像。4 个待补充数据集保留原状态。
- 已有真实 CLIP 权重加载、三个模块的损失与梯度、记忆更新、元更新、模型恢复和小规模检索记录，保留在第 2—6 步的日志中。这次不重复这些已经完成的实验。
- 补齐后的训练入口用两个 CPU/Gloo 进程做了端到端检查：训练、按轮次中断、恢复、模型/优化器/调度器/Memory/各进程随机状态一致，以及从多进程 checkpoint 单进程评测。
- 最终执行 `python -B -m unittest discover -s tests`，共 394 项，385 项通过，9 项因没有 Bash 跳过；没有失败项。
- 当前机器只有 CPU。Ubuntu 的 CUDA/NCCL、实际显存占用和训练速度还需要按下面的服务器短跑命令实测。本地通过不能代替 GPU 实测。

## 2. Ubuntu 环境与文件准备

使用 Python 3.10 或以上版本。建议为本实验建立单独环境：

```bash
cd /path/to/OG-ReID-main
python3 -m venv .venv
source .venv/bin/activate
export PYTHONHASHSEED=1234
python -m pip install --upgrade pip
```

先用 `nvidia-smi` 查看服务器 GPU 和驱动，再根据 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)选择适合该机器的 CUDA 安装命令。不要直接复制本机 Windows CPU 环境里的 torch 安装包。安装好对应 torch 后，补齐统一训练入口的依赖：

```bash
python -m pip install -r requirements-baseline.txt
```

该入口使用 torch、NumPy 和 Pillow，不需要为了它安装旧入口使用的整套依赖。`requirements.txt` 仍保留给原项目代码。首次成功启动后保存服务器实际版本：

```bash
mkdir -p logs/server_environment
python -m pip freeze > logs/server_environment/pip-freeze.txt
nvidia-smi > logs/server_environment/nvidia-smi.txt
```

迁移时携带代码和配置、`pretrain_model/ViT-B-16.pt`、`manifests/step1/`，以及已经接入的真实数据。Windows 的 `.venv` 不迁移；此前产生的大体积训练 checkpoint 只在需要继续对应训练时复制。若要接着服务器上的正式实验训练，保留该实验完整输出目录和相应 checkpoint。

数据父目录用 `--data-root` 指定，例如 `/srv/reid/data`。下面各数据集子目录名及内部内容保持与 `configs/data/unified.json` 一致，例如 `RGBNT201/`、`MSVR310/`、`VeRi/`、`atrw/`、`SeaTurtleID2022/` 等。Linux 区分文件名大小写，先由环境检查确认所有清单路径可读取。

清单的样本路径是相对数据集目录保存的。传入新的 `--data-root` 后会定位到服务器上的目录，不要求继续使用原来 Windows 的绝对路径；暂时没有数据的入口也不需要补假文件。

## 3. 先检查环境和数据

单卡计划检查：

```bash
python check_environment.py --config configs/ablations/full_fmeg.json --data-root /srv/reid/data --device cuda --world-size 1 --decode-samples --hash-weights --output logs/server_preflight/single.json
```

双卡计划检查：

```bash
CUDA_VISIBLE_DEVICES=0,1 python check_environment.py --config configs/ablations/full_fmeg.json --data-root /srv/reid/data --device cuda --world-size 2 --output logs/server_preflight/two_gpu.json
```

只有 `READY` 且没有 `fatal_errors` 才继续。`PENDING` 表示已经约定的未接入数据，不等同于已接入训练数据缺失。当前八个已接入训练来源少了任何一个，检查都会报告错误；不允许悄悄用更少的数据完成一组正式实验。

这一步只检查环境、路径、清单、代表图像与采样安排，不启动模型训练，也不做 GPU 显存压力测试。真实预训练格式仍由训练时的严格权重加载器检查。

若数据目录或清单位置另有安排，所有主入口都可以传 `--manifests /path/to/manifests`；训练和检查入口还支持 `--pretrained /path/to/ViT-B-16.pt`。测试直接读取训练 checkpoint，不再需要原始预训练文件。

## 4. 单卡和双卡的批量怎样理解

配置里的 `train.batch_size` 是总批量，不是每张卡的批量。

| 运行方式 | 正式总批量 | 每进程批量 | FMEG 每侧的本地观测/身份 |
| --- | --- | --- | --- |
| 单卡 | 32 | 32 | 16 条 / 4 个身份 |
| 双卡 | 32 | 16 | 8 条 / 2 个身份 |

每身份仍为 4 图。当前完整 FMEG 的正式配置支持单卡或双卡；四卡时每侧身份不足，会在启动前拒绝，不会自动扩大批量改变实验条件。

多卡使用 `torchrun` 启动，每个进程独占一张 GPU。各卡构造同一全局批次的不同部分，保留完整身份图像组和同一留出条件。局部适应完成后平均外循环梯度，各进程再执行相同的参数更新；成功更新后同步 CMSEM。

Triplet、batch 内 Cue 和临时适应在各卡的本地观测中计算，所以单卡与双卡的目标不完全相同。正式六组消融应固定 GPU 数、总批量、种子和环境，避免把不同卡数的差异归因于模块。多进程当前统一使用 FP32；配置为 AMP 时会明确拒绝。原理涉及 [functional_call](https://docs.pytorch.org/docs/stable/generated/torch.func.functional_call.html)和[分布式通信](https://docs.pytorch.org/docs/stable/distributed.html)，具体组合以本项目的同步与恢复测试为依据。

## 5. 到服务器先短跑

先在一张卡上检查全局基线和完整模型，分别用新的输出目录：

```bash
CUDA_VISIBLE_DEVICES=0 python run_experiments.py --run --smoke --max-steps 2 --evaluate --device cuda --experiments global full_fmeg --data-root /srv/reid/data --output-root logs/server_smoke_single
```

若准备双卡正式训练，再检查双卡运行：

```bash
CUDA_VISIBLE_DEVICES=0,1 python run_experiments.py --run --smoke --max-steps 3 --evaluate --nproc-per-node 2 --device cuda --experiments global full_fmeg --data-root /srv/reid/data --output-root logs/server_smoke_two_gpu
```

短跑入口显式使用每进程 8 条观测、每身份 2 图、0 workers，并关闭三个模块的预热。完整模型短跑的 3 步可以覆盖类别、模态和域的留出安排。检查训练损失有限、参数实际变化、Memory 更新、模型重载差值，以及检索文件正常生成。

第一次完成后，用同样的参数追加 `--resume` 再运行一次，确认服务器上的保存/恢复路径也工作；短跑每次只再执行一轮。不要修改进程数，也不要把短跑目录当成正式实验目录。正式训练始终从原始预训练权重开始建立新实验。

如果出现显存不足，先保留报错与当前运行信息，再统一决定各组要采用的批量或图像尺寸。不要只降低完整模型的批量后，继续把它与原配置当作同一套受控消融。当前已固定的正式配置仍是 32 / K=4 / 224×224 / FP32。

## 6. 正式训练与最终测试

先生成计划，不启动训练：

```bash
CUDA_VISIBLE_DEVICES=0,1 python run_experiments.py --plan --evaluate --device cuda --nproc-per-node 2 --data-root /srv/reid/data --output-root logs/formal_two_gpu
```

检查计划无误后，把 `--plan` 改成 `--run`，依次运行六组主要消融：

```bash
CUDA_VISIBLE_DEVICES=0,1 python run_experiments.py --run --evaluate --device cuda --nproc-per-node 2 --data-root /srv/reid/data --output-root logs/formal_two_gpu
```

若采用单卡，去掉 `--nproc-per-node 2`，并使用另一套输出根目录，例如 `logs/formal_single`。ImageNet 两组仍因缺少真实权重而保留待补充；不会使用随机参数冒充预训练。

每组默认训练 60 轮，使用 `checkpoint_last.pth` 中完成第 60 轮的最终模型。所有数据集使用同一个文件，评测固定使用单进程；不逐数据集挑最好轮次。正式命令不要带 `--smoke` 或 `--max-steps`。

单独启动一个模型也可以使用：

```bash
CUDA_VISIBLE_DEVICES=0 python train_baseline.py --config configs/ablations/full_fmeg.json --data-root /srv/reid/data --device cuda --output logs/single_full_fmeg
```

已修正的 shell 入口保留四个位置参数，后面透传训练选项：

```bash
bash dist_train_meta.sh 0,1 2 29500 configs/ablations/full_fmeg.json --data-root /srv/reid/data --output logs/two_gpu_full_fmeg
```

该入口现在运行统一的 `train_baseline.py` 和 JSON 配置。原来的 `train_meta.py` 与 YAML 配置仍作为历史代码保留。若同时运行其他任务，给 shell 入口选择不同端口；批量实验入口使用 `--standalone` 自动选择单机 rendezvous。

训练完成后，随时可以单独重新评测或汇总：

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py --checkpoint logs/formal_two_gpu/full_fmeg/checkpoint_last.pth --data-root /srv/reid/data --device cuda
python collect_results.py --reports "logs/formal_two_gpu/*/evaluation/evaluation.json" --output logs/formal_two_gpu/comparison
```

iPanda 登记图库、海龟身份重叠、ATRW 待核官方时间规则等标记继续保留。自定义协议的分数按自定义协议解释，详情见 `docs/评测与消融说明.md`。

## 7. 中断后怎样继续

例如双卡正式完整模型已经保存了若干轮，继续同一个实验：

```bash
CUDA_VISIBLE_DEVICES=0,1 python run_experiments.py --run --resume --evaluate --device cuda --nproc-per-node 2 --experiments full_fmeg --data-root /srv/reid/data --output-root logs/formal_two_gpu
```

只选需要继续的实验；没有 checkpoint 的其他实验不会被假装恢复。主入口逐轮原子保存模型、优化器、调度器、Memory、训练映射和各进程随机状态，恢复从最后完成的 epoch 之后开始。若在一轮中途退出，这一轮会重做，而不是恢复到具体某个 batch。

续训保持原进程数、方法开关、总批量、采样和输入设置。路径可以迁移，实际样本顺序、身份和协议的指纹必须一致；数据变化需要新实验。多卡训练的模型可用单进程评测，但继续训练时不能把双卡 checkpoint 改成单卡运行。

首次运行创建输出目录；已有非空目录需要明确恢复，避免覆盖正式结果。运行信息保存在 `run_config.json`、`run_metadata_epoch_XXXX.json`、`train_log.jsonl`、`training_report.json` 等文件，checkpoint 也携带核心来源指纹。种子和环境信息有记录，但不承诺跨 GPU 型号、驱动或 torch 版本逐位相同。

如果某个 worker 失败，统一通过 torchrun 停止该组并检查首个错误；不要只手动保留其他 worker 继续跑。部分通信失败只能由服务器运行才能暴露，故正式长训练前应完成上面的 GPU 短跑和恢复检查。

## 8. 当前完成范围

本地功能检查和 Ubuntu 运行入口已准备好，完整训练与评测的命令可以直接按服务器路径使用。服务器 CUDA/NCCL 短跑、实际显存与完整 60 轮实验尚未在本机执行，其结果应由服务器日志确认。待申请数据、ATRW 官方时间规则和 ImageNet 权重继续保留原有待补充状态。

当前 Windows 环境没有 Bash，因此 shell 入口的 9 项动态检查明确跳过。Ubuntu 上运行 `python -B -m unittest discover -s tests -p test_ubuntu_launcher.py`，可用伪 Python 检查脚本参数、目录和环境传递；这个测试不会启动模型训练。
