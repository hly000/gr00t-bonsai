<div align="center">

# gr00t-bonsai

### 用一张 24 GB 显卡微调 NVIDIA GR00T N1.7

NVIDIA 建议用 40 GB 以上的显卡微调 GR00T N1.7：默认配置峰值显存 **37 GB**。<br>
本仓库在 RTX 4090 上用 **18 GB** 跑同一套配置，batch 同样是 32。

<p>
  <a href="https://github.com/hly000/gr00t-bonsai/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-tested%20on%202.8%20%2F%202.9-EE4C2C.svg" alt="PyTorch：在 2.8 和 2.9 上测试">
  <a href="https://github.com/hly000/gr00t-bonsai/actions/workflows/tests.yml"><img src="https://github.com/hly000/gr00t-bonsai/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
</p>

[English](https://github.com/hly000/gr00t-bonsai/blob/main/README.md) · **简体中文** · [结果台账](https://github.com/hly000/gr00t-bonsai/blob/main/docs/RESULTS.md) · [基准说明](https://github.com/hly000/gr00t-bonsai/blob/main/docs/BENCHMARKS.md) · [局限](https://github.com/hly000/gr00t-bonsai/blob/main/docs/LIMITATIONS_ZH.md) · [FAQ](https://github.com/hly000/gr00t-bonsai/blob/main/docs/FAQ.md)

<img src="https://raw.githubusercontent.com/hly000/gr00t-bonsai/main/docs/assets/fig1_hero_summary.png" width="860" alt="峰值显存（官方 37.0 和 39.2 GiB，本仓库 18.2 和 20.6 GiB）与 3,000 步后的 LIBERO-10 成功率（一组噪声 72.3 对 72.0，两组噪声 83.0 对 83.7），官方在 A100 上、本仓库在 RTX 4090 上">

</div>

| | 官方 Isaac-GR00T | 本仓库 |
|---|---|---|
| 峰值显存，batch 32 | A100 上 37.0 GB，24 GB 卡爆显存 | RTX 4090 上 **18.2 GB** |
| LIBERO-10，3,000 步，3 个种子 | 72.3 % | 72.0 % |
| 同上，加本仓库的每帧两组噪声（`K=2`） | fp32 AdamW、32 × 2 一次前向：83 %（1 个种子，39.2 GB） | 16 × 2 累积两次：83.7 %（3 个种子，20.6 GB） |
| 权重 + 梯度 + 优化器状态 | 16 字节/参数 | 7.07 字节/参数（`FlashAdamW-24` 是 7.14） |
| 抢占后续训，读到的 batch | 0/50 与不中断时一致 | 50/50 一致 |

**这里的结论是省显存，不是涨精度。** 在这些实验里，24 GB 方案和官方得分相同，并不更高。每个分数是 100 个回合（每任务 10 个，约 ±9 个点），官方在 A100 上评测、本仓库在 RTX 4090 上评测，三个种子排除不了 10 个点以内的差距。“官方”指官方的训练器加 fp32 AdamW，通过本仓库的启动脚本、在同一份数据集上运行。显存按 `nvidia-smi` 的读数，单位是 GiB。每个数字都来自 [`results/`](https://github.com/hly000/gr00t-bonsai/tree/main/results) 下的文件，见[结果台账](https://github.com/hly000/gr00t-bonsai/blob/main/docs/RESULTS.md)和[局限说明](https://github.com/hly000/gr00t-bonsai/blob/main/docs/LIMITATIONS_ZH.md)。

## 哪些是新的，哪些不是

- **把 N1.7 放进 24 GB 不是新鲜事。** [gr00t-on-4090](https://github.com/VShirokun/gr00t-on-4090) 用分页的 8-bit Adam、bf16 加载和梯度检查点做到了约 21 GiB，并在它自己的 SO-101 任务上做了评测。我们的探针里，fp32 权重上的 `bitsandbytes.AdamW8bit` 也放得下：每步 16 帧时 20.1 GB，16 × 2 时 22.5 GB。每步 32 帧我们没有测，大概率也放得下。相比这条路线，本仓库多的是显存余量和更快的优化器单步，并没有证据表明精度更高。
- **优化器建立在 [FlashOptim](https://arxiv.org/abs/2602.23349) 之上。** FlashOptim 已经用 8 位动量把 AdamW 从每参数 16 字节降到 7 字节。这里的 int8 权重补偿就是它的权重拆分方案，`FlashAdamW-24` 同样能完成这个任务（18.3 GB、481 ms/步，本仓库是 18.2 GB、469 ms）。不同之处在两个动量的编码。唯一的闭环对比是 batch 16 下各一次：`FlashAdamW` 38/100，`LowMemAdamW` 46/100，差距在噪声之内。
- **`K=2` 是已有技巧**（[MAR](https://github.com/LTH14/mar) 的 `diffusion_batch_mul`、[Mini Diffuser](https://arxiv.org/abs/2505.09430)）。涨点不是省显存带来的：fp32 加 `K=2` 的那一次实验也是 83。
- **本仓库补上的：** 用三个种子实测过的 24 GB 方案、固定种子且每回合独立进程的 LIBERO 评测器、给 GR00T 用的 Lance 数据层、能恢复数据顺序的续训。另有可选的逐 block DiT 激活检查点（官方声明了 `gradient_checkpointing` 标志，但前向从不读它）；它只用在一个显存探针里，已发布的实验都没有开。

## 快速开始

```bash
pip install gr00t-bonsai                      # 只装 torch 和 numpy

# 或从仓库安装：
git clone https://github.com/hly000/gr00t-bonsai && cd gr00t-bonsai
pip install -e .                              # 只装 torch 和 numpy
python examples/standalone_lowmem_adamw.py    # 在玩具模型上跑优化器，CPU/GPU 均可，一分钟内结束
```

## 在 24 GB 显卡上微调 GR00T

需要一张 24 GB 的 NVIDIA 显卡、`git-lfs`、`ffmpeg`、[uv](https://docs.astral.sh/uv/)，以及一个已同意受限模型 `nvidia/Cosmos-Reason2-2B` 条款的 Hugging Face 登录（[完整环境要求](https://github.com/hly000/gr00t-bonsai/blob/main/docs/LIMITATIONS_ZH.md#环境要求)）。训练的部分和官方默认一致：projector 和 DiT Action Head（1.62B 参数），VLM 冻结。

```bash
# 1. 按官方的方式安装 Isaac-GR00T（在提交 708617f 上验证过）
git clone https://github.com/NVIDIA/Isaac-GR00T && cd Isaac-GR00T && git lfs pull
uv sync --python 3.12

# 2. 把本仓库装进同一个环境
git clone https://github.com/hly000/gr00t-bonsai ../gr00t-bonsai
uv pip install -e ../gr00t-bonsai
.venv/bin/gr00t-bonsai-data-setup     # 会识别出 Isaac-GR00T，不改动它自带的包

# 3. 数据集：官方使用的 LeRobot v2.1 格式的 LIBERO-10
.venv/bin/hf download --repo-type dataset IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot \
  --local-dir examples/LIBERO/libero_10_no_noops_1.0.0_lerobot
cp examples/LIBERO/modality.json examples/LIBERO/libero_10_no_noops_1.0.0_lerobot/meta/

# 4. 训练
export GR00T_ROOT=$PWD
cd ../gr00t-bonsai
MODE=lowmem24_b32 BACKEND=native EVAL=0 EMA_DECAY=0 MAX_STEPS=3000 TRAIN_SEED=42 OUT_ROOT=$PWD/runs \
  DATASET=$GR00T_ROOT/examples/LIBERO/libero_10_no_noops_1.0.0_lerobot bash scripts/run_online_turbo.sh
```

| `MODE` | 帧数 × 噪声采样数 | 峰值显存（RTX 4090） | 3,000 步耗时 | LIBERO-10，3 个种子 |
|---|---|---:|---:|---:|
| `lowmem24_b32` | 32 × 1 | 18.2 GB | 28 分钟 | 72.0 % |
| `lowmem24_mn2_ga2` | 16 × 2，累积两次 | 20.6 GB | 32 分钟 | 83.7 % |

脚本依次检查内核、跑 5 步冒烟测试、训练；导出的 checkpoint 可被官方 `run_gr00t_server.py` 加载。以上步骤在一台租来的 RTX 4090 上原样跑过 20 步（峰值 18.2 GB）。

- `BACKEND=native` 用官方的加载器读 LeRobot v2.1 目录。已发布的实验用的是 `BACKEND=lance` 加转换后的数据集，训练方式相同（见[数据一节](#从-s3-或-gcs-流式读取续训时数据顺序不变)）。
- `EVAL=0` 跳过 LIBERO 评测，评测需要官方的仿真环境（`gr00t/eval/sim/LIBERO/setup_libero.sh`）。装好后去掉 `EVAL=0`、加上 `N_EPISODES=10`，就是 100 回合的评测。
- 启动脚本是在运行时给官方代码打补丁，所以 Isaac-GR00T 更新后可能需要修。

有一次 20,000 步的训练得到 90/100。NVIDIA 发布的 LIBERO 权重在同一台评测机上是 85，在 A100 上是 91 和 93。所以这应读作同一水平，不是胜出：只有一个种子，也没有 20,000 步的官方对照。

## 优化器可单独使用

`LowMemAdamW` 适用于任何权重为 `bfloat16` 的 PyTorch 模型，不依赖 GR00T 和 Lance。

```python
import torch
from gr00t_bonsai import LowMemAdamW

for p in model.parameters():
    if p.ndim >= 2:
        p.data = p.data.to(torch.bfloat16)          # 这段示例里一维参数保持 fp32

optimizer = LowMemAdamW(model.parameters(), lr=1e-4, weight_decay=1e-5, comp_dtype="int8")

with torch.autocast("cuda", dtype=torch.bfloat16):
    loss = model(batch)
loss.backward()
_, scale = optimizer.clip_scale(max_norm=1.0)       # 全局范数裁剪，不改写梯度
optimizer.step(grad_scale=scale)
optimizer.zero_grad(set_to_none=True)
```

24 GB 模式用的是 `comp_dtype="int8"`；默认值 `"bf16"` 每参数多占 1 字节。在 1.62B 参数的 Action Head 上（RTX 4090），它和 `FlashAdamW-24` 持平：22.35 ms/步、7.07 字节/参数，对方是 23.18 ms、7.14。fp32 权重上的 `bitsandbytes.AdamW8bit` 是 47.90 ms、10.05 字节/参数。[完整表格](https://github.com/hly000/gr00t-bonsai/blob/main/docs/RESULTS.md#optimizer-microbenchmark-537-action-head-tensors-162b-parameters) · [带 EMA 的可运行示例](https://github.com/hly000/gr00t-bonsai/blob/main/examples/standalone_lowmem_adamw.py)

## 从 S3 或 GCS 流式读取，续训时数据顺序不变

直接从对象存储训练，不用先下载。Spot 实例被抢占后续训，读到的 batch 和不中断时相同（一次 80 步的测试里 50/50 个 batch 指纹一致；官方会给加载器重新播种）。这保证的是数据顺序，不是权重逐比特一致。

```bash
pip install gr00t-bonsai
gr00t-bonsai-data-setup        # 安装并校验数据层，约 90 秒
```

需要第二条命令，是因为有两个依赖不在 PyPI 上，只运行 `pip install "gr00t-bonsai[cloud]"` 解析不出来：`lancedb>=0.42.0b26` 是预发布版，只发布在 LanceDB 自己的软件源；`lerobot-lancedb` 需要的是 GitHub 上比 PyPI 版本更新的提交。`gr00t-bonsai-data-setup --dry-run` 会打印它要执行的 pip 命令。

转换工具要在这样一个单独的环境里运行，不要在 Isaac-GR00T 的环境里运行：lerobot 需要的 `huggingface-hub` 和 `numpy` 比 GR00T 固定的版本新。在 Isaac-GR00T 的环境里，同一条命令只会安装从 Lance 训练所需的包。

```bash
# 转换 GR00T v2.1 数据集（视频只引用、不复制）
gr00t-lance-convert --src s3://my-bucket/my-v2-dataset --out s3://my-bucket/my-v2-lance --video-mode external
```

上面的训练脚本通过 [`scripts/launch_finetune_lance.py`](https://github.com/hly000/gr00t-bonsai/blob/main/scripts/launch_finetune_lance.py) 读 Lance。实测数据见[基准说明](https://github.com/hly000/gr00t-bonsai/blob/main/docs/BENCHMARKS.md#lance-data-layer-spot-resume-and-curation-a100)。

## 原理

<div align="center">
<img src="https://raw.githubusercontent.com/hly000/gr00t-bonsai/main/docs/assets/architecture.png" width="820" alt="24 GB 微调流程：Lance 数据集、冻结的 bf16 VLM 主干、每帧 K 组噪声、可训练的 Action Head、LowMemAdamW，以及可选的 DiT 激活检查点">
</div>

- **`LowMemAdamW`**：权重以 bf16 存储，每次更新的舍入误差用每个权重 1 个 int8 记下来（FlashOptim 的方案）。二阶动量是 5 位指数加 3 位尾数的 8 位编码，一阶动量以 `m/√v` 存成 int8，两者都做随机舍入。
- **多噪声 Flow Matching**：冻结的 VLM 每个 batch 只前向一次，Action Head 对每帧用 `K` 组分层采样的时间步和噪声训练。
- **DiT 激活检查点**（图中的 5）：可选，已发布的模式里是关的。
- **`CpuShadowEMA`**：可选的 fp32 EMA 放在主机内存，不占显存。

没有 fork，也没有改官方仓库的文件，所有改动都在运行时生效。

## 局限

- 只测过 GR00T N1.7-3B、VLM 冻结，基准是 LIBERO-10 和一次 LIBERO-Spatial。
- 评测是 100 个回合，不是通常的 500 个，而且不是确定性的：同一个 checkpoint、同一组种子评两次，100 个回合里有 12 个结果不同。
- 官方组和 24 GB 组是在不同机器上训练和评测的。
- 显存数字来自 30 步探针，不是整轮训练的峰值。
- `K=2` 多花约 17 % 的训练时间，并且和分层时间步采样绑在一起。等算力的 `K=1` 对照和这项消融都没有跑。
- 每个优化器步要保持 32 帧。同样步数下的一次实验里，batch 16 得 36，batch 32 得 75。
- Triton 内核在 GPU 上和 CPU 参考实现对拍过，但 CI 只在 CPU 上跑。

完整列表（含负面结果、与官方的差异）见 [docs/LIMITATIONS_ZH.md](https://github.com/hly000/gr00t-bonsai/blob/main/docs/LIMITATIONS_ZH.md)。每张表的复现命令见 [docs/BENCHMARKS.md](https://github.com/hly000/gr00t-bonsai/blob/main/docs/BENCHMARKS.md#reproduction-commands)。

## 引用

见[英文版](https://github.com/hly000/gr00t-bonsai/blob/main/README.md#citation)的 BibTeX，或直接使用 [CITATION.cff](https://github.com/hly000/gr00t-bonsai/blob/main/CITATION.cff)。使用优化器时请同时引用 [FlashOptim](https://arxiv.org/abs/2602.23349)。

## 致谢

本项目建立在 [NVIDIA Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)、[Hugging Face LeRobot](https://github.com/huggingface/lerobot) 和 [lerobot-lancedb](https://github.com/lancedb/lerobot-lancedb) 之上，评测使用 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)。优化器的权重补偿沿用 [FlashOptim](https://github.com/databricks/flashoptim) 的方案，并以它和 [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) 作为对照基线，仓库里不包含两者的代码。部分代码改编自 Isaac-GR00T（Apache-2.0），见 [NOTICE](https://github.com/hly000/gr00t-bonsai/blob/main/NOTICE)。

欢迎贡献，见 [CONTRIBUTING.md](https://github.com/hly000/gr00t-bonsai/blob/main/CONTRIBUTING.md) 和[变更记录](https://github.com/hly000/gr00t-bonsai/blob/main/CHANGELOG.md)。

## 许可证

本仓库中的代码采用 [Apache-2.0](https://github.com/hly000/gr00t-bonsai/blob/main/LICENSE) 许可，详见 [NOTICE](https://github.com/hly000/gr00t-bonsai/blob/main/NOTICE)。

- **NVIDIA Isaac-GR00T**（运行时依赖）：上游*代码*为 Apache-2.0。**模型权重**（例如 `nvidia/GR00T-N1.7-3B`）另受 [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) 约束。下载和使用权重需要接受该许可；本仓库的 Apache-2.0 并不授予该许可。
- **LIBERO**（评测）：[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) *代码*为 MIT；演示*数据集*为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

本项目为独立项目，与 NVIDIA 或 LanceDB 无隶属或背书关系。
