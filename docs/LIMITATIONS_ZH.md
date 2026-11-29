# 适用范围、环境要求与局限

本项目需要什么、什么时候适用、哪些测过哪些没测过、和官方有什么不同。数字见[结果台账](RESULTS.md)。

[English](LIMITATIONS.md) | **简体中文**

## 环境要求

| | 只用优化器 | 微调 GR00T |
|---|---|---|
| Python | 3.10 到 3.12 | 3.10 到 3.12 |
| PyTorch | GPU 实验用的是 2.8 和 2.9（CUDA 12.8）；`pyproject.toml` 允许 2.1 及以上，但更老的版本没有测过 | 同左 |
| 显卡 | 可选；融合内核需要 Linux + CUDA + Triton（PyTorch 的 Linux 安装包自带），否则走较慢的 PyTorch 实现 | 一张 24 GB 的 NVIDIA 显卡（在 RTX 4090 和 L4 上实测） |
| 主机内存 | 不限 | 32 GB；开启 `CpuShadowEMA` 时 48 GB |
| 其他 | 无 | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)，以及 Hugging Face 上受限模型 `nvidia/Cosmos-Reason2-2B` 的访问权限 |

CPU 测试环境的固定版本见 [`requirements/ci-standalone.txt`](../requirements/ci-standalone.txt)，对应容器见 [`docker/Dockerfile`](../docker/Dockerfile)。

## 适用与不适用

适合：

- 想微调 GR00T N1.7 的 Action Head（默认配置，VLM 冻结），手里是 24 GB 而不是 40 GB 的卡；
- 想给任意 `bfloat16` 的 PyTorch 模型找一个省显存的 AdamW：`LowMemAdamW` 不依赖 GR00T 和 Lance；
- 在 Spot 实例上训练，要求续训后看到的 batch 和不中断时完全一样；
- 数据在 S3/GCS 上，不想先下载。

不适合：

- 需要解冻 VLM 主干：只跑过冻结 VLM 的设置；
- 已有 40 GB 以上显卡、只关心精度：`K=1` 时本仓库和官方在噪声范围内持平，并不更好；
- 步数紧张又把每步 batch 砍到 16：我们的实验里这会掉 39 个点（见[局限与负面结果](#局限与负面结果)）；
- 指望本地 NVMe 上稳态读数据更快：Lance 在这里和原生加载器持平；
- 需要其他 GR00T 版本，或 LIBERO-10 与单种子 LIBERO-Spatial（96/100）以外的基准：没有测过。

## 与已有工作的关系

- **在 24 GB 上微调 N1.7 已经有人做过。** [gr00t-on-4090](https://github.com/VShirokun/gr00t-on-4090) 用 `paged_adamw_8bit`、bf16 加载和梯度检查点做到约 21 GiB，并在 SO-101 任务上做了自己的固定种子评测；[Isaac-GR00T issue #724](https://github.com/NVIDIA/Isaac-GR00T/issues/724) 讨论的也是同一张卡。本仓库自己的探针里，fp32 权重上的 `bitsandbytes.AdamW8bit` 在 L4 上每步 16 帧时峰值 20.05 GB（[`l4_proof_24gb.json`](../results/l4_24g/l4_proof_24gb.json)），在 A100 的 24 GB 上限内每步 16 帧 x 2 组噪声时峰值 22.52 GB（[`proof_24gb.md`](../results/falsify_07/step1/proof_24gb.md)）。每步 32 帧没有测，大概率也放得下；这条路线在这里没有精度实验。官方的 fp32 AdamW 在任何 batch 下都放不进去：batch 16 峰值 37.08 GB，batch 32 峰值 37.00 GB。
- **`LowMemAdamW` 沿用了 [FlashOptim](https://arxiv.org/abs/2602.23349) 的方案。** FlashOptim 已经用权重拆分和 8 位动量把 AdamW 从每参数 16 字节降到 7 字节。这里 `comp_dtype="int8"` 的权重补偿就是那个权重拆分：舍入误差以权重自身半个 ULP 为单位存储，所以不用存缩放系数。`FlashAdamW-24` 同样能完成这个任务（18.32 GB、481 ms/步，本仓库是 18.22 GB、469 ms），每参数 7.14 字节，本仓库是 7.07。不同之处在动量的编码：二阶动量是 5 位指数加 3 位尾数的编码，一阶动量以 `m/sqrt(v)` 存成 int8，两者都用哈希随机舍入。8 位状态按块存缩放系数的做法来自 bitsandbytes 的分块量化。仓库里唯一的闭环对比是 batch 16 下各一次：`FlashAdamW` 38/100（在 L4 上评测，[`eval JSON`](../results/l4_24g/eval_libero10_100ep_b16_k1_flash.json)），`LowMemAdamW` 46/100（在 A100 上评测），差距在噪声之内。batch 32 的 `FlashAdamW` 跑过一次，71/100，但结果文件没有入库。
- **每个样本采多组噪声是已有技巧**，例如 [MAR](https://github.com/LTH14/mar) 的 `diffusion_batch_mul` 和 [Mini Diffuser](https://arxiv.org/abs/2505.09430) 的两级 mini-batch。

## 局限与负面结果

- **`K=1` 三个种子说明不了等效。** `lowmem24_b32` 对 `B0` 的差值区间是 [-10.5, +9.9] 个点。
- **两组是在不同机器上评测的。** NVIDIA 发布的 checkpoint 用相同种子在 A100 上得 91 和 93，在 RTX 4090 上得 85（对第一次 A100 评测，配对 p = 0.18）。如果 4090 评测器确实偏低，这个比较对本仓库不利；如果只是噪声，则没有影响。
- **评测不是确定性的。** 同一个 checkpoint、同一组种子、同一台 A100 评两次，100 个回合里有 12 个结果不同。种子固定的是初始场景，不是整条轨迹。可能的原因：策略采样初始动作噪声时没有设种子，而且多个回合共用一个推理服务。
- **`K=2` 会多花约 17 % 训练时间，且暂缺等墙钟 `K=1` 对照。** RTX 4090 上 `lowmem24_mn2_ga2` 三个种子相对 `lowmem24_b32` 高 +11.7 个点（CI [+2.7, +20.6]）、相对 A100 `B0` 高 +11.3 个点（CI [+1.8, +20.8]），但 3,000 步训练耗时 1,829 到 2,007 s，对比 1,663 到 1,678 s。`lowmem24_mn2_ga2` 是 16 帧 x 2 组噪声、累积两个小 batch，而 fp32 消融是 32 x 2 一次前向。A100 上 `B0 + K=2` fp32 消融（83/100，39.2 GB）目前只有 1 个种子。
- **`K=2` 和分层时间步采样绑在一起。** `run_online_turbo.sh` 设了 `GR00T_TURBO_STRATIFIED=1`，没有实验把两者分开。
- **显存数字是 30 步探针，单位 GiB。** 取的是 `nvidia-smi` 的整卡读数除以 1,024，不是完整 3,000 步训练的峰值。
- **“官方”组是通过本仓库的启动脚本跑的。** 用的是官方训练器、fp32 AdamW 和 batch 32（`examples/finetune.sh` 的默认值），以 `MODE=stock` 在同一份 Lance 数据集上启动。种子 42 的官方组和 L4 探针用的代码版本早于 RTX 4090 那批实验。
- **只在 Isaac-GR00T 的一个提交 `708617f` 上验证过。** 启动脚本在运行时给官方内部代码打补丁，所以官方更新后可能跑不通。
- **数据层和 Isaac-GR00T 不能共用一个按正常方式解析的环境。** lerobot 要求 `huggingface-hub>=1.31` 和 `numpy>=2`，而 GR00T 的 `transformers` 要求 `huggingface-hub<1.0`。在 GR00T 环境里，`gr00t-bonsai-data-setup` 用固定版本、不带依赖的方式安装后可以从 Lance 训练，但转换和清洗工具需要单独的环境。
- **评测是 100 个回合（每任务 10 个）。** LIBERO 通常按 500 个回合（每任务 50 个）报告，所以这些数字不能直接和已发表的表格比。
- **极小的更新仍会丢。** int8 补偿用的是就近舍入，小于约 1/508 个 bf16 ULP 的更新会丢掉，和 FlashOptim 一样。
- **CI 不跑 Triton 内核。** CI 只有 CPU；Triton 与 CPU 实现的对拍测试只在有 CUDA 的机器上跑。
- **续训恢复的是数据顺序，不是逐比特相同的权重。** 50/50 比的是 batch 指纹，测试是 80 步、一次 `SIGTERM`。
- **每步 batch 减半代价很大。** 单种子、同样 3,000 步（也就是帧数减半）的实验里，batch 16 得 36（fp32 AdamW）和 46（`LowMemAdamW`），batch 32 是 75。batch 16 加 `K=2` 到 61，仍比官方低 14 个点（p = 0.038）。因此本仓库的 24 GB 模式都保持每个优化器步 32 个样本。
- **一个早期方案没有站住。** 最初的做法是离线缓存 VLM 特征再训练 Action Head，代码还在 `src/gr00t_bonsai/vl_cache/`，但已发布的结果不用它，因为它放弃了在线图像增强。
- **本地 NVMe 上 Lance 稳态并不更快**，无损视频打包只省 0.35 % 的体积。它的价值在免下载、精确续训、主机内存不随数据增长，以及低成本清洗。
- **只测过：** GR00T N1.7-3B、VLM 冻结、LIBERO-10 的 3,000 步（`B0`、`lowmem24_b32`、`lowmem24_mn2_ga2` 各 3 种子，A100 `B0 + K=2` 单种子）与 20,000 步（单种子原始权重，未跑 20k `B0` 基线），以及 LIBERO-Spatial 3,000 步（单种子 96/100，无 `B0` 对照）。
- **文档里有些数字还没有入库的结果文件。** 它们列在[基准说明](BENCHMARKS.md#numbers-without-a-committed-result-file)里，README 没有引用。

## 怎么读 20,000 步的结果

在同一台 RTX 4090 评测器上，90/100 对 85/100 差值为 +5.0 个点（95 % 区间 [-4.3, +14.3]，McNemar p = 0.405），处于评测噪声内；有证据支持的表述是“与官方 8 卡权重处于同一水平”，而官方权重在 A100 评测器上是 91 和 93。官方权重见过的帧数是 20 倍，但那相当于这个数据集的约 126 个 epoch，所以帧数比不能当作效率结论；这里只有一个种子，也没有 20,000 步的官方对照（相对同机 3,000 步高 +21.0 个点，p < 0.001）。本次训练耗时 297 分钟，因为开启了 CPU EMA（`0.995`）导致步时从约 0.47 s 升到约 0.89 s；且因 `SAVE_TOTAL_LIMIT=1` 轮转清掉了 `checkpoint-20000-ema`，本次仅评测了原始权重（v0.1.0 已修复为另存 `ema-checkpoint-<step>` 目录，详见 [`SUMMARY.md`](../results/rtx4090_24g/SUMMARY.md)）。

## 与官方 Isaac-GR00T 的差异

没有 fork，也没有改官方仓库的文件；所有改动都在运行时生效，checkpoint 仍可被官方代码加载。

| 方面 | 官方 | 本仓库 |
|---|---|---|
| 优化器 | fp32 `torch.optim.AdamW` | bf16 参数上的 `LowMemAdamW` |
| 精度 | 参数 fp32 | 可训练参数用 bf16，归一化层参数除外，保持 fp32（537 个 Action Head 张量里转了 455 个）；buffer 一律不转 |
| 每帧噪声样本数 | 1 | `K`（已发布模式为 1 或 2） |
| DiT 梯度检查点 | 声明了开关，但前向不读 | 可按 block 开启（`GRAD_CKPT_HEAD=1`）；已发布的闭环实验都没有开 |
| EMA | 无 | 可选，放在主机内存 |
| 续训 | 用 `seed + global_step` 重新播种加载器 | 精确恢复游标 |
| 数据 | 本地 LeRobot v2.1 目录 | 同左，或本地 / S3 / GCS / HF 上的 Lance |
| 评测 | 向量化，够数即停 | 每回合一个进程，固定回合数和种子（见[基准说明](BENCHMARKS.md#evaluation-protocol)） |
