# Scope, requirements and limitations

What this project needs, when it is the right tool, what has and has not been measured, and
how it differs from upstream. The numbers are in the [results ledger](RESULTS.md).

**English** | [简体中文](LIMITATIONS_ZH.md)

## Requirements

| | Optimizer only | GR00T fine-tuning |
|---|---|---|
| Python | 3.10 to 3.12 | 3.10 to 3.12 |
| PyTorch | GPU runs were on 2.8 and 2.9 (CUDA 12.8); `pyproject.toml` allows 2.1 or newer, but older versions are untested | same |
| GPU | optional; the fused kernel needs Linux + CUDA + Triton (bundled with PyTorch's Linux wheels), otherwise a slower PyTorch path runs | one 24 GB NVIDIA GPU (measured on RTX 4090 and L4) |
| Host RAM | any | 32 GB; 48 GB with `CpuShadowEMA` enabled |
| Also needs | nothing | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) and access to the gated `nvidia/Cosmos-Reason2-2B` model on Hugging Face |

Pinned versions for the CPU test environment are in [`requirements/ci-standalone.txt`](../requirements/ci-standalone.txt); a container for it is in [`docker/Dockerfile`](../docker/Dockerfile).

## What it is for, and what it is not for

Use it when:

- you want to fine-tune GR00T N1.7's action head (the default config: VLM frozen) and have a 24 GB card rather than a 40 GB one;
- you want a low-memory AdamW for any `bfloat16` PyTorch model: `LowMemAdamW` has no GR00T or Lance dependency;
- you train on Spot instances and need the resumed run to see exactly the batches it would have seen;
- your dataset lives in S3/GCS and you do not want to download it first.

It is not the right tool when:

- you need to unfreeze the VLM backbone: only the frozen-VLM setting has been run;
- you have a 40 GB+ GPU and only care about accuracy: at `K=1` this repo matches stock within noise, it does not beat it;
- you are short on steps *and* cut the per-step batch to 16: that cost 39 points in our runs (see [Limitations](#limitations-and-negative-results));
- you expect faster steady-state data loading on local NVMe: Lance matches the native loader there, it is not faster;
- you need another GR00T version, or benchmarks beyond LIBERO-10 and a single-seed LIBERO-Spatial check (96/100): nothing else has been measured.

## Relation to prior work

- **24 GB fine-tuning of N1.7 has been done before.** [gr00t-on-4090](https://github.com/VShirokun/gr00t-on-4090) uses `paged_adamw_8bit`, a bf16 load and gradient checkpointing at about 21 GiB, with its own seeded evaluation on an SO-101 task, and [Isaac-GR00T issue #724](https://github.com/NVIDIA/Isaac-GR00T/issues/724) discusses the same card. In this repo's own probes, `bitsandbytes.AdamW8bit` on fp32 weights peaks at 20.05 GB with 16 frames per step on an L4 ([`l4_proof_24gb.json`](../results/l4_24g/l4_proof_24gb.json)) and at 22.52 GB with 16 frames x 2 noise draws inside a 24 GB cap on an A100 ([`proof_24gb.md`](../results/falsify_07/step1/proof_24gb.md)). It was not probed at 32 frames per step, where it probably also fits, and no accuracy run of that route exists here. Stock fp32 AdamW does not fit at any batch size: it peaks at 37.08 GB at batch 16 and 37.00 GB at batch 32.
- **`LowMemAdamW` follows [FlashOptim](https://arxiv.org/abs/2602.23349).** FlashOptim already reduces AdamW from 16 to 7 bytes per parameter with weight splitting and 8-bit moments. The `comp_dtype="int8"` weight compensation here is that weight splitting: the rounding error is stored in units of the weight's own half-ULP, so no scale is stored. `FlashAdamW-24` fits the same job (18.32 GB and 481 ms/step against 18.22 GB and 469 ms) at 7.14 against 7.07 bytes per parameter. What differs is the moment encoding: the second moment as a 5-bit-exponent, 3-bit-mantissa code, the first moment as `m/sqrt(v)` in int8, both with hashed stochastic rounding. Per-block scales for 8-bit state follow the block-wise quantization of bitsandbytes. The only committed closed-loop comparison is one batch-16 run each: `FlashAdamW` 38/100, evaluated on an L4 ([`eval JSON`](../results/l4_24g/eval_libero10_100ep_b16_k1_flash.json)), and `LowMemAdamW` 46/100, evaluated on an A100. That is within noise. A batch-32 `FlashAdamW` run scored 71/100, but its result file is not committed.
- **Several noise draws per sample is an existing technique**, for example `diffusion_batch_mul` in [MAR](https://github.com/LTH14/mar) and the two-level mini-batches of [Mini Diffuser](https://arxiv.org/abs/2505.09430).

## Limitations and negative results

- **Three seeds at `K=1` do not show equivalence.** The interval on the `lowmem24_b32` vs `B0` difference is [-10.5, +9.9] points.
- **The two arms were evaluated on different machines.** NVIDIA's released checkpoint scores 91 and 93 out of 100 on the A100 and 85 on the RTX 4090 with the same seeds (paired p = 0.18 against the first A100 run). If the 4090 evaluator reads lower, the comparison is tilted against this repo; if it is noise, it is not.
- **Evaluation is not deterministic.** Two runs of the same checkpoint with the same seeds on the same A100 disagreed on 12 of 100 episodes. Seeds fix the starting scene, not the rollout. A likely cause: the policy draws its initial action noise without a seed, and one policy server serves several episodes in parallel.
- **`K=2` costs about 17 % more wall time and has no equal-wall-time `K=1` baseline yet.** Three-seed `lowmem24_mn2_ga2` on the RTX 4090 beats both `lowmem24_b32` (+11.7 pts, CI [+2.7, +20.6]) and A100 `B0` (+11.3 pts, CI [+1.8, +20.8]), taking 1,829 to 2,007 s vs 1,663 to 1,678 s for 3,000 steps. `lowmem24_mn2_ga2` is 16 frames x 2 noise draws accumulated over two micro-batches, while the fp32 ablation runs 32 x 2 in one pass. The A100 `B0` + `K=2` fp32 ablation (83/100, 39.2 GB) is 1 seed so far.
- **`K=2` is bundled with stratified timestep sampling.** `run_online_turbo.sh` sets `GR00T_TURBO_STRATIFIED=1`, and no run separates the two.
- **Memory figures are 30-step probes in GiB.** They are the device-wide `nvidia-smi` reading divided by 1,024, not a peak over a full 3,000-step run.
- **"Stock" runs went through this repo's launcher.** They use upstream's trainer, fp32 AdamW and batch 32 (the `examples/finetune.sh` default), started with `MODE=stock` on the same Lance dataset. The seed-42 stock run and the L4 probes were produced with an earlier revision than the RTX 4090 runs.
- **Checked against one Isaac-GR00T commit, `708617f`.** The launcher patches upstream internals at run time, so a newer upstream may break it.
- **The data layer and Isaac-GR00T cannot share a normally resolved environment.** lerobot requires `huggingface-hub>=1.31` and `numpy>=2`; GR00T's `transformers` requires `huggingface-hub<1.0`. Training from Lance works with the pinned no-dependency install that `gr00t-bonsai-data-setup` does there, but the conversion and curation tools need their own environment.
- **Evaluations are 100 episodes (10 per task).** LIBERO results are usually reported over 500 (50 per task), so these numbers are not directly comparable to published tables.
- **Very small updates are still dropped.** The int8 compensation rounds to nearest, so an update below about 1/508 of a bf16 ULP is lost, as in FlashOptim.
- **The Triton kernel is not exercised in CI.** CI runs on CPU; the Triton-vs-CPU parity test runs only on a CUDA machine.
- **Resume restores the data order, not the weights bit for bit.** The 50/50 figure compares batch fingerprints over an 80-step test with one `SIGTERM`.
- **Halving the per-step batch hurt badly.** In single-seed runs at 3,000 steps (so half the frames), batch 16 scored 36 (fp32 AdamW) and 46 (`LowMemAdamW`) against 75 for batch 32. `K=2` at batch 16 reached 61, still 14 points below stock (p = 0.038). The 24 GB modes in this repo therefore all keep 32 samples per optimizer step.
- **An earlier design did not hold up.** Caching VLM features offline and training the head on the cache was the first approach here; it is still in `src/gr00t_bonsai/vl_cache/` but is not what the published results use, because it gives up online image augmentation.
- **Lance is not faster in steady state on local NVMe**, and lossless video packing saves 0.35 % of bytes, not more. Its value is no upfront download, exact resume, flat host RAM and cheap curation.
- **Only measured:** GR00T N1.7-3B, VLM frozen, LIBERO-10 at 3,000 steps (3 seeds for `B0`, `lowmem24_b32`, and `lowmem24_mn2_ga2`; 1 seed for A100 `B0 + K=2`) and 20,000 steps (1 seed, raw weights; no 20k `B0` baseline), plus LIBERO-Spatial at 3,000 steps (1 seed, 96/100; no `B0` baseline).
- **Some numbers in the docs have no committed result file yet.** They are listed in [Benchmarks](BENCHMARKS.md#numbers-without-a-committed-result-file) and are not used in the README.

## Reading the 20,000-step result

On the same RTX 4090 evaluator, 90/100 vs 85/100 is +5.0 points (95 % CI [-4.3, +14.3], McNemar p = 0.405): within evaluation noise, so the supported reading is the same range as NVIDIA's 8-GPU release, which scores 91 and 93 on the A100 evaluator. The release saw 20 times more frames, but that is about 126 epochs of this dataset, so the frame ratio is not an efficiency claim; there is one seed and no 20,000-step stock baseline (+21.0 points over 3,000 steps on the same 4090, p < 0.001). Wall time was 297 min because CPU EMA (`0.995`) was enabled and stalled the GPU (~0.89 s/step vs ~0.47 s/step without EMA); only raw weights were evaluated because `SAVE_TOTAL_LIMIT=1` rotation pruned `checkpoint-20000-ema` (fixed in v0.1.0 by saving EMA under `ema-checkpoint-<step>`; see [`SUMMARY.md`](../results/rtx4090_24g/SUMMARY.md)).

## Differences from upstream Isaac-GR00T

Nothing in Isaac-GR00T is forked or patched on disk; everything is applied at run time, and checkpoints stay loadable upstream.

| Area | Upstream | Here |
|---|---|---|
| Optimizer | fp32 `torch.optim.AdamW` | `LowMemAdamW` over bf16 parameters |
| Precision | fp32 parameters | trainable parameters in bf16, except normalization parameters, which stay fp32 (455 of the 537 action-head tensors are cast); buffers are never cast |
| Noise samples per frame | 1 | `K` (1 or 2 in the published modes) |
| DiT gradient checkpointing | flag declared, not read by the forward pass | available per block (`GRAD_CKPT_HEAD=1`); off in every published closed-loop run |
| EMA | none | optional, in host RAM |
| Resume | loader reseeded with `seed + global_step` | exact cursor restore |
| Data | local LeRobot v2.1 directory | that, or Lance on local disk / S3 / GCS / HF |
| Evaluation | vectorized, stops once enough episodes have finished | one process per episode, fixed episode count and seeds (see [Benchmarks](BENCHMARKS.md#evaluation-protocol)) |
