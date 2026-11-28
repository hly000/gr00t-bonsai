# Benchmarks

The GPU results were produced with a pre-release revision of this code, and the `falsify_07` A100 runs and the L4 probes with an earlier one. Since the RTX 4090 runs, `LowMemAdamW`, its Triton kernel, `CpuShadowEMA` and the training patches are unchanged; what changed is the package name (`gr00t_lancedb` to `gr00t_bonsai`), the EMA export directory (`checkpoint-<step>-ema` to `ema-checkpoint-<step>`), the evaluator's `--suite` option and the launcher's default `MODE`. Commit hashes and branch names inside result files refer to that development history, which is not public. Base model `nvidia/GR00T-N1.7-3B`
(frozen 2B VLM, 1.62B trainable action head in 537 tensors). Benchmark: LIBERO-10 (10 tasks,
379 episodes, 101,469 frames, two 256x256 cameras).

The measured tables live in [RESULTS.md](RESULTS.md), which is generated from `results/` by
`scripts/make_readme_results.py`. This page holds what a generator cannot: the protocol, the
hardware, what is still running, what has no result file yet, and the commands.

## Evaluation protocol

Upstream `gr00t/eval/rollout_policy.py` runs `n_envs` environments in parallel and stops when
at least `n_episodes` have finished. Successful episodes end early and failures run to the
horizon, so the first `n` to finish contain more successes than a fair sample would.

Every closed-loop number here instead uses `scripts/eval_libero10_checkpoint.py` (JSON
`schema: 2`): one simulator process per episode, exactly 10 episodes per task, and seeds
`seed_base + 1000 * task_idx + ep_idx` with `seed_base = 20260`. Intervals are Wilson 95 %;
paired comparisons use the exact McNemar test on episodes where the two checkpoints disagree
(`scripts/libero_eval_stats.py`).

Two things this protocol does not give you:

- **Determinism.** The same checkpoint with the same seeds on the same A100 gave 91 and 93
  out of 100 and disagreed on 12 episodes. The seed fixes the scene, not the rollout.
- **Machine independence.** The same checkpoint scored 85 on the RTX 4090. That is within
  noise of the A100 runs (paired p = 0.18) but is in the direction of a lower-reading
  evaluator. `B0` was evaluated on the A100 and the 24 GB runs on the 4090 or L4.

## Hardware

| Label | GPU | Host | Used for |
|---|---|---|---|
| RTX 4090 | GeForce RTX 4090, 23.52 GiB usable, driver 595.112.07 | Runpod Secure Cloud | 24 GB runs, 3 seeds |
| L4 | NVIDIA L4, 22.03 GiB usable | cloud VM, 36.8 GB RAM | tightest 24 GB check, `K=2` |
| A100 | A100-SXM4-40GB | GCP `us-central1`, 70 GB RAM | stock `B0` baseline, Lance and Spot benchmarks |

## Follow-up experiments

Runs committed in [RESULTS.md](RESULTS.md):

- `lowmem24_mn2_ga2` (32x2), seeds 42/100/200, RTX 4090: **81 / 86 / 84** (mean **83.7**, SD 2.5; +11.7 pts vs `lowmem24_b32`, +11.3 pts vs A100 `B0`).
- `B0` + `K=2` (`mn2_fp32_b32`), A100 40 GB: fits at **39.20 GB** (700 ms/step), seed 42 scored **83/100**.
- `lowmem24_b32` on LIBERO-Spatial, seed 42, RTX 4090: **96/100** (95 % CI `[90.2, 98.4]`; no `B0` baseline).
- RTX 4090 optimizer microbenchmark: `LowMemAdamW` (`comp_dtype="int8"`) **22.35 ms/step, 7.07 B/param** vs `FlashAdamW-24` **23.18 ms/step, 7.14 B/param**.
- Flagship 20,000-step run: `lowmem24_b32` (seed 42, raw weights, 1× RTX 4090, 640k frames) scored **90/100** (95 % CI `[82.6, 94.5]`) vs NVIDIA's 8-GPU released checkpoint at **85/100** on the same 4090 evaluator (+5.0 pts, p = 0.405; see [RESULTS.md](RESULTS.md) and [`results/rtx4090_24g/SUMMARY.md`](../results/rtx4090_24g/SUMMARY.md)). No 20k `B0` baseline was run; `checkpoint-20000-ema` was pruned by `SAVE_TOTAL_LIMIT=1` rotation before the v0.1.0 `ema-checkpoint-<step>` fix.

Planned (not run yet; rows are filled in by adding the result file under `results/` and one line to `scripts/make_readme_results.py`):

| Experiment | Hardware | Status |
|---|---|---|
| `B0` with `K=2` (fp32 ablation), seeds 100 and 200 | A100 40 GB | planned |
| Equal wall-time `K=1` baseline (~3,600 steps vs 3,000 steps of `K=2`) | RTX 4090 | planned |
| Both arms of the 3-seed comparison evaluated on one machine | either | planned |
| L4 `lowmem24_mn2_b32` probe re-run with DiT checkpointing that recomputes | L4 | planned |

## Numbers without a committed result file

These were measured during development and appear in older notes, but the files behind them
are not in this repository. They are not used in the README. Each needs its result file
committed (or a re-run) before it is cited.

| Claim | Value | What is missing |
|---|---|---|
| A100 probes under a 22.1 GiB allocator cap | `lowmem_only` 19.61 GB / 583 ms; `FlashAdamW-24` + DiT checkpointing at 32x2 17.79 GB / 713 ms; `flash24_b32` 18.36 GB / 596 ms | `bench_summary.json` for each |
| `flash24_b32` closed-loop, A100, seed 42 | 71/100 | eval JSON |
| A100 optimizer microbenchmark | `LowMemAdamW` bf16 32.63 ms, `FlashAdamW-24` 39.24 ms | The committed A100 file ([`optim_bench.json`](../results/falsify_07/step1/optim_bench.json)) is an earlier run with different numbers (45.18 ms fused, 32.82 ms unfused) |
| 1,000-step update fidelity vs fp32 Adam | relative update RMSE 0.667 (FlashOptim 0.1.4), 0.153 (Flash codec with fp32 scales), 0.107 (`LowMemAdamW`) | probe script and output |
| Upward bias of upstream's early-stop evaluation | +12.4 / +9.6 / +5.9 / +2.4 points at `n_episodes` 8 / 10 / 20 / 50, true rate 50 % | bootstrap script and the 280 episodes it resampled |

## Lance data layer, Spot resume and curation (A100)

Raw metrics are under [`results/v2/`](../results/v2/) and [`results/v1/`](../results/v1/). Read these tables with their limits in mind:

- Every row is a single run.
- Part of the end-to-end wall-time difference between preemption runs is variation in regular checkpoint writes, not the resume path.
- The 6.4 GB and 32 GB tiers are LIBERO-10 replicated 10 and 50 times (hardlinked copies locally), and the 6.4 GB training run is 25 steps. They test object counts and host RAM, not a real dataset of that size.
- The stock curation baseline rewrites the whole dataset, videos included, instead of deleting in place, so the write-volume ratios are an upper bound.
- "Batch parity" compares batch fingerprints after resume; it says nothing about bit-identical weights.

### Spot Preemption (`SIGTERM@step 45`, 80 steps, `save_steps=30`, LIBERO-10)

| Run | `SIGTERM → exit` | Redone Steps | Resume → Step 1 | End-to-End Wall | Peak Host RAM | Post-Resume Batch Parity |
|---|---:|---:|---:|---:|---:|---|
| Stock `native_pre` | `0.20 s` | 15 | `86.29 s` | `304.87 s` | `23.16 GB` | **`0/50` (reseeded)** |
| **`gr00t-bonsai` (`v2_skip`)** | **`0.64 s`** | 16 | **`68.14 s`** | **`305.83 s`** | **`20.84 GB` (`-2.3 GB`)** | **`50/50` fingerprints match** |
| **`gr00t-bonsai` (`v2_auto_save`)** | `31.55 s` | **0** | **`64.45 s`** | `307.91 s` | `29.68 GB` | **`34/34` fingerprints match** |

### Streaming Throughput, Host RAM Scaling & Dataset Curation

| Scale Tier | Episodes / Frames | POSIX v2.1 Files → Lance Objects | GCS Data Wait | Host RAM (GCS) | Curation Time & Write I/O (5% drop + idle filter + stats) |
|---|---:|---|---:|---:|---|
| **0.64 GB** | `379 / 101k` | `1,145 → 31` (`-97.3%`) | `0.09%` | `18.14 GB` | `0.30 s` vs `1.72 s` (`5.8×`); `0.90 MB` vs `604 MB` (`674×` less I/O) |
| **6.4 GB (10×)** | `3,790 / 1.01M` | `11,378 → 37` (`-99.7%`) | `0.10%` | `18.05 GB` (flat) | `3.16 s` vs `18.75 s` (`5.9×`); `8.22 MB` vs `6,038 MB` (`734×` less I/O) |
| **32 GB (50×)** | `18,950 / 5.07M` | `56,858 → 65` (`-99.9%`, `875×`) | — | — | Lossless video volume delta: `-0.34%` |

---

## Reproduction commands

```bash
# 0. No GPU: check that the published tables and figure match results/
#    (python scripts/make_readme_figures.py redraws the two README figures; needs matplotlib)
python scripts/make_readme_results.py --check

# 1. Triton kernel vs CPU reference (about 30 s on a CUDA machine)
pytest tests/test_turbo_lowmem_adamw.py -k triton -q

# 2. 24 GB memory probes, 30 steps each
for m in stock stock_ga2 flash24_b32 lowmem24_b32 lowmem24_mn2_b32 lowmem24_mn2_ga2; do
  MODE=$m BENCH_STEPS=30 bash scripts/run_online_turbo.sh
done

# 3. Three training seeds, 3,000 steps, then the 100-episode seeded evaluation
for s in 42 100 200; do
  MODE=lowmem24_b32 EMA_DECAY=0 MAX_STEPS=3000 TRAIN_SEED=$s N_EPISODES=10 N_ENVS=5 \
    EVAL_SEED_BASE=20260 bash scripts/run_online_turbo.sh
done

# 4. Same with two noise samples per frame
for s in 42 100 200; do
  MODE=lowmem24_mn2_ga2 EMA_DECAY=0 MAX_STEPS=3000 TRAIN_SEED=$s N_EPISODES=10 N_ENVS=5 \
    EVAL_SEED_BASE=20260 bash scripts/run_online_turbo.sh
done

# 5. Optimizer microbenchmark on the real action-head shapes (includes lowmem_int8)
python scripts/bench_lowmem_adamw.py --base-model-path nvidia/GR00T-N1.7-3B --out-json optim_bench.json

# 6. Evaluate a checkpoint on LIBERO-Spatial (same seeded protocol)
python scripts/eval_libero10_checkpoint.py --suite libero_spatial --model-path /path/to/checkpoint-3000 \
  --n-episodes 10 --n-envs 5 --seed-base 20260 --out-json eval_libero_spatial.json

# 7. Paired comparison of two eval JSONs (candidates are positional)
python scripts/compare_libero_evals.py --baseline b0.json lowmem24_b32=lowmem24_b32.json
```

`BENCH_STEPS` runs skip the checkpoint and the evaluation on their own. Steps 2 to 5 need
Isaac-GR00T at `$GR00T_ROOT` and the LIBERO-10 dataset at `$DATASET`; see the [FAQ](FAQ.md).
