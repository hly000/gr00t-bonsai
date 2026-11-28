# RTX 4090 (24 GB) vs native 40 GB B0, LIBERO-10, 3000 steps

Code: the pre-release revision described in [`docs/BENCHMARKS.md`](../../docs/BENCHMARKS.md). 2026-11-28.

Hardware: RTX 4090 24 GB (Runpod Secure Cloud, EU-RO-1, driver 595.112.07, 23.52 GiB usable);
B0 on an A100-SXM4-40GB. Eval: 100 seeded episodes (10 per task, seed_base 20260),
one simulator process per episode (`eval_libero10_checkpoint.py`, schema 2).

## 24 GB memory wall (30 steps, batch 32 per optimizer step)

| Mode | Result | Peak GPU | Median step |
|---|---|---|---|
| `stock` (fp32 AdamW, 32x1, = B0) | OOM | - | - |
| `stock_ga2` (16x2 grad-accum, bf16 backbone) | OOM | - | - |
| `flash24_b32` (FlashAdamW-24) | ok | 18.32 GB | 481 ms |
| `lowmem24_b32` (LowMemAdamW int8) | ok | 18.22 GB | 469 ms |
| `lowmem24_mn2_b32` (32x2, DiT ckpt) | ok | 17.93 GB | 620 ms |
| `lowmem24_mn2_ga2` (16x2 x GA2) | ok | 20.57 GB | 577 ms |

For reference, B0 on the A100-40GB: 649.5 ms/step.

## Closed-loop success, 3 training seeds each

| Seed (TRAIN_SEED) | B0, A100 40 GB | `lowmem24_b32`, RTX 4090 |
|---|---|---|
| 42 | 75 | 69 (L4: 70) |
| 100 | 67 | 70 |
| 200 | 75 | 77 |
| mean (sd) | 72.3 (4.6) | 72.0 (4.4) |

Difference (lowmem - B0): -0.3 points. Welch 95% CI over seeds [-10.5, +9.9];
pooled 216/300 vs 217/300, unpaired 95% CI [-7.5, +6.8].
3000-step training wall time on the 4090: 1663-1678 s (about 28 min).

## Cross-machine eval check (same checkpoint, same seeds)

NVIDIA's released `nvidia/GR00T-N1.7-LIBERO/libero_10` (8 GPU, B=640, 20k steps; README: 94.35% with its own eval):

| Machine | Success |
|---|---|
| A100, run 1 | 91/100 |
| A100, run 2 | 93/100 |
| RTX 4090 | 85/100 |

Per-episode agreement: A100 run 1 vs run 2 88/100 (5 vs 7 one-sided); A100 run 1 vs 4090
86/100 (10 vs 4); A100 run 2 vs 4090 84/100 (12 vs 4).

- Seeded episodes are not reproducible even on the same machine (12 % of episodes flip
  between two identical A100 runs). The seed fixes the initial scene, not the outcome.
  Paired McNemar tests stay valid as tests, but "paired" does not mean deterministic.
- The 4090 scores lower than the A100 on the same checkpoint: 85/100 vs 184/200
  (two-proportion z = 1.7, p ~ 0.08). If this offset is real, the lowmem (4090) vs B0 (A100)
  comparison above is biased against lowmem. The L4 and the 4090 agree (seed 42: 70 vs 69).

## Caveats

- B0 and lowmem were evaluated on different machines; the official-checkpoint check shows a
  possible machine offset of 6-8 points (A100 higher, p ~ 0.08). Evaluating both arms on one
  machine would remove it; that needs moving 12 GB B0 or ~7 GB lowmem checkpoints between
  machines (box -> pod measured at ~1 MB/s).
- Only LIBERO-10, frozen VLM, 3000 steps (~0.95 epoch).

## Long run: `lowmem24_b32`, 20000 steps, one RTX 4090

Same code and data as above, MAX_STEPS=20000 (cosine schedule over 20k, 6.3 epochs, 640k frames),
TRAIN_SEED unset (= 42), CPU EMA 0.995 on. Files: `long20k/`.

| Checkpoint | Machine | Success (100 ep) | 95% CI |
|---|---|---|---|
| `lowmem24_b32` 20k, raw weights | RTX 4090 | **90/100** | [82.6, 94.5] |
| NVIDIA `GR00T-N1.7-LIBERO/libero_10` (8 GPU, B=640, 20k steps, 12.8M frames) | RTX 4090 | 85/100 | |
| NVIDIA `GR00T-N1.7-LIBERO/libero_10` | A100 (2 runs) | 91, 93 | |
| `lowmem24_b32` 3k, 3 seeds | RTX 4090 | 72.0 mean | |

- Training wall time 297 min (17828 s). Without EMA the step is ~0.47 s (3k runs, 28 min per 3000 steps);
  the CPU EMA update stalled the GPU (0 % utilisation spells, one CPU core at 100 %), so this run
  averaged ~0.89 s/step. Peak GPU memory as in the bench (~18.2 GB).
- Per task (20k vs NVIDIA, same 4090): 9/9, 10/10, 9/7, 10/9, 8/10, 9/9, 7/8, 10/10, 8/6, 10/7.
- 90 vs NVIDIA's 85 on the same machine is within eval noise (unpaired 95% CI of the difference
  about +/-9 points); the supported reading is "in the same range as NVIDIA's 8-GPU release under the same
  strict eval, on one 24 GB card" (the release scores 91 and 93 on the A100 evaluator; one seed,
  no 20k stock baseline).
- vs B0 (3k steps, seed 42, A100): +15 points, paired McNemar p = 0.008 (22 vs 7 discordant); the
  pairing is weak (see the cross-machine check above), the gap is large enough that it does not matter.
- No EMA eval: the EMA checkpoint was written (`checkpoint-20000-ema`, log 19:29:13) but the EMA eval
  never ran and the directory was absent at upload time. Likely cause (not verified, the pod is gone):
  `SAVE_TOTAL_LIMIT=1` checkpoint rotation removing `checkpoint-20000-ema`, which matches the
  `checkpoint-<step>` pattern. Fixed in v0.1.0 (EMA now saves as `ema-checkpoint-<step>`).
- No B0 20k baseline was run.

## 3-seed `lowmem24_mn2_ga2` (32x2), RTX 4090, 3000 steps

Files: `mn2_ga2_seeds/mn2_ga2_seed*/lowmem24_mn2_ga2/{eval,eval_vs_baseline,online_turbo_run}.json`.

| Seed | Success (100 ep) | 95% CI | Train wall |
|---|---|---|---|
| 42 | 81/100 | [72.2, 87.5] | 2007 s |
| 100 | 86/100 | [77.9, 91.5] | 2000 s |
| 200 | 84/100 | [75.6, 89.9] | 1829 s |
| **mean (sd)** | **83.7 (2.5)** | | |

- vs A100 `B0` (72.3 mean): **+11.3 pts**, Welch 95% CI `[+1.8, +20.8]` (pooled 251/300 vs 217/300).
- vs RTX 4090 `lowmem24_b32` (72.0 mean): **+11.7 pts**, Welch 95% CI `[+2.7, +20.6]` (pooled 251/300 vs 216/300).
- Wall time is ~20% longer than `lowmem24_b32` (~1945 s vs ~1670 s mean).

## Additional v0.1.0 checks

- **A100 `B0` + `K=2` (`mn2_fp32_b32`, 32x2 fp32)**: 30-step probe peaks at **39.20 GB** (700 ms/step); seed 42 (3000 steps, 2353 s) scored **83/100** (95% CI `[74.5, 89.1]`). Files: `a100_b0_k2/`.
- **LIBERO-Spatial (`lowmem24_b32`, RTX 4090, 3000 steps, seed 42)**: **96/100** (95% CI `[90.2, 98.4]`, train wall 1675 s; no `B0` baseline). Files: `libero_spatial/`.
- **RTX 4090 optimizer microbenchmark (`optim_bench_4090.json`)**: `LowMemAdamW` (`comp_dtype="int8"`) **22.35 ms/step, 7.07 B/param** vs `FlashAdamW-24` **23.18 ms/step, 7.14 B/param** and `LowMemAdamW` (`comp_dtype="bf16"`) **25.82 ms/step, 8.08 B/param**.
