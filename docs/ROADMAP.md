# Roadmap & Technical TODO

Tracked engineering improvements and open validation items after `v0.1`.

## 1. `LowMemAdamW` (v0.2)

- [ ] **Stochastic rounding for `comp_dtype="int8"`**: Replace round-to-nearest (`rint`) in `_triton_adamw.py` / `lowmem_adamw.py` with stochastic rounding so large weights (`|w| ~ 1`) do not stall under late cosine LR decay (`lr <= 1e-5`). Add a 1,500-step cosine-decay + large-weight test to `tests/test_turbo_lowmem_adamw.py`.
- [ ] **Eliminate per-tensor launch overhead**: Replace 537 per-tensor Triton launches with a multi-tensor fused kernel (or CUDA-graph-captured `step()` with 0-D device scalar inputs) to beat `FlashAdamW-24` step time (target `< 80 ms` on L4).
- [ ] **Evaluate 4e4 minifloat for second moment `v`**: Profile real GR00T action-head block dynamic range (`max(v)/min(v)`); if 99.9% of blocks fit within 16 octaves, switch `qv` from 5e3 to 4e4 to halve quantization step size (6–12% → 3–6%) and cut Jensen bias (~1.4% → ~0.35%) at the same 1 B/param.
- [ ] **Commit `FlashAdamW-24` vs `LowMemAdamW` update-fidelity evidence**: Add the 1,000-step update-fidelity script/results under `results/` (RTX 4090 `comp_dtype="int8"` speed & memory microbenchmark is committed in `results/rtx4090_24g/optim_bench_4090.json`).

## 2. Online Multi-Noise Flow Matching (`K > 1`)

- [ ] **Zero-copy VL K/V reuse in DiT cross-attention**: Avoid `vl_embeds.repeat_interleave(k_noise, dim=0)` and redundant `to_k` / `to_v` projections; compute VL K/V once on `[B, T_vl, D]` and broadcast across `K` action queries to cut both memory and the ~23–32% per-step overhead.
- [ ] **Equal wall-time baseline & remaining A100 `B0 + K=2` seeds**: Compare `32x2` (3,000 steps) against `32x1` trained for the same wall-clock budget (~3,600 steps), and add seeds 100/200 to the A100 `B0 + K=2` fp32 ablation (seed 42 scored 83/100; 3-seed RTX 4090 `K=2` is complete at 83.7 ± 2.5 %).

## 3. `CpuShadowEMA`

- [ ] **Async bf16 transfer & lower default frequency**: Copy bf16 weights (3.2 GB instead of 6.5 GB fp32 `true_weight`) via pinned memory + `non_blocking=True` on a dedicated stream, raise default `update_every` to `25–50`, and verify whether EMA provides a measurable gain at 20,000 steps (otherwise keep opt-in and off by default).

## 4. Evaluation & Scale Verification

- [ ] **Same-machine evaluation**: Evaluate both `B0` and `lowmem24_b32` checkpoints on the same GPU to remove the evaluator as a confound (the same checkpoint scored 91 and 93 on the A100 and 85 on the RTX 4090; not shown to be systematic).
- [ ] **Multi-suite baselines & additional benchmarks**: Add `B0` baselines for LIBERO-Spatial (single-seed `lowmem24_b32` scored 96/100) and expand beyond LIBERO.
- [ ] **Lance 32 GB+ cloud streaming**: Remove the 17.5 s `_isolated` cold-start tax (overlap with model load or direct metadata fetch) and run end-to-end 32 GB cloud Spot preemption benchmarks.
