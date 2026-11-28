## Summary

<!-- Briefly describe what this PR changes and why. -->

## Type of Change

- [ ] Bug fix
- [ ] New feature (`turbo` / optimizer / data layer / eval)
- [ ] Benchmark results or documentation

## Verification Checklist

- [ ] Standalone `turbo` imports work with zero LanceDB dependencies (`from gr00t_bonsai import LowMemAdamW`)
- [ ] CPU unit tests pass (`pytest tests/test_turbo_lowmem_adamw.py tests/test_turbo_ema.py tests/test_online_turbo.py`)
- [ ] If touching `LowMemAdamW` or `_triton_adamw.py`: CUDA Triton parity gate passes (`pytest tests/test_turbo_lowmem_adamw.py -k triton`)
- [ ] If reporting benchmarks: includes commit SHA, GPU/VRAM, step budget, seeds, and unbiased single-process eval JSON
