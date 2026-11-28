# Contributing to `gr00t-bonsai`

Thank you for your interest in contributing! We welcome bug reports, optimizer/kernel improvements, new robotics benchmark adapters, and documentation fixes.

Please follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Development Setup

### Fast setup (optimizer and training engine, no Lance)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements/ci-standalone.txt   # on Linux CI add: --extra-index-url https://download.pytorch.org/whl/cpu
pip install --no-deps -e .
```

### Full Setup (Including LanceDB Streaming, S3/Moto, and Video Tests)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  --prerelease=allow \
  --extra-index-url https://pypi.fury.io/lancedb/ \
  "git+https://github.com/lancedb/lerobot-lancedb.git#egg=lerobot-lancedb[s3]" \
  "lerobot[dataset]>=0.7.0" \
  "lancedb>=0.42.0b26" \
  torchcodec \
  -e ".[cloud,dev]"
```

## Running Tests & Linting

```bash
# Lint (CI runs exactly this)
ruff check src/ tests/ scripts/ examples/

# Optimizer, EMA and training-engine tests: CPU only, no Lance, about 2 minutes
pytest tests/test_turbo_lowmem_adamw.py tests/test_turbo_ema.py tests/test_online_turbo.py tests/test_turbo_scripts.py

# On a CUDA machine: Triton kernel vs CPU reference (about 30 s)
pytest tests/test_turbo_lowmem_adamw.py -k triton -q

# Whole suite (needs the full setup above and FFmpeg < 8 for torchcodec)
pytest tests/

# After adding or changing anything under results/
python scripts/make_readme_results.py
```

## Pull Request Guidelines

1. **Keep `gr00t_bonsai.turbo` dependency-free from LanceDB / Hugging Face:** Any code in `src/gr00t_bonsai/turbo/` must import cleanly with only `torch` (and optional `triton` on CUDA).
2. **Bit-level parity for optimizer/codec changes:** Any modification to `LowMemAdamW` must update both the chunked PyTorch reference implementation (`lowmem_adamw.py`) and the Triton kernel (`_triton_adamw.py`), and pass `pytest tests/test_turbo_lowmem_adamw.py -k triton`.
3. **Checkpoint compatibility:** Exported GR00T checkpoints must load cleanly in upstream `run_gr00t_server.py` (no `_orig_mod` keys; processor & `experiment_cfg` sidecars preserved).
4. **Honest benchmark reporting:** When reporting closed-loop robotics results, always include:
   - Exact git commit SHA, hardware (GPU model + usable VRAM), step count, effective batch size, and training seeds;
   - The seeded single-process evaluation (`scripts/eval_libero10_checkpoint.py`) with 95% intervals, not the vectorized evaluator;
   - The eval JSON itself, committed under `results/` and registered in `scripts/make_readme_results.py`. A number without a result file does not go in the README.

## License

By contributing, you agree that your contributions will be licensed under the [Apache-2.0 License](LICENSE).
