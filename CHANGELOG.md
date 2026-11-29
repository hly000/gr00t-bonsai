# Changelog

All notable changes to `gr00t-bonsai` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.3] - 2026-11-29

Found by running the README on a rented RTX 4090 from a clean machine.

### Fixed
- `gr00t-bonsai-data-setup` broke an Isaac-GR00T environment: lerobot's requirements upgraded `huggingface-hub` to 2.x and `numpy` to 2.x, after which GR00T's `transformers` no longer imported. Inside an Isaac-GR00T environment the command now adds a fixed list of packages with `--no-deps` (the set the published runs used) and changes nothing GR00T installed. `--gr00t` and `--standalone` force a mode.
- `scripts/run_online_turbo.sh` stopped at its first gate with `No module named pytest` in a fresh Isaac-GR00T environment. The setup command installs it.
- The data-layer check no longer imports `lerobot_lancedb`, which fails inside an Isaac-GR00T environment for reasons unrelated to training.

### Changed
- The README's fine-tuning section is a complete sequence from `git clone` to training, run as written on an RTX 4090 for 20 steps with both `BACKEND=native` and `BACKEND=lance` (peak 18.2 GB each). It names the Isaac-GR00T commit it was checked against, and says that dataset conversion needs a separate environment and that evaluation needs upstream's LIBERO simulator setup.
- The conversion tools say so when they are started inside an Isaac-GR00T environment.

## [0.1.2] - 2026-11-28

### Added
- `gr00t-bonsai-data-setup`: one command that installs and verifies the data layer (`--check` only verifies, `--dry-run` prints the pip commands). It adds LanceDB's package index for `lancedb>=0.42.0b26` and installs `lerobot-lancedb` at a pinned GitHub commit, replacing the PyPI build if one is present. Package metadata can name neither an extra index nor a git URL, so the extras alone cannot do this.

### Changed
- The README and FAQ install the data layer with `pip install gr00t-bonsai` followed by `gr00t-bonsai-data-setup`, instead of a long pip command.
- The `gr00t-lance-*` tools print one line naming that command when the data layer is missing, instead of a traceback.

## [0.1.1] - 2026-11-28

### Fixed
- The data-layer install command. `pip install --pre "gr00t-bonsai[lance]"`, as 0.1.0's README said, cannot resolve: `lancedb>=0.42.0b26` is only on LanceDB's own index, and `lerobot-lancedb` 0.3.1 on PyPI lacks `lerobot_lancedb._source`. The README and FAQ now give a command that works, and the four `gr00t-lance-*` tools that need `_source` print it instead of a bare `ModuleNotFoundError`.
- The source distribution includes `tests/conftest.py`, so its tests can run.
- The `dev` extra installs `transformers`, `accelerate` and `psutil`, so the contributor setup in `CONTRIBUTING.md` runs the whole test suite as CI does; before, 10 Trainer-integration tests failed with `ModuleNotFoundError`.

## [0.1.0] - 2026-11-28

First public release.

### Added
- `LowMemAdamW`: AdamW over bf16 weights with a carried rounding error (`comp_dtype="bf16"` or `"int8"`, the latter following FlashOptim's weight splitting) and 8-bit moments, 7.07 to 8.08 bytes per parameter including weights and gradients (22.35 ms/step on an RTX 4090 with `int8`). Triton kernel on CUDA, PyTorch reference elsewhere.
- 24 GB training modes for GR00T N1.7 in `scripts/run_online_turbo.sh` (default `MODE=lowmem24_b32`, 18.2 GB on an RTX 4090 at 32 frames per step), with online multi-noise flow matching (`K` timesteps and noise draws per frame, image augmentation kept online).
- `checkpoint_dit_blocks`: optional per-block activation checkpointing for `AlternateVLDiT`, whose own `gradient_checkpointing` flag is not read by its forward pass. Off in the published runs.
- `CpuShadowEMA`: optional fp32 EMA kept in host RAM, exported as an `ema-checkpoint-<step>` directory with the GR00T processor and `experiment_cfg` files.
- Seeded one-process-per-episode LIBERO-10 / LIBERO-Spatial evaluator (`--suite libero_10|libero_spatial`) and paired statistics (`scripts/eval_libero10_checkpoint.py`, `scripts/libero_eval_stats.py`, `scripts/compare_libero_evals.py`).
- Lance streaming from S3/GCS with GR00T `modality.json` parity (`LanceEpisodeLoader`, `LanceShardedSingleStepDataset`, `ResumableLanceMixtureDataset`), and Spot-preemption resume that restores the data order (`SpotResumableGr00tTrainer`, `SIGTERM` handler).
- Conversion and curation tools: `gr00t-lance-convert`, `gr00t-lance-attach`, `gr00t-lance-curate`, `gr00t-lance-vector-curate`, `gr00t-spot-bench`.
- Result files for every published number under `results/`, `scripts/make_readme_results.py` (writes `docs/RESULTS.md`; CI checks it is current) and `scripts/make_readme_figures.py` (redraws the README figures).
- Docs: `README.md` / `README_ZH.md`, `docs/LIMITATIONS.md` / `docs/LIMITATIONS_ZH.md`, `docs/RESULTS.md`, `docs/BENCHMARKS.md`, `docs/FAQ.md`, `docs/ROADMAP.md`, `docs/turbo-kernels.md`, `docs/vector-curation.md`; project files `CONTRIBUTING.md`, `CITATION.cff`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `NOTICE`, issue and PR templates, `requirements/ci-standalone.txt`, `docker/Dockerfile`.
- GitHub Actions workflow (`publish.yml`) to publish releases to PyPI with Trusted Publishing (OIDC, no API tokens).

### Notes
- `pip install gr00t-bonsai` (or `pip install -e .`) installs only `torch` and `numpy`. The data layer needs the `[lance]`, `[s3]`, `[gcs]` or `[cloud]` extra; see 0.1.1 for the command that installs it.
- README and README_ZH image and documentation links use absolute GitHub URLs so they render on PyPI.
- The package was developed as `gr00t_lancedb`. `import gr00t_lancedb` still works through a shim that re-exports `gr00t_bonsai` and emits a `DeprecationWarning`, and on-disk metadata keys such as `gr00t_lancedb.embedding` are unchanged.
- The GPU results were produced with a pre-release revision; see `docs/BENCHMARKS.md` for what differs.
