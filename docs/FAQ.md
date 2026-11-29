# FAQ and common errors

## Setup

**Do I need LanceDB to use the optimizer?**
No. `pip install gr00t-bonsai` installs `torch` and `numpy` only, and `from gr00t_bonsai import LowMemAdamW, CpuShadowEMA` does not import Lance. The data layer needs the `[lance]` extra (`[s3]`, `[gcs]` or `[cloud]` add the storage client), installed by `gr00t-bonsai-data-setup`.

**`pip install "gr00t-bonsai[lance]"` fails with `resolution-too-deep`, or cannot find `lancedb>=0.42.0b26`.**
Two of the data layer's requirements are not on PyPI: that lancedb prerelease is on LanceDB's own index, and `lerobot-lancedb` is needed at a GitHub commit newer than its PyPI release (both report version 0.3.1). Package metadata cannot name an extra index or a git URL, so run `gr00t-bonsai-data-setup` after `pip install gr00t-bonsai`; it installs both and verifies the result.

**A `gr00t-lance-*` tool says the data layer is not set up, or fails with `No module named 'lerobot_lancedb._source'`.**
Run `gr00t-bonsai-data-setup`. `gr00t-bonsai-data-setup --check` reports what is missing without installing anything.

**After installing the data layer, Isaac-GR00T fails with `huggingface-hub>=0.34.0,<1.0 is required`.**
The full data-layer install was run inside Isaac-GR00T's environment (0.1.2 did this). lerobot requires a newer `huggingface-hub` and `numpy` than GR00T pins. Restore the environment with `uv sync --python 3.12`, upgrade to 0.1.3 or later and run `gr00t-bonsai-data-setup` again: it detects Isaac-GR00T and adds its packages without dependencies.

**Training fails on a missing video, or with `429 Too Many Requests` from Hugging Face.**
The LIBERO-10 dataset is 1,142 files, which is more than the 1,000 requests per 5 minutes an anonymous or free account gets, and `hf download` exits 0 when it is cut off. Wait five minutes and run the same download again until the dataset has 379 parquet and 758 mp4 files.

**`uv sync` in Isaac-GR00T fails with `Invalid zip file structure` on a `torchcodec` wheel.**
The repository was cloned without `git-lfs`, so the wheel is a pointer file. Install `git-lfs`, run `git lfs pull`, then `uv sync` again.

**Training stops at startup with a 401/403 from Hugging Face.**
GR00T N1.7 loads `nvidia/Cosmos-Reason2-2B`, which is gated. Accept its terms on the Hub and log in (`huggingface-cli login`) on the training machine.

**Where does `run_online_turbo.sh` expect things?**
`GR00T_ROOT` (default `/data/Isaac-GR00T`), `DATASET` (default `/data/datasets/libero_10_lance`), `OUT_ROOT` (default `/data/runs/online_turbo_<steps>s`), `BASE_MODEL` (default `nvidia/GR00T-N1.7-3B`). It sources `/data/env.sh` if that file exists; point `GR00T_ENV_FILE` elsewhere to change it.

## Memory

**I still run out of memory on a 24 GB card.**
Check, in order: nothing else is using the GPU (a desktop session or a leftover evaluation server takes 1 to 2 GB); `MODE` is one of the `lowmem24_*` modes; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set; you are not running the evaluation while training. `lowmem24_mn2_ga2` peaks at 20.6 GB on an RTX 4090 and 20.4 GB on an L4, so it has the least headroom; `lowmem24_b32` peaks at 18.2 GB.

**`[cpu-ema] low available host RAM after shadow init`.**
`CpuShadowEMA` keeps an fp32 copy of the trained parameters in host RAM, about 6 GB for the 1.62B action head. The warning fires when less than 12 GiB is left. Give the machine more RAM, or set `EMA_DECAY=0`: at 3,000 steps the raw and EMA checkpoints scored within one point of each other.

**Does it work on a 16 GB card?**
Not measured. The smallest configuration that was run is 32x1 at 18.0 GB.

## Optimizer

**`backend='triton' needs CUDA and an importable triton`.**
The fused kernel runs only on Linux with CUDA. Leave `backend="auto"` and `LowMemAdamW` falls back to a chunked PyTorch implementation that produces the same updates more slowly. `triton_available()` tells you which one you got.

**`LowMemAdamW supports bfloat16 and float32 parameters, got torch.float16`.**
Cast weights to `bfloat16`, not `float16`. Parameters left in fp32 are supported too.

**Which parameters should I cast to bf16?**
The published runs cast the trainable parameters to bf16 and keep normalization parameters in fp32 (455 of the 537 action-head tensors are cast). Buffers are never cast, and casting them is what breaks things: Qwen3-VL's rotary-embedding `inv_freq` must stay fp32. `cast_parameters_only(..., keep_norm_fp32=True)` does this for you.

**`comp_dtype="bf16"` or `"int8"`?**
`"int8"` saves one byte per parameter (7.06 instead of 8.06 in total by accounting; 7.07 and 8.08 measured on the real action-head tensors) and is what the 24 GB modes use. `"bf16"` is the default and the older, more exercised path.

**How do I clip gradients?**
Use `scale = optimizer.clip_scale(max_norm)[1]` and `optimizer.step(grad_scale=scale)`. The norm is accumulated in fp32 and the scale is applied inside the update, so the bf16 gradients are not rewritten in place.

**Can I resume?**
Yes. `state_dict()` / `load_state_dict()` round-trip the compressed state bit-exactly (covered by `test_state_dict_resume_is_bit_exact`).

## Training configuration

**Where are the hyperparameters?**
In one place per layer: `OnlineTurboConfig` (`src/gr00t_bonsai/turbo/online_turbo.py`) holds every training switch and reads it from a `GR00T_TURBO_*` environment variable; the `MODE` table at the top of `scripts/run_online_turbo.sh` maps each published mode to those variables. The settings a run actually used are written to `online_turbo_run.json` next to its checkpoint.

**Why is there no 16-per-step mode in the recommended list?**
Because it lost 39 points at 3,000 steps (36 vs 75). See [LIMITATIONS.md](LIMITATIONS.md#limitations-and-negative-results). Use gradient accumulation (`*_ga2`) to keep 32 samples per optimizer step.

**The exported checkpoint has `_orig_mod.` keys / will not load upstream.**
That happens when a `torch.compile`-wrapped module is saved directly. The training script unwraps it (`unwrap_compiled_action_head`) and its smoke gate checks the keys before a long run starts. If you write your own loop, call the same function before saving.

## Evaluation

**My numbers are higher with upstream's evaluation script.**
Expected: it stops as soon as enough parallel episodes have finished, and successes finish first. Use `scripts/eval_libero10_checkpoint.py` for anything you want to compare with the tables here.

**I evaluated the same checkpoint twice and got different numbers.**
So did we: 91 and 93 out of 100 on the same A100, with 12 episodes flipping. Seeds fix the initial scene; the policy samples fresh noise every call. Treat a single 100-episode score as ±9 points.

**The evaluation runs out of GPU memory or EGL contexts.**
Lower `N_ENVS` (default 5). Each parallel rollout holds its own renderer.

## Data layer

**Is Lance faster than the native loader?**
Not in steady state on local NVMe: both spend about 0.1 % of step time waiting on data. It avoids the upfront download, resumes exactly, keeps host RAM flat as the dataset grows, and makes curation a metadata edit.

**Does Lance shrink my dataset?**
No. Video is stored losslessly as is; size changes by about 0.35 %. The object count drops (56,858 files to 65 for 32 GB).
