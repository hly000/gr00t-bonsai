#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regenerate ``docs/RESULTS.md`` and ``docs/assets/libero10_3k.svg`` from ``results/``.

Every closed-loop number quoted in the README comes out of this script, next to the result
file it was read from and its sample size. Standard library only.

    python scripts/make_readme_results.py           # rewrite the generated files
    python scripts/make_readme_results.py --check   # exit 1 if they are out of date (CI)

To add a run: commit its eval JSON under ``results/`` and add one line to ``RUNS`` (or
``BENCHES`` for a 30-step memory probe).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from libero_eval_stats import compare_evals, wilson_ci  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_MD = ROOT / "docs" / "RESULTS.md"
OUT_SVG = ROOT / "docs" / "assets" / "libero10_3k.svg"

# key: (method, effective batch x K, train GPU, eval GPU, train seed, weights, steps, path)
RUNS: dict[str, tuple[str, str, str, str, int | None, str, str, str]] = {
    "b0_s42": ("B0 stock fp32", "32x1", "A100 40 GB", "A100", 42, "raw", "3k", "results/falsify_07/eval/b0.json"),
    "b0_s100": ("B0 stock fp32", "32x1", "A100 40 GB", "A100", 100, "raw", "3k", "results/rtx4090_24g/a100_b0_seeds/eval_b0_seed100.json"),
    "b0_s200": ("B0 stock fp32", "32x1", "A100 40 GB", "A100", 200, "raw", "3k", "results/rtx4090_24g/a100_b0_seeds/eval_b0_seed200.json"),
    "lm_4090_s42": ("lowmem24_b32", "32x1", "RTX 4090 24 GB", "RTX 4090", 42, "raw", "3k", "results/rtx4090_24g/seed42/lowmem24_b32/eval.json"),
    "lm_4090_s100": ("lowmem24_b32", "32x1", "RTX 4090 24 GB", "RTX 4090", 100, "raw", "3k", "results/rtx4090_24g/seed100/lowmem24_b32/eval.json"),
    "lm_4090_s200": ("lowmem24_b32", "32x1", "RTX 4090 24 GB", "RTX 4090", 200, "raw", "3k", "results/rtx4090_24g/seed200/lowmem24_b32/eval.json"),
    "lm_l4_s42": ("lowmem24_b32", "32x1", "L4 24 GB", "L4", 42, "raw", "3k", "results/l4_24g/plan09/lowmem24_b32/eval.json"),
    "lm_l4_s42_ema": ("lowmem24_b32", "32x1", "L4 24 GB", "L4", 42, "EMA", "3k", "results/l4_24g/plan09/lowmem24_b32/eval_ema.json"),
    "mn2_4090_s42": ("lowmem24_mn2_ga2", "32x2", "RTX 4090 24 GB", "RTX 4090", 42, "raw", "3k", "results/rtx4090_24g/mn2_ga2_seeds/mn2_ga2_seed42/lowmem24_mn2_ga2/eval.json"),
    "mn2_4090_s100": ("lowmem24_mn2_ga2", "32x2", "RTX 4090 24 GB", "RTX 4090", 100, "raw", "3k", "results/rtx4090_24g/mn2_ga2_seeds/mn2_ga2_seed100/lowmem24_mn2_ga2/eval.json"),
    "mn2_4090_s200": ("lowmem24_mn2_ga2", "32x2", "RTX 4090 24 GB", "RTX 4090", 200, "raw", "3k", "results/rtx4090_24g/mn2_ga2_seeds/mn2_ga2_seed200/lowmem24_mn2_ga2/eval.json"),
    "mn2_l4_s42": ("lowmem24_mn2_ga2", "32x2", "L4 24 GB", "L4", 42, "raw", "3k", "results/l4_24g/plan09/lowmem24_mn2_ga2/eval.json"),
    "mn2_l4_s42_ema": ("lowmem24_mn2_ga2", "32x2", "L4 24 GB", "L4", 42, "EMA", "3k", "results/l4_24g/plan09/lowmem24_mn2_ga2/eval_ema.json"),
    "b0_k2_s42": ("B0 stock fp32 + K=2", "32x2", "A100 40 GB", "A100", 42, "raw", "3k", "results/rtx4090_24g/a100_b0_k2/train/mn2_fp32/eval.json"),
    "b16_fp32": ("fp32 AdamW, batch 16", "16x1", "A100 40 GB", "A100", 42, "raw", "3k", "results/falsify_07/eval/b16_fp32.json"),
    "b16_lowmem": ("LowMemAdamW, batch 16", "16x1", "A100 (24 GB cap)", "A100", 42, "raw", "3k", "results/falsify_07/eval/b16_lowmem.json"),
    "mn2_b16": ("LowMemAdamW, batch 16, K=2", "16x2", "A100 (24 GB cap)", "A100", 42, "raw", "3k", "results/falsify_07/eval/mn2.json"),
    "lm_4090_20k": ("lowmem24_b32", "32x1", "RTX 4090 24 GB", "RTX 4090", 42, "raw", "20k", "results/rtx4090_24g/long20k/long20k/lowmem24_b32/eval.json"),
    "official_a100_1": ("NVIDIA released checkpoint", "640x1", "8 GPUs", "A100, run 1", None, "raw", "20k", "results/rtx4090_24g/a100_b0_seeds/eval_official_libero10_a100.json"),
    "official_a100_2": ("NVIDIA released checkpoint", "640x1", "8 GPUs", "A100, run 2", None, "raw", "20k", "results/rtx4090_24g/a100_b0_seeds/eval_official_libero10_a100_rep2.json"),
    "official_4090": ("NVIDIA released checkpoint", "640x1", "8 GPUs", "RTX 4090", None, "raw", "20k", "results/rtx4090_24g/eval_official_libero10_4090.json"),
}

# Non-LIBERO-10 suites: (suite, method, batch x K, train GPU, eval GPU, seed, weights, steps, path)
OTHER_SUITE_RUNS: list[tuple[str, str, str, str, str, int | None, str, str, str]] = [
    (
        "LIBERO-Spatial",
        "lowmem24_b32",
        "32x1",
        "RTX 4090 24 GB",
        "RTX 4090",
        42,
        "raw",
        "3k",
        "results/rtx4090_24g/libero_spatial/spatial_seed42/lowmem24_b32/eval_libero_spatial.json",
    ),
]

# (title, baseline key, candidate key, what differs)
PAIRS = [
    ("24 GB stack vs stock, seed 42 (4090 vs A100)", "b0_s42", "lm_4090_s42", "optimizer + precision + eval machine"),
    ("24 GB stack vs stock, seed 100 (4090 vs A100)", "b0_s100", "lm_4090_s100", "optimizer + precision + eval machine"),
    ("24 GB stack vs stock, seed 200 (4090 vs A100)", "b0_s200", "lm_4090_s200", "optimizer + precision + eval machine"),
    ("24 GB stack vs stock, seed 42 (L4 vs A100)", "b0_s42", "lm_l4_s42", "optimizer + precision + eval machine"),
    ("K=2 vs K=1 at 32 per step, seed 42 (4090)", "lm_4090_s42", "mn2_4090_s42", "multi-noise K only"),
    ("K=2 vs K=1 at 32 per step, seed 100 (4090)", "lm_4090_s100", "mn2_4090_s100", "multi-noise K only"),
    ("K=2 vs K=1 at 32 per step, seed 200 (4090)", "lm_4090_s200", "mn2_4090_s200", "multi-noise K only"),
    ("K=2 vs K=1 at 32 per step (L4, raw)", "lm_l4_s42", "mn2_l4_s42", "multi-noise K only"),
    ("K=2 vs K=1 at 32 per step (L4, EMA)", "lm_l4_s42_ema", "mn2_l4_s42_ema", "multi-noise K only"),
    ("K=2 vs K=1, stock fp32, seed 42 (A100)", "b0_s42", "b0_k2_s42", "multi-noise K only"),
    ("24 GB K=2 vs stock fp32 K=2, seed 42 (4090 vs A100)", "b0_k2_s42", "mn2_4090_s42", "optimizer + precision + eval machine"),
    ("K=2 vs K=1 at 16 per step (A100)", "b16_lowmem", "mn2_b16", "multi-noise K only"),
    ("K=2 at 32 per step vs stock (L4 vs A100)", "b0_s42", "mn2_l4_s42", "K + optimizer + precision + eval machine"),
    ("K=2 at 16 per step vs stock (A100)", "b0_s42", "mn2_b16", "K + batch 16 + optimizer + precision"),
    ("LowMemAdamW vs fp32 AdamW at batch 16 (A100)", "b16_fp32", "b16_lowmem", "optimizer + precision"),
    ("Batch 16 vs batch 32, fp32 AdamW (A100)", "b0_s42", "b16_fp32", "batch size only"),
    ("Same checkpoint, A100 run 2 vs run 1", "official_a100_1", "official_a100_2", "nothing (repeat)"),
    ("Same checkpoint, RTX 4090 vs A100 run 1", "official_a100_1", "official_4090", "eval machine only"),
    ("20k single RTX 4090 vs NVIDIA 8-GPU release (same 4090)", "official_4090", "lm_4090_20k", "1x4090 640k frames vs 8xGPU 12.8M frames"),
    ("20k vs 3k lowmem24_b32, seed 42 (same 4090)", "lm_4090_s42", "lm_4090_20k", "training steps (20k vs 3k)"),
]

# (mode, GPU, path) for the 30-step memory probes
BENCHES = [
    *(
        (mode, gpu, f"results/{base}/bench_{mode}/bench_summary.json")
        for gpu, base, modes in (
            ("RTX 4090 (23.52 GiB)", "rtx4090_24g/bench", ("stock", "stock_ga2", "flash24_b32", "lowmem24_b32", "lowmem24_mn2_b32", "lowmem24_mn2_ga2")),
            ("L4 (22.03 GiB)", "l4_24g/plan09/stage1", ("lowmem24_b32", "lowmem24_mn2_b32", "lowmem24_mn2_ga2")),
        )
        for mode in modes
    ),
    ("mn2_fp32_b32", "A100 40 GB", "results/rtx4090_24g/a100_b0_k2/bench/bench_mn2_fp32_b32/bench_summary.json"),
]

OPTIM_BENCH_4090 = "results/rtx4090_24g/optim_bench_4090.json"
OPTIM_BENCH_L4 = "results/l4_24g/l4_optim_bench.json"

SERIES = {
    "a100": ("#eb6834", "Stock fp32, A100 40 GB"),
    "24_k1": ("#2a78d6", "This repo K=1, 24 GB"),
    "24_k2": ("#0f9d58", "This repo K=2, 24 GB"),
}
CHART_ROWS = [
    "b0_s42",
    "b0_s100",
    "b0_s200",
    "b0_k2_s42",
    "lm_4090_s42",
    "lm_4090_s100",
    "lm_4090_s200",
    "lm_l4_s42",
    "mn2_4090_s42",
    "mn2_4090_s100",
    "mn2_4090_s200",
    "mn2_l4_s42",
]


def _load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def _t_ppf975(df: float) -> float:
    """97.5 % quantile of Student's t (Simpson integration of the density + bisection)."""

    def cdf(x: float) -> float:
        c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
        n, h = 4000, x / 4000
        s = sum((1 if i in (0, n) else 4 if i % 2 else 2) * (1 + (i * h) ** 2 / df) ** (-(df + 1) / 2) for i in range(n + 1))
        return 0.5 + c * s * h / 3

    lo, hi = 0.0, 100.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < 0.975 else (lo, mid)
    return (lo + hi) / 2


def _welch(a: list[float], b: list[float]) -> tuple[float, float, float]:
    """(mean(a) - mean(b), low, high), Welch 95 % interval over training seeds."""
    va, vb = statistics.variance(a) / len(a), statistics.variance(b) / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    diff, half = statistics.mean(a) - statistics.mean(b), _t_ppf975(df) * math.sqrt(va + vb)
    return diff, diff - half, diff + half


def _pct(x: float, signed: bool = False) -> str:
    return f"{100 * x:+.1f}" if signed else f"{100 * x:.1f}"


def build_markdown(evals: dict[str, dict]) -> str:
    out = [
        "# Results ledger (generated)",
        "",
        "<!-- Generated by scripts/make_readme_results.py. Do not edit by hand. -->",
        "",
        "Every row is read from a result file in this repository. Success rates are over seeded",
        "LIBERO-10 episodes (10 tasks x 10 episodes, `seed_base=20260`, one simulator process per",
        "episode); intervals are Wilson 95 %. Regenerate with `python scripts/make_readme_results.py`.",
        "",
        "## Closed-loop runs",
        "",
        "| Method | Batch x K | Trained on | Evaluated on | Train seed | Weights | Steps | Success | 95 % CI | File |",
        "|---|---|---|---|---:|---|---:|---:|---|---|",
    ]
    for key, (method, bk, train_gpu, eval_gpu, seed, weights, steps, path) in RUNS.items():
        d = evals[key]
        k, n = d["successes"], d["valid_episodes"]
        lo, hi = wilson_ci(k, n)
        out.append(
            f"| {method} | {bk} | {train_gpu} | {eval_gpu} | {seed if seed is not None else '-'} | {weights} | {steps} "
            f"| {k}/{n} | [{_pct(lo)}, {_pct(hi)}] | [`{Path(path).name}`](../{path}) |"
        )

    b0 = [evals[f"b0_s{s}"]["successes"] / evals[f"b0_s{s}"]["valid_episodes"] for s in (42, 100, 200)]
    lm = [evals[f"lm_4090_s{s}"]["successes"] / evals[f"lm_4090_s{s}"]["valid_episodes"] for s in (42, 100, 200)]
    mn2 = [evals[f"mn2_4090_s{s}"]["successes"] / evals[f"mn2_4090_s{s}"]["valid_episodes"] for s in (42, 100, 200)]
    diff_lm, lo_lm, hi_lm = _welch(lm, b0)
    diff_mn2_b0, lo_mn2_b0, hi_mn2_b0 = _welch(mn2, b0)
    diff_mn2_lm, lo_mn2_lm, hi_mn2_lm = _welch(mn2, lm)
    kb = sum(evals[f"b0_s{s}"]["successes"] for s in (42, 100, 200))
    kl = sum(evals[f"lm_4090_s{s}"]["successes"] for s in (42, 100, 200))
    km = sum(evals[f"mn2_4090_s{s}"]["successes"] for s in (42, 100, 200))
    out += [
        "",
        "## Other suites",
        "",
        "| Suite | Method | Batch x K | Trained on | Evaluated on | Train seed | Weights | Steps | Success | 95 % CI | File |",
        "|---|---|---|---|---|---:|---|---:|---:|---|---|",
    ]
    for suite, method, bk, train_gpu, eval_gpu, seed, weights, steps, path in OTHER_SUITE_RUNS:
        d = _load(path)
        k, n = d["successes"], d["valid_episodes"]
        lo, hi = wilson_ci(k, n)
        out.append(
            f"| {suite} | {method} | {bk} | {train_gpu} | {eval_gpu} | {seed if seed is not None else '-'} "
            f"| {weights} | {steps} | {k}/{n} | [{_pct(lo)}, {_pct(hi)}] | [`{Path(path).name}`](../{path}) |"
        )
    out += [
        "",
        "## Three training seeds",
        "",
        "| Method | Seeds 42 / 100 / 200 | Mean | SD over seeds | Pooled |",
        "|---|---|---:|---:|---:|",
        f"| B0 stock fp32, A100 40 GB | {' / '.join(str(round(100 * x)) for x in b0)} | {_pct(statistics.mean(b0))} | {_pct(statistics.stdev(b0))} | {kb}/300 |",
        f"| lowmem24_b32 (32x1), RTX 4090 24 GB | {' / '.join(str(round(100 * x)) for x in lm)} | {_pct(statistics.mean(lm))} | {_pct(statistics.stdev(lm))} | {kl}/300 |",
        f"| lowmem24_mn2_ga2 (32x2), RTX 4090 24 GB | {' / '.join(str(round(100 * x)) for x in mn2)} | {_pct(statistics.mean(mn2))} | {_pct(statistics.stdev(mn2))} | {km}/300 |",
        "",
        f"- `lowmem24_b32` minus `B0`: {_pct(diff_lm, True)} points, Welch 95 % interval over the 3 seeds "
        f"[{_pct(lo_lm, True)}, {_pct(hi_lm, True)}]. With 3 seeds per arm this rules out a gap larger than about "
        "10 points in either direction; it does not show equivalence.",
        f"- `lowmem24_mn2_ga2` minus `B0`: {_pct(diff_mn2_b0, True)} points, Welch 95 % interval "
        f"[{_pct(lo_mn2_b0, True)}, {_pct(hi_mn2_b0, True)}].",
        f"- `lowmem24_mn2_ga2` minus `lowmem24_b32`: {_pct(diff_mn2_lm, True)} points, Welch 95 % interval "
        f"[{_pct(lo_mn2_lm, True)}, {_pct(hi_mn2_lm, True)}].",
        "",
        "The 4090 and A100 arms were evaluated on different machines (see the same-checkpoint rows below).",
        "",
        "## Paired comparisons (same 100 seeded scenes)",
        "",
        "Candidate minus baseline. `p` is the exact McNemar test on discordant episodes. Each row is one",
        "training seed per arm unless it says otherwise.",
        "",
        "| Comparison | What differs | Baseline | Candidate | Diff (pts) | 95 % CI | McNemar p |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for title, base, cand, differs in PAIRS:
        c = compare_evals(evals[base], evals[cand])
        out.append(
            f"| {title} | {differs} | {c['baseline']['successes']}/{c['baseline']['episodes']} "
            f"| {c['candidate']['successes']}/{c['candidate']['episodes']} | {_pct(c['diff'], True)} "
            f"| [{_pct(c['diff_ci95'][0], True)}, {_pct(c['diff_ci95'][1], True)}] | {c['mcnemar_p']:.3f} |"
        )

    out += [
        "",
        "## 24 GB memory probes (30 steps, 32 samples per optimizer step)",
        "",
        "| Mode | GPU | Result | Peak GPU memory | Median step | File |",
        "|---|---|---|---:|---:|---|",
    ]
    for mode, gpu, path in BENCHES:
        d = _load(path)
        ok = d["status"] == "ok"
        mem = f"{d['peak_gpu_mem_gb']:.2f} GB" if ok else "-"
        step = f"{d['median_step_ms']:.0f} ms" if ok else "-"
        result = "ok" if ok else f"OOM at step {d.get('steps_done', 0) + 1}"
        out.append(f"| `{mode}` | {gpu} | {result} | {mem} | {step} | [`bench_summary.json`](../{path}) |")
    out += [
        "",
        "The L4 `lowmem24_mn2_b32` probe predates the fix that made DiT activation checkpointing",
        "actually recompute; it has not been re-run on the L4 since.",
        "",
        "## Optimizer microbenchmark (537 action-head tensors, 1.62B parameters)",
        "",
        "| Optimizer | Weights + grad + state | RTX 4090 step | L4 step |",
        "|---|---:|---:|---:|",
    ]
    b4090 = _load(OPTIM_BENCH_4090)["results"]
    bl4 = _load(OPTIM_BENCH_L4)["results"]
    optim_rows = [
        ("`torch.optim.AdamW`, fp32", "adamw_fp32", "adamw_fp32", "16.0 B/param"),
        ("`torch.optim.AdamW`, bf16 weights (loses sub-ULP updates)", "adamw_bf16", "adamw_bf16", None),
        ("`bitsandbytes.AdamW8bit`, fp32 weights", "bnb8bit_fp32", "bnb8bit_fp32", None),
        ("`bitsandbytes.AdamW8bit`, bf16 weights", "bnb8bit_bf16", "bnb8bit_bf16", None),
        ("`FlashAdamW-24` 0.1.4", "flash_adamw_24", "flashoptim_bf16", None),
        ("`FlashAdamW-32` 0.1.4", "flash_adamw_32", "flashoptim_bf16_32b", None),
        ("**`LowMemAdamW`, `comp_dtype=\"bf16\"`**", "lowmem_bf16", "lowmem_bf16", None),
        ("**`LowMemAdamW`, `comp_dtype=\"int8\"`**", "lowmem_int8", None, None),
    ]
    for label, k4090, kl4, fixed_bpp in optim_rows:
        r4090 = b4090.get(k4090) if k4090 else None
        rl4 = bl4.get(kl4) if kl4 else None
        if fixed_bpp is not None:
            bpp = fixed_bpp
        elif r4090 and "with_grad_bytes_per_param" in r4090:
            bpp = f"{r4090['with_grad_bytes_per_param']:.2f} B/param"
        else:
            bpp = "-"
        s4090 = "OOM" if (r4090 and "error" in r4090) else (f"{r4090['step_ms']:.2f} ms" if r4090 and "step_ms" in r4090 else "-")
        sl4 = "OOM" if (rl4 and "error" in rl4) else (f"{rl4['step_ms']:.2f} ms" if rl4 and "step_ms" in rl4 else "-")
        if k4090 in ("lowmem_bf16", "lowmem_int8"):
            bpp, s4090 = f"**{bpp}**", f"**{s4090}**"
            if sl4 != "-":
                sl4 = f"**{sl4}**"
        out.append(f"| {label} | {bpp} | {s4090} | {sl4} |")
    out += [
        "",
        f"Sources: [`{Path(OPTIM_BENCH_4090).name}`](../{OPTIM_BENCH_4090}) and [`{Path(OPTIM_BENCH_L4).name}`](../{OPTIM_BENCH_L4}).",
        "",
    ]
    return "\n".join(out)


def build_svg(evals: dict[str, dict]) -> str:
    w, row_h, top, left, right = 840, 30, 78, 325, 70
    plot_w = w - left - right
    h = top + row_h * len(CHART_ROWS) + 46

    def x(v: float) -> float:
        return left + plot_w * v

    ink, ink2, muted, grid = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
    font = 'font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif"'
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
        'aria-label="LIBERO-10 success rate after 3,000 training steps, one row per training run">',
        f'<rect width="{w}" height="{h}" rx="8" fill="#fcfcfb"/>',
        f'<text x="20" y="28" {font} font-size="15" font-weight="600" fill="{ink}">LIBERO-10 success after 3,000 steps</text>',
        f'<text x="20" y="47" {font} font-size="12" fill="{ink2}">One row per training run. 100 seeded episodes each; bars are Wilson 95 % intervals.</text>',
    ]
    lx = 20
    for color, label in SERIES.values():
        s.append(f'<circle cx="{lx + 5}" cy="62" r="5" fill="{color}"/>')
        s.append(f'<text x="{lx + 15}" y="66" {font} font-size="12" fill="{ink2}">{label}</text>')
        lx += 30 + 7 * len(label)
    bottom = top + row_h * len(CHART_ROWS)
    for tick in (0, 0.25, 0.5, 0.75, 1.0):
        s.append(f'<line x1="{x(tick):.1f}" y1="{top}" x2="{x(tick):.1f}" y2="{bottom}" stroke="{grid}" stroke-width="1"/>')
        s.append(f'<text x="{x(tick):.1f}" y="{bottom + 18}" {font} font-size="11" fill="{muted}" text-anchor="middle">{round(100 * tick)}%</text>')
    for i, key in enumerate(CHART_ROWS):
        method, bk, train_gpu, _eval_gpu, seed, _weights, _steps, _path = RUNS[key]
        d = evals[key]
        k, n = d["successes"], d["valid_episodes"]
        lo, hi = wilson_ci(k, n)
        series_key = "a100" if train_gpu == "A100 40 GB" else ("24_k2" if "x2" in bk else "24_k1")
        color = SERIES[series_key][0]
        y = top + row_h * i + row_h / 2
        gpu = train_gpu.replace(" 24 GB", "").replace(" 40 GB", "")
        label = f"{method.replace(' stock fp32', '')} {bk} · {gpu} · seed {seed}"
        s.append(f'<text x="{left - 12}" y="{y + 4:.1f}" {font} font-size="12" fill="{ink}" text-anchor="end">{label}</text>')
        s.append(f'<line x1="{x(lo):.1f}" y1="{y:.1f}" x2="{x(hi):.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="2" stroke-linecap="round"/>')
        s.append(f'<circle cx="{x(k / n):.1f}" cy="{y:.1f}" r="5" fill="{color}" stroke="#fcfcfb" stroke-width="2"/>')
        s.append(f'<text x="{w - right + 12}" y="{y + 4:.1f}" {font} font-size="12" fill="{ink}">{k}/{n}</text>')
    s.append(f'<text x="20" y="{h - 8}" {font} font-size="11" fill="{muted}">Source: docs/RESULTS.md (scripts/make_readme_results.py). 4090/L4 and A100 runs were evaluated on different machines.</text>')
    s.append("</svg>")
    return "\n".join(s) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="exit 1 if the generated files are out of date")
    args = ap.parse_args(argv)

    evals = {key: _load(run[-1]) for key, run in RUNS.items()}
    for key, d in evals.items():
        if d.get("schema") != 2 or d.get("seed_base") != 20260 or not d.get("complete", True):
            raise SystemExit(f"{key}: {RUNS[key][-1]} is not a complete schema-2 eval with seed_base 20260")
    for suite, *_rest, path in OTHER_SUITE_RUNS:
        d = _load(path)
        if d.get("schema") != 2 or d.get("seed_base") != 20260 or not d.get("complete", True):
            raise SystemExit(f"{suite}: {path} is not a complete schema-2 eval with seed_base 20260")
    wanted = {OUT_MD: build_markdown(evals) + "\n", OUT_SVG: build_svg(evals)}
    stale = [p for p, text in wanted.items() if not p.exists() or p.read_text() != text]
    if args.check:
        for p in stale:
            print(f"out of date: {p.relative_to(ROOT)} (run scripts/make_readme_results.py)")
        return 1 if stale else 0
    for p, text in wanted.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        print(f"wrote {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
