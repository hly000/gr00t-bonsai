#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Redraw the two README figures.

    python scripts/make_readme_figures.py

``docs/assets/fig1_hero_summary.png`` is drawn from the result files under ``results/`` (the same
files ``scripts/make_readme_results.py`` reads); ``docs/assets/architecture.png`` is a diagram with
no data in it except the measured bytes per parameter. Needs matplotlib.
"""

from __future__ import annotations

import json
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
BLUE = "#2a78d6"  # this repo
BLUE_WASH = "#cde2fb"
ORANGE = "#eb6834"  # stock
FROZEN = "#ecebe8"

R4090 = "results/rtx4090_24g"
MEM = {
    "stock_k1": ("results/falsify_07/step1/proof_24gb.json", "stock_nocap"),
    "repo_k1": (f"{R4090}/bench/bench_lowmem24_b32/bench_summary.json", None),
    "stock_k2": (f"{R4090}/a100_b0_k2/bench/bench_mn2_fp32_b32/bench_summary.json", None),
    "repo_k2": (f"{R4090}/bench/bench_lowmem24_mn2_ga2/bench_summary.json", None),
}
EVALS = {
    "stock_k1": [
        "results/falsify_07/eval/b0.json",
        f"{R4090}/a100_b0_seeds/eval_b0_seed100.json",
        f"{R4090}/a100_b0_seeds/eval_b0_seed200.json",
    ],
    "repo_k1": [f"{R4090}/seed{s}/lowmem24_b32/eval.json" for s in (42, 100, 200)],
    "stock_k2": [f"{R4090}/a100_b0_k2/train/mn2_fp32/eval.json"],
    "repo_k2": [f"{R4090}/mn2_ga2_seeds/mn2_ga2_seed{s}/lowmem24_mn2_ga2/eval.json" for s in (42, 100, 200)],
}
OPTIM_BENCH = f"{R4090}/optim_bench_4090.json"


def _load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def peak_memory(rel: str, mode: str | None) -> float:
    data = _load(rel)
    if mode is not None:
        data = next(r for r in data["runs"] if r["mode"] == mode)
    if data["status"] != "ok":
        raise ValueError(f"{rel}: {mode or data['mode']} did not finish ({data['status']})")
    return float(data["peak_gpu_mem_gb"])


def success_pct(rel: str) -> float:
    data = _load(rel)
    if data["total_episodes"] != 100:
        raise ValueError(f"{rel}: expected 100 episodes, got {data['total_episodes']}")
    return 100.0 * float(data["mean_success_rate"])


def rounded_bar(ax, x: float, width: float, height: float, color: str, radius_px: float = 5.0) -> None:
    """A bar that is square at the baseline and rounded at the data end (radius in pixels)."""
    to_px = ax.transData.transform
    (x0, y0), (x1, y1) = to_px((x - width / 2, 0.0)), to_px((x + width / 2, height))
    r = min(radius_px, (x1 - x0) / 2, max(y1 - y0, 0.0))
    k = 0.5523 * r  # cubic Bezier quarter circle
    verts = [
        (x0, y0), (x0, y1 - r), (x0, y1 - r + k), (x0 + r - k, y1), (x0 + r, y1),
        (x1 - r, y1), (x1 - r + k, y1), (x1, y1 - r + k), (x1, y1 - r), (x1, y0), (x0, y0),
    ]  # fmt: skip
    codes = [
        MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.LINETO, MplPath.CLOSEPOLY,
    ]  # fmt: skip
    ax.add_patch(PathPatch(MplPath(verts, codes), transform=None, facecolor=color, edgecolor="none", zorder=3))


def style_axis(ax, ymax: float, ticks: list[int], title: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_xlim(-0.62, 1.62)
    ax.set_ylim(0, ymax)
    ax.set_yticks(ticks)
    ax.tick_params(axis="y", length=0, labelsize=11, labelcolor=INK_2, pad=6)
    ax.tick_params(axis="x", length=0, labelsize=12, labelcolor=INK, pad=8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["1 noise draw (K=1)", "2 noise draws (K=2)"])
    ax.yaxis.grid(True, color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK_2)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=14, fontweight="bold")


def draw_hero(out: Path) -> None:
    mem = {k: peak_memory(*v) for k, v in MEM.items()}
    seeds = {k: [success_pct(p) for p in paths] for k, paths in EVALS.items()}

    fig = plt.figure(figsize=(11.6, 5.3), dpi=200, facecolor=SURFACE)
    ax_mem = fig.add_axes([0.055, 0.25, 0.42, 0.56])
    ax_acc = fig.add_axes([0.555, 0.25, 0.42, 0.56])
    style_axis(ax_mem, 44, [0, 10, 20, 30, 40], "Peak GPU memory at 32 frames per step (GiB)")
    style_axis(ax_acc, 100, [0, 20, 40, 60, 80, 100], "LIBERO-10 success after 3,000 steps (%)")
    fig.canvas.draw()  # freeze the layout so pixel-space bar corners line up

    width, offset = 0.3, 0.165
    slots = [("stock", -offset, ORANGE), ("repo", offset, BLUE)]

    for group, k in enumerate(("k1", "k2")):
        for name, dx, color in slots:
            value = mem[f"{name}_{k}"]
            rounded_bar(ax_mem, group + dx, width, value, color)
            ax_mem.text(group + dx, value + 0.9, f"{value:.1f}", ha="center", va="bottom", fontsize=12, color=INK)
    ax_mem.axhline(24, color=INK_2, linewidth=1.2, zorder=4)
    ax_mem.text(1.6, 24.7, "24 GB card", ha="right", va="bottom", fontsize=11, color=INK_2)

    for group, k in enumerate(("k1", "k2")):
        for name, dx, color in slots:
            runs = seeds[f"{name}_{k}"]
            mean = statistics.fmean(runs)
            rounded_bar(ax_acc, group + dx, width, mean, color)
            jitter = [0.0] if len(runs) == 1 else [-0.075, 0.0, 0.075]
            ax_acc.scatter(
                [group + dx + j for j in jitter], runs, s=62, color=color, edgecolors=SURFACE, linewidths=1.8, zorder=5
            )
            top = max(runs + [mean])
            ax_acc.text(group + dx, top + 3.2, f"{mean:.1f}", ha="center", va="bottom", fontsize=12, color=INK)
            if len(runs) == 1:
                ax_acc.text(group + dx, top + 9.6, "1 seed", ha="center", va="bottom", fontsize=10, color=INK_2)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=ORANGE, edgecolor="none"),
        plt.Rectangle((0, 0), 1, 1, facecolor=BLUE, edgecolor="none"),
    ]
    fig.legend(
        handles,
        ["Stock fp32 AdamW, on an A100 40 GB", "This repo, on an RTX 4090 24 GB"],
        loc="upper left", bbox_to_anchor=(0.05, 0.995), ncol=2, frameon=False, fontsize=12,
        labelcolor=INK, handlelength=1.1, handleheight=1.0, columnspacing=2.4,
    )  # fmt: skip
    fig.text(
        0.055, 0.075,
        "Memory: 30-step probes. At K=2, stock runs 32 frames x 2 in one pass and this repo runs 16 x 2 accumulated twice.\n"
        "Success: bars are the mean over training seeds, dots are single seeds of 100 episodes each. "
        "Each arm was evaluated on the GPU it was trained on.",
        ha="left", va="center", fontsize=10.5, color=INK_2, linespacing=1.5,
    )  # fmt: skip
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def _box(ax, x: float, y: float, w: float, h: float, title: str, lines: list[str], fill: str, edge: str) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.16", facecolor=fill, edgecolor=edge, linewidth=1.6, zorder=2
        )
    )  # fmt: skip
    cy = y + h / 2
    n = len(lines)
    ax.text(x + w / 2, cy + 0.24 * n, title, ha="center", va="center", fontsize=14, fontweight="bold", color=INK, zorder=3)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, cy + 0.24 * n - 0.46 * (i + 1), line, ha="center", va="center", fontsize=11.5, color=INK_2, zorder=3)


def _badge(ax, x: float, y: float, label: str, hollow: bool = False) -> None:
    ax.add_patch(
        Circle((x, y), 0.24, facecolor=SURFACE if hollow else ORANGE, edgecolor=ORANGE if hollow else SURFACE, linewidth=1.8, zorder=6)
    )  # fmt: skip
    ax.text(x, y - 0.01, label, ha="center", va="center", fontsize=11.5, fontweight="bold", color=ORANGE if hollow else "white", zorder=7)


def _arrow(ax, points: list[tuple[float, float]], color: str = INK, dashed: bool = False) -> None:
    style = (0, (5, 3)) if dashed else "solid"
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, linewidth=1.6, linestyle=style, solid_capstyle="round", zorder=1)
    ax.add_patch(
        FancyArrowPatch(
            points[-2], points[-1], arrowstyle="-|>", mutation_scale=16, color=color, linewidth=1.6,
            linestyle=style, shrinkA=0, shrinkB=0, zorder=1,
        )
    )  # fmt: skip


def draw_architecture(out: Path) -> None:
    bpp = _load(OPTIM_BENCH)["results"]["lowmem_int8"]["with_grad_bytes_per_param"]

    fig = plt.figure(figsize=(12.4, 6.3), dpi=200, facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 17.2)
    ax.set_ylim(0, 8.74)
    ax.set_aspect("equal")
    ax.axis("off")

    top, bottom = 5.75, 2.95
    _box(ax, 0.4, top, 2.7, 1.9, "Dataset", ["Lance or", "LeRobot v2.1"], SURFACE, INK)
    _box(ax, 4.55, top, 3.6, 1.9, "VLM backbone", ["Cosmos-Reason2-2B", "frozen"], FROZEN, INK)
    _box(ax, 9.75, top, 3.9, 1.9, "Action head", ["projector + DiT", "1.62B trainable"], BLUE_WASH, BLUE)
    _box(ax, 14.75, top, 2.05, 1.9, "Loss", ["flow", "matching"], SURFACE, INK)
    _box(ax, 4.55, bottom, 3.6, 1.6, "Noised actions", ["state, action, (t, ε)"], SURFACE, INK)
    _box(ax, 10.9, bottom, 3.6, 1.6, "LowMemAdamW", ["bf16 weights, 8-bit moments"], BLUE_WASH, BLUE)

    mid = top + 0.95
    _arrow(ax, [(3.1, mid), (4.55, mid)])
    ax.text(3.83, mid + 0.2, "images,\ntext", ha="center", va="bottom", fontsize=11, color=INK_2, linespacing=1.2)
    _arrow(ax, [(8.15, mid), (9.75, mid)])
    ax.text(8.95, mid + 0.2, "VL\nfeatures", ha="center", va="bottom", fontsize=11, color=INK_2, linespacing=1.2)
    _arrow(ax, [(13.65, mid), (14.75, mid)])
    _arrow(ax, [(1.75, top), (1.75, bottom + 0.8), (4.55, bottom + 0.8)])
    _arrow(ax, [(8.15, bottom + 0.8), (10.3, bottom + 0.8), (10.3, top)])
    _arrow(ax, [(15.78, top), (15.78, bottom + 0.8), (14.5, bottom + 0.8)], color=BLUE, dashed=True)
    ax.text(15.6, 5.15, "gradients", ha="right", va="center", fontsize=11, color=INK_2)
    _arrow(ax, [(12.7, bottom + 1.6), (12.7, top)], color=BLUE, dashed=True)
    ax.text(12.52, 5.15, "update", ha="right", va="center", fontsize=11, color=INK_2)

    _badge(ax, 3.1, top + 1.9, "1")
    _badge(ax, 8.15, top + 1.9, "2")
    _badge(ax, 8.15, bottom + 1.6, "3")
    _badge(ax, 14.5, bottom + 1.6, "4")
    _badge(ax, 13.65, top + 1.9, "5", hollow=True)

    notes = [
        ("1", False, 0.65, 1.95, "Lance streaming; resume restores the data order"),
        ("2", False, 0.65, 1.3, "Frozen VLM, cast to bf16"),
        ("3", False, 0.65, 0.65, "K (t, ε) draws per frame on shared VL features"),
        ("4", False, 8.6, 1.95, f"16 → {bpp:.2f} bytes/param for weights, gradients and state"),
        ("5", True, 8.6, 1.3, "Optional DiT activation checkpointing,"),
    ]
    for label, hollow, x, y, text in notes:
        _badge(ax, x, y, label, hollow=hollow)
        ax.text(x + 0.45, y, text, ha="left", va="center", fontsize=12.5, color=INK)
    ax.text(9.05, 0.72, "off in the published runs", ha="left", va="center", fontsize=12.5, color=INK)

    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    draw_hero(ASSETS / "fig1_hero_summary.png")
    draw_architecture(ASSETS / "architecture.png")
    print(f"wrote {ASSETS / 'fig1_hero_summary.png'}\nwrote {ASSETS / 'architecture.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
