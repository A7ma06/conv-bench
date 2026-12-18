"""Turn results/*.csv into the three figures used in the README.

    python3 scripts/plot_results.py results
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical slots (fixed order), text inks and surface.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "legend.frameon": False,
})

LAYERS = ["conv1_7x7_s2", "res2_3x3", "res3_3x3", "res4_3x3", "res5_3x3"]
VARIANTS = [
    ("naive", "Naive loops"),
    ("reordered", "Reordered (vectorised)"),
    ("im2col+blocked", "im2col + blocked GEMM"),
    ("im2col+packed_avx2", "im2col + packed AVX2 (1T)"),
    ("im2col+packed_avx2_omp", "im2col + packed AVX2 (2T)"),
]


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "results"
    res = load(os.path.join(d, "results.csv"))
    mach = load(os.path.join(d, "machine.csv"))
    blas = load(os.path.join(d, "openblas.csv")) if os.path.exists(os.path.join(d, "openblas.csv")) else []

    g = {(r["layer"], r["variant"]): r for r in res}

    # 1) Throughput ladder per layer (log scale: the range is ~75x).
    fig, ax = plt.subplots(figsize=(9, 4.6))
    width = 0.16
    for i, (v, label) in enumerate(VARIANTS):
        xs = [j + (i - 2) * (width + 0.01) for j in range(len(LAYERS))]
        ys = [float(g[(l, v)]["gflops"]) for l in LAYERS]
        ax.bar(xs, ys, width, color=SERIES[i], label=label, edgecolor=SURFACE, linewidth=1)
        if v in ("naive", "im2col+packed_avx2_omp"):
            for x, y in zip(xs, ys):
                ax.text(x, y * 1.08, f"{y:.0f}", ha="center", va="bottom", fontsize=7.5, color=TEXT2)
    ax.set_yscale("log")
    ax.set_xticks(range(len(LAYERS)))
    ax.set_xticklabels(LAYERS)
    ax.set_ylabel("GFLOP/s (log scale)")
    ax.set_title("Conv2d throughput by implementation (fp32, batch 1, end-to-end incl. im2col)",
                 loc="left", fontsize=11, color=TEXT)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.1), fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "throughput.png"), dpi=160)
    plt.close(fig)

    # 2) Roofline: measured ceilings + where each layer lands.
    peak = {int(m["threads"]): float(m["peak_gflops"]) for m in mach}
    bw = {int(m["threads"]): float(m["bandwidth_gbs"]) for m in mach}
    T = max(peak)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    xs = [10 ** (k / 20) for k in range(-20, 61)]  # 0.1 .. 1000 FLOP/B
    for t, style, name in ((1, ":", "1 thread"), (T, "-", f"{T} threads")):
        ax.plot(xs, [min(peak[t], bw[t] * x) for x in xs], style, color=TEXT2, linewidth=1.5)
        above = t != 1
        ax.text(11, peak[t] * (1.07 if above else 0.93), f"AVX2 FMA peak, {name}: {peak[t]:.0f} GFLOP/s",
                ha="left", va="bottom" if above else "top", fontsize=8, color=TEXT2)
    ax.text(0.35, bw[T] * 0.35 * 1.9, f"DRAM triad {bw[T]:.0f} GB/s", rotation=33, fontsize=8, color=TEXT2)
    for i, (v, label) in enumerate([("naive", "Naive"), ("im2col+packed_avx2", "Packed AVX2, 1T"),
                                    ("im2col+packed_avx2_omp", f"Packed AVX2, {T}T")]):
        pts = [(float(g[(l, v)]["arith_intensity"]), float(g[(l, v)]["gflops"])) for l in LAYERS]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=46, color=SERIES[[0, 3, 4][i]],
                   edgecolor=SURFACE, linewidth=2, zorder=3, label=label)
    for l in LAYERS:
        x, y = float(g[(l, "im2col+packed_avx2_omp")]["arith_intensity"]), float(g[(l, "im2col+packed_avx2_omp")]["gflops"])
        off = {"conv1": (7, -11), "res3": (7, 4), "res5": (7, 4)}.get(l.split("_")[0], (7, -3))
        ax.annotate(l.split("_")[0], (x, y), xytext=off, textcoords="offset points", fontsize=7.5, color=TEXT2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.1, 1000); ax.set_ylim(1, 400)
    ax.set_xlabel("Arithmetic intensity (FLOP per byte of compulsory traffic)")
    ax.set_ylabel("GFLOP/s")
    ax.set_title("Roofline: every layer is compute-bound; gap to peak is the kernel's",
                 loc="left", fontsize=11, color=TEXT)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "roofline.png"), dpi=160)
    plt.close(fig)

    # 3) GEMM-only vs OpenBLAS on identical shapes, 1 thread and all threads.
    if blas:
        b = {(r["layer"], int(r["threads"])): float(r["gflops"]) for r in blas}
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
        for ax, (t, ours) in zip(axes, ((1, "gemm_only_packed_avx2"), (T, "gemm_only_packed_avx2_omp"))):
            x = range(len(LAYERS))
            o = [float(g[(l, ours)]["gflops"]) for l in LAYERS]
            r = [b.get((l, t), 0) for l in LAYERS]
            ax.bar([i - 0.19 for i in x], o, 0.36, color=SERIES[0], label="This project", edgecolor=SURFACE)
            ax.bar([i + 0.19 for i in x], r, 0.36, color=SERIES[1], label="OpenBLAS (Haswell kernel)", edgecolor=SURFACE)
            for i in x:
                ax.text(i - 0.19, o[i] + 2, f"{100 * o[i] / r[i]:.0f}%", ha="center", va="bottom", fontsize=7.5, color=TEXT2)
            ax.axhline(peak[t], color=TEXT2, linestyle=":", linewidth=1)
            ax.text(4.45, peak[t] + 3, "FMA peak", ha="right", fontsize=7.5, color=TEXT2)
            ax.set_xticks(list(x)); ax.set_xticklabels([l.split("_")[0] for l in LAYERS])
            ax.set_title(f"{t} thread{'s' if t > 1 else ''}", loc="left", fontsize=10, color=TEXT)
            ax.grid(axis="x", visible=False)
        axes[0].set_ylabel("SGEMM GFLOP/s")
        axes[0].legend(loc="upper left", fontsize=8.5)
        fig.suptitle("GEMM-only vs OpenBLAS on the same im2col shapes (label = % of OpenBLAS)",
                     x=0.01, ha="left", fontsize=11, color=TEXT)
        fig.tight_layout()
        fig.savefig(os.path.join(d, "vs_openblas.png"), dpi=160)
        plt.close(fig)
    print("wrote figures to", d)


if __name__ == "__main__":
    main()
