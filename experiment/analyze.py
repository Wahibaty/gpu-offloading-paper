"""
Turn the raw CSV from benchmark.py into tables and figures.

What it computes (per model and batch size, using the MEDIAN of the repetitions):
  * CPU time, GPU total time, and the GPU parts (H2D copy, compute, D2H copy)
  * speedup = CPU time / GPU total time   (>1 means the GPU wins)
  * transfer share = (H2D + D2H) / GPU total
  * break-even batch size g1 = where speedup crosses 1 (measured, by interpolation)
  * a simple LogCA-style fit:
        CPU:  T0(g) = c * g                       (work grows with batch size g)
        GPU:  T1(g) = o + (l + c/A) * g           (fixed overhead o, per-image copy l, faster compute c/A)
    from which LogCA predicts g1 = o / (c - l - c/A)

GPU points that were skipped because they did not fit in GPU memory have no GPU
rows; they show up as empty GPU columns and are left out of the break-even and the fit.

Usage:
  python analyze.py results_colab.csv --outdir figures
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def summarize(df):
    med = (df.groupby(["model", "batch", "device"])
             [["h2d_ms", "compute_ms", "d2h_ms", "total_ms"]].median().reset_index())
    cpu = med[med.device == "cpu"].set_index(["model", "batch"])
    gpu = med[med.device == "gpu"].set_index(["model", "batch"])
    s = pd.DataFrame({"cpu_ms": cpu.total_ms})
    if len(gpu):
        s["gpu_total_ms"] = gpu.total_ms
        s["gpu_h2d_ms"] = gpu.h2d_ms
        s["gpu_compute_ms"] = gpu.compute_ms
        s["gpu_d2h_ms"] = gpu.d2h_ms
        s["speedup"] = s.cpu_ms / s.gpu_total_ms
        s["transfer_share"] = (s.gpu_h2d_ms + s.gpu_d2h_ms) / s.gpu_total_ms
        s["overhead_share"] = 1 - s.gpu_compute_ms / s.gpu_total_ms  # everything that is not GPU compute
    s["cpu_ms_per_img"] = s.cpu_ms / s.index.get_level_values("batch")
    return s.reset_index()


def measured_break_even(sub):
    """Smallest batch where speedup >= 1, interpolated on log2(batch)."""
    sub = sub.dropna(subset=["speedup"])
    if sub.empty:
        return "no GPU data"
    b, sp = sub.batch.values, sub.speedup.values
    if sp[0] >= 1:
        return f"<= {b[0]}"
    for i in range(1, len(b)):
        if sp[i] >= 1 > sp[i - 1]:
            x0, x1 = np.log2(b[i - 1]), np.log2(b[i])
            t = (1 - sp[i - 1]) / (sp[i] - sp[i - 1])
            return f"{2 ** (x0 + t * (x1 - x0)):.1f}"
    return f"> {b[-1]}"


def logca_fit(sub):
    sub = sub.dropna(subset=["gpu_total_ms"])
    if len(sub) < 2:
        return dict(c_ms_per_img=np.nan, o_ms=np.nan, l_ms_per_img=np.nan, A=np.nan, g1_pred=np.nan)
    g = sub.batch.values.astype(float)
    c = np.sum(g * sub.cpu_ms) / np.sum(g * g)                 # CPU: slope through origin
    slope_gpu, o = np.polyfit(g, sub.gpu_total_ms, 1)          # GPU: o + slope * g
    l = np.polyfit(g, sub.gpu_h2d_ms + sub.gpu_d2h_ms, 1)[0]   # per-image copy cost
    comp_slope = max(slope_gpu - l, 1e-12)
    A = c / comp_slope
    g1 = o / (c - slope_gpu) if c > slope_gpu else float("inf")
    return dict(c_ms_per_img=c, o_ms=o, l_ms_per_img=l, A=A, g1_pred=g1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--outdir", default="figures")
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    df = pd.read_csv(a.csv)
    s = summarize(df)
    s.to_csv(os.path.join(a.outdir, "summary.csv"), index=False)
    print(s.round(3).to_string(index=False))
    has_gpu = "speedup" in s

    models = list(dict.fromkeys(s.model))
    # Figure 1: time per image vs batch size
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for m in models:
        sub = s[s.model == m]
        line, = ax.plot(sub.batch, sub.cpu_ms_per_img, "o-", label=f"{m} CPU", ms=3)
        if has_gpu:
            ax.plot(sub.batch, sub.gpu_total_ms / sub.batch, "s--", color=line.get_color(),
                    label=f"{m} GPU", ms=3)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("batch size"); ax.set_ylabel("time per image (ms)")
    ax.legend(fontsize=5); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "time_per_image.pdf"))

    if not has_gpu:
        print("No GPU rows: only the CPU figure was made.")
        return

    # Figure 2: speedup vs batch size
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for m in models:
        sub = s[s.model == m]
        ax.plot(sub.batch, sub.speedup, "o-", label=m, ms=3)
    ax.axhline(1, color="k", lw=.8, ls=":")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("batch size"); ax.set_ylabel("speedup (CPU / GPU total)")
    ax.legend(fontsize=6); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "speedup.pdf"))

    # Figure 3: GPU time breakdown for each model (stacked bars)
    fig, axes = plt.subplots(1, len(models), figsize=(7, 2.3), sharey=False)
    for ax, m in zip(np.atleast_1d(axes), models):
        sub = s[s.model == m].dropna(subset=["gpu_total_ms"])
        x = np.arange(len(sub))
        other = (sub.gpu_total_ms - sub.gpu_h2d_ms - sub.gpu_compute_ms - sub.gpu_d2h_ms).clip(lower=0)
        parts = [("H2D copy", sub.gpu_h2d_ms), ("compute", sub.gpu_compute_ms),
                 ("D2H copy", sub.gpu_d2h_ms), ("other (sync, Python)", other)]
        bottom = np.zeros(len(sub))
        for lab, v in parts:
            ax.bar(x, v / sub.gpu_total_ms * 100, bottom=bottom, label=lab)
            bottom += (v / sub.gpu_total_ms * 100).values
        ax.set_xticks(x); ax.set_xticklabels(sub.batch, fontsize=6)
        ax.set_title(m, fontsize=8); ax.set_xlabel("batch size", fontsize=7)
    np.atleast_1d(axes)[0].set_ylabel("% of GPU total time")
    np.atleast_1d(axes)[-1].legend(fontsize=5)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "gpu_breakdown.pdf"))

    # Table: break-even and LogCA fit
    rows = []
    for m in models:
        sub = s[s.model == m].sort_values("batch")
        rows.append(dict(model=m, g1_measured=measured_break_even(sub), **logca_fit(sub)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.outdir, "logca_fit.csv"), index=False)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
