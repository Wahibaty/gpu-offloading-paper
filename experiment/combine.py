"""
Compare a strong CPU (lab i7) against the Colab T4 GPU.

The CPU and GPU numbers come from DIFFERENT machines, so this is a
"what if the host CPU were an i7-13700" scenario, not one real system.
Say this clearly in the paper.

Usage:
  python combine.py results/lab_i7_cpu.csv results/results_colab.csv --outdir figures/i7_vs_t4
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from analyze import measured_break_even


def medians(path, device):
    df = pd.read_csv(path)
    df = df[df.device == device]
    return df.groupby(["model", "batch"])[["h2d_ms", "compute_ms", "d2h_ms", "total_ms"]].median()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cpu_csv")
    p.add_argument("gpu_csv")
    p.add_argument("--outdir", default="figures/i7_vs_t4")
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    cpu_strong = medians(a.cpu_csv, "cpu").total_ms
    cpu_colab = medians(a.gpu_csv, "cpu").total_ms
    gpu = medians(a.gpu_csv, "gpu")
    s = pd.DataFrame({"cpu_i7_ms": cpu_strong, "cpu_colab_ms": cpu_colab,
                      "gpu_total_ms": gpu.total_ms,
                      "gpu_transfer_ms": gpu.h2d_ms + gpu.d2h_ms}).reset_index()
    s["speedup"] = s.cpu_i7_ms / s.gpu_total_ms              # >1 means the T4 beats the i7
    s["speedup_colab_cpu"] = s.cpu_colab_ms / s.gpu_total_ms
    s.to_csv(os.path.join(a.outdir, "summary_i7_vs_t4.csv"), index=False)
    print(s.round(3).to_string(index=False))

    rows = [dict(model=m, g1_vs_i7=measured_break_even(sub.sort_values("batch")))
            for m, sub in s.groupby("model", sort=False)]
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.outdir, "break_even_i7_vs_t4.csv"), index=False)
    print(t.to_string(index=False))

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for m, sub in s.groupby("model", sort=False):
        line, = ax.plot(sub.batch, sub.speedup, "o-", label=f"{m} (i7 CPU)", ms=3)
        ax.plot(sub.batch, sub.speedup_colab_cpu, "x:", color=line.get_color(),
                label=f"{m} (Colab CPU)", ms=3)
    ax.axhline(1, color="k", lw=.8, ls=":")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("batch size"); ax.set_ylabel("speedup (CPU / T4 total)")
    ax.legend(fontsize=5); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "speedup_i7_vs_t4.pdf"))


if __name__ == "__main__":
    main()
