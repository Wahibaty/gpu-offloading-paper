# Experiment: when does the GPU beat the CPU?

| File | What it is |
|---|---|
| `gpu_offload_colab.ipynb` | **Start here.** Open in Google Colab, pick a T4 GPU runtime, Run all. Downloads `results.zip` at the end. |
| `benchmark.py` | Times CPU and GPU (H2D copy, compute, D2H copy, total) for 3 models x batch 1..256. Saves every repetition to CSV. |
| `analyze.py` | Medians, speedup, break-even batch size, LogCA fit, and 3 figures (PDF). |
| `results/prelim_mac_cpu.csv` | Preliminary CPU-only run on Wahiba's laptop (Intel i5-8279U, PyTorch 2.2.2). No GPU there. |
| `figures/prelim/` | Output of `analyze.py` on the preliminary run. |

## Running on Colab (about 20 min)
1. Go to https://colab.research.google.com -> File -> Upload notebook -> `gpu_offload_colab.ipynb`.
2. Runtime -> Change runtime type -> **T4 GPU** -> Save.
3. Runtime -> Run all. When it finishes, `results.zip` downloads.
4. Unzip into `experiment/results/` and `experiment/figures/colab/`, commit, push.

## Running locally (CPU only)
```bash
pip install torch torchvision pandas matplotlib
python benchmark.py --reps 10 --out results/my_run.csv
python analyze.py results/my_run.csv --outdir figures/my_run
```

## What the code measures (simple version)
- **CPU time**: how long `model(x)` takes on the CPU.
- **H2D**: copy images CPU -> GPU. **compute**: `model(x)` on GPU. **D2H**: copy answers back.
- **GPU total**: wall-clock from before the copy-in to after the copy-out (includes Python overhead).
- **speedup** = CPU time / GPU total. Above 1 = GPU wins. **break-even g1** = batch where speedup = 1.
