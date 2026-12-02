# Experiment: when does the GPU beat the CPU?

| File | What it is |
|---|---|
| `gpu_offload_colab.ipynb` | Backup option: same experiment on Google Colab (T4 GPU runtime, Run all). |
| `benchmark.py` | Times CPU and GPU (H2D copy, compute, D2H copy, total) for 3 models x batch 1..256. Saves every repetition to CSV. |
| `analyze.py` | Medians, speedup, break-even batch size, LogCA fit, and 3 figures (PDF). |
| `results/prelim_mac_cpu.csv` | Preliminary CPU-only run on Wahiba's laptop (Intel i5-8279U, PyTorch 2.2.2). No GPU there. |
| `figures/prelim/` | Output of `analyze.py` on the preliminary run. |
| `results/results_colab.csv` | Main run (Dec 2) on Colab: Tesla T4 GPU + Intel Xeon 2.0 GHz CPU (PyTorch used 1 CPU thread), PyTorch 2.14.1+cu130. CPU and GPU, all points, none skipped. |
| `figures/colab/` | Output of `analyze.py` on the Colab run. |
| `results/lab_i7_cpu.csv` | CPU-only run (Dec 2) on the Linux lab PC: Intel i7-13700, 16 threads, PyTorch 2.15.0+cpu. Its GPU is AMD (no CUDA), so CPU only. |
| `figures/lab_i7_cpu/` | Output of `analyze.py` on the lab i7 run. |
| `combine.py` | Puts the lab i7 CPU times next to the Colab T4 GPU times (two different machines). Speedup, break-even, 1 figure. |
| `figures/i7_vs_t4/` | Output of `combine.py`. |

## Running on the computer-lab machine (main plan, about 20-30 min)
Needs a machine with an NVIDIA GPU. In a terminal on the lab machine:
```bash
nvidia-smi                      # 1. check there is an NVIDIA GPU; write down its name
git clone https://github.com/Wahibaty/gpu-offloading-paper.git
cd gpu-offloading-paper/experiment
pip install torch torchvision pandas matplotlib     # if not installed (pick the CUDA build from pytorch.org)
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # must say True
python benchmark.py --pretrained --reps 50 --cpu-reps 10 --out results/lab.csv
python analyze.py results/lab.csv --outdir figures/lab
```
Then `git add results figures && git commit -m "Lab GPU results" && git push`.
**Write down for the paper:** CPU model (`lscpu` on Linux, or Task Manager on Windows), GPU model, PCIe generation if known.
Close other programs while it runs; it affects the timings.
If the GPU has little memory, some big batches may print `GPU SKIPPED: out of memory`. That is fine: the run goes on, and the skipped points are listed in `results/lab.csv.skipped.txt` (say so in the paper).

## Running on Colab (backup, about 20 min)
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
