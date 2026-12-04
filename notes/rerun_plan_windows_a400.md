# Optional rerun on the Windows lab PC (i7-14700 + NVIDIA RTX A400 4 GB)

**Status (Dec 4, later):** tried on the Architecture Lab Windows PC. CUDA is turned off for the RTX A400 by the lab settings (NVIDIA Control Panel "CUDA - GPUs" resets to None), so no GPU run was possible. This plan applies only if lab IT turns CUDA on.

Written Dec 4. Nothing here has been run yet. No results below; only the plan.

## 1. Do we need it?
**No.** The current results are enough for a complete paper:
- The research question is answered: measured g1 is about 1 for MobileNetV3-Small and below 1 for both ResNets (T4 vs i7).
- The two-machine setup is a clear, honest limitation, and the paper states it (Setup + Limitations).
- The paper also has a real same-machine comparison (Colab Xeon 1 thread vs T4). It gives the **same direction** of answer (GPU faster at batch 1 for every model), only with bigger speedups.
- The GPU side (copies + compute + overhead) was measured on one real machine, so the breakdown figure and the "overhead, not copies" finding do not depend on the two-machine issue at all.
- What the two-machine setup cannot tell us: the exact speedup numbers for one real PC. The T4 total time includes the time for the slow Colab CPU to launch GPU work; a faster host would probably make GPU time smaller (not measured).

So the rerun would make the comparison **stronger**, not fix a broken one.

## 2. If you rerun: what is necessary
### Which runs
- **Necessary:** one run with all 3 models and all 9 batch sizes (1-256), CPU and GPU in the **same command** on the same PC. The script does both, so the CPU and GPU use the same machine and the same PyTorch.
  - Why all batch sizes: the break-even only needs batches 1-32, but the LogCA fit, Table 1 (batch 256 row), the time-per-image result (H3) and the LogCA large-batch check all use the big batches. The CPU part on an i7 takes only a few minutes, so there is no reason to cut it.
  - If you are really short on time: `--batches 1 2 4 8 16 32` still answers g1, but then Table 1's batch-256 row, H3 and the LogCA large-batch check must stay on the T4 data.
- Same settings as before: `--pretrained --reps 50 --cpu-reps 10` (10 warm-up, 3 on CPU for batch 64+).

### Code changes
- **None needed.** Use the current `benchmark.py` (it has the out-of-memory skip, which a 4 GB GPU may need for ResNet-50 at batch 128/256). Do **not** use the Colab notebook: it has the older code.
- `analyze.py` already handles a same-machine CSV (no `combine.py` needed).

### Setup steps (Windows)
1. `nvidia-smi` -> write down GPU name, driver version, memory. `nvidia-smi -q` -> write down "PCIe Generation" (Current / Max) and "Link Width".
2. Install the CUDA build of PyTorch (pick the command for Windows + pip + CUDA on pytorch.org), plus `pandas matplotlib`.
3. `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.get_num_threads())"` -> must say True and RTX A400.
4. Close every other program (the A400 also drives the screen; other apps use its memory and time).
5. `python benchmark.py --pretrained --reps 50 --cpu-reps 10 --out results/a400_same_machine.csv`
6. `python analyze.py results/a400_same_machine.csv --outdir figures/a400`
7. Commit `results/` and `figures/a400/` (and the `.skipped.txt` file if there is one).
- Keep the default CPU thread count (same rule as the i7-13700 run). Write down the number it prints.

### Things to say in the paper about this PC
- Points skipped for out-of-memory (from the `.skipped.txt` file).
- The A400 is a small workstation GPU and also drives the display.
- Windows GPU drivers can add launch time compared to Linux. If the overhead `o` comes out bigger than on the T4, this may be one reason (do not claim it as measured).

## 3. Analysis updates after a rerun
- **LogCA:** yes, refit. `analyze.py` writes the new `figures/a400/logca_fit.csv` (c, o, l, A, predicted g1). Update the numbers in Table 1, the "LogCA fit" paragraph, and the large-batch check c/(l + c/A) vs the measured batch-256 speedup (compute it from the new fit).
- **Measured g1:** from the new `summary.csv` / `logca_fit.csv` (column `g1_measured`). It may now be above 1 for MobileNet (the A400 is weaker than the T4). Report whatever comes out.
- **Roofline:** the paper has no numeric roofline, only words. Only recheck: (a) does GPU time per image still become flat at big batches, (b) the copy speed in GB/s (new H2D at batch 256 / bytes), (c) the "PCIe as an extra roof" sentence still fits.

## 4. Paper parts to update after a rerun
| Part | Change |
|---|---|
| Setup: Hardware, Software | Main comparison = same Windows PC (CPU, GPU, PyTorch version, PCIe gen, threads). Keep T4/i7 as a second comparison or remove it. |
| Table 1 | New main numbers from `figures/a400/summary.csv` + `logca_fit.csv`. Brackets could become "T4 vs i7-13700". |
| Figure speedup | Use `figures/a400/speedup.pdf` (or a new combined plot if you keep the T4 too). |
| Figure breakdown | Use `figures/a400/gpu_breakdown.pdf`. |
| Results paragraphs | Every number (speedups, copy shares, copy speed, time per image, LogCA o/l/A/g1). |
| Discussion | Hypotheses check, overhead vs copies, LogCA paragraph, Limitations (remove "two machines"; add out-of-memory skips if any). |
| Abstract, Introduction (last paragraph), Conclusion | Machine names and the headline numbers. |
| AI statement + PROJECT_LOG | Add the rerun. |

## 5. Optional extras (only if there is time after the necessary run)
- **Keep the T4 results as a second GPU.** Two GPUs (small A400 vs T4) make a nice extra point about how the GPU changes g1. Cheap: the data already exists.
- **Pinned memory:** `python benchmark.py --pretrained --reps 50 --cpu-reps 10 --pinned --out results/a400_pinned.csv`, then `analyze.py` on it. Doubles the run time (CPU part runs again). Shows how much faster copies change g1 (was future work).
- **Second CPU-thread setting** (e.g. `--threads 8`, only performance cores): shows how much the CPU choice matters on one machine. Only if curious.
