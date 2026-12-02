# Notes for the final results (Dec 2)

Bullet notes only. Write the paper text in your own words (course AI rule).
All numbers come from the Dec 2 runs:
`experiment/results/results_colab.csv`, `experiment/results/lab_i7_cpu.csv`,
`experiment/figures/i7_vs_t4/summary_i7_vs_t4.csv`.

## 1. What changed in the Setup
- The lab PC has an AMD GPU, so no CUDA. We could not run the GPU part there.
- GPU runs: Google Colab, NVIDIA Tesla T4 (15 GB).
  - Same Colab machine also gave CPU times: Intel Xeon 2.0 GHz, but PyTorch used only **1 CPU thread**.
  - PyTorch 2.14.1 (CUDA build).
- Strong-CPU runs: Linux lab PC, Intel Core i7-13700, 16 threads, PyTorch 2.15.0 (CPU build).
- So the main comparison (i7 vs T4) uses **two different machines** and two PyTorch versions.
  - The old Setup text says "same lab machine ... fair" — this is not true anymore. Change it.
  - Say this is a "what if the computer had a strong CPU and a T4 GPU" case.
- Same settings as planned: 10 warm-up runs (3 on CPU for batch 64+), 50 timed GPU runs, 10 timed CPU runs, median.
- All 27 points (3 models x 9 batch sizes) worked. Nothing ran out of GPU memory.
- PCIe generation of the Colab T4: not known (to verify, or say "not known").

## 2. Main result (Table 1, Figure: speedup)
- The GPU is faster at **every** batch size, even batch 1, for all three models.
- Against the i7 CPU, at batch 1:
  - MobileNetV3-Small: almost the same time. CPU 5.30 ms, GPU 5.12 ms total. Speedup 1.04.
  - ResNet-18: GPU 2.5x faster.
  - ResNet-50: GPU 3.1x faster.
- At batch 256 against the i7: 6.7x, 9.8x, 10.3x.
- Against the Colab CPU (1 thread) the GPU looks much better: 16x to 66x.
  - Lesson: the answer depends a lot on which CPU you compare with.

## 3. Break-even g1 (LogCA)
- Measured g1 (vs i7): about 1 for MobileNetV3-Small, below 1 for both ResNets.
  - We wrote in the hypotheses that "g1 below one image" is still a useful result. This is that case.
- LogCA fit (vs i7) predicts g1 = 2.1 (MobileNet), 0.22 (ResNet-18), 0.09 (ResNet-50).
  - Same order as measured: the smaller the model, the bigger g1.
  - For MobileNet, LogCA says about 2 but we measured about 1.
  - Possible reason: LogCA says CPU time = c x g (a straight line). But the i7 time per image is not constant:
    MobileNet goes 5.30 ms (batch 1) -> 0.93 ms (batch 16) -> 2.17 ms (batch 256).
    So one straight line does not fit all batch sizes well.
- Fitted overhead o: 3.6 ms (MobileNet), 1.8 ms (ResNet-18), 2.6 ms (ResNet-50).
- Fitted copy cost l: about 0.13 ms per image for all three models (same image size).
- Fitted A (how much faster the GPU computes than the i7): about 11x for all three.

## 4. Hypotheses check
- **H1 (small batches: copies + overhead are a big part, GPU barely faster):**
  - True for MobileNetV3-Small only (1.04x at batch 1).
  - Copies are small at batch 1 (4-9% of GPU time). So the problem is not the copy.
  - For MobileNet, the "compute" time stays about 5 ms from batch 1 to batch 16 (4.81 -> 5.82 ms).
    The work grows 16x but the time almost does not grow. So most of this time is fixed overhead
    (starting many small GPU steps from Python), not real compute. This fits Fernandez et al. (framework tax).
  - Note: our CUDA timers put this launch overhead inside "compute", so Figure (breakdown) shows it as compute.
- **H2 (smaller model -> bigger g1):** supported. MobileNet has the biggest g1 and the smallest speedup.
- **H3 (GPU time per image goes down, then stops):** supported.
  - MobileNet: 5.12 -> 0.32 ms per image, flat from batch 64.
  - ResNet-18: 2.83 -> about 0.95 ms per image, flat from batch 16-32.
  - ResNet-50: 7.19 -> about 3.1 ms per image, flat from batch 16-32.

## 5. Copy time (Gregg & Hazelwood point)
- Share of GPU time used for copies (H2D + D2H):
  - MobileNet: 5% at batch 1 -> 40% at batch 256.
  - ResNet-18: 9% -> 14%.
  - ResNet-50: about 4% at all sizes.
- So copies matter most for the **lightest** model at **big** batches: little compute per image, same 602,112 bytes to copy.
- Copy-in time grows almost exactly with batch size: about 0.13 ms per image (33 ms at batch 256).

## 6. Things to change in other sections
- Abstract and Conclusion still say "GPU measurements will be added in the final version". Update both.
- "Preliminary results" (laptop CPU) can stay short, or move it to a side note.
- Discussion now has real results to talk about (sections 3-5 above).
- Limitations to say:
  - Two different machines for i7 vs T4.
  - Colab CPU used only 1 thread.
  - Pinned memory run was not done (it was optional / future work).
  - Accuracy check on Imagenette was planned but not done (to verify / remove).
