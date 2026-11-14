# Draft Notes (Nov 11): read this, then write in your own words

These are **bullet notes, not paper text**. Write each paragraph yourself from them; don't copy phrases from here or from the papers (Turnitin + course AI policy).
Facts below were checked against the paper text unless marked **(abstract only)**.

---

## Final paper set for the draft (6 papers)
| # | Paper | Course / own | Recent (2021+) |
|---|---|---|---|
| 1 | Altaf & Wood, LogCA (ISCA 2017) | course | |
| 2 | Williams et al., Roofline (CACM 2009) | own | |
| 3 | Verhelst et al., Know Your Rooflines (JSSC 2025, verified Nov 14: vol. 60(6), pp. 1888-1905, doi:10.1109/JSSC.2025.3553765) | course | yes |
| 4 | Gregg & Hazelwood, Where is the Data? (ISPASS 2011) | own | |
| 5 | Fernandez et al., The Framework Tax (EMNLP 2023) | own | yes |
| 6 | Na et al., LLM Inference on CPUs (IISWC 2024) | own | yes |

Rules check: 6 papers, 3 recent, 4 own. Li et al. (interconnects) dropped: it is about GPU-to-GPU links in multi-GPU servers, not CPU-to-GPU offload, so it adds little. It can come back for the final if needed.

---

## 1. LogCA: Altaf & Wood, ISCA 2017 \cite{altaf2017logca}
**Core idea**
- Accelerators don't always speed things up; a simple high-level model can tell early on *when* they will.
- Inspired by the LogP model for parallel machines.

**The model (5 parameters)**
- **L**: latency, the time to move data to the accelerator
- **o**: overhead, the setup cost of an offload
- **g**: granularity, the amount of data offloaded at once
- **C**: computational index, the work done per byte
- **A**: acceleration, the speedup of the computation alone (ignoring overheads)
- A sixth parameter **β** handles kernels whose work grows non-linearly with data size.
- Time on host: T0(g) = C0(g). Time with accelerator: T1(g) = o(g) + L(g) + C1(g), where C1 = C0/A.

**Key metrics**
- **g1**: break-even granularity, where speedup = 1. Below it, the host is faster.
- **g_{A/2}**: granularity needed to reach half of the peak speedup A.
- At small g, overheads dominate; as g grows, speedup approaches A.
- g1 depends mostly on the interface (o, L), not on A. A faster accelerator doesn't fix a slow interface.

**Evaluation**
- Validated on crypto accelerators (UltraSPARC T2, SPARC T3/T4, Sandy Bridge, a PCIe crypto card) and on GPUs (a **discrete NVIDIA GPU over PCIe**, an AMD integrated APU, and an HSA GPU).
- Kernels: encryption (AES), hashing, matrix multiplication, FFT, search, radix sort.
- Example finding: the same AES kernel has different break-even points on different accelerators.

**Limitations (stated by authors)**
- Doesn't model resource contention, caches, or irregular memory access.

**Link to us:** this is the claim the experiment tests. Batch size = our granularity g. We look for g1 (break-even batch size) for small CNNs.

---

## 2. Roofline: Williams, Waterman & Patterson, CACM 2009 \cite{williams2009roofline}
**Core idea**
- A visual model: attainable performance (FLOP/s) vs. **operational intensity** (FLOPs per byte of DRAM traffic).
- Two limits: a sloped line (memory bandwidth × intensity) and a flat line (peak compute). Performance = min of the two.
- **Ridge point**: the intensity where the two lines meet, i.e. the minimum intensity needed to reach peak compute.

**Approach**
- Applied to four multicore systems (Intel Xeon, AMD Opteron X4, Sun UltraSPARC T2+, IBM Cell) and four kernels.
- Adds "ceilings" (e.g. no SIMD, poor memory affinity) to show which optimization to try next.

**Key result to cite**
- Ridge point moved from 1.0 FLOPs/byte (Opteron X2) to 4.4 (Opteron X4). So the newer chip only helps kernels with intensity above 1.0.

**Link to us**
- Batching raises a CNN's intensity, because weights are reused across images. Small batches are memory- or overhead-bound.
- Original Roofline has no CPU-GPU link. A PCIe "roof" is an obvious extension (our angle in the analysis).

---

## 3. Know Your Rooflines: Verhelst, Benini & Verma, JSSC 2025 \cite{verhelst2025rooflines}
**Core idea**
- Survey of ML accelerator trends, using an **extended roofline** to explain what limits throughput and energy.

**Key points (Section II)**
- Energy and latency per inference are dominated by **data movement**, not just MAC operations.
- Latency = max over (bytes at each memory level / bandwidth of that level, ops / compute units). Compute and transfers can overlap.
- Energy = sum of op energy + bytes × energy per byte at each level. Energy can't overlap, so it adds up.
- Arithmetic intensity is **different at each memory level**. So there's one roofline per level, and the worst one sets the limit.
- They define **two rooflines**: one for throughput, and one for energy efficiency.
- Batch-1 fully connected layers have low intensity at every level. That is the small-workload case.

**Rest of the paper (skim)**
- Sec. III: hardware techniques to raise intensity or bandwidth (data reuse, dataflows, etc.).
- Sec. IV: roofline used for design trade-offs. Sec. V: open challenges.

**Link to us:** modern support for "data movement dominates". The multi-level view suggests treating PCIe as the outermost memory level.

---

## 4. Where is the Data? Gregg & Hazelwood, ISPASS 2011 \cite{gregg2011where} **(abstract only)**
**Core idea**
- Many CPU vs. GPU comparisons report GPU kernel time only and ignore where the data lives and the cost of moving it.

**Approach and result**
- Benchmarked GPU kernels on several platforms, with and without memory-transfer time.
- Counting transfers made kernels take **2× to 50× longer** than GPU compute alone.
- Proposed a taxonomy for future CPU/GPU comparisons, plus a rule: either include transfer time or explain why it's irrelevant.

**Link to us:** our methodology follows this rule. We time H2D copy, compute and D2H copy separately and report the total.
**TODO for you:** try to get the full PDF through the AUC library (IEEE Xplore) and skim it for one or two concrete kernel examples.

---

## 5. The Framework Tax: Fernandez et al., EMNLP 2023 \cite{fernandez2023framework}
**Core idea**
- Fewer FLOPs and faster GPUs don't reliably give lower inference latency. Much of the gap is **framework overhead** ("framework tax"), and it grows as GPUs get faster.

**Approach**
- Models: BERT-Base (main), **ResNet-50 (main CNN comparison)**, and others. GPUs: 7 generations (1080Ti to A100).
- Frameworks: PyTorch eager, TorchScript, ONNX Runtime, CUDA Graphs. Batch sizes 1 to 128; 10 warm-up runs, 100 timed runs.

**Two regimes**
- **Framework-bound**: the CPU dispatching kernels is the bottleneck, so latency stays flat as batch size or model width grows.
- **Compute-bound**: latency scales with FLOPs and input size.

**Key numbers**
- BERT at batch 1: 10.54 ms (PyTorch) vs. 2.56 ms (ONNX Runtime) vs. 2.11 ms (ONNX + CUDA Graphs).
- Above batch size ~16, the differences between frameworks mostly disappear.
- The A100 was slower than the V100 for batch-1 BERT, despite much higher peak throughput.

**Limitations:** GPUs only (no CPU baseline), latency only (no energy), no multi-device.

**Link to us:** at small batches, overhead (LogCA's o) and not compute decides latency. It even includes a CNN (ResNet-50). We use PyTorch eager, so we expect this overhead.

---

## 6. LLM Inference on CPUs: Na et al., IISWC 2024 \cite{na2024llmcpu}
**Core idea**
- Large models that don't fit in GPU memory get **offloaded** to CPU memory and streamed over PCIe, which is slow. Could modern CPUs just run them directly?

**Approach**
- Intel Xeon Max 9468 (Sapphire Rapids, AMX matrix units, HBM) vs. an older Xeon 8352Y vs. A100-40GB (PCIe 4.0, 64 GB/s) and H100-80GB (PCIe 5.0, 128 GB/s).
- Models: OPT (1.3B to 66B), LLaMA-2 (7B to 70B). Batch sizes and sequence lengths varied.

**Key results**
- Small models that fit in GPU memory: **GPUs win**. E.g. OPT-13B at batch 1: A100 cuts latency by 65.5%, H100 by 72.8%; throughput 2.9× (A100) and 3.7× (H100) vs. the CPU.
- Models that need offloading: **the CPU wins**. E.g. OPT-30B on A100: the CPU has 92.1% lower latency and 12.7× higher throughput. OPT-66B vs. H100: 80.1% lower latency, 5× throughput.
- The reason is time spent loading data over PCIe.
- Larger batches widen the GPU's lead for small models (Key Finding #5).

**Link to us**
- The same trade-off, in the opposite size regime: when PCIe transfer dominates, the CPU wins.
- Note openly: LLMs, not CNNs, and huge models, not small ones. Whether the pattern holds for small CNNs is what our experiment checks.

---

## Experiment section: what to write for the draft (plan, no results needed)

**Claim illustrated**
- LogCA: offloading pays off only above a break-even granularity g1, and g1 is set by the overheads (o, L).
- Gregg & Hazelwood: GPU timing must include transfer time.

**Research question**
- For small pretrained image classifiers, at what batch size does GPU inference, including CPU↔GPU copies, become faster than CPU inference? How much of GPU time is transfer and overhead?

**Hypotheses**
- H1: at small batches, fixed overhead and transfer are a large share of GPU time, so the GPU's advantage is small or negative.
- H2: the break-even batch size is larger for smaller models (less compute to hide the overhead).
- H3: per-image GPU time drops with batch size until the GPU becomes compute-bound.
- Be honest in the text: on Colab, the GPU may already win at batch 1 for larger models. That would still be a result (g1 < 1 image).

**Setup (planned)**
- Platform: Google Colab, NVIDIA GPU (likely a T4) on PCIe, and the Colab host CPU. A lab machine may be used for a stronger-CPU comparison.
- Software: Python, PyTorch + torchvision (record versions).
- Models (ImageNet-pretrained, from torchvision): MobileNetV3-Small (very small), ResNet-18 (small), ResNet-50 (medium reference).
- Dataset: Imagenette (public 10-class subset of ImageNet), resized to 224×224. Image content doesn't affect timing; a quick accuracy check confirms the models run correctly.

**Variables**
- Independent: batch size (1, 2, 4, …, 256), model, device (CPU vs. GPU).
- Dependent: H2D copy time, GPU compute time, D2H copy time, total GPU time, CPU inference time.
- Controlled: same images, FP32, inference mode (no gradients), same input size.

**Method**
- Warm-up runs before timing (10). Then 50 timed repetitions per configuration; report the median and spread.
- GPU timing with CUDA events + synchronization, because GPU calls return before the work is done.

**Metrics and analysis**
- Speedup = CPU time / total GPU time, vs. batch size.
- Break-even batch size (speedup = 1).
- Transfer + overhead share of GPU time.
- Fit LogCA parameters from the measurements and compare predicted vs. measured g1.
- Roofline: estimate the arithmetic intensity of each model and batch size, and place them on CPU and GPU rooflines.

---

## Order of work for today (≈5 h of writing)
1. Read these notes once (20 min).
2. Survey, `survey.tex`: one paragraph per paper (6 × ~25 min). Each covers core idea → approach → key result → link to us.
3. Experiment plan, `experiment.tex`: claim, question, hypotheses, setup, method (~1 h). Write "Results: to be added in the final paper."
4. Background, `background.tex`: three short paragraphs, offload steps / Roofline / LogCA (~30 min).
5. Introduction + abstract (~30 min).
6. Analysis: if time is short, a few sentences titled "Planned analysis" are fine for a draft.
7. AI statement, compile, submit.
