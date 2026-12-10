# Project Log: When Is GPU Offloading Worth It?

Team: Wahiba Elhimer, Karim Elnazir. Course: CSCE 4930 (AUC), Fall 2026.

## Deadlines
- Topic resubmission with resources: requested by professor (date: ?)
- Draft: Thursday Nov 14 per guidelines PDF. Team target: Sunday Nov 13 (confirm which is real).
- Final: Thursday Dec 3, no late submissions. Team target: Dec 1.

## Decisions
| Date | Decision |
|---|---|
| Nov 3 | Paper written in LaTeX (ACM `sigconf`). |
| Nov 3 | GPU experiments on Google Colab (NVIDIA GPU over PCIe), with the computer lab as a backup. Personal Mac (Intel i5 + Iris iGPU, no CUDA) is not used for GPU timings. |
| Nov 3 | Neither member knows PyTorch, so the experiment is kept simple and code is explained step by step. |
| Nov 3 | Proposed set of 7 papers: LogCA, Know Your Rooflines (course) + E1-E5 below. Pending team approval. |
| Nov 3 | Collaboration via a private GitHub repo (not Overleaf), so both members can work with Claude on the same files. Paper compiled with local LaTeX. `CLAUDE.md` holds shared rules for Claude. |
| Nov 3 | Private repo created: https://github.com/Wahibaty/gpu-offloading-paper (Karim still to be invited). |
| Nov 11 | Draft due Nov 12 (guidelines date). Wahiba doing the draft alone. Draft uses 6 papers (Li et al. dropped). Bullet notes per paper + experiment plan in `notes/draft_notes.md`. Experiment plan: MobileNetV3-Small / ResNet-18 / ResNet-50 on Imagenette, batch sweep 1-256, Colab GPU vs CPU. |
| Nov 13 | GPU experiment will run on the computer-lab machine (not Colab). Paper updated; CPU/GPU model names still to fill in. Colab stays as backup. |
| Nov 13 | Draft completed by Wahiba with Claude: all sections drafted, experiment code + Colab notebook ready, preliminary CPU results in the paper. GPU runs still to do. |
| Nov 3 | LaTeX skeleton created in `paper/` (acmart sigconf, one file per section, verified `references.bib`). Compiles locally. Roles and schedule in `TEAM_PLAN.md` (names not assigned yet). |

## Course readings that fit our topic
(Course papers can be at most half of our 6+ papers.)
- Altaf & Wood, "LogCA: A High-Level Performance Model for Hardware Accelerators", ISCA 2017. doi:10.1145/3140659.3080216
- Verhelst et al., "Know Your Rooflines", 2025. arXiv:2505.16346 (counts as recent)
- Jouppi et al., "In-Datacenter Performance Analysis of a TPU", ISCA 2017. doi:10.1145/3079856.3080246
- Possible background: "Ten-Year Retrospective on ML Accelerators"; Esmaeilzadeh et al., "Dark Silicon"

## Candidate sources from our own search (Nov 3, status: shortlist, not yet chosen)
Verified means the title, authors, venue and DOI were checked against a publisher, index or repository page. Nobody has read the full papers yet.

| # | Paper | Year | DOI / link | Status | Why it fits |
|---|---|---|---|---|---|
| E1 | Williams, Waterman, Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures", CACM 52(4) | 2009 | 10.1145/1498765.1498785 | verified | Foundational Roofline paper |
| E2 | Gregg & Hazelwood, "Where is the Data? Why You Cannot Debate CPU vs. GPU Performance Without the Answer", ISPASS | 2011 | 10.1109/ISPASS.2011.5762730 | verified | Transfer time can make GPU kernels 2-50x slower than compute alone (from abstract) |
| E3 | Fernandez et al., "The Framework Tax: Disparities Between Inference Efficiency in NLP Research and Deployment", EMNLP | 2023 | 10.18653/v1/2023.emnlp-main.98 | verified, recent | Framework and launch overhead dominates at small batch sizes |
| E4 | Na et al., "Understanding Performance Implications of LLM Inference on CPUs", IISWC, pp. 169-180 | 2024 | 10.1109/IISWC63097.2024.00024 | verified, recent | CPU vs GPU comparison; GPU advantage grows with batch size |
| E5 | Li et al., "Evaluating Modern GPU Interconnect: PCIe, NVLink, NV-SLI, NVSwitch and GPUDirect", IEEE TPDS 31(1) | 2020 | 10.1109/TPDS.2019.2928289 | verified (backup) | Measured PCIe/NVLink behavior |
| E6 | Reddi et al., "MLPerf Inference Benchmark", ISCA | 2020 | 10.1109/ISCA45697.2020.00045 | verified (backup) | How to measure inference latency properly |
| E7 | Vellaisamy et al., "Characterizing and Optimizing LLM Inference Workloads on CPU-GPU Coupled Architectures" | 2025 | arXiv:2504.11750 | preprint only, no venue found (backup) | PCIe vs tightly coupled CPU-GPU; small-batch CPU-bound behavior |

## Experiment status
- Nov 13: Code ready and tested: `experiment/benchmark.py`, `experiment/analyze.py`, Colab notebook `experiment/gpu_offload_colab.ipynb` (see `experiment/README.md`).
- Nov 13: Preliminary CPU-only run done on Wahiba's laptop (i5-8279U, PyTorch 2.2.2): `experiment/results/prelim_mac_cpu.csv`. Reported in the draft's Experiment section.
- NEXT: run on the lab machine (steps in `experiment/README.md`) to get the GPU numbers and the break-even batch size. Re-run noisy ResNet-50 points (batch 32, 128).
- Dec 2: Windows lab PC checked (i7-14700, NVIDIA RTX A400 4 GB that also drives the screen). Wahiba chose to run on the Linux lab PC instead (free at 1 pm). Small GPU memory may not fit ResNet-50 at big batches, so `benchmark.py` now skips a GPU point that runs out of memory, lists it in `<out>.skipped.txt`, and keeps going; `analyze.py` leaves those points out of the break-even and the LogCA fit. Syntax-checked only; first real test is the Linux run.
- Dec 2 (evening): The Linux lab PC has an AMD Radeon RX 6400/6500 XT (4 GB), not NVIDIA, so no CUDA there. GPU run done on Colab instead (Tesla T4 15 GB, Intel Xeon 2.0 GHz, PyTorch 2.14.1+cu130), command `--pretrained --reps 50 --cpu-reps 10`. All 27 points done, none skipped (`results/results_colab.csv`, `figures/colab/`). The repo notebook could not be opened in Colab (private repo), so a new notebook was used with the same `benchmark.py`/`analyze.py` code as `gpu_offload_colab.ipynb` (checked by checksum). That is the older code without the out-of-memory skip; not needed on a 15 GB T4.
- Dec 2 (evening): Result on Colab: the GPU wins at every batch size, even batch 1 (speedup 1.7x MobileNetV3-Small, 17.7x ResNet-18, 16.0x ResNet-50 at batch 1). But Colab's PyTorch used only 1 CPU thread, so the CPU side is very slow.
- Dec 2 (evening): So the CPU sweep was also run on the Linux lab PC (Intel i7-13700, 16 threads, PyTorch 2.15.0+cpu): `results/lab_i7_cpu.csv`. `combine.py` compares these i7 CPU times with the T4 GPU times (`figures/i7_vs_t4/`). The GPU still wins at batch 1 for all models, but MobileNetV3-Small is almost a tie (5.30 ms CPU vs 5.12 ms GPU total, speedup 1.04x). ResNet-18 2.5x, ResNet-50 3.1x at batch 1; at batch 256: 6.7x, 9.8x, 10.3x. So measured break-even g1 is about 1 for MobileNet and below 1 for the ResNets.
- Open: the i7 vs T4 numbers come from two different machines and two PyTorch versions; say this in the paper. Decide which CPU to use as the main baseline in the paper. `gpu_offload_colab.ipynb` still has the older code (no out-of-memory skip).
- Dec 4: Paper updated to the Dec 2 results. Main baseline = lab i7 CPU vs Colab T4 GPU; Colab CPU (1 thread) kept as the only same-machine comparison. Two-machine setup stated in Setup and Limitations. Decision: current results are enough to submit; a same-machine rerun on the Windows lab PC (i7-14700 + RTX A400) is optional, plan in `notes/rerun_plan_windows_a400.md`. Paper compiles, 7 pages.
- Dec 4 (later): Tried the same-machine rerun on the Windows PC in the Architecture Lab (i7-14700 + NVIDIA RTX A400 4 GB, PCIe up to Gen 3). Setup worked (PyTorch 2.14.1+cu126; old Visual C++ runtime worked around without admin), but CUDA is turned off for the GPU: NVIDIA Control Panel 'CUDA - GPUs' = None, and it resets to None after changing it (locked by the lab). No GPU run possible, no results. Decision: submit with the Dec 2 results; the attempt is mentioned in Limitations (`experiment.tex`). Rerun only if lab IT enables CUDA.
- Dec 10: Wahiba rewrote every section in her own words (abstract, intro, background, survey incl. 3.2/3.3 originally planned for Karim, critical analysis, experiment incl. Results/Discussion, conclusion) and the AI statement. Author emails added. Paper fitted back to 7 pages (Figures 1 and 3 smaller, one caption sentence cut). Open: Gregg & Hazelwood summary still from the abstract only; run Turnitin before submitting.

## Open questions
- Draft was due Nov 12; this draft version was prepared Nov 13. Check with the instructor if it is still accepted.
- Draft text in `paper/sections/*.tex` was written by Claude from our notes (user asked for it on Nov 13). Rewrite in our own words before the final (course AI policy, Turnitin).
- Gregg & Hazelwood still summarized from the abstract only; get the full PDF.
- Paper is 5 pages; final needs 6-9. GPU results + figures should add about 1 page.

## AI tool use (for the acknowledgment statement)
- Nov 3: Claude (Anthropic) used to extract requirements from the guidelines and to plan the project.
- Nov 3: Claude used to search for candidate papers and verify their bibliographic details, and to set up the LaTeX template (structure and comments only, no paper text).
- Nov 11: Claude used to read the six papers and produce bullet-point reading notes and an experiment plan outline (`notes/draft_notes.md`). Paper text written by the team.
- Nov 13: Claude used (by Wahiba) to write first-draft text for all paper sections from `notes/draft_notes.md`, write and test the experiment code, run a preliminary CPU benchmark, and make the preliminary figure. Recorded in `paper/sections/ai_statement.tex`.
- Nov 13: Claude used (by Wahiba) for a language-only rewrite of all paper sections into simpler English, following a sample paragraph Wahiba wrote (used as the abstract). No numbers, citations, equations or figures changed.
- Nov 14: Wahiba rewrote the abstract, introduction, background and survey in her own words. Claude put the text into LaTeX (citations, math) and fixed small typos and one wrong number wording (Na et al.: 65.5% is a latency cut, not '65.5% faster').
- Nov 14: Abstract, intro, background, survey restored to Wahiba's exact text (no added commas or split sentences). Claude only fixed typos and 4 places that did not match the papers (memory levels, 'mostly', Xeon CPUs, 65.5% latency cut). LogCA background: duplicate speedup paragraph removed, T_0 definition added (Wahiba approved).
- Nov 14: Verhelst et al. reference updated from arXiv to the published IEEE JSSC version (checked against the official DOI record).
- Nov 14: Conclusion replaced with Wahiba's own text (typos fixed: break-even; 'almost the same time' -> 'the same time' to match LogCA's g_1 definition).
- Nov 15: Critical Analysis and Experiment replaced with Wahiba's own text. Claude fixed typos and wording that did not match the papers or the code (e.g. g_1 'only' -> 'mostly', 'therefore' -> 'and', CPU reps = 10 for all batches, CPU warm-up 3 for batch >= 64).
- Dec 2: Claude used (by Wahiba) to check what is left before the final, check the lab PC, and add the out-of-memory skip to `benchmark.py` and `analyze.py`. No paper text or results changed.
- Dec 2 (evening): Claude used (by Wahiba) to check the Linux lab PC hardware, run the experiment on Colab (T4) and the CPU sweep on the lab i7, write `combine.py`, and add the results and figures to the repo. No paper text changed.
- Dec 2 (evening): Claude used (by Wahiba) to add a Results table and 2 figures to `experiment.tex` (LaTeX only, numbers from the Dec 2 runs), TODO comments where the text is out of date, and bullet notes in `notes/final_results_notes.md`. Paper text still to be written by Wahiba. Not compiled (no LaTeX on the lab PC).
- Dec 4: Claude used (by Wahiba, at her request) to write the Results and Discussion text, rewrite the Hardware/Software setup, and update the abstract, introduction (last paragraph), conclusion, figure captions and future-tense sentences, in the style of Wahiba's text. All numbers checked against `experiment/figures/` CSVs; derived numbers (copy speed ~4.7 GB/s, LogCA large-batch limit c/(l+c/A)) computed from the same data. AI statement updated to say this. Wahiba to review the text before submitting.
- Dec 4 (later): Claude used (by Wahiba) to set up and try the rerun on the Architecture Lab PC, and to add one sentence about this attempt to Limitations, at her request. No numbers changed.
- Dec 10: Claude used (by Wahiba) to review each section she rewrote and fix factual mismatches with the papers/data, wrong technical terms, grammar and LaTeX; shorten the abstract to ~250 words (cuts only); turn brackets into plain sentences at her request; fill the page header and fit the paper to 7 pages. Wahiba chose to keep her own shorter AI statement, which does not mention this review/editing help.
