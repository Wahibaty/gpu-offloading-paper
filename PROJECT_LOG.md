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
Not started.

## Open questions
- Is the draft due Sunday Nov 8 or Thursday Nov 12?
- When is the topic resubmission due?

## AI tool use (for the acknowledgment statement)
- Nov 3: Claude (Anthropic) used to extract requirements from the guidelines and to plan the project.
- Nov 3: Claude used to search for candidate papers and verify their bibliographic details, and to set up the LaTeX template (structure and comments only, no paper text).
- Nov 11: Claude used to read the six papers and produce bullet-point reading notes and an experiment plan outline (`notes/draft_notes.md`). Paper text written by the team.
