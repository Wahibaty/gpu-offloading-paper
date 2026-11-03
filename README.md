# When Is GPU Offloading Worth It?
### Measuring Data Transfer Overhead for Small Neural Network Inference

Survey paper + small experiment for **CSCE 4930: Hardware Architectures for AI and ML** (AUC, Fall 2026).
Team: Wahiba Elhimer, Karim Elnazir.

**Question:** at what workload size does running a small pretrained image classifier on a GPU become faster than on a CPU, once the cost of moving data over PCIe is counted? We explain the answer with the LogCA and Roofline models.

## Repository layout
| Path | What it is |
|---|---|
| `PROJECT_LOG.md` | **Read first.** Decisions, sources, progress, open questions, AI-use log |
| `TEAM_PLAN.md` | Roles, schedule, how we work without waiting on each other |
| `paper/main.tex` | Paper entry point (ACM `sigconf`, 6-9 pages incl. references) |
| `paper/sections/*.tex` | One file per section; owner noted at the top of each file |
| `paper/references.bib` | Verified references only |
| `experiment/` | Colab notebook, raw results (CSV), figures *(not started yet)* |
| `Reasearch paper description + guidlines .pdf` | Official guidelines and rubric (source of truth) |
| `my paper Topic.pdf` | Our submitted topic |
| `class readings.png` | Course reading list |

## Deadlines
- Draft: Thu Nov 12 per guidelines (team target: Sun Nov 8)
- Final: Thu Dec 3, no late submissions (team target: Dec 1)

## Daily workflow
```bash
git pull                      # 1. get your teammate's latest work
# 2. edit only your own files (see TEAM_PLAN.md)
git add -A
git commit -m "B: Gregg & Hazelwood summary in survey 3.2"
git push                      # 3. share it
```
Then add one line to `PROJECT_LOG.md` saying what you finished.

## Building the PDF
Needs a LaTeX install with `acmart` (MacTeX on macOS, MiKTeX/TeX Live on Windows).
```bash
cd paper
latexmk -pdf main.tex
```
