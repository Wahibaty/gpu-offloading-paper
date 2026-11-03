# Team Plan

## Roles (fill in names)
| Role | Who | Owns |
|---|---|---|
| **Person A: models + experiment** | ? | Papers: LogCA, Roofline (Williams), Know Your Rooflines. Sections: `background.tex`, survey 3.1, `experiment.tex`, Colab notebook |
| **Person B: survey + evidence** | ? | Papers: Gregg & Hazelwood, Li (interconnects), Framework Tax, Na (LLM on CPUs). Sections: survey 3.2 and 3.3, first draft of `analysis.tex` bullets |
| **Shared** | both | Introduction, analysis (final), conclusion, abstract, AI statement, final review |

Why this split: A's papers are the models the experiment tests, so reading them *is* experiment prep. B reads more papers but has no coding. Both own one "hard" piece.

## Rules so nobody waits
1. **One shared place:** a private GitHub repository. `git pull` before you start, `git push` when you finish a piece. Both of us can work with Claude on the same repo; `CLAUDE.md` tells Claude the rules and to read the log first.
2. **Edit only your own section files.** That keeps merge conflicts away. For shared files, suggest changes in the log or in a `% COMMENT (A):` line instead of rewriting each other's text.
3. **Handoff = one line in `PROJECT_LOG.md`** ("Nov 5, B: Gregg summary done, said X about transfer cost").
4. **No blocking dependencies before the draft:** the experiment only needs the LogCA claim, which is already chosen. The survey doesn't need results.
5. **Short sync (15 min) every evening:** what's done, what's next, any decision needed.

## Schedule to the draft (target Sun Nov 8)
| Day | Person A | Person B | Together |
|---|---|---|---|
| Tue Nov 3 | Read LogCA | Read Gregg & Hazelwood | Resubmit topic with paper list; set up GitHub repo, teammate clones it |
| Wed Nov 4 | Read Roofline + Know Your Rooflines; Colab account ready | Read Li + Framework Tax | |
| Thu Nov 5 | Write survey 3.1 + background; first Colab pilot | Read Na; write survey 3.2 | |
| Fri Nov 6 | Experiment section: claim, setup, methodology | Write survey 3.3; strengths/shortcomings bullets | Agree on the claim and analysis points |
| Sat Nov 7 | Preliminary results (if pilot works) | Analysis draft | Introduction |
| Sun Nov 8 | | | Read whole draft, fix, submit |

## After the draft (Nov 9 to Dec 1)
Full experiment runs, figures, LogCA comparison, final analysis, conclusion, Turnitin check, submit by Dec 1.
