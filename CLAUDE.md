# Instructions for Claude (shared by both team members)

This repo is a CSCE 4930 survey paper + experiment by Wahiba Elhimer and Karim Elnazir. Either of them may be working with you. Ask which person you're talking to if it matters (roles are in `TEAM_PLAN.md`).

## At the start of every session
1. Run `git pull`.
2. Read `PROJECT_LOG.md` and `TEAM_PLAN.md` to see decisions, progress, and the teammate's latest work.
3. Briefly tell the user what changed since their last session.

## At the end of every session
- Add a dated line to `PROJECT_LOG.md` (what was done, by whom, open questions), and to its "AI tool use" list.
- Offer to commit and push.

## Rules (from the course guidelines, `Reasearch paper description + guidlines .pdf`)
- **Do not write the paper's prose.** Course policy forbids AI writing the paper content; violation = zero. You may: explain concepts, give bullet-point notes and outlines, find and verify sources, write and explain experiment code, make figures, fix LaTeX/formatting, correct grammar, and critique drafts.
- **Never invent references, numbers, or results.** Mark anything not verified as "to verify". All results must come from actual runs.
- Work step by step; get approval before moving to the next major stage.
- Do not edit a section owned by the other teammate without saying so.
- Keep it simple: the team wants a solid paper, not a perfect one.
- Turnitin similarity must stay below 20%: summaries must be in the team's own words, not paraphrased from sources.

## Key facts
- Paper: ACM `sigconf`, 6-9 pages incl. references, 6+ papers (3+ from 2021 or later, half or more from outside the syllabus).
- Experiment platform: Google Colab GPU (lab machine as backup). Neither member knows PyTorch, so explain code.
- Core claim to test: LogCA break-even granularity, plus Gregg & Hazelwood's point on transfer cost.
