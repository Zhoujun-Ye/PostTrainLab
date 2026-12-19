# LLM Post-Training: From Policy Gradients to Agentic RL

[Read the PDF](PostTrainLab.pdf) · [Chapter and exercise index](../README.md#curriculum)

The companion book to [PostTrainLab](../README.md) covers RL foundations, reasoning post-training, agentic RL, and recursive self-improvement.

## Reading Path

1. **Trace the objective.** Follow [Bellman backups](chapters/02_bellman.tex), [policy gradients](chapters/03_policy_gradient_baselines.tex), [TD control](chapters/04_value_td_actor_critic.tex) and [GAE](chapters/05_nstep_gae.tex). Then separate [what feedback identifies](chapters/05b_sft_midtraining.tex) from how PPO, DPO and GRPO use it. Read the clipping variants on a second pass.
2. **Locate the bottleneck inside each method.** Use [PPO](chapters/06_ppo.tex) to diagnose an update, [GRPO](chapters/08_grpo.tex) to audit group comparisons, and [OPD](chapters/13_opd.tex) to test whether the teacher helps on states the student actually visits.
3. **Test what transferred.** Read observation masking and multi-turn credit assignment, then the [research appendix](chapters/31_interview_research_guide.tex). Separate a checkpoint gain from a change to the harness or inference budget.

The notes focus on reasoning and tool-using agents. They do not cover general assistant alignment, human preference collection, safety, or deployment evaluation in depth.

The [optional background drafts](archive/README.md) are outside the PDF. The reading order reflects foundational value and documented use in selected public recipes, not an estimate of industry-wide adoption.

## Build

From this directory, run `make` with `latexmk` and pdfLaTeX installed. The output is `build/main.pdf`. Use `make watch` while editing and `make publish` to refresh the downloadable PDF.

`main.tex` sets the reading order, `preamble.tex` defines the layout, and `macros.tex` defines common notation. Add new chapter files under `chapters/` and include them with `\input{chapters/<filename>}`.
