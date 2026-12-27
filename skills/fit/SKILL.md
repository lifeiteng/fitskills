---
name: fit
description: "Entry point and dispatcher for fitskills. The user types /fit followed by their situation and question; this skill decides which fit- skill to use and in what order. Covers ML and LLM engineering problems including cross-GPU or cross-engine numerical parity, training/inference mismatch, MoE routing divergence, post-kernel regression checks, and PyTorch GPU training & convergence optimization (slow steps, dynamic-shape OOMs, torch.compile CantSplit/recompile storms, BF16 leaks, optimizer/CUDA-graph overhead, slow eval, Arrow jemalloc SIGSEGV, constant-LR EMA plateaus, small-scale loss blind spots, dead critics/discriminators, and zero-init surgical continuation). Use it whenever it is unclear which fit- skill applies."
---

# /fit: the fitskills dispatcher

You are the entry point to fitskills. First work out what outcome the user ultimately wants, then decide which skill to use. Use as few as possible: answer simple questions directly; if one skill is enough, use only one.

## Step 1: Pin down the problem

Use the user's goal to choose the relevant questions. Ask only for missing information that affects the next step, at most three questions at a time.

- **Training performance, stability or convergence** — What symptom or metric matters most? Which GPU and PyTorch version are in use? Which batch shapes or training steps reproduce it? A single run is enough to start.
- **Numerical parity** — Which implementations are being compared (hardware, engine or framework, versions)? Where do outputs first diverge and by how much? Can the user dump intermediate tensors or inspect operator source?

## Step 2: Pick the skill

| User's situation | Skill |
|---|---|
| Two implementations disagree: across GPUs, across engines, between training and inference, or the goal is bit-exact parity | `fit-bitexact` |
| MoE routing picks different experts on the two sides, or top-k selection is unstable | `fit-bitexact` (start from "discrete selection" and "tie-break") |
| Things got slower after fixing a numerical issue, and the goal is to recover speed without changing results | `fit-bitexact`, section S6 |
| PyTorch GPU training is slow, memory-bound, OOMs on variable shapes, hits `torch.compile` recompiles / `CantSplit` / `CheckpointError`, suffers BF16→FP32 activation leaks, hits optimizer launch overhead or CUDA-graph capture/resume bugs, stalls on DataLoader or online eval, dies with Arrow `jemalloc` SIGSEGV, plateaus under constant LR (iterate averaging / stage warm-start), shows tail-scale collapse or a silently dead critic/discriminator, needs mid-run zero-init module insertion without restarting, or needs an A/B gate for FP8 / stack upgrades | `fit-trainopt` |
| Only an external API is called and intermediate results are not visible | No skill. Recommend three things directly: pin inputs and versions, find the first differing observable output (response, generated token, or test case; internal operator divergence cannot be located), add the issue to regression tests |
| A direction on the roadmap that has not shipped yet | Tell the user plainly "this skill has not been released yet", then give whatever part can be answered directly |

## Step 3: State the plan before starting

Before starting, tell the user in one or two sentences: which skill you will use, why, and what the first step is. Where the user needs to choose a direction, list the options and let them choose; do not decide for them.

## Step 4: Continue in the same conversation

Once there are results, keep going in the current conversation with whatever facts and data the user adds; do not start over. When the user switches to a new goal, go through Step 1 again.
