# fitskills

[简体中文](README.md) | English

[![License: MIT](https://img.shields.io/badge/license-MIT-16A34A.svg?style=flat-square)](LICENSE)

**Agent Skills for machine learning.**

If switching inference engines changes the output or a long batch exhausts GPU memory, describe the problem with `/fit` in Claude Code, Codex or another agent that supports Skills.

## Quick start

**1. Install**

```bash
npx -y skills add lifeiteng/fitskills -g --all
```

Or through the Claude Code plugin marketplace:

```
/plugin marketplace add lifeiteng/fitskills
/plugin install fitskills@fitskills
```

**2. Hand your problem to `/fit`**

Type `/fit` followed by your situation. It's fine if details are missing; it will ask.

```text
/fit We moved a MoE model from vLLM to our own engine. Greedy decoding diverges from token 300, logits differ around 1e-3. Where do we start?
```

You can also give `/fit` a specific training goal.

```text
/fit Improve training efficiency for this model by a factor of at least 3.
```

**3. Keep going in the same conversation**

Add data or dumped tensors as you get them; no need to retype the command.

## Skills

### Entry

| Command | What it does |
|---|---|
| [`/fit`](skills/fit/SKILL.md) | Picks the right skill for your problem and plans the order |

### Numerics and precision

| Command | What it does |
|---|---|
| [`/fit-bitexact`](skills/fit-bitexact/SKILL.md) | Make the same LLM compute bit-identical results on two implementations: different GPUs, different inference engines, or inference vs training. Proceeds in dependency order: inputs → layer 0 op by op → decode → layer by layer → long records → recover speed. Ships three templates: bitwise compare, dump/replay hooks, GEMM probes |

`fit-bitexact` in practice: DeepSeek V4.1 inference on NVIDIA GPU aligned to Mac Studio (Apple M5 Ultra), compared against a reference implementation: 4 full records, 2.3 billion values, 0 bits differ; after the fixes, prefill got about 2% faster. Full story in the [WeChat article](https://mp.weixin.qq.com/s/9Fvh3UuxGfa8xDVZ1rQEag).

### Training efficiency, stability and convergence

| Command | What it does |
|---|---|
| [`/fit-trainopt`](skills/fit-trainopt/SKILL.md) | Optimize PyTorch training on GPUs to reach a target quality level sooner within a fixed compute and memory budget. Keep long runs stable and resume training reliably across stages. |

Suppose you want to cut training time from three days to two. Start by profiling a short stretch of real training to see where the time goes.

- **How much data can the model process per second?** Time data loading, forward and backward passes, parameter updates, evaluation and checkpointing separately. Then test whether changes to sampling and batching, mixed precision, operator fusion or `torch.compile` reduce the bottleneck.
- **What drives peak GPU memory use?** Identify the batch and operator responsible for the peak. If only long audio clips cause out-of-memory errors, try grouping clips by length and using activation checkpointing only for memory-intensive batches. This lets you keep larger batches for short clips.
- **Can the run finish reliably?** Test unusually large batches, investigate repeated recompilation and simulate an interruption. Compare the sample order, learning rate and parameter updates after resuming with those of an uninterrupted run.
- **How many steps does it take to reach the target?** If training loss keeps falling but the recognition error rate on long clips plateaus, check how often the sampler selects long clips and how much they contribute to the loss. Test whether adjusting the sampling or loss weights helps.

Test each change in isolation, then combine the ones that helped. Use the same held-out evaluation set to compare total time to the target error rate. Report results for long clips and rare examples separately.

[Sampling and batching example](skills/fit-trainopt/references/sampler-and-batching.md) · [Batching test script](skills/fit-trainopt/templates/probe_sampler.py)

**Case study**

A multi-task model with 482M parameters (9.84M trainable) ran on a single RTX PRO 6000 (96 GB). Across several changes, evaluation time fell from 483 s to about 120 s. The FP32 share of floating-point output elements in leaf modules fell from 27.8% to 16.1%.

[Training guide](skills/fit-trainopt/SKILL.md) · [Six Python templates](skills/fit-trainopt/templates/)

## Roadmap

These skills are being prepared and not released yet:

| Area | Plan |
|---|---|
| MoE quantization and pruning | `TODO` |

## About the author

Feiteng Li · X: [@FeitengLi](https://x.com/FeitengLi)

WeChat official account: Generative AI

<img src="assets/wechat-qr.png" alt="WeChat official account QR code" width="480">

## Layout

```
skills/
├── fit/                    # entry point and dispatcher
├── fit-bitexact/
│   ├── SKILL.md            # roadmap, comparison criteria, handoff contract
│   ├── references/         # target-side fixes, reference-side modeling, root-cause cheatsheet
│   └── templates/          # compare.py, dump_hooks.py, probe_gemm.py
└── fit-trainopt/
    ├── SKILL.md            # S0–S7 roadmap, triage table, acceptance rules
    ├── references/         # sampler & batching, compile & precision, memory & pipeline, optimizer & CUDA graphs, EMA/critic & continuation, root-cause cheatsheet
    └── templates/          # bench_ab.py, probe_sampler.py, audit_bf16.py, probe_compile.py, probe_memory.py, probe_continuation.py
```

## License

[MIT](LICENSE). Free to use, modify and redistribute; keep the copyright notice.
