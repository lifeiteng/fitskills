# fitskills

[简体中文](README.md) | English

[![License: MIT](https://img.shields.io/badge/license-MIT-16A34A.svg?style=flat-square)](LICENSE)

**Field-tested machine learning skills for coding agents.**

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

For a training issue, try this instead.

```text
/fit My PyTorch job runs fine on short sequences but sometimes runs out of memory on long ones. Can we keep the current batch size for short sequences?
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

### Training optimization and stability

| Command | What it does |
|---|---|
| [`/fit-trainopt`](skills/fit-trainopt/SKILL.md) | Diagnose slow PyTorch GPU training, out-of-memory errors on variable-length batches, frequent recompiles with `torch.compile`, failed checkpoint restores and stalled validation metrics. Test each change against a baseline. |

For intermittent out-of-memory errors on long sequences, compare peak memory across batch shapes. Check whether activations account for the spike, then test whether checkpointing just the larger batches saves enough memory. Compare throughput on batches that fit both versions, alternating the run order (AB/BA). Check loss and gradients against the baseline, then stress-test long sequences separately and record peak memory.

[Sampler and batching](skills/fit-trainopt/references/sampler-and-batching.md) covers length bucketing and dynamic batches. Keep the samples in each optimizer update fixed, measure valid frames or tokens per second, then check convergence and quality on rare and long examples. [Try the sampler template](skills/fit-trainopt/templates/probe_sampler.py).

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
