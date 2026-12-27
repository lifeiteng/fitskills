---
name: fit-trainopt
description: "Diagnose PyTorch GPU training bottlenecks and verify changes on real batches. Use for slow steps or evaluation, DataLoader stalls, sampler distribution drift, length bucketing, dynamic batching, sequence packing, excessive padding, rank imbalance, dynamic-shape OOMs, BF16 upcasts, torch.compile recompiles, CantSplit, CheckpointError, SDPA errors, optimizer or CUDA graph overhead, Arrow jemalloc crashes, or checkpoint recovery. Also use for stalled convergence, EMA evaluation, weak gradients, inactive critics or discriminators, and adding zero-initialized modules when resuming training."
---

# fit-trainopt: PyTorch GPU training performance, stability and convergence

Start with the [symptom table](#triage-observation--first-stage) to identify likely causes. Establish a baseline before testing each change. If a change falls short, investigate why before tuning it further or dropping it. Compare the combined changes with both the baseline and the best individual result.

## Read these three points first
1. **Optimize both `steps/sec` and `quality/step` from measurements, never intuition.** Split step wall-clock into four disjoint buckets (`data`, `fwd+bwd`, `update+sync`, `periodic eval+ckpt`) and work on the largest exposed cost first. Never trust a single timing on a shared host: background load shifts latency by >10%; judge speedups with **interleaved AB/BA rounds** and paired sign consistency.
2. **Proceed in dependency order.** Speed on broken or contradictory supervision wastes GPU-days faster. Compile tuning done before precision, memory, and module boundaries settle gets redone because every model edit invalidates graphs.
3. **Classify every change before adopting it:**
   - **Value-preserving** (data prefetch, shared-input dedup, activation checkpointing, selective compile, expandable allocator, fused/CUDA-graph optimizer): gate on paired AB/BA speed plus loss/gradient parity on a fixed batch.
   - **Value-changing** (iterate averaging, loss reweighting/masking, critic normalization, BF16/FP8 precision, optimizer family, surgical module insertion): gate on paired fixed-step A/B quality across all target regimes; the owner decides.
   - **Hype** (FP8 on narrow layers, FlexAttention without custom masks, compiling frozen encoders, driver/PyTorch upgrades): gate in an isolated venv with single-factor AB/BA. Default **OFF** until it wins on *your* shapes.

Maintain **two workloads** throughout this playbook:
- **Representative workload**: real distribution of shapes, tasks, and periodic eval/checkpoint events. Use it to measure throughput and convergence.
- **Stress workload**: maximal legal shapes per bucket and alternating small/large transitions. Use it to verify VRAM headroom and compiler safety.

**Compute-bound or bandwidth-bound?** Check a short CPU+CUDA profiler trace before S3–S5. Large GEMMs (`dim >= 512–1024`) are Tensor-Core FLOP bound. Narrow/medium dims (`64–192`) and elementwise/conv-heavy codecs are memory-bandwidth and launch-overhead bound: fewer FP32 bytes, better layout, and fusion pay; FP8 conversion overhead does not.

*Note on empirical numbers below*: measured examples (e.g., 482M total / 9.84M trainable multi-task model on one 96 GB Blackwell GPU, PyTorch 2.14.1+cu130) illustrate order of magnitude, not universal defaults. Separate hard invariants from hardware-calibrated knobs and re-measure on your stack.

## Roadmap

Every stage ends with a measurable gate.

```
S0 Measure        4-bucket wall-clock breakdown, replay set, paired AB/BA harness, stack manifest
S1 Supervision    Joint (task × complexity × mode) exposure audit, composed-transform invariants, early ablation
S2 Data & host    Sampler and batch layout, loader wait, remove host syncs, deduplicate shared inputs, Arrow jemalloc guard
S3 Precision      Eliminate silent FP32 activation streams, keep sensitive math FP32, fix GEMM geometry
S4 Memory         Weights vs. activations split, 4-tier budgeted checkpointing, quadratic caps, stress gate
S5 Compile        Selective dynamic=True compile, cache/thread guards, CantSplit & SDPA 65535 cures, FP8/stack gates
S6 Long run       Amortize eval & ckpt (<2%), fused/CUDA-graph optimizer + resume parity, WSD + resilient runner
S7 Convergence    Shadow EMA + stage warm-starts, loss/critic collapse cures, zero-init surgical continuation
```

### S0 Measure
- Pin stack identity: git revision/diff, GPU, driver, CUDA, PyTorch, Triton, cuDNN, allocator/compile env vars, and effective batch size.
- Capture a **replay set** (50–200 real batches including tail shapes, fixed seed) and choose the unit of useful work (non-padding tokens, valid frames, or completed samples).
- Run an uninstrumented wall-clock baseline, then a separate synchronized 4-bucket breakdown using [templates/bench_ab.py](templates/bench_ab.py). Keep synchronized breakdown runs out of throughput claims (fences alter overlap).
- Estimate the Amdahl ceiling before rewriting any kernel: a region taking fraction `p` sped up by `r×` yields at most `1 / (1 - p + p / r)` end-to-end.

### S1 Supervision and regime alignment (before any speed work)
See [references/memory-and-pipeline.md](references/memory-and-pipeline.md) (section 8) and [references/convergence-and-continuation.md](references/convergence-and-continuation.md) (sections 2, 4).
- Cross-tabulate the **joint exposure tensor `(task × complexity × conditioning_mode)`** plus hard-element density over ~1,000 post-collation batches. Batch-coupled mode flags can starve critical inference modes on complex samples to `<1–2%`, and easy background elements (`85–95%`) can dilute gradients on hard boundary/interaction regions.
- Property-test **composed-augmentation invariants** across all pairwise transform combinations so chained transforms never violate input–target consistency.
- Probe an early checkpoint with single-factor conditioning ablations; if a regime is starved, fix the data/loss contract and warm-start rather than discarding prior compute.

### S2 Data and host
- For high padding, slow sampling, variable batches or rank imbalance, follow [Sampler and batching optimization](references/sampler-and-batching.md). Freeze each optimizer update’s draws, including repeats and realized augmentations. Regroup compatible examples by post-transform length under S4 caps with [probe_sampler.py](templates/probe_sampler.py). Audit consumed draws, joint exposure and effective loss weights against the reference manifest.
- Preserve the original whole-update loss denominator across unequal microbatches. Compare FP32 gradients and one update. Treat changes to batch-coupled operations or cross-update sampling as value-changing.
- Target `data_wait_frac < 1%` (measured: `0.10–0.18 ms`, `<0.02%` of step time with `6×6` workers/prefetch and `pin_memory=True`; tune within host CPU/RAM limits).
- Remove per-step `.item()`, `.cpu()`, tensor printing, and unconditional `torch.cuda.synchronize()`. Accumulate detached scalars on-GPU and read once per log window.
- **Deduplicate shared inputs**: when `Q` queries share one input, run the shared encoder / frozen frontend once on `B` unique inputs under `eval()` + `torch.no_grad()` (not `inference_mode` when feeding trainable modules) and expand to `B·Q` afterwards (up to `Q×` less encoder work). Encode side conditioning at its native resolution/rate.
- **Prevent Arrow/`jemalloc` SIGSEGV**: set `JE_ARROW_MALLOC_CONF=background_thread:false` in both the launcher env and package init before `pyarrow` loads; verify zero `jemalloc` threads in `/proc/self/task/*/comm`.

### S3 Precision and Tensor Core geometry
See [references/compile-and-precision.md](references/compile-and-precision.md), sections 1–3.
- Run [templates/audit_bf16.py](templates/audit_bf16.py) in eager mode under BF16 autocast. Fix the **first** unexpected `BF16 → FP32` upcast (often `.mean(..., dtype=torch.float32)` added to a residual without `.to(x.dtype)`); downstream sites usually vanish. Measured: FP32 activation share `27.8% → 16.1%`, zero quality loss.
- Keep genuinely sensitive ops in FP32 intentionally: LayerNorm/RMSNorm stats, pre-softmax attention scores, FFT/spectral/phase math, loss reductions, and optimizer master weights/accumulators.
- Align GEMM dimensions to multiples of 8 (prefer 16/64). Benchmark replacing non-aligned `1×1 Conv2d` with `nn.Linear` on channel-last views.

### S4 Activation memory and batch caps
See [references/memory-and-pipeline.md](references/memory-and-pipeline.md), sections 1–3.
- Split VRAM first: `params + optimizer state` vs. `peak_allocated - static` (measured: `2–3 GB` vs. `55–70+ GB`). When activations dominate, weight/optimizer shrinking barely moves the needle.
- Enable `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for variable-shape workloads.
- Replace binary gradient checkpointing with **4-tier budgeted checkpointing** keyed on per-batch activation elements (`elems / max_elems`: `<=1.0` none, `<=1.25` outer blocks, `<=2.5` full backbone, `>2.5` backbone + stem OOM guard). Calibrate and stress-test with [templates/probe_memory.py](templates/probe_memory.py) (including gradient equality against tier 0). Measured: zero OOM at `61–67 GiB` peak on 96 GB, enabling a `1.67×` wider model at the same step time and lower peak VRAM.
- Enforce three sampler caps together: linear work (`max_dur`/`max_tokens`), quadratic attention cost (`n * max_len²` for padded attention), and explicit per-bucket caps. Pass the **worst-case stress gate** before launching.

### S5 Selective `torch.compile` and stack/hype gates
See [references/compile-and-precision.md](references/compile-and-precision.md), sections 4–6, and [templates/probe_compile.py](templates/probe_compile.py).
- Compile hot trainable blocks selectively (`dynamic=True`); keep shape-exploding ops (e.g., `InstanceNorm2d` specializing 70+ shapes under Inductor) and already-saturated frozen frontends eager unless paired AB/BA proves a win (compiling a frozen 0.6B ViT regressed `+4% to +23%`).
- Raise Dynamo cache/recompile limits (`>= 64` / `>= 256`) before compiling multi-bucket workloads to avoid silent eager fallback.
- Cure recurring dynamic-shape failures:
  1. `GLOBAL_STATE: num_threads` recompile storm / `CheckpointError` after `DataLoader(pin_memory=True)` → snapshot/restore `torch.get_num_threads()` (`SyncThreadsDataLoader`).
  2. Inductor `CantSplit` on `s0 // s1` → reshape `[N, ...] → [B, K, ...]` **outside** compiled boundary; compile explicit 5D entry.
  3. Inductor `CantSplit: C*s not divisible by ((s**2)//s)` → `torch._dynamo.mark_static(x, dim_k)` on tiny discrete axes (`K ∈ {2, 3, 4}`) and matching masks; keep `B, T, F` dynamic.
  4. `CUDA error: invalid configuration argument` in SDPA → batch dim `B*T*F > 65535` (not OOM); chunk eager SDPA `<= 32768` (`safe_sdpa`) or attend directly over small `K`.
- Gate FP8 (`torchao`), FlexAttention, and driver/CUDA/PyTorch upgrades in an isolated venv with single-factor AB/BA; re-run every compile and memory gate after any stack change.

### S6 Long-run operation, optimizer graphs, and resilience
See [references/memory-and-pipeline.md](references/memory-and-pipeline.md) (sections 6–7) and [references/optimizer-and-graphs.md](references/optimizer-and-graphs.md).
- Keep amortized periodic work (`E/N + C/M`) under **2%** of wall-clock: batch eval inference, port CPU neural metrics to batched GPU (verify per-item parity), overlap remaining CPU metrics via a bounded `spawn` pool (never `fork`), and keep top-K (`keep_best`) plus atomic `latest`. Measured: eval `483 s → ~120 s`.
- Select and accelerate the optimizer cleanly: use `AdamW(fused=True)` for baselines/critics, or matrix-orthogonalizing optimizers (`Muon`/`NorMuon`/`Dion` with `native_flatten=True`, protected boundary/zero-init layers, and `AdamW` scalar group) for matrix-heavy backbones; pair long runs with a **WSD** schedule so warm-starts and horizon extensions stay seamless.
- When enabling **CUDA-graph optimizer capture** (`cuda_graph=True`), enforce all four invariants: `zero_grad(set_to_none=False)`, delayed capture until all trainable grads populate plus 1 eager warmup step, live host-to-device LR sync, and pre-allocating zero `.grad` buffers on resume (`N + resume + N == 2N`). Raise Dynamo `recompile_limit >= 64` before constructing compiled optimizers.
- Wrap multi-day jobs in an auto-resume supervisor (`PYTHONFAULTHANDLER=1`, `PYTHONUNBUFFERED=1`, detached `setsid` session, backoff, fail-fast on quick deterministic crashes, atomic checkpoints saving model + EMA + optimizer + scheduler + RNG + consumed sampler position).

### S7 Iterate averaging, loss/critic diagnostics, and surgical continuation
See [references/convergence-and-continuation.md](references/convergence-and-continuation.md) and [templates/probe_continuation.py](templates/probe_continuation.py).
- **Shadow EMA (`<0.2%` step cost, zero activation VRAM)**: maintain an on-device `torch._foreach_lerp_` EMA (`decay ≈ 0.999–0.9999` with warmup ramp), compare `EMA` vs. `raw` to distinguish constant-LR batch noise from capacity saturation, and **initialize cross-stage warm-starts (curriculum shifts, SFT, RL/GAN stages) from `EMA`, never noisy raw iterates**.
- **Cure small-scale Jacobian starvation & ill-posed targets**: audit loss/gradient norms stratified by target scale; pair compressing pointwise losses with foreground-gated scale-invariant structural losses, and **mask deterministic pointwise regression on unobserved/ambiguous generative coordinates** to prevent conditional-mean blur and mode-cheating grid/comb artifacts.
- **Audit critic/discriminator separation (`|D(pos) - D(neg)|` & feature L1)**: an equilibrium scalar critic loss can mask a `99.9%+` dead critic when Lipschitz constraints (`spectral_norm`) contract small-amplitude inputs across layers. Normalize/power-compress small residual inputs and avoid over-contractive stacks on weak signals.
- **Zero-initialized surgical continuation**: insert new modules onto a converged EMA checkpoint without restarting by enforcing (1) bit-exact step-0 output identity, (2) **no multiplicative zero-saddle deadlock** (`<=3`-step gradient wake-up check), (3) explicit `state_dict` key-diff whitelisting (no blind `strict=False`) + `AdamW` routing for zero-init gates, and (4) pinning already-decayed auxiliary schedules at continuation `step=0`.

## Triage: observation → first stage

| Observation | First suspect | Go to |
|---|---|---|
| Fast steps, one capability missing, or hardest split stalls | Empty/starved joint `(task × complexity × mode)` cell, easy-element dilution, or composed-transform bug | S1, S7 |
| `data_wait_frac > 1%` or GPU idle gaps | Loader starvation, host syncs (`.item()`), duplicate shared encode | S2 |
| BF16 uses near-FP32 VRAM or bandwidth-slow | Silent FP32 residual upcast or non-8-mult `1×1 Conv2d` | S3 |
| High padding, sampler skew, rank stragglers or low useful units/s despite little loader wait | Length spread, unbalanced work or batch-dependent sampling | S1, S2, S4 |
| Rare tail OOMs or +25–35% checkpointing tax | Binary checkpointing, missing quadratic cap, fragmentation | S4 |
| Multi-second stalls, `CantSplit`, `CheckpointError`, or SDPA invalid-config | Shape-specializing op, `num_threads` guard, symbolic `K`, SDPA batch > 65535 | S5 |
| Good step ms, slow daily progress, optimizer launch overhead, or overnight death | Serial/CPU eval, un-fused/un-graphed optimizer step, session kill / missing auto-resume, or Arrow `jemalloc` SIGSEGV | S2, S6 |
| Eval plateaus under constant LR, fine/small-scale structure collapses or shows grid/comb artifacts, critic loss sits at equilibrium with 0 gain, or mid-run upgrade needed | Evaluating raw iterates instead of EMA, small-signal Jacobian blind spot / deterministic loss on ambiguous targets, Lipschitz critic contraction, or unpinned continuation schedule | S7 |

## Measurement and acceptance rules
- **Interleaved AB/BA**: fresh process per arm, alternate AB/BA for ≥5 rounds after warmup, verify identical `work_sha256` and useful units. Mixed paired signs = **inconclusive**, whatever the medians say.
- **Sampler changes**: keep the fixed-batch benchmark strict. For regrouping, use the canonical digest of each consumed optimizer update as its work ID. Require end-to-end useful throughput gains, tail stress and distribution checks, and independent convergence checks across ≥3 paired seeds including time to target and rare slices. Follow the [acceptance criteria](references/sampler-and-batching.md#5-accept-or-reject-the-change). Padding savings alone cannot establish speed or quality.
- **Single-factor attribution**: flip one switch per comparison; multi-knob or stack upgrades must be reported as a combined delta with every difference listed.
- **Calibrate sensitive probes for subtle targets**: validate localized/stratified probes on a controlled perturbation ladder (monotonicity + MDE) plus an unrelated-artifact control before comparing candidate arms, paired with hard non-regression veto gates.
- **Per-method gate & root-cause loop**: test each candidate direction independently against one pinned baseline and report immediately; on any miss or veto failure, run independent multi-perspective root-cause diagnosis to decide *retune vs. terminate* before moving on.
- **Combine winners & audit synergy**: merge verified positive directions into one unified config and compare against both the baseline and the best single arm; if combined gain is sub-additive or regresses any veto gate, apply the same root-cause loop to resolve cross-term interference.
- **Charge cold compile**: report compile time and recompile count separately; compute break-even steps `C / d` against expected run length.
- **Claim only what was proven**: state exact replay scope, paired sign count (e.g., `7/7 rounds`), peak VRAM on stress shapes, and stack version.

## File index
- [references/sampler-and-batching.md](references/sampler-and-batching.md): dynamic batching, distribution, gradient weighting, distributed balance and quality checks.
- [templates/probe_sampler.py](templates/probe_sampler.py): single-rank padded batch planner, per-update draw audit and optional PyTorch benchmark adapter.
- [references/compile-and-precision.md](references/compile-and-precision.md): profiler triage, BF16 boundary hygiene, `1×1 Conv2d → Linear`, selective `torch.compile`, `num_threads` guard, `CantSplit` cures, SDPA 65535 chunking, FP8/stack gating.
- [references/memory-and-pipeline.md](references/memory-and-pipeline.md): VRAM split, 4-tier checkpointing, quadratic batch caps, zero-stall DataLoader, shared-input dedup, Arrow `jemalloc` SIGSEGV cure, GPU-batched eval, CUDA-graph resume parity, resilient runner, supervision gate.
- [references/optimizer-and-graphs.md](references/optimizer-and-graphs.md): optimizer family selection, matrix/scalar routing, `FailOnRecompileLimitHit`, CUDA-graph optimizer capture (4 invariants), and WSD scheduling.
- [references/convergence-and-continuation.md](references/convergence-and-continuation.md): Shadow EMA & cross-stage warm-starts, small-scale Jacobian starvation & ambiguous-target masking, silent Lipschitz critic collapse, joint regime alignment, zero-init surgical continuation, and iterative direction validation, root-cause loops, and winner combination.
- [references/root-causes.md](references/root-causes.md): Symptom → Root Cause → Fix → Check cheatsheet, hype traps, and minimum evidence checklist.
- [templates/bench_ab.py](templates/bench_ab.py): fresh-process interleaved AB/BA benchmark with `work_sha256` verification, synchronized breakdown mode, and `StepTimer` library helper.
- [templates/audit_bf16.py](templates/audit_bf16.py): eager BF16 autocast activation-dtype leak detector (first upcast site + leaf FP32 share) and Tensor Core geometry auditor.
- [templates/probe_compile.py](templates/probe_compile.py): dynamic-shape `torch.compile`/Inductor probe, version-safe Dynamo cache helper, `SyncThreadsDataLoader`, `safe_sdpa`, and Arrow `jemalloc` thread check.
- [templates/probe_memory.py](templates/probe_memory.py): 4-tier checkpoint policy stress runner across alternating shapes with peak VRAM caps and tier-0 gradient equality check.
- [templates/probe_continuation.py](templates/probe_continuation.py): `ShadowEMA`, strict surgical warm-start key-diff & step-0 identity check, 3-step zero-saddle deadlock detector, and critic separation auditor.
