# Root causes, hype traps, and minimum evidence checklist

Treat every entry as a hypothesis until the discriminating check reproduces it.

## 1. Symptom → Root cause → Fix → Check

| Symptom | Likely root cause | Fix | Discriminating check |
|---|---|---|---|
| Identical code varies >10% across runs | Shared-host load or thermal drift | Interleave AB/BA in fresh processes, discard warm-up | Paired signs agree in every kept round (`bench_ab.py`) |
| Faster kernel, unchanged wall-clock | Small share of critical path | Check Amdahl ceiling `1/(1 - p + p/r)` before rewriting | Synchronized 4-bucket breakdown |
| High GPU util, low FLOP/s | Bandwidth-bound or small ops | Reduce FP32 traffic, fuse hot blocks, improve layout | Profiler bytes moved & kernel table |
| Hidden per-step host gaps | `.item()` / `.cpu()` / sync inside hot step | Accumulate detached scalars on GPU; log per window | `update+sync` bucket drops |
| BF16 uses near-FP32 VRAM/bandwidth | Silent FP32 reduction/mask joined residual stream | `.to(x.dtype)` immediately after FP32 math | `audit_bf16.py`: zero unexpected `BF16→FP32` sites |
| `1×1 Conv2d` slow under BF16 | Non-multiple-of-8 channels miss Tensor Core path | Channel-last `nn.Linear`; align dims to 8/16/64 | Isolated layer timing (incl. permute) + AB/BA |
| Compile on, speed equals eager | Default `cache_size_limit=8` hit → silent eager fallback | Bound shape variants, raise cache/recompile limits (≥64 / ≥256) | `TORCH_LOGS=recompiles` flattens, 0 fallbacks |
| Periodic multi-second compile stalls | Shape-specializing op (e.g. `InstanceNorm2d`) inside compiled region | Exclude offending submodule; compile hot blocks selectively | Recompile counter flat after bucket sweep |
| Recompiles naming `num_threads`; `CheckpointError` | `DataLoader(pin_memory=True)` mutates ATen `num_threads` | Snapshot/restore `torch.get_num_threads()` (`SyncThreadsDataLoader`) | Thread count unchanged before/after first batch |
| Inductor `CantSplit` on `s0 // s1` | Grouping reshape `[N,...]→[N//K,K,...]` inside dynamic graph | Reshape outside compiled boundary; compile explicit 5D `[B,K,...]` | `probe_compile.py` passes across dynamic `B,T,F` |
| Inductor `CantSplit: C*s not divisible by ((s**2)//s)` | Tiny discrete axis `K ∈ {2,3,4}` traced symbolically | `torch._dynamo.mark_static(x, dim_k)` on input & masks every call | Compiles `<= len(K)` graphs; `B,T,F` stay dynamic |
| `CUDA error: invalid configuration argument` in SDPA | Flattened batch `B*T*F > 65535` hits `gridDim.z` limit (not OOM) | Chunk eager SDPA `<= 32768` (`safe_sdpa`) or direct small-`K` attn | Stress test with `B*T*F > 65535` passes |
| Compiled frozen frontend is slower | GEMM-bound encoder pays guards with no fusion win | Leave frozen frontend eager (`eval()` + `no_grad()` + input dedup) | Paired AB/BA (measured `+4%..+23%` regression) |
| FP8 slows narrow/medium model | Quantize/dequantize overhead exceeds GEMM saving | Keep BF16 on dims 64–192; gate FP8 on large GEMMs only | Paired AB/BA on representative shapes |
| Few trainable params, huge peak VRAM | Retained activations dominate over weights/optimizer | Split static vs. peak; apply 4-tier checkpointing + BF16 hygiene | `probe_memory.py` peak delta across tiers |
| OOM only on rare tail batches | Binary checkpointing or missing quadratic/bucket caps | 4-tier `max_elems` budget + `n*L²` cap + per-bucket caps | Worst-case synthetic stress gate passes at `<85%` |
| OOM with gigabytes reserved-unallocated | Allocator fragmentation under variable shapes | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | Alternating small/large replay in `probe_memory.py` |
| +25–35% step time with checkpointing | Binary checkpointing taxing small batches | Disable checkpointing below calibrated `max_elems` (tier 0) | Tier histogram: tier 0 covers majority of steps |
| Encoder time scales with query count `Q` | Shared input re-encoded per query | Encode `B` unique inputs once, gather/expand to `B*Q` | Encoder calls/step equal unique inputs |
| Silent `SIGSEGV` after Parquet/Arrow read | `pyarrow` `jemalloc_bg_thd` collides with `fork()` / Inductor | Set `JE_ARROW_MALLOC_CONF=background_thread:false` at import + env | Subprocess check: 0 `jemalloc` threads in `/proc/self/task` |
| Good step ms, slow daily progress | Unamortized serial/CPU online eval or ckpt I/O | Batch GPU eval, port neural metrics to GPU, `spawn` CPU pool | `(E/N + C/M) / (s + E/N + C/M) < 2%` |
| `FailOnRecompileLimitHit` inside `dion`/`NorMuon` optimizer | Compiled optimizer sees >8 distinct weight shapes across heterogeneous layers | Raise `dynamo.config.recompile_limit` & `cache_size_limit >= 64` before optimizer init | Optimizer step completes cleanly across all layers |
| CUDA-graph optimizer crashes during capture | Lazy state alloc, Triton JIT, or `None` grad on conditional branch inside capture | Wait until all trainable `.grad` populate + run 1 extra eager `step()` before capture | Capture succeeds with conditional branches active & skipped |
| LR schedule stops working under CUDA-graph optimizer | Captured graph ignores mutated Python float `group["lr"]` | Sync LR & step counters into static 0-D device buffers before `_graph.replay()` | Unit test: setting `lr=0` freezes weights during graph replay |
| First step after CUDA-graph resume diverges/fails | Skipped conditional branch has `.grad=None` vs. zero buffer | Pre-allocate `torch.zeros_like(p)` for previously active params | `N + resume + N` matches uninterrupted `2N` |
| Loss falls, one capability or hardest split stalls | Starved joint `(task × complexity × mode)` cell, easy-element dilution, or composed-transform bug | Audit 3D joint exposure & composed-transform invariants; reweight hard elements | Joint cross-tab + pairwise transform property test |
| Validation plateaus early during constant-LR WSD | Evaluating noisy raw iterates; or cross-stage warm-start loaded raw weights instead of EMA | Maintain `ShadowEMA` (`torch._foreach_lerp_`), evaluate EMA, and warm-start stages from EMA | Positive `EMA - raw` gap on WSD plateau |
| Small-scale / tail slice stays near zero despite falling loss | Compressing/squared pointwise loss starves small-amplitude Jacobian (`>100–1,000×` weaker grad) | Add foreground-gated scale-invariant multi-resolution structural loss | Stratified per-scale error & grad norm recover |
| Ambiguous/unobserved region blurs or forms grid/comb artifacts | Deterministic `L1`/`L2` regression fights coarse energy/structural loss on one-to-many regions | Mask pointwise regression on unobserved regions; use structural/distributional supervision | Artifact periodicity vanishes on paired A/B |
| Critic/discriminator loss sits at equilibrium with zero perceptual gain | Deep `spectral_norm` (`||W||_2 <= 1`) contracts small-amplitude inputs to `~0`, leaving constant bias | Normalize/power-compress residual inputs; use unconstrained scale (`weight_norm`) + grad clip | `probe_continuation.py`: `|D(pos) - D(neg)|` & feature L1 >> `1e-3` |
| Hot-plugged zero-init module never learns (`grad == 0`) | Two zero-init linear maps multiplied in series (multiplicative zero-saddle deadlock) | Ensure outer zero-init gate sees non-zero input; verify with `<=3`-step wakeup test | `check_gradient_wakeup` passes for all new params |
| Loss spikes or features regress at Stage-2 warm-start `step 0` | Local-step auxiliary schedule reset to initial high weight at `step=0` | Pin already-decayed auxiliary weights to converged floor; brief LR re-warmup from EMA | Continuation step-0 sub-losses match Stage-1 end |
| Subtle failure mode invisible on global metrics | Coarse average dilutes localized/tail failures or conflates unrelated distortion | Calibrate localized/stratified probe on perturbation ladder + unrelated-artifact control | Monotonic ladder + strong unrelated-artifact rejection |
| Combining individually winning changes fails to beat best single arm | Gradient domination, competing objectives, or schedule interference across terms | Validate each direction vs. pinned baseline first; run independent root-cause diagnosis on combined grads & trade-offs | Unified run beats best single arm on paired CI with zero veto regressions |

## 2. Hype traps
- **"Compile the whole model."** Selective hot-block compilation wins; full-model compile buys shape-specialization storms and crashes.
- **"Compile the frozen encoder too."** Saturated large-GEMM frontends want `no_grad()` and shared-input deduplication, not dynamic guards.
- **"FP8 is free speed."** Only for compute-bound large GEMMs (`dim >= 512–1024`, mult of 16); value-changing and often slower on narrow layers.
- **"Newer PyTorch is automatically faster."** Test in an isolated venv and re-run every compile/memory gate; new releases move which ops specialize.
- **"Turn on gradient checkpointing."** It is a per-batch activation budget decision, not a global boolean.
- **"100% GPU utilization means compute-bound."** Utilization only means *some* kernel is active; bandwidth-bound FP32 leaks also show 100%.
- **"More DataLoader workers."** Past the CPU knee, extra workers steal cores from the main thread and Inductor workers. Watch `data_wait_frac`, not worker count.
- **"The loss curve looks fine."** Aggregate loss hides starved joint conditioning cells, small-signal Jacobian blind spots, and contradictory composed augmentations; audit joint exposure, stratified errors, and early checkpoints.
- **"Validation has plateaued—time to stop or shrink the model."** Under constant peak LR (WSD), raw iterates oscillate across batch noise while Shadow EMA keeps climbing; compare `EMA` vs. `raw` and warm-start downstream stages from EMA.
- **"Critic/discriminator loss is near equilibrium, so adversarial training is working."** A constant-output dead critic produces the exact same equilibrium scalar loss when `spectral_norm` contracts small inputs to zero; always log `|D(pos) - D(neg)|` and intermediate feature distance.
- **"Stack all promising ideas into one run to save GPU hours."** Unverified stacking hides which change helped, which hurt, and whether two good ideas cancel out; isolate against one pinned baseline, diagnose misses before retuning or terminating, and audit synergy explicitly when combining winners.
- **"Median improved."** Without consistent paired signs across interleaved AB/BA rounds, the result is inconclusive.

## 3. Minimum evidence for a performance claim

```text
Identity    git rev + diff, command, GPU/driver/CUDA/PyTorch/Triton, env flags
Work        replay batch IDs, work_sha256, useful units, task/shape distribution
Timing      warmup count, raw interleaved AB/BA rounds, paired signs, cold compile cost
Memory      static vs. peak allocated/reserved on stress shapes, declared headroom
Quality     fixed eval set, tolerances, gradient/loss/metric parity (if value-changing)
Operation   amortized eval + ckpt fraction, forced kill-and-resume + next-batch check
Verdict     ACCEPTED | REJECTED | INCONCLUSIVE (with measured reason)
```
