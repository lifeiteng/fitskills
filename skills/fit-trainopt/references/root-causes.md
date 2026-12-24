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
| Loss falls, one task/mode stays dead or hardest split stalls | 0%-coverage branch, `<2%` batch-coupled mode, `~12%` overlap dilution, or GT transform conflict | Audit 3D `(task × N × mode)` exposure & composed GT invariants; reweight hard frames (`boost=2.5`) | Coverage cross-tab + composed-transform invariant test |
| Validation plateaus early during constant-LR WSD | Evaluating noisy raw iterates; or `init_from` loaded raw weights instead of EMA | Maintain `ShadowEMA` (`torch._foreach_lerp_`), `eval_ema=True`, and `init_from_ema=True` | `EMA - raw` gap check (+0.5..+1.4 dB on WSD plateau) |
| Low-energy / high-frequency band stays dead (`-6..-12 dB`) | Pointwise `log1p(x)^2` MSE has `>1,000×` gradient blind spot for `x << 1` | Add active-gated multi-scale sub-band log-energy envelope loss | Sub-band energy error & LSD drop on paired A/B |
| Unobserved generative region has waxy plumes or 2/4-bin comb artifacts | Deterministic `phase`/`complex` loss fights coarse band-energy loss on missing input regions | Mask pointwise `complex`/`phase` on missing regions; use multi-scale energy + GAN feat match | Subpixel odd/even bin disparity drops to ~0 dB |
| Stage-2 GAN `d_loss ≈ 0.50` but perceptual quality doesn't improve | `spectral_norm` (`||W||_2 <= 1`) contracts small (`~1e-4`) inputs to `~1e-7`, leaving constant bias `0.5` | Power-compress discriminator input (`|S|^0.3`) + `weight_norm` + `grad_clip_d` | `probe_continuation.py`: `|d_real - d_fake|` & `|fmap_diff|` >> `1e-3` |
| Newly hot-plugged zero-init module never learns (`grad == 0`) | Two zero-init linear layers multiplied in series (double-zero saddle deadlock) | Use additive/FiLM path into outer zero-init gate; run 3-step wakeup test | `check_gradient_wakeup` passes for all new params in `<=3` steps |
| Loss spikes or representation degrades at `init_from` continuation `step 0` | Local-step schedule (e.g. decayed `aux_mag` `0.50→0.015`) reset to `0.50` at local `step=0` | Pin already-decayed auxiliary weights to converged floor; warm-start from `EMA` | Continuation step-0 sub-losses match Epoch-1 end |

## 2. Hype traps
- **"Compile the whole model."** Selective hot-block compilation wins; full-model compile buys shape-specialization storms and crashes.
- **"Compile the frozen encoder too."** Saturated large-GEMM frontends want `no_grad()` and shared-input deduplication, not dynamic guards.
- **"FP8 is free speed."** Only for compute-bound large GEMMs (`dim >= 512–1024`, mult of 16); value-changing and often slower on narrow layers.
- **"Newer PyTorch is automatically faster."** Test in an isolated venv and re-run every compile/memory gate; new releases move which ops specialize.
- **"Turn on gradient checkpointing."** It is a per-batch activation budget decision, not a global boolean.
- **"100% GPU utilization means compute-bound."** Utilization only means *some* kernel is active; bandwidth-bound FP32 leaks also show 100%.
- **"More DataLoader workers."** Past the CPU knee, extra workers steal cores from the main thread and Inductor workers. Watch `data_wait_frac`, not worker count.
- **"The loss curve looks fine."** Aggregate loss hides 0%-coverage conditioning cells, `>1,000×` small-signal gradient blind spots, and contradictory composed augmentations; audit 3D exposure, per-band errors, and early checkpoints.
- **"Validation has plateaued—time to stop or shrink the model."** Under constant peak LR (WSD), raw iterates bounce across batch noise while Shadow EMA is still climbing strongly; always evaluate EMA and warm-start new stages from EMA.
- **"GAN `d_loss` is 0.50, so G and D are in healthy equilibrium."** `d_real = 0.50, d_fake = 0.50` also produces `d_loss = 0.50` when `spectral_norm` contracts small inputs to zero; always log `|d_real - d_fake|` and `|fmap_fake - fmap_real|`.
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
