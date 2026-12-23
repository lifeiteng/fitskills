# Precision, Tensor Core geometry, and dynamic-shape `torch.compile`

Compiler flags and Inductor lowering vary across PyTorch releases; verify attribute names and guard logs on your installed version. Measured examples below come from PyTorch 2.14.1+cu130 on Blackwell `sm_120`.

## 1. Establish what the GPU is doing

Capture a short steady-state CPU + CUDA trace before rewriting kernels (and a separate trace on a slow shape transition). Disable shape/memory profiling during throughput benchmarks.

```python
from torch.profiler import ProfilerActivity, profile, record_function

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
) as prof:
    for _ in range(5):
        with record_function("train_step"):
            train_step()

print(prof.key_averages(group_by_input_shape=True).table(
    sort_by="self_cuda_time_total", row_limit=25
))
```

| Dominant trace pattern | Likely regime | Next lever |
|---|---|---|
| Large GEMMs saturating GPU power/SMs | Compute-bound | Native CUDA/PyTorch stack, aligned dims, empirically gated FP8 |
| Many elementwise, norm, or small conv kernels | Memory-bandwidth bound | Eliminate FP32 leaks, channel-last `Linear`, selective fusion (`torch.compile`) |
| Tiny kernels separated by CPU gaps | Launch / dispatch bound | Remove `.item()` syncs, compile hot blocks, CUDA-graph optimizer |
| Long pauses on specific input shapes | Recompile / autotune | Inspect `TORCH_LOGS=recompiles,graph_breaks,guards` |

Estimate the Amdahl ceiling before investing engineering time: a region taking fraction `p` of wall time sped up by `r×` gives at most `1 / (1 - p + p / r)` end-to-end (2× faster on 10% of wall time yields ≤ 5.3%).

## 2. BF16 autocast hygiene: eliminate silent FP32 activation streams

Under `torch.amp.autocast("cuda", dtype=torch.bfloat16)`, autocast sets dtypes per op while ordinary type promotion handles residual additions: `bf16 + fp32 → fp32`. One FP32 reduction or scale tensor added into a residual promotes the entire downstream stream to FP32—doubling activation bytes and halving effective bandwidth.

```python
# BAD: promotes residual stream to FP32 for all downstream layers
stats = x.mean(dim=-1, keepdim=True, dtype=torch.float32)
y = x + self.proj(x) - stats  # float32!

# GOOD: accumulate in FP32 for numerical stability, cast back immediately
stats = x.mean(dim=-1, keepdim=True, dtype=torch.float32).to(x.dtype)
y = x + self.proj(x) - stats  # stays bfloat16
```

Common silent-promotion sites to check first:
- Reductions with explicit `dtype=torch.float32` (or unqualified `.sum()`/`.mean()` whose autocast policy returns FP32).
- Residual additions after normalization, pooling, interpolation, or conditioning FiLM/gating.
- Position tables, masks, learned scalars, or frozen encoder outputs materialized in FP32.

Procedure:
1. Run [templates/audit_bf16.py](../templates/audit_bf16.py) in **eager mode** (hooks cannot observe inside compiled graphs) on a real batch under BF16 autocast.
2. Fix the **first** unexpected `BF16 → FP32` site; downstream leaks usually disappear automatically.
3. Track leaf FP32 activation fraction as a regression metric (measured on a 482M multi-task model: **27.8% → 16.1%** with zero quality loss).

Keep genuinely sensitive math in FP32 intentionally:
- Normalization statistics (LayerNorm / RMSNorm / GroupNorm), casting the normalized output back to `x.dtype`.
- Explicit attention scores before softmax (`with torch.autocast("cuda", enabled=False): scores = q.float() @ k.float().T`, then cast probabilities back to `v.dtype`). Note: casting an already-rounded BF16 score matrix to FP32 cannot recover lost bits.
- Spectral / phase / complex arithmetic (STFT, iSTFT, FFT, complex masks, log-magnitude/phase losses).
- Loss reductions and optimizer master weights/accumulators.

## 3. Tensor Core geometry: `1×1 Conv2d` → channel-last `nn.Linear`

`nn.Conv2d(C_in, C_out, kernel_size=1)` on small or non-multiple-of-8 channel counts frequently falls back to slow cuDNN / implicit-GEMM paths under BF16.

```python
# Equivalent pointwise projection for groups=1, stride=1, padding=0
lin = torch.nn.Linear(conv.in_channels, conv.out_channels, bias=conv.bias is not None)
with torch.no_grad():
    lin.weight.copy_(conv.weight[:, :, 0, 0])
    if conv.bias is not None:
        lin.bias.copy_(conv.bias)

# x: [B, C_in, H, W] -> channel-last -> Linear -> [B, C_out, H, W]
y = lin(x.movedim(1, -1)).movedim(-1, 1)
```

- Always time including any layout permutation, and verify both output and gradient parity.
- Where architecture allows, align hidden dims, head dims, and MLP widths to multiples of **8** (prefer **16** or **64**). Alignment is necessary but not sufficient—confirm the selected kernel in a profiler trace.

## 4. Selective `torch.compile` and Dynamo cache hygiene

On heterogeneous or variable-shape models, wrapping the entire model in `torch.compile(model, dynamic=True)` usually degrades throughput via graph breaks, specialization storms, or overhead on already-saturated subgraphs.

```
Eager     DataLoader → collation → shape bookkeeping → shared frozen frontend
Compiled  Hot repeated trainable blocks (transformer / attention / FFN) with dynamic=True
Eager     Shape-exploding ops (e.g. InstanceNorm2d) → irregular heads → logging / eval
```

- **Hot blocks capture most of the win**: compiling repeated transformer/attention blocks selectively captured ~80%+ of achievable fusion speedup in measured runs.
- **Exclude shape-exploding ops**: `InstanceNorm2d` under PyTorch 2.14 Inductor specialized **70+ static shapes**, causing periodic multi-second stalls; leaving the codec eager (`compile_codec=false`) eliminated stalls and locked steady `~755–860 ms/step`.
- **Gate compiling frozen frontends**: compiling a frozen 0.6B ViT with `dynamic=True` **regressed step time by +4% to +23%** (GEMMs were already saturated; symbolic guards added overhead). Keep frozen frontends eager under `eval()` + `torch.no_grad()` unless paired A/B proves a win.

### Inspect guards and raise cache limits safely

Run `TORCH_LOGS="recompiles,graph_breaks,guards"` on a replay of all shape buckets. Multi-bucket dynamic workloads routinely exceed Dynamo's default limit (`8`), causing **silent fallback to eager**. Once the specialization count is verified bounded (not unbounded shape growth), raise the limits before compiling (using version-safe attribute lookup, implemented in [templates/probe_compile.py](../templates/probe_compile.py)):

```python
import torch._dynamo as dynamo

cfg = dynamo.config
for attr, target in (
    ("cache_size_limit", 64),
    ("recompile_limit", 64),
    ("accumulated_cache_size_limit", 256),
    ("accumulated_recompile_limit", 256),
):
    if hasattr(cfg, attr):
        setattr(cfg, attr, max(int(getattr(cfg, attr)), target))
```

Calculate break-even steps: if steady-state saves `d` seconds/step and cold compile costs `C` seconds, break-even is `C / d` steps. If recompiles do not flatten after seeing every bucket once, shrink the compiled boundary.

## 5. Curing dynamic-shape `torch.compile` failures

### Failure A: `GLOBAL_STATE: num_threads` recompile storm & `CheckpointError`
Initializing `DataLoader(pin_memory=True)` can mutate ATen's intra-op thread count (`torch.get_num_threads()`), tripping Dynamo's `GLOBAL_STATE: num_threads` guard and causing activation-checkpoint recomputation mismatches (`CheckpointError`).

Fix: snapshot and restore `torch.get_num_threads()` around iterator creation and re-assert on the first yielded batches (`SyncThreadsDataLoader` in [templates/probe_compile.py](../templates/probe_compile.py)).

### Failure B: Inductor `CantSplit` on symbolic floor-division (`s0 // s1`)
Reshaping flattened `[N, C, T, F]` to `[N // K, K, C, T, F]` inside a `dynamic=True` compiled region creates symbolic floor-division `s0 // s1` that Inductor cannot tile/split.

Fix: perform the grouping reshape **outside** the compiled boundary and compile the explicit 5D `[B, K, C, T, F]` entry function.

### Failure C: Inductor `CantSplit` on a tiny symbolic axis (`((K**2)//K)` vs `C*K`)
Even with an explicit 5D input `[B, K, C, T, F]`, tracing a tiny discrete axis `K ∈ {2, 3, 4}` (e.g., streams, query groups) symbolically makes attention emit `(s7**2)//s7`, crashing downstream fusion with:
`CantSplit: 192*s7 not divisible by ((s7**2)//s7)`.

Fix: mark only the tiny discrete axis static on **every participating tensor** (including masks) right before entering the compiled call (and inside the function when `torch.compiler.is_compiling()`):

```python
torch._dynamo.mark_static(x_5d, 1)
if mask_5d is not None:
    torch._dynamo.mark_static(mask_5d, 1)
y_5d = compiled_block(x_5d, mask_5d)
```

This specializes only the 3 small integer constants (`K = 2, 3, 4`)—allowing Triton to unroll the small loop—while keeping `B`, `T`, and `F` 100% dynamic. General rule: specialize axes with few tiny discrete values; keep broad axes dynamic.

### Failure D: CUDA SDPA 65535 batch-grid overflow
Flattening `(B * T * F)` as the batch dimension of `F.scaled_dot_product_attention` hits CUDA's `gridDim.z <= 65535` hardware ceiling on long/high-resolution batches, raising `CUDA error: invalid configuration argument` (**not** OOM).

- **Eager fix**: chunk the independent leading batch axis to `<= 32768` (`safe_sdpa` in [templates/probe_compile.py](../templates/probe_compile.py)), slicing any per-batch 4D `attn_mask` identically. Never chunk along the key/sequence axis (that alters softmax normalization).
- **Compiled fix**: for tiny sequence lengths (`K <= 16`), compute direct `q @ k.T` → FP32 softmax → `@ v` inside the compiled region so Inductor fuses the block without calling SDPA's 3D grid launch.

## 6. Gating FP8, FlexAttention, and stack upgrades

| Candidate | When it can pay | Gate before adopting |
|---|---|---|
| FP8 (`torchao` Float8) | Compute-bound large GEMMs (`dim >= 512–1024`, mult of 16) | Value-changing: paired AB/BA + loss/eval parity. On narrow bandwidth-bound dims (`64–192`), cast/scale overhead gave negative/negligible gain → keep OFF. |
| FlexAttention | Custom score-mod or block-sparse masks not fused by standard SDPA | Paired AB/BA on real shapes vs. standard fused SDPA. |
| Driver / CUDA / PyTorch upgrade | New GPU arch needing native kernels (e.g. Blackwell `sm_120` + CUDA 13 + PyTorch 2.14.1) | Build an **isolated venv**, run unchanged code AB/BA (eager then compiled), and **re-run all compile/memory stress gates** (new releases can move which ops specialize). |
