# Optimizer selection, parameter routing, and CUDA-graph capture

Choosing the right optimizer family and how its `step()` executes affects both **convergence per step** and **wall-clock ms/step**. Optimizer family changes are **value-changing** (gate on a fixed-step loss/eval trajectory); execution-path changes (`fused=True`, `native_flatten=True`, CUDA-graph capture) are **value-preserving** (gate on paired AB/BA speed plus step-for-step parity).

## 1. Choosing the optimizer family

| Workload / module | Default choice | Why |
|---|---|---|
| Baselines, GAN discriminators, embedding- or 1D-heavy models | `AdamW(fused=True)` | Robust, minimal tuning, single fused multi-tensor kernel |
| Hidden 2D weight matrices in Transformer / Conv backbones | Matrix-orthogonalizing (`Muon` / `NorMuon` / `Dion` family) + `AdamW` scalar group | Orthogonalized matrix updates often converge faster per step on dense hidden projections; requires a fixed-step quality gate |
| Lightweight mixing weights on a frozen frontend (e.g., layer logits) | Same scalar group with `lr_mult` (e.g. `5–10×`) | Tiny 1D logits move too slowly at backbone LR |

### Hybrid matrix vs. scalar parameter routing

Matrix-orthogonalizing optimizers must **not** be applied blindly to every parameter tensor. Split trainable parameters into two groups with strict guardrails:

1. **`matrix` group (orthogonalized)**:
   - Hidden 2D `nn.Linear` weights.
   - Optionally hidden `Conv1d` / `Conv2d` (`groups == 1`) flattened via a **shared-storage 2D view** `[out_channels, in_channels * k...]` (`flatten_conv` / `native_flatten=True`).
2. **`scalar` group (`AdamW`, typically `scalar_lr ≈ 0.3×` matrix LR + width-invariant `adjust_lr=rms_norm`)**:
   - All 1D parameters (`p.ndim < 2`), biases, normalization weights/scales, embeddings, and SSM/FiLM scalars (`weight_decay = 0.0` on all of these).
   - **Protected boundary layers (`conv_exclude` / `matrix_exclude`)**: input stems, final output projection layers, zero-initialized residual bypasses, and auxiliary heads. Orthogonalizing output heads or zero-init residual gates degrades early stability.

When applying per-submodule `lr_mult` or `freeze`, match on **exact module boundaries** so `block.1` never collides with `block.10`:

```python
def has_prefix(name: str, prefix: str) -> bool:
    p = prefix.rstrip(".")
    return name == p or name.startswith(p + ".")
```

## 2. Eliminating optimizer step overhead

On fast GPUs with 150–400 parameter tensors, an unoptimized `optimizer.step()` launches hundreds of tiny kernels per step (especially multi-step Newton-Schulz orthogonalization in Muon/NorMuon), creating visible CPU launch gaps in the `update` bucket. Progress through four tiers:

1. **Multi-tensor / fused kernels**: `torch.optim.AdamW(..., fused=True)`.
2. **Native flattening (`native_flatten=True`)**: avoid Python wrapper optimizers that copy views/state dicts every step for 4D conv weights; pass `flatten=True` natively into the optimizer so tensors keep fixed storage pointers and stay CUDA-graph compatible.
3. **Compiled inner kernels + raised Dynamo limits**: optimizers such as `dion` / `NorMuon` internally use `torch.compile(fullgraph=True)` per distinct matrix shape. Heterogeneous backbones (e.g., `64×512`, `192×512`, `256×4`, `36×256`) quickly exceed Dynamo's default limit of `8` and crash with `FailOnRecompileLimitHit`. Always raise `recompile_limit` and `cache_size_limit >= 64` *before* constructing compiled optimizers.
4. **CUDA Graph capture (`cuda_graph=True`)**: collapses hundreds of per-parameter optimizer kernel launches into a single GPU graph replay.

## 3. CUDA Graph capture for `optimizer.step()` — four mandatory invariants

Capturing `optimizer.step()` into a CUDA Graph breaks in subtle ways on real models with conditional branches, lazy JIT, LR schedules, and checkpoint resumes. Enforce all four invariants:

### Invariant 1: Stable `.grad` addresses (`zero_grad(set_to_none=False)`)
A CUDA Graph records raw GPU pointers. Calling `zero_grad(set_to_none=True)` frees and reallocates `.grad` buffers at different addresses on subsequent steps, causing stale-pointer corruption or capture mismatch. Zero gradients **in place** (`set_to_none=False`).

### Invariant 2: Delay capture until all grads populate + 1 extra eager step
On models with conditional branches (e.g., multi-stream layers skipped when `K=1`, MoE experts, or task-gated heads), early steps may leave some trainable parameters with `p.grad is None`. Furthermore, the first step where a parameter becomes active may trigger lazy optimizer state allocation or Triton/Inductor JIT compilation—both of which crash inside `torch.cuda.CUDAGraph` capture.

```python
class SafeCudaGraphStep:
    """Delay CUDA graph capture until all trainable grads exist AND 1 eager warmup step finishes."""

    def __init__(self, optimizer, warmup_steps: int = 5):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self._step_count = 0
        self._all_grads_warmed = False
        self._graph = None

    def step(self):
        if self._step_count < self.warmup_steps:
            self.optimizer.step()
        elif self._graph is None:
            missing = any(
                p.requires_grad and p.grad is None
                for g in self.optimizer.param_groups
                for p in g["params"]
            )
            if missing:
                self.optimizer.step()
            elif not self._all_grads_warmed:
                # Finish lazy state init & Triton/Inductor compile OUTSIDE graph capture.
                self.optimizer.step()
                self._all_grads_warmed = True
            else:
                self._capture()
        else:
            self._sync_host_hyperparams()
            self._graph.replay()
            self._advance_host_step_counters()
        self._step_count += 1
```

### Invariant 3: Live host-to-device hyperparameter sync
A captured CUDA Graph cannot read mutated Python floats in `group["lr"]`. The optimizer must copy scheduled scalars (LR, step counters) into **static 0-D GPU tensors** before `_graph.replay()`, and advance host step counters after replay. Verify with a unit test that changing `group["lr"]` (e.g., to `0.0` or `10×`) actually changes parameter updates during graph replay.

### Invariant 4: Skipped-branch resume parity (`N + resume + N == 2N`)
In an uninterrupted run using `zero_grad(set_to_none=False)`, every parameter activated in earlier steps retains an allocated zero `.grad` buffer even on steps where its branch is skipped. After loading a checkpoint, `.grad` starts as `None`; if the first resumed step skips a conditional branch, CUDA-graph replay fails or changes weight-decay/momentum semantics.

Fix on resume (after `opt.load_state_dict(...)`):

```python
for grp in opt.param_groups:
    for p in grp["params"]:
        if p.requires_grad and p.grad is None and bool(opt.state.get(p)):
            p.grad = torch.zeros_like(p, memory_format=torch.preserve_format)
```

Verify with a regression test across the exact boundary:
```text
Step A  Branch active -> update
Save    Persist model + optimizer + scheduler + RNG
Step B  Branch skipped -> update (uninterrupted reference)
Reload  Restore checkpoint + pre-allocate zero grads -> run Step B
Check   Parameters, optimizer state, and next-step loss match
```

## 4. LR schedule choice for iterative long runs (WSD vs. Cosine)

For multi-day runs where you plan to inspect early checkpoints, fix data issues, or decide dynamically whether to train 1 vs. 2+ epochs, prefer **WSD (Warmup–Stable–Decay)** over fixed-horizon cosine annealing:

- **Warmup** (`1–3%` of steps): linear ramp to peak LR.
- **Stable plateau** (`~80%` of steps): constant peak LR; checkpoints remain warm-startable and you can extend `max_steps` or apply a data hotfix without restarting from zero or fighting an already-decayed LR. **Always pair WSD with an on-device Shadow EMA** (`decay ≈ 0.9995`, `eval_ema=True`) and warm-start downstream stages from EMA (`init_from_ema=True`): constant peak LR keeps raw weights oscillating in high-curvature directions, whereas Shadow EMA recovers `+0.5 to +1.4 dB` of cooldown-equivalent quality continuously throughout the plateau (see [convergence-and-continuation.md](convergence-and-continuation.md), section 1).
- **Decay** (final `~15–20%`): linear or cosine cooldown to `min_ratio` (e.g., `0.05×`) once training convergence and data quality are confirmed.
