# Activation memory, data pipeline, online eval, and resilient operation

Empirical thresholds below (e.g., `max_elems=650,000` on 96 GB, `6×6` loader workers/prefetch) are hardware- and workload-specific examples. Calibrate them on your target GPU using the procedures below.

## 1. VRAM attribution: static state vs. dynamic activations

Always separate static footprint from transient activation demand after the first optimizer update (when optimizer moments are materialized):

```python
static_b = (
    sum(p.numel() * p.element_size() for p in model.parameters())
    + sum(
        t.numel() * t.element_size()
        for st in opt.state.values()
        for t in st.values()
        if isinstance(t, torch.Tensor)
    )
)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
train_one_step(worst_batch)
torch.cuda.synchronize()
peak_alloc = torch.cuda.max_memory_allocated()
peak_resv = torch.cuda.max_memory_reserved()
est_acts = max(0, peak_alloc - static_b)
```

In a measured 482M-total / 9.84M-trainable model, weights + optimizer used only **2–3 GB** while variable-shape activations consumed **55–70+ GB**. When activations dominate, shrinking weights/optimizer barely moves peak VRAM; activation budgeting, BF16 hygiene, and shared-input dedup are the primary levers.

For variable-shape batches, prevent allocator fragmentation OOMs before Python starts:
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```
Do **not** call `torch.cuda.empty_cache()` inside the training loop: it stalls execution and cannot free live activations.

## 2. Dynamic 4-tier activation checkpointing

Binary checkpointing fails at both settings on dynamic shapes: always-on taxes typical small batches by **+25–35% compute**, while always-off OOMs on the top ~5% tail shapes.

Compute a cheap CPU-side activation proxy `elems` per batch (after subsampling/patching, e.g., `N * T_lat * F_lat` for 2D/TF models or `B * S` for 1D sequences) and dispatch across four tiers against a calibrated budget `M` (`max_elems`):

| Condition | Tier | Checkpointed region | Purpose |
|---|---|---|---|
| `elems <= 1.00 * M` | 0 | None | Full speed on small/medium batches |
| `elems <= 1.25 * M` | 1 | Outer high-resolution / largest-activation blocks only | Smooth knee without full recompute |
| `elems <= 2.50 * M` | 2 | All backbone blocks | Large / multi-query batches |
| `elems > 2.50 * M` | 3 | All backbone blocks + dense encoder / stem | Worst-case OOM guard |

```python
from torch.utils.checkpoint import checkpoint

def select_ckpt_tier(elems: int, budget: int) -> int:
    if elems <= budget:
        return 0
    if 4 * elems <= 5 * budget:
        return 1
    if 2 * elems <= 5 * budget:
        return 2
    return 3

def maybe_ckpt(fn, x, enabled: bool):
    if enabled and torch.is_grad_enabled():
        return checkpoint(fn, x, use_reentrant=False, preserve_rng_state=True)
    return fn(x)
```

Calibration and verification ([templates/probe_memory.py](../templates/probe_memory.py)):
1. Compute `tier` once per batch in eager code (outside compiled regions) and pass it as a plain `int`.
2. Sweep representative shapes at tier 0 to pick `M` keeping peak VRAM near ~65–70% of GPU memory, then verify all four tiers across alternating small/large shapes.
3. Verify gradient equality across tiers 1–3 vs. tier 0 on a fixed batch.
4. Log the tier histogram during training: if tier ≥ 2 triggers on >10% of steps, tighten batch caps or revisit `M`.

Measured outcome on 96 GB (`M = 650,000`): zero OOM across all dynamic shapes (`61–67 GiB` peak), creating enough headroom to widen the trainable model by **1.67×** (`5.90M → 9.84M` params) at nearly identical step time and *lower* peak VRAM.

## 3. Shape-aware batch caps and pre-flight stress gate

For layout changes, apply [the sampler and batching checks](sampler-and-batching.md) before timing. Use the executed padded length after rounding.

Linear token/duration caps alone under-constrain attention-heavy models. Enforce three coupled caps in the batch sampler:
1. **Linear work cap**: padded total tokens or duration (`n * max_len <= max_dur`).
2. **Quadratic attention cap**: `n * max_len² <= max_sq` for padded attention (a batch of lengths `[10, 10, 1000]` costs `3 * 1000²` when padded, not `10² + 10² + 1000²`; use `sum(L_i²)` only if the executed kernel truly packs independent sequences).
3. **Per-bucket hard caps**: explicit max batch size per resolution, sample rate, or stream count.

**Pre-flight stress gate**: before any multi-day launch, construct the maximal legal batch allowed by every bucket's caps and run ≥3 full `fwd + bwd + optim` steps. Require zero OOM, zero CUDA invalid-config errors, and peak VRAM below your target headroom (e.g., `<80–85%`).

## 4. Zero-stall DataLoader and redundant-work elimination

Measure `data_wait_ms` (wall time blocked in `next(iterator)`) and `data_wait_frac` every window; target **`< 1%`** (measured: **`0.12–0.16 ms`**, `<0.02%` of step time with `num_workers=6`, `prefetch_factor=6`, `pin_memory=True`, `persistent_workers=True`, and `non_blocking=True` H2D transfers).
- Respect host CPU/RAM limits: `6×6` queues up to ~36 batches per loader; excess workers contend with the main thread and Inductor compile workers.
- Wrap `DataLoader(pin_memory=True)` with `SyncThreadsDataLoader` when using `torch.compile`.
- **Deduplicate shared inputs**: when `Q` queries/prompts share one underlying input, run the shared encoder / frozen frontend once on the `B` unique inputs under `eval()` + `torch.no_grad()` (not `inference_mode` when feeding trainable layers) and `index_select` / `repeat_interleave` to `B·Q` before query-conditioned layers (cuts redundant encoder work by up to `Q×`).
- **Keep auxiliary conditioning native**: encode side inputs (speaker enrollment, reference crops) at their native rate/resolution rather than upsampling to match the primary target rate.

## 5. Eliminating the Arrow / `jemalloc_bg_thd` + `fork()` SIGSEGV

Reading Parquet/Arrow files (often triggered first during online evaluation) initializes `pyarrow`'s `jemalloc` background purge thread (`jemalloc_bg_thd`). Any subsequent `fork()`—from DataLoader workers or TorchInductor compile subprocesses—can inherit locked allocator state and die with a silent **SIGSEGV and no Python traceback**.

Apply the fix in **both** places:
1. Package `__init__.py` *before* anything can import `pyarrow`:
   ```python
   import os
   os.environ.setdefault("JE_ARROW_MALLOC_CONF", "background_thread:false")
   ```
2. Launcher script environment: `export JE_ARROW_MALLOC_CONF=background_thread:false`.
3. Add a fresh-subprocess regression test verifying `check_no_arrow_jemalloc_threads()` (in [templates/probe_compile.py](../templates/probe_compile.py)) returns `[]` after reading a real Parquet table.

## 6. Amortizing online evaluation and checkpoint I/O (`<2%` budget)

For step time `s`, eval duration `E` every `N` steps, and checkpoint duration `C` every `M` steps, serialized periodic overhead is:

```text
periodic_s_per_step = E / N + C / M
overhead_frac = periodic_s_per_step / (s + periodic_s_per_step)
```

Keep `overhead_frac < 0.02` while preserving timely regression detection:
1. Run batched eval inference sorted by length under `model.eval()` + `torch.inference_mode()` (restore `model.train()` afterwards).
2. Port CPU-bound neural metrics (e.g., ONNX DNSMOS/UTMOS, CLIP/LPIPS) to batched pure-PyTorch GPU modules; verify per-item parity against the original scorer before switching.
3. Submit remaining CPU-only metrics (PESQ, ESTOI, tokenizers) to a bounded `ProcessPoolExecutor(mp_context=mp.get_context("spawn"))` as each GPU batch completes so CPU scoring overlaps GPU inference. Never use `fork` after CUDA or Arrow init.
4. Retain top-K checkpoints (`keep_best`) plus atomic `latest.pt` (write temp file → validate → `os.replace` on same filesystem). Measured: online eval dropped from **483 s → ~120 s** (`4×` speedup).

## 7. Optimizer CUDA graphs, resume parity, and resilient runner

- Enable fused/flattened/CUDA-graph optimizer paths (`fused=True` for AdamW; `native_flatten=True` + `cuda_graph=True` for NorMuon/Muon) and verify loss parity over a fixed window.
- **Skipped-branch CUDA-graph resume trap**: an uninterrupted run with `zero_grad(set_to_none=False)` keeps allocated zero `.grad` buffers on every parameter touched in earlier steps. After checkpoint reload, `.grad` starts as `None`; if the first resumed step skips a conditional branch, CUDA-graph replay either fails or changes momentum/weight-decay semantics.
  - **Fix**: after loading optimizer state on resume, pre-allocate `p.grad = torch.zeros_like(p)` for every trainable parameter that already has optimizer state (or persisted `grad_active` membership).
  - **Regression test**: Step A (branch active) → Save → Step B (branch skipped) uninterrupted vs. reload + Step B; compare weights, optimizer state, and next-step loss.

### Self-healing launcher (`run_resilient.sh`)

Workstation GPUs (non-ECC RAM, transient driver/kernel hiccups) will interrupt multi-day runs. Always wrap long runs in a bounded auto-resume launcher that fails fast on deterministic bugs:

```bash
#!/usr/bin/env bash
set -uo pipefail
export PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1
export JE_ARROW_MALLOC_CONF=background_thread:false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

max_retries=10; attempt=0; delay=30
while (( attempt < max_retries )); do
  t0=$(date +%s)
  if python -u train.py "$@" train.resume=auto; then exit 0; fi
  rc=$?
  [[ "$rc" -eq 130 || "$rc" -eq 143 ]] && exit "$rc"
  if (( $(date +%s) - t0 < 300 )); then
    echo "Crashed within 5 min (rc=$rc): deterministic bug, stopping." >&2
    exit "$rc"
  fi
  attempt=$((attempt + 1))
  sleep "$delay"; delay=$(( delay * 2 > 600 ? 600 : delay * 2 ))
done
exit 1
```

Save a complete update boundary: model, optimizer, scheduler, scaler/EMA, Python/NumPy/torch/CUDA RNG states, step counter, and consumed sampler position (note: prefetched loaders advance their sampler ahead of consumed steps—restore the *consumed* position).

## 8. Early supervision and data-starvation sanity gate

Fast training on broken supervision just wastes GPU-days faster:
1. Over ~500–1,000 real post-collation batches, cross-tabulate task × condition × target presence and check valid loss element counts. Any expected cell at `0%` is a launch blocker.
2. At the first usable checkpoint, inspect real outputs and run one controlled ablation per conditioning input (disable one signal; confirm the intended output changes).
3. On failure, fix the data contract and **warm-start** from the last healthy checkpoint rather than discarding prior compute; record the data-contract change as a distinct experiment phase.
