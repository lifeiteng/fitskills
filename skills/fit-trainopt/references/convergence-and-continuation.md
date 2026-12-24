# Shadow EMA, loss & GAN diagnostics, and surgical warm-start continuation

Wall-clock `steps/sec` is only half of training efficiency; the other half is **useful quality gained per step** and **preserving prior GPU-days when adapting data, architecture, or training stages**. The diagnostics and patterns below target silent convergence ceilings that keep loss curves smooth and GPUs 100% busy while leaving major capability on the table.

## 1. Shadow EMA on WSD / constant-LR plateaus

Under a **WSD (Warmup–Stable–Decay)** schedule or any constant-peak-LR multi-task run, online parameters oscillate across high-curvature stochastic batch directions. Evaluating raw online weights makes the run appear to "plateau" early—even while iterates are still advancing steadily around a higher-quality basin.

### Multi-tensor Shadow EMA (`<0.2%` step cost, zero activation VRAM)

Maintain a shadow copy of trainable parameters updated on-device via `torch._foreach_lerp_` after every optimizer step, with a step-0 warmup ramp so early uninitialized steps do not drag the average:

```python
class ShadowEMA:
    """On-device multi-tensor EMA with warmup ramp and swap-free eval context."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.9995):
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: p.detach().clone()
            for k, p in model.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> float:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        ema_tensors, live_tensors = [], []
        for k, p in model.named_parameters():
            if k in self.shadow:
                ema_tensors.append(self.shadow[k])
                live_tensors.append(p.detach())
        if ema_tensors:
            torch._foreach_lerp_(ema_tensors, live_tensors, 1.0 - d)
        return d
```

Choose `decay` from the effective averaging window `N_eff ≈ 1 / (1 - decay)` (`0.999` → ~1k steps, `0.9995` → ~2k steps, `0.9999` → ~10k steps) so `N_eff` spans many full cycles of your task/shape buckets while staying responsive within one evaluation interval.

Measured on a 150k-step WSD multi-task run (`decay = 0.9995`, 9.84M trainable params): Shadow EMA added **<20 MB** static memory and **<0.2%** step overhead, yet improved every task simultaneously during the constant-LR plateau (**+0.55 to +1.36 dB SI-SDR** across 24 evaluation sets—equivalent to tens of thousands of extra steps or an early LR cooldown without sacrificing online exploration).

### Three mandatory EMA operational rules

1. **Always evaluate EMA (`eval_ema=True`)** during online validation, and periodically compare `EMA` vs. `raw` at milestone checkpoints: a wide `EMA - raw` gap confirms LR-noise oscillation rather than capacity saturation.
2. **Persist `ema` inside every checkpoint** alongside `model`, `optimizer`, `scheduler`, and `step`.
3. **Warm-start continuations and Stage-2 fine-tunes from `EMA` (`init_from_ema=True`), never raw weights**:
   - True `resume` restores `(raw_model, optimizer_state, ema)` together to continue the exact trajectory.
   - Phase transitions (`init_from` with fresh optimizer state—curriculum shifts, surgical module insertion, or Stage-2 adversarial/RL fine-tuning) discard optimizer momentum. Initializing a new phase from noisy raw `model` weights throws away `+0.5–1.4 dB` of averaged convergence and shocks freshly initialized discriminators or heads. Copy `ckpt["ema"]` into **both** the online model and the fresh EMA tracker at step 0.

---

## 2. Loss dynamic-range blindness and conflicting multi-task targets

When aggregate loss falls smoothly yet one frequency band, spatial scale, or sub-task looks broken or artificial, audit the **per-scale gradient Jacobian** and **cross-augmentation target invariants** before blaming model capacity.

### Trap A: Dynamic-range gradient starvation (`>1,000×` blind spot)

Compressed pointwise losses such as `MSE(log1p(|S|))` tame large spikes, but for small-amplitude structure `x << 1` (e.g., upper-band harmonics, quiet acoustic detail, or fine high-frequency residuals at `x ~ 1e-3` vs. dominant components at `x ~ 0.3`), `log1p(x) ≈ x`, so:

```text
d/dx [ (log1p(x) - log1p(y))^2 ] ≈ 2 * (x - y) / (1 + x)
```

Across squared magnitude / power compressions (`relu_log1p` MSE on small magnitudes), relative gradient energy in low-energy bands drops by **`>1,000×`**. Aggregate loss improves steadily while low-energy bands stay collapsed (`-6 to -12 dB` energy deficit).

**Fix**: Pair pointwise regression with a **scale-invariant multi-resolution log-energy envelope loss** (e.g., sub-band log-power Huber loss across both fine and coarse bands such as `[1 kHz, 4 kHz]`), **gated on active frames/patches (`active_only=True`)** above a clean reference floor so silent background regions are never pushed to amplify noise.

### Trap B: Deterministic pointwise regression fighting under-determined generation

Applying deterministic `phase` / `complex` / pixel-L1 regression to regions **unobserved in the input** (bandwidth extension above input Nyquist, occluded/inpainted regions, stochastic unvoiced texture) forces conditional-mean collapse (`E[y | x] ≈ 0`). Worse, if a coarse band-energy loss simultaneously demands non-zero energy in that region, the two losses fight: the model satisfies the energy target while minimizing pointwise phase/complex penalty by concentrating energy into sparse vertical plumes or periodic 2-bin/4-bin subpixel comb artifacts.

**Fix**: **Mask deterministic phase/complex losses on unobserved generative regions** (`mask_missing_complex=True`, `mask_missing_phase=True`), supervising unobserved regions exclusively via multi-scale log-energy envelopes and perceptual/adversarial feature matching.

### Trap C: Composed-augmentation ground-truth contradiction

Independent online augmentations that are each valid in isolation frequently contradict one another when composed (measured example: composing target+weighted-background stem mixing with online low-pass bandwidth degradation left the background reference stem full-band while the input mixture was low-passed—creating a **16.9% relative L2 contradiction** in ground truth on composed batches).

**Fix**: Add a deterministic property test asserting **target–mixture operator consistency** (e.g., `sum(target_stems) == clean_equiv_of(mix)` and matching bandwidth/crop support) across **every pairwise and triple combination** of online transforms.

---

## 3. Silent discriminator / auxiliary-head collapse (`spectral_norm` contraction)

In Stage-2 GAN or perceptual fine-tuning, a scalar discriminator loss sitting near its theoretical equilibrium (e.g., LSGAN `d_loss ≈ 0.50`, Hinge `d_loss ≈ 1.0`) can mask a **completely dead discriminator**.

### Real post-mortem: `99.998%` dead multi-band discriminator

A 5-layer multi-band STFT discriminator with `spectral_norm` ran cleanly with `d_loss ≈ 0.50` and zero NaNs, yet produced strange high-frequency artifacts. Probing actual logits and feature maps revealed:
- `d_real = 0.4988`, `d_fake = 0.4987` (`|d_real - d_fake| = 1.0e-4`)
- `mean |fmap_fake - fmap_real| = 3.0e-6`

**Why**: `spectral_norm` enforces `||W||_2 <= 1` on every layer. Feeding uncompressed small-amplitude inputs (`|S| ~ 1e-4` in 8–24 kHz bands) through 5 contractive conv+LeakyReLU layers shrank signal variations to `~1e-7`, leaving only the final conv bias (`~0.50`)!

### Cure and mandatory GAN telemetry

1. **Power-law input compression (`|S|^p`, e.g., `p = 0.3`)** before discriminator convolutions: `(1e-4)^0.3 = 0.063` (`>600×` larger signal dynamic range in upper bands while keeping loud bins bounded).
2. **Prefer `weight_norm` + explicit `grad_clip_d`** over `spectral_norm` on small-signal / multi-band spectral discriminators (`spectral_norm` cannot recover dynamic range once layer norms are unit-capped).
3. **Log discriminative separation, never `d_loss` alone** (implemented in [templates/probe_continuation.py](../templates/probe_continuation.py)):
   - `disc/gap = mean(d_real) - mean(d_fake)` (must move materially above `0`, e.g., `> 0.05–0.20` after warmup)
   - `disc/fmap_l1 = mean |fmap_fake - fmap_real|` (must be `>> 1e-4`)

Measured 500-step paired A/B after switching `spectral_norm + p=1.0` → `weight_norm + p=0.3` + missing-band complex/phase masking: adversarial/feature-matching signal jumped **16.4×**, clean BWE improved **+0.98 dB SI-SDR** (`LSD 0.207 → 0.187`), subpixel comb disparity vanished (`+0.33 → -0.07 dB`), and noisy-input silence hallucination dropped **`-6.69 dB`**.

---

## 4. Train–eval regime alignment: density dilution and mode coupling

Passing a binary `>0%` coverage check is necessary but not sufficient. Two subtler distribution skews routinely stall multi-capability models:

1. **Frame/token difficulty dilution**:
   - Natural turn-taking or easy background padding left multi-source overlap at `~12%` of training frames while 3/4-source evaluation sets had `64–80%` overlap—spending `88%` of gradient updates on easy single-source frames.
   - **Cure**: Combine an Epoch-2 curriculum shift (lower turn-taking / higher 3–4 source share) with bounded **frame/token difficulty reweighting**:
     ```python
     # Boost hard/overlapping frames without breaking single-source batches that omit the mask
     if overlap_mask is None:
         if not allow_missing_mask:
             raise ValueError("overlap_weight requires overlap_mask")
         frame_w = 1.0
     else:
         frame_w = 1.0 + (boost - 1.0) * overlap_mask.to(loss_map.dtype)
     ```
2. **Batch-wide mode coupling**:
   - Sampling a shared/joint execution flag *once per batch* (e.g., `force_cross` at `p = 0.75`) inadvertently starved `solo (K=1)` conditioned inference on `3/4`-source mixtures to `<2%` of training batches.
   - **Cure**: Audit the **full 3D joint exposure table `(task × complexity/N_sources × conditioning_mode)`** over 1,000 real post-collation batches before launching.

---

## 5. Zero-initialized surgical architecture continuation

When Epoch-1 diagnostics expose a targeted architectural bottleneck (e.g., frame-local cross-stream attention lacking cross-time speaker tracking across multi-second overlaps), **do not discard GPU-days of converged weights**. Hot-plug a zero-initialized residual/FiLM module onto the Epoch-1 **EMA** checkpoint (`init_from_ema=True`) by enforcing four invariants (verified automatically by [templates/probe_continuation.py](../templates/probe_continuation.py)):

### Invariant 1: Bit-exact Step-0 Identity
Initialize the final residual projection or FiLM `(gamma, beta)` head to exact zeros (`y = h * (1.0 + gamma) + beta` with `gamma = 0, beta = 0` gives bit-exact `y == h` in BF16/FP32 at step 0), so the converged Epoch-1 representation experiences zero initial shock.

### Invariant 2: No Double-Zero Multiplicative Deadlock (`<= 3`-Step Wake-Up Check)
Two zero-initialized linear layers multiplying one another in series create a permanent **saddle-point deadlock**:

```python
# DEADLOCK: if both W2 == 0 and W_gate == 0 (with zero bias) multiply directly:
# y = x + W_gate(W2(act(W1(x)))) -> dL/dW_gate = 0 AND dL/dW2 = 0 forever!

# SAFE: additive/FiLM coupling where the outer zero-init head sees non-zero features u:
# u = norm(u_base + W_attn(qkv))   # u != 0 at step 0 even when W_attn == 0!
# gamma, beta = W_gate(u).chunk(2) # step 0: dL/dW_gate != 0 -> step 1: W_gate != 0 -> dL/dW_attn != 0 -> step 2: dL/dW_qkv != 0!
```

Never rely on mental algebra: run a **3-step gradient wake-up check** (`check_gradient_wakeup` in [templates/probe_continuation.py](../templates/probe_continuation.py)) asserting `p.grad.abs().max() > 0` for **every** newly inserted parameter within `<= 3` optimizer steps.

### Invariant 3: Explicit `state_dict` Key-Diff Audit & Schema Compatibility
- Never call `load_state_dict(..., strict=False)` blindly—typos silently randomize whole subnetworks. Compute `missing_keys` and `unexpected_keys`: fail hard on **any** `unexpected_keys` or any `missing_keys` outside the explicit new-module prefix whitelist, and log the exact list of zero-initialized keys.
- Keep optional new architecture flags out of legacy checkpoint validator defaults so existing Epoch-1 checkpoints continue to load cleanly without schema migration errors.
- Route newly added zero-init output/gate projections to the **`scalar` (`AdamW`)** optimizer group rather than orthogonalized `Muon`/`NorMuon` matrix updates (orthogonalizing near-zero boundary matrices amplifies noise on step 1).

### Invariant 4: Pin Already-Decayed Auxiliary Schedules & Re-Warm Gently
- Any loss weight or temperature scheduled against **local `step`** (e.g., an auxiliary intermediate-layer loss that decayed `0.50 → 0.015` over Epoch 1) will jump `33×` back to `0.50` at local `step = 0` of a continuation run unless explicitly pinned to its converged floor (`weight: 0.015, min_ratio: 1.0`).
- Pair `init_from_ema=True` with a short WSD warmup (`1–2%` of continuation steps) to `~0.5×` of Epoch-1 peak LR so new residual modules ramp smoothly before co-adapting with the backbone.
