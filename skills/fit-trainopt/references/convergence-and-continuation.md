# Iterate averaging (EMA), loss & critic diagnostics, and surgical continuation

Wall-clock `steps/sec` is only half of training optimization; the other half is **useful capability gained per step** and **preserving prior GPU-days across curriculum, stage, or architecture changes**. The patterns below address universal failure modes across LLM, vision, multimodal, diffusion, audio, and adversarial training where hardware utilization and scalar loss look healthy while model quality stalls.

## 1. Iterate averaging (Shadow EMA) under constant-LR schedules

Under **WSD (Warmup–Stable–Decay)** or any constant-peak-LR multi-task run, stochastic batch variance keeps online parameters oscillating on a shell of radius `O(lr * sigma)` around the basin minimum. Evaluating raw online weights measures that noisy shell rather than the basin center—making validation appear to "plateau" early even while iterates continue advancing.

### On-device multi-tensor Shadow EMA (`<0.2%` step time, zero activation VRAM)

Maintain a shadow copy of trainable parameters updated via `torch._foreach_lerp_` after every optimizer step, with a step-0 warmup ramp `(1 + t) / (10 + t)` so early unadapted weights do not bias the average:

```python
class ShadowEMA:
    """On-device multi-tensor EMA with warmup ramp."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.9995):
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow = {
            k: p.detach().clone()
            for k, p in model.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> float:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        ema_params, live_params = [], []
        for k, p in model.named_parameters():
            if k in self.shadow:
                ema_params.append(self.shadow[k])
                live_params.append(p.detach())
        if ema_params:
            torch._foreach_lerp_(ema_params, live_params, 1.0 - d)
        return d
```

Choose `decay` from the effective window `N_eff ≈ 1 / (1 - decay)` (`0.999` → ~1k steps, `0.9995` → ~2k steps, `0.9999` → ~10k steps) so `N_eff` spans many full cycles of your task/shape mixture while staying shorter than one evaluation interval.

### Three universal EMA rules

1. **Use `EMA - raw` to separate LR noise from capacity saturation**: evaluate EMA by default, and periodically compare `EMA` vs. `raw` at milestones. A wide `EMA > raw` gap indicates high-curvature batch noise (keep training or decay LR later); `EMA ≈ raw` indicates true basin saturation (change data, loss, or capacity).
2. **Persist `ema` in every checkpoint** alongside `model`, `optimizer`, `scheduler`, and `step`.
3. **Distinguish exact `resume` from cross-stage `warm-start`**:
   - **Exact resume** (continuing the same run with intact optimizer state): restore `(raw_model, optimizer, ema)` together.
   - **Cross-stage warm-start** (resetting optimizer state for SFT, curriculum shifts, RL/adversarial post-training, or surgical module insertion): initialize the new stage **from `EMA` weights, never raw weights**. Resetting momentum while starting from a noisy raw iterate discards accumulated iterate averaging and destabilizes newly attached heads or critics.

---

## 2. Loss gradient starvation and ill-posed deterministic targets

When aggregate scalar loss decreases smoothly yet a specific scale, frequency/spatial band, or rare slice fails to learn or develops structured artifacts, inspect the **stratified gradient Jacobian** and **target well-posedness** before scaling model size.

### Trap A: Small-scale Jacobian starvation under compressed/unnormalized losses

Smooth compressing or squared losses (e.g., `MSE(log1p(|y|))` or unnormalized L2 across heterogeneous scales) shrink gradient magnitude by orders of magnitude on small-amplitude slices (`x << 1` vs. `x ~ 1` can yield a `>1,000×` gradient-energy ratio), while unweighted element averages let 90% easy background tokens/pixels drown 10% foreground structure.

**Fix**:
- Log **loss and gradient norm stratified by target magnitude/slice**, never just global mean loss.
- Pair pointwise regression with **scale-invariant or relative multi-resolution structural losses**, gated on active foreground support so empty/silent background regions are not pushed to amplify noise.

### Trap B: Deterministic regression on one-to-many (ambiguous) regions

Applying deterministic pointwise regression (`L1`/`L2`/vector-angle) to coordinates that are **under-determined given the input** (inpainting/outpainting, super-resolution, context/bandwidth extrapolation, stochastic texture) forces predictions toward the conditional mean `E[y | x]` (blur or collapse to zero). Worse, combining pointwise regression with a coarse norm/energy loss on those same coordinates creates an objective conflict: the model satisfies the coarse energy target while minimizing pointwise penalty by concentrating energy into periodic grid, checkerboard, or comb spikes.

**Fix**: Partition target coordinates into **observed/deterministic** vs. **unobserved/generative**; mask pointwise regression on ambiguous regions and supervise them only with multi-scale structural statistics, perceptual features, or distributional/adversarial losses.

### Trap C: Composed-augmentation target contradiction

Online data pipelines routinely chain independent transforms (mixing, cropping, masking, degradation, quantization, resolution shifts). Transforms that preserve target validity individually can violate input–target consistency when composed.

**Fix**: Add deterministic property tests over **all pairwise and triple transform combinations**, asserting exact algebraic invariants between transformed inputs and transformed targets (conservation, mask alignment, and domain/resolution parity).

---

## 3. Silent critic / discriminator collapse under Lipschitz contraction

In adversarial, perceptual, or auxiliary-critic stages, a scalar critic loss sitting near its theoretical equilibrium (e.g., LSGAN `L_D ≈ 0.5`, Hinge `L_D ≈ 1.0`, BCE `L_D ≈ ln 2`) does **not** prove healthy training—a dead critic outputting a constant bias achieves the exact same scalar loss.

### Why it happens: contractive norm layers on small-dynamic-range inputs

Enforcing strict per-layer `1-Lipschitz` bounds (`spectral_norm`, `||W||_2 <= 1`) across `L` layers contracts small-amplitude input variations `delta` (such as fine spatial/spectral residuals at `1e-4..1e-3`) toward zero (`~1e-7`) before reaching the output head, leaving only final-layer bias (`D(real) ≈ D(fake) ≈ const`).

### Cure and mandatory critic telemetry

1. **Match input dynamic range to the critic**: normalize or power-compress small-amplitude residual inputs (`|x|^p` with `0 < p < 1`, or standardized log/whitened features) into `O(0.1–1.0)` before feeding convolutional/MLP critics.
2. **Avoid over-contractive stacking on weak signals**: when discriminating fine-scale residuals, prefer unconstrained scale (`weight_norm` or standard init + explicit gradient clipping / R1 penalty) over deep `spectral_norm` stacks.
3. **Log discriminative separation, never scalar `L_D` alone** (`audit_critic_activity` in [templates/probe_continuation.py](../templates/probe_continuation.py)):
   - **Logit separation**: `mean |D(real) - D(fake)|` (must stay materially above zero after warmup).
   - **Feature distance**: `mean ||f_D(real) - f_D(fake)||_1` across intermediate layers.
   - **Gradient share**: `||grad_G L_adv|| / ||grad_G L_rec||` at the shared generator output layer.

---

## 4. Joint regime exposure and element-level difficulty dilution

Passing marginal per-task coverage (`>0%`) misses two high-order data skews that stall hardest-case benchmarks:

1. **Element-level difficulty dilution**: when easy background/single-entity tokens, frames, or patches make up 85–95% of every sample, gradients are dominated by already-solved elements while hard boundary/overlap/interaction elements receive ~10% of updates.
   - **Cure**: apply bounded **element-level difficulty reweighting** (`w = 1 + (boost - 1) * hard_mask`, e.g., `boost = 2–3`, falling back cleanly to `1.0` on batches where `hard_mask` is absent) alongside a targeted Stage-2 curriculum shift.
2. **Batch-coupled mode starvation**: sampling a structural execution flag *once per batch* (e.g., joint vs. independent conditioning, packing mode, or auxiliary dropout) rather than per item or stratified across complexity buckets can leave critical cells of the **joint tensor `(task × complexity × conditioning_mode)`** at `<1–2%` exposure.
   - **Cure**: cross-tabulate the full joint exposure tensor over ~1,000 real post-collation batches before launching.

---

## 5. Zero-initialized surgical architecture continuation

When mid-run diagnostics reveal a targeted structural bottleneck (e.g., missing cross-attention, adapter, router, or long-range mixer), you do **not** need to discard GPU-days of converged weights and restart from scratch. Insert new modules onto a converged **EMA** checkpoint by enforcing four universal invariants (automated in [templates/probe_continuation.py](../templates/probe_continuation.py)):

### Invariant 1: Exact Step-0 Identity
Zero-initialize the final residual projection or FiLM `(gamma, beta)` modulation head (`y = h * (1.0 + gamma) + beta` with `gamma = 0, beta = 0` yields bit-exact `y == h` at step 0), guaranteeing zero initial representation shock.

### Invariant 2: No Multiplicative Zero-Saddle Deadlock (`<= 3`-Step Wake-Up Law)
Never place two zero-initialized linear maps in pure multiplicative series without a non-zero bypass:

```python
# DEADLOCK: if both W_in == 0 (or W_mid == 0) and W_out == 0 multiply directly:
# y = h + W_out(W_mid(act(W_in(h)))) -> grad(W_out) == 0 AND grad(W_mid) == 0 forever!

# SAFE: ensure the outer zero-init projection sees non-zero features `u` at step 0:
# u = norm(h + W_mid(act(W_in(h))))  # u != 0 at step 0 even while W_mid == 0
# gamma, beta = W_gate(u).chunk(2)   # step 1 wakes W_gate -> step 2 wakes W_mid -> step 3 wakes W_in
```

Always run an automated **`<= 3`-step gradient wake-up check** (`check_gradient_wakeup`) asserting `p.grad.abs().max() > 0` for **every** newly added parameter before launching a long continuation.

### Invariant 3: Strict Key-Diff Whitelisting & Boundary Optimizer Routing
- Never call `load_state_dict(..., strict=False)` blindly—a single naming typo silently randomizes pretrained layers. Compute `missing_keys` and `unexpected_keys` explicitly: fail on **any** `unexpected_keys` or any `missing_keys` outside the approved new-module prefixes.
- Keep optional new architecture flags out of legacy checkpoint schema defaults so older checkpoints remain loadable without migration errors.
- Route newly added zero-initialized gate/output projections to the **`AdamW` scalar/boundary group**, excluding them from orthogonalized `Muon`/`NorMuon` matrix updates (orthogonalizing near-zero boundary gradients injects full-norm noisy steps at wakeup).

### Invariant 4: Continuation Schedule Continuity
- Any auxiliary loss weight, temperature, or regularizer scheduled against **local `step`** (e.g., an intermediate supervision weight decayed `0.50 → 0.015` during Stage 1) will jump `10–30×` back to its initial value at local `step = 0` of a continuation run unless explicitly pinned to its converged floor.
- Pair EMA warm-start with a brief LR re-warmup (`1–2%` of continuation steps) to `~0.3–0.5×` of Stage-1 peak LR so newly inserted modules ramp smoothly before co-adapting with the backbone.

---

## 6. Iterative direction validation, root-cause loops, and winner combination

When optimizing complex multi-objective training runs, blindly stacking unverified ideas wastes compute and hides whether two promising mechanisms amplify or cancel each other. Run every improvement cycle through four disciplined gates:

### 6.1 Isolate each direction against one pinned baseline
- Freeze a read-only anchor checkpoint and run one clean baseline with fixed horizon, optimizer/LR schedule, seed, and evaluation suite.
- Validate each independent improvement direction (`A`, `B`, `C`, ...) **separately** against that shared baseline before combining anything. Single-factor arms reveal each direction's true upside and protect already-solved capabilities through explicit hard non-regression veto gates (paired bootstrap CIs across all target slices).

### 6.2 Calibrate high-sensitivity probes before judging subtle effects
- Coarse global averages (aggregate loss, macro benchmark score, full-clip SNR/PSNR) dilute localized, sparse, or tail failures and can conflate unrelated distortion with the target flaw.
- Before comparing candidate arms on a subtle failure mode, calibrate a targeted localized or stratified probe using two checks:
  1. **Controlled synthetic perturbation ladder**: inject the exact target artifact across graded magnitudes (plus localized/intermittent bursts and phase/frequency transforms) and verify monotonic sensitivity and minimum detectable effect (MDE).
  2. **Unrelated-artifact control**: inject strong non-target noise/distortion and verify the probe rejects it with a clear margin over naive residual-error ratios.
- Pair cross-model primary metrics (strictly monotonic and noise-immune) with localized hotspot pointers for human inspection on identical examples.

### 6.3 Per-method gate: independent root-cause diagnosis before retuning or terminating
- Evaluate and report each direction immediately when it finishes—never silently chain past an underwhelming or negative result.
- When a direction misses expectations or trips a non-regression veto gate, run an **independent root-cause diagnosis** (ideally from multiple heterogeneous reviewers/models inspecting the exact code, diff, logs, gradient norms, and stratified metrics) to distinguish:
  1. **Configuration or implementation bottleneck** (miscalibrated loss weight, gradient domination, schedule mismatch, or unmasked cross-task interference) → state a falsifiable adjustment hypothesis, change the targeted knob, and re-verify against the same baseline;
  2. **Genuine capability ceiling or fundamental trade-off** → terminate the direction with documented evidence rather than abandoning on guesswork or burning budget on dead ends.

### 6.4 Combine verified winners and audit synergy with the same loop
- Merge all independently validated positive directions into one unified configuration and evaluate it against **both** the pinned baseline and the strongest individual arm.
- Do not assume gains add linearly. If the unified run yields sub-additive gains, stalls, or trips any veto gate, invoke the **same independent root-cause diagnosis loop** to isolate cross-term interference (gradient-scale imbalance, competing objectives, capacity contention, or schedule interaction), rebalance, and re-verify until the combined configuration realizes its full potential.
