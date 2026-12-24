#!/usr/bin/env python3
"""Shadow EMA, surgical warm-start identity & wake-up checks, and GAN discriminator activity probe.

Covers four high-leverage checks for multi-stage PyTorch training:
  1. ShadowEMA: fast multi-tensor `torch._foreach_lerp_` EMA with warmup ramp, exception-safe
     `eval_context()`, and `warmstart_from_ema()` for phase transitions (`init_from_ema=True`).
  2. audit_surgical_warmstart(): strict state_dict key-diff check (no blind `strict=False`) plus
     bit-exact step-0 output identity verification when hot-plugging zero-init modules.
  3. check_gradient_wakeup(): catches double-zero-init multiplicative deadlocks by verifying that
     every newly added parameter receives a finite non-zero gradient within `<= max_steps` updates.
  4. audit_discriminator_activity(): catches silent discriminator collapse (e.g., `spectral_norm`
     contracting small-magnitude high-frequency inputs to a constant bias `d_real ≈ d_fake ≈ 0.5`).

Standalone self-test:
    python3 probe_continuation.py --self-test
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from typing import Any, Callable, Iterable, Sequence

import torch
from torch import nn
from torch.nn.utils import spectral_norm
from torch.nn.utils.parametrizations import weight_norm


def _matches_prefix(name: str, prefixes: Sequence[str]) -> bool:
    for raw in prefixes:
        p = raw.rstrip(".")
        if name == p or name.startswith(p + "."):
            return True
    return False


class ShadowEMA:
    """On-device multi-tensor exponential moving average with step-0 warmup ramp."""

    def __init__(self, model: nn.Module, decay: float = 0.9995):
        if not (0.0 < decay < 1.0):
            raise ValueError(f"decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: p.detach().clone()
            for k, p in model.named_parameters()
            if p.requires_grad
        }

    def effective_decay(self, step: int | None = None) -> float:
        n = self.num_updates if step is None else int(step)
        return min(self.decay, (1.0 + n) / (10.0 + n))

    @torch.no_grad()
    def update(self, model: nn.Module) -> float:
        self.num_updates += 1
        d = self.effective_decay(self.num_updates)
        ema_list: list[torch.Tensor] = []
        live_list: list[torch.Tensor] = []
        for k, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if k not in self.shadow:
                self.shadow[k] = p.detach().clone()
            else:
                ema_list.append(self.shadow[k])
                live_list.append(p.detach())
        if ema_list:
            torch._foreach_lerp_(ema_list, live_list, 1.0 - d)
        return d

    @contextmanager
    def eval_context(self, model: nn.Module):
        """Temporarily swap EMA weights into `model` for validation; always restores live weights."""
        backup: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k in self.shadow:
                    backup[k] = p.detach().clone()
                    p.copy_(self.shadow[k])
        try:
            yield model
        finally:
            with torch.no_grad():
                for k, p in model.named_parameters():
                    if k in backup:
                        p.copy_(backup[k])

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {k: v.clone() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        self.num_updates = int(state["num_updates"])
        self.shadow = {k: v.clone() for k, v in state["shadow"].items()}


def warmstart_from_state(
    model: nn.Module,
    source_state: dict[str, torch.Tensor],
    allowed_missing_prefixes: Sequence[str] = (),
    ema: ShadowEMA | None = None,
) -> list[str]:
    """Load `source_state` (prefer checkpoint EMA weights) with strict key-diff validation.

    Fails on any unexpected keys or unapproved missing keys. Returns the sorted list of
    approved newly added parameter keys left at their initial (zero-identity) values.
    """
    target_keys = set(model.state_dict().keys())
    src_keys = set(source_state.keys())
    unexpected = sorted(src_keys - target_keys)
    missing = sorted(target_keys - src_keys)
    unapproved = [k for k in missing if not _matches_prefix(k, allowed_missing_prefixes)]
    if unexpected or unapproved:
        raise RuntimeError(
            f"Warm-start key mismatch: unexpected={unexpected}, unapproved_missing={unapproved}"
        )
    model.load_state_dict(source_state, strict=False)
    if ema is not None:
        ema.num_updates = 0
        ema.shadow = {
            k: p.detach().clone()
            for k, p in model.named_parameters()
            if p.requires_grad
        }
    return missing


@torch.no_grad()
def audit_surgical_warmstart(
    base_model: nn.Module,
    upgraded_model: nn.Module,
    sample_inputs: tuple[Any, ...],
    allowed_missing_prefixes: Sequence[str],
    atol: float = 0.0,
) -> dict[str, Any]:
    """Verify key-diff safety and bit-exact (atol=0) step-0 output identity after hot-plugging modules."""
    was_train_base = base_model.training
    was_train_upg = upgraded_model.training
    try:
        base_model.eval()
        upgraded_model.eval()
        missing = warmstart_from_state(
            upgraded_model,
            base_model.state_dict(),
            allowed_missing_prefixes=allowed_missing_prefixes,
        )
        y_base = base_model(*sample_inputs)
        y_upg = upgraded_model(*sample_inputs)
        max_abs_diff = float((y_upg - y_base).abs().max().item())
        if max_abs_diff > atol:
            raise AssertionError(
                f"Step-0 surgical identity violated: max_abs_diff={max_abs_diff:.3e} > atol={atol:.3e}"
            )
        return {"missing_zero_init_keys": missing, "step0_max_abs_diff": max_abs_diff}
    finally:
        base_model.train(was_train_base)
        upgraded_model.train(was_train_upg)


def check_gradient_wakeup(
    model: nn.Module,
    loss_step_fn: Callable[[nn.Module, int], torch.Tensor],
    target_prefixes: Sequence[str],
    max_steps: int = 3,
    lr: float = 1e-3,
) -> dict[str, int]:
    """Run up to `max_steps` updates and verify every target parameter gets a finite non-zero grad.

    Catches double-zero-init multiplicative deadlocks (`y = x + W_outer(W_inner(h))` with both
    `W_outer == 0` and `W_inner == 0`), which silently keep gradients identically zero forever.
    """
    tracked = {
        name: p
        for name, p in model.named_parameters()
        if p.requires_grad and _matches_prefix(name, target_prefixes)
    }
    if not tracked:
        raise ValueError(f"No trainable parameters matched prefixes={list(target_prefixes)}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    woke_at: dict[str, int] = {}

    model.train()
    for step_idx in range(1, max_steps + 1):
        opt.zero_grad(set_to_none=False)
        loss = loss_step_fn(model, step_idx)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at wakeup step {step_idx}: {loss.item()}")
        loss.backward()
        for name, p in tracked.items():
            if name in woke_at or p.grad is None:
                continue
            if not torch.isfinite(p.grad).all():
                raise RuntimeError(f"Non-finite gradient on {name} at step {step_idx}")
            if float(p.grad.abs().max().item()) > 0.0:
                woke_at[name] = step_idx
        if len(woke_at) == len(tracked):
            break
        opt.step()

    dead = sorted(set(tracked.keys()) - set(woke_at.keys()))
    if dead:
        raise RuntimeError(
            f"Gradient deadlock: {len(dead)}/{len(tracked)} params stayed at zero grad "
            f"through {max_steps} steps: {dead}"
        )
    return woke_at


@torch.no_grad()
def audit_discriminator_activity(
    disc: nn.Module,
    real: torch.Tensor,
    fake: torch.Tensor,
    min_signal_span: float = 1e-3,
    min_fmap_l1: float = 1e-4,
) -> dict[str, Any]:
    """Detect silent discriminator collapse (e.g., spectral_norm contraction on small-amplitude inputs).

    `disc(x)` may return a logit Tensor, `(logits, fmaps)`, or a list of per-sub-discriminator
    `(logits, fmaps)` tuples. Checks whether real vs. fake produces non-trivial feature and logit
    separation rather than collapsing to final-layer bias (`d_real ≈ d_fake ≈ const`).
    """
    def _unpack(out: Any) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if isinstance(out, torch.Tensor):
            return [out], []
        if isinstance(out, tuple) and len(out) == 2 and isinstance(out[0], torch.Tensor):
            fmaps = list(out[1]) if isinstance(out[1], Iterable) else [out[1]]
            return [out[0]], fmaps
        logits_all, fmaps_all = [], []
        for item in out:
            l_sub, f_sub = _unpack(item)
            logits_all.extend(l_sub)
            fmaps_all.extend(f_sub)
        return logits_all, fmaps_all

    out_r = disc(real)
    out_f = disc(fake)
    log_r, fm_r = _unpack(out_r)
    log_f, fm_f = _unpack(out_f)

    logit_diffs = [float((r.float() - f.float()).abs().mean().item()) for r, f in zip(log_r, log_f)]
    mean_gap = sum(logit_diffs) / max(1, len(logit_diffs))
    fmap_diffs = [float((r.float() - f.float()).abs().mean().item()) for r, f in zip(fm_r, fm_f)]
    mean_fmap_l1 = sum(fmap_diffs) / max(1, len(fmap_diffs)) if fmap_diffs else None

    alive = mean_gap >= min_signal_span and (mean_fmap_l1 is None or mean_fmap_l1 >= min_fmap_l1)
    return {
        "alive": alive,
        "mean_abs_logit_diff": round(mean_gap, 8),
        "mean_fmap_l1": None if mean_fmap_l1 is None else round(mean_fmap_l1, 8),
    }


# ---------------------------------------------------------------------------
# Self-test fixtures
# ---------------------------------------------------------------------------

class _BaseBackbone(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _SafeSurgicalBackbone(_BaseBackbone):
    """Hot-plugged FiLM adapter submodule: zero-init outer gate + zero-init inner proj wakes in <=3 steps."""

    def __init__(self, dim: int = 32):
        super().__init__(dim)
        self.adapter = nn.ModuleDict(
            {
                "norm": nn.LayerNorm(dim),
                "in_proj": nn.Linear(dim, dim),
                "out_proj": nn.Linear(dim, dim),
                "gate": nn.Linear(dim, 2 * dim),
            }
        )
        nn.init.zeros_(self.adapter["out_proj"].weight)
        nn.init.zeros_(self.adapter["out_proj"].bias)
        nn.init.zeros_(self.adapter["gate"].weight)
        nn.init.zeros_(self.adapter["gate"].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = super().forward(x)
        # Safe additive path into `u`: `u` is non-zero at step 0 even while `out_proj == 0`.
        delta = self.adapter["out_proj"](torch.nn.functional.silu(self.adapter["in_proj"](h)))
        u = self.adapter["norm"](h + delta)
        gamma, beta = self.adapter["gate"](u).chunk(2, dim=-1)
        return h * (1.0 + gamma) + beta


class _DeadlockedBackbone(_BaseBackbone):
    """Anti-pattern: two zero-init linear layers in pure multiplicative series deadlock forever."""

    def __init__(self, dim: int = 32):
        super().__init__(dim)
        self.bad = nn.ModuleDict(
            {
                "inner": nn.Linear(dim, dim, bias=False),
                "outer": nn.Linear(dim, dim, bias=False),
            }
        )
        nn.init.zeros_(self.bad["inner"].weight)
        nn.init.zeros_(self.bad["outer"].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = super().forward(x)
        return h + self.bad["outer"](self.bad["inner"](h))


class _TinyBandDisc(nn.Module):
    def __init__(self, use_weight_norm: bool, mag_power: float):
        super().__init__()
        self.mag_power = mag_power
        wrap = weight_norm if use_weight_norm else spectral_norm
        layers = []
        c_in = 1
        for _ in range(5):
            conv = nn.Conv2d(c_in, 16, kernel_size=3, padding=1)
            if not use_weight_norm:
                nn.init.orthogonal_(conv.weight, gain=0.5)
            else:
                nn.init.kaiming_normal_(conv.weight)
            nn.init.constant_(conv.bias, 0.0)
            layers.append(wrap(conv))
            c_in = 16
        self.convs = nn.ModuleList(layers)
        self.head = wrap(nn.Conv2d(16, 1, kernel_size=1))
        nn.init.constant_(self.head.bias, 0.5)

    def forward(self, mag: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = mag.clamp_min(1e-8).pow(self.mag_power) if self.mag_power != 1.0 else mag
        fmaps = []
        for conv in self.convs:
            x = torch.nn.functional.leaky_relu(conv(x), 0.2)
            fmaps.append(x)
        return self.head(x), fmaps


def run_self_test() -> dict[str, Any]:
    torch.manual_seed(0)
    x = torch.randn(4, 16, 32)
    target = torch.randn(4, 16, 32)

    # 1. ShadowEMA update + eval_context restoration
    base = _BaseBackbone(32)
    ema = ShadowEMA(base, decay=0.9)
    with torch.no_grad():
        for p in base.parameters():
            p.add_(1.0)
    ema.update(base)
    live_snap = base.proj.weight.detach().clone()
    with ema.eval_context(base):
        ema_snap = base.proj.weight.detach().clone()
        assert not torch.allclose(live_snap, ema_snap)
    assert torch.equal(base.proj.weight, live_snap), "eval_context failed to restore live weights"

    # 2. Surgical warm-start key-diff + bit-exact step-0 identity + 3-step gradient wakeup
    upg = _SafeSurgicalBackbone(32)
    audit = audit_surgical_warmstart(base, upg, (x,), allowed_missing_prefixes=("adapter",))
    assert audit["step0_max_abs_diff"] == 0.0

    woke = check_gradient_wakeup(
        upg,
        lambda m, _: torch.nn.functional.mse_loss(m(x), target),
        target_prefixes=("adapter",),
        max_steps=3,
    )
    assert max(woke.values()) <= 3

    # 3. Verify double-zero deadlock is caught
    dead_model = _DeadlockedBackbone(32)
    caught_deadlock = False
    try:
        check_gradient_wakeup(
            dead_model,
            lambda m, _: torch.nn.functional.mse_loss(m(x), target),
            target_prefixes=("bad",),
            max_steps=3,
        )
    except RuntimeError as exc:
        caught_deadlock = "Gradient deadlock" in str(exc)
    assert caught_deadlock, "Expected double-zero deadlock to raise RuntimeError"

    # 4. Verify silent discriminator collapse detection on upper-band small magnitudes (~1e-4)
    real_hf = torch.rand(2, 1, 16, 16) * 2e-4
    fake_hf = torch.zeros_like(real_hf)
    dead_disc = _TinyBandDisc(use_weight_norm=False, mag_power=1.0)
    live_disc = _TinyBandDisc(use_weight_norm=True, mag_power=0.3)
    dead_rep = audit_discriminator_activity(dead_disc, real_hf, fake_hf)
    live_rep = audit_discriminator_activity(live_disc, real_hf, fake_hf)
    assert not dead_rep["alive"], f"Expected contracted spectral_norm disc to be flagged: {dead_rep}"
    assert live_rep["alive"], f"Expected compressed weight_norm disc to be active: {live_rep}"

    return {
        "ok": True,
        "surgical_step0_diff": audit["step0_max_abs_diff"],
        "wakeup_steps": woke,
        "caught_double_zero_deadlock": caught_deadlock,
        "dead_disc": dead_rep,
        "live_disc": live_rep,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run built-in verification suite")
    args = parser.parse_args()
    if not args.self_test:
        parser.error("Pass --self-test or import helper functions from this module.")
    report = run_self_test()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
