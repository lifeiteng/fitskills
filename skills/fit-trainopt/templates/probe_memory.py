#!/usr/bin/env python3
"""Four-tier budgeted activation checkpointing: policy, gradient-parity check, and VRAM stress runner.

Policy (exact integer comparisons, no float boundary ambiguity):
    elems <= 1.00 * budget  -> tier 0: no checkpointing (full speed on small/medium batches)
    elems <= 1.25 * budget  -> tier 1: outer high-res / largest-activation blocks only
    elems <= 2.50 * budget  -> tier 2: all backbone blocks
    elems >  2.50 * budget  -> tier 3: all backbone blocks + stem/encoder (OOM guard)

Standalone demo / self-test:
    python3 probe_memory.py --self-test
    python3 probe_memory.py --device cuda --budget 4096 --cycles 2 --require-all-tiers

Real workload stress gate:
    python3 probe_memory.py --factory my_probes:make_memory_runner \
        --budget 650000 --case 4,500,80 --case 8,400,80 --case 12,400,80 --case 16,500,80 \
        --max-reserved-gib 80 --require-all-tiers

Factory contract:
    make_memory_runner(device: torch.device, seed: int) -> runner
    runner.step(shape: tuple[int, ...], tier: int) -> None
    optional runner.cost(shape: tuple[int, ...]) -> int  (defaults to math.prod(shape))
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def checkpoint_tier(elems: int, budget: int) -> int:
    if elems < 0 or budget <= 0:
        raise ValueError("elems must be >= 0 and budget > 0")
    if elems <= budget:
        return 0
    if 4 * elems <= 5 * budget:
        return 1
    if 2 * elems <= 5 * budget:
        return 2
    return 3


def _maybe_ckpt(mod: nn.Module, x: torch.Tensor, enabled: bool) -> torch.Tensor:
    if enabled and torch.is_grad_enabled():
        return checkpoint(mod, x, use_reentrant=False, preserve_rng_state=True)
    return mod(x)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _gib(nbytes: int) -> float:
    return round(nbytes / 2**30, 5)


class _Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ff(self.norm(x))


class DemoRunner:
    """Reference 4-tier checkpointed backbone for demo and gradient-parity tests."""

    def __init__(self, device: torch.device, seed: int, dim: int = 64, depth: int = 6):
        self.device = device
        self.gen = torch.Generator(device=device).manual_seed(seed + 1)
        self.dim = dim
        self.stem = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)).to(device)
        self.blocks = nn.ModuleList(_Block(dim) for _ in range(depth)).to(device)
        self.outer = {0, depth - 1}
        self.head = nn.Linear(dim, 1).to(device)
        params = list(self.stem.parameters()) + list(self.blocks.parameters()) + list(self.head.parameters())
        self.optimizer = torch.optim.AdamW(params, lr=1e-4)

    def forward_loss(self, x: torch.Tensor, tier: int) -> torch.Tensor:
        h = _maybe_ckpt(self.stem, x, tier >= 3)
        for i, blk in enumerate(self.blocks):
            h = _maybe_ckpt(blk, h, tier >= 2 or (tier == 1 and i in self.outer))
        return self.head(h).float().square().mean()

    def step(self, shape: tuple[int, ...], tier: int) -> None:
        rows = math.prod(shape)
        x = torch.randn(rows, self.dim, device=self.device, generator=self.gen)
        self.optimizer.zero_grad(set_to_none=True)
        self.forward_loss(x, tier).backward()
        self.optimizer.step()


def _parse_shape(value: str) -> tuple[int, ...]:
    try:
        shape = tuple(int(p) for p in value.split(","))
    except ValueError as err:
        raise argparse.ArgumentTypeError("use comma-separated positive ints") from err
    if not shape or any(d <= 0 for d in shape):
        raise argparse.ArgumentTypeError("all shape dims must be positive")
    return shape


def _load_factory(spec: str):
    mod, sep, name = spec.partition(":")
    if not sep or not mod or not name:
        raise ValueError("factory must have form 'module:function'")
    sys.path.insert(0, os.getcwd())
    return getattr(importlib.import_module(mod), name)


def _alternating(cases: list) -> list:
    out = []
    lo, hi = 0, len(cases) - 1
    while lo <= hi:
        out.append(cases[lo])
        if hi != lo:
            out.append(cases[hi])
        lo += 1
        hi -= 1
    return out


def _self_test() -> None:
    for elems, want in ((99, 0), (100, 0), (101, 1), (125, 1), (126, 2), (250, 2), (251, 3)):
        assert checkpoint_tier(elems, 100) == want, (elems, want)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    runner = DemoRunner(dev, seed=0, dim=64, depth=6)
    rows = 16384 if dev.type == "cuda" else 256
    x = torch.randn(rows, 64, device=dev)

    def grads_and_peak(tier: int):
        runner.optimizer.zero_grad(set_to_none=True)
        if dev.type == "cuda":
            _sync(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        runner.forward_loss(x, tier).backward()
        _sync(dev)
        peak = _gib(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else float("nan")
        params = list(runner.stem.parameters()) + list(runner.blocks.parameters()) + list(runner.head.parameters())
        g = torch.cat([p.grad.flatten().float() for p in params])
        return g, peak

    grads_and_peak(0)  # warmup
    g0, p0 = grads_and_peak(0)
    peaks = {0: p0}
    for tier in (1, 2, 3):
        gt, pt = grads_and_peak(tier)
        peaks[tier] = pt
        assert torch.allclose(g0, gt, rtol=1e-4, atol=1e-6), f"tier {tier} gradient mismatch"
    print("Tier gradient parity (0..3): OK | peaks (GiB):", peaks)
    if dev.type == "cuda":
        assert peaks[2] < peaks[0], f"expected tier 2 ({peaks[2]}) < tier 0 ({peaks[0]})"
    print("self-test OK")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--factory")
    p.add_argument("--budget", type=int, default=1024)
    p.add_argument("--case", action="append", type=_parse_shape)
    p.add_argument("--cycles", type=int, default=2)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--max-allocated-gib", type=float)
    p.add_argument("--max-reserved-gib", type=float)
    p.add_argument("--require-all-tiers", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        _self_test()
        return 0
    if args.factory and not args.case:
        p.error("provide real --case shapes when using --factory")

    dev = torch.device(args.device)
    cuda = dev.type == "cuda"
    if cuda and not torch.cuda.is_available():
        p.error("CUDA unavailable; use --device cpu for policy demo")
    if cuda:
        torch.cuda.set_device(dev.index or 0)
    elif args.max_allocated_gib is not None or args.max_reserved_gib is not None:
        p.error("VRAM caps require CUDA")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    runner = (_load_factory(args.factory) if args.factory else DemoRunner)(dev, args.seed)
    cost_fn = getattr(runner, "cost", math.prod)

    if args.case:
        shapes = args.case
    else:
        b = args.budget
        shapes = [(max(1, s),) for s in sorted({b // 2, b, b + 1, 5 * b // 4, 5 * b // 4 + 1, 5 * b // 2, 5 * b // 2 + 1})]

    cases = sorted(((cost_fn(s), s, checkpoint_tier(cost_fn(s), args.budget)) for s in shapes), key=lambda c: c[0])
    planned = sorted({t for _, _, t in cases})
    if args.require_all_tiers and planned != [0, 1, 2, 3]:
        p.error(f"cases cover tiers {planned}; need [0, 1, 2, 3]")

    for _ in range(args.warmup):
        runner.step(cases[0][1], cases[0][2])
    _sync(dev)

    failures = 0
    max_alloc = max_resv = 0
    for cycle in range(args.cycles):
        order = _alternating(cases)
        if cycle % 2:
            order.reverse()
        for elems, shape, tier in order:
            if cuda:
                _sync(dev)
                torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            try:
                runner.step(shape, tier)
                _sync(dev)
            except torch.cuda.OutOfMemoryError:
                print(json.dumps({"cycle": cycle + 1, "shape": shape, "tier": tier, "status": "OOM"}), flush=True)
                return 1
            step_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            rec = {"cycle": cycle + 1, "shape": shape, "elems": elems, "tier": tier, "step_ms": step_ms, "status": "OK"}
            if cuda:
                alloc = torch.cuda.max_memory_allocated(dev)
                resv = torch.cuda.max_memory_reserved(dev)
                max_alloc, max_resv = max(max_alloc, alloc), max(max_resv, resv)
                rec["peak_allocated_gib"] = _gib(alloc)
                rec["peak_reserved_gib"] = _gib(resv)
                bad = []
                if args.max_allocated_gib is not None and alloc > args.max_allocated_gib * 2**30:
                    bad.append("allocated_limit")
                if args.max_reserved_gib is not None and resv > args.max_reserved_gib * 2**30:
                    bad.append("reserved_limit")
                if bad:
                    failures += 1
                    rec["status"] = "OVER_BUDGET"
                    rec["violations"] = bad
            print(json.dumps(rec), flush=True)

    print(json.dumps({
        "planned_tiers": planned,
        "over_budget_steps": failures,
        "peak_allocated_gib": _gib(max_alloc) if cuda else None,
        "peak_reserved_gib": _gib(max_resv) if cuda else None,
    }, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
