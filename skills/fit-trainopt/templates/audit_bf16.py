#!/usr/bin/env python3
"""Eager BF16 autocast activation-dtype leak detector and Tensor Core geometry auditor.

Finds where a low-precision (BF16/FP16) residual stream silently promotes to FP32, reports
leaf-module FP32 activation share (a regression metric to track before/after fixes), and flags
1x1 Conv2d layers or non-8-multiple Linear dims that miss Tensor Core fast paths.

Library usage (run in eager mode — hooks do not inspect inside torch.compile regions):
    from audit_bf16 import audit_model, audit_geometry
    report = audit_model(model, sample_input)
    print(report.format())
    for item in audit_geometry(model):
        print(item)

CLI usage:
    python3 audit_bf16.py --self-test
    python3 audit_bf16.py --factory my_probes:make_audit --device cuda --fail-on-unexpected
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import importlib
import os
import sys

import torch
from torch import nn

LOW_PREC = (torch.bfloat16, torch.float16)


@dataclass
class UpcastSite:
    name: str
    kind: str
    in_dtype: str
    out_dtype: str
    numel: int
    expected: bool


def _iter_float_tensors(obj):
    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point():
            yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from _iter_float_tensors(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from _iter_float_tensors(item)


def audit_geometry(model: nn.Module, align: int = 8) -> list[dict]:
    """Flag 1x1 Conv2d replaceable by channel-last nn.Linear and non-aligned GEMM dims."""
    findings: list[dict] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d) and mod.kernel_size == (1, 1) and mod.groups == 1:
            bad = (mod.in_channels % align != 0) or (mod.out_channels % align != 0)
            findings.append({
                "module": name or "<root>",
                "type": "Conv2d(1x1)",
                "shape": f"{mod.in_channels}->{mod.out_channels}",
                "aligned": not bad,
                "advice": "Benchmark nn.Linear on channel-last view"
                + (f"; align dims to multiple of {align}" if bad else ""),
            })
        elif isinstance(mod, nn.Linear):
            if (mod.in_features % align != 0) or (mod.out_features % align != 0):
                findings.append({
                    "module": name or "<root>",
                    "type": "Linear",
                    "shape": f"{mod.in_features}->{mod.out_features}",
                    "aligned": False,
                    "advice": f"Align features to multiple of {align} (prefer 16/64) for Tensor Cores",
                })
    return findings


class BF16Auditor:
    """Forward-hook auditor tracking leaf FP32 element share and low-prec -> FP32 upcast sites."""

    def __init__(self, model: nn.Module, expected_substrings: tuple[str, ...] = ("Norm",)):
        self.model = model
        self.expected_substrings = expected_substrings
        self._handles = []
        self.leaf_elems: Counter[str] = Counter()
        self.sites: list[UpcastSite] = []

    def _is_expected(self, mod: nn.Module) -> bool:
        cls = type(mod).__name__
        return any(sub in cls for sub in self.expected_substrings)

    def _hook(self, name: str, mod: nn.Module):
        is_leaf = len(list(mod.children())) == 0

        def fn(_mod, inputs, output):
            in_ts = list(_iter_float_tensors(inputs))
            out_ts = list(_iter_float_tensors(output))
            if not out_ts:
                return
            if is_leaf:
                for t in out_ts:
                    self.leaf_elems[str(t.dtype).replace("torch.", "")] += t.numel()
            in_dtypes = {t.dtype for t in in_ts}
            out_dtypes = {t.dtype for t in out_ts}
            if any(dt in LOW_PREC for dt in in_dtypes) and torch.float32 in out_dtypes:
                fp32_elems = sum(t.numel() for t in out_ts if t.dtype == torch.float32)
                self.sites.append(UpcastSite(
                    name=name or "<root>",
                    kind=type(mod).__name__,
                    in_dtype=",".join(sorted(str(d).replace("torch.", "") for d in in_dtypes)),
                    out_dtype="float32",
                    numel=fp32_elems,
                    expected=self._is_expected(mod),
                ))
        return fn

    def __enter__(self) -> "BF16Auditor":
        for name, mod in self.model.named_modules():
            if name:
                self._handles.append(mod.register_forward_hook(self._hook(name, mod)))
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def fp32_fraction(self) -> float:
        total = sum(self.leaf_elems.values())
        return self.leaf_elems.get("float32", 0) / max(total, 1)

    def unexpected_sites(self) -> list[UpcastSite]:
        return [s for s in self.sites if not s.expected]

    def format(self, top: int = 15) -> str:
        lines = [
            f"Leaf activation elements by dtype: {dict(self.leaf_elems)}",
            f"Leaf FP32 activation fraction: {100.0 * self.fp32_fraction():.1f}%",
        ]
        if not self.sites:
            lines.append("Upcast sites (low-prec -> float32): none")
        else:
            lines.append("Upcast sites in execution order (fix the FIRST [CHECK] site first):")
            for s in self.sites[:top]:
                tag = "expected" if s.expected else "CHECK"
                lines.append(f"  [{tag:8s}] {s.name} ({s.kind}): {s.in_dtype} -> {s.out_dtype}, {s.numel:,} elems")
            if len(self.sites) > top:
                lines.append(f"  ... {len(self.sites) - top} more")
        return "\n".join(lines)


def audit_model(
    model: nn.Module,
    *args,
    dtype: torch.dtype = torch.bfloat16,
    device_type: str | None = None,
    expected_substrings: tuple[str, ...] = ("Norm",),
    **kwargs,
) -> BF16Auditor:
    if device_type is None:
        p = next(model.parameters(), None)
        device_type = p.device.type if p is not None else "cpu"
    with BF16Auditor(model, expected_substrings=expected_substrings) as auditor:
        with torch.no_grad(), torch.amp.autocast(device_type=device_type, dtype=dtype):
            model(*args, **kwargs)
    return auditor


class _LeakyReduction(nn.Module):
    def __init__(self, fix: bool = False):
        super().__init__()
        self.fix = fix

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = x.mean(dim=-1, keepdim=True, dtype=torch.float32)
        if self.fix:
            m = m.to(x.dtype)
        return x - m


def _self_test() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    class Toy(nn.Module):
        def __init__(self, fix: bool):
            super().__init__()
            self.in_proj = nn.Linear(64, 64)
            self.norm = nn.LayerNorm(64)
            self.stat = _LeakyReduction(fix=fix)
            self.pw = nn.Conv2d(30, 30, kernel_size=1)  # deliberate non-8-mult 1x1 conv
            self.out_proj = nn.Linear(64, 64)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(x)
            h = self.norm(h).to(h.dtype)
            h = self.stat(h)
            return self.out_proj(h)

    x = torch.randn(4, 16, 64, device=dev)
    bad = Toy(fix=False).to(dev)
    good = Toy(fix=True).to(dev)

    a_bad = audit_model(bad, x, device_type=dev)
    a_good = audit_model(good, x, device_type=dev)
    print("--- Leaky model ---\n" + a_bad.format())
    print("--- Fixed model ---\n" + a_good.format())

    assert len(a_bad.unexpected_sites()) >= 1 and a_bad.unexpected_sites()[0].name == "stat"
    assert len(a_good.unexpected_sites()) == 0
    assert a_good.fp32_fraction() < a_bad.fp32_fraction()

    geo = audit_geometry(bad, align=8)
    print("Geometry findings:", geo)
    assert any(g["module"] == "pw" and not g["aligned"] for g in geo)
    print("self-test OK")


def _load_factory(spec: str):
    mod, sep, fn = spec.partition(":")
    if not sep or not mod or not fn:
        raise ValueError("factory must have form 'module:function'")
    sys.path.insert(0, os.getcwd())
    return getattr(importlib.import_module(mod), fn)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--factory", help="module:fn returning (model, args_tuple, kwargs_dict)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    p.add_argument("--align", type=int, default=8)
    p.add_argument("--fail-on-unexpected", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        _self_test()
        return 0
    if not args.factory:
        p.print_help()
        return 0

    dev = torch.device(args.device)
    model, fwd_args, fwd_kwargs = _load_factory(args.factory)(dev)
    dt = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    auditor = audit_model(model, *fwd_args, dtype=dt, device_type=dev.type, **fwd_kwargs)
    print(auditor.format())
    geo = audit_geometry(model, align=args.align)
    if geo:
        print(f"Geometry findings ({len(geo)}):")
        for g in geo[:15]:
            print(" ", g)
    if args.fail_on_unexpected and auditor.unexpected_sites():
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
