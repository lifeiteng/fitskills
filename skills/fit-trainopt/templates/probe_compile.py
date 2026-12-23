#!/usr/bin/env python3
"""Dynamic-shape torch.compile/Inductor probe and runtime safety helpers.

Provides drop-in primitives for variable-shape PyTorch GPU training:
  - configure_dynamo_cache(): version-safe cache_size_limit / recompile_limit raising
  - SyncThreadsDataLoader: preserves ATen num_threads across pin_memory=True DataLoader init
  - safe_sdpa(): chunks flattened SDPA batch dim <= 32768 to avoid CUDA 65535 gridDim.z errors
  - check_no_arrow_jemalloc_threads(): verifies zero pyarrow jemalloc_bg_thd threads on Linux
  - probe_dynamic_compile(): sweeps dynamic shapes, tracks frames/graph breaks, diagnoses CantSplit

Self-test:
    python3 probe_compile.py --self-test
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import traceback

import torch
import torch.nn.functional as F


def configure_dynamo_cache(limit: int = 64, accumulated: int = 256) -> dict[str, int]:
    """Raise Dynamo cache/recompile limits across PyTorch versions before torch.compile."""
    import torch._dynamo as dynamo

    cfg = dynamo.config
    applied: dict[str, int] = {}
    for attr, target in (
        ("cache_size_limit", limit),
        ("recompile_limit", limit),
        ("accumulated_cache_size_limit", accumulated),
        ("accumulated_recompile_limit", accumulated),
    ):
        if hasattr(cfg, attr):
            val = max(int(getattr(cfg, attr)), target)
            setattr(cfg, attr, val)
            applied[attr] = val
    return applied


class SyncThreadsDataLoader:
    """Wrap DataLoader(pin_memory=True) to prevent ATen num_threads mutations tripping Dynamo."""

    def __init__(self, loader, recheck_batches: int = 2):
        self.loader = loader
        self.recheck_batches = recheck_batches

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        orig = torch.get_num_threads()
        it = iter(self.loader)
        if torch.get_num_threads() != orig:
            torch.set_num_threads(orig)
        for i, batch in enumerate(it):
            if i < self.recheck_batches and torch.get_num_threads() != orig:
                torch.set_num_threads(orig)
            yield batch


def safe_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    max_batch: int = 32768,
    **kwargs,
) -> torch.Tensor:
    """Chunk independent leading SDPA batch dim <= 32768 to prevent CUDA 65535 gridDim.z errors."""
    if not 0 < max_batch <= 32768:
        raise ValueError("max_batch must be in (0, 32768]")
    if q.ndim != 4 or q.shape[0] <= max_batch:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, **kwargs)
    n = q.shape[0]
    outs = []
    for start in range(0, n, max_batch):
        end = min(start + max_batch, n)
        m = attn_mask
        if m is not None and m.ndim == 4 and m.shape[0] == n:
            m = m[start:end]
        outs.append(F.scaled_dot_product_attention(
            q[start:end], k[start:end], v[start:end], attn_mask=m, **kwargs
        ))
    return torch.cat(outs, dim=0)


def check_no_arrow_jemalloc_threads() -> list[str]:
    """Return any jemalloc background threads in /proc/self/task (must be empty before fork/Inductor)."""
    task_dir = Path("/proc/self/task")
    if not task_dir.exists():
        return []
    found = []
    for comm in task_dir.glob("*/comm"):
        try:
            name = comm.read_text().strip()
        except OSError:
            continue
        if "jemalloc" in name.lower():
            found.append(name)
    return found


def probe_dynamic_compile(fn, sample_fn, shapes, static_dims: tuple[int, ...] = (), backend: str = "inductor") -> dict:
    """Run torch.compile(fn, dynamic=True) over varying shapes; report frames, graph breaks, and CantSplit hints."""
    import torch._dynamo as dynamo
    from torch._dynamo.utils import counters

    limits = configure_dynamo_cache()
    dynamo.reset()
    counters.clear()

    compiled = torch.compile(fn, dynamic=True, backend=backend)
    runs = []
    for idx, shape in enumerate(shapes):
        args = sample_fn(shape)
        if not isinstance(args, tuple):
            args = (args,)
        for d in static_dims:
            for a in args:
                if isinstance(a, torch.Tensor) and a.ndim > d:
                    dynamo.mark_static(a, d)
        before_frames = counters["frames"].get("total", 0)
        try:
            out = compiled(*args)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            after_frames = counters["frames"].get("total", 0)
            runs.append({
                "idx": idx,
                "shape": shape,
                "ok": True,
                "new_frames": after_frames - before_frames,
                "out_shape": list(out.shape) if isinstance(out, torch.Tensor) else None,
            })
        except Exception as exc:
            tb = traceback.format_exc(limit=5)
            hint = ""
            if "CantSplit" in str(exc) or "CantSplit" in tb:
                hint = (
                    "Inductor CantSplit: (1) move [N,...]->[B,K,...] reshape outside the compiled boundary; "
                    "(2) call torch._dynamo.mark_static(t, dim_k) on tiny discrete axes K and matching masks."
                )
            runs.append({"idx": idx, "shape": shape, "ok": False, "error": repr(exc), "hint": hint})
            break

    return {
        "limits": limits,
        "total_frames": counters["frames"].get("total", 0),
        "graph_breaks": dict(counters["graph_break"]),
        "all_ok": all(r["ok"] for r in runs),
        "runs": runs,
    }


def _self_test() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("JE_ARROW_MALLOC_CONF =", os.environ.get("JE_ARROW_MALLOC_CONF", "<unset>"))
    print("jemalloc threads     =", check_no_arrow_jemalloc_threads())

    # 1. safe_sdpa chunking matches unchunked reference
    q = torch.randn(70, 2, 4, 16, device=dev)
    mask = torch.zeros(70, 1, 4, 4, device=dev)
    y_chunk = safe_sdpa(q, q, q, attn_mask=mask, max_batch=24)
    y_ref = F.scaled_dot_product_attention(q, q, q, attn_mask=mask)
    assert torch.allclose(y_chunk, y_ref, atol=1e-5), "safe_sdpa mismatch"
    print("safe_sdpa chunk test = PASS")

    # 2. SyncThreadsDataLoader preserves ATen num_threads
    orig = torch.get_num_threads()
    wrapped = SyncThreadsDataLoader([1, 2, 3, 4])
    assert list(wrapped) == [1, 2, 3, 4] and torch.get_num_threads() == orig
    print("SyncThreadsDataLoader = PASS")

    # 3. 5D dynamic compile with mark_static on tiny discrete axis K (dim=1)
    def cross_k_block(x_5d: torch.Tensor, mask_2d: torch.Tensor) -> torch.Tensor:
        if torch.compiler.is_compiling():
            torch._dynamo.mark_static(x_5d, 1)
            torch._dynamo.mark_static(mask_2d, 1)
        b, k, c, t, f = x_5d.shape
        x = x_5d.permute(0, 3, 4, 1, 2).contiguous()  # [B, T, F, K, C]
        scores = (x.float().unsqueeze(-2) * x.float().unsqueeze(-3)).sum(dim=-1) * (c ** -0.5)
        w = scores.softmax(dim=-1).to(x.dtype)
        out = (w.unsqueeze(-1) * x.unsqueeze(-3)).sum(dim=-2)
        out = out + mask_2d[:, None, None, :, None].to(out.dtype) * 0.0
        return out.permute(0, 3, 4, 1, 2).contiguous()

    shapes = [(2, 4, 64, 8, 6), (2, 3, 64, 10, 8), (3, 2, 64, 12, 6), (1, 3, 64, 9, 7), (4, 3, 64, 11, 9)]
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    backend = "inductor" if dev == "cuda" else "eager"
    res = probe_dynamic_compile(
        cross_k_block,
        lambda s: (
            torch.randn(*s, device=dev, dtype=dt),
            torch.ones(s[0], s[1], dtype=torch.bool, device=dev),
        ),
        shapes,
        static_dims=(1,),
        backend=backend,
    )
    print(f"compile_probe ({backend}): total_frames={res['total_frames']}, all_ok={res['all_ok']}")
    assert res["all_ok"], res
    if backend == "inductor":
        # (1, 3, ...) triggers Dynamo's 0/1 dim specialization; (4, 3, ...) must reuse the K=3 graph.
        assert res["runs"][-1]["new_frames"] == 0, f"unexpected recompile on dynamic B/T/F: {res['runs']}"
    print("self-test OK")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        _self_test()
        return 0
    p.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
