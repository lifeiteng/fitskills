#!/usr/bin/env python3
"""Interleaved AB/BA training benchmark, 4-bucket StepTimer, and VRAM snapshot.

Standalone CLI demo (runs each arm in a fresh subprocess, alternates AB/BA, checks work_sha256):
    python3 bench_ab.py --device cuda --rounds 5 --steps 30 --warmup 10
    python3 bench_ab.py --device cpu --rounds 2 --steps 5 --warmup 2
    python3 bench_ab.py --device cpu --breakdown --rounds 2 --steps 5 --warmup 2
    python3 bench_ab.py --self-test

Real workload CLI:
    python3 bench_ab.py --factory my_probes:make_benchmark --rounds 7 --warmup 20 --steps 100

Factory contract:
    make_benchmark(arm: str, device: torch.device, seed: int) -> runner
    runner.data(i) -> (stable_batch_id: str, useful_units: int)
    runner.compute() -> None
    runner.update() -> None
    runner.service(i) -> None   # online eval / checkpointing when due; else no-op

Library usage inside an existing training loop:
    timer = StepTimer(sync=True)  # enable sync=True only inside measurement windows
    for batch in timer.batches(loader):
        with timer.bucket("fwd_bwd"): loss = model(batch); loss.backward()
        with timer.bucket("optim"):   opt.step(); opt.zero_grad(set_to_none=False)
        if timer.steps % 100 == 0:
            print(fmt_report(timer.report()))
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import importlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch
from torch import nn

RESULT_PREFIX = "__TRAINOPT_RESULT__"
PHASES = ("data", "compute", "update", "service")


def synchronize(device: torch.device | None = None) -> None:
    if torch.cuda.is_available():
        if device is None or device.type == "cuda":
            torch.cuda.synchronize(device)


def vram_snapshot(model: nn.Module | None = None, optimizer=None, device=None) -> dict:
    """Split static parameter/optimizer footprint from peak allocated/reserved CUDA VRAM."""
    snap: dict[str, float] = {}
    if model is not None:
        snap["param_mb"] = round(sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6, 2)
    if optimizer is not None:
        opt_bytes = sum(
            v.numel() * v.element_size()
            for st in optimizer.state.values()
            for v in st.values()
            if isinstance(v, torch.Tensor)
        )
        snap["optim_mb"] = round(opt_bytes / 1e6, 2)
    if torch.cuda.is_available() and (device is None or torch.device(device).type == "cuda"):
        snap["alloc_mb"] = round(torch.cuda.memory_allocated(device) / 1e6, 2)
        snap["peak_alloc_mb"] = round(torch.cuda.max_memory_allocated(device) / 1e6, 2)
        snap["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved(device) / 1e6, 2)
        static = snap.get("param_mb", 0.0) + snap.get("optim_mb", 0.0)
        if static > 0:
            snap["est_act_peak_mb"] = round(max(0.0, snap["peak_alloc_mb"] - static), 2)
    return snap


class StepTimer:
    """Disjoint wall-clock step buckets. Use sync=True only for short measurement windows."""

    def __init__(self, sync: bool = True, device: torch.device | None = None):
        self.sync = sync and torch.cuda.is_available() and (device is None or device.type == "cuda")
        self.device = device
        self.reset()

    def reset(self) -> None:
        self.ms: dict[str, float] = defaultdict(float)
        self.steps = 0
        self._t0 = time.perf_counter()

    @contextmanager
    def bucket(self, name: str):
        if self.sync:
            synchronize(self.device)
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self.sync:
                synchronize(self.device)
            self.ms[name] += (time.perf_counter() - t0) * 1e3

    def batches(self, loader):
        it = iter(loader)
        while True:
            t0 = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                return
            self.ms["data_wait"] += (time.perf_counter() - t0) * 1e3
            self.steps += 1
            yield batch

    def report(self, reset: bool = True) -> dict[str, float]:
        if self.sync:
            synchronize(self.device)
        wall = (time.perf_counter() - self._t0) * 1e3
        n = max(self.steps, 1)
        out = {k: v / n for k, v in self.ms.items()}
        out["other"] = max(wall - sum(self.ms.values()), 0.0) / n
        out["step_ms"] = wall / n
        out["data_wait_frac"] = out.get("data_wait", 0.0) / max(out["step_ms"], 1e-9)
        if reset:
            self.reset()
        return out


def fmt_report(rep: dict[str, float]) -> str:
    keys = [k for k in rep if k not in ("step_ms", "data_wait_frac")]
    parts = [f"{k}={rep[k]:.2f}ms({100 * rep[k] / max(rep['step_ms'], 1e-9):.1f}%)" for k in keys]
    return f"step={rep['step_ms']:.2f}ms  " + "  ".join(parts)


def load_factory(spec: str):
    module_name, sep, name = spec.partition(":")
    if not sep or not module_name or not name:
        raise ValueError("factory must have form 'module:function'")
    sys.path.insert(0, os.getcwd())
    return getattr(importlib.import_module(module_name), name)


class DemoRunner:
    """Built-in demo comparing zero_grad(set_to_none=False) vs True across variable batch sizes."""

    def __init__(self, arm: str, device: torch.device, seed: int):
        self.device = device
        self.set_to_none = arm == "B"
        self.model = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256)).to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        gen = torch.Generator().manual_seed(seed + 1)
        self.batches = []
        for size in (32, 48, 64, 96):
            x = torch.randn(size, 256, generator=gen)
            y = torch.randn(size, 256, generator=gen)
            if device.type == "cuda":
                x, y = x.pin_memory(), y.pin_memory()
            self.batches.append((x, y))

    def data(self, i: int):
        idx = i % len(self.batches)
        x, y = self.batches[idx]
        self.x = x.to(self.device, non_blocking=True)
        self.y = y.to(self.device, non_blocking=True)
        return f"{i}/{idx}/{len(x)}", len(x)

    def compute(self) -> None:
        loss = (self.model(self.x) - self.y).square().mean()
        loss.backward()

    def update(self) -> None:
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=self.set_to_none)

    def service(self, i: int) -> None:
        pass


def _run_child(args) -> None:
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; pass --device cpu for CPU demo")
        torch.cuda.set_device(device.index or 0)
    elif device.type != "cpu":
        raise ValueError("only 'cpu' and 'cuda' devices are supported")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    factory = load_factory(args.factory) if args.factory else DemoRunner

    t_setup = time.perf_counter()
    runner = factory(args.arm, device, args.seed)
    synchronize(device)
    for i in range(args.warmup):
        runner.data(i)
        runner.compute()
        runner.update()
        runner.service(i)
    synchronize(device)
    startup_s = time.perf_counter() - t_setup

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    phase_s = {name: 0.0 for name in PHASES}
    work = []
    loader_host_s = 0.0
    synchronize(device)
    t_start = time.perf_counter()

    for i in range(args.warmup, args.warmup + args.steps):
        if args.breakdown:
            t0 = time.perf_counter()
            batch_id, units = runner.data(i)
            synchronize(device)
            t1 = time.perf_counter()
            phase_s["data"] += t1 - t0

            runner.compute()
            synchronize(device)
            t2 = time.perf_counter()
            phase_s["compute"] += t2 - t1

            runner.update()
            synchronize(device)
            t3 = time.perf_counter()
            phase_s["update"] += t3 - t2

            runner.service(i)
            synchronize(device)
            phase_s["service"] += time.perf_counter() - t3
        else:
            t0 = time.perf_counter()
            batch_id, units = runner.data(i)
            loader_host_s += time.perf_counter() - t0
            runner.compute()
            runner.update()
            runner.service(i)

        if not isinstance(batch_id, str):
            raise TypeError("batch_id must be a stable str")
        if isinstance(units, bool) or not isinstance(units, int) or units <= 0:
            raise ValueError("useful_units must be a positive int")
        work.append((batch_id, units))

    synchronize(device)
    elapsed = time.perf_counter() - t_start
    total_units = sum(u for _, u in work)
    res = {
        "arm": args.arm,
        "device": str(device),
        "torch": str(torch.__version__),
        "steps": args.steps,
        "units": total_units,
        "work_sha256": hashlib.sha256(json.dumps(work, separators=(",", ":")).encode()).hexdigest(),
        "elapsed_s": round(elapsed, 6),
        "ms_per_step": round(elapsed * 1000.0 / args.steps, 4),
        "units_per_s": round(total_units / max(elapsed, 1e-9), 3),
        "setup_and_warmup_s": round(startup_s, 4),
    }
    if args.breakdown:
        res["phase_ms_per_step"] = {k: round(v * 1000.0 / args.steps, 4) for k, v in phase_s.items()}
    else:
        res["data_host_ms_per_step"] = round(loader_host_s * 1000.0 / args.steps, 4)
    if device.type == "cuda":
        res["gpu"] = torch.cuda.get_device_name(device)
        res["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 4)
        res["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved(device) / 2**30, 4)
    print(RESULT_PREFIX + json.dumps(res), flush=True)


def _invoke(args, arm: str, seed: int) -> dict:
    cmd = [
        sys.executable, str(Path(__file__).resolve()),
        "--arm", arm, "--device", args.device, "--seed", str(seed),
        "--steps", str(args.steps), "--warmup", str(args.warmup), "--threads", str(args.threads),
    ]
    if args.factory:
        cmd.extend(["--factory", args.factory])
    if args.breakdown:
        cmd.append("--breakdown")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    result = None
    assert proc.stdout is not None
    for line in proc.stdout:
        if line.startswith(RESULT_PREFIX):
            result = json.loads(line[len(RESULT_PREFIX):])
        else:
            print(line, end="", file=sys.stderr)
    rc = proc.wait()
    if rc != 0 or result is None:
        raise RuntimeError(f"arm {arm} failed (rc={rc})")
    return result


def _self_test() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 1)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loader = [(torch.randn(8, 128, device=dev), torch.randn(8, 1, device=dev)) for _ in range(6)]
    timer = StepTimer(sync=True, device=dev)
    for i, (x, y) in enumerate(timer.batches(loader)):
        with timer.bucket("fwd_bwd"):
            (model(x) - y).square().mean().backward()
        with timer.bucket("optim"):
            opt.step()
            opt.zero_grad(set_to_none=False)
        if i == 1:
            timer.reset()
    rep = timer.report()
    print("StepTimer:", fmt_report(rep))
    print("VRAM:", json.dumps(vram_snapshot(model, opt, dev)))
    assert rep["step_ms"] > 0 and "fwd_bwd" in rep and "optim" in rep

    ns = argparse.Namespace(
        factory=None, device=str(dev), rounds=2, steps=6, warmup=2, threads=2, seed=42, breakdown=False
    )
    a = _invoke(ns, "A", 42)
    b = _invoke(ns, "B", 42)
    assert (a["work_sha256"], a["units"]) == (b["work_sha256"], b["units"]), "work mismatch"
    print("Subprocess A/B work_sha256 parity: OK")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--factory")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--breakdown", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--arm", choices=["A", "B"], help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.self_test:
        _self_test()
        return 0
    if args.arm:
        _run_child(args)
        return 0
    if min(args.rounds, args.steps, args.threads) < 1 or args.warmup < 0:
        p.error("rounds, steps, and threads must be >= 1; warmup >= 0")

    paired_pct = []
    for r in range(args.rounds):
        order = "AB" if r % 2 == 0 else "BA"
        res = {arm: _invoke(args, arm, args.seed) for arm in order}
        a, b = res["A"], res["B"]
        if (a["work_sha256"], a["units"]) != (b["work_sha256"], b["units"]):
            raise RuntimeError("A/B work_sha256 or units mismatch; comparison invalid")
        gain = 100.0 * (b["units_per_s"] / a["units_per_s"] - 1.0)
        paired_pct.append(gain)
        print(json.dumps({"round": r + 1, "order": order, "A_ms": a["ms_per_step"],
                          "B_ms": b["ms_per_step"], "B_gain_pct": round(gain, 3)}), flush=True)

    pos = sum(g > 0 for g in paired_pct)
    neg = sum(g < 0 for g in paired_pct)
    verdict = "B_FASTER" if (pos == len(paired_pct) and pos >= 2) else (
        "B_SLOWER" if (neg == len(paired_pct) and neg >= 2) else "INCONCLUSIVE"
    )
    print(json.dumps({
        "mode": "synchronized_breakdown" if args.breakdown else "throughput",
        "eligible_for_throughput_claim": not args.breakdown,
        "paired_gain_pct": [round(g, 3) for g in paired_pct],
        "median_gain_pct": round(statistics.median(paired_pct), 3),
        "B_faster_rounds": f"{pos}/{len(paired_pct)}",
        "verdict": verdict,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
