"""Regroup one optimizer update at a time. Standard library, single rank, padded sequences.

Run python3 probe_sampler.py for a synthetic example. Import regroup for planning,
work_id for bench_ab.runner.data and audit for observed post-collation updates.
No timing or convergence claims are inferred from metadata.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import astuple, dataclass
import hashlib
import json
import random
from typing import Iterable, Sequence


def _positive(*values):
    if any(type(v) is not int or v <= 0 for v in values):
        raise ValueError("sizes and budgets must be positive integers")


@dataclass(frozen=True)
class Draw:
    draw: str        # unique occurrence ID, including repeats and epoch
    sample: str      # source identity, may repeat
    length: int      # actual unpadded kernel length
    units: int       # valid work, e.g. non-ignored targets
    stratum: str     # task / difficulty / conditioning mode
    transform: str   # realized crop, augmentation, mask and weight fingerprint
    bucket: str      # compatibility class, e.g. sample rate

    def __post_init__(self):
        _positive(self.length, self.units)
        for key in (self.draw, self.sample, self.stratum, self.transform, self.bucket):
            if not isinstance(key, str) or not key.strip():
                raise ValueError("draw metadata must be nonempty strings")


@dataclass(frozen=True)
class Caps:
    count: int
    linear: int
    square: int
    multiple: int = 1

    def __post_init__(self):
        _positive(self.count, self.linear, self.square, self.multiple)

    def padded(self, length):
        return ((length + self.multiple - 1) // self.multiple) * self.multiple

    def fits(self, n, longest):
        longest = self.padded(longest)
        return (n <= self.count and n * longest <= self.linear
                and n * longest ** 2 <= self.square)


Batch = Iterable[Draw]
Update = Iterable[Batch]


def _index(batches: Update) -> dict[str, Draw]:
    items = {}
    for batch in batches:
        before = len(items)
        for item in batch:
            if item.draw in items:
                raise ValueError(f"duplicate draw ID: {item.draw}")
            items[item.draw] = item
        if len(items) == before:
            raise ValueError("empty microbatch")
    if not items:
        raise ValueError("empty update")
    return items


def regroup(items: Batch, caps: dict[str, Caps], *, seed: int) -> list[list[Draw]]:
    """Ascending greedy baseline. Keeps tails but may not minimize padded slots."""
    groups = defaultdict(list)
    for item in _index([items]).values():
        if item.bucket not in caps or not caps[item.bucket].fits(1, item.length):
            raise ValueError(f"missing budget or oversized draw: {item.draw}")
        groups[item.bucket].append(item)
    rng = random.Random(seed)
    result = []
    for key in sorted(groups):
        group = groups[key]
        rng.shuffle(group)  # randomize ties
        current = []
        for item in sorted(group, key=lambda d: d.length):
            if not caps[key].fits(len(current) + 1, item.length):
                result.append(current)
                current = []
            current.append(item)
        result.append(current)
    rng.shuffle(result)
    return result


def work_id(batches: Update) -> tuple[str, int]:
    """Canonical identity of one consumed update, independent of microbatch layout."""
    items = _index(batches)
    payload = json.dumps([astuple(items[k]) for k in sorted(items)], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest(), sum(d.units for d in items.values())


def audit(expected: Sequence[Batch], observed: Sequence[Update],
          *, caps: dict[str, Caps] | None = None) -> dict:
    """Compare consumed updates to a frozen draw manifest. Count padded slots, not FLOPs."""
    if not expected or len(expected) != len(observed):
        raise ValueError("missing or extra optimizer updates")
    seen = set()
    draws, units = Counter(), Counter()
    slots = lengths = square = 0
    for step, (target, batches) in enumerate(zip(expected, observed)):
        batches = [tuple(batch) for batch in batches]
        actual = _index(batches)
        if _index([target]) != actual:
            raise ValueError(f"draw membership or metadata changed at update {step}")
        if not seen.isdisjoint(actual):
            raise ValueError(f"draw ID reused across updates at update {step}")
        seen.update(actual)
        for batch in batches:
            if len({d.bucket for d in batch}) != 1:
                raise ValueError(f"incompatible bucket mix at update {step}")
            longest = max(d.length for d in batch)
            if caps is not None:
                budget = caps.get(batch[0].bucket)
                if budget is None or not budget.fits(len(batch), longest):
                    raise ValueError(f"observed batch exceeds budget at update {step}")
                longest = budget.padded(longest)
            slots += len(batch) * longest
            square += len(batch) * longest ** 2
            for d in batch:
                lengths += d.length
                draws[d.stratum] += 1
                units[d.stratum] += d.units
    return dict(updates=len(expected), draws=len(seen), useful_units=sum(units.values()),
                draws_by_stratum=dict(draws), units_by_stratum=dict(units),
                padded_slots=slots, padding_fraction=1 - lengths / slots,
                padded_attention_proxy=square)


class DemoRunner:
    """Optional bench_ab factory. Toy masked regression, one update per data call."""

    def __init__(self, arm, device, seed):
        import torch

        self.torch, self.device = torch, device
        self.arm, self.seed = arm, seed
        if arm not in ("A", "B"):
            raise ValueError("arm must be A or B")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.model = torch.nn.Linear(1, 1, device="cpu").to(device)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)

    def data(self, i):
        items = [Draw(f"{i}/{j}", str(j), n, n, "toy", "identity", "mono")
                 for j, n in enumerate([2, 5, 30, 3, 25, 28])]
        plan = ([items[:3], items[3:]] if self.arm == "A" else
                regroup(items, {"mono": Caps(3, 90, 2700)}, seed=self.seed + i))
        self.batches, self.masks = [], []
        for batch in plan:
            # Only one microbatch is moved to the accelerator at a time.
            x = self.torch.nn.utils.rnn.pad_sequence(
                [self.torch.arange(1, d.length + 1, dtype=self.torch.float32) / 30
                 for d in batch], batch_first=True)
            self.batches.append(x.unsqueeze(-1))
            lengths = self.torch.tensor([d.length for d in batch])
            valid = self.torch.arange(x.size(1)) < lengths[:, None]
            self.masks.append(valid.unsqueeze(-1))
        identity, self.units = work_id(plan)
        return identity, self.units

    def compute(self):
        for inputs, mask in zip(self.batches, self.masks):
            x = inputs.to(self.device)
            loss_sum = ((self.model(x) - 2 * x).square() * mask.to(self.device)).sum()
            (loss_sum / self.units).backward()

    def update(self):
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def service(self, i):
        pass


if __name__ == "__main__":
    items = [Draw(str(i), str(i), n, n, "speech", "identity", "mono")
             for i, n in enumerate([2, 5, 30, 3, 25, 28])]
    for name, plan in (("baseline", [items[:3], items[3:]]),
                       ("regrouped", regroup(items, {"mono": Caps(3, 90, 2700)}, seed=42))):
        print(json.dumps({"synthetic": name, **audit([items], [plan])}))
