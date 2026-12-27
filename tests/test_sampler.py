"""Regression checks for the single-rank sampler template."""
from dataclasses import replace
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/fit-trainopt/templates"))
from probe_sampler import Caps, DemoRunner, Draw, audit, regroup, work_id


def fixture():
    return [Draw(str(i), str(i % 5), n, n, "speech/hard/mono", f"crop-{i}", "mono")
            for i, n in enumerate([2, 5, 30, 3, 25, 28])]


class SamplerTest(unittest.TestCase):
    def setUp(self):
        self.items = fixture()
        self.base = [self.items[:3], self.items[3:]]
        self.caps = {"mono": Caps(3, 90, 2700)}

    def test_same_draws_different_padding(self):
        plan = regroup(self.items, self.caps, seed=42)
        self.assertEqual(plan, regroup(self.items, self.caps, seed=42))
        self.assertEqual(work_id(plan), work_id(self.base))
        self.assertEqual(work_id(plan)[1], 93)
        self.assertEqual(audit([self.items], [self.base])["padded_slots"], 174)
        self.assertEqual(audit([self.items], [plan])["padded_slots"], 105)

    def test_changes_after_collation(self):
        for field, value in dict(sample="other", stratum="rare", transform="x",
                                 length=3, units=3, bucket="other", draw="other").items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit([self.items], [[[replace(self.items[0], **{field: value}), *self.items[1:]]]])
        with self.assertRaises(ValueError):
            audit([self.items], [[self.items[:-1]]])
        with self.assertRaises(ValueError):
            audit([self.items[:3], self.items[3:]], [[self.items[3:]], [self.items[:3]]])
        with self.assertRaises(ValueError):
            audit([self.items, self.items], [self.base, self.base])

    def test_update_weighting(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is optional for the planner")
        a, b = [DemoRunner(arm, torch.device("cpu"), 7) for arm in "AB"]
        for x, y in zip(a.model.parameters(), b.model.parameters()):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        for i in range(5):
            self.assertEqual(a.data(i), b.data(i))
            a.compute()
            b.compute()
            for x, y in zip(a.model.parameters(), b.model.parameters()):
                torch.testing.assert_close(x.grad, y.grad)
            a.update()
            b.update()
        for x, y in zip(a.model.parameters(), b.model.parameters()):
            torch.testing.assert_close(x, y)

    def test_demo_valid_zeros_and_arm(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is optional for the planner")
        with self.subTest("invalid arm"), self.assertRaises(ValueError):
            DemoRunner("typo", torch.device("cpu"), 7)
        runner = DemoRunner("A", torch.device("cpu"), 7)
        runner.data(0)
        # Every real target is zero, including those next to padding.
        for x in runner.batches:
            x.zero_()
        with torch.no_grad():
            runner.model.bias.fill_(1)
        runner.compute()
        torch.testing.assert_close(runner.model.bias.grad, torch.tensor([2.0]))

    def test_aligned_length_and_observed_limits(self):
        items = self.items[:2]
        caps = {"mono": Caps(2, 12, 128, multiple=8)}
        plan = regroup(items, caps, seed=3)
        self.assertEqual(len(plan), 2)
        self.assertEqual(audit([items], [plan], caps=caps)["padded_slots"], 16)
        with self.assertRaises(ValueError):
            audit([items], [[items]], caps=caps)
        with self.assertRaises(ValueError):
            audit([items], [[[items[0], replace(items[1], bucket="stereo")]]])
        with self.assertRaises(ValueError):
            Caps(1, 10, 100, multiple=0)

    def test_single_pass_updates(self):
        def stream():
            return (iter(batch) for batch in self.base)

        self.assertEqual(work_id(stream()), work_id(self.base))
        self.assertEqual(audit([iter(self.items)], [stream()]), audit([self.items], [self.base]))
        for invalid in (iter([]), [iter([])]):
            with self.assertRaises(ValueError):
                work_id(invalid)
        with self.assertRaises(ValueError):
            audit([self.items], [iter(self.base[:-1])])

    def test_invalid(self):
        for batches in ([], [[]], [self.items * 2]):
            with self.assertRaises(ValueError):
                work_id(batches)
        for bad in (True, 0, -2, 1.5):
            with self.assertRaises(ValueError):
                replace(self.items[0], length=bad)
        with self.assertRaises(ValueError):
            regroup(self.items, {"mono": Caps(4, 120, 899)}, seed=1)
        with self.assertRaises(ValueError):
            audit([self.items], [])

    def test_randomized_caps_and_tail(self):
        rng = random.Random(9)
        caps = {"a": Caps(3, 80, 1300), "b": Caps(8, 53, 2200)}
        for n in range(1, 65):
            items = [replace(self.items[0], draw=str(i), length=rng.randint(1, 32),
                             bucket=rng.choice(["a", "b"])) for i in range(n)]
            plan = regroup(items, caps, seed=n)
            self.assertEqual(audit([items], [plan])["draws"], n)
            for batch in plan:
                k, m = len(batch), max(x.length for x in batch)
                c = caps[batch[0].bucket]
                self.assertTrue(all(x.bucket == batch[0].bucket for x in batch))
                self.assertTrue(k <= c.count and k*m <= c.linear and k*m*m <= c.square)


if __name__ == "__main__":
    unittest.main()
