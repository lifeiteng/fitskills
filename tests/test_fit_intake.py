"""Check that /fit can start from a single training run or a parity comparison."""

from pathlib import Path
import unittest


class FitIntakeTest(unittest.TestCase):
    def test_training_and_parity_have_separate_intake_prompts(self):
        router = Path(__file__).resolve().parents[1] / "skills/fit/SKILL.md"
        intake = router.read_text(encoding="utf-8").split("## Step 1:")[1].split("## Step 2:")[0]
        prompts = [line.lower() for line in intake.splitlines() if line.startswith("- ")]
        # A single job runs out of memory on long batches. No second engine exists.
        self.assertTrue(any("training" in p and "batch" in p and "gpu" in p
                            and "two implementations" not in p for p in prompts), intake)
        self.assertTrue(any("implementations" in p and "diverg" in p for p in prompts), intake)


if __name__ == "__main__":
    unittest.main()
