"""CPU checks for the WSD learning-rate schedule and its cooldown shapes."""

import math
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import train  # noqa: E402

# Default 3B recipe: 163,840 tokens/update.
TOKENS_PER_STEP = 20 * 2048 * 4
STAGE1_STEPS = 2_100_000_000 // TOKENS_PER_STEP     # 12,817
DECAY_STEPS = 900_000_000 // TOKENS_PER_STEP        # 5,493
TOTAL_STEPS = STAGE1_STEPS + DECAY_STEPS            # 18,310
WARMUP_STEPS = math.ceil(10_000_000 / TOKENS_PER_STEP)  # 62


def reference_wsd_lr(step, total_steps, stage1_steps, base_lr, warmup_steps):
    """Verbatim copy of wsd_lr() at starter commit 9d61d15 (linear cooldown)."""
    warmup_steps = max(1, int(warmup_steps))
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if step < stage1_steps:
        return base_lr
    decay_steps = max(1, total_steps - stage1_steps)
    decay_index = step - stage1_steps
    if decay_steps == 1:
        return 0.0
    frac = min(1.0, decay_index / (decay_steps - 1))
    return base_lr * (1.0 - frac)


def schedule(shape):
    return [train.wsd_lr(s, TOTAL_STEPS, STAGE1_STEPS, 1.0, WARMUP_STEPS, shape)
            for s in range(TOTAL_STEPS)]


class WsdScheduleTests(unittest.TestCase):
    def test_recipe_constants(self):
        self.assertEqual((STAGE1_STEPS, DECAY_STEPS, TOTAL_STEPS, WARMUP_STEPS),
                         (12_817, 5_493, 18_310, 62))
        self.assertEqual(TOTAL_STEPS * TOKENS_PER_STEP, 2_999_910_400)

    def test_linear_default_reproduces_reference_exactly(self):
        for base_lr in (1.0, 6e-4):
            for step in range(TOTAL_STEPS):
                expected = reference_wsd_lr(step, TOTAL_STEPS, STAGE1_STEPS, base_lr, WARMUP_STEPS)
                self.assertEqual(
                    train.wsd_lr(step, TOTAL_STEPS, STAGE1_STEPS, base_lr, WARMUP_STEPS), expected)
                self.assertEqual(
                    train.wsd_lr(step, TOTAL_STEPS, STAGE1_STEPS, base_lr, WARMUP_STEPS, "linear"),
                    expected)

    def test_shapes_identical_before_cooldown(self):
        linear = schedule("linear")
        for shape in train.COOLDOWN_SHAPES:
            self.assertEqual(schedule(shape)[:STAGE1_STEPS], linear[:STAGE1_STEPS], shape)

    def test_cooldown_endpoints_and_monotonicity(self):
        for shape in train.COOLDOWN_SHAPES:
            lrs = schedule(shape)
            cooldown = lrs[STAGE1_STEPS:]
            self.assertEqual(len(cooldown), DECAY_STEPS)
            self.assertEqual(cooldown[0], 1.0, shape)    # first cooldown update at peak
            self.assertEqual(cooldown[-1], 0.0, shape)   # last update exactly zero
            for prev, cur in zip(cooldown, cooldown[1:]):
                self.assertLessEqual(cur, prev, shape)
            self.assertTrue(all(0.0 <= v <= 1.0 for v in lrs), shape)

    def test_shape_formulas(self):
        for f in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
            self.assertAlmostEqual(train.cooldown_factor(f, "linear"), 1 - f)
            self.assertAlmostEqual(train.cooldown_factor(f, "sqrt"), 1 - math.sqrt(f))
            self.assertAlmostEqual(train.cooldown_factor(f, "cosine"), (1 + math.cos(math.pi * f)) / 2)
        # Midpoint: sqrt has already dropped to ~29% of peak; linear and cosine are at 50%.
        self.assertAlmostEqual(train.cooldown_factor(0.5, "sqrt"), 0.2928932, places=6)
        self.assertAlmostEqual(train.cooldown_factor(0.5, "cosine"), 0.5)

    def test_unknown_shape_rejected(self):
        with self.assertRaises(ValueError):
            train.cooldown_factor(0.5, "exp")

    def test_cli_default_and_choices(self):
        base = ["train.py", "--data-dir", "data"]
        with mock.patch.object(sys, "argv", base):
            self.assertEqual(train.parse_args().cooldown_shape, "linear")
        for shape in train.COOLDOWN_SHAPES:  # parser choices stay in sync with the schedule
            with mock.patch.object(sys, "argv", base + ["--cooldown-shape", shape]):
                self.assertEqual(train.parse_args().cooldown_shape, shape)
        with mock.patch.object(sys, "argv", base + ["--cooldown-shape", "exp"]), \
                mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            train.parse_args()


class CooldownResumeTests(unittest.TestCase):
    def test_same_shape_always_allowed(self):
        train.check_cooldown_shape_resume("sqrt", "sqrt", TOTAL_STEPS - 1, STAGE1_STEPS)

    def test_branch_from_stage1_end_allowed(self):
        # stage1_end.pt is saved at step = STAGE1_STEPS - 1; old checkpoints imply linear.
        train.check_cooldown_shape_resume("linear", "cosine", STAGE1_STEPS - 1, STAGE1_STEPS)

    def test_change_after_cooldown_started_rejected(self):
        for ckpt_step in (STAGE1_STEPS, 12_999, TOTAL_STEPS - 1):
            with self.assertRaises(ValueError):
                train.check_cooldown_shape_resume("linear", "sqrt", ckpt_step, STAGE1_STEPS)


if __name__ == "__main__":
    unittest.main()
