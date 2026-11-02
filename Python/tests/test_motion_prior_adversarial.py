"""The adversarial motion prior: its corruptions, their consistency, and the trained critic."""

import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.motion_features import feature_groups  # noqa: E402
from motion_prior import io as prior_io  # noqa: E402
from motion_prior.adversarial import (CORRUPTIONS, AdversarialPrior, FeatureUnits,  # noqa: E402
                                      corrupt)
from motion_prior.base import batched_surprise  # noqa: E402
from motion_prior.trainer import train  # noqa: E402
from motion_prior_fixtures import (FRAME_TIME, N_BONES, WINDOW, gait_dataset,  # noqa: E402
                                   implausible_windows)

GROUPS = feature_groups(N_BONES)


def raw(dataset, windows: torch.Tensor) -> np.ndarray:
    return windows.numpy() * dataset.normalise.std + dataset.normalise.mean


class CorruptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = gait_dataset()
        cls.units = FeatureUnits.from_dataset(cls.dataset, 'cpu')
        cls.windows, cls.travel = cls.dataset.sampler('cpu', seed=0).sample(64)
        cls.partners = cls.windows.roll(1, dims=0)

    def apply(self, name: str, seed: int = 0) -> torch.Tensor:
        generator = torch.Generator().manual_seed(seed)
        return CORRUPTIONS[name](self.windows, self.partners, self.units,
                                 AdversarialPrior.defaults, generator)

    def test_each_corruption_keeps_the_shape_leaves_its_input_and_changes_the_window(self):
        before = self.windows.clone()
        for name in CORRUPTIONS:
            with self.subTest(name):
                out = self.apply(name)
                self.assertEqual(out.shape, self.windows.shape)
                torch.testing.assert_close(self.windows, before, rtol=0, atol=0)
                changed = (out - self.windows).abs().amax(dim=(1, 2)) > 1e-3
                self.assertGreaterEqual(changed.float().mean().item(), 0.9)

    def test_a_travel_mismatch_carries_its_partners_travel(self):
        out = self.apply('travel_mismatch')
        torch.testing.assert_close(self.units.travel_of(out), self.units.travel_of(self.partners))
        forward = 1
        moved = (self.units.travel_of(out) - self.travel)[:, forward].abs() > 1e-2
        self.assertGreaterEqual(moved.float().mean().item(), 0.9)

    def test_velocities_stay_the_finite_difference_of_positions(self):
        # The fixture's velocities are exactly its position steps, so every corruption must keep
        # that within the window (the step out of the last frame is not in it).
        for name in CORRUPTIONS:
            with self.subTest(name):
                out = raw(self.dataset, self.apply(name))
                steps = (out[:, 1:, GROUPS.positions] - out[:, :-1, GROUPS.positions]) / FRAME_TIME
                np.testing.assert_allclose(out[:, :-1, GROUPS.velocities], steps, atol=2e-3)

    def test_a_freeze_holds_one_pose_and_stands_still_after_it(self):
        out = raw(self.dataset, self.apply('freeze'))
        for window in out:
            still = np.abs(window[:, GROUPS.velocities]).max(axis=1) < 1e-4
            hold = int(np.argmax(still))
            self.assertTrue(still[hold:].all())
            self.assertLess(hold, WINDOW - 1)
            np.testing.assert_allclose(window[hold:, GROUPS.positions],
                                       np.broadcast_to(window[hold, GROUPS.positions],
                                                       window[hold:, GROUPS.positions].shape),
                                       atol=1e-5)
            np.testing.assert_allclose(window[hold:, GROUPS.frame_rates], 0.0, atol=1e-5)

    def test_every_spliced_frame_is_a_frame_of_one_source(self):
        out = self.apply('splice')
        for a, b, spliced in zip(self.windows, self.partners, out):
            gap = (spliced[:, GROUPS.positions] - b[:, GROUPS.positions]).abs().amax(dim=1)
            from_b = gap < 1e-6
            cut = int(torch.argmax(from_b.int()))
            self.assertGreater(cut, 0)
            self.assertTrue(from_b[cut:].all())
            torch.testing.assert_close(spliced[:cut - 1], a[:cut - 1])
            torch.testing.assert_close(spliced[cut:], b[cut:])
            torch.testing.assert_close(spliced[cut - 1, GROUPS.positions],
                                       a[cut - 1, GROUPS.positions])

    def test_corrupt_measures_each_negatives_travel_from_its_own_frame_rates(self):
        negatives, travel, index = corrupt(self.windows, self.units, AdversarialPrior.defaults,
                                           torch.Generator().manual_seed(1))
        self.assertEqual(negatives.shape, self.windows.shape)
        self.assertEqual(tuple(travel.shape), (64, 3))
        self.assertTrue(((index >= 0) & (index < len(CORRUPTIONS))).all())
        torch.testing.assert_close(travel, self.units.travel_of(negatives))


class TrainedCriticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.dataset = gait_dataset()
        cls.sampler = cls.dataset.sampler('cpu', seed=0)
        cls.prior = AdversarialPrior(cls.dataset.n_features, WINDOW, N_BONES, hidden=64, lr=1e-3)
        cls.summary = cls.prior.fit(cls.sampler, steps=400, batch_size=128)
        cls.heldout, cls.heldout_travel = cls.dataset.heldout_windows(stride=2)

    def surprise(self, windows: np.ndarray, travel: np.ndarray) -> np.ndarray:
        return batched_surprise(self.prior, windows, travel, 'cpu')

    def test_held_out_real_windows_are_less_surprising_than_corrupted_and_noise(self):
        real = self.surprise(self.heldout, self.heldout_travel)
        units = FeatureUnits.from_dataset(self.dataset, 'cpu')
        negatives, travel, _ = corrupt(torch.from_numpy(self.heldout), units, self.prior.hyper,
                                       torch.Generator().manual_seed(3))
        corrupted = self.surprise(negatives.numpy(), travel.numpy())
        noise = self.surprise(*implausible_windows(self.dataset, 256))
        self.assertLess(np.median(real), np.median(corrupted))
        self.assertLess(np.median(real), np.median(noise))

    def test_fit_reports_accuracy_on_real_windows_and_per_corruption(self):
        for key in ['loss', 'gradientPenalty', 'acc_real'] + [f'acc_{n}' for n in CORRUPTIONS]:
            self.assertIn(key, self.summary)
            self.assertIsInstance(self.summary[key], float)

    def test_surprise_is_deterministic_and_independent_of_the_batch(self):
        windows = torch.from_numpy(self.heldout[:40])
        travel = torch.from_numpy(self.heldout_travel[:40])
        with torch.no_grad():
            whole = self.prior.surprise(windows, travel)
            again = self.prior.surprise(windows, travel)
            alone = torch.cat([self.prior.surprise(windows[i:i + 1], travel[i:i + 1])
                               for i in range(len(windows))])
        torch.testing.assert_close(whole, again, rtol=0, atol=0)
        torch.testing.assert_close(whole, alone, rtol=1e-5, atol=1e-5)

    def test_a_saved_checkpoint_scores_exactly_as_before(self):
        expected = self.surprise(self.heldout, self.heldout_travel)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, prior_io.checkpoint_name('fixture', 'adversarial', 0))
            prior_io.save(path, self.prior, self.dataset.normalise, self.dataset.travel, expected,
                          'fixture', 0, self.summary)
            loaded = prior_io.load(path, 'cpu')
        np.testing.assert_array_equal(
            batched_surprise(loaded.prior, self.heldout, self.heldout_travel, 'cpu'), expected)
        self.assertEqual(loaded.prior.hyper, self.prior.hyper)


class TrainerTests(unittest.TestCase):
    def test_the_trainer_fits_an_adversarial_prior_end_to_end(self):
        dataset = gait_dataset()
        prior, heldout, summary = train(dataset, 'adversarial', {}, 20, 32, 0, 'cpu')
        self.assertIsInstance(prior, AdversarialPrior)
        self.assertEqual(len(heldout), summary['heldoutWindows'])
        self.assertIn('seconds', summary)
        for name in CORRUPTIONS:
            self.assertIn(f'acc_{name}', summary)


if __name__ == '__main__':
    unittest.main()
