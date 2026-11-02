"""The VAE motion prior: what it scores as unlikely, determinism, checkpoints and conditioning."""

import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from motion_prior import io as prior_io  # noqa: E402
from motion_prior.base import batched_surprise  # noqa: E402
from motion_prior.trainer import train  # noqa: E402
from motion_prior.vae import VaePrior  # noqa: E402
from motion_prior_fixtures import gait_dataset, implausible_windows  # noqa: E402

SMALL = {'latent': 8, 'hidden': 64, 'importance_samples': 16}
STEPS = 400
BATCH = 64


class TrainedVaeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.dataset = gait_dataset()
        cls.prior = VaePrior(cls.dataset.n_features, cls.dataset.window, cls.dataset.n_bones,
                             **SMALL)
        cls.summary = cls.prior.fit(cls.dataset.sampler('cpu', seed=0), STEPS, BATCH)
        cls.windows, cls.travel = cls.dataset.heldout_windows(stride=4)

    def score(self, windows, travel):
        return batched_surprise(self.prior, windows, travel, 'cpu')

    def test_fit_reports_its_losses_and_active_units(self):
        for key in ('reconstructionNll', 'kl', 'activeUnits'):
            self.assertIsInstance(self.summary[key], float)
        self.assertGreater(self.summary['activeUnits'], 0)

    def test_held_out_motion_is_less_surprising_than_noise(self):
        noise, noise_travel = implausible_windows(self.dataset, 200)
        self.assertLess(np.median(self.score(self.windows, self.travel)),
                        np.median(self.score(noise, noise_travel)))

    def test_surprise_does_not_depend_on_the_batch_or_the_call(self):
        windows, travel = self.windows[:12], self.travel[:12]
        together = self.score(windows, travel)
        alone = np.concatenate([self.score(windows[i:i + 1], travel[i:i + 1])
                                for i in range(len(windows))])
        np.testing.assert_allclose(alone, together, rtol=1e-5, atol=1e-3)
        np.testing.assert_array_equal(self.score(windows, travel), together)

    def test_a_checkpoint_round_trip_reproduces_the_surprise(self):
        heldout = self.score(self.windows, self.travel)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, prior_io.checkpoint_name('Toy', 'vae', 0))
            prior_io.save(path, self.prior, self.dataset.normalise, self.dataset.travel, heldout,
                          'Toy', 0, self.summary)
            loaded = prior_io.load(path, 'cpu')
        self.assertIsInstance(loaded.prior, VaePrior)
        np.testing.assert_array_equal(
            batched_surprise(loaded.prior, self.windows, self.travel, 'cpu'), heldout)

    def test_pairing_a_window_with_another_speed_raises_its_surprise(self):
        # Swap travel between the slowest and fastest quarters, so every pairing is far off.
        order = np.argsort(self.travel[:, 1])
        quarter = len(order) // 4
        slow, fast = order[:quarter], order[-quarter:]
        windows = np.concatenate([self.windows[slow], self.windows[fast]])
        right = np.concatenate([self.travel[slow], self.travel[fast]])
        wrong = np.concatenate([self.travel[fast], self.travel[slow]])
        self.assertLess(np.median(self.score(windows, right)),
                        np.median(self.score(windows, wrong)))


class VaeTrainerTests(unittest.TestCase):
    def test_the_trainer_runs_a_vae_end_to_end(self):
        prior, heldout, summary = train(gait_dataset(), 'vae', {}, 20, 32, 0, 'cpu')
        self.assertIsInstance(prior, VaePrior)
        self.assertEqual(len(heldout), summary['heldoutWindows'])
        self.assertIn('seconds', summary)
        self.assertTrue(np.all(np.isfinite(heldout)))


if __name__ == '__main__':
    unittest.main()
