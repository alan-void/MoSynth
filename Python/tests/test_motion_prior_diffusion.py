"""The diffusion motion prior: what it ranks as unlike the database, and that its score is fixed."""

import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from motion_prior import io as prior_io  # noqa: E402
from motion_prior.adversarial import FeatureUnits, smooth  # noqa: E402
from motion_prior.base import batched_surprise  # noqa: E402
from motion_prior.diffusion import DiffusionPrior, cosine_alpha_bar, dct_matrix  # noqa: E402
from motion_prior.trainer import train  # noqa: E402
from motion_prior_fixtures import gait_dataset, implausible_windows  # noqa: E402

SMALL = {'width': 64, 'layers': 2, 'heads': 2, 'scoring_noise': 4, 'score_steps': (1, 8, 22)}


class DiffusionPriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = gait_dataset()
        torch.manual_seed(0)
        cls.prior = DiffusionPrior(cls.dataset.n_features, cls.dataset.window,
                                   cls.dataset.n_bones, **SMALL)
        cls.summary = cls.prior.fit(cls.dataset.sampler('cpu', seed=0), steps=600, batch_size=128)
        cls.heldout, cls.heldout_travel = cls.dataset.heldout_windows(stride=4)

    def score(self, windows, travel):
        return batched_surprise(self.prior, windows, travel, 'cpu')

    def test_held_out_motion_is_less_surprising_than_noise(self):
        noise, travel = implausible_windows(self.dataset, 200)
        self.assertLess(np.median(self.score(self.heldout, self.heldout_travel)),
                        np.median(self.score(noise, travel)))

    def test_training_windows_score_near_one_after_normalisation(self):
        windows, travel = self.dataset.sampler('cpu', seed=5).sample(512)
        self.assertAlmostEqual(float(np.mean(self.score(windows.numpy(), travel.numpy()))), 1.0,
                               delta=0.15)

    def test_a_score_does_not_depend_on_its_batch_and_repeats_exactly(self):
        windows, travel = self.heldout[:16], self.heldout_travel[:16]
        batch = self.score(windows, travel)
        alone = np.concatenate([self.score(windows[i:i + 1], travel[i:i + 1]) for i in range(16)])
        np.testing.assert_allclose(batch, alone, rtol=1e-4, atol=1e-5)
        np.testing.assert_array_equal(batch, self.score(windows, travel))

    def test_a_saved_prior_scores_exactly_as_it_did(self):
        windows, travel = self.heldout[:64], self.heldout_travel[:64]
        before = self.score(windows, travel)
        bone_names = [f'bone_{i}' for i in range(self.dataset.n_bones)]
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'toy.s0.diffusion.prior.pt')
            prior_io.save(path, self.prior, self.dataset.normalise, self.dataset.travel, before,
                          'toy', 0, {}, bone_names=bone_names)
            loaded = prior_io.load(path, 'cpu')
        self.assertEqual(loaded.bone_names, bone_names)
        np.testing.assert_array_equal(before, batched_surprise(loaded.prior, windows, travel, 'cpu'))

    def test_over_smoothed_motion_raises_surprise(self):
        windows = torch.from_numpy(self.heldout)
        units = FeatureUnits.from_dataset(self.dataset, 'cpu')
        smoothed = smooth(windows, windows.roll(7, dims=0), units, {'smooth_sigma': (3.0, 3.0)},
                          torch.Generator().manual_seed(0))
        smoothed_travel = units.travel_of(smoothed).numpy()
        self.assertGreater(np.median(self.score(smoothed.numpy(), smoothed_travel)),
                           np.median(self.score(self.heldout, self.heldout_travel)))

    def test_travel_calibration_round_trips_and_is_batch_independent(self):
        torch.manual_seed(1)
        prior = DiffusionPrior(self.dataset.n_features, self.dataset.window, self.dataset.n_bones,
                               calibration='travel', travel_neighbours=32, **SMALL)
        prior.fit(self.dataset.sampler('cpu', seed=1), steps=100, batch_size=64)
        windows, travel = self.heldout[:16], self.heldout_travel[:16]
        batch = batched_surprise(prior, windows, travel, 'cpu')
        alone = np.concatenate([batched_surprise(prior, windows[i:i + 1], travel[i:i + 1], 'cpu')
                                for i in range(16)])
        np.testing.assert_allclose(batch, alone, rtol=1e-4, atol=1e-5)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'toy.s1.diffusion.prior.pt')
            prior_io.save(path, prior, self.dataset.normalise, self.dataset.travel, batch,
                          'toy', 1, {})
            loaded = prior_io.load(path, 'cpu')
        np.testing.assert_array_equal(batch, batched_surprise(loaded.prior, windows, travel, 'cpu'))

    def test_wrong_travel_raises_surprise(self):
        wrong = self.heldout_travel.copy()
        wrong[:, 1] = np.where(self.heldout_travel[:, 1] >= 0, -1.5, 1.5)
        self.assertGreater(np.median(self.score(self.heldout, wrong)),
                           np.median(self.score(self.heldout, self.heldout_travel)))

    def test_the_summary_reports_the_loss_and_each_scoring_step(self):
        self.assertTrue(np.isfinite(self.summary['loss']))
        for step in self.prior.score_steps:
            self.assertGreater(self.summary[f'errorMean_t{step}'], 0.0)


class ScheduleTests(unittest.TestCase):
    def test_the_signal_fraction_falls_from_almost_all_to_almost_none(self):
        alpha_bar = cosine_alpha_bar(50)
        self.assertTrue(bool(torch.all(alpha_bar[1:] < alpha_bar[:-1])))
        self.assertGreater(float(alpha_bar[0]), 0.99)
        self.assertLess(float(alpha_bar[-1]), 1e-3)

    def test_a_scoring_step_outside_the_schedule_is_refused(self):
        with self.assertRaises(ValueError):
            DiffusionPrior(10, 4, 1, diffusion_steps=10, score_steps=(12,))

    def test_dct_matrix_is_orthonormal(self):
        mat = dct_matrix(30)
        np.testing.assert_allclose((mat @ mat.T).numpy(), np.eye(30), atol=1e-5)


class DiffusionTrainerTests(unittest.TestCase):
    def test_the_trainer_fits_a_diffusion_prior_end_to_end(self):
        prior, heldout, summary = train(gait_dataset(), 'diffusion', SMALL, steps=20,
                                        batch_size=64, seed=0, device='cpu')
        self.assertIsInstance(prior, DiffusionPrior)
        self.assertIn('seconds', summary)
        self.assertTrue(np.all(np.isfinite(heldout)))


if __name__ == '__main__':
    unittest.main()
