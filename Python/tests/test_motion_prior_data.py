"""The motion prior dataset: the held-out split, the sampler and the travel conditioning."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.motion_features import travel_descriptors  # noqa: E402
from motion_prior.base import parse_overrides  # noqa: E402
from motion_prior.io import Calibration  # noqa: E402
from motion_prior_fixtures import WINDOW, gait_dataset, gait_sequences  # noqa: E402


class PriorDatasetTests(unittest.TestCase):
    def test_the_split_is_seeded_and_holds_out_about_the_asked_share(self):
        a, b = gait_dataset(seed=3), gait_dataset(seed=3)
        self.assertEqual([len(s) for s in a.heldout_sequences], [len(s) for s in b.heldout_sequences])
        total = len(a.train_sequences) + len(a.heldout_sequences)
        self.assertAlmostEqual(len(a.heldout_sequences) / total, 0.2, delta=0.1)

    def test_training_chunks_never_appear_among_held_out_ones(self):
        dataset = gait_dataset()
        train ={np.round(s[0], 5).tobytes() for s in dataset.train_sequences}
        for piece in dataset.heldout_sequences:
            self.assertNotIn(np.round(dataset.normalise(piece[:1])[0], 5).tobytes(), train)

    def test_sampled_travel_matches_the_descriptor_of_the_raw_window(self):
        dataset = gait_dataset()
        sampler = dataset.sampler('cpu', seed=0)
        windows, travel = sampler.sample(64)
        self.assertEqual(tuple(windows.shape), (64, WINDOW, dataset.n_features))
        raw = windows.numpy() * dataset.normalise.std + dataset.normalise.mean
        np.testing.assert_allclose(travel.numpy(), dataset.travel(travel_descriptors(raw)), atol=1e-4)

    def test_held_out_windows_are_prepared_like_training_ones(self):
        dataset = gait_dataset()
        windows, travel = dataset.heldout_windows(stride=4)
        self.assertEqual(windows.shape[1:], (WINDOW, dataset.n_features))
        self.assertEqual(travel.shape, (len(windows), 3))
        self.assertEqual(windows.dtype, np.float32)

    def test_holding_out_everything_is_refused(self):
        from motion_prior.data import PriorDataset
        with self.assertRaises(ValueError):
            PriorDataset(gait_sequences(count=2), 4, 1 / 30, WINDOW, holdout=1.0, seed=0)


class CalibrationTests(unittest.TestCase):
    def test_percentile_reads_a_score_against_the_held_out_scores(self):
        calibration = Calibration(np.arange(100, dtype=float))
        np.testing.assert_allclose(calibration.percentile(np.array([-1.0, 49.5, 200.0])),
                                   [0.0, 50.0, 100.0])


class OverrideTests(unittest.TestCase):
    def test_overrides_are_typed_like_their_defaults(self):
        defaults = {'latent': 32, 'beta': 1.0, 'conditional': True, 'name': 'x'}
        parsed = parse_overrides(['latent=16', 'beta=0.5', 'conditional=False', 'name=y'], defaults)
        self.assertEqual(parsed, {'latent': 16, 'beta': 0.5, 'conditional': False, 'name': 'y'})

    def test_an_unknown_key_is_refused(self):
        with self.assertRaises(ValueError):
            parse_overrides(['nope=1'], {'latent': 32})


if __name__ == '__main__':
    unittest.main()
