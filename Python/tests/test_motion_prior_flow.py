"""The flow motion prior: what it ranks as unlike the database, and that its density is exact."""

import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from motion_prior import io as prior_io  # noqa: E402
from motion_prior.base import batched_surprise  # noqa: E402
from motion_prior.flow import AffineCoupling, FlowPrior  # noqa: E402
from motion_prior.trainer import train  # noqa: E402
from motion_prior_fixtures import gait_dataset, implausible_windows  # noqa: E402

SMALL = {'components': 32, 'coupling_layers': 4, 'hidden': 64, 'pca_samples': 4000}


def trained_prior(dataset, steps: int = 400) -> tuple[FlowPrior, dict]:
    torch.manual_seed(0)
    prior = FlowPrior(dataset.n_features, dataset.window, dataset.n_bones, **SMALL)
    summary = prior.fit(dataset.sampler('cpu', seed=0), steps=steps, batch_size=128)
    return prior, summary


class FlowPriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = gait_dataset()
        cls.prior, cls.summary = trained_prior(cls.dataset)
        cls.heldout, cls.heldout_travel = cls.dataset.heldout_windows(stride=4)

    def score(self, windows, travel):
        return batched_surprise(self.prior, windows, travel, 'cpu')

    def test_held_out_motion_is_less_surprising_than_noise(self):
        noise, travel = implausible_windows(self.dataset, 200)
        self.assertLess(np.median(self.score(self.heldout, self.heldout_travel)),
                        np.median(self.score(noise, travel)))

    def test_a_score_does_not_depend_on_its_batch_and_repeats_exactly(self):
        windows, travel = self.heldout[:16], self.heldout_travel[:16]
        batch = self.score(windows, travel)
        alone = np.concatenate([self.score(windows[i:i + 1], travel[i:i + 1]) for i in range(16)])
        np.testing.assert_allclose(batch, alone, rtol=1e-5, atol=1e-3)
        np.testing.assert_array_equal(batch, self.score(windows, travel))

    def test_a_saved_prior_scores_exactly_as_it_did(self):
        windows, travel = self.heldout[:64], self.heldout_travel[:64]
        before = self.score(windows, travel)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'toy.s0.flow.prior.pt')
            prior_io.save(path, self.prior, self.dataset.normalise, self.dataset.travel, before,
                          'toy', 0, {})
            loaded = prior_io.load(path, 'cpu')
        self.assertTrue(all(bool(step.norm.initialized) for step in loaded.prior.flow))
        after = batched_surprise(loaded.prior, windows, travel, 'cpu')
        np.testing.assert_array_equal(before, after)

    def test_the_flow_inverts_its_own_forward_map(self):
        code = torch.randn(8, self.prior.components)
        travel = torch.from_numpy(self.heldout_travel[:8])
        with torch.no_grad():
            z, _ = self.prior.forward_flow(code, travel)
            np.testing.assert_allclose(self.prior.inverse_flow(z, travel).numpy(), code.numpy(),
                                       atol=1e-4)

    def test_the_flow_log_determinant_matches_its_jacobian(self):
        code = torch.randn(1, self.prior.components)
        travel = torch.from_numpy(self.heldout_travel[:1])
        with torch.no_grad():
            _, log_det = self.prior.forward_flow(code, travel)
        jacobian = torch.autograd.functional.jacobian(
            lambda y: self.prior.forward_flow(y[None], travel)[0][0], code[0])
        self.assertAlmostEqual(float(log_det[0]), float(torch.linalg.slogdet(jacobian)[1]),
                               delta=1e-3 * max(1.0, abs(float(log_det[0]))))

    def test_wrong_travel_raises_surprise(self):
        wrong = self.heldout_travel.copy()
        # Send every window's forward speed to the far end of the database's range.
        wrong[:, 1] = np.where(self.heldout_travel[:, 1] >= 0, -1.5, 1.5)
        self.assertGreater(np.median(self.score(self.heldout, wrong)),
                           np.median(self.score(self.heldout, self.heldout_travel)))

    def test_the_summary_reports_the_pca_and_the_likelihood(self):
        self.assertGreater(self.summary['explainedVariance'], 0.9)
        self.assertGreater(self.summary['residualVariance'], 0.0)
        self.assertTrue(np.isfinite(self.summary['nll']))


class CouplingTests(unittest.TestCase):
    def test_one_layer_inverts_and_its_log_determinant_matches_its_jacobian(self):
        torch.manual_seed(1)
        layer = AffineCoupling(dim=5, condition_dim=3, hidden=8)
        # Non-zero last layer, so the layer is not the identity it starts as.
        torch.nn.init.normal_(layer.net[-1].weight, std=0.5)
        z, condition = torch.randn(1, 5), torch.randn(1, 3)
        with torch.no_grad():
            out, log_det = layer(z, condition)
            restored = layer.inverse(out, condition)
        np.testing.assert_allclose(restored.numpy(), z.numpy(), atol=1e-5)
        jacobian = torch.autograd.functional.jacobian(
            lambda y: layer(y[None], condition)[0][0], z[0])
        self.assertAlmostEqual(float(log_det[0]), float(torch.linalg.slogdet(jacobian)[1]),
                               places=4)


class FlowTrainerTests(unittest.TestCase):
    def test_the_trainer_fits_a_flow_end_to_end(self):
        dataset = gait_dataset()
        prior, heldout, summary = train(dataset, 'flow', {'components': 32}, steps=20,
                                        batch_size=64, seed=0, device='cpu')
        self.assertIsInstance(prior, FlowPrior)
        self.assertIn('seconds', summary)
        for key in ('nll', 'explainedVariance', 'residualVariance'):
            self.assertTrue(np.isfinite(summary[key]), key)
        self.assertTrue(np.all(np.isfinite(heldout)))


if __name__ == '__main__':
    unittest.main()
