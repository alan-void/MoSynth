"""
A motion prior that is an exact density: PCA, then a conditional normalizing flow on the PCA code.

A flattened window is projected onto its top ``components`` principal directions and whitened, and
a RealNVP-style flow conditioned on travel models that code. The discarded directions are an
isotropic Gaussian at their mean variance, as in probabilistic PCA, so the flow's likelihood, the
whitening Jacobian and the residual's Gaussian density add up to an exact density in the full
window space. Training windows carry a little isotropic noise (``training_noise``), and every
variance includes it, so a database that never moves along some direction cannot make the density
infinitely sharp there.

Surprise is that density's negative log, in nats per window. Exact likelihoods still favour
low-variance, smooth inputs over real motion -- a window that barely moves can score better than
the data -- which is why a surprise is read as a percentile of held-out database windows rather
than on its own.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from motion_prior.base import MotionPrior
from motion_prior.data import WindowSampler

TRAVEL_DIMS = 3

# Bound on a coupling layer's log-scale, so one layer can stretch a dimension at most e^3-fold.
SCALE_BOUND = 3.0

LOG_2PI = math.log(2.0 * math.pi)

# Windows drawn per pass while accumulating the PCA covariance.
PCA_CHUNK = 1024


class ActNorm(nn.Module):
    """Per-dimension affine map, initialised from the first training batch to unit variance."""

    def __init__(self, dim: int):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(dim))
        self.log_scale = nn.Parameter(torch.zeros(dim))
        # A buffer, so a loaded model keeps its initialisation instead of redoing it on new data.
        self.register_buffer('initialized', torch.tensor(False))

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.training and not bool(self.initialized):
            with torch.no_grad():
                self.bias.copy_(-z.mean(dim=0))
                self.log_scale.copy_(-torch.log(z.std(dim=0, unbiased=False) + 1e-6))
                self.initialized.fill_(True)
        log_det = self.log_scale.sum().expand(z.shape[0])
        return (z + self.bias) * torch.exp(self.log_scale), log_det

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        return z * torch.exp(-self.log_scale) - self.bias


class AffineCoupling(nn.Module):
    """Scales and shifts the second half of the code by a function of the first half and travel."""

    def __init__(self, dim: int, condition_dim: int, hidden: int):
        super().__init__()
        self.split = dim // 2
        moved = dim - self.split
        self.net = nn.Sequential(
            nn.Linear(self.split + condition_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2 * moved))
        # Starting at the identity keeps the first steps from blowing up the likelihood.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _scale_shift(self, kept: torch.Tensor,
                     condition: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = kept if condition is None else torch.cat([kept, condition], dim=1)
        raw_scale, shift = self.net(inputs).chunk(2, dim=1)
        return SCALE_BOUND * torch.tanh(raw_scale / SCALE_BOUND), shift

    def forward(self, z: torch.Tensor,
                condition: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        kept, moved = z[:, :self.split], z[:, self.split:]
        log_scale, shift = self._scale_shift(kept, condition)
        return torch.cat([kept, moved * torch.exp(log_scale) + shift], dim=1), log_scale.sum(dim=1)

    def inverse(self, z: torch.Tensor, condition: torch.Tensor | None) -> torch.Tensor:
        kept, moved = z[:, :self.split], z[:, self.split:]
        log_scale, shift = self._scale_shift(kept, condition)
        return torch.cat([kept, (moved - shift) * torch.exp(-log_scale)], dim=1)


class FlowStep(nn.Module):
    """ActNorm, a fixed permutation, then an affine coupling."""

    def __init__(self, dim: int, condition_dim: int, hidden: int):
        super().__init__()
        self.norm = ActNorm(dim)
        permutation = torch.randperm(dim)
        self.register_buffer('permutation', permutation)
        self.register_buffer('inverse_permutation', torch.argsort(permutation))
        self.coupling = AffineCoupling(dim, condition_dim, hidden)

    def forward(self, z: torch.Tensor,
                condition: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        z, norm_log_det = self.norm(z)
        z, coupling_log_det = self.coupling(z[:, self.permutation], condition)
        return z, norm_log_det + coupling_log_det

    def inverse(self, z: torch.Tensor, condition: torch.Tensor | None) -> torch.Tensor:
        z = self.coupling.inverse(z, condition)[:, self.inverse_permutation]
        return self.norm.inverse(z)


class FlowPrior(MotionPrior):
    """PCA to ``components`` whitened dimensions, then a travel-conditioned RealNVP flow."""

    kind = 'flow'
    defaults = {
        'components': 256,
        'coupling_layers': 8,
        'hidden': 512,
        'lr': 1e-3,
        'weight_decay': 1e-4,
        'grad_clip': 1.0,
        'pca_samples': 20000,
        'training_noise': 1e-3,
        'conditional': True,
    }

    def __init__(self, n_features: int, window: int, n_bones: int, **hyper: Any):
        super().__init__(n_features, window, n_bones, **hyper)
        dims = window * n_features
        self.components = min(int(self.hyper['components']), dims)
        condition_dim = TRAVEL_DIMS if self.hyper['conditional'] else 0

        self.register_buffer('pca_mean', torch.zeros(dims))
        self.register_buffer('pca_basis', torch.zeros(dims, self.components))
        self.register_buffer('pca_variance', torch.ones(self.components))
        self.register_buffer('residual_variance', torch.tensor(1.0))
        self.flow = nn.ModuleList(FlowStep(self.components, condition_dim, self.hyper['hidden'])
                                  for _ in range(self.hyper['coupling_layers']))

    @property
    def residual_dims(self) -> int:
        return self.pca_mean.numel() - self.components

    def forward_flow(self, code: torch.Tensor,
                     travel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Whitened code -> base sample, with the log-determinant of the map per window."""
        condition = travel if self.hyper['conditional'] else None
        log_det = torch.zeros(code.shape[0], device=code.device)
        for step in self.flow:
            code, step_log_det = step(code, condition)
            log_det = log_det + step_log_det
        return code, log_det

    def inverse_flow(self, z: torch.Tensor, travel: torch.Tensor) -> torch.Tensor:
        condition = travel if self.hyper['conditional'] else None
        for step in reversed(self.flow):
            z = step.inverse(z, condition)
        return z

    def log_prob(self, windows: torch.Tensor, travel: torch.Tensor) -> torch.Tensor:
        """(m,) log-density of (m, window, features) windows in the full window space."""
        centred = windows.reshape(windows.shape[0], -1) - self.pca_mean
        projection = centred @ self.pca_basis
        residual = centred - projection @ self.pca_basis.T

        z, flow_log_det = self.forward_flow(projection * torch.rsqrt(self.pca_variance), travel)
        base = -0.5 * (z.square() + LOG_2PI).sum(dim=1)
        whitening_log_det = -0.5 * torch.log(self.pca_variance).sum()
        residual_log_norm = self.residual_dims * (LOG_2PI + torch.log(self.residual_variance))
        residual_log_p = -0.5 * (residual.square().sum(dim=1) / self.residual_variance
                                 + residual_log_norm)
        return base + flow_log_det + whitening_log_det + residual_log_p

    def surprise(self, windows: torch.Tensor, travel: torch.Tensor) -> torch.Tensor:
        return -self.log_prob(windows, travel)

    @torch.no_grad()
    def _fit_pca(self, sampler: WindowSampler) -> dict[str, float]:
        """
        Fits the PCA buffers from a covariance accumulated over ``pca_samples`` drawn windows.

        Peak memory is two D x D matrices (covariance and eigenvectors) and never the samples
        themselves, which at real sizes would be the larger.
        """
        dims = self.pca_mean.numel()
        device = self.pca_mean.device
        target = int(self.hyper['pca_samples'])

        # Accumulating about the first chunk's mean keeps the float32 second moment accurate.
        shift = None
        total = torch.zeros(dims, dtype=torch.float64, device=device)
        second = torch.zeros(dims, dims, device=device)
        count = 0
        while count < target:
            windows, _ = sampler.sample(min(PCA_CHUNK, target - count))
            flat = windows.reshape(windows.shape[0], -1)
            if shift is None:
                shift = flat.mean(dim=0)
            flat = flat - shift
            total += flat.sum(dim=0, dtype=torch.float64)
            second.addmm_(flat.T, flat)
            count += flat.shape[0]

        offset = total / count
        covariance = second.div_(count).sub_(torch.outer(offset, offset).float())
        trace = float(covariance.diagonal().sum())
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)

        kept = eigenvalues[-self.components:].flip(0).clamp_min(0.0)
        kept_total = float(kept.sum())
        residual = max(trace - kept_total, 0.0) / self.residual_dims if self.residual_dims else 0.0
        # Training windows carry this noise, so every variance the density is built on includes it.
        noise = float(self.hyper['training_noise']) * trace / dims

        self.pca_mean.copy_((shift.double() + offset).float())
        self.pca_basis.copy_(eigenvectors[:, -self.components:].flip(1).float())
        self.pca_variance.copy_(kept + noise)
        self.residual_variance.fill_(residual + noise)
        return {'explainedVariance': min(kept_total / trace, 1.0) if trace > 0 else 1.0,
                'residualVariance': float(self.residual_variance),
                'trainingNoiseVariance': noise,
                'components': float(self.components)}

    def fit(self, sampler: WindowSampler, steps: int, batch_size: int) -> dict[str, float]:
        summary = self._fit_pca(sampler)
        noise_std = math.sqrt(summary['trainingNoiseVariance'])

        parameters = list(self.flow.parameters())
        optimiser = torch.optim.AdamW(parameters, lr=self.hyper['lr'],
                                      weight_decay=self.hyper['weight_decay'])
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=max(steps, 1))
        # The final NLL is averaged over the closing steps, since one batch is a noisy reading.
        tail = max(1, min(100, steps // 10))
        recent = []

        self.train()
        for step in range(steps):
            windows, travel = sampler.sample(batch_size)
            windows = windows + noise_std * torch.randn_like(windows)
            nll = -self.log_prob(windows, travel).mean()
            optimiser.zero_grad(set_to_none=True)
            # Per kept dimension, so the clip threshold means the same whatever ``components`` is.
            (nll / self.components).backward()
            nn.utils.clip_grad_norm_(parameters, self.hyper['grad_clip'])
            optimiser.step()
            schedule.step()
            if step >= steps - tail:
                recent.append(nll.detach())
        self.eval()

        summary['nll'] = float(torch.stack(recent).mean()) if recent else float('nan')
        return summary
