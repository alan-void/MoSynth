"""
A conditional variational autoencoder as a motion prior.

A temporal convolutional encoder maps a window, with the travel it made, to a Gaussian posterior
over a small latent; an MLP decodes the latent and the travel back to the window's mean, under a
learned variance per feature group. Training maximises the evidence lower bound.

``surprise`` is the negative importance-weighted bound on log p(window | travel), in nats per
window: an estimate of how improbable the window is under the database's motion for that travel.
Likelihood favours low-variance motion, so an over-smoothed window can score as more likely than
real data; that is why a score is read as a percentile of held-out database windows, never alone.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from torch import nn

from benchmark.motion_features import feature_groups
from motion_prior.base import MotionPrior
from motion_prior.data import WindowSampler

TRAVEL_FEATURES = 3

# The importance samples are drawn once from this seed, so a window's surprise never depends on
# the RNG state or on what else is in its batch.
IMPORTANCE_SEED = 0

# Upper bound on decoded elements held at once while scoring, which bounds surprise's memory.
SCORING_ELEMENTS = 1 << 24

# Fresh windows drawn after training to count the latent dimensions in use.
ACTIVE_UNIT_WINDOWS = 2048
ACTIVE_UNIT_VARIANCE = 0.01

LOG_2PI = math.log(2.0 * math.pi)


class VaePrior(MotionPrior):
    """
    A Gaussian-decoder VAE over normalised windows, conditioned on standardised travel when
    ``conditional``.
    """

    kind: ClassVar[str] = 'vae'
    defaults: ClassVar[dict[str, Any]] = {
        'latent': 32,
        'hidden': 256,
        'lr': 1e-3,
        'weight_decay': 1e-4,
        'kl_warmup': 0.25,
        'free_bits': 0.1,
        'min_std': 0.1,
        'grad_clip': 1.0,
        'importance_samples': 64,
        'conditional': True,
    }

    def __init__(self, n_features: int, window: int, n_bones: int, **hyper: Any):
        super().__init__(n_features, window, n_bones, **hyper)
        latent, hidden = self.hyper['latent'], self.hyper['hidden']
        self.latent = latent
        self.conditional = self.hyper['conditional']
        condition = TRAVEL_FEATURES if self.conditional else 0

        self.encoder = nn.Sequential(
            nn.Conv1d(n_features + condition, hidden, 3, padding=1), nn.ELU(),
            nn.Conv1d(hidden, hidden, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv1d(hidden, hidden, 3, stride=2, padding=1), nn.ELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(hidden, 2 * latent))
        self.decoder = nn.Sequential(
            nn.Linear(latent + condition, 2 * hidden), nn.ELU(),
            nn.Linear(2 * hidden, 2 * hidden), nn.ELU(),
            nn.Linear(2 * hidden, window * n_features))

        groups = feature_groups(n_bones)
        if groups.frame_rates.stop != n_features:
            raise ValueError(f"{n_features} features do not match the layout of {n_bones} bones.")
        group_of_feature = torch.zeros(n_features, dtype=torch.long)
        for index, group in enumerate(groups):
            group_of_feature[group] = index
        self.register_buffer('group_of_feature', group_of_feature, persistent=False)
        self.group_log_var = nn.Parameter(torch.zeros(len(groups)))

        generator = torch.Generator().manual_seed(IMPORTANCE_SEED)
        self.register_buffer('importance_noise',
                             torch.randn(self.hyper['importance_samples'], latent,
                                         generator=generator))

    def decoder_log_var(self) -> torch.Tensor:
        """(n_features,) decoder log-variance, softly floored at ``min_std``."""
        floor = 2.0 * math.log(self.hyper['min_std'])
        return (floor + F.softplus(self.group_log_var - floor))[self.group_of_feature]

    def encode(self, windows: torch.Tensor,
               travel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Posterior mean and log-variance, each (m, latent)."""
        x = windows
        if self.conditional:
            x = torch.cat([x, travel[:, None, :].expand(-1, self.window, -1)], dim=2)
        mean, log_var = self.encoder(x.transpose(1, 2)).chunk(2, dim=1)
        return mean, log_var

    def decode(self, z: torch.Tensor, travel: torch.Tensor) -> torch.Tensor:
        """(m, window, features) decoded mean of (m, latent) latents."""
        if self.conditional:
            z = torch.cat([z, travel], dim=1)
        return self.decoder(z).view(-1, self.window, self.n_features)

    def log_likelihood(self, windows: torch.Tensor, decoded: torch.Tensor) -> torch.Tensor:
        """(m,) log p(window | z) in nats, summed over frames and features."""
        log_var = self.decoder_log_var()
        squared = (windows - decoded) ** 2 * torch.exp(-log_var)
        return -0.5 * (squared + log_var + LOG_2PI).sum(dim=(1, 2))

    def fit(self, sampler: WindowSampler, steps: int, batch_size: int) -> dict[str, float]:
        self.train()
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hyper['lr'],
                                      weight_decay=self.hyper['weight_decay'])
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(steps, 1))
        warmup_steps = max(self.hyper['kl_warmup'] * steps, 1.0)
        elements = self.window * self.n_features

        # Reported losses average the last stretch of training rather than one noisy batch.
        tail = max(steps // 20, 1)
        reported_nll, reported_kl = 0.0, 0.0
        for step in range(steps):
            windows, travel = sampler.sample(batch_size)
            mean, log_var = self.encode(windows, travel)
            z = mean + torch.exp(0.5 * log_var) * torch.randn_like(mean)
            nll = -self.log_likelihood(windows, self.decode(z, travel)).mean()

            kl_per_dim = 0.5 * (mean ** 2 + log_var.exp() - 1.0 - log_var).mean(dim=0)
            kl_charged = kl_per_dim.clamp_min(self.hyper['free_bits']).sum()
            beta = min(1.0, (step + 1) / warmup_steps)
            loss = (nll + beta * kl_charged) / elements

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), self.hyper['grad_clip'])
            optimizer.step()
            schedule.step()

            if step >= steps - tail:
                reported_nll += nll.item() / tail
                reported_kl += kl_per_dim.sum().item() / tail

        self.eval()
        with torch.no_grad():
            windows, travel = sampler.sample(ACTIVE_UNIT_WINDOWS)
            mean, _ = self.encode(windows, travel)
            active = int((mean.var(dim=0) > ACTIVE_UNIT_VARIANCE).sum())

            group_std = torch.exp(0.5 * self.decoder_log_var())
            groups = feature_groups(self.n_bones)

        return {'reconstructionNll': reported_nll, 'kl': reported_kl,
                'negativeElbo': reported_nll + reported_kl, 'activeUnits': float(active),
                'positionStd': float(group_std[groups.positions.start]),
                'velocityStd': float(group_std[groups.velocities.start]),
                'frameRateStd': float(group_std[groups.frame_rates.start])}

    def surprise(self, windows: torch.Tensor, travel: torch.Tensor) -> torch.Tensor:
        m = windows.shape[0]
        mean, log_var = self.encode(windows, travel)
        std = torch.exp(0.5 * log_var)
        noise = self.importance_noise
        samples = noise.shape[0]

        # log p(z) - log q(z|x) for z = mean + std * noise; the 2*pi terms cancel.
        z = mean[:, None, :] + std[:, None, :] * noise[None, :, :]
        log_prior_ratio = -0.5 * (z ** 2).sum(dim=2) + 0.5 * (noise ** 2).sum(dim=1)[None, :] \
            + 0.5 * log_var.sum(dim=1, keepdim=True)

        chunk = max(1, SCORING_ELEMENTS // max(m * self.window * self.n_features, 1))
        log_weights = []
        for start in range(0, samples, chunk):
            count = min(chunk, samples - start)
            flat_z = z[:, start:start + count].reshape(m * count, self.latent)
            flat_travel = travel.repeat_interleave(count, dim=0)
            flat_windows = windows.repeat_interleave(count, dim=0)
            log_likelihood = self.log_likelihood(flat_windows, self.decode(flat_z, flat_travel))
            log_weights.append(log_likelihood.view(m, count))
        log_weights = torch.cat(log_weights, dim=1) + log_prior_ratio
        return -(torch.logsumexp(log_weights, dim=1) - math.log(samples))
