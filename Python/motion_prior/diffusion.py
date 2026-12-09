"""
A denoising diffusion model as a motion prior.

A 1D-RoPE transformer with AdaLN conditioning predicts the clean window (``x0``) from a noised
window, conditioned on the diffusion step and the window's travel. Predicting ``x0`` rather than
full-rank Gaussian noise avoids a width bottleneck on wide skeletons, and partial DCT equalisation
along time gives mid- and high-frequency motion real signal-to-noise ratio during training.

``surprise`` scores each window with two-sided typicality across DCT frequency bands: the denoiser's
squared error is decomposed into low, stride, mid and high frequency bands at fixed scoring steps,
log-transformed, and standardised against training windows (globally or matched by travel). Both
unusually high error (pops, jitter, bad poses) and unusually low error (over-smoothing, slow motion)
raise ``surprise``, with training windows averaging near 1.0.
"""

from __future__ import annotations

import copy
import math
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from torch import nn

from benchmark.motion_features import feature_groups
from motion_prior.base import MotionPrior
from motion_prior.data import WindowSampler

TRAVEL_FEATURES = 3

# The scoring noise is drawn once from this seed, so a window's surprise never depends on the RNG
# state or on what else is in its batch.
SCORING_SEED = 0

# Training windows drawn after training to calibrate band statistics and DCT equalisation scales.
CALIBRATION_WINDOWS = 2048
BAND_SCALE_WINDOWS = 8192

# Minimum log-error standard deviation so a near-constant band cannot explode z-scores.
MIN_LOG_STD = 1e-3


def cosine_alpha_bar(steps: int) -> torch.Tensor:
    """(steps,) cumulative signal fraction of the cosine schedule (Nichol & Dhariwal 2021)."""
    t = torch.arange(1, steps + 1, dtype=torch.float64) / steps
    offset = 0.008
    f = torch.cos((t + offset) / (1 + offset) * math.pi / 2) ** 2
    f0 = math.cos(offset / (1 + offset) * math.pi / 2) ** 2
    return (f / f0).clamp(1e-5, 1.0).float()


def step_embedding(steps: torch.Tensor, dim: int) -> torch.Tensor:
    """(m, dim) sinusoidal embedding of integer diffusion steps."""
    half = dim // 2
    frequencies = torch.exp(-math.log(10000.0) * torch.arange(half, device=steps.device) / half)
    angles = steps.float()[:, None] * frequencies[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


def dct_matrix(length: int) -> torch.Tensor:
    """(length, length) orthonormal DCT-II matrix along time."""
    k = torch.arange(length, dtype=torch.float64)[:, None]
    i = torch.arange(length, dtype=torch.float64)[None, :]
    matrix = torch.cos(math.pi * k * (2 * i + 1) / (2 * length))
    matrix[0] *= math.sqrt(1.0 / length)
    matrix[1:] *= math.sqrt(2.0 / length)
    return matrix.float()


def frequency_bands(window: int) -> tuple[slice, ...]:
    """Four log-spaced DCT bands spanning DC/low, stride, mid-frequency detail and high."""
    cuts = sorted({0, max(1, round(window * 0.10)), max(2, round(window * 0.23)),
                   max(3, round(window * 0.50)), window})
    return tuple(slice(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if a < b)


def build_rope_cache(window: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(1, 1, window, head_dim // 2) cos/sin spanning Nyquist (2 frames) to 2 * window."""
    half = head_dim // 2
    exponents = torch.linspace(0.0, 1.0, half, dtype=torch.float64)
    base = max(float(window), 2.0)
    freqs = math.pi * (base ** (-exponents))
    positions = torch.arange(window, dtype=torch.float64)
    angles = positions[:, None] * freqs[None, :]
    return angles.cos().float()[None, None], angles.sin().float()[None, None]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Applies 1D rotary positional embeddings to (batch, heads, window, head_dim)."""
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], dim=-1).flatten(-2)


class RoPEBlock(nn.Module):
    """Pre-norm Transformer block with 1D RoPE attention and AdaLN-Zero conditioning."""

    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(width, elementwise_affine=False)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

        self.norm2 = nn.LayerNorm(width, elementwise_affine=False)
        self.ff = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, width),
        )
        # Zero-initialised AdaLN keeps residual blocks near the identity at the start of training.
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, condition: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(condition)[:, None, :].chunk(6, dim=-1)

        hidden = self.norm1(x) * (1.0 + scale1) + shift1
        batch, window, width = hidden.shape
        qkv = self.qkv(hidden).view(batch, window, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q = apply_rope(qkv[0], cos, sin)
        k = apply_rope(qkv[1], cos, sin)
        attn = F.scaled_dot_product_attention(
            q, k, qkv[2], dropout_p=self.dropout if self.training else 0.0
        )
        x = x + gate1 * self.proj(attn.transpose(1, 2).reshape(batch, window, width))

        hidden = self.norm2(x) * (1.0 + scale2) + shift2
        return x + gate2 * self.ff(hidden)


class Denoiser(nn.Module):
    """Predicts the clean window from a noised window, its diffusion step and its travel."""

    def __init__(self, n_features: int, window: int, width: int, layers: int, heads: int,
                 dropout: float, conditional: bool):
        super().__init__()
        if width % heads != 0 or (width // heads) % 2 != 0:
            raise ValueError(f"width ({width}) must be divisible by heads ({heads}) with an even head_dim.")
        self.width = width
        self.conditional = conditional
        self.embed = nn.Linear(n_features, width)
        self.step_mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.travel_mlp = (nn.Sequential(nn.Linear(TRAVEL_FEATURES, width), nn.SiLU(),
                                         nn.Linear(width, width)) if conditional else None)
        self.blocks = nn.ModuleList(RoPEBlock(width, heads, dropout) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, n_features))

        cos, sin = build_rope_cache(window, width // heads)
        self.register_buffer('rope_cos', cos, persistent=False)
        self.register_buffer('rope_sin', sin, persistent=False)

    def forward(self, noised: torch.Tensor, steps: torch.Tensor,
                travel: torch.Tensor) -> torch.Tensor:
        condition = self.step_mlp(step_embedding(steps, self.width))
        if self.conditional:
            condition = condition + self.travel_mlp(travel)
        x = self.embed(noised)
        for block in self.blocks:
            x = block(x, condition, self.rope_cos, self.rope_sin)
        return self.out(x)


class DiffusionPrior(MotionPrior):
    """An x0-predicting, DCT-equalised RoPE diffusion prior scored by two-sided band typicality."""

    kind: ClassVar[str] = 'diffusion'
    defaults: ClassVar[dict[str, Any]] = {
        'diffusion_steps': 50,
        'score_steps': (1, 4, 8, 15, 22),
        'scoring_noise': 4,
        'dct_power': 0.5,
        'band_floor': 0.05,
        'calibration': 'global',
        'travel_neighbours': 64,
        'width': 256,
        'layers': 4,
        'heads': 4,
        'dropout': 0.1,
        'lr': 5e-4,
        'weight_decay': 1e-4,
        'grad_clip': 1.0,
        'ema_decay': 0.995,
        'conditional': True,
    }

    def __init__(self, n_features: int, window: int, n_bones: int, **hyper: Any):
        super().__init__(n_features, window, n_bones, **hyper)
        steps = int(self.hyper['diffusion_steps'])
        self.score_steps = tuple(int(s) for s in self.hyper['score_steps'])
        if not self.score_steps or not all(0 <= s < steps for s in self.score_steps):
            raise ValueError(f"score_steps {self.score_steps} must lie in [0, {steps}).")
        if float(self.hyper['dct_power']) < 0.0:
            raise ValueError(f"dct_power must be non-negative, got {self.hyper['dct_power']}.")
        if self.hyper['calibration'] not in ('global', 'travel'):
            raise ValueError(f"calibration must be 'global' or 'travel', got {self.hyper['calibration']!r}.")

        self.bands = frequency_bands(window)
        self.denoiser = Denoiser(n_features, window, self.hyper['width'], self.hyper['layers'],
                                 self.hyper['heads'], self.hyper['dropout'],
                                 self.hyper['conditional'])
        self.register_buffer('alpha_bar', cosine_alpha_bar(steps))
        self.register_buffer('dct', dct_matrix(window), persistent=False)
        self.register_buffer('band_scale', torch.ones(1, window, n_features))

        generator = torch.Generator().manual_seed(SCORING_SEED)
        self.register_buffer('scoring_noise', torch.randn(
            len(self.score_steps), int(self.hyper['scoring_noise']), window, n_features,
            generator=generator))

        n_score = len(self.score_steps)
        n_bands = len(self.bands)
        self.register_buffer('step_error_mean', torch.ones(n_score))
        self.register_buffer('band_log_mean', torch.zeros(n_score, n_bands))
        self.register_buffer('band_log_std', torch.ones(n_score, n_bands))

        cal_rows = CALIBRATION_WINDOWS if self.hyper['calibration'] == 'travel' else 0
        self.register_buffer('calibration_travel', torch.zeros(cal_rows, TRAVEL_FEATURES))
        self.register_buffer('calibration_log_errors', torch.zeros(cal_rows, n_score * n_bands))

    def to_working(self, windows: torch.Tensor) -> torch.Tensor:
        """Applies partial DCT frequency equalisation while staying in the time domain."""
        if float(self.hyper['dct_power']) == 0.0:
            return windows
        spectrum = torch.einsum('kw,bwf->bkf', self.dct, windows) / self.band_scale
        return torch.einsum('wk,bkf->bwf', self.dct.T, spectrum)

    def noised(self, x0: torch.Tensor, steps: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        alpha_bar = self.alpha_bar[steps][:, None, None]
        return alpha_bar.sqrt() * x0 + (1.0 - alpha_bar).sqrt() * noise

    @torch.no_grad()
    def _fit_band_scale(self, sampler: WindowSampler) -> None:
        power = float(self.hyper['dct_power'])
        if power == 0.0:
            self.band_scale.fill_(1.0)
            return

        acc = torch.zeros(self.window, self.n_features, device=self.dct.device, dtype=torch.float64)
        drawn = 0
        while drawn < BAND_SCALE_WINDOWS:
            windows, _ = sampler.sample(min(1024, BAND_SCALE_WINDOWS - drawn))
            spectrum = torch.einsum('kw,bwf->bkf', self.dct, windows)
            acc += spectrum.double().pow(2).sum(dim=0)
            drawn += windows.shape[0]
        rms = (acc / drawn).sqrt().float()

        groups = feature_groups(self.n_bones)
        slices = list(groups) if groups.frame_rates.stop == self.n_features else [slice(None)]
        floor = float(self.hyper['band_floor'])
        scale = torch.ones_like(rms)
        for group in slices:
            group_rms = rms[:, group].pow(2).mean(dim=1, keepdim=True).sqrt()
            shaped = torch.sqrt(group_rms.pow(2) + floor ** 2).pow(power)
            # Keep each feature group's overall variance unchanged after equalisation.
            renorm = group_rms.pow(2).mean().sqrt() / (group_rms / shaped).pow(2).mean().sqrt().clamp_min(1e-6)
            scale[:, group] = (shaped * renorm).clamp_min(1e-6)
        self.band_scale.copy_(scale[None])

    def band_errors(self, windows: torch.Tensor,
                    travel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns ``(step_mse, band_mse)`` of shapes ``(m, n_steps)`` and ``(m, n_steps, n_bands)``
        measuring ``x0`` reconstruction error in working space.
        """
        m = windows.shape[0]
        x0 = self.to_working(windows)
        n_steps = len(self.score_steps)
        n_bands = len(self.bands)
        step_mse = torch.zeros(m, n_steps, device=windows.device)
        band_mse = torch.zeros(m, n_steps, n_bands, device=windows.device)

        for k, step in enumerate(self.score_steps):
            steps = torch.full((m,), step, device=windows.device, dtype=torch.long)
            for noise in self.scoring_noise[k]:
                noise = noise.expand_as(x0)
                diff = self.denoiser(self.noised(x0, steps, noise), steps, travel) - x0
                step_mse[:, k] += diff.square().mean(dim=(1, 2))
                diff_dct = torch.einsum('kw,bwf->bkf', self.dct, diff)
                for b, band in enumerate(self.bands):
                    band_mse[:, k, b] += diff_dct[:, band, :].square().mean(dim=(1, 2))

        count = self.scoring_noise.shape[1]
        return step_mse / count, band_mse / count

    def band_z_scores(self, windows: torch.Tensor, travel: torch.Tensor) -> torch.Tensor:
        """(m, n_steps, n_bands) signed log-error z-scores (< 0 smoother, > 0 rougher than real)."""
        _, band_mse = self.band_errors(windows, travel)
        log_err = torch.log(band_mse.clamp_min(1e-12))

        if self.hyper['calibration'] == 'global':
            return (log_err - self.band_log_mean) / self.band_log_std

        m, n_steps, n_bands = log_err.shape
        flat = log_err.reshape(m, n_steps * n_bands)
        k = min(int(self.hyper['travel_neighbours']), len(self.calibration_travel))
        means = torch.empty_like(flat)
        stds = torch.empty_like(flat)
        for start in range(0, m, 1024):
            end = min(start + 1024, m)
            dists = torch.cdist(travel[start:end].float(), self.calibration_travel)
            indices = torch.topk(dists, k, dim=1, largest=False).indices
            neighbours = self.calibration_log_errors[indices]
            means[start:end] = neighbours.mean(dim=1)
            stds[start:end] = neighbours.std(dim=1, unbiased=False).clamp_min(MIN_LOG_STD)
        return ((flat - means) / stds).view(m, n_steps, n_bands)

    def surprise(self, windows: torch.Tensor, travel: torch.Tensor) -> torch.Tensor:
        return self.band_z_scores(windows, travel).square().mean(dim=(1, 2))

    def fit(self, sampler: WindowSampler, steps: int, batch_size: int) -> dict[str, float]:
        self._fit_band_scale(sampler)

        optimiser = torch.optim.AdamW(self.denoiser.parameters(), lr=self.hyper['lr'],
                                      weight_decay=self.hyper['weight_decay'])
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=max(steps, 1))
        average = copy.deepcopy(self.denoiser).requires_grad_(False)
        decay = float(self.hyper['ema_decay'])
        n_steps = int(self.hyper['diffusion_steps'])
        use_bf16 = self.dct.device.type == 'cuda' and torch.cuda.is_bf16_supported()

        # The final loss is averaged over the closing steps, since one batch is a noisy reading.
        tail = max(1, min(100, steps // 10))
        recent = []

        self.train()
        for step in range(steps):
            windows, travel = sampler.sample(batch_size)
            x0 = self.to_working(windows)
            t = torch.randint(0, n_steps, (batch_size,), device=windows.device)
            noise = torch.randn_like(x0)
            xt = self.noised(x0, t, noise)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                loss = F.mse_loss(self.denoiser(xt, t, travel), x0)

            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.denoiser.parameters(), self.hyper['grad_clip'])
            optimiser.step()
            schedule.step()
            with torch.no_grad():
                # Warmed up, so the first steps' random weights do not linger in the average.
                rate = min(decay, (1 + step) / (10 + step))
                for kept, live in zip(average.parameters(), self.denoiser.parameters()):
                    kept.lerp_(live, 1 - rate)
            if step >= steps - tail:
                recent.append(loss.detach())

        self.denoiser.load_state_dict(average.state_dict())
        self.eval()

        with torch.no_grad():
            step_errors_all, band_logs_all, travels_all = [], [], []
            drawn = 0
            while drawn < CALIBRATION_WINDOWS:
                count = min(batch_size, CALIBRATION_WINDOWS - drawn)
                windows, travel = sampler.sample(count)
                step_mse, band_mse = self.band_errors(windows, travel)
                step_errors_all.append(step_mse)
                band_logs_all.append(torch.log(band_mse.clamp_min(1e-12)))
                travels_all.append(travel.float())
                drawn += count

            step_errors = torch.cat(step_errors_all, dim=0)
            band_logs = torch.cat(band_logs_all, dim=0)
            self.step_error_mean.copy_(step_errors.mean(dim=0))
            self.band_log_mean.copy_(band_logs.mean(dim=0))
            self.band_log_std.copy_(band_logs.std(dim=0, unbiased=False).clamp_min(MIN_LOG_STD))
            if self.hyper['calibration'] == 'travel':
                self.calibration_travel.copy_(torch.cat(travels_all, dim=0))
                self.calibration_log_errors.copy_(band_logs.reshape(CALIBRATION_WINDOWS, -1))

        summary = {'loss': float(torch.stack(recent).mean()) if recent else float('nan')}
        for step, mean in zip(self.score_steps, self.step_error_mean.tolist()):
            summary[f'errorMean_t{step}'] = mean
        return summary
