"""
A discriminator as a motion prior: a critic trained to tell database windows from corruptions of
them that imitate the failures synthesis produces.

``surprise`` is the negative of the critic's logit, so higher means more like a corruption than
like the database moving that way. The critic makes its negatives itself from real windows
(``CORRUPTIONS``) and never sees a synthesis method's output, so the judge does not depend on the
sweep it judges. Its known limitation: it recognises the failures it was shown, and a failure
unlike every corruption can pass as real.

Every corruption changes positions, velocities and frame rates together, as a recording of that
failure would, and a negative's travel is re-measured from its own frame rates. A mismatch no
recording can show would hand the critic a shortcut that never fires on synthesized motion.
"""

from __future__ import annotations

import math
from typing import Any, Callable, ClassVar, NamedTuple

import numpy as np
import torch
from torch import nn

from benchmark.motion_features import FRAME_MOTION, FeatureGroups, feature_groups
from motion_prior.base import MotionPrior
from motion_prior.data import PriorDataset, WindowSampler

TRAVEL_FEATURES = 3

# Windows drawn to measure accuracy after training.
EVALUATION_WINDOWS = 2048

# A position column whose normalised std is below this does not move in the database.
VARYING_STD = 1e-3


class FeatureUnits(NamedTuple):
    """
    The raw-unit facts a corruption needs, expressed in normalised units.

    A joint's velocity is its step within the character frame divided by the frame time, plus the
    motion the frame itself carries it through; ``step_scale`` converts the first, and the second
    (``frame_velocity``) moves with the frame rates.
    """
    groups: FeatureGroups
    step_scale: float            # normalised velocity of a one-unit normalised position step
    rest: torch.Tensor           # (features,) the normalised value of a raw zero
    travel_gain: torch.Tensor    # (3,) travel = gain * mean normalised frame rates + offset
    travel_offset: torch.Tensor  # (3,)
    jitter_mask: torch.Tensor    # (3 * n_bones,) 1 on position columns the database varies

    @classmethod
    def from_dataset(cls, dataset: PriorDataset, device: str) -> 'FeatureUnits':
        """Exact units, from the dataset's normaliser and frame time."""
        groups = feature_groups(dataset.n_bones)
        mean, std = dataset.normalise.mean, dataset.normalise.std
        rates = groups.frame_rates
        step_scale = (std[groups.positions.start]
                      / (std[groups.velocities.start] * dataset.frame_time))
        varying = np.concatenate(dataset.train_sequences)[:, groups.positions].std(axis=0)

        def tensor(values: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(np.asarray(values, dtype=np.float32), device=device)

        return cls(groups, float(step_scale), tensor(-mean / std),
                   tensor(std[rates] / dataset.travel.std),
                   tensor((mean[rates] - dataset.travel.mean) / dataset.travel.std),
                   tensor(varying > VARYING_STD))

    def travel_of(self, windows: torch.Tensor) -> torch.Tensor:
        """(m, 3) standardised travel, measured from the windows' own frame rates."""
        return windows[:, :, FRAME_MOTION].mean(dim=1) * self.travel_gain + self.travel_offset

    def frame_velocity(self, windows: torch.Tensor) -> torch.Tensor:
        """
        (m, window, 3 * n_bones) the part of each joint velocity the frame's motion causes.

        The step out of the last frame is not in the window, so its frame part repeats the one
        before; the frame's motion changes far more slowly than a stride does.
        """
        positions = windows[:, :, self.groups.positions]
        frame = (windows[:, :-1, self.groups.velocities]
                 - self.step_scale * (positions[:, 1:] - positions[:, :-1]))
        return torch.cat([frame, frame[:, -1:]], dim=1)


def _uniform(bounds: tuple[float, float], count: int, generator: torch.Generator | None,
             like: torch.Tensor) -> torch.Tensor:
    low, high = bounds
    draw = torch.rand(count, generator=generator)
    return (low + (high - low) * draw).to(like.device, like.dtype)


def _resample(values: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
    """(m, n, c) rows of (m, w, c) ``values`` linearly interpolated at fractional (m, n) times."""
    w, c = values.shape[1], values.shape[2]
    times = times.clamp(0, w - 1)
    lower = times.floor().clamp(max=w - 2)
    weight = (times - lower)[..., None]
    lower = lower.long()[..., None].expand(-1, -1, c)
    return (values.gather(1, lower) * (1 - weight) + values.gather(1, lower + 1) * weight)


def splice(windows: torch.Tensor, partners: torch.Tensor, units: FeatureUnits,
           hyper: dict[str, Any], generator: torch.Generator | None) -> torch.Tensor:
    """A pop: the start of each window, then its partner from a random frame on."""
    m, w, _ = windows.shape
    groups, rows = units.groups, torch.arange(m, device=windows.device)
    cut = torch.randint(1, w, (m,), generator=generator).to(windows.device)
    from_partner = torch.arange(w, device=windows.device)[None, :] >= cut[:, None]
    out = torch.where(from_partner[..., None], partners, windows)

    # The step across the pop moves the body, not the frame, which synthesis keeps continuous.
    before = cut - 1
    jump = partners[rows, cut, groups.positions] - windows[rows, before, groups.positions]
    out[rows, before, groups.velocities] = (units.frame_velocity(windows)[rows, before]
                                            + units.step_scale * jump)
    return out


def freeze(windows: torch.Tensor, partners: torch.Tensor, units: FeatureUnits,
           hyper: dict[str, Any], generator: torch.Generator | None) -> torch.Tensor:
    """A stall: one frame held, standing still, for the rest of the window."""
    m, w, _ = windows.shape
    groups, rows = units.groups, torch.arange(m, device=windows.device)
    tail = (_uniform(hyper['freeze_tail'], m, generator, windows) * (w - 1)).round()
    hold = (w - 1 - tail.clamp(1, w - 1)).long()
    frames = torch.arange(w, device=windows.device)[None, :]
    held = (frames > hold[:, None])[..., None]
    still = (frames >= hold[:, None])[..., None]

    out = windows.clone()
    held_pose = windows[rows, hold, groups.positions][:, None, :]
    out[:, :, groups.positions] = torch.where(held, held_pose, windows[:, :, groups.positions])
    for group in (groups.velocities, groups.frame_rates):
        out[:, :, group] = torch.where(still, units.rest[group], windows[:, :, group])
    return out


def time_warp(windows: torch.Tensor, partners: torch.Tensor, units: FeatureUnits,
              hyper: dict[str, Any], generator: torch.Generator | None) -> torch.Tensor:
    """
    Slow motion: each window replayed at a rate below one. A speed-up would need more frames than
    a window holds.
    """
    m, w, _ = windows.shape
    groups = units.groups
    low, high = hyper['warp_rate']
    high = min(high, (w - 1) / w)
    rate = torch.exp(_uniform((math.log(low), math.log(high)), m, generator, windows))[:, None]
    start = _uniform((0.0, 1.0), m, generator, windows)[:, None] * (w - 1 - rate * w)
    position_times = start + rate * torch.arange(w + 1, device=windows.device)
    # A velocity or rate row covers the step to the next frame, so it is read mid-step.
    step_times = position_times[:, :w] + 0.5 * (rate - 1.0)

    def slowed(values: torch.Tensor, rest: torch.Tensor) -> torch.Tensor:
        return rest + rate[..., None] * (_resample(values, step_times) - rest)

    positions = _resample(windows[:, :, groups.positions], position_times)
    frame = slowed(units.frame_velocity(windows), units.rest[groups.velocities])
    velocities = units.step_scale * (positions[:, 1:] - positions[:, :-1]) + frame
    rates = slowed(windows[:, :, groups.frame_rates], units.rest[groups.frame_rates])
    return torch.cat([positions[:, :w], velocities, rates], dim=2)


def smooth(windows: torch.Tensor, partners: torch.Tensor, units: FeatureUnits,
           hyper: dict[str, Any], generator: torch.Generator | None) -> torch.Tensor:
    """Over-smoothing: a Gaussian low-pass along time, the same kernel on every column."""
    m, w, _ = windows.shape
    groups = units.groups
    sigma = _uniform(hyper['smooth_sigma'], m, generator, windows)[:, None, None]
    frames = torch.arange(w, device=windows.device, dtype=windows.dtype)
    kernel = torch.exp(-0.5 * ((frames[:, None] - frames[None, :])[None] / sigma) ** 2)
    kernel = kernel / kernel.sum(dim=2, keepdim=True)

    out = kernel @ windows
    # The kernel is cut short at the window's ends, which breaks the velocity's agreement with
    # the smoothed positions there unless the body part is re-derived from them.
    frame = kernel @ units.frame_velocity(windows)
    positions = out[:, :, groups.positions]
    out[:, :-1, groups.velocities] = (frame[:, :-1]
                                      + units.step_scale * (positions[:, 1:] - positions[:, :-1]))
    return out


def jitter(windows: torch.Tensor, partners: torch.Tensor, units: FeatureUnits,
           hyper: dict[str, Any], generator: torch.Generator | None) -> torch.Tensor:
    """High-frequency noise on joint positions, with the velocity it implies."""
    m, w, _ = windows.shape
    groups = units.groups
    white = torch.randn(m, w + 3, groups.positions.stop, generator=generator).to(windows)
    # A [1 2 1] / 4 filter takes out single-frame spikes; dividing by sqrt(6) / 4 restores unit std.
    noise = (white[:, :-2] + 2 * white[:, 1:-1] + white[:, 2:]) / math.sqrt(6.0)
    scale = _uniform(hyper['jitter_std'], m, generator, windows)[:, None, None]
    offset = noise * scale * units.jitter_mask

    out = windows.clone()
    out[:, :, groups.positions] += offset[:, :w]
    out[:, :, groups.velocities] += units.step_scale * (offset[:, 1:] - offset[:, :-1])
    return out


def travel_mismatch(windows: torch.Tensor, partners: torch.Tensor, units: FeatureUnits,
                    hyper: dict[str, Any], generator: torch.Generator | None) -> torch.Tensor:
    """Foot skate: each window's body motion, carried by its partner's frame motion."""
    groups = units.groups
    out = windows.clone()
    out[:, :, groups.velocities] += units.frame_velocity(partners) - units.frame_velocity(windows)
    out[:, :, groups.frame_rates] = partners[:, :, groups.frame_rates]
    return out


Corruption = Callable[[torch.Tensor, torch.Tensor, FeatureUnits, dict[str, Any],
                       torch.Generator | None], torch.Tensor]

# Every failure the critic is shown, by name; nothing outside this list is a negative.
CORRUPTIONS: dict[str, Corruption] = {
    'splice': splice,
    'freeze': freeze,
    'time_warp': time_warp,
    'smooth': smooth,
    'jitter': jitter,
    'travel_mismatch': travel_mismatch,
}


def corrupt(windows: torch.Tensor, units: FeatureUnits, hyper: dict[str, Any],
            generator: torch.Generator | None = None
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Negatives made from real windows, one corruption each drawn uniformly from ``CORRUPTIONS``.

    :return: (m, window, features) negatives, their (m, 3) travel, and (m,) the index into
        ``CORRUPTIONS`` each was made with.
    """
    m = windows.shape[0]
    index = torch.randint(len(CORRUPTIONS), (m,), generator=generator).to(windows.device)
    shift = int(torch.randint(1, max(m, 2), (1,), generator=generator))
    partners = windows.roll(shift, dims=0)
    negatives = windows.clone()
    for kind, corruption in enumerate(CORRUPTIONS.values()):
        chosen = (index == kind).nonzero().squeeze(1)
        if len(chosen):
            negatives[chosen] = corruption(windows[chosen], partners[chosen], units, hyper,
                                           generator)
    return negatives, units.travel_of(negatives), index


class AdversarialPrior(MotionPrior):
    """A temporal convolutional critic over normalised windows, conditioned on travel when
    ``conditional``."""

    kind: ClassVar[str] = 'adversarial'
    defaults: ClassVar[dict[str, Any]] = {
        'hidden': 256,
        'lr': 3e-4,
        'weight_decay': 1e-4,
        'gradient_penalty': 5.0,
        'conditional': True,
        'freeze_tail': (0.1, 0.9),
        'warp_rate': (0.4, 0.9),
        'smooth_sigma': (0.75, 4.0),
        'jitter_std': (0.02, 0.2),
    }

    def __init__(self, n_features: int, window: int, n_bones: int, **hyper: Any):
        super().__init__(n_features, window, n_bones, **hyper)
        if feature_groups(n_bones).frame_rates.stop != n_features:
            raise ValueError(f"{n_features} features do not match the layout of {n_bones} bones.")
        hidden = self.hyper['hidden']
        self.conditional = self.hyper['conditional']
        channels = n_features + (TRAVEL_FEATURES if self.conditional else 0)

        self.features = nn.Sequential(
            nn.Conv1d(channels, hidden, 3, padding=1), nn.ELU(),
            nn.Conv1d(hidden, hidden, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv1d(hidden, hidden, 3, stride=2, padding=1), nn.ELU(),
            nn.Flatten())
        # Flattened rather than pooled, so a one-frame pop is not averaged away.
        with torch.no_grad():
            flat = self.features(torch.zeros(1, channels, window)).shape[1]
        self.head = nn.Sequential(nn.Linear(flat, hidden), nn.ELU(), nn.Linear(hidden, 1))

    def logit(self, windows: torch.Tensor, travel: torch.Tensor) -> torch.Tensor:
        """(m,) the critic's output: near +1 for database motion, near -1 for a corruption."""
        x = windows
        if self.conditional:
            x = torch.cat([x, travel[:, None, :].expand(-1, self.window, -1)], dim=2)
        return self.head(self.features(x.transpose(1, 2))).squeeze(1)

    def fit(self, sampler: WindowSampler, steps: int, batch_size: int) -> dict[str, float]:
        self.train()
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hyper['lr'],
                                      weight_decay=self.hyper['weight_decay'])
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(steps, 1))
        units = FeatureUnits.from_dataset(sampler.dataset, sampler.device)
        half = max(batch_size // 2, 1)

        # Reported losses average the last stretch of training rather than one noisy batch.
        tail = max(steps // 20, 1)
        reported_loss, reported_penalty = 0.0, 0.0
        for step in range(steps):
            windows, travel = sampler.sample(2 * half)
            real = windows[:half].detach().requires_grad_(True)
            with torch.no_grad():
                fake, fake_travel, _ = corrupt(windows[half:], units, self.hyper)

            # Least-squares targets, as in AMP: a negative already at -1 stops pushing, so the
            # logit stays a graded score instead of running off on the easy corruptions.
            real_logit = self.logit(real, travel[:half])
            fake_logit = self.logit(fake, fake_travel)
            adversarial = ((real_logit - 1) ** 2).mean() + ((fake_logit + 1) ** 2).mean()
            gradient, = torch.autograd.grad(real_logit.sum(), real, create_graph=True)
            penalty = (gradient ** 2).sum(dim=(1, 2)).mean()
            loss = adversarial + 0.5 * self.hyper['gradient_penalty'] * penalty

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()

            if step >= steps - tail:
                reported_loss += adversarial.item() / tail
                reported_penalty += penalty.item() / tail

        self.eval()
        with torch.no_grad():
            windows, travel = sampler.sample(EVALUATION_WINDOWS)
            negatives, negative_travel, index = corrupt(windows, units, self.hyper)
            real_logit = self.logit(windows, travel)
            fake_logit = self.logit(negatives, negative_travel)

        summary = {'loss': reported_loss, 'gradientPenalty': reported_penalty,
                   'stepScale': units.step_scale,
                   'acc_real': float((real_logit > 0).float().mean())}
        for kind, name in enumerate(CORRUPTIONS):
            caught = fake_logit[index == kind] < 0
            summary[f'acc_{name}'] = float(caught.float().mean()) if len(caught) else float('nan')
        return summary

    def surprise(self, windows: torch.Tensor, travel: torch.Tensor) -> torch.Tensor:
        return -self.logit(windows, travel)
