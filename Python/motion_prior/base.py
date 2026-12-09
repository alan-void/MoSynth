"""
The interface every motion prior implements, and the registry the trainer and evaluator use to
find a kind by name.

A prior owns its training loop because the kinds train nothing alike: a VAE maximises a bound, a
flow an exact likelihood, a diffusion model a denoising loss, and a discriminator plays against
negatives it makes itself.
What they share is the data they draw (``WindowSampler``) and the question they answer
(``surprise``).
"""

from __future__ import annotations

import ast
import importlib
from typing import Any, ClassVar

import numpy as np
import torch
from torch import nn

from motion_prior.data import WindowSampler

# Kind name -> module that defines it; a module is imported only when its kind is asked for.
KINDS = {
    'vae': 'motion_prior.vae',
    'flow': 'motion_prior.flow',
    'adversarial': 'motion_prior.adversarial',
    'diffusion': 'motion_prior.diffusion',
}


class MotionPrior(nn.Module):
    """
    A learned prior over normalised motion windows conditioned on standardised travel.

    Subclasses set ``kind`` and ``defaults``, build their networks in ``__init__`` from
    ``self.hyper``, and implement ``fit`` and ``surprise``. Every key in ``defaults`` must be a
    plain Python value, because the trainer overrides them from the command line and the
    checkpoint stores them.
    """

    kind: ClassVar[str]
    defaults: ClassVar[dict[str, Any]]

    def __init__(self, n_features: int, window: int, n_bones: int, **hyper: Any):
        super().__init__()
        unknown = set(hyper) - set(self.defaults)
        if unknown:
            raise ValueError(f"{self.kind} prior has no hyperparameter(s) {sorted(unknown)}; "
                             f"known: {sorted(self.defaults)}")
        self.n_features = n_features
        self.window = window
        self.n_bones = n_bones
        self.hyper = {**self.defaults, **hyper}

    def fit(self, sampler: WindowSampler, steps: int, batch_size: int) -> dict[str, float]:
        """Trains on ``sampler``'s windows; returns final losses and diagnostics, by name."""
        raise NotImplementedError

    def surprise(self, windows: torch.Tensor, travel: torch.Tensor) -> torch.Tensor:
        """
        (m,) how unlike the database each window is for its travel; higher is less like it.

        Called in eval mode under ``torch.no_grad``, in batches the caller chooses, so it must
        not depend on batch composition (no batch statistics, no cross-window terms).
        """
        raise NotImplementedError


def prior_class(kind: str) -> type[MotionPrior]:
    if kind not in KINDS:
        raise ValueError(f"Unknown prior kind '{kind}'; known: {sorted(KINDS)}")
    module = importlib.import_module(KINDS[kind])
    return next(value for value in vars(module).values()
                if isinstance(value, type) and issubclass(value, MotionPrior)
                and getattr(value, 'kind', None) == kind)


def parse_overrides(pairs: list[str], defaults: dict[str, Any]) -> dict[str, Any]:
    """``key=value`` strings typed like the default they override."""
    overrides = {}
    for pair in pairs:
        key, _, text = pair.partition('=')
        if key not in defaults:
            raise ValueError(f"No hyperparameter '{key}'; known: {sorted(defaults)}")
        value = ast.literal_eval(text) if not isinstance(defaults[key], str) else text
        overrides[key] = type(defaults[key])(value)
    return overrides


@torch.no_grad()
def batched_surprise(prior: MotionPrior, windows: np.ndarray, travel: np.ndarray, device: str,
                     batch_size: int = 1024) -> np.ndarray:
    """(m,) surprise of prepared windows and travel, scored in batches."""
    prior.eval()
    out = []
    for start in range(0, len(windows), batch_size):
        batch = torch.from_numpy(windows[start:start + batch_size]).to(device)
        condition = torch.from_numpy(travel[start:start + batch_size]).to(device)
        out.append(prior.surprise(batch, condition).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
