"""
``.prior.pt`` checkpoints: the prior's weights, everything needed to prepare a window the way it
was trained on, and its calibration.

The calibration is the prior's surprise on every held-out database window, sorted. It travels with
the weights because a surprise is only readable against it, and recomputing it would need the same
database split.
"""

from __future__ import annotations

import os
from typing import Any, NamedTuple

import numpy as np
import torch

from benchmark.motion_features import Normaliser
from motion_prior.base import MotionPrior, prior_class
from motion_prior.data import Travel

EXTENSION = '.prior.pt'

# The held-out percentile above which a window counts as an outlier.
OUTLIER_PERCENTILE = 95.0


def checkpoint_name(name: str, kind: str, seed: int) -> str:
    return f"{name}.s{seed}.{kind}{EXTENSION}"


class Calibration(NamedTuple):
    """A prior's surprise on held-out database windows, read as a reference distribution."""
    heldout: np.ndarray

    def percentile(self, surprise: np.ndarray) -> np.ndarray:
        """Share of held-out windows less surprising than each score, in percent."""
        return 100.0 * np.searchsorted(self.heldout, surprise, side='left') / len(self.heldout)

    @property
    def outlier_threshold(self) -> float:
        return float(np.percentile(self.heldout, OUTLIER_PERCENTILE))


class LoadedPrior(NamedTuple):
    prior: MotionPrior
    normalise: Normaliser
    travel: Travel
    calibration: Calibration
    database: str
    window: int
    seed: int
    summary: dict[str, Any]
    bone_names: list[str] | None = None


def save(path: str, prior: MotionPrior, normalise: Normaliser, travel: Travel,
         heldout_surprise: np.ndarray, database: str, seed: int, summary: dict[str, Any],
         bone_names: list[str] | None = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({
        'kind': prior.kind,
        'hyper': prior.hyper,
        'n_features': prior.n_features,
        'window': prior.window,
        'n_bones': prior.n_bones,
        'bone_names': list(bone_names) if bone_names is not None else None,
        'state_dict': prior.state_dict(),
        'mean': normalise.mean, 'std': normalise.std,
        'travel_mean': travel.mean, 'travel_std': travel.std,
        'heldout_surprise': np.sort(heldout_surprise),
        'database': database,
        'seed': seed,
        'summary': summary,
    }, path)


def load(path: str, device: str) -> LoadedPrior:
    stored = torch.load(path, map_location=device, weights_only=False)
    prior = prior_class(stored['kind'])(stored['n_features'], stored['window'], stored['n_bones'],
                                        **stored['hyper'])
    prior.load_state_dict(stored['state_dict'])
    prior.to(device).eval()
    return LoadedPrior(prior=prior,
                       normalise=Normaliser.from_arrays(stored['mean'], stored['std']),
                       travel=Travel(stored['travel_mean'], stored['travel_std']),
                       calibration=Calibration(stored['heldout_surprise']),
                       database=stored['database'],
                       window=stored['window'],
                       seed=stored['seed'],
                       summary=stored['summary'],
                       bone_names=stored.get('bone_names'))
