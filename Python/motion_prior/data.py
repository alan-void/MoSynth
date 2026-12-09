"""
Database windows for training and calibrating a motion prior.

The database is cut into fixed-length chunks, and a seeded share of the chunks is held out. A prior
never trains on a held-out chunk, so its scores there are what real motion it has not memorised
scores -- the reference every generated window is read against. Chunks, not windows, are held out
because neighbouring windows overlap almost entirely.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

from benchmark.motion_features import (FRAME_MOTION, Normaliser, body_bone_indices,
                                       database_sequences, travel_descriptors, windows)
from core.pose_set import PoseSet

HOLDOUT_CHUNK_SECONDS = 10.0


class Travel(NamedTuple):
    """Standardises raw travel descriptors into the conditioning a prior is given."""
    mean: np.ndarray
    std: np.ndarray

    def __call__(self, descriptors: np.ndarray) -> np.ndarray:
        return ((descriptors - self.mean) / self.std).astype(np.float32)


class PriorDataset:
    """
    Normalised database sequences split into training and held-out chunks.

    :param raw_sequences: un-normalised ``motion_features`` rows, one array per clip.
    :param n_bones: bones in the skeleton the features were measured on.
    :param holdout: share of chunks held out, drawn with ``seed``.
    """

    def __init__(self, raw_sequences: list[np.ndarray], n_bones: int, frame_time: float,
                 window: int, holdout: float, seed: int,
                 chunk_seconds: float = HOLDOUT_CHUNK_SECONDS,
                 bone_names: list[str] | None = None):
        self.n_bones = n_bones
        self.bone_names = list(bone_names) if bone_names is not None else None
        self.frame_time = frame_time
        self.window = window

        chunk = max(int(round(chunk_seconds / frame_time)), window)
        rng = np.random.default_rng(seed)
        train, heldout = [], []
        for sequence in raw_sequences:
            for start in range(0, sequence.shape[0], chunk):
                piece = sequence[start:start + chunk]
                if piece.shape[0] >= window:
                    (heldout if rng.random() < holdout else train).append(piece)
        if not train:
            raise ValueError('Every chunk was held out, or no clip is as long as one window.')

        self.normalise = Normaliser(np.concatenate(train), n_bones)
        raw_train_windows = np.concatenate([windows(piece, window, 1) for piece in train])
        descriptors = travel_descriptors(raw_train_windows)
        self.travel = Travel(descriptors.mean(axis=0), descriptors.std(axis=0) + 1e-6)

        self.train_sequences = [self.normalise(piece) for piece in train]
        self.heldout_sequences = heldout

    @classmethod
    def from_pose_set(cls, pose_set: PoseSet, window: int, holdout: float,
                      seed: int, include_fingers: bool = False) -> 'PriorDataset':
        joints = list(pose_set.skeleton)
        indices = list(range(len(joints))) if include_fingers else body_bone_indices(pose_set.skeleton)
        names = [joints[i].name for i in indices]
        return cls(database_sequences(pose_set, bone_indices=indices), len(indices),
                   float(pose_set.frameTime), window, holdout, seed, bone_names=names)

    @property
    def n_features(self) -> int:
        return self.train_sequences[0].shape[1]

    def prepare(self, raw_windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Normalised windows and standardised travel of (m, window, features) raw windows."""
        return self.normalise(raw_windows), self.travel(travel_descriptors(raw_windows))

    def heldout_windows(self, stride: int) -> tuple[np.ndarray, np.ndarray]:
        """Prepared windows of every held-out chunk; empty when nothing was held out."""
        cut = [windows(piece, self.window, stride) for piece in self.heldout_sequences]
        raw = (np.concatenate(cut) if cut
               else np.zeros((0, self.window, self.n_features), dtype=np.float32))
        return self.prepare(raw)

    def sampler(self, device: str, seed: int) -> 'WindowSampler':
        return WindowSampler(self, device, seed)


class WindowSampler:
    """Draws training windows uniformly over every start in every training chunk, on ``device``."""

    def __init__(self, dataset: PriorDataset, device: str, seed: int):
        self.dataset = dataset
        self.device = device
        self.window = dataset.window
        self.n_bones = dataset.n_bones
        self.n_features = dataset.n_features
        self._rng = np.random.default_rng(seed)

        data = np.concatenate(dataset.train_sequences)
        starts, offset = [], 0
        for sequence in dataset.train_sequences:
            starts.append(offset + np.arange(sequence.shape[0] - self.window + 1))
            offset += sequence.shape[0]
        self._starts = np.concatenate(starts)
        self._data = torch.from_numpy(data).to(device)
        self._steps = torch.arange(self.window, device=device)

        # Travel is measured on raw rates, so the frame-motion columns are un-normalised once here.
        motion = data[:, FRAME_MOTION] * dataset.normalise.std[FRAME_MOTION] + dataset.normalise.mean[FRAME_MOTION]
        self._motion = torch.from_numpy(motion.astype(np.float32)).to(device)
        self._travel_mean = torch.from_numpy(dataset.travel.mean.astype(np.float32)).to(device)
        self._travel_std = torch.from_numpy(dataset.travel.std.astype(np.float32)).to(device)

    @property
    def size(self) -> int:
        """Distinct training windows the sampler can draw."""
        return len(self._starts)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(batch, window, features) normalised windows and their (batch, 3) standardised travel."""
        starts = torch.from_numpy(self._rng.choice(self._starts, batch_size)).to(self.device)
        frames = starts[:, None] + self._steps[None, :]
        travel = (self._motion[frames].mean(dim=1) - self._travel_mean) / self._travel_std
        return self._data[frames], travel
