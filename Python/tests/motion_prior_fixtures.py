"""Synthetic motion feature sequences for the motion prior suites; no database needed."""

import numpy as np

from benchmark.motion_features import feature_groups
from motion_prior.data import PriorDataset

N_BONES = 4
FRAME_TIME = 1.0 / 30.0
WINDOW = 16


def gait_sequence(speed: float, frames: int, rng: np.random.Generator) -> np.ndarray:
    """
    Raw feature rows of a toy gait: every bone swings at a stride frequency that rises with speed,
    so how the body moves depends on how it travels -- the dependence a conditional prior learns.
    """
    t = np.arange(frames + 1) * FRAME_TIME
    phase = 2 * np.pi * (1.0 + 0.8 * speed) * t + rng.uniform(0, 2 * np.pi)
    positions = np.zeros((frames + 1, N_BONES, 3))
    for bone in range(N_BONES):
        amplitude = 0.05 + 0.1 * speed * (bone + 1) / N_BONES
        positions[:, bone, 0] = 0.1 * bone + amplitude * np.sin(phase + bone)
        positions[:, bone, 1] = 0.9 - 0.2 * bone + 0.3 * amplitude * np.cos(2 * (phase + bone))
        positions[:, bone, 2] = amplitude * np.cos(phase + bone)
    velocities = np.diff(positions, axis=0) / FRAME_TIME
    groups = feature_groups(N_BONES)
    rows = np.zeros((frames, groups.frame_rates.stop), dtype=np.float32)
    rows[:, groups.positions] = positions[:-1].reshape(frames, -1)
    rows[:, groups.velocities] = velocities.reshape(frames, -1)
    rows[:, groups.frame_rates] = [0.0, speed, 0.0]
    return rows


def gait_sequences(count: int = 24, frames: int = 600, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [gait_sequence(rng.uniform(0.0, 2.0), frames, rng) for _ in range(count)]


def gait_dataset(seed: int = 0, holdout: float = 0.2) -> PriorDataset:
    return PriorDataset(gait_sequences(seed=seed), N_BONES, FRAME_TIME, WINDOW, holdout, seed)


def implausible_windows(dataset: PriorDataset, count: int,
                        seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Prepared windows of white noise at the database's scale, travelling like real ones."""
    rng = np.random.default_rng(seed)
    real, travel = dataset.heldout_windows(stride=1)
    pick = rng.integers(0, len(real), count)
    noise = rng.standard_normal((count, dataset.window, dataset.n_features)).astype(np.float32)
    return noise, travel[pick]
