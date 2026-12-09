"""
Fits one motion prior to a pose database and writes a ``.prior.pt`` checkpoint.

Usage, from the ``Python/`` folder::

    python -m motion_prior.trainer ../Assets/StreamingAssets/MMDatabases/MM_YBot_Holden \\
        --kind flow --seed 42 --steps 20000 --set coupling_layers=12

The checkpoint is written to ``--out`` as ``<database>.s<seed>.<kind>.prior.pt``. Training prints
its wall-clock time and stores it in the checkpoint's summary, since every training run's cost is
reported.
"""

from __future__ import annotations

import argparse
import os
import platform
import time

import numpy as np
import torch

from formats.pose_set_importer import deserialize_pose_set
from motion_prior import io as prior_io
from motion_prior.base import KINDS, batched_surprise, parse_overrides, prior_class
from motion_prior.data import PriorDataset
from training.seeding import seed_everything

DEFAULT_OUT = os.path.join('..', 'Benchmarks', 'Priors')

# Held-out windows are cut at this stride; neighbours one frame apart add almost nothing.
CALIBRATION_STRIDE = 5


def train(dataset: PriorDataset, kind: str, hyper: dict, steps: int, batch_size: int,
          seed: int, device: str):
    """Fits a prior of ``kind`` to ``dataset``; returns it, its held-out surprise and a summary."""
    seed_everything(seed)
    prior = prior_class(kind)(dataset.n_features, dataset.window, dataset.n_bones, **hyper).to(device)
    sampler = dataset.sampler(device, seed)

    started = time.perf_counter()
    summary = dict(prior.fit(sampler, steps, batch_size))
    summary['seconds'] = time.perf_counter() - started

    heldout_windows, heldout_travel = dataset.heldout_windows(CALIBRATION_STRIDE)
    if len(heldout_windows) == 0:
        raise ValueError('Nothing was held out, so the prior cannot be calibrated; raise --holdout.')
    heldout = batched_surprise(prior, heldout_windows, heldout_travel, device)

    # The same number of training windows, to show how much better the prior knows what it saw.
    train_windows, train_travel = sampler.sample(min(len(heldout_windows), sampler.size))
    seen = batched_surprise(prior, train_windows.cpu().numpy(), train_travel.cpu().numpy(), device)

    summary.update({'heldoutWindows': len(heldout), 'trainingWindows': sampler.size,
                    'heldoutMedianSurprise': float(np.median(heldout)),
                    'trainingMedianSurprise': float(np.median(seen))})
    return prior, heldout, summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().split('\n')[0])
    parser.add_argument('database', help='folder holding the .posedb')
    parser.add_argument('--name', help='database name; defaults to the folder name')
    parser.add_argument('--kind', required=True, choices=sorted(KINDS))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=20000)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--window', type=int, default=30, help='window length in frames')
    parser.add_argument('--holdout', type=float, default=0.15,
                        help='share of ten-second database chunks held out for calibration')
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                        help='override one of the kind\'s hyperparameters')
    parser.add_argument('--include-fingers', action='store_true',
                        help='keep finger/hand-tip bones instead of excluding them')
    parser.add_argument('--out', default=DEFAULT_OUT, help='folder the checkpoint is written to')
    args = parser.parse_args(argv)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    name = args.name or os.path.basename(os.path.normpath(args.database))
    hyper = parse_overrides(args.set, prior_class(args.kind).defaults)

    pose_set = deserialize_pose_set(args.database, name)
    total_bones = len(list(pose_set.skeleton))
    dataset = PriorDataset.from_pose_set(pose_set, args.window, args.holdout, args.seed,
                                         include_fingers=args.include_fingers)
    print(f"Training a {args.kind} prior on {name} ({dataset.n_bones}/{total_bones} bones, "
          f"{len(dataset.train_sequences)} training chunks, "
          f"{len(dataset.heldout_sequences)} held out) on {device}")

    prior, heldout, summary = train(dataset, args.kind, hyper, args.steps, args.batch_size,
                                    args.seed, device)
    summary.update({'steps': args.steps, 'batchSize': args.batch_size, 'device': device,
                    'nBones': dataset.n_bones,
                    'machine': platform.node(),
                    'gpu': torch.cuda.get_device_name() if device == 'cuda' else ''})

    path = os.path.join(args.out, prior_io.checkpoint_name(name, args.kind, args.seed))
    prior_io.save(path, prior, dataset.normalise, dataset.travel, heldout, name, args.seed,
                  summary, bone_names=dataset.bone_names)

    for key, value in summary.items():
        print(f"  {key}: {value:.4g}" if isinstance(value, float) else f"  {key}: {value}")
    print(f"Wrote {path}")


if __name__ == '__main__':
    main()
