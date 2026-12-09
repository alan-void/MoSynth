"""
Scores a benchmark sweep's recordings with one or more trained motion priors.

Every recording is cut into windows after its settle period, and each window is scored for how
unlike the database it is given the travel it made. A score is read against the prior's held-out
database windows, so priors of different kinds report comparable numbers:

* **medianPercentile** -- where a method's typical window falls among held-out database windows;
  real motion the prior never saw sits near 50.
* **outlierRate** -- share of windows more surprising than 95% of held-out ones; held-out data
  itself is at 5%.
* **meanSurprise** -- the raw score, in the prior's own units, for comparing runs of one prior.

Usage, from the ``Python/`` folder::

    python -m motion_prior.evaluate ../Benchmarks/<sweep> \\
        --database ../Assets/StreamingAssets/MMDatabases/MM_YBot_Holden \\
        --checkpoint ../Benchmarks/Priors/MM_YBot_Holden.s42.flow.prior.pt

Writes, per checkpoint, ``prior_<kind>_s<seed>.csv`` (per method), ``..._runs.csv`` (per run) and
``..._windows.npz`` (every window's start time, surprise and percentile, keyed by recording) into
the sweep folder, or ``--out``. The sweep must have been recorded with ``recordFullPose`` on.
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np
import torch

from benchmark.fmd import load_runs
from benchmark.motion_features import (bone_indices_by_names, read_recording, recording_features,
                                       travel_descriptors, windows)
from formats.pose_set_importer import deserialize_pose_set
from motion_prior import io as prior_io
from motion_prior.base import batched_surprise


def score_sweep(sweep: str, pose_set, loaded: prior_io.LoadedPrior, stride: int,
                device: str) -> list[dict]:
    """One entry per scored run: its results row, window start times, surprises and percentiles."""
    rows, settle_time = load_runs(sweep)
    recordings = os.path.join(sweep, 'recordings')
    bone_indices = (bone_indices_by_names(pose_set.skeleton, loaded.bone_names)
                    if loaded.bone_names is not None else None)
    scored = []
    for row in rows:
        recording = read_recording(os.path.join(recordings, row['recordingFile']))
        raw = windows(recording_features(recording, pose_set, settle_time,
                                         bone_indices=bone_indices),
                      loaded.window, stride)
        if len(raw) == 0:
            continue
        surprise = batched_surprise(loaded.prior, loaded.normalise(raw),
                                    loaded.travel(travel_descriptors(raw)), device)
        scored.append({'row': row,
                       'start_time': settle_time + np.arange(len(raw)) * stride * recording.frame_time,
                       'surprise': surprise,
                       'percentile': loaded.calibration.percentile(surprise)})
    return scored


def summarise(surprise: np.ndarray, percentile: np.ndarray, threshold: float) -> dict:
    return {'windows': len(surprise),
            'meanSurprise': float(np.mean(surprise)),
            'medianPercentile': float(np.median(percentile)),
            'outlierRate': float(np.mean(surprise > threshold))}


def write_outputs(out: str, loaded: prior_io.LoadedPrior, scored: list[dict]) -> str:
    """Writes the three output files into ``out``; returns their shared stem."""
    kind = loaded.prior.kind
    os.makedirs(out, exist_ok=True)
    stem = os.path.join(out, f"prior_{kind}_s{loaded.seed}")
    threshold = loaded.calibration.outlier_threshold

    by_method: dict[str, list[dict]] = {}
    for run in scored:
        by_method.setdefault(run['row']['method'], []).append(run)

    with open(stem + '.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['method', 'runs', 'windows', 'meanSurprise',
                                               'medianPercentile', 'outlierRate', 'kind', 'seed',
                                               'database', 'heldoutWindows'])
        writer.writeheader()
        for method, runs in by_method.items():
            entry = summarise(np.concatenate([r['surprise'] for r in runs]),
                              np.concatenate([r['percentile'] for r in runs]), threshold)
            writer.writerow({'method': method, 'runs': len(runs), **entry, 'kind': kind,
                             'seed': loaded.seed, 'database': loaded.database,
                             'heldoutWindows': len(loaded.calibration.heldout)})

    with open(stem + '_runs.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['method', 'seed', 'path', 'recordingFile', 'windows',
                                               'meanSurprise', 'medianPercentile', 'outlierRate'])
        writer.writeheader()
        for run in scored:
            row = run['row']
            writer.writerow({'method': row['method'], 'seed': row.get('seed', ''),
                             'path': row['path'], 'recordingFile': row['recordingFile'],
                             **summarise(run['surprise'], run['percentile'], threshold)})

    arrays = {}
    for run in scored:
        key = os.path.splitext(os.path.basename(run['row']['recordingFile']))[0]
        arrays[f"{key}/start_time"] = run['start_time']
        arrays[f"{key}/surprise"] = run['surprise']
        arrays[f"{key}/percentile"] = run['percentile']
    np.savez_compressed(stem + '_windows.npz', **arrays)
    return stem


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().split('\n')[0])
    parser.add_argument('sweep', help='sweep folder recorded with recordFullPose on')
    parser.add_argument('--database', required=True, help='folder holding the reference .posedb')
    parser.add_argument('--name', help='database name; defaults to the folder name')
    parser.add_argument('--checkpoint', action='append', required=True,
                        help='a .prior.pt to score with; repeat for several')
    parser.add_argument('--stride', type=int, default=5, help='window stride when scoring')
    parser.add_argument('--out', help='folder the results are written to; defaults to the sweep')
    args = parser.parse_args(argv)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    name = args.name or os.path.basename(os.path.normpath(args.database))
    pose_set = deserialize_pose_set(args.database, name)

    for path in args.checkpoint:
        loaded = prior_io.load(path, device)
        if loaded.database != name:
            raise ValueError(f"{path} was trained on {loaded.database}, not {name}.")
        scored = score_sweep(args.sweep, pose_set, loaded, args.stride, device)
        stem = write_outputs(args.out or args.sweep, loaded, scored)

        print(f"\n{os.path.basename(os.path.normpath(args.sweep))}: {loaded.prior.kind} prior "
              f"(seed {loaded.seed}) against {name}")
        print(f"  {'':<16} {'median pct':>10} {'outliers':>9} {'surprise':>10}")
        print(f"  {'held-out data':<16} {50.0:>10.1f} {5.0:>8.1f}% "
              f"{float(np.mean(loaded.calibration.heldout)):>10.3g}")
        with open(stem + '.csv', newline='', encoding='utf-8') as f:
            for entry in sorted(csv.DictReader(f), key=lambda e: float(e['medianPercentile'])):
                print(f"  {entry['method']:<16} {float(entry['medianPercentile']):>10.1f} "
                      f"{100 * float(entry['outlierRate']):>8.1f}% {float(entry['meanSurprise']):>10.3g}")
        print(f"  wrote {stem}.csv, _runs.csv, _windows.npz")


if __name__ == '__main__':
    main()
