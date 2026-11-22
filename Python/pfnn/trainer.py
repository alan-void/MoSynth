"""
Trains a phase-functioned network on a generated pose database.

The loop is ordinary supervised regression; :mod:`pfnn.dataset` decides what an input and a target
are. Loss is mean squared error on the **normalised** output, so no block drowns the others through
its units, weighted per block by :func:`dataset.block_weights`, so none drowns the others through
its width either.

The network predicts rotations, so the per-block loss alone prices a hip error that moves the toe
centimetres the same as a toe error. A second term therefore runs the predicted rotations and root
height through forward kinematics (:func:`lmm.fk.positions_from_character_rotations`) and charges the
character-space joint positions in metres, the supervision the original position-output PFNN had.

Validation holds out a **contiguous tail** rather than a random subset. Neighbouring frames of an
animation are nearly the same pose, so a random split puts near-duplicates of the validation set
into training and reports a validation loss that measures nothing.

Runs from the Unity Editor through PythonNET, or standalone::

    python -m pfnn.trainer ../Assets/StreamingAssets/MMDatabases/MotionMatchingData MotionMatchingData \\
        --out MotionMatchingData.pfnn.npz --epochs 150
"""

from __future__ import annotations

import argparse
import time

import torch

from lmm import fk
from pfnn import dataset
from pfnn import io as pfnn_io
from pfnn.model import PhaseFunctionedNetwork, resolve_device
from training.seeding import seed_everything
from training.training_data import TrainingSet, load_database

# What the joint-position term is worth, in the units of dataset.DEFAULT_BLOCK_IMPORTANCE: one
# output block's worth.
DEFAULT_JOINT_POSITION_IMPORTANCE = 1.0


def _noop_progress(stage: str, fraction: float) -> None:
    pass


def train(data_dir: str,
          db_name: str,
          out_path: str,
          excluded_bones=(),
          window_radius: int = dataset.DEFAULT_WINDOW_RADIUS,
          window_stride: int = dataset.DEFAULT_WINDOW_STRIDE,
          hidden_units: int = 256,
          dropout: float = 0.3,
          epochs: int = 150,
          batch_size: int = 512,
          learning_rate: float = 4e-4,
          weight_decay: float = 2.5e-3,
          validation_fraction: float = 0.1,
          seed: int = 42,
          device: str = 'auto',
          with_features: bool = True,
          joint_position_importance: float = DEFAULT_JOINT_POSITION_IMPORTANCE,
          progress=None) -> dict:
    """
    Build the training set, fit the network, and write the checkpoint.

    :param data_dir: the database folder under StreamingAssets.
    :param db_name: base file name, i.e. the Unity asset's name.
    :param out_path: where to write the ``.pfnn.npz``.
    :param excluded_bones: bone names the model does not predict, authored on the Unity config.
    :param with_features: read the ``.mmfeatures`` beside the poses. A database generated from a
        config that authors no matching features has none.
    :param joint_position_importance: what the forward-kinematics joint-position term is worth
        beside the output blocks; 0 trains on the blocks alone.
    :param progress: ``(stage, fraction)`` callback, which the Editor drives a progress bar from.
    :return: a summary dict, logged by the caller.
    """
    progress = progress or _noop_progress
    started = time.time()
    seed_everything(seed)

    progress('Reading database', 0.0)
    training_set = load_database(data_dir, db_name, with_features=with_features)
    spec = dataset.build_spec(training_set, excluded_bones, window_radius, window_stride)

    progress('Packing vectors', 0.05)
    x, y, phase, _ = dataset.build_vectors(training_set, spec)
    if x.shape[0] < 2:
        raise ValueError(f'{x.shape[0]} usable frames in {db_name}: nothing to train on. A clip '
                         'with no measurable gait cycle contributes none -- see GaitPhase in Unity.')

    # Samples are still in database order, so splitting by index holds out a contiguous tail.
    split = max(1, int(round(x.shape[0] * (1.0 - validation_fraction))))
    x_mean, x_std = dataset.normalization(x[:split])
    y_mean, y_std = dataset.normalization(y[:split])

    torch_device = resolve_device(device)
    x_t = torch.from_numpy((x - x_mean) / x_std).to(torch_device)
    y_t = torch.from_numpy((y - y_mean) / y_std).to(torch_device)
    phase_t = torch.from_numpy(phase).to(torch_device)

    loss_weights = torch.from_numpy(
        dataset.block_weights(spec.output_layout())).to(torch_device)
    block_importance = sum(dataset.DEFAULT_BLOCK_IMPORTANCE.values())
    joint_positions = _JointPositions(training_set, spec, y_mean, y_std, torch_device)
    position_scale = joint_positions.scale(y_t[:split])

    def block_mse(predicted, target):
        return (loss_weights * (predicted - target).square()).mean()

    def position_mse(predicted, target):
        error = (joint_positions(predicted) - joint_positions(target)) / position_scale
        return error.square().mean()

    def weighted_mse(predicted, target):
        if joint_position_importance == 0.0:
            return block_mse(predicted, target)
        # block_mse is already an importance-weighted mean over blocks, so the position term joins
        # it as one more block of the given importance.
        return ((block_importance * block_mse(predicted, target)
                 + joint_position_importance * position_mse(predicted, target))
                / (block_importance + joint_position_importance))

    network = PhaseFunctionedNetwork(spec.input_size, spec.output_size,
                                     hidden_units, dropout).to(torch_device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=learning_rate,
                                  weight_decay=weight_decay)

    losses = []
    position_error = float('nan')
    generator = torch.Generator(device='cpu').manual_seed(seed)

    for epoch in range(epochs):
        network.train()
        order = torch.randperm(split, generator=generator).to(torch_device)
        total, batches = 0.0, 0

        for start in range(0, split, batch_size):
            batch = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = weighted_mse(network(x_t[batch], phase_t[batch]), y_t[batch])
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
            batches += 1

        network.eval()
        with torch.no_grad():
            if split < x.shape[0]:
                predicted = network(x_t[split:], phase_t[split:])
                validation = float(weighted_mse(predicted, y_t[split:]))
                position_error = float(joint_positions.mean_error(predicted, y_t[split:]))
            else:
                validation = position_error = float('nan')

        losses.append((total / max(1, batches), validation))
        progress('Training', (epoch + 1) / epochs)

    weights = [layer.weights.detach().cpu().numpy() for layer in network.layers]
    biases = [layer.biases.detach().cpu().numpy() for layer in network.layers]

    pfnn_io.save_checkpoint(out_path, weights, biases, x_mean, x_std, y_mean, y_std,
                            spec.bone_names, [name for name, _, _ in spec.output_layout()],
                            spec.window_offsets, spec.frame_time,
                            hidden_units, dropout, losses,
                            contact_bone_names=spec.contact_bone_names)

    summary = {
        'out_path': out_path,
        'samples': int(x.shape[0]),
        'train_samples': int(split),
        'bones': spec.n_bones,
        'input_size': spec.input_size,
        'output_size': spec.output_size,
        'parameters': network.parameter_count(),
        'epochs_run': len(losses),
        'train_loss': losses[-1][0] if losses else float('nan'),
        'val_loss': losses[-1][1] if losses else float('nan'),
        'val_joint_position_error_m': position_error,
        'joint_position_importance': joint_position_importance,
        'device': str(torch_device),
        'seconds': time.time() - started,
    }

    print(f"[PFNN] trained {summary['parameters']} parameters over {summary['bones']} bones on "
          f"{summary['train_samples']}/{summary['samples']} frames "
          f"({summary['input_size']} -> {summary['output_size']}) in "
          f"{summary['seconds']:.1f}s on {summary['device']}: "
          f"train {summary['train_loss']:.5f}, val {summary['val_loss']:.5f}, "
          f"val joint error {100 * summary['val_joint_position_error_m']:.2f} cm -> {out_path}")
    return summary


class _JointPositions:
    """
    Character-space joint positions of a normalised output vector, by forward kinematics.

    Differentiable, so the trainer can charge a prediction for where its joints land. Rest offsets
    come from the database's first frame, as :mod:`lmm.dataset` takes them.
    """

    def __init__(self, training_set: TrainingSet, spec: dataset.PfnnSpec, y_mean, y_std, device):
        bones = spec.bone_indices
        parents = fk.parents_within(training_set.parents, bones)
        self._hierarchy = fk.Hierarchy(parents, device)
        self._offsets = torch.from_numpy(fk.rest_offsets(
            training_set.positions[0][bones], training_set.rotations[0][bones], parents)).to(device)

        layout = spec.output_layout()
        self._rotations = _block_slice(layout, 'joint_rotations_6d')
        self._root_height = _block_slice(layout, 'root_height')
        self._n_bones = spec.n_bones
        self._y_mean = torch.from_numpy(y_mean).to(device)
        self._y_std = torch.from_numpy(y_std).to(device)

    def __call__(self, normalised: torch.Tensor) -> torch.Tensor:
        """(m, n_bones, 3) joint positions, in metres."""
        y = normalised * self._y_std + self._y_mean
        rotations = fk.six_d_to_matrix(y[:, self._rotations].reshape(-1, self._n_bones, 6))
        return fk.positions_from_character_rotations(
            rotations, y[:, self._root_height].reshape(-1), self._offsets, self._hierarchy)

    def scale(self, normalised: torch.Tensor) -> torch.Tensor:
        """
        One length for the whole skeleton: the RMS spread of the targets' joint coordinates.

        A single scale rather than one per joint, so a centimetre at the toe costs what a
        centimetre at the hand does.
        """
        with torch.no_grad():
            return self(normalised).std(dim=0).square().mean().sqrt()

    def mean_error(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Mean Euclidean joint-position error over every joint of every sample, in metres."""
        return (self(predicted) - self(target)).norm(dim=-1).mean()


def _block_slice(layout, name: str) -> slice:
    for entry_name, offset, count in layout:
        if entry_name == name:
            return slice(offset, offset + count)
    raise KeyError(f'no block named {name!r}')


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('database', help='the generated database folder under StreamingAssets')
    parser.add_argument('name', help='base file name, i.e. the Unity asset name')
    parser.add_argument('--out', default=None, help='where to write the .pfnn.npz')
    parser.add_argument('--exclude', nargs='*', default=[], help='bone names not to predict')
    parser.add_argument('--window-radius', type=int, default=dataset.DEFAULT_WINDOW_RADIUS)
    parser.add_argument('--window-stride', type=int, default=dataset.DEFAULT_WINDOW_STRIDE)
    parser.add_argument('--hidden-units', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=2.5e-3)
    parser.add_argument('--validation-fraction', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--no-features', action='store_true',
                        help='skip the .mmfeatures, for a database that has none')
    parser.add_argument('--joint-position-importance', type=float,
                        default=DEFAULT_JOINT_POSITION_IMPORTANCE,
                        help='weight of the forward-kinematics joint-position term; 0 disables it')
    return parser.parse_args(argv)


def _main(argv=None) -> None:
    args = _parse_args(argv)
    out = args.out or f'{args.name}.pfnn.npz'
    train(args.database, args.name, out,
          excluded_bones=args.exclude,
          window_radius=args.window_radius, window_stride=args.window_stride,
          hidden_units=args.hidden_units, dropout=args.dropout,
          epochs=args.epochs, batch_size=args.batch_size,
          learning_rate=args.learning_rate, weight_decay=args.weight_decay,
          validation_fraction=args.validation_fraction, seed=args.seed,
          device=args.device, with_features=not args.no_features,
          joint_position_importance=args.joint_position_importance)


if __name__ == '__main__':
    _main()
