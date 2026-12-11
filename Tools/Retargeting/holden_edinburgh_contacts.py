"""Detects heel and toe ground contact on Holden's raw Edinburgh captures.

Writes `contacts.json`: per take holden_edinburgh_to_bvh.py converts, the contact of each heel and
toe as tag toggle frames on that converter's 60 fps frames,
`{"fps", "takes": [{"name", "sliding", "channels": [{"bone", "toggles"}]}]}`, the channel starting
off and every listed frame flipping it, as AnimationTagComponent stores a channel. Unity applies it as
`contact.<bone>` tags. The heel is the `*Foot` bone (the ankle, which the Edinburgh database also
calls the heel) and the toe the `*ToeBase` bone (the ball of the foot).

Detection runs on the 120 fps capture, not the 60 fps output, and reads a **sole point**, never the
joint itself: the floor point under the joint in flat stance, carried in that bone's frame. Because
all 70 takes share one 31-joint skeleton while the `edin_*` takes sit roughly 6 cm lower in world Y
than `pfnn_*`, the anatomical sole offset is calibrated once from the level-floor `pfnn_*` takes and
shared across every take rather than assuming `y = 0` is the floor on `edin_*`.

A point is in contact while it is low and slow, with hysteresis between entering and leaving, and
blips and gaps under four capture frames are removed. The two sources use separate floor models:

- **clean** (PFNN): a single level floor measured as the median height while still (< 5 cm/s).
- **sliding** (Holden's Edinburgh segments): the floor varies across the capture volume and planted
  feet slide slightly. The local floor is linearly interpolated ONLY through slow, low frames (never
  an unconstrained running minimum, which push-off toe dips pull below the real floor) and lightly
  smoothed. These takes are marked `sliding` so Unity can flag them with `quality.footSliding`.

Every take ships a `.phase` file whose cycles are hand-checked footstrikes (it wraps at a right
strike and crosses 0.5 at a left one, matching PFNN's `*_footsteps.txt`), and the detected onsets are
reported against them. They are a timing reference, not labels: no lift-offs, no heel from toe.

    python Tools/Retargeting/holden_edinburgh_contacts.py

Needs numpy only.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from holden_edinburgh_to_bvh import REPO_ROOT, SCALE_CM, SOURCE_FPS, OUTPUT_FPS, collect_sources  # noqa: E402

SIDES = ("Left", "Right")
BONES = ("Foot", "ToeBase")

# Per mode and contact point: enter below this height (cm above the floor) and speed (cm/s), leave
# above the looser pair. Tuned against the 4,828 hand-checked footstrikes without using .phase as input.
MODES = {
    "clean": dict(
        local_floor_seconds=0.0,
        still_speed=5.0,
        min_off_gap=8,
        adaptive_slide=False,
        Foot=dict(enter_height=3.0, leave_height=4.5, enter_speed=25.0, leave_speed=45.0),
        ToeBase=dict(enter_height=1.5, leave_height=3.0, enter_speed=20.0, leave_speed=40.0, enter_vy=15.0)),
    "sliding": dict(
        local_floor_seconds=0.6,
        still_speed=20.0,
        min_off_gap=14,
        adaptive_slide=True,
        Foot=dict(enter_height=3.5, leave_height=5.0, enter_speed=35.0, leave_speed=60.0),
        ToeBase=dict(enter_height=1.5, leave_height=3.5, enter_speed=35.0, leave_speed=60.0, enter_vy=15.0)),
}
MODE_BY_PREFIX = {"pfnn_": "clean", "edin_": "sliding"}

# Minimum contact duration (capture frames): blips under 4 frames (33 ms) are noise. Minimum off-gap
# is mode-specific (8-14 capture frames = 67-117 ms), bridging mid-stance sliding chatter without
# merging consecutive steps.
MIN_ON_RUN = 4

# Flat stance is the best few percent of frames by the ankle's and toe's height and speed ranks
# together, used on the level-floor PFNN takes to measure the shared anatomical sole offsets.
FLAT_PERCENTILE = 3

# Footstrike onsets further than this from a reference strike (capture frames) are not its match.
MATCH_WINDOW = 30


def log(message):
    print("[contacts] " + message, flush=True)


def euler_to_rotmat(order, angles_deg):
    """Vectorized intrinsic Euler angles (N, 3) in degrees -> (N, 3, 3) rotation matrices."""
    rad = np.deg2rad(angles_deg)
    n = len(rad)
    rot = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    for col, axis in enumerate(order):
        c = np.cos(rad[:, col])
        s = np.sin(rad[:, col])
        step = np.zeros((n, 3, 3))
        if axis == "X":
            step[:, 0, 0] = 1.0
            step[:, 1, 1] = c
            step[:, 1, 2] = -s
            step[:, 2, 1] = s
            step[:, 2, 2] = c
        elif axis == "Y":
            step[:, 0, 0] = c
            step[:, 0, 2] = s
            step[:, 1, 1] = 1.0
            step[:, 2, 0] = -s
            step[:, 2, 2] = c
        elif axis == "Z":
            step[:, 0, 0] = c
            step[:, 0, 1] = -s
            step[:, 1, 0] = s
            step[:, 1, 1] = c
            step[:, 2, 2] = 1.0
        rot = rot @ step
    return rot


def load_bvh(path):
    """Joint names, parents, offsets, channel names and motion rows of a BVH."""
    with open(path, encoding="utf-8") as handle:
        head, motion = handle.read().split("MOTION")
    names, parents, offsets, channels, stack = [], [], [], [], []
    for line in head.splitlines():
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0] in ("ROOT", "JOINT"):
            names.append(tokens[1])
            parents.append(stack[-1] if stack else -1)
            stack.append(len(names) - 1)
            offsets.append(None)
            channels.append([])
        elif tokens[0] == "End":
            stack.append(None)
        elif tokens[0] == "OFFSET" and stack[-1] is not None:
            offsets[stack[-1]] = np.array(tokens[1:4], float)
        elif tokens[0] == "CHANNELS":
            channels[stack[-1]] = tokens[2:]
        elif tokens[0] == "}":
            stack.pop()
    rows = motion.strip().splitlines()[2:]
    data = np.array([row.split() for row in rows if row.strip()], float)
    return names, parents, offsets, channels, data


def forward_kinematics(path, scale_cm=SCALE_CM, wanted=None):
    """World positions (frames, 3) in cm and world rotation matrices (frames, 3, 3) for wanted joints."""
    names, parents, offsets, channels, data = load_bvh(path)
    frames = len(data)
    if wanted is None:
        needed = set(range(len(names)))
    else:
        name_to_idx = {n: i for i, n in enumerate(names)}
        needed = set()
        for joint_name in wanted:
            idx = name_to_idx[joint_name]
            while idx >= 0:
                needed.add(idx)
                idx = parents[idx]

    positions = {}
    rotations = {}
    column = 0
    for joint, joint_channels in enumerate(channels):
        count = len(joint_channels)
        if joint in needed:
            values = data[:, column:column + count]
            rotation_channels = [c for c in joint_channels if c.endswith("rotation")]
            order = "".join(c[0] for c in rotation_channels).upper()
            local_rot = euler_to_rotmat(order, values[:, [joint_channels.index(c) for c in rotation_channels]])
            if "Xposition" in joint_channels:
                translation = values[:, [joint_channels.index(c) for c in ("Xposition", "Yposition", "Zposition")]]
            else:
                translation = np.broadcast_to(offsets[joint], (frames, 3))
            parent = parents[joint]
            if parent < 0:
                positions[joint] = translation * scale_cm
                rotations[joint] = local_rot
            else:
                positions[joint] = np.einsum("nij,nj->ni", rotations[parent], translation * scale_cm) + positions[parent]
                rotations[joint] = rotations[parent] @ local_rot
        column += count
    return {name: i for i, name in enumerate(names) if i in needed}, positions, rotations


def gaussian_filter1d(points, sigma):
    if sigma <= 0:
        return points
    radius = int(np.ceil(3.0 * sigma))
    grid = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (grid / sigma) ** 2)
    kernel /= kernel.sum()
    if points.ndim == 1:
        return np.convolve(np.pad(points, radius, mode="edge"), kernel, mode="valid")
    out = np.empty_like(points)
    for col in range(points.shape[1]):
        out[:, col] = np.convolve(np.pad(points[:, col], radius, mode="edge"), kernel, mode="valid")
    return out


def uniform_filter1d(values, size):
    size = max(1, int(size))
    half = size // 2
    padded = np.pad(values, (half, size - 1 - half), mode="edge")
    csum = np.concatenate(([0.0], np.cumsum(padded)))
    return (csum[size:] - csum[:-size]) / size


def speed(points, fps=SOURCE_FPS):
    return np.linalg.norm(np.gradient(points, axis=0), axis=1) * fps


def rank(values):
    return np.argsort(np.argsort(values)) / len(values)


def flat_stance(ankle, toe):
    """Frames where both the ankle and the toe are low and still: the foot flat on the floor."""
    score = rank(ankle[:, 1]) + rank(toe[:, 1]) + rank(speed(ankle) + speed(toe))
    return score <= np.percentile(score, FLAT_PERCENTILE)


def sole_point_local(positions, rotations, flat):
    """The floor point (y = 0) under a joint during flat stance, in that joint's local frame."""
    drop = np.zeros((int(flat.sum()), 3))
    drop[:, 1] = -positions[flat, 1]
    return np.median(np.einsum("nji,nj->ni", rotations[flat], drop), axis=0)


def apply_local_offset(positions, rotations, local):
    return positions + np.einsum("nij,j->ni", rotations, local)


def calibrate_sole_offsets(loaded_takes):
    """Shared anatomical sole offsets calibrated across the level-floor PFNN takes."""
    collected = {side + bone: [] for side in SIDES for bone in BONES}
    for name, _, index, positions, rotations in loaded_takes:
        if not name.startswith("pfnn_"):
            continue
        for side in SIDES:
            ankle_idx = index[side + "Foot"]
            toe_idx = index[side + "ToeBase"]
            flat = flat_stance(positions[ankle_idx], positions[toe_idx])
            collected[side + "Foot"].append(sole_point_local(positions[ankle_idx], rotations[ankle_idx], flat))
            collected[side + "ToeBase"].append(sole_point_local(positions[toe_idx], rotations[toe_idx], flat))
    return {key: np.median(vals, axis=0) for key, vals in collected.items()}


def floor_height(height, point_speed, local_floor_seconds, still_speed):
    """Per-frame floor under a sole point: one level on clean takes, or slow-frame interpolated."""
    n = len(height)
    if local_floor_seconds <= 0:
        still = point_speed < still_speed
        level = np.median(height[still]) if still.any() else np.percentile(height, 5)
        return np.full(n, level)

    # Interpolate only through frames that are both slow and in the lower third of heights so
    # downward toe-roll dips at push-off never drag the estimated floor underneath flat stance.
    # Adapt the speed ceiling up to the clip's 15th percentile on fast-sliding takes.
    y_cap = np.percentile(height, 35)
    speed_cap = max(still_speed, float(np.percentile(point_speed, 15)))
    still = (point_speed <= speed_cap) & (height <= y_cap + 3.0)
    if still.sum() < 10:
        still = (point_speed <= speed_cap * 1.5) & (height <= y_cap + 5.0)
    if still.sum() < 5:
        return np.full(n, np.percentile(height, 5))

    xs = np.flatnonzero(still)
    interp = np.interp(np.arange(n), xs, height[xs])
    window = max(1, int(round(local_floor_seconds * SOURCE_FPS)))
    return uniform_filter1d(interp, window)


def remove_short_runs(on, value, min_run):
    """Flips interior runs of `value` shorter than min_run; runs touching either end are kept."""
    on = on.copy()
    start = 0
    while start < len(on):
        end = start
        while end < len(on) and on[end] == on[start]:
            end += 1
        if on[start] == value and end - start < min_run and start > 0 and end < len(on):
            on[start:end] = not value
        start = end
    return on


def detect(point, local_floor_seconds, still_speed, min_off_gap, adaptive_slide,
           enter_height, leave_height, enter_speed, leave_speed, enter_vy=None):
    """Per-frame contact of one sole point, with hysteresis."""
    point = gaussian_filter1d(point, 1.0)
    point_speed = speed(point)
    # Optional vertical-speed gate prevents a toe still pitching down after heel strike from
    # triggering contact before it settles onto the floor.
    vertical_speed = np.abs(np.gradient(point[:, 1]) * SOURCE_FPS)
    height = point[:, 1] - floor_height(point[:, 1], point_speed, local_floor_seconds, still_speed)

    # On takes that slide continuously through stance (e.g. edin_locomotion_valid_001..004 where
    # even the 10th-percentile foot speed is 25-35 cm/s), lift the speed gate by the baseline slide.
    if adaptive_slide:
        slide_floor = max(0.0, float(np.percentile(point_speed, 10)) - 15.0)
        enter_speed = enter_speed + slide_floor * 1.2
        leave_speed = leave_speed + slide_floor * 1.5

    on = np.zeros(len(point), bool)
    state = False
    for i in range(len(point)):
        vy_ok = enter_vy is None or vertical_speed[i] < enter_vy
        if not state and height[i] < enter_height and point_speed[i] < enter_speed and vy_ok:
            state = True
        elif state and (height[i] > leave_height or point_speed[i] > leave_speed):
            state = False
        on[i] = state
    on = remove_short_runs(on, True, MIN_ON_RUN)
    return remove_short_runs(on, False, min_off_gap)


def take_contacts(index, positions, rotations, sole_offsets, mode):
    """Per-frame contact at capture rate, keyed by bone name."""
    settings = MODES[mode]
    contacts = {}
    for side in SIDES:
        for bone in BONES:
            key = side + bone
            joint = index[key]
            point = apply_local_offset(positions[joint], rotations[joint], sole_offsets[key])
            contacts[key] = detect(point, settings["local_floor_seconds"], settings["still_speed"],
                                   settings["min_off_gap"], settings["adaptive_slide"], **settings[bone])
    return contacts


def toggles(on):
    """The frames a boolean signal flips at, starting off."""
    flips = np.flatnonzero(np.diff(on.astype(np.int8))) + 1
    return ([0] if on[0] else []) + flips.tolist()


def onsets(on):
    return np.flatnonzero(on[1:] & ~on[:-1]) + 1


def reference_strikes(path):
    """Hand-checked footstrike frames per side, read off the take's phase: 0 is right, 0.5 left."""
    phase = np.loadtxt(path.replace(".bvh", ".phase"))
    right = np.flatnonzero(phase[1:] < phase[:-1] - 0.5) + 1
    left = np.flatnonzero((phase[:-1] < 0.5) & (phase[1:] >= 0.5)) + 1
    return {"Right": right, "Left": left}


def score_against_strikes(path, contacts, tally):
    """Onset minus reference strike per strike; unmatched strikes are split by why."""
    if not os.path.isfile(path.replace(".bvh", ".phase")):
        return  # edin_locomotion_valid ships no phase
    strikes = reference_strikes(path)
    for side in SIDES:
        union = contacts[side + "Foot"] | contacts[side + "ToeBase"]
        for bone, on in (("Foot", contacts[side + "Foot"]), ("ToeBase", contacts[side + "ToeBase"]), ("Union", union)):
            starts = onsets(on)
            matched_starts = set()
            for strike in strikes[side]:
                if strike < MATCH_WINDOW or strike + MATCH_WINDOW >= len(on):
                    continue
                diffs = starts - strike
                near_idx = np.flatnonzero(np.abs(diffs) <= MATCH_WINDOW)
                window = on[strike - MATCH_WINDOW:strike + MATCH_WINDOW + 1]
                if len(near_idx):
                    best = near_idx[np.argmin(np.abs(diffs[near_idx]))]
                    tally[bone]["errors"].append(int(diffs[best]))
                    matched_starts.add(int(best))
                elif window.all():
                    tally[bone]["held"] += 1
                elif not window.any():
                    tally[bone]["absent"] += 1
                else:
                    tally[bone]["other"] += 1
            interior = [i for i, st in enumerate(starts) if MATCH_WINDOW <= st < len(on) - MATCH_WINDOW]
            tally[bone]["extra"] += sum(1 for i in interior if i not in matched_starts)


def report(mode, tally, duty):
    for bone in BONES + ("Union",):
        errors = np.array(tally[bone]["errors"])
        counted = len(errors) + tally[bone]["held"] + tally[bone]["absent"] + tally[bone]["other"]
        if counted == 0:
            continue
        median = np.median(errors)
        prec = len(errors) / max(1, len(errors) + tally[bone]["extra"])
        log("{:<7s} {:<7s} {}/{} strikes ({:.1%}), prec {:.1%} ({} extra); onset - strike median {:+.0f} capture frames "
            "(MAD {:.0f}, 5-95% {:+.0f}..{:+.0f}); unmatched: {} held, {} absent, {} other; "
            "duty {:.1%}".format(
                mode, bone, len(errors), counted, len(errors) / counted, prec, tally[bone]["extra"],
                median, np.median(np.abs(errors - median)), *np.percentile(errors, [5, 95]),
                tally[bone]["held"], tally[bone]["absent"], tally[bone]["other"], np.mean(duty[bone])))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=os.path.join(REPO_ROOT, "Assets", "LFS", "Animation",
                                                      "Original", "HoldenEdinburgh", ".batch", "contacts.json"))
    args = parser.parse_args()

    wanted = [side + bone for side in SIDES for bone in BONES]
    loaded = []
    for name, path in collect_sources():
        index, positions, rotations = forward_kinematics(path, SCALE_CM, wanted=wanted)
        loaded.append((name, path, index, positions, rotations))

    sole_offsets = calibrate_sole_offsets(loaded)
    for key, offset in sole_offsets.items():
        log("sole {:<12s} = [{:+.2f}, {:+.2f}, {:+.2f}] cm".format(key, *offset))

    step = SOURCE_FPS // OUTPUT_FPS
    takes = []
    eval_bones = BONES + ("Union",)
    tallies = {mode: {b: dict(errors=[], held=0, absent=0, other=0, extra=0) for b in eval_bones} for mode in MODES}
    duties = {mode: {b: [] for b in eval_bones} for mode in MODES}

    for name, path, index, positions, rotations in loaded:
        mode = next(m for prefix, m in MODE_BY_PREFIX.items() if name.startswith(prefix))
        contacts = take_contacts(index, positions, rotations, sole_offsets, mode)
        score_against_strikes(path, contacts, tallies[mode])
        for side in SIDES:
            duties[mode]["Foot"].append(contacts[side + "Foot"].mean())
            duties[mode]["ToeBase"].append(contacts[side + "ToeBase"].mean())
            duties[mode]["Union"].append((contacts[side + "Foot"] | contacts[side + "ToeBase"]).mean())
        # Output frame i is capture frame step * i, as the converter writes them. Lists, not maps,
        # because Unity's JsonUtility reads no dictionaries.
        takes.append({"name": name, "sliding": mode == "sliding",
                      "channels": [{"bone": bone, "toggles": toggles(on[::step])}
                                   for bone, on in contacts.items()]})

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump({"fps": OUTPUT_FPS, "takes": takes}, handle, indent=1)

    for mode in MODES:
        report(mode, tallies[mode], duties[mode])
    log("{} takes -> {}".format(len(takes), args.out))


if __name__ == "__main__":
    main()
