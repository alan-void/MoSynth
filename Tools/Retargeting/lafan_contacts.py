"""Detects heel and toe ground/surface contact on the raw LAFAN1 BVH captures.

Writes `contacts.json`: per take in `Assets/LFS/Animation/Original/Lafan1/`, the contact of each heel
(`*Foot`) and toe (`*Toe`) as tag toggle frames at 30 fps,
`{"fps", "takes": [{"name", "sliding", "channels": [{"bone", "toggles"}]}]}`, the channel starting
off and every listed frame flipping it, matching `AnimationTagComponent` and `holden_edinburgh_contacts.py`.
Unity applies it as `contact.LeftFoot`, `contact.LeftToe`, `contact.RightFoot`, `contact.RightToe`.

Every LAFAN1 take shares one 22-joint skeleton (in cm, 30 fps), with a small per-subject vertical
floor calibration offset (~0 to +2.2 cm). Detection therefore:

1. Calibrates one shared anatomical sole offset for `LeftFoot` and `RightFoot` relative to the
   flat-stance `Toe` floor plane across the locomotion takes (`LeftToe`/`RightToe` already sit at
   the ball-of-foot sole plane).
2. Measures each clip's own ground floor from the lower mode of slow frames (< 10 cm/s) rather than
   hardcoding `y = 0`.
3. Detects ground contacts with height + speed hysteresis, and also detects **elevated rigid-surface
   contacts** (boxes, stairs, and platforms in `obstacles*`, `walk3*`, etc.): a sole point above the
   ground floor that stays very still in 3D and vertically for at least 4 frames (133 ms) while
   weight-bearing (`hips.y - sole.y >= 35 cm`). An elevated heel contact additionally requires the
   heel not to sit more than 4 cm above its own toe, so standing on tiptoes never flags a raised heel.

    python Tools/Retargeting/lafan_contacts.py

Needs numpy only.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from holden_edinburgh_contacts import (  # noqa: E402
    REPO_ROOT, apply_local_offset, forward_kinematics, gaussian_filter1d,
    onsets, remove_short_runs, speed, toggles,
)

FPS = 30
SIDES = ("Left", "Right")
BONES = ("Foot", "Toe")

# Light smoothing at 30 fps (0.5 frames = 17 ms): damps marker jitter without blurring 3-frame sprints.
SMOOTH_SIGMA = 0.5

# Minimum contact / gap duration at 30 fps (2 frames = 67 ms); preserves short sprint stances.
MIN_RUN = 2

GROUND_SETTINGS = {
    "Foot": dict(enter_height=3.2, leave_height=4.8, enter_speed=26.0, leave_speed=50.0),
    "Toe": dict(enter_height=2.4, leave_height=3.8, enter_speed=24.0, leave_speed=45.0),
}

# Elevated rigid-surface contact (boxes, platforms, stairs).
ELEV_ENTER_SPEED = 10.0     # cm/s
ELEV_LEAVE_SPEED = 20.0     # cm/s
ELEV_ENTER_VY = 6.0         # cm/s
ELEV_LEAVE_VY = 12.0        # cm/s
ELEV_MIN_HIPS_DELTA = 35.0  # cm: hips must sit at least this far above the sole point (weight-bearing)
ELEV_MIN_RUN = 4            # frames (133 ms): rejects 1-2 frame jump/kick apexes
ELEV_MAX_HEEL_ABOVE_TOE = 4.0  # cm: rejects tiptoeing heels held stationary above a planted toe


def log(message):
    print("[lafan-contacts] " + message, flush=True)


def collect_sources(bvh_dir):
    paths = sorted(glob.glob(os.path.join(bvh_dir, "*.bvh")))
    if not paths:
        sys.exit("No .bvh files found in " + bvh_dir)
    return [(os.path.splitext(os.path.basename(p))[0], p) for p in paths]


def action_of(name):
    return "".join(c for c in name.split("_")[0] if not c.isdigit())


def calibrate_sole_offsets(loaded):
    """Shared anatomical heel sole offsets relative to flat-stance toe floor; toe sits at [0,0,0]."""
    collected = {side + "Foot": [] for side in SIDES}
    for name, _, index, positions, rotations in loaded:
        if action_of(name) not in ("walk", "run", "aiming"):
            continue
        for side in SIDES:
            a_idx, t_idx = index[side + "Foot"], index[side + "Toe"]
            a_pos, t_pos = positions[a_idx], positions[t_idx]
            a_sp, t_sp = speed(a_pos, FPS), speed(t_pos, FPS)
            still = (a_sp < 5.0) & (t_sp < 5.0) & (t_pos[:, 1] < 4.5) & (a_pos[:, 1] < 10.0)
            if still.sum() < 20:
                continue
            floor_y = np.median(t_pos[still, 1])
            drop = np.zeros((int(still.sum()), 3))
            drop[:, 1] = floor_y - a_pos[still, 1]
            collected[side + "Foot"].append(
                np.median(np.einsum("nji,nj->ni", rotations[a_idx][still], drop), axis=0))

    offsets = {}
    for side in SIDES:
        offsets[side + "Foot"] = np.median(collected[side + "Foot"], axis=0)
        offsets[side + "Toe"] = np.zeros(3)
    return offsets


def estimate_ground_floor(y, pt_speed):
    """Ground floor height from the lower mode of slow frames (robust to elevated boxes/platforms)."""
    slow = pt_speed < 10.0
    if slow.sum() >= 10:
        slow_y = y[slow]
        p10 = np.percentile(slow_y, 10)
        band = slow_y[slow_y <= p10 + 3.0]
        return float(np.median(band) if len(band) >= 5 else p10)
    return float(np.percentile(y, 5))


def drop_all_short_runs(on, min_run):
    """Clears every True run shorter than min_run, including runs touching clip boundaries."""
    on = on.copy()
    start = 0
    while start < len(on):
        end = start
        while end < len(on) and on[end] == on[start]:
            end += 1
        if on[start] and end - start < min_run:
            on[start:end] = False
        start = end
    return on


def detect_point(pt, hips_y, settings, is_heel, mate_toe_y=None):
    pt = gaussian_filter1d(pt, SMOOTH_SIGMA)
    sp = speed(pt, FPS)
    vy = np.abs(np.gradient(pt[:, 1]) * FPS)

    floor_y = estimate_ground_floor(pt[:, 1], sp)
    h = pt[:, 1] - floor_y

    # 1. Ground contact with height + speed hysteresis.
    enter_h, leave_h = settings["enter_height"], settings["leave_height"]
    enter_s, leave_s = settings["enter_speed"], settings["leave_speed"]
    ground = np.zeros(len(pt), bool)
    state = False
    for i in range(len(pt)):
        if not state and h[i] < enter_h and sp[i] < enter_s:
            state = True
        elif state and (h[i] > leave_h or sp[i] > leave_s):
            state = False
        ground[i] = state
    ground = remove_short_runs(ground, True, MIN_RUN)
    ground = remove_short_runs(ground, False, MIN_RUN)

    # 2. Elevated rigid-surface contact (platforms, stairs, boxes).
    elev = np.zeros(len(pt), bool)
    state = False
    for i in range(len(pt)):
        weight_bearing = (hips_y[i] - pt[i, 1]) >= ELEV_MIN_HIPS_DELTA
        heel_ok = (not is_heel) or (pt[i, 1] <= mate_toe_y[i] + ELEV_MAX_HEEL_ABOVE_TOE)
        if (not state and h[i] >= enter_h and weight_bearing and heel_ok
                and sp[i] < ELEV_ENTER_SPEED and vy[i] < ELEV_ENTER_VY):
            state = True
        elif state and (not weight_bearing or not heel_ok
                        or sp[i] > ELEV_LEAVE_SPEED or vy[i] > ELEV_LEAVE_VY):
            state = False
        elev[i] = state
    elev = drop_all_short_runs(elev, ELEV_MIN_RUN)
    elev = remove_short_runs(elev, False, MIN_RUN)

    combined = ground | elev
    combined = remove_short_runs(combined, False, MIN_RUN)
    return combined, int((elev & ~ground).sum())


def take_contacts(index, positions, rotations, sole_offsets):
    hips_y = positions[index["Hips"]][:, 1]
    contacts = {}
    elev_frames = 0
    for side in SIDES:
        t_idx = index[side + "Toe"]
        f_idx = index[side + "Foot"]
        toe_pt = apply_local_offset(positions[t_idx], rotations[t_idx], sole_offsets[side + "Toe"])
        foot_pt = apply_local_offset(positions[f_idx], rotations[f_idx], sole_offsets[side + "Foot"])
        toe_smooth_y = gaussian_filter1d(toe_pt, SMOOTH_SIGMA)[:, 1]

        contacts[side + "Foot"], ef = detect_point(
            foot_pt, hips_y, GROUND_SETTINGS["Foot"], is_heel=True, mate_toe_y=toe_smooth_y)
        contacts[side + "Toe"], et = detect_point(
            toe_pt, hips_y, GROUND_SETTINGS["Toe"], is_heel=False)
        elev_frames += ef + et
    return contacts, elev_frames


def count_repeated_feet(left_on, right_on):
    events = [(int(f), 0) for f in onsets(left_on)] + [(int(f), 1) for f in onsets(right_on)]
    events.sort()
    repeats = sum(1 for i in range(1, len(events)) if events[i][1] == events[i - 1][1])
    return len(events), repeats


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bvh-dir", default=os.path.join(REPO_ROOT, "Assets", "LFS", "Animation", "Original", "Lafan1"))
    parser.add_argument("--out", default=os.path.join(REPO_ROOT, "Assets", "LFS", "Animation",
                                                      "Original", "Lafan1", ".batch", "contacts.json"))
    args = parser.parse_args()

    wanted = ["Hips"] + [side + bone for side in SIDES for bone in BONES]
    loaded = []
    for name, path in collect_sources(args.bvh_dir):
        index, positions, rotations = forward_kinematics(path, scale_cm=1.0, wanted=wanted)
        loaded.append((name, path, index, positions, rotations))

    sole_offsets = calibrate_sole_offsets(loaded)
    for key, offset in sole_offsets.items():
        log("sole {:<10s} = [{:+.2f}, {:+.2f}, {:+.2f}] cm".format(key, *offset))

    takes = []
    by_action = {}
    for name, _, index, positions, rotations in loaded:
        contacts, elev_frames = take_contacts(index, positions, rotations, sole_offsets)
        takes.append({
            "name": name,
            "sliding": False,
            "channels": [{"bone": bone, "toggles": toggles(on)} for bone, on in contacts.items()],
        })

        lu = contacts["LeftFoot"] | contacts["LeftToe"]
        ru = contacts["RightFoot"] | contacts["RightToe"]
        n_strikes, repeats = count_repeated_feet(lu, ru)
        by_action.setdefault(action_of(name), []).append((
            name,
            0.5 * (contacts["LeftFoot"].mean() + contacts["RightFoot"].mean()),
            0.5 * (contacts["LeftToe"].mean() + contacts["RightToe"].mean()),
            0.5 * (lu.mean() + ru.mean()),
            n_strikes, repeats, elev_frames,
        ))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump({"fps": FPS, "takes": takes}, handle, indent=1)

    for action, rows in sorted(by_action.items()):
        f_d = np.mean([r[1] for r in rows])
        t_d = np.mean([r[2] for r in rows])
        u_d = np.mean([r[3] for r in rows])
        strikes = sum(r[4] for r in rows)
        reps = sum(r[5] for r in rows)
        elev = sum(r[6] for r in rows)
        log("{:<16s} (n={:2d}): duty F={:4.1%} T={:4.1%} U={:4.1%} | strikes={:4d} repeats={:3d} ({:4.1%}) | elev={:6d}".format(
            action, len(rows), f_d, t_d, u_d, strikes, reps, reps / max(1, strikes), elev))

    log("{} takes -> {}".format(len(takes), args.out))


if __name__ == "__main__":
    main()
