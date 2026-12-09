"""Writes Holden's raw Edinburgh flat-locomotion captures as 60 fps BVH in centimetres.

The Edinburgh Locomotion MOCAP Database (Habibie et al. 2017) is cut from these takes: 240-frame
windows at a 120-frame stride, with the PFNN takes also included mirrored. These are the takes
before any of that, so a frame appears once:

    PFNN        pfnn/data/animations/LocomotionFlat*.bvh (not *_mirror)        -> pfnn_<name>
    motionsynth motionsynth_data/data/processed/edin_locomotion{,_valid}/*.bvh -> edin_<name>

All of them share one 31-joint skeleton. Every second frame is kept, the 120 -> 60 fps step
Holden's own preprocessing took, and nothing is filtered, so output frame i is capture frame 2i.
Annotation made on these frames therefore lines up with any retarget built from the same files.

A `rest.bvh` holding the skeleton's zero pose, lifted so its feet touch the floor, is written
beside the takes: an FBX rig built from them must lead with it (see bvh_to_fbx.py).

Stdlib only, and it runs outside Blender:

    python Tools/Retargeting/holden_edinburgh_to_bvh.py
"""

import argparse
import glob
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
EXTERNAL = os.path.join(REPO_ROOT, "External", "LFS")

SOURCES = [
    ("pfnn_", os.path.join(EXTERNAL, "pfnn", "data", "animations"), "LocomotionFlat*.bvh"),
    ("edin_", os.path.join(EXTERNAL, "motionsynth_data", "data", "processed", "edin_locomotion"),
     "locomotion_*.bvh"),
    ("edin_", os.path.join(EXTERNAL, "motionsynth_data", "data", "processed", "edin_locomotion_valid"),
     "locomotion_*.bvh"),
]

SOURCE_FPS = 120
OUTPUT_FPS = 60

# The same factor edinburgh_npz_to_bvh.py recovers: Holden scaled these captures to a skeleton
# whose units are 5.644 cm, and multiplying back puts the actor at human size.
SCALE_CM = 5.644


def log(message):
    print("[holden-bvh] " + message, flush=True)


def is_mirror(path):
    return os.path.splitext(os.path.basename(path))[0].endswith("_mirror")


class Bvh:
    """A BVH split into its hierarchy lines and its motion rows, with the position columns known."""

    def __init__(self, path):
        with open(path, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
        motion = next(i for i, line in enumerate(lines) if line.strip() == "MOTION")
        self.hierarchy = lines[:motion]
        frames = int(lines[motion + 1].split(":")[1])
        self.frame_time = float(lines[motion + 2].split(":")[1])
        self.rows = [line for line in lines[motion + 3:] if line.strip()]
        if len(self.rows) != frames:
            raise ValueError("{} declares {} frames but holds {}".format(path, frames, len(self.rows)))

        # Channel columns are laid out in hierarchy order, so a running count finds the position ones.
        self.position_columns, column = [], 0
        for line in self.hierarchy:
            tokens = line.split()
            if tokens and tokens[0] == "CHANNELS":
                for name in tokens[2:]:
                    if name.endswith("position"):
                        self.position_columns.append(column)
                    column += 1
        self.channel_count = column

    def skeleton_signature(self):
        """Joint names and offsets: two files with equal signatures share one skeleton."""
        return [line.split() for line in self.hierarchy
                if line.split() and line.split()[0] in ("ROOT", "JOINT", "OFFSET")]

    def scaled_hierarchy(self, scale):
        out = []
        for line in self.hierarchy:
            tokens = line.split()
            if tokens and tokens[0] == "OFFSET":
                indent = line[:len(line) - len(line.lstrip())]
                line = indent + "OFFSET " + " ".join("{:.6f}".format(float(v) * scale) for v in tokens[1:4])
            out.append(line)
        return out

    def scaled_row(self, row, scale):
        values = row.split()
        if len(values) != self.channel_count:
            raise ValueError("a motion row has {} values, expected {}".format(len(values), self.channel_count))
        for c in self.position_columns:
            values[c] = "{:.6f}".format(float(values[c]) * scale)
        return " ".join(values)

    def rest_lowest_point(self):
        """The lowest joint or end site of the zero pose, relative to the root, in file units."""
        heights, lowest = [], 0.0  # the rest height of every node still open, innermost last
        for line in self.hierarchy:
            tokens = line.split()
            if not tokens:
                continue
            if tokens[0] in ("ROOT", "JOINT", "End"):
                heights.append(heights[-1] if heights else 0.0)
            elif tokens[0] == "OFFSET":
                parent = heights[-2] if len(heights) > 1 else 0.0
                heights[-1] = parent + float(tokens[2])
                lowest = min(lowest, heights[-1])
            elif tokens[0] == "}":
                heights.pop()
        return lowest


def write_bvh(path, hierarchy, rows, frame_time):
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(hierarchy) + "\n")
        handle.write("MOTION\nFrames: {}\nFrame Time: {:.6f}\n".format(len(rows), frame_time))
        handle.write("\n".join(rows) + "\n")


def collect_sources():
    takes = []
    for prefix, folder, pattern in SOURCES:
        if not os.path.isdir(folder):
            sys.exit("No such folder: {} -- download the PFNN and motionsynth data first.".format(folder))
        paths = sorted(p for p in glob.glob(os.path.join(folder, pattern)) if not is_mirror(p))
        if not paths:
            sys.exit("No {} in {}".format(pattern, folder))
        takes += [(prefix + os.path.splitext(os.path.basename(p))[0], p) for p in paths]
    names = [name for name, _ in takes]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        sys.exit("Two sources produce the same take name: " + ", ".join(duplicates))
    return takes


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=os.path.join(REPO_ROOT, "External", "LFS",
                                                      "HoldenEdinburgh", "bvh"))
    parser.add_argument("--fps", type=int, default=OUTPUT_FPS,
                        help="Output frame rate (must evenly divide 120; default 60).")
    args = parser.parse_args()

    if args.fps <= 0 or SOURCE_FPS % args.fps != 0:
        sys.exit("--fps must evenly divide {}, got {}".format(SOURCE_FPS, args.fps))

    takes = collect_sources()
    step = SOURCE_FPS // args.fps
    os.makedirs(args.out, exist_ok=True)

    reference = None
    total = 0
    for name, path in takes:
        bvh = Bvh(path)
        if abs(bvh.frame_time * SOURCE_FPS - 1.0) > 1e-3:
            sys.exit("{} runs at {:.3f} fps, expected {}".format(path, 1.0 / bvh.frame_time, SOURCE_FPS))
        if reference is None:
            reference = bvh
        elif bvh.skeleton_signature() != reference.skeleton_signature():
            sys.exit("{} does not share the first take's skeleton".format(path))

        rows = [bvh.scaled_row(row, SCALE_CM) for row in bvh.rows[::step]]
        write_bvh(os.path.join(args.out, name + ".bvh"), bvh.scaled_hierarchy(SCALE_CM), rows, 1.0 / args.fps)
        total += len(rows)
        log("{:<40s} {:6d} frames".format(name, len(rows)))

    # The zero pose with its feet on the floor. The root's Y channel is a position, so lifting it
    # there is all it takes.
    rest = ["0.000000"] * reference.channel_count
    rest[reference.position_columns[1]] = "{:.6f}".format(-reference.rest_lowest_point() * SCALE_CM)
    write_bvh(os.path.join(args.out, "rest.bvh"), reference.scaled_hierarchy(SCALE_CM), [" ".join(rest)],
              1.0 / args.fps)

    log("{} takes, {} frames = {:.1f} min at {} fps -> {}".format(
        len(takes), total, total / args.fps / 60.0, args.fps, args.out))


if __name__ == "__main__":
    main()
