"""Packs BVH files that share one skeleton into a single FBX of that skeleton, one take per file.

No retargeting happens: the FBX carries the capture's own rig, so clips can be annotated on the
motion exactly as captured and the annotation copied, frame for frame, onto a retarget of the
same BVH files later. Takes are named after their BVH files.

The rig is built from `--rest`, a one-frame BVH of the skeleton's rest pose, and that pose is
exported as the first take, "T-Pose": Unity poses an imported model's hierarchy from its first
take, so leading with motion would hand a mid-stride frame over as the rest pose.

    blender --background --factory-startup --python Tools/Retargeting/bvh_to_fbx.py -- \
        --rest External/LFS/HoldenEdinburgh/bvh/rest.bvh \
        --files-from shard.txt --fps 60 --out Assets/LFS/Animation/Original/HoldenEdinburgh/pfnn_part01.fbx
"""

import argparse
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from batch_retarget import (  # noqa: E402  (bpy must be importable first)
    REST_TRACK_NAME, action_frame_range, activate, log, push_to_nla)

# BVH files here are in centimetres; Blender and the FBX header work in metres.
BVH_SCALE = 0.01


def import_bvh(path):
    before = set(bpy.data.objects)
    bpy.ops.import_anim.bvh(
        filepath=path, global_scale=BVH_SCALE, rotate_mode="NATIVE",
        axis_forward="Z", axis_up="Y",
        use_fps_scale=False, update_scene_fps=False, update_scene_duration=False)
    imported = [o for o in bpy.data.objects if o not in before]
    if len(imported) != 1 or imported[0].type != "ARMATURE":
        raise RuntimeError("{} did not import as one armature".format(path))
    return imported[0]


def bone_layout(armature):
    """Bone names, parents and rest heads: two imports with the same layout share one rig."""
    return [(b.name, b.parent.name if b.parent else None, tuple(round(v, 5) for v in b.head_local))
            for b in armature.data.bones]


def take_action(rig, path):
    """Imports one BVH and returns its action, checked against the rig, without the armature it came on."""
    imported = import_bvh(path)
    if bone_layout(imported) != bone_layout(rig):
        raise RuntimeError("{} does not share the rest BVH's skeleton".format(path))
    action = imported.animation_data.action
    action.name = os.path.splitext(os.path.basename(path))[0]
    action.use_fake_user = True  # removing the object would take its only user with it
    armature = imported.data
    bpy.data.objects.remove(imported, do_unlink=True)
    bpy.data.armatures.remove(armature)
    action.use_fake_user = False
    return action


def export_fbx(rig, out_path):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    activate(rig)
    bpy.ops.export_scene.fbx(
        filepath=out_path,
        use_selection=True,
        object_types={"ARMATURE"},
        # Every BVH joint is already a bone; leaves added here would not exist in the capture.
        add_leaf_bones=False,
        bake_anim=True,
        bake_anim_use_all_bones=True,
        bake_anim_use_nla_strips=True,
        bake_anim_use_all_actions=False,
        bake_anim_force_startend_keying=True,
        bake_anim_simplify_factor=0.0,
        # The unit factor belongs in the header: FBX_SCALE_NONE puts a scale of 100 on the
        # armature node, which rigid FK ignores.
        apply_scale_options="FBX_SCALE_UNITS",
        axis_forward="-Z",
        axis_up="Y")


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rest", required=True, help="one-frame BVH of the rest pose")
    parser.add_argument("--files-from", required=True, help="text file listing one BVH path per line")
    parser.add_argument("--fps", type=int, required=True, help="the BVH frame rate, written into the FBX")
    parser.add_argument("--out", required=True, help="destination .fbx")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    with open(args.files_from, encoding="utf-8") as handle:
        paths = [line.strip() for line in handle if line.strip()]

    scene = bpy.context.scene
    # The FBX stores time, not frame numbers, and converts with the scene rate.
    scene.render.fps, scene.render.fps_base = args.fps, 1.0

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    rig = import_bvh(args.rest)
    rig.name = rig.data.name = "Skeleton"
    rest = rig.animation_data.action
    rest.name = REST_TRACK_NAME
    push_to_nla(rig, rest, REST_TRACK_NAME)

    frames = 0
    for path in paths:
        action = take_action(rig, path)
        push_to_nla(rig, action, action.name)
        start, end = action_frame_range(action)
        frames += end - start + 1
        log("{:<40s} {:6d} frames".format(action.name, end - start + 1))

    export_fbx(rig, args.out)
    log("{} takes, {} frames -> {}".format(len(paths), frames, args.out))
    print("done", flush=True)


if __name__ == "__main__":
    main()
