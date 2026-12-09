"""Composes the HoldenEdinburgh-to-YBot live retarget setup directly from a 30 fps BVH and Y Bot.fbx.

    blender --background --python Tools/Retargeting/make_holden_edinburgh_ybot_setup.py -- \
        --bvh External/LFS/HoldenEdinburgh/bvh_30fps/pfnn_LocomotionFlat01_000.bvh \
        --out Assets/LFS/Retargeting/ybot/holden_edinburgh_to_ybot.blend

Holden's raw Edinburgh captures use a 31-joint CMU skeleton whose rest pose splays the legs outward
by ~20 degrees. Rather than passing through the straight-legged corrected rig (which would carry
that 20-degree disagreement into every frame), this builds the live helper rig directly against the
source's rest pose: each Mixamo limb helper is swung to match the source's rest limb direction, so
upright walking frames land with straight vertical legs on Y Bot.

The output is a live setup compatible with direct_retarget.py and run_batch_all.py --script direct.
"""

import argparse
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_retarget as batch
import direct_retarget as direct
import make_mixamo_setup as mixamo
from batch_retarget import SetupError
from make_edinburgh_setup import BVH_IMPORT, activate, drop_existing_actions, read_bvh_frame_time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

DEFAULT_BVH = "External/LFS/HoldenEdinburgh/bvh_30fps/pfnn_LocomotionFlat01_000.bvh"
DEFAULT_CLIPS = (
    "External/LFS/HoldenEdinburgh/bvh_30fps/pfnn_LocomotionFlat01_000.bvh",
    "External/LFS/HoldenEdinburgh/bvh_30fps/edin_locomotion_walk_000_000.bvh",
    "External/LFS/HoldenEdinburgh/bvh_30fps/edin_locomotion_run_000_000.bvh",
)
DEFAULT_MODEL = "Assets/LFS/Characters/Y Bot.fbx"
DEFAULT_OUT = "Assets/LFS/Retargeting/ybot/holden_edinburgh_to_ybot.blend"

SOURCE_NAME = "holden_edinburgh_source"
CLEANED_NAME = "holden_edinburgh_cleaned"
ROOT_BONE = "Hips"
SCENE_FPS = 30

HELPER_PREFIX = direct.HELPER_PREFIX
HELPER_COLLECTION = "Retarget"
GROUND_BONE = HELPER_PREFIX + "ground"

# (HoldenEdinburgh BVH bone, Y Bot Mixamo bone). Zero-offset parent joints (LHipJoint, RHipJoint,
# Neck) pass their world rotation through their mapped child automatically.
BONE_MAP = (
    ("Hips", "mixamorig:Hips"),
    ("LowerBack", "mixamorig:Spine"),
    ("Spine", "mixamorig:Spine1"),
    ("Spine1", "mixamorig:Spine2"),
    ("Neck1", "mixamorig:Neck"),
    ("Head", "mixamorig:Head"),
    ("LeftShoulder", "mixamorig:LeftShoulder"),
    ("LeftArm", "mixamorig:LeftArm"),
    ("LeftForeArm", "mixamorig:LeftForeArm"),
    ("LeftHand", "mixamorig:LeftHand"),
    ("RightShoulder", "mixamorig:RightShoulder"),
    ("RightArm", "mixamorig:RightArm"),
    ("RightForeArm", "mixamorig:RightForeArm"),
    ("RightHand", "mixamorig:RightHand"),
    ("LeftUpLeg", "mixamorig:LeftUpLeg"),
    ("LeftLeg", "mixamorig:LeftLeg"),
    ("LeftFoot", "mixamorig:LeftFoot"),
    ("LeftToeBase", "mixamorig:LeftToeBase"),
    ("RightUpLeg", "mixamorig:RightUpLeg"),
    ("RightLeg", "mixamorig:RightLeg"),
    ("RightFoot", "mixamorig:RightFoot"),
    ("RightToeBase", "mixamorig:RightToeBase"),
)

# Limb segments whose rest directions are calibrated by shortest-arc swing, keyed by source bone.
LIMB_CHILDREN = {
    "LeftArm": "LeftForeArm",
    "LeftForeArm": "LeftHand",
    "RightArm": "RightForeArm",
    "RightForeArm": "RightHand",
    "LeftUpLeg": "LeftLeg",
    "LeftLeg": "LeftFoot",
    "LeftFoot": "LeftToeBase",
    "RightUpLeg": "RightLeg",
    "RightLeg": "RightFoot",
    "RightFoot": "RightToeBase",
}

MAX_FACING_DEGREES = 2.0
MAX_LIVE_LIMB_ERROR_DEGREES = 2.0


def log(message):
    print("[holden-ybot-setup] " + message, flush=True)


def resolve(path):
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(REPO_ROOT, path))


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bvh", default=DEFAULT_BVH)
    parser.add_argument("--model-fbx", default=DEFAULT_MODEL)
    parser.add_argument("--clips", nargs="*", default=list(DEFAULT_CLIPS))
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--fps", type=int, default=SCENE_FPS)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv[argv.index("--") + 1:] if "--" in argv else [])


def ground_plane(vec):
    return Vector((vec.x, vec.y, 0.0))


def rest_facing(armature, left_foot, right_foot, left_toe, right_toe):
    heads = mixamo.world_heads(armature)
    return ground_plane(heads[left_toe] + heads[right_toe] - heads[left_foot] - heads[right_foot])


def import_source(path, model):
    before = set(bpy.data.objects)
    bpy.ops.import_anim.bvh(filepath=path, **BVH_IMPORT)
    imported = [o for o in bpy.data.objects if o not in before]
    if len(imported) != 1:
        raise SetupError("BVH import produced {} objects, expected 1.".format(len(imported)))

    source = imported[0]
    source.name = source.data.name = SOURCE_NAME
    source.animation_data_clear()

    missing = [s for s, _ in BONE_MAP if s not in source.data.bones]
    if missing:
        raise SetupError("Source BVH is missing mapped bones: " + ", ".join(missing))

    src_facing = rest_facing(source, "LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")
    dst_facing = rest_facing(model, "mixamorig:LeftFoot", "mixamorig:RightFoot",
                             "mixamorig:LeftToeBase", "mixamorig:RightToeBase")
    angle = math.degrees(src_facing.angle(dst_facing))
    if abs(angle - 180.0) < 15.0:
        turn = Matrix.Rotation(math.pi, 4, "Z")
        source.data.transform(turn)
        bpy.context.view_layer.update()
        log("turned source rest 180 deg about Z (was {:.2f} deg off from model)".format(angle))

    src_facing = rest_facing(source, "LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")
    facing_diff = math.degrees(src_facing.angle(dst_facing))
    src_heads = mixamo.world_heads(source)
    dst_heads = mixamo.world_heads(model)
    lateral_diff = math.degrees(
        ground_plane(src_heads["LeftUpLeg"] - src_heads["RightUpLeg"]).angle(
            ground_plane(dst_heads["mixamorig:LeftUpLeg"] - dst_heads["mixamorig:RightUpLeg"])))
    log("rest facing diff {:.2f} deg, lateral diff {:.2f} deg".format(facing_diff, lateral_diff))
    if facing_diff > MAX_FACING_DEGREES or lateral_diff > MAX_FACING_DEGREES:
        raise SetupError("Source and model rest poses disagree in facing ({:.2f} deg) or "
                         "left/right ({:.2f} deg).".format(facing_diff, lateral_diff))
    return source


def duplicate_cleaned(source):
    activate(source)
    bpy.ops.object.duplicate(linked=False)
    cleaned = bpy.context.object
    cleaned.name = CLEANED_NAME
    if cleaned.data is source.data:
        cleaned.data = source.data.copy()
    cleaned.data.name = CLEANED_NAME
    cleaned.animation_data_clear()

    for pose_bone in cleaned.pose.bones:
        if pose_bone.name == ROOT_BONE:
            loc = pose_bone.constraints.new("COPY_LOCATION")
            loc.target, loc.subtarget = source, pose_bone.name
        rot = pose_bone.constraints.new("COPY_ROTATION")
        rot.target, rot.subtarget = source, pose_bone.name
    return cleaned


def limb_leg_length(heads, hip, upleg, leg, foot, toe):
    """Standing leg reach measured along the limb segments, unaffected by rest-pose leg splay."""
    hip_drop = heads[hip].z - heads[upleg].z
    thigh = (heads[leg] - heads[upleg]).length
    shin = (heads[foot] - heads[leg]).length
    ankle_drop = max(0.0, heads[foot].z - heads[toe].z)
    return hip_drop + thigh + shin + ankle_drop


def scale_actor(source, cleaned, model):
    src_heads = mixamo.world_heads(cleaned)
    dst_heads = mixamo.world_heads(model)
    actor = 0.5 * (
        limb_leg_length(src_heads, "Hips", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase") +
        limb_leg_length(src_heads, "Hips", "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"))
    character = 0.5 * (
        limb_leg_length(dst_heads, "mixamorig:Hips", "mixamorig:LeftUpLeg",
                        "mixamorig:LeftLeg", "mixamorig:LeftFoot", "mixamorig:LeftToeBase") +
        limb_leg_length(dst_heads, "mixamorig:Hips", "mixamorig:RightUpLeg",
                        "mixamorig:RightLeg", "mixamorig:RightFoot", "mixamorig:RightToeBase"))
    factor = character / actor
    for obj in (source, cleaned):
        obj.scale = (factor, factor, factor)
    bpy.context.view_layer.update()
    log("actor standing leg {:.3f} m, Y Bot {:.3f} m: actor scaled by {:.4f}".format(
        actor, character, factor))
    return factor


def calibrated_rest_from_source(cleaned, model):
    src_heads = mixamo.world_heads(cleaned)
    dst_heads = mixamo.world_heads(model)
    map_dict = dict(BONE_MAP)
    rest = {}
    for src_name, dst_name in BONE_MAP:
        rotation = (model.matrix_world @ model.data.bones[dst_name].matrix_local).to_3x3().normalized()
        src_child = LIMB_CHILDREN.get(src_name)
        if src_child is not None:
            dst_child = map_dict[src_child]
            have = dst_heads[dst_child] - dst_heads[dst_name]
            want = src_heads[src_child] - src_heads[src_name]
            swing = have.rotation_difference(want)
            rotation = swing.to_matrix() @ rotation
            log("  {:<14} swung {:5.2f} deg".format(src_name, math.degrees(swing.angle)))
        rest[src_name] = rotation
    return rest


def build_live_rig(cleaned, model, rest):
    to_cleaned = cleaned.matrix_world.inverted()
    rotation_to_cleaned = cleaned.matrix_world.to_3x3().normalized().inverted()
    model_heads = mixamo.world_heads(model)

    activate(cleaned)
    bpy.ops.object.mode_set(mode="EDIT")
    bones = cleaned.data.edit_bones
    collection = cleaned.data.collections.new(HELPER_COLLECTION)

    root = bones[ROOT_BONE]
    ground = bones.new(GROUND_BONE)
    ground.head = root.head.copy()
    ground.tail = (root.head.x, root.head.y + 0.2, root.head.z)
    ground.roll = 0.0
    ground.parent = root
    ground.use_connect = False
    ground.use_deform = False
    for attr in ("inherit_rotation", "use_inherit_rotation"):
        if hasattr(ground, attr):
            setattr(ground, attr, False)
    collection.assign(ground)

    for src_name, dst_name in BONE_MAP:
        axis, roll = bpy.types.Bone.AxisRollFromMatrix(rotation_to_cleaned @ rest[src_name])
        head = to_cleaned @ model_heads[dst_name]
        length = model.data.bones[dst_name].length / cleaned.matrix_world.to_scale().x
        helper = bones.new(HELPER_PREFIX + dst_name)
        helper.head, helper.tail, helper.roll = head, head + axis * length, roll
        helper.parent = bones[src_name]
        helper.use_connect = False
        helper.use_deform = False
        collection.assign(helper)
    bpy.ops.object.mode_set(mode="OBJECT")
    collection.is_visible = False

    for src_name, dst_name in BONE_MAP:
        pose_bone = model.pose.bones[dst_name]
        rot = pose_bone.constraints.new("COPY_ROTATION")
        rot.target, rot.subtarget = cleaned, HELPER_PREFIX + dst_name
        if src_name == ROOT_BONE:
            loc = pose_bone.constraints.new("COPY_LOCATION")
            loc.target, loc.subtarget = cleaned, GROUND_BONE
    log("live rig: {} helpers plus {} on {}".format(len(BONE_MAP), GROUND_BONE, cleaned.name))


def verify_live_motion(scene, setup, tracks):
    """Checks that in motion, Y Bot's limb directions match the source actor closely."""
    if not tracks:
        return
    map_dict = dict(BONE_MAP)
    solo = tracks[0]
    for track in tracks:
        track.mute = track is not solo
    strip = solo.strips[0]
    f0, f1 = int(strip.frame_start), int(strip.frame_end)
    sample_frames = [f0 + int((f1 - f0) * i / 10) for i in range(1, 10)]

    worst_angle = 0.0
    worst_limb = ""
    for frame in sample_frames:
        scene.frame_set(frame)
        src_p = {b.name: setup.target.matrix_world @ b.head for b in setup.target.pose.bones}
        dst_p = {b.name: setup.model.matrix_world @ b.head for b in setup.model.pose.bones}
        for src_bone, src_child in LIMB_CHILDREN.items():
            dst_bone, dst_child = map_dict[src_bone], map_dict[src_child]
            v_src = src_p[src_child] - src_p[src_bone]
            v_dst = dst_p[dst_child] - dst_p[dst_bone]
            err = math.degrees(v_src.angle(v_dst))
            if err > worst_angle:
                worst_angle = err
                worst_limb = "{}@f{}".format(src_bone, frame)

    log("live motion check over {} frames of {}: worst limb dir error {:.2f} deg ({})".format(
        len(sample_frames), solo.name, worst_angle, worst_limb))
    if worst_angle > MAX_LIVE_LIMB_ERROR_DEGREES:
        raise SetupError("Live limb direction error too high: {:.2f} deg at {}".format(
            worst_angle, worst_limb))

    # Also verify forward travel aligns with facing on a forward walking clip.
    walk_track = next((t for t in tracks if "walk_000_000" in t.name), solo)
    for track in tracks:
        track.mute = track is not walk_track
    wstrip = walk_track.strips[0]
    wf0, wf1 = int(wstrip.frame_start), int(wstrip.frame_end)
    dots = []
    prev_pos = None
    for frame in range(wf0, min(wf1, wf0 + 300), 3):
        scene.frame_set(frame)
        hips = ground_plane(setup.model.matrix_world @ setup.model.pose.bones["mixamorig:Hips"].head)
        lfoot = ground_plane(setup.model.matrix_world @ setup.model.pose.bones["mixamorig:LeftFoot"].head)
        rfoot = ground_plane(setup.model.matrix_world @ setup.model.pose.bones["mixamorig:RightFoot"].head)
        ltoe = ground_plane(setup.model.matrix_world @ setup.model.pose.bones["mixamorig:LeftToeBase"].head)
        rtoe = ground_plane(setup.model.matrix_world @ setup.model.pose.bones["mixamorig:RightToeBase"].head)
        facing = ltoe + rtoe - lfoot - rfoot
        if prev_pos is not None and facing.length > 1e-4:
            disp = hips - prev_pos
            if disp.length > 0.02:
                dots.append(disp.normalized().dot(facing.normalized()))
        prev_pos = hips
    mean_dot = sum(dots) / len(dots) if dots else 0.0
    log("forward travel alignment on {} ({} steps): mean dot = {:.3f}".format(
        walk_track.name, len(dots), mean_dot))
    if mean_dot < 0.5:
        raise SetupError("Character is not travelling in the direction it faces (dot={:.3f}).".format(mean_dot))


def compose(args):
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene

    bvh = resolve(args.bvh)
    frame_time = read_bvh_frame_time(bvh)
    expected = 1.0 / args.fps
    if abs(frame_time - expected) > 1e-4:
        raise SetupError("BVH is {:.1f} Hz, expected {} Hz.".format(1.0 / frame_time, args.fps))
    scene.render.fps = args.fps
    scene.render.fps_base = 1.0
    scene.frame_start = 1

    model = mixamo.import_model(resolve(args.model_fbx))
    source = import_source(bvh, model)
    cleaned = duplicate_cleaned(source)
    drop_existing_actions()
    mixamo.key_rest_track(model)

    factor = scale_actor(source, cleaned, model)
    rest = calibrated_rest_from_source(cleaned, model)
    build_live_rig(cleaned, model, rest)

    setup_stub = batch.Setup(source, cleaned, model, [(s, d, "", False) for s, d in BONE_MAP])
    rows = [(s, d) for s, d in BONE_MAP]
    tracks = mixamo.park_clips(setup_stub, rows, [resolve(c) for c in args.clips], keep_position=False)
    mixamo.ground_on_clips(scene, setup_stub, model, tracks, factor)
    verify_live_motion(scene, setup_stub, tracks)
    mixamo.frame_preview(scene, setup_stub, tracks)

    out = resolve(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out)
    log("wrote " + out)
    return out


def verify(path):
    bpy.ops.wm.open_mainfile(filepath=path)
    scene = bpy.context.scene
    setup = direct.resolve_setup(scene)
    batch.order_rest_take_first(setup)
    if setup.model.get(batch.ADD_LEAF_BONES_PROPERTY, True):
        raise SetupError("Model would export with extra leaf bones.")
    if any(abs(s - 1.0) > 1e-6 for s in setup.model.scale):
        raise SetupError("Model carries non-unit scale.")
    log('verified: source "{}" -> bridge "{}" -> model "{}", {} mapped bones, {:g} fps'.format(
        setup.source.name, setup.target.name, setup.model.name,
        len(setup.bone_map), scene.render.fps / scene.render.fps_base))


def main():
    args = parse_args(sys.argv)
    out = resolve(args.out)
    if os.path.exists(out) and not args.force:
        raise SetupError("{} already exists. Pass --force to replace it.".format(out))
    verify(compose(args))
    log("done")


if __name__ == "__main__":
    try:
        main()
    except SetupError as error:
        log("ERROR: " + str(error))
        sys.exit(1)
