"""Blender retargeting helper: transfers animation from an imported mocap
armature (`Person_01_Rig`) onto any target Mixamo / Rigify / custom character
armature in the current `.blend` file.

How to use inside Blender:
1. File -> Import -> FBX (`person_01.fbx`) or open `scene_all_persons.blend`
   and append/import your target character.
2. Open the Scripting workspace, load this file (`retarget_in_blender.py`),
   set `SOURCE_RIG` and `TARGET_RIG` below (or select source then Shift-select
   target in the 3D Viewport), and click Run Script.
"""
from __future__ import annotations

import bpy
from mathutils import Quaternion

# Leave empty to use selection (active = target, other selected = source)
SOURCE_RIG = "Person_01_Rig"
TARGET_RIG = ""

# Common bone name aliases across Mixamo, Rigify, UE5 Mannequin, VRM
ALIASES = {
    "Hips": ["Hips", "pelvis", "torso", "hips", "Root"],
    "Spine": ["Spine", "spine_01", "spine", "spine.001"],
    "Spine1": ["Spine1", "spine_02", "spine.002", "chest"],
    "Spine2": ["Spine2", "spine_03", "spine.003", "upper_chest", "UpperChest"],
    "Neck": ["Neck", "neck_01", "neck"],
    "Head": ["Head", "head"],
    "LeftShoulder": ["LeftShoulder", "clavicle_l", "shoulder.L", "Left_Shoulder"],
    "LeftArm": ["LeftArm", "upperarm_l", "upper_arm.L", "Left_UpperArm"],
    "LeftForeArm": ["LeftForeArm", "lowerarm_l", "forearm.L", "Left_ForeArm"],
    "LeftHand": ["LeftHand", "hand_l", "hand.L", "Left_Hand"],
    "RightShoulder": ["RightShoulder", "clavicle_r", "shoulder.R", "Right_Shoulder"],
    "RightArm": ["RightArm", "upperarm_r", "upper_arm.R", "Right_UpperArm"],
    "RightForeArm": ["RightForeArm", "lowerarm_r", "forearm.R", "Right_ForeArm"],
    "RightHand": ["RightHand", "hand_r", "hand.R", "Right_Hand"],
    "LeftUpLeg": ["LeftUpLeg", "thigh_l", "thigh.L", "Left_UpperLeg"],
    "LeftLeg": ["LeftLeg", "calf_l", "shin.L", "Left_LowerLeg"],
    "LeftFoot": ["LeftFoot", "foot_l", "foot.L", "Left_Foot"],
    "LeftToeBase": ["LeftToeBase", "ball_l", "toe.L", "Left_Toes"],
    "RightUpLeg": ["RightUpLeg", "thigh_r", "thigh.R", "Right_UpperLeg"],
    "RightLeg": ["RightLeg", "calf_r", "shin.R", "Right_LowerLeg"],
    "RightFoot": ["RightFoot", "foot_r", "foot.R", "Right_Foot"],
    "RightToeBase": ["RightToeBase", "ball_r", "toe.R", "Right_Toes"],
}


def _strip_prefix(name: str) -> str:
    return name.split(":")[-1]  # e.g. mixamorig:LeftArm -> LeftArm


def match_bones(src_arm, dst_arm) -> dict[str, str]:
    dst_lookup = {}
    for b in dst_arm.data.bones:
        dst_lookup[b.name] = b.name
        dst_lookup[_strip_prefix(b.name).lower()] = b.name
    mapping = {}
    for sb in src_arm.data.bones:
        s_clean = _strip_prefix(sb.name)
        candidates = [s_clean] + ALIASES.get(s_clean, [])
        for c in candidates:
            if c in dst_lookup:
                mapping[sb.name] = dst_lookup[c]
                break
            if c.lower() in dst_lookup:
                mapping[sb.name] = dst_lookup[c.lower()]
                break
    return mapping


def retarget(src_arm, dst_arm, bake: bool = True):
    mapping = match_bones(src_arm, dst_arm)
    if not mapping:
        raise RuntimeError("No matching bones found between source and target armatures.")
    print(f"[retarget] matched {len(mapping)} bones: {src_arm.name} -> {dst_arm.name}")

    # Rest-pose rotation offset per matched bone: R_dst_rest^-1 @ R_src_rest
    src_rest = {b.name: (src_arm.matrix_world @ b.matrix_local).to_quaternion() for b in src_arm.data.bones}
    dst_rest = {b.name: (dst_arm.matrix_world @ b.matrix_local).to_quaternion() for b in dst_arm.data.bones}
    rot_off = {s: src_rest[s].inverted() @ dst_rest[d] for s, d in mapping.items()}

    # Scale ratio for root translation from hip height
    src_h = max(0.2, src_arm.data.bones["Hips"].head_local.length)
    dst_hips_name = mapping.get("Hips")
    dst_h = max(0.2, dst_arm.data.bones[dst_hips_name].head_local.length) if dst_hips_name else src_h
    scale = dst_h / src_h

    scn = bpy.context.scene
    f0, f1 = int(scn.frame_start), int(scn.frame_end)
    for f in range(f0, f1 + 1):
        scn.frame_set(f)
        for s_name, d_name in mapping.items():
            spb = src_arm.pose.bones[s_name]
            dpb = dst_arm.pose.bones[d_name]
            q_world_src = (src_arm.matrix_world @ spb.matrix).to_quaternion()
            q_world_dst = q_world_src @ rot_off[s_name]
            # Convert world rotation into target pose bone's local space
            rest_mat = dst_arm.matrix_world @ dpb.bone.matrix_local
            if dpb.parent:
                parent_pose = dst_arm.matrix_world @ dpb.parent.matrix
                parent_rest = dst_arm.matrix_world @ dpb.parent.bone.matrix_local
                basis_parent = parent_pose @ parent_rest.inverted() @ rest_mat
            else:
                basis_parent = rest_mat
            q_local = basis_parent.to_quaternion().inverted() @ q_world_dst
            dpb.rotation_mode = "QUATERNION"
            dpb.rotation_quaternion = q_local
            dpb.keyframe_insert(data_path="rotation_quaternion", frame=f)
            if s_name == "Hips":
                dpb.location = spb.location * scale
                dpb.keyframe_insert(data_path="location", frame=f)
    print(f"[retarget] baked frames {f0}..{f1} onto {dst_arm.name}")


def main():
    src = bpy.data.objects.get(SOURCE_RIG) if SOURCE_RIG else None
    dst = bpy.data.objects.get(TARGET_RIG) if TARGET_RIG else None
    if not src or not dst:
        sel = [o for o in bpy.context.selected_objects if o.type == "ARMATURE"]
        dst = bpy.context.active_object if bpy.context.active_object in sel else (sel[-1] if sel else None)
        others = [o for o in sel if o != dst]
        src = src or (others[0] if others else None)
    if not src or not dst:
        raise RuntimeError("Select the source mocap armature and Shift-select the target character armature.")
    retarget(src, dst)


if __name__ == "__main__":
    main()
