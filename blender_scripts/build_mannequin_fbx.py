"""Headless Blender script: builds a rigged & skinned white-mannequin character
for each person's `.bvh`, exports per-person FBX, combined multi-person FBX,
and a ready-to-open `.blend` scene.

Usage:
    Blender --background --factory-startup --python build_mannequin_fbx.py -- \
        --out-dir /path/to/out person_01.npz person_02.npz ...
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

PALETTE = [
    (0.88, 0.91, 0.96, 1.0),
    (0.96, 0.86, 0.84, 1.0),
    (0.84, 0.95, 0.87, 1.0),
    (0.97, 0.93, 0.80, 1.0),
    (0.92, 0.85, 0.96, 1.0),
    (0.82, 0.94, 0.96, 1.0),
]

# Radius scale (relative to bone length) for the mannequin segments
BONE_THICKNESS = {
    "Hips": (0.55, 0.45), "Spine": (0.85, 0.80), "Spine1": (0.82, 0.85),
    "Spine2": (0.85, 0.70), "Neck": (0.38, 0.35), "Head": (0.52, 0.55),
    "LeftShoulder": (0.32, 0.30), "RightShoulder": (0.32, 0.30),
    "LeftArm": (0.20, 0.16), "RightArm": (0.20, 0.16),
    "LeftForeArm": (0.16, 0.12), "RightForeArm": (0.16, 0.12),
    "LeftHand": (0.28, 0.22), "RightHand": (0.28, 0.22),
    "LeftUpLeg": (0.23, 0.17), "RightUpLeg": (0.23, 0.17),
    "LeftLeg": (0.16, 0.11), "RightLeg": (0.16, 0.11),
    "LeftFoot": (0.24, 0.18), "RightFoot": (0.24, 0.18),
}


def _assign_group(obj, vgroup, vert_indices):
    vg = obj.vertex_groups.get(vgroup) or obj.vertex_groups.new(name=vgroup)
    vg.add(list(vert_indices), 1.0, "REPLACE")


def _add_tapered_limb(bm, head: Vector, tail: Vector, r0: float, r1: float, segs: int = 12):
    v = tail - head
    L = v.length
    if L < 1e-5:
        return []
    z = v.normalized()
    ref = Vector((1, 0, 0)) if abs(z.x) < 0.8 else Vector((0, 1, 0))
    x = z.cross(ref).normalized()
    y = z.cross(x).normalized()
    rings = [
        (0.0, r0 * 0.75), (0.08, r0), (0.5, 0.5 * (r0 + r1) * 1.04),
        (0.92, r1), (1.0, r1 * 0.75),
    ]
    verts_all = []
    ring_verts = []
    for t, r in rings:
        c = head + v * t
        rv = []
        for k in range(segs):
            ang = 2 * math.pi * k / segs
            p = c + (x * math.cos(ang) + y * math.sin(ang)) * r
            bv = bm.verts.new(p)
            rv.append(bv)
            verts_all.append(bv)
        ring_verts.append(rv)
    for a, b in zip(ring_verts[:-1], ring_verts[1:]):
        for k in range(segs):
            k2 = (k + 1) % segs
            bm.faces.new((a[k], a[k2], b[k2], b[k]))
    # end caps
    for ring, flip in ((ring_verts[0], True), (ring_verts[-1], False)):
        bm.faces.new(list(reversed(ring)) if flip else ring)
    return verts_all


def _add_uv_sphere(bm, center: Vector, rx: float, ry: float, rz: float,
                   rot: Matrix | None = None, u_segs: int = 12, v_segs: int = 8):
    mat = Matrix.Translation(center)
    if rot is not None:
        mat = mat @ rot.to_4x4()
    scale = Matrix.Diagonal((rx, ry, rz, 1.0))
    res = bmesh.ops.create_uvsphere(bm, u_segments=u_segs, v_segments=v_segs,
                                    radius=1.0, matrix=mat @ scale)
    return res["verts"]


def build_mannequin_mesh(arm_obj, name: str, color):
    """Build a single skinned mesh parented to `arm_obj` in rest pose."""
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    bm = bmesh.new()
    groups: dict[str, list[bmesh.types.BMVert]] = {}

    bones = arm_obj.data.bones
    # reference torso width from shoulders
    shoulder_span = 0.34
    if "LeftArm" in bones and "RightArm" in bones:
        shoulder_span = max(0.20, (bones["LeftArm"].head_local - bones["RightArm"].head_local).length)

    for b in bones:
        bname = b.name
        head = b.head_local.copy()
        tail = b.tail_local.copy()
        L = (tail - head).length
        if L < 1e-4:
            continue
        bverts = []
        if bname == "Head":
            mid = head + (tail - head) * 0.58
            r = max(L * 0.58, shoulder_span * 0.27)
            bverts += _add_uv_sphere(bm, mid, r * 0.82, r * 0.95, r * 1.05, u_segs=16, v_segs=12)
            # nose Visor / face direction cue (+Z in BVH becomes -Y in Blender after axis conversion)
            rot = b.matrix_local.to_3x3()
            visor_c = mid + rot @ Vector((0, L * 0.1, r * 0.78))
            bverts += _add_uv_sphere(bm, visor_c, r * 0.55, r * 0.18, r * 0.22, rot=rot, u_segs=10, v_segs=6)
        elif bname in ("Hips", "Spine", "Spine1", "Spine2"):
            w0 = shoulder_span * (0.48 if bname == "Hips" else 0.52 if bname == "Spine2" else 0.44)
            rot = b.matrix_local.to_3x3()
            mid = 0.5 * (head + tail)
            bverts += _add_uv_sphere(bm, mid, w0, L * 0.68, w0 * 0.58, rot=rot, u_segs=14, v_segs=10)
        elif "Hand" in bname and bname not in ("LeftHand", "RightHand"):
            r = max(L * 0.24, 0.006)
            bverts += _add_tapered_limb(bm, head, tail, r, r * 0.82, segs=8)
            bverts += _add_uv_sphere(bm, head, r * 1.05, r * 1.05, r * 1.05, u_segs=8, v_segs=6)
        else:
            k0, k1 = BONE_THICKNESS.get(bname, (0.18, 0.14))
            r0, r1 = max(L * k0, 0.012), max(L * k1, 0.010)
            bverts += _add_tapered_limb(bm, head, tail, r0, r1, segs=12)
            bverts += _add_uv_sphere(bm, head, r0 * 1.06, r0 * 1.06, r0 * 1.06, u_segs=10, v_segs=8)
        groups[bname] = bverts

    bm.verts.ensure_lookup_table()
    bm.normal_update()
    idx_map = {bname: [v.index for v in vs] for bname, vs in groups.items()}
    bm.to_mesh(mesh)
    bm.free()

    for poly in mesh.polygons:
        poly.use_smooth = True

    for bname, indices in idx_map.items():
        if indices:
            _assign_group(obj, bname, indices)

    obj.parent = arm_obj
    mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj

    mat = bpy.data.materials.new(name=f"{name}_Mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = 0.42
    mesh.materials.append(mat)
    return obj


def import_person(bvh_path: Path, idx: int):
    bpy.ops.import_anim.bvh(
        filepath=str(bvh_path),
        global_scale=0.01,  # BVH is in cm -> meters in Blender
        frame_start=1,
        use_fps_scale=False,
        update_scene_fps=idx == 0,
        update_scene_duration=True,
        rotate_mode="NATIVE",
        axis_forward="-Z",
        axis_up="Y",
    )
    arm = bpy.context.active_object
    arm.name = f"Person_{idx+1:02d}_Rig"
    arm.data.name = f"Person_{idx+1:02d}_Armature"
    # Build mesh in REST pose so skinning binds cleanly
    arm.data.pose_position = "REST"
    bpy.context.view_layer.update()
    mesh_obj = build_mannequin_mesh(arm, f"Person_{idx+1:02d}_Mannequin", PALETTE[idx % len(PALETTE)])
    arm.data.pose_position = "POSE"
    bpy.context.view_layer.update()
    return arm, mesh_obj


def export_fbx(filepath: Path, objects):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.export_scene.fbx(
        filepath=str(filepath),
        use_selection=True,
        object_types={"ARMATURE", "MESH"},
        add_leaf_bones=False,
        bake_anim=True,
        bake_anim_use_all_bones=True,
        bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=False,
        bake_anim_force_startend_keying=True,
        bake_anim_simplify_factor=0.0,
        mesh_smooth_type="FACE",
    )


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out_dir = Path(argv[argv.index("--out-dir") + 1])
    inputs = [Path(a) for a in argv if not a.startswith("--") and a != str(out_dir)]
    out_dir.mkdir(parents=True, exist_ok=True)

    # Clear default cube/light/camera
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    all_objs = []
    for idx, p in enumerate(inputs):
        bvh = p.with_suffix(".bvh") if p.suffix != ".bvh" else p
        arm, mesh_obj = import_person(bvh, idx)
        export_fbx(out_dir / f"person_{idx+1:02d}.fbx", [arm, mesh_obj])
        all_objs.extend([arm, mesh_obj])

    if all_objs:
        export_fbx(out_dir / "scene_all_persons.fbx", all_objs)
        bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "scene_all_persons.blend"))


if __name__ == "__main__":
    main()
