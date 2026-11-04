"""BVH writer, motion.json writer (for the Three.js viewer), and headless
Blender exporter (FBX + .blend with articulated mannequin mesh)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .config import BLENDER_SCRIPTS, find_blender
from .skeleton import BONES, CHILDREN, IS_END, JOINT_NAMES, NUM_J, PARENTS, SkeletonAnim

PERSON_COLORS = [
    "#4f9cff", "#ff6b6b", "#51cf66", "#fcc419",
    "#cc5de8", "#22b8cf", "#ff922b", "#f06595",
]


def write_bvh(anim: SkeletonAnim, path: Path, total_frames: int | None = None, scale: float = 100.0):
    """Write standard BVH (Y-up, ZXY Euler, centimeters by default).

    If `total_frames` is given, pads the animation before `anim.frame_start` and
    after `anim.frame_start + anim.num_frames` by holding the first/last pose so
    every person's BVH lines up with frame 0 of the source video.
    """
    T0 = anim.num_frames
    start = anim.frame_start if total_frames is not None else 0
    T = max(total_frames or T0, start + T0)

    # Active (non-leaf) joints in DFS order
    order: list[int] = []

    def emit_joint(j: int, indent: int, lines: list[str]):
        pad = "  " * indent
        name = JOINT_NAMES[j]
        off = anim.offsets[j] * scale
        if IS_END[j]:
            lines.append(f"{pad}End Site")
            lines.append(f"{pad}{{")
            lines.append(f"{pad}  OFFSET {off[0]:.5f} {off[1]:.5f} {off[2]:.5f}")
            lines.append(f"{pad}}}")
            return
        head = "ROOT" if j == 0 else "JOINT"
        lines.append(f"{pad}{head} {name}")
        lines.append(f"{pad}{{")
        lines.append(f"{pad}  OFFSET {off[0]:.5f} {off[1]:.5f} {off[2]:.5f}")
        if j == 0:
            lines.append(f"{pad}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation")
        else:
            lines.append(f"{pad}  CHANNELS 3 Zrotation Xrotation Yrotation")
        order.append(j)
        for c in CHILDREN[j]:
            emit_joint(c, indent + 1, lines)
        lines.append(f"{pad}}}")

    lines = ["HIERARCHY"]
    emit_joint(0, 0, lines)
    lines.append("MOTION")
    lines.append(f"Frames: {T}")
    lines.append(f"Frame Time: {1.0 / anim.fps:.6f}")

    # Intrinsic ZXY Euler = R_Z * R_X * R_Y -> scipy 'ZXY' (uppercase = intrinsic)
    eulers = np.zeros((T0, len(order), 3))
    for k, j in enumerate(order):
        eulers[:, k] = Rotation.from_matrix(anim.local_rots[:, j]).as_euler("ZXY", degrees=True)
    roots = anim.root_pos * scale

    for f in range(T):
        t = int(np.clip(f - start, 0, T0 - 1))
        r = roots[t]
        vals = [f"{r[0]:.4f}", f"{r[1]:.4f}", f"{r[2]:.4f}"]
        ev = eulers[t].reshape(-1)
        vals += [f"{v:.4f}" for v in ev]
        lines.append(" ".join(vals))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_person_npz(anim: SkeletonAnim, path: Path, total_frames: int):
    P, G = anim.fk()
    np.savez_compressed(
        path,
        joint_names=np.array(JOINT_NAMES),
        parents=np.array(PARENTS, np.int32),
        offsets=anim.offsets.astype(np.float32),
        local_rots=anim.local_rots.astype(np.float32),
        root_pos=anim.root_pos.astype(np.float32),
        world_pos=P.astype(np.float32),
        world_rots=G.astype(np.float32),
        frame_start=np.int32(anim.frame_start),
        total_frames=np.int32(total_frames),
        fps=np.float32(anim.fps),
    )


def write_viewer_json(anims: list[SkeletonAnim], path: Path, total_frames: int, fps: float):
    """Compact JSON consumed by the browser 3D mannequin viewer."""
    persons = []
    for i, a in enumerate(anims):
        P, G = a.fk()
        # Quaternions (xyzw) for every joint for oriented limb capsules in Three.js
        T = a.num_frames
        quats = Rotation.from_matrix(G.reshape(-1, 3, 3)).as_quat().reshape(T, NUM_J, 4)
        persons.append({
            "id": i + 1,
            "name": f"Person_{i+1:02d}",
            "color": PERSON_COLORS[i % len(PERSON_COLORS)],
            "frame_start": int(a.frame_start),
            "num_frames": int(T),
            "offsets": np.round(a.offsets, 4).tolist(),
            "pos": np.round(P, 4).tolist(),
            "quat": np.round(quats, 4).tolist(),
        })
    payload = {
        "fps": float(fps),
        "total_frames": int(total_frames),
        "joint_names": JOINT_NAMES,
        "parents": PARENTS,
        "bones": BONES,
        "persons": persons,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def export_with_blender(npz_paths: list[Path], out_dir: Path) -> dict:
    """Invoke Blender headlessly to build rigged mannequin FBX (one per person +
    combined scene) and a `.blend` file."""
    blender = find_blender()
    if not blender:
        return {"ok": False, "reason": "Blender not found"}
    script = BLENDER_SCRIPTS / "build_mannequin_fbx.py"
    cmd = [
        blender, "--background", "--factory-startup",
        "--python", str(script), "--",
        "--out-dir", str(out_dir),
        *[str(p) for p in npz_paths],
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {"ok": False, "reason": proc.stderr[-800:] or proc.stdout[-800:]}
    return {
        "ok": True,
        "fbx": sorted(str(p) for p in out_dir.glob("*.fbx") if not p.name.startswith("._")),
        "blend": str(out_dir / "scene_all_persons.blend"),
    }
