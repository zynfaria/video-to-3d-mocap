"""End-to-end multi-person video-to-mocap pipeline."""
from __future__ import annotations

import shutil
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .backends import Intrinsics, empty_landmarks
from .config import MEDIAPIPE_POSE_TASK, YOLO_POSE_WEIGHTS, YOLO_WEIGHTS, pick_device, sam3d_available
from .exporters import export_with_blender, save_person_npz, write_bvh, write_viewer_json
from .skeleton import NUM_LM
from .temporal import align_and_ground_scene, build_person_anim
from .tracking import PersonTracker, postprocess_tracks, smooth_track_boxes
from .visualize import render_overlay_video


@dataclass
class MocapConfig:
    backend: str = "auto"          # "auto" | "pro" (SAM 3D Body) | "lite" (MediaPipe)
    max_persons: int = 0           # 0 = unlimited
    smooth: float = 1.0            # temporal smoothing strength (0.3 .. 2.5)
    target_fps: float = 30.0       # max processing fps (0 = original video fps)
    max_frames: int = 0            # 0 = full video
    det_conf: float = 0.35
    export_blender: bool = True    # build rigged mannequin FBX + .blend via Blender
    device: str = "auto"


def _load_backend(name: str, device: str):
    if name == "auto":
        name = "pro" if sam3d_available() else "lite"
    if name == "pro":
        if not sam3d_available():
            raise RuntimeError(
                "SAM 3D Body weights not found in `models/sam-3d-body-dinov3`. "
                "Run `.venv/bin/python scripts/download_models.py --sam3d` or switch backend to `lite`."
            )
        from .backends.sam3d_backend import SAM3DBodyBackend

        return SAM3DBodyBackend(device=device)
    from .backends.mediapipe_backend import MediaPipeBackend

    return MediaPipeBackend(str(MEDIAPIPE_POSE_TASK))


def read_video_frames(video_path: Path, target_fps: float = 30.0, max_frames: int = 0):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = 1
    if target_fps and src_fps > target_fps * 1.15:
        step = max(1, int(round(src_fps / target_fps)))
    fps = src_fps / step
    frames = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            # Cap resolution at 1280 on the long side for speed & memory
            H, W = frame.shape[:2]
            if max(H, W) > 1280:
                s = 1280.0 / max(H, W)
                frame = cv2.resize(frame, (int(round(W * s)), int(round(H * s))), interpolation=cv2.INTER_AREA)
            frames.append(frame)
            if max_frames and len(frames) >= max_frames:
                break
        idx += 1
    cap.release()
    if not frames:
        raise RuntimeError("Video contains no readable frames")
    return frames, float(fps)


ProgressFn = Callable[[float, str], None]


def run_mocap(video_path: str | Path, out_dir: str | Path,
              cfg: MocapConfig | None = None,
              progress: ProgressFn | None = None) -> dict:
    cfg = cfg or MocapConfig()
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Clean stale person_XX / scene artifacts if re-running into an existing folder
    for stale in list(out_dir.glob("person_*.*")) + list(out_dir.glob("scene_all_persons.*")):
        stale.unlink(missing_ok=True)
    t0 = time.time()

    def report(p: float, msg: str):
        if progress:
            progress(float(np.clip(p, 0.0, 1.0)), msg)

    report(0.02, "Reading video frames...")
    frames_bgr, fps = read_video_frames(video_path, cfg.target_fps, cfg.max_frames)
    T = len(frames_bgr)
    H, W = frames_bgr[0].shape[:2]
    K = Intrinsics(W, H)
    dev = pick_device(cfg.device)

    # 1. Multi-person tracking (YOLOv11-pose + stylized character fallback)
    report(0.06, f"Tracking people across {T} frames ({W}x{H} @ {fps:.1f} fps)...")
    tracker = PersonTracker(str(YOLO_WEIGHTS), pose_weights=str(YOLO_POSE_WEIGHTS),
                            device=dev, conf=cfg.det_conf)
    for f, img in enumerate(frames_bgr):
        tracker.update(f, img)
        if f % 5 == 0 or f == T - 1:
            report(0.06 + 0.22 * (f + 1) / T, f"Tracking frame {f+1}/{T}...")

    tracks = postprocess_tracks(tracker.tracks, fps=fps, num_frames=T, max_persons=cfg.max_persons)
    if not tracks:
        report(0.28, "No standard human bbox found; running stylized character detection...")
        tracker.run_stylized_fallback(frames_bgr)
        tracks = postprocess_tracks(tracker.tracks, fps=fps, num_frames=T, max_persons=cfg.max_persons)
    else:
        # Also run stylized fallback if standard human tracker only caught a tiny fraction (<18%) of the video
        best_cov = max(len(t) for t in tracks) / max(1, T)
        if best_cov < 0.18:
            report(0.28, "Sparse human track coverage; running stylized character detection...")
            tracker.run_stylized_fallback(frames_bgr)
            fb_tracks = postprocess_tracks(tracker.tracks, fps=fps, num_frames=T, max_persons=cfg.max_persons)
            if fb_tracks and max(len(t) for t in fb_tracks) > max(len(t) for t in tracks):
                tracks = fb_tracks
    if not tracks:
        from .tracking import Track

        t = Track(1, list(range(T)), [np.array([0, 0, W, H], np.float32)] * T, [1.0] * T, [None] * T)
        tracks = [t]

    N = len(tracks)
    report(0.30, f"Locked {N} person track(s). Loading 3D pose backend ({cfg.backend})...")

    # Per-frame lookup of smoothed boxes & 2D keypoints for the active tracks
    frame_boxes: list[dict[int, np.ndarray]] = [{} for _ in range(T)]
    frame_kps2d: list[dict[int, np.ndarray | None]] = [{} for _ in range(T)]
    for pid, tr in enumerate(tracks):
        b_arr, kps_list = smooth_track_boxes(tr, fps=fps)
        for t_rel in range(len(b_arr)):
            frame_boxes[tr.start + t_rel][pid] = b_arr[t_rel]
            frame_kps2d[tr.start + t_rel][pid] = kps_list[t_rel]

    # 2. 3D body estimation (+ full-body completion)
    backend = _load_backend(cfg.backend, dev)
    L_tracks = [np.full((tr.end - tr.start + 1, NUM_LM, 3), np.nan, np.float32) for tr in tracks]
    C_tracks = [np.zeros((tr.end - tr.start + 1, NUM_LM), np.float32) for tr in tracks]

    try:
        for f, img_bgr in enumerate(frames_bgr):
            boxes = frame_boxes[f]
            if boxes:
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                preds = backend.process_frame(img_rgb, boxes, K, kps2d=frame_kps2d[f])
                for pid, (L, conf) in preds.items():
                    tr = tracks[pid]
                    L_tracks[pid][f - tr.start] = L
                    C_tracks[pid][f - tr.start] = conf
            if f % 2 == 0 or f == T - 1:
                report(0.32 + 0.42 * (f + 1) / T,
                       f"Reconstructing 3D body ({backend.name}) frame {f+1}/{T} ({N} person(s))...")
    finally:
        backend.close()

    # 3. Temporal completion, skeleton solving, world grounding
    report(0.76, "Solving 3D skeleton rotations, completing occluded limbs & grounding...")
    anims = []
    for pid, tr in enumerate(tracks):
        anim = build_person_anim(L_tracks[pid], C_tracks[pid], frame_start=tr.start,
                                 fps=fps, smooth=cfg.smooth)
        anims.append(anim)
    world_delta = align_and_ground_scene(anims)

    # 4. Export BVH, NPZ, viewer JSON, overlay video, and Blender FBX/.blend
    report(0.82, "Writing BVH, NPZ, and 3D viewer data...")
    bvh_paths, npz_paths = [], []
    for i, a in enumerate(anims):
        bvh_p = out_dir / f"person_{i+1:02d}.bvh"
        npz_p = out_dir / f"person_{i+1:02d}.npz"
        write_bvh(a, bvh_p, total_frames=T)
        save_person_npz(a, npz_p, total_frames=T)
        bvh_paths.append(str(bvh_p))
        npz_paths.append(str(npz_p))

    viewer_json = out_dir / "motion.json"
    write_viewer_json(anims, viewer_json, total_frames=T, fps=fps)

    report(0.86, "Rendering 2D skeleton overlay video...")
    overlay_mp4 = out_dir / "overlay.mp4"
    render_overlay_video(frames_bgr, anims, world_delta, K, overlay_mp4, fps)

    blender_info = {"ok": False}
    if cfg.export_blender:
        report(0.91, "Building rigged mannequin FBX & Blender scene...")
        blender_info = export_with_blender([Path(p) for p in npz_paths], out_dir)

    # Bundle all export files into one convenient zip
    zip_path = out_dir / "mocap_export_all.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.iterdir()):
            if p.name.startswith("._") or p == zip_path or p.suffix in (".mp4", ".json"):
                continue
            if p.is_file():
                zf.write(p, arcname=p.name)

    elapsed = time.time() - t0
    report(1.0, f"Done! {N} person(s), {T} frames in {elapsed:.1f}s.")
    return {
        "num_persons": N,
        "num_frames": T,
        "fps": fps,
        "resolution": [W, H],
        "backend": backend.name,
        "elapsed_sec": round(elapsed, 2),
        "out_dir": str(out_dir),
        "overlay_mp4": str(overlay_mp4),
        "viewer_json": str(viewer_json),
        "bvh": bvh_paths,
        "npz": npz_paths,
        "fbx": blender_info.get("fbx", []),
        "blend": blender_info.get("blend"),
        "zip": str(zip_path),
    }
