"""2D overlay renderer: draws tracked bounding boxes, person IDs, and the
solved full-body 3D skeleton (including synthesized legs on half-body shots)
projected onto the original video."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .backends import Intrinsics
from .skeleton import BONES, SkeletonAnim
from .temporal import world_to_cam

# BGR palette matching exporters.PERSON_COLORS
PALETTE_BGR = [
    (255, 156, 79), (107, 107, 255), (102, 207, 81), (25, 196, 252),
    (232, 93, 204), (207, 184, 34), (43, 146, 255), (149, 101, 240),
]


def draw_person_skeleton(img: np.ndarray, P_cam: np.ndarray, K: Intrinsics,
                         color_bgr: tuple[int, int, int], label: str | None = None):
    uv = K.project(P_cam)
    H, W = img.shape[:2]
    t = max(2, int(round(min(H, W) / 360)))
    for a, b in BONES:
        if P_cam[a, 2] <= 0.1 or P_cam[b, 2] <= 0.1:
            continue
        p1 = (int(round(uv[a, 0])), int(round(uv[a, 1])))
        p2 = (int(round(uv[b, 0])), int(round(uv[b, 1])))
        # dashed / lighter style when a bone is outside the original camera frame (hallucinated lower body)
        outside = not (0 <= p1[0] < W and 0 <= p1[1] < H and 0 <= p2[0] < W and 0 <= p2[1] < H)
        col = tuple(int(c * 0.65 + 80) for c in color_bgr) if outside else color_bgr
        cv2.line(img, p1, p2, col, max(1, t - (1 if outside else 0)), cv2.LINE_AA)
    for j in range(uv.shape[0]):
        if P_cam[j, 2] <= 0.1:
            continue
        p = (int(round(uv[j, 0])), int(round(uv[j, 1])))
        if 0 <= p[0] < W and 0 <= p[1] < H:
            cv2.circle(img, p, max(2, t), (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, p, max(1, t - 1), color_bgr, -1, cv2.LINE_AA)
    if label:
        head = uv[5]  # Head
        x = int(np.clip(head[0] - 30, 6, W - 120))
        y = int(np.clip(head[1] - 18, 22, H - 10))
        cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_bgr, 1, cv2.LINE_AA)


def write_mp4(frames_bgr: list[np.ndarray], out_path: Path, fps: float):
    """Encode a list of BGR frames into a browser-compatible H.264 MP4 via bundled ffmpeg."""
    import subprocess
    import imageio_ffmpeg

    if not frames_bgr:
        return
    H, W = frames_bgr[0].shape[:2]
    # H.264 yuv420p requires even dimensions
    W2, H2 = W - (W % 2), H - (H % 2)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{W2}x{H2}", "-r", f"{fps:.4f}",
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "fast", "-crf", "20", "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for f in frames_bgr:
        if f.shape[0] != H2 or f.shape[1] != W2:
            f = f[:H2, :W2]
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    proc.wait()


def render_overlay_video(frames_bgr: list[np.ndarray], anims: list[SkeletonAnim],
                         world_delta: np.ndarray, K: Intrinsics, out_path: Path, fps: float):
    fk_all = [a.fk()[0] for a in anims]
    out_frames = []
    for fidx, frame in enumerate(frames_bgr):
        canvas = frame.copy()
        for i, (a, Pw) in enumerate(zip(anims, fk_all)):
            t = fidx - a.frame_start
            if 0 <= t < a.num_frames:
                P_cam = world_to_cam(Pw[t] - world_delta)
                draw_person_skeleton(canvas, P_cam, K, PALETTE_BGR[i % len(PALETTE_BGR)], f"P{i+1}")
        out_frames.append(canvas)
    write_mp4(out_frames, out_path, fps)
