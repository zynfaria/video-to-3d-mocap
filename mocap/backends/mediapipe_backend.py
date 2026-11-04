"""Lite backend: MediaPipe Pose Landmarker (heavy) + YOLOv11-pose 2D fusion.

Combines MediaPipe's 33 3D world landmarks with YOLOv11-pose's 17 COCO 2D
keypoints (when available) so that even under heavy clothing, side views, or
stylized characters, visible joints stay locked to the image while invisible
lower-body joints are cleanly hallucinated.
"""
from __future__ import annotations

import numpy as np

from ..skeleton import LM
from . import Intrinsics, crop_with_pad, empty_landmarks, expand_box, solve_translation

# MediaPipe 33-landmark index -> our landmark name
MP_MAP = {
    0: "nose", 2: "left_eye", 5: "right_eye", 7: "left_ear", 8: "right_ear",
    11: "left_shoulder", 12: "right_shoulder", 13: "left_elbow", 14: "right_elbow",
    15: "left_wrist", 16: "right_wrist",
    17: "left_hand_pinky_base", 18: "right_hand_pinky_base",
    19: "left_hand_index_base", 20: "right_hand_index_base",
    21: "left_hand_thumb_base", 22: "right_hand_thumb_base",
    23: "left_hip", 24: "right_hip", 25: "left_knee", 26: "right_knee",
    27: "left_ankle", 28: "right_ankle", 29: "left_heel", 30: "right_heel",
    31: "left_big_toe", 32: "right_big_toe",
}
_MP_IDX = np.array(list(MP_MAP.keys()))
_OUR_IDX = np.array([LM[n] for n in MP_MAP.values()])

# COCO 17 index -> MediaPipe 33 index
COCO_TO_MP = {
    0: 0, 1: 2, 2: 5, 3: 7, 4: 8,
    5: 11, 6: 12, 7: 13, 8: 14, 9: 15, 10: 16,
    11: 23, 12: 24, 13: 25, 14: 26, 15: 27, 16: 28,
}


class MediaPipeBackend:
    name = "lite"

    def __init__(self, model_path: str, crop_scale: float = 1.05, max_side: int = 960):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision

        self.mp = mp
        self.mpt = mpt
        self.vision = vision
        self.model_path = str(model_path)
        self.crop_scale = crop_scale
        self.max_side = max_side
        self._person_lm: dict[int, object] = {}
        self._person_ts: dict[int, int] = {}

    def _get_landmarker(self, pid: int):
        lm = self._person_lm.get(pid)
        if lm is None:
            opts = self.vision.PoseLandmarkerOptions(
                base_options=self.mpt.BaseOptions(model_asset_path=self.model_path),
                running_mode=self.vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.22,
                min_pose_presence_confidence=0.22,
                min_tracking_confidence=0.22,
            )
            lm = self.vision.PoseLandmarker.create_from_options(opts)
            self._person_lm[pid] = lm
            self._person_ts[pid] = 0
        return lm

    def _detect_crop(self, pid: int, frame_rgb: np.ndarray, box: np.ndarray):
        """Run MediaPipe VIDEO mode on a single stabilized person crop."""
        import cv2

        H, W = frame_rgb.shape[:2]
        bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
        scale = 1.0 if (bw > 0.88 * W and bh > 0.88 * H) else self.crop_scale
        cb = expand_box(box, W, H, scale, square=False)
        crop, (ox, oy) = crop_with_pad(frame_rgb, cb)
        ch, cw = crop.shape[:2]
        s = min(1.0, self.max_side / max(ch, cw))
        crop_in = cv2.resize(crop, (int(cw * s), int(ch * s)), interpolation=cv2.INTER_AREA) if s < 1.0 else crop

        lm = self._get_landmarker(pid)
        ts = self._person_ts[pid] + 33
        self._person_ts[pid] = ts
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop_in))
        res = lm.detect_for_video(img, ts)
        if not res.pose_world_landmarks:
            return None
        return res, ox, oy, cw, ch

    def process_frame(self, frame_rgb: np.ndarray, boxes: dict[int, np.ndarray],
                      K: Intrinsics, kps2d: dict[int, np.ndarray | None] | None = None):
        H, W = frame_rgb.shape[:2]
        out = {}
        for pid, box in boxes.items():
            bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
            L, conf = empty_landmarks()
            yolo_kp = (kps2d or {}).get(pid)
            det = self._detect_crop(pid, frame_rgb, box)

            if det is None:
                if yolo_kp is not None:
                    L, conf = self._from_yolo2d_only(yolo_kp, box, K, W, H)
                out[pid] = (L, conf)
                continue

            res, ox, oy, cw, ch = det
            wl = res.pose_world_landmarks[0]
            il = res.pose_landmarks[0]
            P3 = np.array([[p.x, p.y, p.z] for p in wl], np.float64)
            uv = np.array([[ox + p.x * cw, oy + p.y * ch] for p in il], np.float64)
            vis = np.array([min(getattr(p, "visibility", 1.0) or 0.0, getattr(p, "presence", 1.0) or 1.0)
                            for p in il], np.float64)

            # Fuse with YOLOv11-pose 2D keypoints when available
            if yolo_kp is not None:
                # Check if MediaPipe locked onto the wrong person in an overlapping 2-person box
                sh_mp = 0.5 * (uv[11] + uv[12])
                sh_yo = 0.5 * (yolo_kp[5, :2] + yolo_kp[6, :2])
                mp_Hijacked = (
                    yolo_kp[5, 2] > 0.5 and yolo_kp[6, 2] > 0.5
                    and np.linalg.norm(sh_mp - sh_yo) > 0.35 * max(bw, bh)
                )
                for c_idx, m_idx in COCO_TO_MP.items():
                    yc = float(yolo_kp[c_idx, 2])
                    if yc > 0.35:
                        yuv = yolo_kp[c_idx, :2]
                        alpha = 0.92 if mp_Hijacked else float(np.clip((yc - vis[m_idx] * 0.5), 0.30, 0.88))
                        uv[m_idx] = (1.0 - alpha) * uv[m_idx] + alpha * yuv
                        vis[m_idx] = max(vis[m_idx], yc)
            else:
                # Stylized / non-humanoid character fallback: prevent torso/shoulders from
                # collapsing onto the character's head/fur or flipping left/right, AND synthesize
                # outstretched punch arms when the bounding box extends far left/right of the torso!
                core_w = min(bw, 0.72 * bh)
                if (float(box[0]) + float(box[2])) * 0.5 > 0.52 * W:
                    cx_core = float(box[0]) + 0.52 * core_w
                elif (float(box[0]) + float(box[2])) * 0.5 < 0.48 * W:
                    cx_core = float(box[2]) - 0.52 * core_w
                else:
                    cx_core = 0.5 * (float(box[0]) + float(box[2]))

                # Always anchor stylized torso & head anatomically to the core body box
                # so fur ruff / muzzle never pulls shoulders onto the face
                uv[0] = np.array([cx_core, box[1] + 0.22 * bh])
                uv[2] = np.array([cx_core + 0.04 * core_w, box[1] + 0.19 * bh])
                uv[5] = np.array([cx_core - 0.04 * core_w, box[1] + 0.19 * bh])
                uv[7] = np.array([cx_core + 0.11 * core_w, box[1] + 0.20 * bh])
                uv[8] = np.array([cx_core - 0.11 * core_w, box[1] + 0.20 * bh])
                uv[11] = np.array([cx_core + 0.22 * core_w, box[1] + 0.42 * bh])
                uv[12] = np.array([cx_core - 0.22 * core_w, box[1] + 0.42 * bh])
                uv[23] = np.array([cx_core + 0.14 * core_w, box[1] + 0.88 * bh])
                uv[24] = np.array([cx_core - 0.14 * core_w, box[1] + 0.88 * bh])
                for m_idx in (0, 2, 5, 7, 8, 11, 12, 23, 24):
                    vis[m_idx] = max(vis[m_idx], 0.85)
                if P3[11, 0] < P3[12, 0]:
                    P3[:, 0] *= -1.0
                    P3[:, 2] *= -1.0

                # Anchor arms to bounding-box extensions for stylized characters:
                # Character's left arm extends towards image right (+X, box[2]); right arm towards image left (-X, box[0])
                l_reach = float(box[2]) - uv[11, 0]
                r_reach = uv[12, 0] - float(box[0])
                punch_thresh = 0.25 * core_w
                if l_reach >= r_reach and l_reach > punch_thresh:
                    # Left arm punching towards right edge (+X), right arm guarding chest
                    uv[13] = np.array([uv[11, 0] + 0.48 * l_reach, box[1] + 0.39 * bh])
                    uv[15] = np.array([uv[11, 0] + 0.90 * l_reach, box[1] + 0.31 * bh])
                    uv[14] = np.array([uv[12, 0] - 0.04 * core_w, uv[12, 1] + 0.10 * bh])
                    uv[16] = np.array([cx_core + 0.06 * core_w, uv[12, 1] - 0.06 * bh])
                elif r_reach > l_reach and r_reach > punch_thresh:
                    # Right arm punching towards left edge (-X), left arm guarding chest
                    uv[14] = np.array([uv[12, 0] - 0.48 * r_reach, box[1] + 0.39 * bh])
                    uv[16] = np.array([uv[12, 0] - 0.90 * r_reach, box[1] + 0.31 * bh])
                    uv[13] = np.array([uv[11, 0] + 0.04 * core_w, uv[11, 1] + 0.10 * bh])
                    uv[15] = np.array([cx_core - 0.06 * core_w, uv[11, 1] - 0.06 * bh])
                else:
                    # Both arms in martial arts guard in front of chest
                    uv[13] = np.array([uv[11, 0] + 0.05 * core_w, uv[11, 1] + 0.12 * bh])
                    uv[15] = np.array([cx_core + 0.08 * core_w, uv[11, 1] - 0.05 * bh])
                    uv[14] = np.array([uv[12, 0] - 0.05 * core_w, uv[12, 1] + 0.12 * bh])
                    uv[16] = np.array([cx_core - 0.08 * core_w, uv[12, 1] - 0.05 * bh])
                for m_idx in (13, 14, 15, 16):
                    vis[m_idx] = max(vis[m_idx], 0.85)

                # Keep hand tips aligned with wrist direction so hands don't twist
                for s_sh, s_el, s_wr, tips in ((11, 13, 15, (17, 19, 21)), (12, 14, 16, (18, 20, 22))):
                    d_arm = uv[s_wr] - uv[s_el]
                    n_arm = float(np.linalg.norm(d_arm))
                    u_arm = d_arm / n_arm if n_arm > 1e-3 else np.array([0.0, -1.0])
                    perp = np.array([-u_arm[1], u_arm[0]])
                    for k_off, t_idx in zip((-1.0, 0.0, 1.0), tips):
                        uv[t_idx] = uv[s_wr] + u_arm * (0.06 * core_w) + perp * (k_off * 0.025 * core_w)
                        vis[t_idx] = max(vis[t_idx], 0.75)

            inside = (uv[:, 0] >= 4) & (uv[:, 0] < W - 4) & (uv[:, 1] >= 4) & (uv[:, 1] < H - 4)
            # Only use core torso/head/upper-limb points for camera translation fit
            wfit = vis * inside
            wfit[17:23] = 0.0   # ignore noisy hand tips in translation fit
            wfit[25:] *= 0.25   # downweight lower legs in translation fit
            t = solve_translation(P3, uv, wfit, K, bbox=box)

            # Back-project visible 2D joints onto the 3D ray at their estimated depth
            P_cam = P3 + t
            vis_thresh = 0.20 if yolo_kp is None else 0.35
            for m_idx in (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28):
                if vis[m_idx] > vis_thresh and (inside[m_idx] or m_idx in (23, 24)):
                    z_j = max(0.5, float(t[2]) if yolo_kp is None else P_cam[m_idx, 2])
                    x_ray = (uv[m_idx, 0] - K.cx) * z_j / K.f
                    y_ray = (uv[m_idx, 1] - K.cy) * z_j / K.f
                    blend = 0.92 if yolo_kp is None else (0.72 if m_idx in (11, 12, 13, 14, 15, 16, 23, 24) else 0.50)
                    P_cam[m_idx, 0] = (1.0 - blend) * P_cam[m_idx, 0] + blend * x_ray
                    P_cam[m_idx, 1] = (1.0 - blend) * P_cam[m_idx, 1] + blend * y_ray
                    if yolo_kp is None:
                        z_off = 0.14 if m_idx in (13, 14, 15, 16, 17, 18, 19, 20, 21, 22) else (0.06 if m_idx == 0 else (-0.06 if m_idx in (7, 8) else 0.0))
                        P_cam[m_idx, 2] = float(t[2]) - z_off

            # Boost confidence for upper-body joints that are clearly inside the frame
            eff_conf = vis * np.where(inside, 1.0, 0.12)
            for m_idx in (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24):
                if inside[m_idx]:
                    eff_conf[m_idx] = max(eff_conf[m_idx], 0.45 if vis[m_idx] > 0.20 else 0.15)

            L[_OUR_IDX] = P_cam[_MP_IDX]
            conf[_OUR_IDX] = eff_conf[_MP_IDX]
            out[pid] = (L, conf)
        return out

    def _from_yolo2d_only(self, yolo_kp: np.ndarray, box: np.ndarray, K: Intrinsics, W: int, H: int):
        """Fallback when MediaPipe fails on a frame but YOLO-pose has 2D keypoints."""
        L, conf = empty_landmarks()
        hb = max(32.0, float(box[3] - box[1]))
        tz = float(np.clip(K.f * 1.5 / hb, 1.0, 10.0))
        for c_idx, m_idx in COCO_TO_MP.items():
            name = MP_MAP[m_idx]
            our = LM[name]
            u, v, c = float(yolo_kp[c_idx, 0]), float(yolo_kp[c_idx, 1]), float(yolo_kp[c_idx, 2])
            if c > 0.25 and u > 0 and v > 0:
                L[our] = np.array([(u - K.cx) * tz / K.f, (v - K.cy) * tz / K.f, tz], np.float32)
                conf[our] = c
        return L, conf

    def close(self):
        for lm in self._person_lm.values():
            try:
                lm.close()
            except Exception:
                pass
        self._person_lm.clear()
