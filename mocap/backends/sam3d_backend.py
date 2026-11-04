"""Pro backend: Meta SAM 3D Body (MHR) run in batch over tracked person boxes.

Produces 70 3D keypoints (body + 40 finger joints + feet) AND the MHR mesh /
joint coords directly in camera coordinates (`pred_keypoints_3d + pred_cam_t`).
"""
from __future__ import annotations

import sys

import numpy as np

from ..config import SAM3D_DIR, THIRD_PARTY, pick_device
from ..skeleton import FINGERS, LM
from . import Intrinsics, empty_landmarks

# Ensure local sam_3d_body is importable
_SAM_REPO = THIRD_PARTY / "sam-3d-body"
if str(_SAM_REPO) not in sys.path:
    sys.path.insert(0, str(_SAM_REPO))

# mhr70 index -> our landmark name
MHR70_MAP = {
    0: "nose", 1: "left_eye", 2: "right_eye", 3: "left_ear", 4: "right_ear",
    5: "left_shoulder", 6: "right_shoulder", 7: "left_elbow", 8: "right_elbow",
    9: "left_hip", 10: "right_hip", 11: "left_knee", 12: "right_knee",
    13: "left_ankle", 14: "right_ankle",
    15: "left_big_toe", 16: "left_small_toe", 17: "left_heel",
    18: "right_big_toe", 19: "right_small_toe", 20: "right_heel",
    41: "right_wrist", 62: "left_wrist",
}
# right hand 21..40, left hand 42..61: in mhr70 order is tip, first_joint, second_joint, third_joint
# (tip = distal=4, third_joint = proximal/MCP=1)
for _side, _base in (("right", 21), ("left", 42)):
    for _fi, _f in enumerate(FINGERS):
        b = _base + _fi * 4
        MHR70_MAP[b + 0] = f"{_side}_{_f.lower()}4"  # tip
        MHR70_MAP[b + 1] = f"{_side}_{_f.lower()}3"
        MHR70_MAP[b + 2] = f"{_side}_{_f.lower()}2"
        MHR70_MAP[b + 3] = f"{_side}_{_f.lower()}1"  # MCP

_MHR_IDX = np.array(list(MHR70_MAP.keys()))
_OUR_IDX = np.array([LM[n] for n in MHR70_MAP.values()])


class SAM3DBodyBackend:
    name = "pro"

    def __init__(self, model_dir=SAM3D_DIR, device: str = "auto", inference_type: str = "full"):
        import torch
        from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body

        dev = pick_device(device)
        ckpt = str(model_dir / "model.ckpt")
        mhr = str(model_dir / "assets" / "mhr_model.pt")
        model, cfg = load_sam_3d_body(ckpt, device=dev, mhr_path=mhr)
        self.estimator = SAM3DBodyEstimator(model, cfg)
        self.inference_type = inference_type
        self.torch = torch

    def process_frame(self, frame_rgb: np.ndarray, boxes: dict[int, np.ndarray],
                      K: Intrinsics, kps2d: dict[int, np.ndarray | None] | None = None):
        if not boxes:
            return {}
        H, W = frame_rgb.shape[:2]
        pids = list(boxes.keys())
        bmat = np.stack([boxes[p] for p in pids], 0).astype(np.float32)
        cam_int = self.torch.from_numpy(K.K())[None]
        outs = self.estimator.process_one_image(
            frame_rgb, bboxes=bmat, cam_int=cam_int,
            use_mask=False, inference_type=self.inference_type,
        )
        res = {}
        for pid, o in zip(pids, outs):
            L, conf = empty_landmarks()
            kp = o["pred_keypoints_3d"] + o["pred_cam_t"][None, :]
            kp2d = o["pred_keypoints_2d"]
            inside = (kp2d[:, 0] >= -0.05 * W) & (kp2d[:, 0] <= 1.05 * W) & \
                     (kp2d[:, 1] >= -0.05 * H) & (kp2d[:, 1] <= 1.05 * H)
            c = np.where(inside, 0.95, 0.25).astype(np.float32)
            L[_OUR_IDX] = kp[_MHR_IDX]
            conf[_OUR_IDX] = c[_MHR_IDX]
            res[pid] = (L, conf)
        return res

    def close(self):
        pass
