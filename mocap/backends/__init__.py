"""Pose backends: turn per-frame person boxes into 3D landmarks (camera coords).

Every backend returns, for each person box, a dict:
    L    : (NUM_LM, 3) 3D landmarks in CAMERA coords (x right, y down, z forward), meters
    conf : (NUM_LM,)   confidence 0..1 (NaN landmarks have conf 0)
"""
from __future__ import annotations

import numpy as np

from ..skeleton import LM, NUM_LM


class Intrinsics:
    def __init__(self, width: int, height: int, focal: float | None = None):
        self.w, self.h = width, height
        self.f = float(focal) if focal else float((width ** 2 + height ** 2) ** 0.5)
        self.cx, self.cy = width / 2.0, height / 2.0

    def project(self, P):
        P = np.asarray(P)
        z = np.maximum(P[..., 2], 1e-3)
        return np.stack([self.f * P[..., 0] / z + self.cx, self.f * P[..., 1] / z + self.cy], -1)

    def K(self):
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]], np.float32)


def empty_landmarks():
    return np.full((NUM_LM, 3), np.nan, np.float32), np.zeros(NUM_LM, np.float32)


def solve_translation(P3, uv, w, K: Intrinsics, bbox=None, ref_bone_3d: float = 0.45):
    """Robustly place root-centered 3D landmarks `P3` into camera space without
    depth-scale jitter.

    In a single frame, simultaneous (tx, ty, tz) least-squares is ill-conditioned
    when limbs move toward the camera or when lower-body joints are occluded.
    Instead we estimate `tz` from stable torso/bbox scale + 2D-to-3D spread, and
    then solve `(tx, ty)` in closed form given `tz`.
    """
    m = np.isfinite(P3).all(-1) & np.isfinite(uv).all(-1) & (w > 0.25)
    tz_candidates = []

    if m.sum() >= 3:
        ww = w[m] / np.maximum(w[m].sum(), 1e-6)
        c3 = (P3[m] * ww[:, None]).sum(0)
        c2 = (uv[m] * ww[:, None]).sum(0)
        # RMS 2D spread (pixels) vs RMS 3D XY spread (meters)
        r2 = np.sqrt(np.sum(ww * np.sum((uv[m] - c2) ** 2, axis=-1)))
        r3 = np.sqrt(np.sum(ww * np.sum((P3[m, :2] - c3[:2]) ** 2, axis=-1)))
        if r2 > 12.0 and r3 > 0.06:
            tz_candidates.append(float(K.f * r3 / r2))

    if bbox is not None:
        hb = max(24.0, float(bbox[3] - bbox[1]))
        wb = max(24.0, float(bbox[2] - bbox[0]))
        # Use bounding-box height (assuming visible body span ~1.55m for full body,
        # or scaled down if the box is nearly square / half-body)
        aspect = hb / wb
        est_span_m = np.clip(0.55 + 0.48 * aspect, 0.75, 1.65)
        tz_candidates.append(float(K.f * est_span_m / hb))

    tz = float(np.median(tz_candidates)) if tz_candidates else 2.8
    tz = float(np.clip(tz, 0.8, 12.0))

    if m.sum() >= 2:
        ww = w[m] / np.maximum(w[m].sum(), 1e-6)
        u, v = uv[m, 0] - K.cx, uv[m, 1] - K.cy
        X, Yc, Zc = P3[m, 0], P3[m, 1], P3[m, 2]
        tx = float(np.sum(ww * (u * (tz + Zc) / K.f - X)))
        ty = float(np.sum(ww * (v * (tz + Zc) / K.f - Yc)))
        return np.array([tx, ty, tz], dtype=np.float64)

    if bbox is not None:
        cxb, cyb = (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0
        return np.array([(cxb - K.cx) * tz / K.f, (cyb - K.cy) * tz / K.f, tz], dtype=np.float64)
    return np.array([0.0, 0.0, tz], dtype=np.float64)


def expand_box(box, W, H, scale=1.25, square=True):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = (x1 - x0) * scale, (y1 - y0) * scale
    if square:
        w = h = max(w, h)
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def crop_with_pad(img, box):
    """Crop img with box (may exceed borders, padded with black). Returns crop, (x0, y0)."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    out = np.zeros((ch, cw, 3), img.dtype)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(W, x1), min(H, y1)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out, (x0, y0)


__all__ = ["Intrinsics", "empty_landmarks", "solve_translation", "expand_box", "crop_with_pad", "LM"]
