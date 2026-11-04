"""Temporal completion, outlier rejection, smoothing, camera-to-world conversion,
and ground contact / anti-foot-skate refinement for multi-person 3D landmarks."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation

from .skeleton import JI, LM, NUM_LM, SkeletonAnim, solve_skeleton


def cam_to_world(P: np.ndarray) -> np.ndarray:
    """Camera (x right, y down, z forward) -> World (x right, y up, z backward,
    so a person facing the camera faces +Z)."""
    W = P.copy()
    W[..., 1] *= -1
    W[..., 2] *= -1
    return W


def world_to_cam(W: np.ndarray) -> np.ndarray:
    return cam_to_world(W)


def interp_1d(y: np.ndarray, valid: np.ndarray) -> np.ndarray:
    idx = np.flatnonzero(valid)
    if len(idx) == 0:
        return y
    if len(idx) == len(y):
        return y
    t = np.arange(len(y))
    return np.interp(t, idx, y[idx])


def _despike_1d(v: np.ndarray, med_win: int = 5, n_mad: float = 3.0) -> np.ndarray:
    """Replace velocity/position outliers using a rolling median + MAD gate."""
    T = len(v)
    if T < 5:
        return v
    win = min(med_win if med_win % 2 == 1 else med_win + 1, T if T % 2 == 1 else T - 1)
    if win < 3:
        return v
    base = median_filter(v, size=win)
    dev = np.abs(v - base)
    mad = max(float(np.median(dev)), 1e-4)
    good = dev <= n_mad * mad
    if good.any() and not good.all():
        v = interp_1d(v, good)
    return median_filter(v, size=min(3, T))


def fill_and_smooth_landmarks(L_raw: np.ndarray, conf_raw: np.ndarray,
                              fps: float, smooth_strength: float = 1.0):
    """Fill missing frames (relative to pelvis so motion stays connected),
    suppress single-frame spikes, and Gaussian-smooth."""
    T = L_raw.shape[0]
    L = L_raw.copy()
    conf = np.nan_to_num(conf_raw.copy(), nan=0.0)

    lhip, rhip = L[:, LM["left_hip"]], L[:, LM["right_hip"]]
    pelvis = 0.5 * (lhip + rhip)
    ok_p = np.isfinite(pelvis).all(-1) & (
        0.5 * (conf[:, LM["left_hip"]] + conf[:, LM["right_hip"]]) > 0.1
    )
    if not ok_p.any():
        ok_p = np.isfinite(pelvis).all(-1)
    if not ok_p.any():
        pelvis[:] = 0.0
    else:
        for d in range(3):
            pelvis[:, d] = interp_1d(pelvis[:, d], ok_p)

    # Root trajectory despike + strong depth (Z) stabilization
    sig_xy = max(1.2, 2.0 * smooth_strength * (fps / 30.0))
    sig_z = max(2.5, 4.0 * smooth_strength * (fps / 30.0))
    if T >= 5:
        for d in range(3):
            pelvis[:, d] = _despike_1d(pelvis[:, d], med_win=7, n_mad=2.5)
            pelvis[:, d] = gaussian_filter1d(pelvis[:, d], sigma=(sig_z if d == 2 else sig_xy))

    # Body-relative interpolation, outlier rejection & smoothing
    sig_rel = max(1.0, 1.8 * smooth_strength * (fps / 30.0))
    for k in range(NUM_LM):
        rel = L[:, k] - pelvis
        # Treat very low confidence frames as missing so they get cleanly interpolated
        ok = np.isfinite(rel).all(-1) & (conf[:, k] > 0.25)
        if ok.sum() < max(3, T // 15):
            ok = np.isfinite(rel).all(-1) & (conf[:, k] > 0.08)
        # If a landmark was almost never seen in the entire video (<5% of frames), leave it NaN
        # so anthropometric synthesis builds a clean limb instead of interpolating garbage
        if ok.sum() < max(2, T // 20):
            L[:, k] = np.nan
            conf[:, k] = 0.0
            continue
        for d in range(3):
            v = interp_1d(rel[:, d], ok)
            if T >= 5:
                v = _despike_1d(v, med_win=5, n_mad=2.8)
            if T >= 3 and sig_rel > 0:
                v = gaussian_filter1d(v, sigma=sig_rel)
            rel[:, d] = v
        L[:, k] = pelvis + rel
        conf[:, k] = interp_1d(conf[:, k], ok)

    _synthesise_missing_core(L)
    return L, conf


def _synthesise_missing_core(L: np.ndarray):
    """Ensure every core landmark is finite (anthropometric fallback)."""
    g = lambda n: L[:, LM[n]]  # noqa: E731
    lsh, rsh = g("left_shoulder"), g("right_shoulder")
    lhip, rhip = g("left_hip"), g("right_hip")
    sh_w = np.nanmedian(np.linalg.norm(lsh - rsh, axis=-1))
    if not np.isfinite(sh_w) or sh_w < 0.1:
        sh_w = 0.36
    if not np.isfinite(lhip).all():
        L[:, LM["left_hip"]] = lsh + np.array([-0.12 * sh_w, -1.35 * sh_w, 0])
    if not np.isfinite(rhip).all():
        L[:, LM["right_hip"]] = rsh + np.array([0.12 * sh_w, -1.35 * sh_w, 0])
    for s in ("left", "right"):
        hip = g(f"{s}_hip")
        knee = g(f"{s}_knee")
        if not np.isfinite(knee).all():
            L[:, LM[f"{s}_knee"]] = hip + np.array([0, -1.15 * sh_w, 0])
        ankle = g(f"{s}_ankle")
        if not np.isfinite(ankle).all():
            L[:, LM[f"{s}_ankle"]] = g(f"{s}_knee") + np.array([0, -1.1 * sh_w, 0])
        if not np.isfinite(g(f"{s}_heel")).all():
            L[:, LM[f"{s}_heel"]] = g(f"{s}_ankle") + np.array([0, -0.12 * sh_w, -0.1 * sh_w])
        if not np.isfinite(g(f"{s}_big_toe")).all():
            L[:, LM[f"{s}_big_toe"]] = g(f"{s}_ankle") + np.array([0, -0.12 * sh_w, 0.35 * sh_w])
    neck = 0.5 * (g("left_shoulder") + g("right_shoulder"))
    if not np.isfinite(g("nose")).all():
        L[:, LM["nose"]] = neck + np.array([0, 0.55 * sh_w, 0.2 * sh_w])
    for s, sx in (("left", 1.0), ("right", -1.0)):
        if not np.isfinite(g(f"{s}_eye")).all():
            L[:, LM[f"{s}_eye"]] = g("nose") + np.array([sx * 0.09 * sh_w, 0.06 * sh_w, -0.05 * sh_w])
        if not np.isfinite(g(f"{s}_ear")).all():
            L[:, LM[f"{s}_ear"]] = g("nose") + np.array([sx * 0.22 * sh_w, 0.03 * sh_w, -0.22 * sh_w])


def smooth_rotations(anim: SkeletonAnim, sigma: float = 1.8, max_deg_per_frame: float = 18.0):
    """Clamp sudden single-frame rotational spikes and Gaussian-smooth quaternions."""
    T, J = anim.local_rots.shape[:2]
    if T < 4 or sigma <= 0:
        return
    max_rad = np.radians(max_deg_per_frame)
    for j in range(J):
        R = anim.local_rots[:, j].copy()
        # 1. Velocity gate: if a single frame jumps > max_rad, slerp towards previous frame
        for t in range(1, T):
            dR = R[t - 1].T @ R[t]
            rv = Rotation.from_matrix(dR).as_rotvec()
            ang = float(np.linalg.norm(rv))
            if ang > max_rad:
                rv = rv * (max_rad / ang)
                R[t] = R[t - 1] @ Rotation.from_rotvec(rv).as_matrix()

        q = Rotation.from_matrix(R).as_quat()  # xyzw
        for t in range(1, T):
            if np.dot(q[t], q[t - 1]) < 0:
                q[t] = -q[t]
        for d in range(4):
            q[:, d] = median_filter(q[:, d], size=min(3, T))
        q = gaussian_filter1d(q, sigma=sigma, axis=0)
        q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
        anim.local_rots[:, j] = Rotation.from_quat(q).as_matrix()


def align_and_ground_scene(anims: list[SkeletonAnim]) -> np.ndarray:
    """Put the whole multi-person scene on the ground plane y = 0 and center XZ.

    Returns the 3D offset delta added to every person's root_pos so callers can
    still map back to camera space if needed: `P_cam = world_to_cam(P_world - delta)`.
    """
    if not anims:
        return np.zeros(3)
    lows = []
    roots = []
    for a in anims:
        P, _ = a.fk()
        foot_ids = [JI["LeftFoot"], JI["RightFoot"], JI["LeftToeBase"], JI["RightToeBase"]]
        lows.append(np.percentile(P[:, foot_ids, 1], 5))
        roots.append(np.median(a.root_pos, axis=0))
    ground_y = float(min(lows))
    center = np.median(np.stack(roots, 0), axis=0)
    delta = np.array([-center[0], -ground_y, -center[2]])
    for a in anims:
        a.root_pos = a.root_pos + delta
        P, _ = a.fk()
        foot_ids = [JI["LeftFoot"], JI["RightFoot"], JI["LeftToeBase"], JI["RightToeBase"]]
        min_y = P[:, foot_ids, 1].min(axis=1)
        lift = np.maximum(0.0, -min_y)
        if len(lift) >= 3:
            lift = gaussian_filter1d(lift, sigma=2.0)
        a.root_pos[:, 1] += lift
        a.meta["world_delta"] = delta.tolist()
    return delta


def build_person_anim(L_cam: np.ndarray, conf: np.ndarray, frame_start: int,
                      fps: float, smooth: float = 1.0) -> SkeletonAnim:
    L_w = cam_to_world(L_cam)
    L_w, conf_s = fill_and_smooth_landmarks(L_w, conf, fps, smooth_strength=smooth)
    anim = solve_skeleton(L_w, conf_s, fps=fps)
    anim.frame_start = frame_start
    smooth_rotations(
        anim,
        sigma=max(1.0, 1.8 * smooth * (fps / 30.0)),
        max_deg_per_frame=max(12.0, 22.0 / max(smooth, 0.5)),
    )
    return anim
