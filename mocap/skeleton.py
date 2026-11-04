"""Standard humanoid skeleton (Mixamo-style naming) + solver that converts
3D landmarks into a rigid skeleton animation (rest offsets + local rotations).

Conventions (world space):
    Y up, character faces +Z, character's LEFT is +X. Units: meters.
Rest pose: T-pose.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------------
# Common landmark set produced by every backend (camera or world coords).
# Missing landmarks are NaN.
# ----------------------------------------------------------------------------
_BODY_LMS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_big_toe", "right_big_toe",
    "left_small_toe", "right_small_toe",
]
FINGERS = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
_HAND_LMS = []
for _side in ("left", "right"):
    for _f in FINGERS:
        for _k in range(1, 5):  # 1 = closest to wrist ... 4 = tip
            _HAND_LMS.append(f"{_side}_{_f.lower()}{_k}")
# coarse hand points (used when full finger tracking is not available, e.g. MediaPipe)
_HAND_COARSE = ["left_hand_index_base", "left_hand_pinky_base", "left_hand_thumb_base",
                "right_hand_index_base", "right_hand_pinky_base", "right_hand_thumb_base"]

LANDMARKS: list[str] = _BODY_LMS + _HAND_LMS + _HAND_COARSE
LM = {n: i for i, n in enumerate(LANDMARKS)}
NUM_LM = len(LANDMARKS)

# ----------------------------------------------------------------------------
# Skeleton definition
# ----------------------------------------------------------------------------
_J: list[tuple[str, str | None]] = [
    ("Hips", None),
    ("Spine", "Hips"), ("Spine1", "Spine"), ("Spine2", "Spine1"),
    ("Neck", "Spine2"), ("Head", "Neck"), ("HeadTop_End", "Head"),
]
for _S in ("Left", "Right"):
    _J += [(f"{_S}Shoulder", "Spine2"), (f"{_S}Arm", f"{_S}Shoulder"),
           (f"{_S}ForeArm", f"{_S}Arm"), (f"{_S}Hand", f"{_S}ForeArm")]
    for _f in FINGERS:
        _J += [(f"{_S}Hand{_f}1", f"{_S}Hand")]
        for _k in range(2, 5):
            _J += [(f"{_S}Hand{_f}{_k}", f"{_S}Hand{_f}{_k-1}")]
for _S in ("Left", "Right"):
    _J += [(f"{_S}UpLeg", "Hips"), (f"{_S}Leg", f"{_S}UpLeg"), (f"{_S}Foot", f"{_S}Leg"),
           (f"{_S}ToeBase", f"{_S}Foot"), (f"{_S}Toe_End", f"{_S}ToeBase")]

JOINT_NAMES: list[str] = [j for j, _ in _J]
JI = {n: i for i, n in enumerate(JOINT_NAMES)}
PARENTS: list[int] = [-1 if p is None else JI[p] for _, p in _J]
NUM_J = len(JOINT_NAMES)
CHILDREN: list[list[int]] = [[] for _ in range(NUM_J)]
for _i, _p in enumerate(PARENTS):
    if _p >= 0:
        CHILDREN[_p].append(_i)
IS_END = [len(c) == 0 for c in CHILDREN]

# Bones used to draw the mannequin / overlay (parent -> child)
BONES = [(PARENTS[i], i) for i in range(NUM_J) if PARENTS[i] >= 0]

X = np.array([1.0, 0, 0])
Y = np.array([0, 1.0, 0])
Z = np.array([0, 0, 1.0])

# Default finger template in the LEFT hand rest frame (hand points +X, palm down,
# index side +Z), meters, offsets relative to parent joint. Scaled per person.
_FINGER_TEMPLATE = {
    "Thumb": [(0.022, -0.01, 0.025), (0.035, 0, 0.018), (0.03, 0, 0.01), (0.025, 0, 0.005)],
    "Index": [(0.085, 0, 0.025), (0.04, 0, 0), (0.025, 0, 0), (0.02, 0, 0)],
    "Middle": [(0.085, 0, 0.003), (0.045, 0, 0), (0.028, 0, 0), (0.021, 0, 0)],
    "Ring": [(0.08, 0, -0.016), (0.04, 0, 0), (0.026, 0, 0), (0.02, 0, 0)],
    "Pinky": [(0.072, 0, -0.033), (0.032, 0, 0), (0.02, 0, 0), (0.018, 0, 0)],
}


def _nrm(v, eps=1e-8):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def _basis(primary, hint):
    """Orthonormal frame (columns x,y,z) with y = primary, x ~ hint."""
    y = _nrm(primary)
    x = hint - np.sum(hint * y, axis=-1, keepdims=True) * y
    x = _nrm(x)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=-1)


def _lerp(a, b, t):
    return a + (b - a) * t


def _fill(a, b):
    """a where finite else b"""
    return np.where(np.isfinite(a), a, b)


@dataclass
class SkeletonAnim:
    """Animation of one person on the standard skeleton."""

    offsets: np.ndarray            # (J,3) rest offsets relative to parent (meters)
    local_rots: np.ndarray         # (T,J,3,3) local rotation matrices
    root_pos: np.ndarray           # (T,3) world position of Hips
    frame_start: int = 0           # first video frame index
    fps: float = 30.0
    meta: dict = field(default_factory=dict)

    @property
    def num_frames(self):
        return self.local_rots.shape[0]

    def fk(self):
        """Return world joint positions (T,J,3) and global rotations (T,J,3,3)."""
        T = self.num_frames
        G = np.zeros((T, NUM_J, 3, 3))
        P = np.zeros((T, NUM_J, 3))
        for j in range(NUM_J):
            p = PARENTS[j]
            if p < 0:
                G[:, j] = self.local_rots[:, j]
                P[:, j] = self.root_pos
            else:
                G[:, j] = G[:, p] @ self.local_rots[:, j]
                P[:, j] = P[:, p] + np.einsum("tij,j->ti", G[:, p], self.offsets[j])
        return P, G


def rest_positions(offsets):
    P = np.zeros((NUM_J, 3))
    for j in range(NUM_J):
        p = PARENTS[j]
        if p >= 0:
            P[j] = P[p] + offsets[j]
    return P


# ----------------------------------------------------------------------------
# Landmarks -> joint positions + per-joint orientation frames
# ----------------------------------------------------------------------------

def landmarks_to_targets(L: np.ndarray):
    """L: (T, NUM_LM, 3) world landmarks (Y up, facing +Z, left=+X).

    Returns joint positions (T,J,3) [NaN if unavailable] and a dict of
    helper vectors used for orientation hints.
    """
    T = L.shape[0]
    g = lambda n: L[:, LM[n]]  # noqa: E731
    J = np.full((T, NUM_J, 3), np.nan)

    lhip, rhip = g("left_hip"), g("right_hip")
    lsh, rsh = g("left_shoulder"), g("right_shoulder")
    hips = 0.5 * (lhip + rhip)
    neck = 0.5 * (lsh + rsh)
    ear_mid = _fill(0.5 * (g("left_ear") + g("right_ear")), 0.5 * (g("left_eye") + g("right_eye")))
    ear_mid = _fill(ear_mid, g("nose"))

    J[:, JI["Hips"]] = hips
    J[:, JI["Spine"]] = _lerp(hips, neck, 0.15)
    J[:, JI["Spine1"]] = _lerp(hips, neck, 0.45)
    J[:, JI["Spine2"]] = _lerp(hips, neck, 0.75)
    J[:, JI["Neck"]] = neck
    J[:, JI["Head"]] = _lerp(neck, ear_mid, 0.55)

    up_torso = _nrm(neck - hips)
    left_hips = _nrm(lhip - rhip)
    left_sh = _nrm(lsh - rsh)
    fwd_chest = _nrm(np.cross(left_sh, up_torso))

    # head frame
    left_head = _fill(g("left_ear") - g("right_ear"), g("left_eye") - g("right_eye"))
    left_head = _fill(left_head, left_sh)
    face_fwd = g("nose") - ear_mid
    face_fwd = _fill(face_fwd, fwd_chest)
    head_up = _nrm(np.cross(_nrm(face_fwd), _nrm(left_head)))
    head_up = _fill(head_up, up_torso)
    head_len = np.linalg.norm(ear_mid - neck, axis=-1, keepdims=True)
    J[:, JI["HeadTop_End"]] = ear_mid + head_up * 0.6 * head_len

    hints = dict(up_torso=up_torso, left_hips=left_hips, left_sh=left_sh,
                 fwd_chest=fwd_chest, head_up=head_up, left_head=_nrm(left_head))

    for S, s in (("Left", "left"), ("Right", "right")):
        sh = g(f"{s}_shoulder")
        J[:, JI[f"{S}Shoulder"]] = _lerp(neck, sh, 0.2)
        J[:, JI[f"{S}Arm"]] = sh
        J[:, JI[f"{S}ForeArm"]] = g(f"{s}_elbow")
        wrist = g(f"{s}_wrist")
        J[:, JI[f"{S}Hand"]] = wrist
        # hand helpers: index/pinky bases (prefer full finger landmarks)
        idx = _fill(g(f"{s}_index1"), g(f"{s}_hand_index_base"))
        pky = _fill(g(f"{s}_pinky1"), g(f"{s}_hand_pinky_base"))
        mid = _fill(g(f"{s}_middle1"), 0.5 * (idx + pky))
        hints[f"{s}_hand_dir"] = mid - wrist
        hints[f"{s}_hand_across"] = idx - pky
        for f in FINGERS:
            for k in range(1, 5):
                J[:, JI[f"{S}Hand{f}{k}"]] = g(f"{s}_{f.lower()}{k}")

        J[:, JI[f"{S}UpLeg"]] = g(f"{s}_hip")
        J[:, JI[f"{S}Leg"]] = g(f"{s}_knee")
        ankle = g(f"{s}_ankle")
        J[:, JI[f"{S}Foot"]] = ankle
        big, small, heel = g(f"{s}_big_toe"), g(f"{s}_small_toe"), g(f"{s}_heel")
        toe = _fill(0.5 * (big + small), big)
        heel_f = _fill(heel, ankle)
        J[:, JI[f"{S}ToeBase"]] = _lerp(heel_f, toe, 0.72)
        J[:, JI[f"{S}Toe_End"]] = toe
        # lateral (+X) axis of the foot from toes, if available
        hints[f"{s}_foot_lat"] = (small - big) if s == "left" else (big - small)
    return J, hints


# rest primary / rest hint for data-driven joints (T-pose)
def _rest_spec():
    spec = {
        "Hips": (Y, X), "Spine": (Y, X), "Spine1": (Y, X), "Spine2": (Y, X),
        "Neck": (Y, X), "Head": (Y, X),
        "LeftShoulder": (X, Z), "RightShoulder": (-X, Z),
        "LeftArm": (X, -Y), "RightArm": (-X, Y),
        "LeftForeArm": (X, -Y), "RightForeArm": (-X, Y),
        "LeftHand": (X, Z), "RightHand": (-X, Z),
        "LeftUpLeg": (-Y, X), "RightUpLeg": (-Y, X),
        "LeftLeg": (-Y, X), "RightLeg": (-Y, X),
    }
    return spec


REST_SPEC = _rest_spec()


def _nan_median(a, axis=0):
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(a, axis=axis)


def solve_skeleton(L: np.ndarray, conf: np.ndarray | None = None, *,
                   neutral_legs_when_hidden: bool = True,
                   symmetric: bool = True, fps: float = 30.0) -> SkeletonAnim:
    """Fit the standard skeleton to world-space landmarks.

    L: (T, NUM_LM, 3) world landmarks, smooth & gap-free for body landmarks.
    conf: (T, NUM_LM) confidence in [0,1] (optional).
    """
    T = L.shape[0]
    Jp, H = landmarks_to_targets(L)
    G = np.tile(np.eye(3), (T, NUM_J, 1, 1))
    driven = np.zeros(NUM_J, bool)

    def set_G(name, primary, hint, rest_primary, rest_hint, fallback_parent=True):
        j = JI[name]
        Bc = _basis(primary, hint)
        Br = _basis(rest_primary[None], rest_hint[None])[0]
        Gj = Bc @ Br.T
        bad = ~np.isfinite(Gj).all(axis=(1, 2))
        if bad.any() and fallback_parent and PARENTS[j] >= 0:
            Gj[bad] = G[bad, PARENTS[j]]
        elif bad.any():
            Gj[bad] = np.eye(3)
        G[:, j] = Gj
        driven[j] = True

    def dirto(a, b):
        return Jp[:, JI[b]] - Jp[:, JI[a]]

    # --- torso -------------------------------------------------------------
    set_G("Hips", dirto("Hips", "Spine1"), H["left_hips"], Y, X)
    lh, ls = H["left_hips"], H["left_sh"]
    set_G("Spine", dirto("Spine", "Spine1"), _nrm(_lerp(lh, ls, 0.33)), Y, X)
    set_G("Spine1", dirto("Spine1", "Spine2"), _nrm(_lerp(lh, ls, 0.66)), Y, X)
    set_G("Spine2", dirto("Spine2", "Neck"), ls, Y, X)
    set_G("Neck", dirto("Neck", "Head"), _nrm(_lerp(ls, H["left_head"], 0.5)), Y, X)
    set_G("Head", H["head_up"], H["left_head"], Y, X)

    chest = G[:, JI["Spine2"]]
    pelvis = G[:, JI["Hips"]]

    for S, s, sx in (("Left", "left", 1.0), ("Right", "right", -1.0)):
        # clavicle
        set_G(f"{S}Shoulder", dirto(f"{S}Shoulder", f"{S}Arm"), H["fwd_chest"], sx * X, Z)
        # arm: use chest-frame axis for twist stability (cross(u, f) flips 180 deg when arm straightens)
        u = dirto(f"{S}Arm", f"{S}ForeArm")
        f = dirto(f"{S}ForeArm", f"{S}Hand")
        rest_hint = -sx * Y
        fb = np.einsum("tij,j->ti", chest, rest_hint)
        axis = np.cross(_nrm(u), _nrm(f))
        w = np.clip((np.linalg.norm(axis, axis=-1, keepdims=True) - 0.25) / 0.55, 0, 0.55)
        sign_a = np.sign(np.sum(axis * fb, -1, keepdims=True))
        sign_a[sign_a == 0] = 1
        hinge = _nrm(_nrm(axis) * sign_a * w + fb * (1 - w) + 1e-4 * fb)
        set_G(f"{S}Arm", u, hinge, sx * X, rest_hint)
        set_G(f"{S}ForeArm", f, hinge, sx * X, rest_hint)
        # hand: stabilize wrist roll using forearm frame when coarse hand landmarks are noisy
        hdir = H[f"{s}_hand_dir"]
        hacr = H[f"{s}_hand_across"]
        fa = G[:, JI[f"{S}ForeArm"]]
        fa_dir = np.einsum("tij,j->ti", fa, sx * X)
        fa_acr = np.einsum("tij,j->ti", fa, Z)
        ok = np.isfinite(hdir).all(-1) & np.isfinite(hacr).all(-1)
        if ok.any():
            hdir = np.where(ok[:, None], _nrm(_nrm(hdir) * 0.65 + fa_dir * 0.35), fa_dir)
            # keep hand across-axis sign-consistent with forearm Z
            hacr_n = _nrm(hacr)
            sign_h = np.sign(np.sum(hacr_n * fa_acr, -1, keepdims=True))
            sign_h[sign_h == 0] = 1
            hacr = np.where(ok[:, None], _nrm(hacr_n * sign_h * 0.5 + fa_acr * 0.5), fa_acr)
            set_G(f"{S}Hand", hdir, hacr, sx * X, Z)
        # fingers (only when full finger landmarks exist)
        hand_G = G[:, JI[f"{S}Hand"]]
        for fn in FINGERS:
            for k in range(1, 4):
                a, b = f"{S}Hand{fn}{k}", f"{S}Hand{fn}{k+1}"
                d = dirto(a, b)
                valid = np.isfinite(d).all(-1)
                if valid.sum() < max(3, 0.2 * T):
                    continue
                # rest primary: median direction expressed in hand rest frame
                d_rest = _nan_median(np.einsum("tji,tj->ti", hand_G, _nrm(d)))
                d_rest = _nrm(d_rest)
                hint_rest = -sx * Y if fn == "Thumb" else Z
                if fn == "Thumb":
                    hint_rest = Z if abs(d_rest @ Z) < 0.8 else -sx * Y
                hint_cur = np.einsum("tij,j->ti", hand_G, hint_rest)
                d = np.where(valid[:, None], d, np.einsum("tij,j->ti", hand_G, d_rest))
                set_G(a, d, hint_cur, d_rest, hint_rest)

        # legs
        th = dirto(f"{S}UpLeg", f"{S}Leg")
        sh_ = dirto(f"{S}Leg", f"{S}Foot")
        fbk = np.einsum("tij,j->ti", pelvis, X)
        axis = np.cross(_nrm(th), _nrm(sh_))
        w = np.clip(np.linalg.norm(axis, axis=-1, keepdims=True) / 0.25, 0, 1)
        # knee hinge points +X when bending normally; flip if it disagrees with pelvis
        sign = np.sign(np.sum(axis * fbk, -1, keepdims=True))
        sign[sign == 0] = 1
        knee = _nrm(_nrm(axis) * sign * w + fbk * (1 - w) + 1e-4 * fbk)
        set_G(f"{S}UpLeg", th, knee, -Y, X)
        set_G(f"{S}Leg", sh_, knee, -Y, X)
        # foot
        leg_G = G[:, JI[f"{S}Leg"]]
        fd = dirto(f"{S}Foot", f"{S}ToeBase")
        fd_rest = _nrm(_nan_median(np.einsum("tji,tj->ti", leg_G, _nrm(fd))))
        if not np.isfinite(fd_rest).all():
            fd_rest = _nrm(np.array([0, -0.45, 1.0]))
        lat = H[f"{s}_foot_lat"]
        lat_fb = np.einsum("tij,j->ti", leg_G, X)
        lat = np.where(np.isfinite(lat).all(-1, keepdims=True), _nrm(lat), lat_fb)
        fd = np.where(np.isfinite(fd).all(-1, keepdims=True), fd, np.einsum("tij,j->ti", leg_G, fd_rest))
        set_G(f"{S}Foot", fd, lat, fd_rest, X)

    # non-driven joints inherit parent orientation
    for j in range(NUM_J):
        if not driven[j] and PARENTS[j] >= 0:
            G[:, j] = G[:, PARENTS[j]]

    # --- local rotations ------------------------------------------------------
    Lr = np.empty_like(G)
    for j in range(NUM_J):
        p = PARENTS[j]
        Lr[:, j] = G[:, j] if p < 0 else np.swapaxes(G[:, p], -1, -2) @ G[:, j]

    # --- rest offsets ---------------------------------------------------------
    offsets = np.zeros((NUM_J, 3))
    for j in range(1, NUM_J):
        p = PARENTS[j]
        d = Jp[:, j] - Jp[:, p]
        loc = np.einsum("tji,tj->ti", G[:, p], d)  # G_p^T d
        offsets[j] = _nan_median(loc)
    offsets = _fill_default_offsets(offsets)
    if symmetric:
        offsets = _symmetrize(offsets)
    offsets = _enforce_human_proportions(offsets)
    # chain bones: enforce the offset exactly along the rest primary of the parent
    for name, (rp, _) in REST_SPEC.items():
        pj = JI[name]
        for c in CHILDREN[pj]:
            cname = JOINT_NAMES[c]
            # only direct "bone direction" children (primary points to this child)
            if (name, cname) in _PRIMARY_CHILD:
                offsets[c] = rp * np.linalg.norm(offsets[c])

    # --- neutral legs when the lower body is not visible ----------------------
    if neutral_legs_when_hidden and conf is not None:
        from scipy.ndimage import gaussian_filter1d

        for S, s in (("Left", "left"), ("Right", "right")):
            v = np.minimum(conf[:, LM[f"{s}_knee"]], conf[:, LM[f"{s}_ankle"]])
            v = np.nan_to_num(v, nan=0.0)
            w = np.clip((v - 0.15) / 0.35, 0, 1)
            w = gaussian_filter1d(w, sigma=max(1.0, fps * 0.15))
            if (w > 0.98).all():
                continue
            for jn in (f"{S}UpLeg", f"{S}Leg", f"{S}Foot"):
                Lr[:, JI[jn]] = _slerp_to_identity(Lr[:, JI[jn]], w)

    return SkeletonAnim(offsets=offsets, local_rots=Lr, root_pos=Jp[:, JI["Hips"]].copy(), fps=fps)


_PRIMARY_CHILD = {
    ("Hips", "Spine"), ("Spine", "Spine1"), ("Spine1", "Spine2"), ("Spine2", "Neck"), ("Neck", "Head"),
    ("LeftShoulder", "LeftArm"), ("RightShoulder", "RightArm"),
    ("LeftArm", "LeftForeArm"), ("RightArm", "RightForeArm"),
    ("LeftForeArm", "LeftHand"), ("RightForeArm", "RightHand"),
    ("LeftUpLeg", "LeftLeg"), ("RightUpLeg", "RightLeg"),
    ("LeftLeg", "LeftFoot"), ("RightLeg", "RightFoot"),
}


def _fill_default_offsets(off):
    off = off.copy()
    # scale reference: forearm length
    fa = np.linalg.norm(off[JI["LeftHand"]]) if np.isfinite(off[JI["LeftHand"]]).all() else 0.25
    hand_scale = np.clip(fa / 0.26, 0.6, 1.5)
    for S, sx in (("Left", 1.0), ("Right", -1.0)):
        for f in FINGERS:
            for k in range(1, 5):
                j = JI[f"{S}Hand{f}{k}"]
                if not np.isfinite(off[j]).all() or np.linalg.norm(off[j]) < 1e-5:
                    t = np.array(_FINGER_TEMPLATE[f][k - 1]) * hand_scale
                    off[j] = np.array([sx * t[0], t[1], t[2]])
    defaults = {"HeadTop_End": (0, 0.12, 0.02), "Head": (0, 0.1, 0.0)}
    for n, v in defaults.items():
        if not np.isfinite(off[JI[n]]).all():
            off[JI[n]] = v
    for j in range(NUM_J):
        if not np.isfinite(off[j]).all():
            off[j] = 0.0
    return off


def _symmetrize(off):
    off = off.copy()
    M = np.array([-1.0, 1, 1])
    for j, n in enumerate(JOINT_NAMES):
        if n.startswith("Left"):
            r = JI["Right" + n[4:]]
            avg = 0.5 * (off[j] + off[r] * M)
            off[j], off[r] = avg, avg * M
    return off


def _enforce_human_proportions(off: np.ndarray) -> np.ndarray:
    """Clamp bone lengths to plausible anthropometric ratios relative to torso/shoulder
    size so foreshortened or stylized characters never produce shrunken limbs."""
    off = off.copy()
    torso_h = sum(np.linalg.norm(off[JI[n]]) for n in ("Spine", "Spine1", "Spine2", "Neck"))
    sh_span = np.linalg.norm(off[JI["LeftShoulder"]] + off[JI["LeftArm"]]) * 2.0
    ref = float(np.clip(max(torso_h, sh_span * 1.15), 0.36, 0.68))

    # (joint_name, min_ratio_to_ref, max_ratio_to_ref, default_dir)
    specs = [
        ("Spine", 0.14, 0.22, Y),
        ("Spine1", 0.24, 0.34, Y),
        ("Spine2", 0.24, 0.34, Y),
        ("Neck", 0.18, 0.28, Y),
        ("Head", 0.16, 0.26, Y),
        ("HeadTop_End", 0.20, 0.32, Y),
    ]
    for name, lo, hi, d_def in specs:
        j = JI[name]
        L = float(np.linalg.norm(off[j]))
        d = off[j] / L if L > 1e-4 else d_def
        off[j] = d * np.clip(L, ref * lo, ref * hi)

    for S, sx in (("Left", 1.0), ("Right", -1.0)):
        # Clavicle + shoulder (in Spine2 frame, LeftShoulder->LeftArm is along +sx*X)
        j_cl = JI[f"{S}Shoulder"]
        off[j_cl] = np.array([sx * ref * 0.09, ref * 0.02, 0.0])
        j_sh = JI[f"{S}Arm"]
        off[j_sh] = np.array([sx * np.clip(np.linalg.norm(off[j_sh]), ref * 0.24, ref * 0.36), 0.0, 0.0])
        # Upper arm & forearm (in parent arm frame, primary is +sx*X)
        for jn, lo, hi in ((f"{S}ForeArm", 0.50, 0.68), (f"{S}Hand", 0.45, 0.62)):
            j = JI[jn]
            L = float(np.linalg.norm(off[j]))
            off[j] = np.array([sx * np.clip(L, ref * lo, ref * hi), 0.0, 0.0])
        # Pelvis -> hip (in Hips frame, Left is +X, Right is -X)
        j_ul = JI[f"{S}UpLeg"]
        off[j_ul] = np.array([sx * np.clip(abs(off[j_ul, 0]), ref * 0.18, ref * 0.26), -ref * 0.05, 0.0])
        # Thigh & shin (in UpLeg/Leg frame, primary is -Y)
        for jn, lo, hi in ((f"{S}Leg", 0.78, 0.98), (f"{S}Foot", 0.75, 0.95)):
            j = JI[jn]
            L = float(np.linalg.norm(off[j]))
            off[j] = np.array([0.0, -np.clip(L, ref * lo, ref * hi), 0.0])
        # Foot -> ToeBase -> Toe_End: keep measured direction in Foot rest frame, clamp length only
        j_tb = JI[f"{S}ToeBase"]
        L_tb = float(np.linalg.norm(off[j_tb]))
        d_tb = off[j_tb] / L_tb if L_tb > 1e-4 else _nrm(np.array([0.0, -0.45, 1.0]))
        off[j_tb] = d_tb * np.clip(L_tb, ref * 0.24, ref * 0.36)
        j_te = JI[f"{S}Toe_End"]
        L_te = float(np.linalg.norm(off[j_te]))
        d_te = off[j_te] / L_te if L_te > 1e-4 else d_tb
        off[j_te] = d_te * np.clip(L_te, ref * 0.08, ref * 0.16)
    return off


def _slerp_to_identity(R, w):
    """Blend rotations R (T,3,3) towards identity; w=1 keeps R, w=0 -> identity."""
    from scipy.spatial.transform import Rotation

    rv = Rotation.from_matrix(R).as_rotvec()
    return Rotation.from_rotvec(rv * w[:, None]).as_matrix()


def tpose_positions(offsets):
    return rest_positions(offsets)
