"""Global paths & device helpers."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# keep caches/settings inside the project (portable, no writes to $HOME needed)
_CACHE = ROOT / ".cache"
os.environ.setdefault("YOLO_CONFIG_DIR", str(_CACHE / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE / "matplotlib"))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
MODELS_DIR = Path(os.environ.get("MOCAP_MODELS_DIR", ROOT / "models"))
OUTPUTS_DIR = Path(os.environ.get("MOCAP_OUTPUTS_DIR", ROOT / "outputs"))
THIRD_PARTY = ROOT / "third_party"
BLENDER_SCRIPTS = ROOT / "blender_scripts"

# Model files
YOLO_WEIGHTS = MODELS_DIR / "yolo11m.pt"
YOLO_POSE_WEIGHTS = MODELS_DIR / "yolo11m-pose.pt"
MEDIAPIPE_POSE_TASK = MODELS_DIR / "pose_landmarker_heavy.task"
SAM3D_DIR = Path(os.environ.get("SAM3D_DIR", MODELS_DIR / "sam-3d-body-dinov3"))

BLENDER_CANDIDATES = [
    os.environ.get("BLENDER_BIN", ""),
    "/Applications/Blender.app/Contents/MacOS/Blender",
    "/usr/bin/blender",
    "/usr/local/bin/blender",
    "/snap/bin/blender",
]


def find_blender() -> str | None:
    import shutil

    for c in BLENDER_CANDIDATES:
        if c and Path(c).exists():
            return c
    return shutil.which("blender")


def pick_device(pref: str = "auto") -> str:
    import torch

    if pref and pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sam3d_available() -> bool:
    return (SAM3D_DIR / "model.ckpt").exists() and (SAM3D_DIR / "assets" / "mhr_model.pt").exists()
