"""Download model weights & web assets.

    python scripts/download_models.py            # YOLO + MediaPipe + three.js
    python scripts/download_models.py --sam3d    # + SAM 3D Body (needs HF access, see README)
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mocap.config import MEDIAPIPE_POSE_TASK, MODELS_DIR, SAM3D_DIR, YOLO_POSE_WEIGHTS, YOLO_WEIGHTS  # noqa: E402

FILES = {
    YOLO_WEIGHTS: "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt",
    YOLO_POSE_WEIGHTS: "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m-pose.pt",
    MEDIAPIPE_POSE_TASK: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                         "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}
THREE_VER = "0.170.0"
VENDOR = ROOT / "webapp" / "static" / "vendor"
WEB_FILES = {
    VENDOR / "three.module.min.js": f"https://cdn.jsdelivr.net/npm/three@{THREE_VER}/build/three.module.min.js",
    VENDOR / "OrbitControls.js": f"https://cdn.jsdelivr.net/npm/three@{THREE_VER}/examples/jsm/controls/OrbitControls.js",
}


def fetch(url: str, dst: Path):
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[ok] {dst.name}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url}")
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "video-mocap"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dst)


def download_sam3d(repo: str):
    import subprocess
    from huggingface_hub import snapshot_download

    tp = ROOT / "third_party"
    tp.mkdir(parents=True, exist_ok=True)
    sam_repo = tp / "sam-3d-body"
    mhr_repo = tp / "MHR"
    if not sam_repo.exists():
        print("[clone] https://github.com/facebookresearch/sam-3d-body.git")
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/facebookresearch/sam-3d-body.git", str(sam_repo)], check=True)
        patch_file = ROOT / "scripts" / "sam3d_apple_silicon.patch"
        if patch_file.exists():
            subprocess.run(["git", "-C", str(sam_repo), "apply", str(patch_file)], check=False)
    if not mhr_repo.exists():
        print("[clone] https://github.com/facebookresearch/MHR.git")
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/facebookresearch/MHR.git", str(mhr_repo)], check=True)

    print(f"[download] {repo} -> {SAM3D_DIR} (requires approved access + `hf auth login`)")
    snapshot_download(repo_id=repo, local_dir=str(SAM3D_DIR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sam3d", action="store_true", help="also download SAM 3D Body weights")
    ap.add_argument("--sam3d-repo", default="facebook/sam-3d-body-dinov3")
    a = ap.parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for dst, url in {**FILES, **WEB_FILES}.items():
        fetch(url, dst)
    if a.sam3d:
        try:
            download_sam3d(a.sam3d_repo)
        except Exception as e:  # noqa: BLE001
            print("\n[!] SAM 3D Body download failed:", e)
            print("    1) Open https://huggingface.co/facebook/sam-3d-body-dinov3 and request access")
            print("    2) Run: .venv/bin/hf auth login   (paste your HF token)")
            print("    3) Re-run: .venv/bin/python scripts/download_models.py --sam3d")
            sys.exit(1)
    print("done.")


if __name__ == "__main__":
    main()
