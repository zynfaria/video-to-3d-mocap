"""CLI entry point for multi-person video-to-mocap.

Examples:
    .venv/bin/python cli.py input.mp4 -o outputs/my_shot
    .venv/bin/python cli.py input.mp4 --max-persons 4 --backend auto --smooth 1.2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mocap.config import OUTPUTS_DIR
from mocap.pipeline import MocapConfig, run_mocap


def main():
    ap = argparse.ArgumentParser(description="Multi-person video -> 3D motion capture (BVH / FBX / Blender)")
    ap.add_argument("video", type=Path, help="Input video file")
    ap.add_argument("-o", "--out-dir", type=Path, default=None, help="Output folder (default: outputs/<video_stem>)")
    ap.add_argument("--backend", choices=["auto", "pro", "lite"], default="auto",
                    help="pro = Meta SAM 3D Body (MHR), lite = MediaPipe Heavy (default: auto)")
    ap.add_argument("--max-persons", type=int, default=0, help="Max people to track (0 = all detected)")
    ap.add_argument("--smooth", type=float, default=1.0, help="Temporal smoothing strength (0.3 .. 2.5)")
    ap.add_argument("--fps", type=float, default=30.0, help="Target processing FPS (0 = native video FPS)")
    ap.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = full video)")
    ap.add_argument("--no-blender", action="store_true", help="Skip headless Blender FBX/.blend generation")
    args = ap.parse_args()

    out_dir = args.out_dir or (OUTPUTS_DIR / args.video.stem)
    cfg = MocapConfig(
        backend=args.backend,
        max_persons=args.max_persons,
        smooth=args.smooth,
        target_fps=args.fps,
        max_frames=args.max_frames,
        export_blender=not args.no_blender,
    )

    def on_progress(p: float, msg: str):
        print(f"[{p*100:5.1f}%] {msg}", flush=True)

    res = run_mocap(args.video, out_dir, cfg, progress=on_progress)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
