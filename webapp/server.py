"""FastAPI web server for the Video-to-Mocap studio."""
from __future__ import annotations

import shutil
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from mocap.config import OUTPUTS_DIR, find_blender, pick_device, sam3d_available
from mocap.pipeline import MocapConfig, run_mocap

STATIC_DIR = Path(__file__).resolve().parent / "static"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Video to 3D Motion Capture Studio")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")

JOBS: dict[str, dict] = {}


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/status")
def system_status():
    return {
        "device": pick_device("auto"),
        "sam3d_available": sam3d_available(),
        "blender": find_blender(),
    }


def _worker(job_id: str, video_path: Path, out_dir: Path, cfg: MocapConfig):
    job = JOBS[job_id]
    try:
        def on_prog(p: float, msg: str):
            job["progress"] = round(p, 3)
            job["message"] = msg

        res = run_mocap(video_path, out_dir, cfg, progress=on_prog)
        rel = lambda p: f"/outputs/{job_id}/{Path(p).name}"  # noqa: E731
        job["result"] = {
            "job_id": job_id,
            "num_persons": res["num_persons"],
            "num_frames": res["num_frames"],
            "fps": res["fps"],
            "resolution": res["resolution"],
            "backend": res["backend"],
            "elapsed_sec": res["elapsed_sec"],
            "input_video": rel(video_path),
            "overlay_mp4": rel(res["overlay_mp4"]),
            "viewer_json": rel(res["viewer_json"]),
            "bvh": [rel(p) for p in res["bvh"]],
            "npz": [rel(p) for p in res["npz"]],
            "fbx": [rel(p) for p in res["fbx"]],
            "blend": rel(res["blend"]) if res.get("blend") and Path(res["blend"]).exists() else None,
            "zip": rel(res["zip"]),
        }
        job["status"] = "done"
        job["progress"] = 1.0
    except Exception as exc:  # noqa: BLE001
        import traceback

        job["status"] = "error"
        job["message"] = f"{type(exc).__name__}: {exc}"
        job["traceback"] = traceback.format_exc()


@app.post("/api/jobs")
async def create_job(
    video: UploadFile = File(...),
    backend: str = Form("auto"),
    max_persons: int = Form(0),
    smooth: float = Form(1.0),
    target_fps: float = Form(30.0),
    max_frames: int = Form(0),
):
    job_id = uuid.uuid4().hex[:10]
    out_dir = OUTPUTS_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(video.filename or "input.mp4").suffix or ".mp4"
    in_path = out_dir / f"input{suffix}"
    with open(in_path, "wb") as f:
        shutil.copyfileobj(video.file, f)

    cfg = MocapConfig(
        backend=backend,
        max_persons=int(max_persons),
        smooth=float(smooth),
        target_fps=float(target_fps),
        max_frames=int(max_frames),
        export_blender=True,
    )
    JOBS[job_id] = {"status": "running", "progress": 0.01, "message": "Queued...", "result": None}
    t = threading.Thread(target=_worker, args=(job_id, in_path, out_dir, cfg), daemon=True)
    t.start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in JOBS:
        # Recover finished job from disk if server restarted
        out_dir = OUTPUTS_DIR / job_id
        if (out_dir / "motion.json").exists():
            rel = lambda name: f"/outputs/{job_id}/{name}"  # noqa: E731
            return {
                "status": "done",
                "progress": 1.0,
                "message": "Loaded from disk",
                "result": {
                    "job_id": job_id,
                    "overlay_mp4": rel("overlay.mp4"),
                    "viewer_json": rel("motion.json"),
                    "bvh": sorted(rel(p.name) for p in out_dir.glob("person_*.bvh")),
                    "fbx": sorted(rel(p.name) for p in out_dir.glob("*.fbx") if not p.name.startswith("._")),
                    "blend": rel("scene_all_persons.blend") if (out_dir / "scene_all_persons.blend").exists() else None,
                    "zip": rel("mocap_export_all.zip") if (out_dir / "mocap_export_all.zip").exists() else None,
                },
            }
        raise HTTPException(404, "Job not found")
    return JOBS[job_id]
