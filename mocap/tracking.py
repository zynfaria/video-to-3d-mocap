"""Multi-person detection + tracking (YOLOv11-pose + YOLOv11-det fallback) with
track post-processing (drop short/duplicate tracks, stitch broken IDs, smooth boxes)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter


@dataclass
class Track:
    tid: int
    frames: list[int] = field(default_factory=list)
    boxes: list[np.ndarray] = field(default_factory=list)       # xyxy (4,)
    scores: list[float] = field(default_factory=list)
    kps2d: list[np.ndarray | None] = field(default_factory=list)  # (17, 3) COCO x,y,conf or None

    @property
    def start(self):
        return self.frames[0]

    @property
    def end(self):
        return self.frames[-1]

    def __len__(self):
        return len(self.frames)

    def box_at(self, f):
        try:
            return self.boxes[self.frames.index(f)]
        except ValueError:
            return None


def _box_h(b):
    return max(1.0, float(b[3] - b[1]))


def _center(b):
    return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])


def _iou(a, b) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0:
        return 0.0
    ua = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ub = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / (ua + ub - inter))


class PersonTracker:
    """Primary tracker using YOLOv11-pose (provides both person boxes and 17
    COCO 2D keypoints per person), with fallback to YOLOv11 multi-class
    detection when stylized / non-humanoid characters are present."""

    def __init__(self, weights: str, pose_weights: str | None = None,
                 device: str = "cpu", conf: float = 0.30,
                 tracker: str = "botsort.yaml", imgsz: int = 960):
        from pathlib import Path
        from ultralytics import YOLO

        use_pose = pose_weights and Path(pose_weights).exists()
        self.model = YOLO(pose_weights if use_pose else weights)
        self.is_pose = bool(use_pose)
        self.det_weights = weights
        self.device = device
        self.conf = conf
        self.tracker = tracker
        self.imgsz = imgsz
        self.tracks: dict[int, Track] = {}

    def update(self, frame_idx: int, frame_bgr: np.ndarray):
        res = self.model.track(
            frame_bgr, persist=True, classes=[0], conf=self.conf,
            tracker=self.tracker, verbose=False, device=self.device, imgsz=self.imgsz,
        )[0]
        if res.boxes is None or res.boxes.id is None:
            return
        ids = res.boxes.id.int().cpu().numpy()
        xyxy = res.boxes.xyxy.cpu().numpy()
        sc = res.boxes.conf.cpu().numpy()
        kps = res.keypoints.data.cpu().numpy() if (self.is_pose and res.keypoints is not None) else None
        for i, (tid, b, s) in enumerate(zip(ids, xyxy, sc)):
            t = self.tracks.setdefault(int(tid), Track(int(tid)))
            t.frames.append(frame_idx)
            t.boxes.append(b.astype(np.float32))
            t.scores.append(float(s))
            t.kps2d.append(kps[i].astype(np.float32) if kps is not None else None)

    def run_stylized_fallback(self, frames_bgr: list[np.ndarray]):
        """When standard human detection finds no one (e.g. furry/cartoon/monkey
        or mascot characters), re-track including mammal/mascot classes."""
        from ultralytics import YOLO

        det = YOLO(self.det_weights)
        self.tracks.clear()
        # 0=person, 15=cat, 16=dog, 17=horse, 21=bear, 77=teddy bear
        for f, img in enumerate(frames_bgr):
            res = det.track(
                img, persist=True, classes=[0, 15, 16, 17, 21, 77], conf=0.15,
                tracker=self.tracker, verbose=False, device=self.device, imgsz=self.imgsz,
            )[0]
            if res.boxes is None or res.boxes.id is None:
                continue
            ids = res.boxes.id.int().cpu().numpy()
            xyxy = res.boxes.xyxy.cpu().numpy()
            sc = res.boxes.conf.cpu().numpy()
            for tid, b, s in zip(ids, xyxy, sc):
                t = self.tracks.setdefault(int(tid), Track(int(tid)))
                t.frames.append(f)
                t.boxes.append(b.astype(np.float32))
                t.scores.append(float(s))
                t.kps2d.append(None)


def postprocess_tracks(tracks: dict[int, Track], fps: float, num_frames: int,
                       max_persons: int = 0, min_len_sec: float = 0.6,
                       stitch_gap_sec: float = 2.5) -> list[Track]:
    """Stitch fragmented tracks, suppress overlapping ghost tracks, drop short
    noise tracks, and keep the N most present people."""
    tl = [t for t in tracks.values() if len(t) >= 3]
    if not tl:
        return []

    # 1. Deduplicate frames inside each track (in case tracker emitted same frame twice)
    for t in tl:
        seen = {}
        for f, b, s, kp in zip(t.frames, t.boxes, t.scores, t.kps2d):
            if f not in seen or s > seen[f][1]:
                seen[f] = (b, s, kp)
        t.frames = sorted(seen.keys())
        t.boxes = [seen[f][0] for f in t.frames]
        t.scores = [seen[f][1] for f in t.frames]
        t.kps2d = [seen[f][2] for f in t.frames]

    # 2. Greedy stitching: link track A's end to track B's start
    max_gap = int(round(stitch_gap_sec * fps))
    merged = True
    while merged:
        merged = False
        tl.sort(key=lambda t: t.start)
        best = None
        for i, a in enumerate(tl):
            for j, b in enumerate(tl):
                if i == j or b.start <= a.end:
                    continue
                gap = b.start - a.end
                if gap > max_gap:
                    continue
                ba, bb = a.boxes[-1], b.boxes[0]
                h = 0.5 * (_box_h(ba) + _box_h(bb))
                dist = np.linalg.norm(_center(ba) - _center(bb)) / h
                size_ratio = max(_box_h(ba), _box_h(bb)) / min(_box_h(ba), _box_h(bb))
                allowed = 0.75 + 1.3 * gap / fps
                if dist < allowed and size_ratio < 1.9:
                    cost = dist + 0.4 * gap / fps
                    if best is None or cost < best[0]:
                        best = (cost, i, j)
        if best is not None:
            _, i, j = best
            a, b = tl[i], tl[j]
            a.frames += b.frames
            a.boxes += b.boxes
            a.scores += b.scores
            a.kps2d += b.kps2d
            tl.pop(j)
            merged = True

    # 3. Filter out short tracks and ghost tracks that heavily overlap a longer track
    min_len = max(5, min(int(round(min_len_sec * fps)), max(5, num_frames // 4)))
    tl = [t for t in tl if len(t) >= min_len]
    tl.sort(key=lambda t: (-len(t), -float(np.mean(t.scores))))

    kept: list[Track] = []
    for cand in tl:
        cand_map = dict(zip(cand.frames, cand.boxes))
        is_ghost = False
        for k in kept:
            k_map = dict(zip(k.frames, k.boxes))
            common = [f for f in cand.frames if f in k_map]
            if not common:
                continue
            ious = [_iou(cand_map[f], k_map[f]) for f in common]
            high_overlap_ratio = sum(x > 0.45 for x in ious) / len(cand.frames)
            if high_overlap_ratio > 0.55 or (len(cand) < 0.25 * len(k) and np.mean(ious) > 0.30):
                is_ghost = True
                break
        if kept and len(kept[0]) > 0.7 * num_frames and len(cand) < 0.15 * num_frames:
            is_ghost = True
        if not is_ghost:
            kept.append(cand)

    if max_persons and max_persons > 0:
        kept = kept[:max_persons]
    kept.sort(key=lambda t: float(_center(t.boxes[0])[0]))
    return kept


def smooth_track_boxes(tr: Track, fps: float) -> tuple[np.ndarray, list[np.ndarray | None]]:
    """Interpolate and temporally smooth bounding boxes across [tr.start, tr.end]
    so the crop window never jitters frame-to-frame."""
    span = tr.end - tr.start + 1
    b_arr = np.full((span, 4), np.nan, np.float32)
    kps_list: list[np.ndarray | None] = [None] * span
    for f, b, kp in zip(tr.frames, tr.boxes, tr.kps2d):
        b_arr[f - tr.start] = b
        kps_list[f - tr.start] = kp
    ok = np.isfinite(b_arr[:, 0])
    idx = np.flatnonzero(ok)
    t_all = np.arange(span)
    for d in range(4):
        v = np.interp(t_all, idx, b_arr[idx, d])
        if span >= 5:
            v = median_filter(v, size=min(5, span))
            v = gaussian_filter1d(v, sigma=max(1.0, fps * 0.08))
        b_arr[:, d] = v
    return b_arr, kps_list
