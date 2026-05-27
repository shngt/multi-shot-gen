"""Per-clip face tracking + identity statistics over dense frames.

Model-agnostic: operates on a clip directory (video.mp4) and the frame conventions,
not on any generation backbone. Produces the building blocks the orchestrator combines
into reference-fidelity / cross-seed / per-person / occlusion metrics.
"""
from __future__ import annotations

import glob
import os
import subprocess

import cv2
import numpy as np

from .face_engine import Face, FaceEngine, cosine, main_face


def extract_dense_frames(clip_dir: str, n: int = 16) -> list[str]:
    """Extract n evenly-spaced frames into <clip_dir>/frames_dense/. Idempotent."""
    out = os.path.join(clip_dir, "frames_dense")
    mp4 = os.path.join(clip_dir, "video.mp4")
    existing = sorted(glob.glob(os.path.join(out, "f_*.png")))
    if len(existing) >= n:
        return existing[:n]
    os.makedirs(out, exist_ok=True)
    total = int(cv2.VideoCapture(mp4).get(cv2.CAP_PROP_FRAME_COUNT))
    n = min(n, max(1, total))
    idx = sorted({round(i * (total - 1) / (n - 1)) for i in range(n)}) if n > 1 else [0]
    sel = "+".join(rf"eq(n\,{i})" for i in idx)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4,
                    "-vf", f"select='{sel}'", "-vsync", "0",
                    os.path.join(out, "f_%03d.png")], check=True)
    return sorted(glob.glob(os.path.join(out, "f_*.png")))


def track_main_face(engine: FaceEngine, frame_paths: list[str]):
    """Detect the main (largest) face per frame. Returns (faces_or_None list, detect_rate)."""
    seq, hits = [], 0
    for p in frame_paths:
        faces = engine.detect(cv2.imread(p))
        mf = main_face(faces)
        seq.append(mf)
        hits += int(mf is not None)
    return seq, (hits / len(frame_paths) if frame_paths else 0.0)


def detect_all(engine: FaceEngine, frame_paths: list[str]):
    """All faces per frame (for multi-person cases). Returns list[list[Face]]."""
    return [engine.detect(cv2.imread(p)) for p in frame_paths]


def mean_embedding(faces) -> np.ndarray | None:
    """Mean of detected face embeddings, renormalized. None if no detections."""
    es = [f.embedding for f in faces if f is not None]
    if not es:
        return None
    m = np.mean(es, axis=0)
    nrm = np.linalg.norm(m)
    return (m / nrm).astype(np.float32) if nrm > 1e-9 else None


def intra_clip_stability(faces) -> dict:
    """Mean pairwise cosine of the tracked main face across frames (temporal identity)."""
    es = [f.embedding for f in faces if f is not None]
    if len(es) < 2:
        return {"intra_clip_stability": float("nan"), "n_pairs": 0}
    sims = [cosine(es[i], es[j]) for i in range(len(es)) for j in range(i + 1, len(es))]
    return {"intra_clip_stability": float(np.mean(sims)),
            "intra_clip_stability_std": float(np.std(sims)), "n_pairs": len(sims)}


def fidelity_vs_reference(faces, ref_emb: np.ndarray) -> dict:
    """Per-frame cosine of the main face vs a reference embedding. Mean +/- std + series."""
    if ref_emb is None:
        return {"ref_fidelity_mean": float("nan"), "n_frames_used": 0}
    sims = [cosine(f.embedding, ref_emb) for f in faces if f is not None]
    if not sims:
        return {"ref_fidelity_mean": float("nan"), "n_frames_used": 0}
    return {"ref_fidelity_mean": float(np.mean(sims)),
            "ref_fidelity_std": float(np.std(sims)),
            "ref_fidelity_min": float(np.min(sims)),
            "ref_fidelity_series": [round(s, 4) for s in sims],
            "n_frames_used": len(sims)}


def yaw_series(faces) -> list:
    return [round(f.yaw, 1) if f is not None else None for f in faces]


def fidelity_by_yaw(faces, ref_emb, frontal_thresh: float = 20.0) -> dict:
    """Bucket ref-fidelity by |yaw|: frontal (<thresh) vs profile (>=thresh)."""
    if ref_emb is None:
        return {}
    fr, pr = [], []
    for f in faces:
        if f is None or not np.isfinite(f.yaw):
            continue
        (fr if abs(f.yaw) < frontal_thresh else pr).append(cosine(f.embedding, ref_emb))
    out = {}
    if fr:
        out["ref_fidelity_frontal"] = float(np.mean(fr)); out["n_frontal"] = len(fr)
    if pr:
        out["ref_fidelity_profile"] = float(np.mean(pr)); out["n_profile"] = len(pr)
    return out
