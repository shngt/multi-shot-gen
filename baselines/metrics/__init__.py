"""Identity + prop metrics for the Wan2.2 baseline studies (model-agnostic)."""
from .face_engine import Face, FaceEngine, cosine, main_face
from .clip_faces import (
    extract_dense_frames, track_main_face, detect_all, mean_embedding,
    intra_clip_stability, fidelity_vs_reference, yaw_series, fidelity_by_yaw,
)

__all__ = [
    "Face", "FaceEngine", "cosine", "main_face",
    "extract_dense_frames", "track_main_face", "detect_all", "mean_embedding",
    "intra_clip_stability", "fidelity_vs_reference", "yaw_series", "fidelity_by_yaw",
]
