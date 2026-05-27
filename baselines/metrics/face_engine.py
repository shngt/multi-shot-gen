"""Model-agnostic face engine for identity metrics.

Primary backend: InsightFace `buffalo_l` (SCRFD detect + ArcFace 512-d embedding +
3D-landmark head pose) via onnxruntime, CPU by default (ctx_id=-1) so it runs on the
gg node. Fallback: facenet-pytorch (MTCNN + InceptionResnetV1) if insightface is
unavailable — the embedding space differs, so never mix backends within a study.

All embeddings are L2-normalized; similarity is cosine (dot product of normed vecs).
"no face detected" is returned as an empty list — informative, not an error.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Face:
    bbox: tuple          # (x1, y1, x2, y2)
    det_score: float
    embedding: np.ndarray  # 512-d, L2-normalized
    yaw: float           # degrees; ~0 frontal, +/- profile
    pitch: float
    roll: float
    kps: np.ndarray = field(default=None)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two embeddings (assumed L2-normalized); clipped to [-1,1]."""
    if a is None or b is None:
        return float("nan")
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


class FaceEngine:
    def __init__(self, backend: str = "insightface", det_size: int = 640, ctx_id: int = -1):
        self.backend = backend
        self.det_size = det_size
        self.ctx_id = ctx_id
        self._app = None
        self._fn = None

    # -- lazy init so importing the module is cheap and CPU-only friendly
    def _ensure(self):
        if self.backend == "insightface" and self._app is None:
            from insightface.app import FaceAnalysis
            providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                         if self.ctx_id >= 0 else ["CPUExecutionProvider"])
            app = FaceAnalysis(name="buffalo_l", providers=providers,
                               allowed_modules=["detection", "landmark_3d_68", "recognition"])
            app.prepare(ctx_id=self.ctx_id, det_size=(self.det_size, self.det_size))
            self._app = app
        elif self.backend == "facenet" and self._fn is None:
            import torch
            from facenet_pytorch import MTCNN, InceptionResnetV1
            dev = "cuda" if self.ctx_id >= 0 and torch.cuda.is_available() else "cpu"
            self._fn = (MTCNN(keep_all=True, device=dev),
                        InceptionResnetV1(pretrained="vggface2").eval().to(dev), dev)

    def detect(self, img_bgr: np.ndarray) -> list[Face]:
        """Return faces (largest first). Empty list = no face detected (informative)."""
        self._ensure()
        if self.backend == "insightface":
            out = []
            for f in self._app.get(img_bgr):
                emb = f.normed_embedding.astype(np.float32)
                pose = getattr(f, "pose", None)
                pitch, yaw, roll = (float(pose[0]), float(pose[1]), float(pose[2])) \
                    if pose is not None else (float("nan"),) * 3
                out.append(Face(tuple(f.bbox.astype(float)), float(f.det_score), emb,
                                yaw, pitch, roll, getattr(f, "kps", None)))
            return sorted(out, key=lambda x: x.area, reverse=True)
        else:  # facenet fallback: detection only, no head pose
            import cv2
            import torch
            mtcnn, resnet, dev = self._fn
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            boxes, probs = mtcnn.detect(rgb)
            if boxes is None:
                return []
            faces = []
            for box, p in zip(boxes, probs):
                x1, y1, x2, y2 = [int(v) for v in box]
                crop = rgb[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                if crop.size == 0:
                    continue
                t = cv2.resize(crop, (160, 160)).astype(np.float32) / 127.5 - 1.0
                t = torch.from_numpy(t).permute(2, 0, 1).unsqueeze(0).to(dev)
                with torch.no_grad():
                    e = resnet(t)[0].cpu().numpy()
                e = e / (np.linalg.norm(e) + 1e-9)
                faces.append(Face((x1, y1, x2, y2), float(p), e.astype(np.float32),
                                  float("nan"), float("nan"), float("nan")))
            return sorted(faces, key=lambda x: x.area, reverse=True)


def main_face(faces: list[Face]):
    """The largest face in a frame, or None."""
    return faces[0] if faces else None
