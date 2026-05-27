"""Multi-person identity metrics: cluster all detected faces over a clip into the
expected N identities, then report within-identity stability, between-identity
separation, individuation/non-swap, and occlusion survival.

Used for HA (2 faces), HB (2 similar men), HD (3 people), and HC (occlusion).
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from .face_engine import cosine


def cluster_identities(per_frame_faces, n_identities: int, keep_largest: bool = True) -> dict:
    """Cluster faces across frames into n_identities by embedding (cosine/agglomerative).

    per_frame_faces: list[list[Face]] (output of detect_all; faces sorted largest-first).
    keep_largest: cluster only the n_identities LARGEST faces per frame (the foreground
    protagonists) so background-crowd faces don't contaminate the foreground-identity
    metric. Raw faces_per_frame stats are still reported (unfiltered) as the coverage/
    contamination signal.
    Returns within-identity stability (mean intra-cluster cosine), between-identity
    separation (centroid-to-centroid cosine; HIGH = identities collapsed = swap risk),
    per-cluster size, faces-per-frame stats, and assignment cleanliness across time.
    """
    counts = [len(f) for f in per_frame_faces]                       # raw (all detections)
    used = [faces[:n_identities] if keep_largest else faces for faces in per_frame_faces]
    flat = [f.embedding for faces in used for f in faces]
    n_det = len(flat)
    base = {
        "n_faces_total": int(sum(counts)),
        "n_faces_used": n_det,
        "faces_per_frame_mean": float(np.mean(counts)) if counts else 0.0,
        "faces_per_frame_expected": n_identities,
        "frames_with_expected_count": int(sum(c == n_identities for c in counts)),
        "frames_ge_expected": int(sum(c >= n_identities for c in counts)),
        "n_frames": len(per_frame_faces),
        "keep_largest": keep_largest,
    }
    per_frame_faces = used   # cluster on the filtered set below
    if n_det < n_identities:
        base["note"] = f"only {n_det} faces detected (< {n_identities}); clustering skipped"
        return base

    X = np.stack(flat)
    # cosine distance via 1 - cos on L2-normalized embeddings
    labels = AgglomerativeClustering(n_clusters=n_identities, metric="cosine",
                                     linkage="average").fit_predict(X)
    centroids, within = {}, {}
    for k in range(n_identities):
        idx = np.where(labels == k)[0]
        embs = X[idx]
        c = embs.mean(0); c = c / (np.linalg.norm(c) + 1e-9)
        centroids[k] = c
        if len(embs) >= 2:
            sims = [cosine(embs[i], embs[j]) for i in range(len(embs))
                    for j in range(i + 1, len(embs))]
            within[k] = float(np.mean(sims))
        else:
            within[k] = float("nan")
    # between-identity separation: centroid-centroid cosine (low = well separated)
    between = []
    ks = list(centroids)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            between.append(cosine(centroids[ks[i]], centroids[ks[j]]))

    # assignment stability: do per-frame label sets stay consistent (no flicker/swap)?
    # crude proxy: fraction of frames whose detected faces map to distinct clusters
    per_frame_labels, p = [], 0
    for faces in per_frame_faces:
        labs = labels[p:p + len(faces)].tolist(); p += len(faces)
        per_frame_labels.append(labs)
    clean = sum(1 for labs in per_frame_labels if len(set(labs)) == len(labs) and labs)
    base.update({
        "within_identity_stability": {int(k): round(v, 4) for k, v in within.items()},
        "within_identity_mean": float(np.nanmean(list(within.values()))),
        "between_identity_cos_mean": float(np.mean(between)) if between else float("nan"),
        "between_identity_cos_max": float(np.max(between)) if between else float("nan"),
        "cluster_sizes": {int(k): int(np.sum(labels == k)) for k in range(n_identities)},
        "frames_with_distinct_assignment": clean,
    })
    return base


def individuation_verdict(m: dict, swap_thresh: float = 0.5) -> str:
    """High between-identity cosine => the people converged to one look (swap/merge risk)."""
    b = m.get("between_identity_cos_mean", float("nan"))
    if not np.isfinite(b):
        return "insufficient detections"
    if b >= swap_thresh:
        return f"LOW separation ({b:.2f}) — identities collapsed / swap risk"
    return f"OK separation ({b:.2f})"


def occlusion_survival(seq_faces, before_frac: float = 0.34, after_frac: float = 0.34) -> dict:
    """before/after mean-embedding cosine across a within-clip occlusion (HC).

    seq_faces: list of main-face-per-frame (Face or None) in temporal order.
    'before' = first third, 'after' = last third (per the HC narrative); frames with
    no face (during occlusion / back-to-camera) are skipped.
    """
    n = len(seq_faces)
    nb = max(1, int(n * before_frac))
    na = max(1, int(n * after_frac))
    before = [f.embedding for f in seq_faces[:nb] if f is not None]
    after = [f.embedding for f in seq_faces[-na:] if f is not None]
    out = {"n_before_faces": len(before), "n_after_faces": len(after)}
    if not before or not after:
        out["occlusion_survival_cos"] = float("nan")
        out["note"] = "no face before and/or after — cannot score occlusion survival"
        return out
    mb = np.mean(before, 0); mb /= (np.linalg.norm(mb) + 1e-9)
    ma = np.mean(after, 0); ma /= (np.linalg.norm(ma) + 1e-9)
    out["occlusion_survival_cos"] = cosine(mb, ma)
    return out
