#!/usr/bin/env python
"""Orchestrator: compute identity + prop metrics over a generated run.

  python -m metrics.run_metrics --run-id wan2.2_t2v-A14B_study2

Per clip -> <clip>/metrics.json (+ frames_dense/). Augments manifest.csv with key
scalar columns. Aggregates metrics_summary.csv (per case) and crossseed.json
(per variance trio). Resumable: re-running recomputes; safe to run while generation
is still in progress (only processes clips that have video.mp4).

Model-agnostic: routes by case_id prefix, operates on the output dir conventions,
so it runs identically on any backbone's run dir that follows them.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import warnings
from collections import defaultdict

import numpy as np

warnings.filterwarnings("ignore")

from .face_engine import FaceEngine, cosine
from .clip_faces import (extract_dense_frames, track_main_face, detect_all,
                         mean_embedding, intra_clip_stability, fidelity_vs_reference,
                         yaw_series, fidelity_by_yaw)
from .multiperson import cluster_identities, individuation_verdict, occlusion_survival

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUTPUTS = os.path.join(HERE, "outputs")
N_DENSE = 16


def kind_of(case_id: str) -> str:
    if case_id.startswith("stress.HA"):
        return "twoperson_prop"      # HA: 2 faces + red book
    if case_id.startswith("stress.HB"):
        return "twoperson"           # HB: individuation/swap
    if case_id.startswith("stress.HC"):
        return "occlusion"           # HC: pillar
    if case_id.startswith("stress.HD"):
        return "threeperson"         # HD: 3 people
    if case_id.startswith("facing.F"):
        return "threeperson"         # facing follow-up: 3-person frontal-natural scenes
    if case_id.startswith("stress.HE"):
        return "single"              # HE: lighting on anchor2
    return "single"                  # drift / ref / single / variance


def build_reference(engine, ref_dir: str) -> np.ndarray | None:
    """Reference embedding = largest, near-frontal, highest-det face of ref.anchor2_static."""
    if not os.path.isdir(ref_dir):
        return None
    frames = extract_dense_frames(ref_dir, N_DENSE)
    best = None
    for p in frames:
        import cv2
        for f in engine.detect(cv2.imread(p)):
            frontal = abs(f.yaw) < 20 if np.isfinite(f.yaw) else True
            score = f.det_score + (0.2 if frontal else 0.0) + 1e-6 * f.area
            if best is None or score > best[0]:
                best = (score, f.embedding)
    return best[1] if best else None


def compute_clip(engine, clip_dir: str, case_id: str, ref_emb) -> dict:
    frames = extract_dense_frames(clip_dir, N_DENSE)
    kind = kind_of(case_id)
    m = {"case_id": case_id, "kind": kind, "n_dense_frames": len(frames)}

    if kind in ("single", "occlusion"):
        seq, rate = track_main_face(engine, frames)
        m["face_detect_rate"] = round(rate, 3)
        m.update(intra_clip_stability(seq))
        m["yaw_series"] = yaw_series(seq)
        if ref_emb is not None and not case_id.startswith("drift"):
            m.update(fidelity_vs_reference(seq, ref_emb))
            m.update(fidelity_by_yaw(seq, ref_emb))
        m["_mean_emb"] = (mean_embedding(seq).tolist()
                          if mean_embedding(seq) is not None else None)
        if kind == "occlusion":
            m.update(occlusion_survival(seq))
    else:  # multi-person
        n_id = 2 if kind in ("twoperson", "twoperson_prop") else 3
        pf = detect_all(engine, frames)
        cl = cluster_identities(pf, n_id)
        cl["individuation_verdict"] = individuation_verdict(cl)
        m.update(cl)
        if kind == "twoperson_prop":
            from .prop import prop_consistency
            sheet = os.path.join(os.path.dirname(clip_dir),
                                 "_review", f"{case_id}_prop_contactsheet.png")
            m["prop"] = prop_consistency(frames, sheet)
    return m


# --------- scalar columns merged into manifest.csv + metrics_by_clip / summary
SCALARS = ["kind", "face_detect_rate", "intra_clip_stability", "ref_fidelity_mean",
           "ref_fidelity_std", "ref_fidelity_frontal", "ref_fidelity_profile",
           "within_identity_mean", "between_identity_cos_mean", "faces_per_frame_mean",
           "occlusion_survival_cos"]


def flat_scalars(m: dict) -> dict:
    out = {k: m.get(k, "") for k in SCALARS}
    if "prop" in m:
        out["prop_clip_consistency"] = m["prop"].get("prop_clip_consistency", "")
        out["red_detect_rate"] = m["prop"].get("red_detect_rate", "")
    return out


def augment_manifest(manifest: str, by_case: dict):
    if not os.path.exists(manifest):
        return
    rows = list(csv.DictReader(open(manifest)))
    base_cols = list(rows[0].keys()) if rows else []
    extra = [c for c in (SCALARS + ["prop_clip_consistency", "red_detect_rate"])
             if c not in base_cols]
    cols = base_cols + extra
    for r in rows:
        sc = by_case.get(r["case_id"], {})
        for c in extra:
            r[c] = sc.get(c, r.get(c, ""))
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def crossseed(run_dir: str, metrics_by_case: dict, ref_emb) -> dict:
    """Cross-seed cosine of per-clip mean embeddings for each variance trio."""
    groups = defaultdict(dict)
    for cid, m in metrics_by_case.items():
        emb = m.get("_mean_emb")
        if emb is None:
            continue
        if ".s" in cid:
            base, seed = cid.rsplit(".s", 1)
            groups[base][seed] = np.array(emb, dtype=np.float32)
    out = {}
    for base, seeds in groups.items():
        if len(seeds) < 2:
            continue
        ks = list(seeds)
        pairs = [(ks[i], ks[j], cosine(seeds[ks[i]], seeds[ks[j]]))
                 for i in range(len(ks)) for j in range(i + 1, len(ks))]
        rec = {"seeds": ks,
               "cross_seed_cos_mean": round(float(np.mean([p[2] for p in pairs])), 4),
               "pairs": {f"{a}|{b}": round(c, 4) for a, b, c in pairs}}
        if ref_emb is not None:
            rec["per_seed_vs_ref"] = {s: round(cosine(seeds[s], ref_emb), 4) for s in ks}
        out[base] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="wan2.2_t2v-A14B_study2")
    ap.add_argument("--outputs-root", default=DEFAULT_OUTPUTS)
    ap.add_argument("--ref-case", default="ref.anchor2_static")
    ap.add_argument("--backend", default="insightface")
    ap.add_argument("--ctx-id", type=int, default=-1, help="-1 CPU, >=0 GPU device")
    ap.add_argument("--only", default=None, help="substring filter on case_id")
    args = ap.parse_args()

    run_dir = os.path.join(args.outputs_root, args.run_id)
    manifest = os.path.join(run_dir, "manifest.csv")
    engine = FaceEngine(backend=args.backend, ctx_id=args.ctx_id)

    ref_emb = build_reference(engine, os.path.join(run_dir, args.ref_case))
    print(f"reference ({args.ref_case}): {'built' if ref_emb is not None else 'NOT FOUND yet'}")

    case_dirs = sorted(d for d in os.listdir(run_dir)
                       if os.path.isdir(os.path.join(run_dir, d))
                       and os.path.exists(os.path.join(run_dir, d, "video.mp4")))
    if args.only:
        case_dirs = [d for d in case_dirs if args.only in d]

    metrics_by_case, scalars_by_case = {}, {}
    for cid in case_dirs:
        clip_dir = os.path.join(run_dir, cid)
        m = compute_clip(engine, clip_dir, cid, ref_emb)
        with open(os.path.join(clip_dir, "metrics.json"), "w") as f:
            json.dump({k: v for k, v in m.items() if k != "_mean_emb"}, f, indent=2)
        metrics_by_case[cid] = m
        scalars_by_case[cid] = flat_scalars(m)
        head = (f"detect={m.get('face_detect_rate','-')} "
                f"reffid={m.get('ref_fidelity_mean','-')} "
                f"intra={m.get('intra_clip_stability','-')} "
                f"between={m.get('between_identity_cos_mean','-')}")
        print(f"  {cid:34s} [{m['kind']:14s}] {head}")

    augment_manifest(manifest, scalars_by_case)
    cs = crossseed(run_dir, metrics_by_case, ref_emb)
    with open(os.path.join(run_dir, "crossseed.json"), "w") as f:
        json.dump(cs, f, indent=2)

    # per-case summary csv
    with open(os.path.join(run_dir, "metrics_summary.csv"), "w", newline="") as f:
        cols = ["case_id"] + SCALARS + ["prop_clip_consistency", "red_detect_rate"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for cid in case_dirs:
            row = {"case_id": cid}; row.update(scalars_by_case[cid])
            w.writerow(row)

    print(f"\nprocessed {len(case_dirs)} clips. cross-seed trios:")
    for base, rec in cs.items():
        print(f"  {base:30s} cross_seed_cos={rec['cross_seed_cos_mean']}  "
              f"vs_ref={rec.get('per_seed_vs_ref','-')}")
    print(f"wrote metrics.json/clip, manifest cols, metrics_summary.csv, crossseed.json")


if __name__ == "__main__":
    main()
