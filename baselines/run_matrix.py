#!/usr/bin/env python
"""Resumable, model-agnostic runner for the Phase 1 baseline matrix.

Typical use:
    python run_matrix.py --dry-run                 # enumerate + runtime estimate, no GPU
    python run_matrix.py --only A_motion --dry-run # just one axis
    python run_matrix.py --yes                     # actually run the whole matrix
    python run_matrix.py --only duration --yes     # run one axis for real

Design:
  * One folder per generation: outputs/<run_id>/<case_id>/{video.mp4,frames/,meta.json}
  * Resume: a case whose video.mp4 already exists is skipped.
  * Every generation appends a row to manifest.csv with all params + metrics.
  * The estimate is token-based, calibrated from the 480p/17f smoke test; it is
    approximate (SDPA attention is super-linear, so 720p is under-estimated) and
    is auto-refined from real timings as the run proceeds.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "configs", "matrix.yaml")
DEFAULT_OUTPUTS = os.path.join(HERE, "outputs")

# Calibration: smoke test 480p/17f = 7800 tokens, 40 steps, 206 s -> s per ktoken per step.
K_S_PER_KTOK_STEP = 0.66
PER_CASE_OVERHEAD_S = 12.0     # vae decode + mp4 save + frame extraction
MODEL_LOAD_S = 180.0           # one-time, added once to a real run

SLOTS = ["subject", "action", "setting", "camera", "style"]


# --------------------------------------------------------------------- helpers
def wan_tokens(size: str, frame_num: int) -> int:
    """Wan2.2 A14B DiT sequence length: latent_t * (W/16) * (H/16)."""
    w, h = (int(x) for x in size.split("*"))
    latent_t = (frame_num - 1) // 4 + 1
    return latent_t * (w // 16) * (h // 16)


def est_seconds(size: str, frame_num: int, steps: int) -> float:
    return steps * wan_tokens(size, frame_num) / 1000.0 * K_S_PER_KTOK_STEP + PER_CASE_OVERHEAD_S


def sub_anchor(text: str, anchor: str) -> str:
    return text.replace("{anchor}", anchor)


def compose(base_slots: dict, overrides: dict, anchor: str) -> str:
    slots = dict(base_slots)
    slots.update({k: v for k, v in overrides.items() if k in SLOTS})
    subject = sub_anchor(slots["subject"], anchor)
    return f"{subject} {slots['action']}, {slots['setting']}, {slots['camera']}, {slots['style']}"


class Case:
    def __init__(self, case_id, group, axis, variant, prompt, params, seed, init_image=None):
        self.case_id = case_id
        self.group = group          # A_motion / B_count / combined / duration / param / ...
        self.axis = axis            # used for --only filtering
        self.variant = variant
        self.prompt = prompt
        self.params = params        # dict of GenParams fields
        self.seed = seed
        self.init_image = init_image

    @property
    def est(self):
        p = self.params
        return est_seconds(p["size"], p["frame_num"], p["steps"] or 40)


# ------------------------------------------------------------------- expansion
def expand(cfg: dict) -> list[Case]:
    anchor = cfg["anchor"]
    d = cfg["defaults"]
    base_slots = {k: sub_anchor(v, anchor) for k, v in cfg["base_slots"].items()}
    seeds = cfg.get("seeds", [42])
    var_seeds = cfg.get("variance_seeds", seeds)
    var_cases = set(cfg.get("variance_cases", []))

    def mk_params(**over):
        p = dict(size=d["size"], frame_num=d["frame_num"], steps=d["steps"],
                 guide_scale=d.get("guide_scale"), shift=d.get("shift"),
                 solver=d.get("solver", "unipc"), seed=42, negative_prompt=None)
        p.update(over)
        return p

    cases: list[Case] = []
    prompt_by_key: dict[str, str] = {}

    # ---- single-axis sweeps
    for axis, spec in cfg["axes"].items():
        slot = spec.get("slot")
        for variant, val in spec["variants"].items():
            key = f"{axis}.{variant}"
            if isinstance(val, str):
                prompt = compose(base_slots, {slot: val}, anchor)
            elif isinstance(val, dict) and "prompt" in val:
                prompt = sub_anchor(val["prompt"], anchor)
            else:  # dict of slot overrides
                prompt = compose(base_slots, {k: sub_anchor(v, anchor) for k, v in val.items()}, anchor)
            prompt_by_key[key] = prompt
            case_seeds = var_seeds if key in var_cases else seeds
            for s in case_seeds:
                cid = key if len(case_seeds) == 1 else f"{key}.s{s}"
                cases.append(Case(cid, axis, axis, variant, prompt, mk_params(seed=s), s))

    # ---- combined stress tests
    for name, prompt in cfg.get("combined", {}).items():
        prompt = sub_anchor(prompt, anchor)
        prompt_by_key[f"combined.{name}"] = prompt
        for s in seeds:
            cid = f"combined.{name}" if len(seeds) == 1 else f"combined.{name}.s{s}"
            cases.append(Case(cid, "combined", "combined", name, prompt, mk_params(seed=s), s))

    # ---- duration sweep (axis G)
    ds = cfg.get("duration_sweep")
    if ds:
        for pname, ref in ds["prompts"].items():
            src = ref["from_axis"]
            prompt = prompt_by_key[src]
            for fn in ds["frame_nums"]:
                cid = f"duration.{pname}.f{fn}"
                cases.append(Case(cid, "duration", "duration", f"{pname}_f{fn}", prompt,
                                  mk_params(frame_num=fn, seed=seeds[0]), seeds[0]))

    # ---- parameter sub-sweep (steps + guidance, one knob at a time)
    ps = cfg.get("param_sweep")
    if ps:
        for src in ps["cases"]:
            prompt = prompt_by_key[src]
            short = src.split(".")[-1]
            for st in ps["steps"]:                       # vary steps @ default guide
                cid = f"param.{short}.steps{st}"
                cases.append(Case(cid, "param", "param", f"{short}_steps{st}", prompt,
                                  mk_params(steps=st, seed=seeds[0]), seeds[0]))
            for g in ps["guide_scale"]:                  # vary guide @ default steps
                if g is None:
                    continue                              # default already covered by steps40
                cid = f"param.{short}.guide{g}"
                cases.append(Case(cid, "param", "param", f"{short}_guide{g}", prompt,
                                  mk_params(guide_scale=g, seed=seeds[0]), seeds[0]))

    return cases


# ------------------------------------------------------------------- reporting
def fmt_hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:d}h{(s % 3600) // 60:02d}m{s % 60:02d}s"


def print_estimate(cases: list[Case], run_id: str, will_run: bool):
    by_group: dict[str, list[Case]] = {}
    for c in cases:
        by_group.setdefault(c.group, []).append(c)
    print(f"\n=== Matrix plan (run_id={run_id}) ===")
    print(f"{'group':<12} {'cases':>5} {'est':>10}")
    print("-" * 30)
    total = 0.0
    for g, cs in by_group.items():
        gt = sum(c.est for c in cs)
        total += gt
        print(f"{g:<12} {len(cs):>5} {fmt_hms(gt):>10}")
    print("-" * 30)
    print(f"{'TOTAL':<12} {len(cases):>5} {fmt_hms(total):>10}  (+~{int(MODEL_LOAD_S)}s load)")
    print(f"\nEstimate is token-based (calibrated from 480p/17f smoke); SDPA attention is")
    print(f"super-linear so 720p/long clips will run somewhat longer. Auto-refines during run.")
    if not will_run:
        print(f"\nThis is an estimate only. Re-run with --yes to start (or add --only <group>).")


def list_cases(cases: list[Case]):
    print(f"\n=== {len(cases)} cases ===")
    for c in cases:
        p = c.params
        g = p["guide_scale"] if p["guide_scale"] is not None else "def"
        print(f"[{c.group:<9}] {c.case_id:<34} {p['size']} f{p['frame_num']} "
              f"st{p['steps']} g{g} s{c.seed} ~{fmt_hms(c.est)}")
        print(f"            \"{c.prompt}\"")


# ------------------------------------------------------------------- execution
def extract_frames(mp4_path: str, frames_dir: str):
    import cv2
    os.makedirs(frames_dir, exist_ok=True)
    cap = cv2.VideoCapture(mp4_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    picks = {"first": 0, "mid": max(0, n // 2), "last": max(0, n - 1)}
    for label, idx in picks.items():
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            cv2.imwrite(os.path.join(frames_dir, f"{label}.png"), frame)
    cap.release()


MANIFEST_FIELDS = [
    "case_id", "group", "axis", "variant", "model", "variant_ckpt", "size",
    "width", "height", "frame_num", "fps", "steps", "guide_scale", "shift",
    "solver", "seed", "init_image", "gen_seconds", "peak_vram_gb", "mp4_path",
    "code_commit", "timestamp", "status", "prompt",
]


def append_manifest(path: str, row: dict):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in MANIFEST_FIELDS})


def run(cases: list[Case], cfg: dict, run_dir: str, manifest_path: str):
    global K_S_PER_KTOK_STEP
    from models import GenParams, get_model

    mcfg = cfg["model"]
    model = get_model(mcfg["name"], mcfg["variant"])
    print(f"\nLoading {mcfg['name']}/{mcfg['variant']} ...", flush=True)
    model.load()
    commit = model.code_version()

    todo = [c for c in cases if not os.path.exists(
        os.path.join(run_dir, c.case_id, "video.mp4"))]
    skipped = len(cases) - len(todo)
    print(f"{len(cases)} cases, {skipped} already done, {len(todo)} to run.\n", flush=True)

    done_s = 0.0
    for i, c in enumerate(todo, 1):
        case_dir = os.path.join(run_dir, c.case_id)
        os.makedirs(case_dir, exist_ok=True)
        mp4 = os.path.join(case_dir, "video.mp4")
        rem = sum(x.est for x in todo[i - 1:])
        print(f"[{i}/{len(todo)}] {c.case_id}  (~{fmt_hms(c.est)}; ~{fmt_hms(rem)} left) ...",
              flush=True)
        params = GenParams(**c.params)
        try:
            res = model.generate(c.prompt, params, init_image=c.init_image, save_path=mp4)
        except Exception as e:
            print(f"    FAILED: {type(e).__name__}: {str(e)[:160]}", flush=True)
            append_manifest(manifest_path, {
                "case_id": c.case_id, "group": c.group, "axis": c.axis, "variant": c.variant,
                "model": mcfg["name"], "variant_ckpt": mcfg["variant"], "size": c.params["size"],
                "frame_num": c.params["frame_num"], "steps": c.params["steps"], "seed": c.seed,
                "code_commit": commit, "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                "status": f"ERROR:{type(e).__name__}", "prompt": c.prompt})
            continue

        extract_frames(mp4, os.path.join(case_dir, "frames"))
        meta = {
            "case_id": c.case_id, "group": c.group, "axis": c.axis, "variant": c.variant,
            "model": mcfg["name"], "variant_ckpt": mcfg["variant"],
            "prompt": c.prompt, "init_image": c.init_image,
            "params": c.params, "result": res.to_dict(),
            "code_commit": commit,
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        }
        with open(os.path.join(case_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        append_manifest(manifest_path, {
            "case_id": c.case_id, "group": c.group, "axis": c.axis, "variant": c.variant,
            "model": mcfg["name"], "variant_ckpt": mcfg["variant"], "size": c.params["size"],
            "width": res.width, "height": res.height, "frame_num": res.frames, "fps": res.fps,
            "steps": res.extra.get("steps"), "guide_scale": res.extra.get("guide_scale"),
            "shift": res.extra.get("shift"), "solver": c.params["solver"], "seed": c.seed,
            "init_image": c.init_image or "", "gen_seconds": round(res.gen_seconds, 1),
            "peak_vram_gb": round(res.peak_vram_gb, 2), "mp4_path": mp4, "code_commit": commit,
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"), "status": "ok",
            "prompt": c.prompt})

        # refine calibration from the real timing
        toks = wan_tokens(c.params["size"], res.frames)
        if toks > 0 and res.gen_seconds > PER_CASE_OVERHEAD_S:
            K_S_PER_KTOK_STEP = 0.7 * K_S_PER_KTOK_STEP + 0.3 * (
                (res.gen_seconds - PER_CASE_OVERHEAD_S) / (res.extra["steps"] * toks / 1000.0))
        done_s += res.gen_seconds
        print(f"    done {fmt_hms(res.gen_seconds)}  peak {res.peak_vram_gb:.1f}GB  "
              f"{res.frames}f {res.width}x{res.height}", flush=True)

    print(f"\nAll done. {len(todo)} generated in {fmt_hms(done_s)}. Manifest: {manifest_path}")


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Run the Phase 1 baseline matrix.")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--outputs-root", default=DEFAULT_OUTPUTS)
    ap.add_argument("--run-id", default=None, help="default: <model>_<variant> (stable for resume)")
    ap.add_argument("--only", default=None, help="filter by group, e.g. A_motion / duration / param / combined")
    ap.add_argument("--dry-run", action="store_true", help="enumerate + estimate + list prompts, no GPU")
    ap.add_argument("--list", action="store_true", help="print every composed prompt")
    ap.add_argument("--yes", action="store_true", help="actually run (otherwise estimate only)")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    cases = expand(cfg)
    if args.only:
        cases = [c for c in cases if c.group == args.only or c.axis == args.only]
        if not cases:
            print(f"No cases match --only {args.only}")
            sys.exit(1)

    run_id = args.run_id or f"{cfg['model']['name']}_{cfg['model']['variant']}"
    run_dir = os.path.join(args.outputs_root, run_id)
    manifest_path = os.path.join(run_dir, "manifest.csv")

    will_run = args.yes and not args.dry_run
    print_estimate(cases, run_id, will_run)
    if args.list or args.dry_run:
        list_cases(cases)
    if not will_run:
        return

    os.makedirs(run_dir, exist_ok=True)
    run(cases, cfg, run_dir, manifest_path)


if __name__ == "__main__":
    main()
