#!/usr/bin/env python
"""Build DENSE contact sheets (N evenly-spaced frames per clip) for visual review.

First/mid/last is too coarse for temporal claims — it skips in-between beats and
mistakes texture shimmer for stability (or vice versa). This extracts N frames
straight from each mp4 so motion, action sequencing, and frame-to-frame stability
are all visible. Writes per-axis sheets into outputs/<run_id>/_review/.

    python make_contact_sheets.py            # default N=8
    python make_contact_sheets.py --n 10 --run-id wan2.2_t2v-A14B

Not a deliverable — an inspection aid for the capability report.
"""
import argparse, csv, glob, os, re, subprocess
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont

FW = 200                       # per-frame width in the sheet
FH = round(FW * 480 / 832)     # keep aspect (~115)
LBL = 22                       # case label-bar height
IDXH = 15                      # per-frame index caption
PAD = 2

def font(sz):
    for p in ["/usr/share/fonts/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()

F = font(13); FB = font(14)

def natkey(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

def extract(root, case_dir, total, n, tmp):
    """Pull n evenly-spaced frames from the clip. Returns (files, indices)."""
    os.makedirs(tmp, exist_ok=True)
    n = min(n, total)
    idx = sorted({round(i * (total - 1) / (n - 1)) for i in range(n)}) if n > 1 else [0]
    sel = "+".join(rf"eq(n\,{i})" for i in idx)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i",
         os.path.join(root, case_dir, "video.mp4"),
         "-vf", f"select='{sel}'", "-vsync", "0", os.path.join(tmp, "f_%03d.png")],
        check=True)
    return sorted(glob.glob(os.path.join(tmp, "*.png"))), idx

def sheet(root, name, cases, title, n):
    """cases: list of dicts {_dir,label,total}. One row per case, n frames wide."""
    cols = n
    W = cols * FW + (cols + 1) * PAD
    head = 22
    rowh = LBL + FH + IDXH + PAD
    H = head + len(cases) * rowh + PAD
    img = Image.new("RGB", (W, H), (16, 19, 24))
    d = ImageDraw.Draw(img)
    d.text((PAD, 4), f"{title}   ({n} frames/clip, evenly spaced)", fill=(230, 235, 240), font=FB)
    y = head
    tmpbase = os.path.join(root, "_review", f"_tmp_{name}")
    for ci, case in enumerate(cases):
        tmp = f"{tmpbase}_{ci}"
        files, idx = extract(root, case["_dir"], case["total"], n, tmp)
        d.rectangle([PAD, y, W - PAD, y + LBL - 2], fill=(30, 36, 45))
        d.text((PAD + 6, y + 3), case["label"], fill=(220, 225, 232), font=F)
        yy = y + LBL
        for i, fp in enumerate(files):
            x = PAD + i * (FW + PAD)
            img.paste(Image.open(fp).convert("RGB").resize((FW, FH)), (x, yy))
            d.text((x + 3, yy + FH + 1), f"#{idx[i]}", fill=(150, 160, 172), font=F)
            os.remove(fp)
        os.rmdir(tmp)
        y += rowh
    p = os.path.join(root, "_review", f"{name}.png")
    img.save(p)
    print("wrote", p, img.size)

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="wan2.2_t2v-A14B")
    ap.add_argument("--n", type=int, default=8, help="frames per clip")
    args = ap.parse_args()

    root = os.path.join(here, "outputs", args.run_id)
    os.makedirs(os.path.join(root, "_review"), exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(root, "manifest.csv"))))
    for r in rows:
        r["_dir"] = os.path.basename(os.path.dirname(r["mp4_path"]))
        r["_total"] = int(float(r["frame_num"]))
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)

    def mk(group, picker=None, namesfx="", titlesfx=""):
        rs = [r for r in by_group[group] if (picker is None or picker(r))]
        rs = sorted(rs, key=lambda r: natkey(r["_dir"]))
        cases = [{"_dir": r["_dir"], "total": r["_total"],
                  "label": f'{r["variant"]}  [seed {r["seed"]}, {r["frame_num"]}f, steps {r["steps"]}, g{r["guide_scale"]}]'}
                 for r in rs]
        sheet(root, group + namesfx, cases, group + titlesfx, args.n)

    for g in ["A_motion", "B_count", "C_action", "D_background", "E_camera", "F_style", "combined"]:
        mk(g)
    mk("duration", lambda r: "low_motion" in r["_dir"], "_low", "  (low-motion / anchor walk)")
    mk("duration", lambda r: "high_motion" in r["_dir"], "_high", "  (high-motion / running)")
    mk("param", lambda r: "steps" in r["_dir"], "_steps", "  (steps sweep)")
    mk("param", lambda r: "guide" in r["_dir"], "_guide", "  (guidance sweep)")

if __name__ == "__main__":
    main()
