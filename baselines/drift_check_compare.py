#!/usr/bin/env python
"""Drift check: compare the Study 2 re-run of the Study 1 redhead-alone case to the
stored Study 1 clip. Same prompt/params/seed/code/hardware should reproduce it.

Reports per-frame SSIM + MSE on temporally-aligned frames and builds a side-by-side
contact sheet. CPU-only (cv2 + skimage + PIL), so it runs on the gg node.

  python drift_check_compare.py
Verdict heuristic: mean SSIM > 0.97 = reproduced (deterministic); 0.85-0.97 =
same character/composition, minor nondeterminism; < 0.85 = investigate (drift).
"""
import os
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
STORED = os.path.join(HERE, "outputs/wan2.2_t2v-A14B/B_count.B1_anchor.s42/video.mp4")
NEW = os.path.join(HERE, "outputs/wan2.2_t2v-A14B_study2/drift.S1_redhead_anchor/video.mp4")
OUT = os.path.join(HERE, "outputs/wan2.2_t2v-A14B_study2/_review/drift_check.png")


def read_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def font(sz):
    for p in ["/usr/share/fonts/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def main():
    for p in (STORED, NEW):
        if not os.path.exists(p):
            raise SystemExit(f"missing clip: {p}")
    a, b = read_frames(STORED), read_frames(NEW)
    n = min(len(a), len(b))
    print(f"stored={len(a)} frames, new={len(b)} frames, comparing {n}")

    ss, ms = [], []
    for i in range(n):
        fa, fb = a[i], b[i]
        if fa.shape != fb.shape:
            fb = cv2.resize(fb, (fa.shape[1], fa.shape[0]))
        ss.append(ssim(fa, fb, channel_axis=2))
        ms.append(float(np.mean((fa.astype(np.float32) - fb.astype(np.float32)) ** 2)))
    ss, ms = np.array(ss), np.array(ms)
    print(f"SSIM  mean={ss.mean():.4f}  min={ss.min():.4f}  max={ss.max():.4f}")
    print(f"MSE   mean={ms.mean():.1f}  (0=identical)")
    verdict = ("REPRODUCED (deterministic)" if ss.mean() > 0.97
               else "SAME character/composition, minor nondeterminism" if ss.mean() > 0.85
               else "INVESTIGATE — possible environment drift")
    print(f"VERDICT: {verdict}")

    # side-by-side contact sheet: first/mid/last, stored (top) vs new (bottom)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    picks = {"first": 0, "mid": n // 2, "last": n - 1}
    FW, FH = 360, round(360 * a[0].shape[0] / a[0].shape[1])
    F = font(15)
    W = 3 * FW + 4 * 3
    H = 2 * FH + 60
    img = Image.new("RGB", (W, H), (16, 19, 24))
    d = ImageDraw.Draw(img)
    d.text((4, 4), f"DRIFT CHECK  mean SSIM={ss.mean():.4f}  -> {verdict}", fill=(230, 235, 240), font=F)
    for row, (label, frames) in enumerate([("STORED Study1", a), ("NEW Study2", b)]):
        y = 26 + row * (FH + 20)
        d.text((4, y - 16), label, fill=(120, 170, 255), font=F)
        for col, (name, idx) in enumerate(picks.items()):
            x = 3 + col * (FW + 3)
            fr = Image.fromarray(frames[idx]).resize((FW, FH))
            img.paste(fr, (x, y))
            d.text((x + 4, y + 2), f"{name} #{idx}", fill=(255, 255, 255), font=F)
    img.save(OUT)
    print(f"contact sheet -> {OUT}")


if __name__ == "__main__":
    main()
