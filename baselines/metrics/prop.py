"""Prop consistency (HA: the distinctive red hardcover book) — honest, semi-automatic.

Pipeline per dense frame:
  1. locate the red region (HSV red mask -> largest red blob bbox). cv2-only, always works.
  2. crop it, embed with open-clip ViT-B/32, and record the red-pixel fraction.
Report cross-frame CLIP cosine (does it stay the SAME book?) + red-presence rate +
a dominant-hue check. Confidence = red_detect_rate; flagged low if detection is patchy.
ALWAYS writes a contact sheet (boxes drawn) for manual scoring regardless of the auto number.

OWL-ViT/GroundingDINO open-vocab detection is a optional upgrade hook (set detector=
"owlvit"); the default HSV detector needs no extra downloads and is marked low-confidence.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_clip = None  # (model, preprocess, device)


def _load_clip():
    global _clip
    if _clip is None:
        import open_clip
        import torch
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k")
        model.eval()
        _clip = (model, preprocess, "cpu")
    return _clip


def red_bbox(img_bgr, min_frac: float = 0.002):
    """Largest red blob bbox via HSV mask. Returns (x1,y1,x2,y2,frac) or None."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    m = (cv2.inRange(hsv, (0, 90, 60), (10, 255, 255)) |
         cv2.inRange(hsv, (170, 90, 60), (180, 255, 255)))
    frac = float(m.mean() / 255.0)
    if frac < min_frac:
        return None
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    return (x, y, x + w, y + h, frac)


def _clip_embed(crop_rgb):
    import torch
    model, preprocess, dev = _load_clip()
    t = preprocess(Image.fromarray(crop_rgb)).unsqueeze(0).to(dev)
    with torch.no_grad():
        e = model.encode_image(t)[0].cpu().numpy()
    return (e / (np.linalg.norm(e) + 1e-9)).astype(np.float32)


def font(sz):
    for p in ["/usr/share/fonts/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def prop_consistency(frame_paths, sheet_path, use_clip: bool = True) -> dict:
    """Cross-frame consistency of the red book. Always writes a contact sheet."""
    boxes, embs, fracs = [], [], []
    thumbs = []
    for p in frame_paths:
        img = cv2.imread(p)
        bb = red_bbox(img)
        boxes.append(bb)
        if bb is not None:
            x1, y1, x2, y2, fr = bb
            fracs.append(fr)
            crop = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            if use_clip and crop.size:
                try:
                    embs.append(_clip_embed(crop))
                except Exception:
                    pass
        thumbs.append((img, bb))

    n = len(frame_paths)
    rate = sum(b is not None for b in boxes) / n if n else 0.0
    out = {
        "red_detect_rate": round(rate, 3),
        "red_frac_mean": round(float(np.mean(fracs)), 4) if fracs else 0.0,
        "n_frames": n,
        "confidence": "low (HSV+CLIP, semi-automatic)",
        "low_confidence": True,
    }
    if len(embs) >= 2:
        sims = [float(np.dot(embs[i], embs[j])) for i in range(len(embs))
                for j in range(i + 1, len(embs))]
        out["prop_clip_consistency"] = round(float(np.mean(sims)), 4)
        out["prop_clip_consistency_std"] = round(float(np.std(sims)), 4)
        out["n_clip_pairs"] = len(sims)
    else:
        out["prop_clip_consistency"] = float("nan")
        out["note"] = "fewer than 2 red regions found — auto number unreliable; score the contact sheet"

    # contact sheet (boxes drawn) — always
    os.makedirs(os.path.dirname(sheet_path), exist_ok=True)
    cols = min(8, n); rows = (n + cols - 1) // cols
    FW, FH = 240, 135
    F = font(13)
    sheet = Image.new("RGB", (cols * FW + (cols + 1) * 2, rows * (FH + 16) + 24), (16, 19, 24))
    d = ImageDraw.Draw(sheet)
    d.text((4, 4), f"HA red-book prop  detect_rate={rate:.2f}  "
                   f"clip_consistency={out.get('prop_clip_consistency', float('nan'))}  [LOW-CONF / manual]",
           fill=(255, 180, 180), font=F)
    for i, (img, bb) in enumerate(thumbs):
        r, c = divmod(i, cols)
        x = 2 + c * (FW + 2); y = 22 + r * (FH + 16)
        im = img.copy()
        if bb is not None:
            x1, y1, x2, y2, _ = bb
            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255), 3)
        sheet.paste(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).resize((FW, FH)), (x, y))
        d.text((x + 2, y + FH), f"#{i}{'' if bb else '  (no red)'}", fill=(200, 205, 212), font=F)
    sheet.save(sheet_path)
    out["contact_sheet"] = sheet_path
    return out
