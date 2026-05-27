#!/usr/bin/env python
"""Quick dense contact sheets for Study 2 visual grounding (from frames_dense/)."""
import glob, os
from PIL import Image, ImageDraw, ImageFont
RUN = "outputs/wan2.2_t2v-A14B_study2"
OUT = os.path.join(RUN, "_review"); os.makedirs(OUT, exist_ok=True)
FW = 300; FH = round(FW * 480 / 832)
def fnt(s):
    for p in ["/usr/share/fonts/dejavu/DejaVuSans.ttf","/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(p): return ImageFont.truetype(p, s)
    return ImageFont.load_default()
F = fnt(14)
def sheet(name, rows, every=2):
    """rows: list of (label, case_dir). Show every-nth dense frame."""
    blocks=[]
    for label, cdir in rows:
        fs=sorted(glob.glob(os.path.join(RUN,cdir,"frames_dense","f_*.png")))[::every]
        blocks.append((label,fs))
    ncol=max(len(fs) for _,fs in blocks)
    W=ncol*FW+(ncol+1)*2; H=len(blocks)*(FH+20)+4
    img=Image.new("RGB",(W,H),(16,19,24)); d=ImageDraw.Draw(img)
    for r,(label,fs) in enumerate(blocks):
        y=r*(FH+20)+18; d.text((4,y-15),label,fill=(120,200,255),font=F)
        for c,fp in enumerate(fs):
            img.paste(Image.open(fp).convert("RGB").resize((FW,FH)),(2+c*(FW+2),y))
    p=os.path.join(OUT,f"{name}.png"); img.save(p); print("wrote",p,img.size)

sheet("anchor2_variance",[("variance s42",  "variance.anchor2_static.s42"),
                          ("variance s1234","variance.anchor2_static.s1234"),
                          ("variance s7",   "variance.anchor2_static.s7")], every=3)
sheet("HA_handoff",[("HA s42","stress.HA_prop_handoff.s42"),
                    ("HA s1234","stress.HA_prop_handoff.s1234"),
                    ("HA s7","stress.HA_prop_handoff.s7")], every=2)
sheet("HB_similar_men",[("HB s42","stress.HB_similar_men.s42"),
                        ("HB s1234","stress.HB_similar_men.s1234"),
                        ("HB s7","stress.HB_similar_men.s7")], every=2)
sheet("HC_HD_HE",[("HC occlusion","stress.HC_occlusion"),
                  ("HD three_person","stress.HD_three_person"),
                  ("HE lighting s42","stress.HE_lighting.s42")], every=2)
sheet("single_turn_walk",[("single turn","single.anchor2_turn"),
                          ("single walk","single.anchor2_walk"),
                          ("ref static","ref.anchor2_static")], every=2)
