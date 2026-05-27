#!/usr/bin/env python
"""Smoke test: one short T2V clip at the smallest supported size, fixed seed.
Reports wall-clock (load vs generate), peak VRAM, and output tensor shape.
"""
import os
import sys
import time

import torch

ROOT = "/scratch/09030/shngt/multi-shot-video"
sys.path.insert(0, f"{ROOT}/Wan2.2")  # make the `wan` package importable

import wan
from wan.configs import WAN_CONFIGS, SIZE_CONFIGS
from wan.utils.utils import save_video

TASK = "t2v-A14B"
SIZE = "832*480"                       # smallest supported size for t2v-A14B
CKPT = f"{ROOT}/Wan2.2/weights/Wan2.2-T2V-A14B"
PROMPT = ("a woman with curly red hair in a yellow raincoat stands in a quiet "
          "alley, gentle rain, cinematic")
FRAME_NUM = 17                          # short clip (4n+1); ~1s @ 16fps
SEED = 42
SAVE = f"{ROOT}/outputs/smoke_t2v_832x480_f17_seed42.mp4"

os.makedirs(os.path.dirname(SAVE), exist_ok=True)
cfg = WAN_CONFIGS[TASK]

torch.cuda.reset_peak_memory_stats()
wall0 = time.time()

t0 = time.time()
pipe = wan.WanT2V(
    config=cfg, checkpoint_dir=CKPT, device_id=0, rank=0,
    t5_fsdp=False, dit_fsdp=False, use_sp=False,
    t5_cpu=True, convert_model_dtype=True,
)
load_s = time.time() - t0

t1 = time.time()
video = pipe.generate(
    PROMPT,
    size=SIZE_CONFIGS[SIZE],
    frame_num=FRAME_NUM,
    shift=cfg.sample_shift,
    sample_solver="unipc",
    sampling_steps=cfg.sample_steps,
    guide_scale=cfg.sample_guide_scale,
    seed=SEED,
    offload_model=False,
)
torch.cuda.synchronize()
gen_s = time.time() - t1

save_video(tensor=video[None], save_file=SAVE, fps=cfg.sample_fps,
           nrow=1, normalize=True, value_range=(-1, 1))
wall_s = time.time() - wall0

c, n, h, w = video.shape
print("=== SMOKE RESULT ===")
print(f"SAVE={SAVE}")
print(f"SHAPE_CNHW={(c, n, h, w)}")
print(f"FRAMES={n}  RES_WxH={w}x{h}  FPS={cfg.sample_fps}")
print(f"STEPS={cfg.sample_steps}  SHIFT={cfg.sample_shift}  "
      f"GUIDE={cfg.sample_guide_scale}  SEED={SEED}")
print(f"LOAD_S={load_s:.1f}  GEN_S={gen_s:.1f}  WALL_S={wall_s:.1f}")
print(f"PEAK_ALLOC_GB={torch.cuda.max_memory_allocated()/1e9:.2f}  "
      f"PEAK_RESERVED_GB={torch.cuda.max_memory_reserved()/1e9:.2f}")
