#!/usr/bin/env python
"""Compare full-length (81-frame) T2V at two resolutions, same seed/prompt as the
smoke test, to check whether the early-frame quality ramp was a frame-count
artifact. Loads the model once, generates both sequentially."""
import os
import sys
import time

import torch

ROOT = "/scratch/09030/shngt/multi-shot-video"
sys.path.insert(0, f"{ROOT}/Wan2.2")

import wan
from wan.configs import WAN_CONFIGS, SIZE_CONFIGS
from wan.utils.utils import save_video

TASK = "t2v-A14B"
CKPT = f"{ROOT}/Wan2.2/weights/Wan2.2-T2V-A14B"
PROMPT = ("a woman with curly red hair in a yellow raincoat stands in a quiet "
          "alley, gentle rain, cinematic")
SEED = 42
FRAMES = 81                              # the model's trained length
RUNS = [
    ("832*480",  f"{ROOT}/outputs/cmp_t2v_832x480_f81_seed42.mp4"),
    ("1280*720", f"{ROOT}/outputs/cmp_t2v_1280x720_f81_seed42.mp4"),
]

os.makedirs(f"{ROOT}/outputs", exist_ok=True)
cfg = WAN_CONFIGS[TASK]

t0 = time.time()
pipe = wan.WanT2V(
    config=cfg, checkpoint_dir=CKPT, device_id=0, rank=0,
    t5_fsdp=False, dit_fsdp=False, use_sp=False,
    t5_cpu=True, convert_model_dtype=True,
)
print(f"LOAD_S={time.time() - t0:.1f}", flush=True)

for size, save in RUNS:
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    video = pipe.generate(
        PROMPT, size=SIZE_CONFIGS[size], frame_num=FRAMES,
        shift=cfg.sample_shift, sample_solver="unipc",
        sampling_steps=cfg.sample_steps, guide_scale=cfg.sample_guide_scale,
        seed=SEED, offload_model=False,
    )
    torch.cuda.synchronize()
    gen = time.time() - t1
    save_video(tensor=video[None], save_file=save, fps=cfg.sample_fps,
               nrow=1, normalize=True, value_range=(-1, 1))
    c, n, h, w = video.shape
    print(f"=== RUN {size} ===", flush=True)
    print(f"SAVE={save}", flush=True)
    print(f"FRAMES={n}  RES_WxH={w}x{h}  FPS={cfg.sample_fps}  "
          f"GEN_S={gen:.1f}  PEAK_RESERVED_GB={torch.cuda.max_memory_reserved()/1e9:.2f}",
          flush=True)
    del video
    torch.cuda.empty_cache()

print("ALL DONE", flush=True)
