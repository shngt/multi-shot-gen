"""Wan2.2 adapter implementing the VideoModel interface.

Wraps the in-repo `WanT2V` pipeline (and, when given an init_image, `WanI2V`).
Loads each requested pipeline once and reuses it across generations. Captures
wall-clock generation time and peak VRAM per call.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import Optional

from .base import GenParams, GenResult, VideoModel

# Repo + weights live next to the baselines/ dir, under multi-shot-video/Wan2.2.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_WAN_REPO = os.path.join(_PROJECT_ROOT, "Wan2.2")
_WEIGHTS = os.path.join(_WAN_REPO, "weights")

_CKPT_DIRS = {
    "t2v-A14B": os.path.join(_WEIGHTS, "Wan2.2-T2V-A14B"),
    "i2v-A14B": os.path.join(_WEIGHTS, "Wan2.2-I2V-A14B"),
    "ti2v-5B": os.path.join(_WEIGHTS, "Wan2.2-TI2V-5B"),
}


def _git_commit(path: str) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", path, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return "nogit"


class Wan22(VideoModel):
    name = "wan2.2"

    def __init__(self, variant: str = "t2v-A14B", device_id: int = 0,
                 t5_cpu: bool = True, offload_model: bool = False,
                 convert_model_dtype: bool = True):
        assert variant in _CKPT_DIRS, f"unknown variant {variant}; have {list(_CKPT_DIRS)}"
        self.variant = variant
        self.device_id = device_id
        self.t5_cpu = t5_cpu
        self.offload_model = offload_model
        self.convert_model_dtype = convert_model_dtype
        self._pipe = None
        self._cfg = None
        self._torch = None
        self._size_cfgs = None
        self._save_video = None

    # ------------------------------------------------------------------ load
    def load(self) -> None:
        if self._pipe is not None:
            return
        if _WAN_REPO not in sys.path:
            sys.path.insert(0, _WAN_REPO)
        import torch
        import wan
        from wan.configs import WAN_CONFIGS, SIZE_CONFIGS
        from wan.utils.utils import save_video

        self._torch = torch
        self._size_cfgs = SIZE_CONFIGS
        self._save_video = save_video
        self._cfg = WAN_CONFIGS[self.variant]

        if "t2v" in self.variant:
            cls = wan.WanT2V
        elif "i2v" in self.variant:
            cls = wan.WanI2V
        else:
            cls = wan.WanTI2V
        self._pipe = cls(
            config=self._cfg, checkpoint_dir=_CKPT_DIRS[self.variant],
            device_id=self.device_id, rank=0,
            t5_fsdp=False, dit_fsdp=False, use_sp=False,
            t5_cpu=self.t5_cpu, convert_model_dtype=self.convert_model_dtype,
        )

    def supported_sizes(self) -> list[str]:
        if _WAN_REPO not in sys.path:
            sys.path.insert(0, _WAN_REPO)
        from wan.configs import SUPPORTED_SIZES
        return list(SUPPORTED_SIZES[self.variant])

    def code_version(self) -> str:
        return _git_commit(_WAN_REPO)

    # -------------------------------------------------------------- generate
    def generate(self, prompt: str, params: GenParams,
                 init_image: Optional[str] = None,
                 save_path: Optional[str] = None) -> GenResult:
        if self._pipe is None:
            self.load()
        torch = self._torch
        cfg = self._cfg
        size_wh = self._size_cfgs[params.size]

        steps = params.steps or cfg.sample_steps
        shift = params.shift if params.shift is not None else cfg.sample_shift
        guide = params.guide_scale if params.guide_scale is not None else cfg.sample_guide_scale
        n_prompt = params.negative_prompt if params.negative_prompt is not None else ""

        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()

        gen_kwargs = dict(
            frame_num=params.frame_num, shift=shift, sample_solver=params.solver,
            sampling_steps=steps, guide_scale=guide, n_prompt=n_prompt,
            seed=params.seed, offload_model=self.offload_model,
        )
        if "i2v" in self.variant:
            from PIL import Image
            assert init_image, "i2v requires init_image"
            img = Image.open(init_image).convert("RGB")
            from wan.configs import MAX_AREA_CONFIGS
            video = self._pipe.generate(prompt, img,
                                        max_area=MAX_AREA_CONFIGS[params.size], **gen_kwargs)
        else:
            video = self._pipe.generate(prompt, size=size_wh, **gen_kwargs)

        torch.cuda.synchronize()
        gen_s = time.time() - t0
        peak_gb = torch.cuda.max_memory_reserved() / 1e9

        if save_path is None:
            save_path = f"/tmp/wan22_{int(time.time())}.mp4"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        self._save_video(tensor=video[None], save_file=save_path, fps=cfg.sample_fps,
                         nrow=1, normalize=True, value_range=(-1, 1))

        c, n, h, w = video.shape
        del video
        torch.cuda.empty_cache()
        return GenResult(
            mp4_path=save_path, gen_seconds=gen_s, peak_vram_gb=peak_gb,
            fps=int(cfg.sample_fps), frames=int(n), width=int(w), height=int(h),
            extra={"steps": steps, "shift": shift, "guide_scale": guide,
                   "offload_model": self.offload_model, "t5_cpu": self.t5_cpu},
        )
