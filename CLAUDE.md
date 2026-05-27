# multi-shot-video — Wan2.2 setup notes

Local clone of https://github.com/Wan-Video/Wan2.2 plus pre-downloaded weights.

## Layout

```
Wan2.2/                      cloned repo (generate.py, wan/, requirements.txt, …)
Wan2.2/weights/
  Wan2.2-TI2V-5B/             26 G — text+image→video, 24 GB GPU OK
  Wan2.2-T2V-A14B/           118 G — text→video, MoE (high+low noise), ~80 GB GPU
  Wan2.2-I2V-A14B/           118 G — image→video, MoE
run_inference.sh             wrapper around Wan2.2/generate.py per variant
download_weights.py          resumable per-file downloader (idempotent re-runs)
download_weights.sh          earlier bash version, superseded — kept for reference
```

Total ≈ 261 G.

## Python environment

**Use the existing conda env `cfg`** — it has the full Wan2.2 stack and is ready:
```bash
conda activate cfg     # or: /home1/09030/shngt/work/miniconda3/envs/cfg/bin/python
```
Key versions: python 3.10, torch 2.6.0+cu126 (aarch64 CUDA), torchvision 0.21,
diffusers 0.33.1, transformers 4.51.3, tokenizers 0.21.1, accelerate 1.6.0,
**numpy 2.1.2**, scipy 1.15.2, easydict 1.13.

### Study 2 metrics deps (added 2026-05-22, Wan stack verified intact)
Identity metrics use **InsightFace `buffalo_l`** (ArcFace 512-d) via **onnxruntime** (CPU).
Installed into cfg: `onnxruntime 1.23.2`, `onnx 1.21.0`, `insightface 0.7.3` (built from
source, aarch64 wheel cached), `albumentations 2.0.8` + **`albucore==0.0.24`** (pinned —
0.1.x triggers a `numpy.uint32 KeyError`), `pydantic 2.x`, `prettytable`, `simsimd`,
`stringzilla`. **protobuf bumped 3.20.3 → 7.35.0** — verified harmless: transformers
4.51.3 imports and the umt5-xxl fast tokenizer loads fine (Wan text encoding unaffected).
`cv2` now reports 4.13 (opencv-python-headless pulled by albumentations); `run_matrix.py`
frame extraction still works. **numpy 2.1.2 / torch 2.6.0 / diffusers 0.33.1 /
transformers 4.51.3 all unchanged.** buffalo_l cached at `~/.insightface/models/buffalo_l/`.
Engine wrapper: `baselines/metrics/face_engine.py` (CPU `ctx_id=-1`; works on the gg node).

Notes:
- Wan2.2's `requirements.txt` pins `numpy<2`, but the code uses no numpy-2.0-
  removed APIs, so it runs fine on numpy 2.x. Do **not** downgrade numpy in cfg —
  the whole compiled stack (numba/sklearn/pandas/pyarrow/scipy) is built for
  numpy 2.x. (cfg was previously broken by a half-finished numpy 2.1.2->1.26.4
  downgrade; that has been repaired by restoring numpy 2.1.2.)
- `flash_attn` is **not** installed. As shipped, the repo actually *requires* it:
  `wan/modules/model.py` imported `flash_attention` directly (lines 145/175) and
  hard-asserts, bypassing the SDPA fallback in `attention()`. **Local repo patch
  applied**: `model.py` now imports `attention as flash_attention`, so it falls
  back to torch SDPA (exact attention, just slower). flash-attn is therefore a
  genuine optional speedup; if you want it, compile on a **GH200 node** (nvcc +
  GPU; never the login node — it OOMs).
- `import wan` calls `torch.cuda.current_device()` at import time
  (`wan/modules/t5.py:478`), so it only imports **on a GPU node**. All smoke-tests
  of the pipeline must run inside `idev`/`sbatch` on GH200, never the login node.
- Do **not** run `pip install -r requirements.txt` into cfg — it would try to
  force numpy<2 and re-break the env. Deps are already satisfied.

### Local repo patches (in this clone, not upstream)
Both reversible; made to run T2V/I2V/TI2V in this env:
1. `Wan2.2/wan/modules/model.py` — `from .attention import attention as
   flash_attention` (SDPA fallback; see above).
2. `Wan2.2/wan/__init__.py` — `WanS2V`/`WanAnimate` imports wrapped in try/except.
   They pull in `decord`, whose custom aarch64 build in cfg is broken by an ffmpeg
   mismatch (`libavfilter.so.7: undefined symbol av_gcd_q`). Not needed for
   T2V/I2V/TI2V. If you ever need S2V/Animate, fix decord/ffmpeg first.

The S2V-14B / Animate-14B variants are **not** downloaded.

## Verified smoke test (baseline perf reference)
`smoke_t2v.py` — t2v-A14B, 832×480, 17 frames, seed 42, 40 steps, SDPA, on GH200
120GB: produced a valid 17-frame / 832×480 / 16 fps mp4. Load 243 s (≈67 GB
weights from Lustre) + generate 206 s (≈5.1 s/step) = 449 s wall; **peak VRAM
41.9 GB reserved** (one 14B expert on GPU at a time, T5 on CPU). Amortize the load
by generating many clips per process in a sweep.

## Inference

```bash
./run_inference.sh ti2v "<prompt>"
./run_inference.sh t2v  "<prompt>"
./run_inference.sh i2v  "<prompt>" --image path/to/img.jpg
```

The wrapper applies 24 GB-friendly flags by default (`--offload_model True
--convert_model_dtype --t5_cpu`). On a single 80 GB GPU you can drop them; for
multi-GPU use torchrun directly:

```bash
torchrun --nproc_per_node=8 Wan2.2/generate.py --task t2v-A14B --size 1280*720 \
    --ckpt_dir Wan2.2/weights/Wan2.2-T2V-A14B --dit_fsdp --t5_fsdp --ulysses_size 8 \
    --prompt "..."
```

Outputs land in `./outputs/<variant>_<timestamp>.mp4`.

## Download gotchas (TACC login node)

- `hf_xet` OOMs the login node — `download_weights.py` sets `HF_HUB_DISABLE_XET=1`
  and downloads **one file at a time** via `hf_hub_download`. Don't switch back
  to parallel `huggingface-cli download` here.
- To re-fetch a subset: `python download_weights.py Wan2.2-TI2V-5B` (positional
  args = dest names; absent = all three).
- `nvidia-smi` isn't available on the login node — smoke-test inference inside
  `idev` or an `sbatch` GPU job, not on the login shell.
