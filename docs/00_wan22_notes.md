# Wan2.2 — Phase 1 baseline notes

Source: `Wan2.2/` (commit = repo HEAD as cloned 2026-05-20 from
https://github.com/Wan-Video/Wan2.2). Everything below is grounded in the
actual code / README / on-disk weights — file:line refs preserved so the
claims can be verified.

---

## 1. Variants present locally

Configs registered in `wan/configs/__init__.py:13–19`:

| Task key      | Class (`wan/__init__.py:3–6`) | Config file                                 |
|---------------|-------------------------------|---------------------------------------------|
| `t2v-A14B`    | `wan.WanT2V`                  | `wan/configs/wan_t2v_A14B.py`               |
| `i2v-A14B`    | `wan.WanI2V`                  | `wan/configs/wan_i2v_A14B.py`               |
| `ti2v-5B`     | `wan.WanTI2V`                 | `wan/configs/wan_ti2v_5B.py`                |
| `s2v-14B`     | `wan.WanS2V`                  | not downloaded                              |
| `animate-14B` | `wan.WanAnimate`              | not downloaded                              |

Downloaded weight trees (`Wan2.2/weights/`):

### `Wan2.2-TI2V-5B/` (≈26 GB) — single dense DiT
```
config.json                                   # WanModel, dim=3072, layers=30, heads=24
diffusion_pytorch_model-0000[1-3]-of-00003.safetensors
diffusion_pytorch_model.safetensors.index.json
Wan2.2_VAE.pth                                # NEW high-compression VAE (T×H×W = 4×16×16)
models_t5_umt5-xxl-enc-bf16.pth               # T5 text encoder, bf16
google/umt5-xxl/{tokenizer.json, spiece.model, …}
```

### `Wan2.2-T2V-A14B/` (≈118 GB) — MoE two-expert DiT
```
high_noise_model/                             # 6-shard safetensors + config.json
low_noise_model/                              # 6-shard safetensors + config.json
Wan2.1_VAE.pth                                # OLD VAE reused (T×H×W = 4×8×8)
models_t5_umt5-xxl-enc-bf16.pth
google/umt5-xxl/{tokenizer.json, …}
```

`high_noise_model/config.json`: `WanModel, dim=5120, layers=40, heads=40, in_dim=16, model_type=t2v`.

### `Wan2.2-I2V-A14B/` (≈118 GB) — MoE, image-conditioned
Same shape as T2V-A14B (high+low noise dirs, Wan2.1 VAE, umt5).

**Key on-disk distinction**: A14B variants reuse the **Wan2.1 VAE**
(`Wan2.1_VAE.pth`, stride `(4,8,8)`); TI2V-5B ships a **new Wan2.2 VAE**
(`Wan2.2_VAE.pth`, stride `(4,16,16)`) — `wan/configs/wan_t2v_A14B.py:16–17`,
`wan/configs/wan_ti2v_5B.py:16–17`. This larger spatial compression is what
buys the 5B model its consumer-GPU footprint.

---

## 2. Entry points

### CLI: `generate.py`

Dispatch in `generate.py:403–540`: chooses pipeline class by substring match on
`--task` (`"t2v"`, `"ti2v"`, `"i2v"`, etc.). All variants share the same flag
surface — `_parse_args` in `generate.py:105–297`.

**T2V (single GPU):**
```bash
python generate.py --task t2v-A14B --size 1280*720 \
    --ckpt_dir ./Wan2.2-T2V-A14B \
    --offload_model True --convert_model_dtype \
    --prompt "..."
```
(README.md:145–146; needs ≥80 GB VRAM, README.md:149.)

**I2V (single GPU):**
```bash
python generate.py --task i2v-A14B --size 1280*720 \
    --ckpt_dir ./Wan2.2-I2V-A14B \
    --offload_model True --convert_model_dtype \
    --image examples/i2v_input.JPG --prompt "..."
```
(README.md:197.) For I2V, `--size` is interpreted as **max area**; output
aspect ratio follows the input image (README.md:202, code path
`wan/image2video.py:262–271`).

**TI2V (text→video, single GPU, 24 GB-friendly):**
```bash
python generate.py --task ti2v-5B --size 1280*704 \
    --ckpt_dir ./Wan2.2-TI2V-5B \
    --offload_model True --convert_model_dtype --t5_cpu \
    --prompt "..."
```
(README.md:228, README.md:233 — fits on RTX 4090. README.md:231 — TI2V's 720P
sizes are `1280*704`/`704*1280`, **not** `1280*720`.)

**TI2V (image→video):** add `--image path.jpg`; dispatcher in
`wan/textimage2video.py:213–237` routes to the i2v branch when `img is not None`.

**Multi-GPU (FSDP + DeepSpeed Ulysses):**
```bash
torchrun --nproc_per_node=N generate.py --task t2v-A14B --size 1280*720 \
    --ckpt_dir ./Wan2.2-T2V-A14B \
    --dit_fsdp --t5_fsdp --ulysses_size N \
    --prompt "..."
```
(README.md:159–161.) `ulysses_size` must equal world size and divide
`num_heads` evenly (`generate.py:342, 363`); 14B has 40 heads → 1,2,4,5,8,…
work, **not 3, 6, 7**. 5B has 24 heads.

### Python API

All four classes (`WanT2V`, `WanI2V`, `WanTI2V`, `WanS2V`) share the same
constructor surface (`wan/text2video.py:33–45`):
```python
Pipe(config, checkpoint_dir, device_id=0, rank=0,
     t5_fsdp=False, dit_fsdp=False, use_sp=False,
     t5_cpu=False, init_on_cpu=True, convert_model_dtype=False)
```

**`WanT2V.generate`** (`wan/text2video.py:203–213`):
```python
generate(input_prompt, size=(1280,720), frame_num=81, shift=5.0,
         sample_solver='unipc', sampling_steps=50, guide_scale=5.0,
         n_prompt="", seed=-1, offload_model=True) -> torch.Tensor  # (C, N, H, W)
```

**`WanI2V.generate`** (`wan/image2video.py:206–217`):
```python
generate(input_prompt, img, max_area=720*1280, frame_num=81, shift=5.0,
         sample_solver='unipc', sampling_steps=40, guide_scale=5.0,
         n_prompt="", seed=-1, offload_model=True) -> torch.Tensor
```
Output H,W are derived from `max_area` + input image aspect ratio
(`wan/image2video.py:262–271`).

**`WanTI2V.generate`** (`wan/textimage2video.py:162–174`):
```python
generate(input_prompt, img=None, size=(1280,704), max_area=704*1280,
         frame_num=81, shift=5.0, sample_solver='unipc',
         sampling_steps=50, guide_scale=5.0,
         n_prompt="", seed=-1, offload_model=True) -> torch.Tensor
```
Dispatches internally to a `t2v`/`i2v` head depending on `img`
(`wan/textimage2video.py:213–237`).

> **Note**: in `generate.py` (CLI entry), the per-task default sampler/CFG/etc.
> from `WAN_CONFIGS` overrides these in-code defaults via
> `_validate_args` (`generate.py:84–94`). The CLI is the authoritative source
> for the values you'll actually run — see §4.

### Output saving
`generate.py:550–557` calls `wan/utils/utils.py:save_video` with
`fps = cfg.sample_fps`. CLI auto-generates an mp4 filename if `--save_file`
isn't passed.

---

## 3. Resolution / frames / fps / duration

### Resolutions

`wan/configs/__init__.py:43–50`:
```python
SUPPORTED_SIZES = {
    't2v-A14B':  ('720*1280', '1280*720', '480*832', '832*480'),
    'i2v-A14B':  ('720*1280', '1280*720', '480*832', '832*480'),
    'ti2v-5B':   ('704*1280', '1280*704'),                          # NB: 704 not 720
    's2v-14B':   (...),
    'animate-14B': ('720*1280', '1280*720'),
}
```
Asserted at `generate.py:99–102`. For I2V / TI2V-i2v the value acts as `max_area`
and the realized H,W floats to match the input image aspect ratio.

### Frame counts, fps, duration

Defaults pulled from `wan/configs/shared_config.py:18,20` and per-variant
overrides:

| Variant   | `frame_num` (default) | `sample_fps` | duration  | constraint                  |
|-----------|-----------------------|--------------|-----------|-----------------------------|
| t2v-A14B  | 81                    | 16           | 5.06 s    | `frame_num` must be `4n+1`  |
| i2v-A14B  | 81                    | 16           | 5.06 s    | `4n+1`                      |
| ti2v-5B   | **121**               | **24**       | 5.04 s    | `4n+1`                      |

The `4n+1` constraint comes from the temporal VAE stride of 4 — see comments in
`wan/text2video.py:223`, `wan/image2video.py:229`, `wan/textimage2video.py:188`,
and the latent length math in each `generate` (e.g.
`wan/text2video.py:253`: `(F-1)//vae_stride[0] + 1`).

`frame_num` is overridable via `--frame_num` (`generate.py:122–127`) — you can
push it longer than the default for duration experiments. README claims
"5-second 720P video in under 9 minutes" on a consumer GPU for TI2V-5B
(README.md:466). **No documented hard upper bound on duration** in the
README; degradation is one of the things we need to measure ourselves. Memory
grows roughly linearly in frames since the sequence length in the DiT is
proportional to `(F-1)/4 + 1` (latent T axis).

---

## 4. Sampling / CFG / scheduler / seed defaults

### CLI defaults → resolved from `WAN_CONFIGS`

When the user doesn't override on the CLI, `_validate_args`
(`generate.py:84–95`) fills these from each variant's config:

| Setting               | t2v-A14B  | i2v-A14B  | ti2v-5B  | Source                                  |
|-----------------------|-----------|-----------|----------|-----------------------------------------|
| `sample_steps`        | 40        | 40        | 50       | `wan_t2v_A14B.py:35`, `wan_i2v_A14B.py:35`, `wan_ti2v_5B.py:34` |
| `sample_shift` (flow) | 12.0      | 5.0       | 5.0      | `wan_t2v_A14B.py:34`, `wan_i2v_A14B.py:34`, `wan_ti2v_5B.py:33` |
| `sample_guide_scale`  | (3.0, 4.0) — (low, high) | (3.5, 3.5) | 5.0 | `wan_t2v_A14B.py:37`, `wan_i2v_A14B.py:37`, `wan_ti2v_5B.py:35` |
| `frame_num`           | 81        | 81        | 121      | `shared_config.py:20`, `wan_ti2v_5B.py:36` |
| `sample_fps`          | 16        | 16        | 24       | `shared_config.py:18`, `wan_ti2v_5B.py:32` |
| MoE `boundary` (SNR split) | 0.875 | 0.900     | n/a      | `wan_t2v_A14B.py:36`, `wan_i2v_A14B.py:36` |
| Sampler               | `unipc` (CLI default; alt: `dpm++`) | same | same | `generate.py:202–206` |
| Seed                  | random (`-1`) | random | random | `generate.py:191–195`; randomized in pipeline at `wan/text2video.py:263` |
| Negative prompt (`n_prompt`) | shared CN default (see below) | same | same | `shared_config.py:19` |

**Negative prompt** (shared default, Chinese — `shared_config.py:19`):
> 色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走

(Roughly: oversaturated, overexposed, static, blurry details, subtitles, "style/painting/drawing" artifacts, grayscale tint, worst/low quality, JPEG residue, ugly, deformed, extra fingers, bad hands, bad faces, fused fingers, no motion, cluttered background, three-legged, crowded background, walking backwards.)

There is **no CLI flag for `n_prompt`** — to test custom negatives you have to
call the Python API directly (the `generate.py` script ignores
`config.sample_neg_prompt` overrides). Worth flagging when designing
prompt-adherence experiments.

### MoE schedule (A14B only)

Two sub-models, switched by current denoising timestep
(`wan/text2video.py:169–192`):
- `t.item() >= boundary * num_train_timesteps` → **high-noise expert**
- else → **low-noise expert**

With `num_train_timesteps=1000` (`shared_config.py:17`), the split sits at
t=875 (T2V) / t=900 (I2V) out of 1000. Earliest few denoising steps use
high-noise; the bulk of refinement is low-noise. CFG defaults `(low, high)`
get applied per-expert (see `wan_t2v_A14B.py:37` and
`wan/text2video.py:250–251`).

### Schedulers available

`generate.py:202–206`: `--sample_solver {unipc,dpm++}`. Implementations imported
in `wan/text2video.py` etc. are `FlowUniPCMultistepScheduler` and
`FlowDPMSolverMultistepScheduler` — both flow-matching variants.

---

## 5. Hardware requirements + memory-saving flags

### VRAM, from README and observed config

| Variant       | Single-GPU minimum | Single-GPU "fast" (no offload) | Multi-GPU strategy |
|---------------|--------------------|--------------------------------|--------------------|
| t2v-A14B      | ≥80 GB             | ≥80 GB                          | `--dit_fsdp --t5_fsdp --ulysses_size N` (N∈{1,2,4,5,8,…}, divides 40) |
| i2v-A14B      | ≥80 GB             | ≥80 GB                          | same as t2v-A14B   |
| ti2v-5B       | **≥24 GB** (with all three memory flags)  | ≥80 GB recommended | `--ulysses_size N --offload_model True --convert_model_dtype --t5_cpu` (N divides 24) |

Sources: README.md:149, 200, 233, 235; the multi-GPU recipe is from
README.md:434–435.

### Memory-saving flags (all CLI, in `generate.py:105–223`)

| Flag                      | Effect                                                                                                                          |
|---------------------------|---------------------------------------------------------------------------------------------------------------------------------|
| `--offload_model True/False` | After each forward, swap the DiT to CPU. Default is `True` for `world_size==1`, `False` otherwise (`generate.py:322–325`).      |
| `--convert_model_dtype`   | Cast DiT params to `config.param_dtype` (= `bfloat16`, `shared_config.py:14`). Only without FSDP. (`generate.py:219–223`)         |
| `--t5_cpu`                | Keep T5 (umt5-xxl) on CPU; encode prompt on CPU, move embeddings to GPU. Only when not using `--t5_fsdp`. (`text2video.py:64–65, 267–277`) |
| `--t5_fsdp`               | FSDP-shard T5 across ranks. Multi-GPU only.                                                                                     |
| `--dit_fsdp`              | FSDP-shard DiT across ranks. Multi-GPU only.                                                                                    |
| `--ulysses_size N`        | DeepSpeed Ulysses sequence parallelism over N ranks. Asserted == world_size and `num_heads % N == 0` (`generate.py:342, 363`).  |
| `--use_prompt_extend`     | Run an extra Qwen pass to enrich the prompt (`generate.py:345–401`). Adds VRAM for Qwen.                                        |

The README notes that no fp8 quantization is built in; the README points at
DiffSynth-Studio for "low-GPU-memory layer-by-layer offload, FP8 quantization,
sequence parallelism, LoRA training" (README.md:57). Out of scope for Phase 1
baseline but useful to know when we start pushing duration / batch.

### Reference perf (README claim)
"TI2V-5B can generate a 5-second 720P video in under 9 minutes on a single
consumer-grade GPU" (README.md:466). README also points at the
`assets/comp_effic.png` benchmark grid (README.md:425–439) which we'll need to
inspect / re-measure locally before quoting numbers in the report.

---

## 6. Implications for the multi-shot research lens

Things to keep top of mind when designing the Phase 1 axis sweeps — these
follow directly from the architecture/config, before we generate anything:

- **Per-clip duration is short by design.** All three pipelines default to ~5 s
  (81 frames @ 16 fps for A14B, 121 frames @ 24 fps for TI2V-5B). `4n+1` is a
  hard divisibility constraint; pushing duration means longer DiT sequence
  length and roughly linear extra latent compute. **Max usable duration before
  degradation is unknown and needs measurement** — it's a primary Phase 1 axis.
- **Two clip families coexist in the local set**: A14B (16 fps, more
  resolutions, MoE) vs TI2V-5B (24 fps, only 1280×704 / 704×1280, dense). For
  cross-shot consistency studies later, **A14B I2V → A14B I2V** is the natural
  chain (matched fps and VAE); mixing TI2V-5B with the A14B family will create
  fps/VAE mismatches that need explicit handling.
- **CFG is asymmetric on the MoE variants**: T2V uses (3.0, 4.0) low/high,
  I2V uses (3.5, 3.5). When ablating prompt-adherence-vs-motion tradeoffs we
  need to test the tuple semantics, not a single scalar.
- **The default negative prompt is in Chinese and not CLI-exposed.** Easy to
  silently hold this constant across an axis sweep without realizing it. For
  rigor, document it in every experiment and surface an override path via the
  Python API.
- **Identity stability**: Wan2.2 has no built-in identity reference mechanism
  in T2V/I2V/TI2V (S2V/Animate use reference images differently). Intra-shot
  identity is purely a function of the model's own consistency — this gives us
  a clean baseline to measure.

---

## 7. Stub: later phase — T2V → I2V chaining

**Do not build yet.** The idea, if/when greenlit:
1. Generate shot 1 with `WanT2V`.
2. Take the last frame, feed to `WanI2V` with prompt for shot 2 → continuation.
3. Repeat to fake a multi-shot video.

Both `WanT2V.generate` and `WanI2V.generate` return `(C, N, H, W)` tensors in
`[-1, 1]`, so frame extraction is `tensor[:, -1]`. Both A14B variants use the
same VAE (Wan2.1) and same fps (16), so the chain is fps/VAE-consistent. Cross-
shot identity stability is the open question — the model has no explicit
reference-image conditioning beyond what I2V uses as its starting frame.
