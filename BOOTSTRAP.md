# Bootstrap on a new machine

This rig was developed on TACC Vista (aarch64 / GH200). The repo carries only
the **small, portable parts**: harness, configs, metrics, docs, evaluation
artifacts (manifests / metrics / contact sheets / gallery HTMLs), and the two
Wan2.2 local patches. Model weights (~261 GB) and generated clips are
**re-fetched / re-generated** on the new machine — none of that travels.

Target assumed below: **x86_64 + CUDA-capable GPU** (≥ ~48 GB VRAM for the 49-frame default; the matrix peaks at ~55 GB on 121-frame clips).

---

## 1. Get the rig

```bash
git clone <your-remote>/multi-shot-video.git
cd multi-shot-video
```

## 2. Create the Python env

```bash
conda create -n cfg python=3.10 -y
conda activate cfg
```

**Install torch first** matching your CUDA (x86_64 wheels are easy to get):

```bash
# Example: CUDA 12.6
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
```

**Then the rest of the rig deps**:

```bash
pip install -r requirements-rig.txt
```

> `requirements-frozen.txt` is the full forensic snapshot of the source env. It
> contains aarch64-specific wheels and shouldn't be installed directly on
> x86_64; use it as a tiebreaker reference if a version question comes up.

> **Do NOT `pip install -r Wan2.2/requirements.txt`** — it pins `numpy<2` and
> requires `flash_attn`; both will fight `requirements-rig.txt`.

## 3. Clone Wan2.2 and apply patches

```bash
git clone https://github.com/Wan-Video/Wan2.2.git
cd Wan2.2 && git checkout 42bf4cf       # the exact commit this rig was built against
git apply ../patches/01-wan22-sdpa-fallback.patch
cd ..
```

Patches explained:

- `01-wan22-sdpa-fallback.patch` — routes `flash_attention` through the SDPA
  dispatcher so the model runs without `flash_attn` installed (SDPA is exact,
  just slower). **Skip this patch if you install `flash-attn`** for the speedup.
- `02-wan22-s2v-animate-optional.patch` — makes the `WanS2V` / `WanAnimate`
  imports optional so a broken `decord` install doesn't block `import wan`.
  **You probably don't need this on x86_64** (decord wheels exist); apply it
  only if your decord install breaks.

Optional, recommended on x86_64 for speed:

```bash
pip install flash-attn --no-build-isolation     # x86_64 has prebuilt wheels
```

(If you install `flash-attn`, revert patch 01: `cd Wan2.2 && git checkout wan/modules/model.py`.)

## 4. Download the Wan2.2 weights (~261 GB)

```bash
python download_weights.py                       # downloads all three variants
# or just one:
python download_weights.py Wan2.2-T2V-A14B
```

The downloader is **resumable and idempotent**. On TACC the login node OOMs
with `hf_xet`; the script sets `HF_HUB_DISABLE_XET=1` and downloads one file
at a time. On most clouds you can probably re-enable parallel download via
`huggingface-cli`, but the conservative path here works everywhere.

## 5. Smoke-test the install

```bash
python smoke_t2v.py
```

Expected: a valid 17-frame 832×480 16-fps mp4 in `outputs/`, peak VRAM ≈ 42 GB,
~5 s/step.

## 6. Re-establish a determinism reference (important)

**Bit-identical reproduction is NOT guaranteed across hardware.** The Study 1↔2
comparisons relied on SSIM 1.0 / MSE 0 reproduction of a stored Study 1 clip,
which only held because the env (GH200 / aarch64 / torch 2.6 / SDPA) was
unchanged. On a different GPU / CUDA / torch build the SDPA kernels can differ
slightly — same prompts and seeds give *similar* clips, not identical.

Run one Study 1 case as the **new** reference on this machine and store its
output as the future drift gate:

```bash
cd baselines
python run_matrix.py --config configs/matrix.yaml \
    --only B_count --run-id wan2.2_t2v-A14B__$(hostname -s) --yes
```

(You can then compare against your previous run on the source machine — expect
small differences; the rig is still valid, but the reference is now this clip.)

## 7. Re-run the matrix (or any slice)

```bash
cd baselines

# Full Study 1 baseline matrix
python run_matrix.py --config configs/matrix.yaml \
    --run-id wan2.2_t2v-A14B --yes

# Study 2 identity deep-dive
python run_matrix.py --config configs/matrix_study2.yaml \
    --run-id wan2.2_t2v-A14B_study2 --yes

# Camera-facing follow-up
python run_matrix.py --config configs/matrix_study2_facing.yaml \
    --run-id wan2.2_t2v-A14B_study2 --only facing --yes
```

The runner is resumable — it skips cases whose `video.mp4` already exists.

## 8. Run metrics + rebuild gallery

```bash
python metrics/run_metrics.py --run-id wan2.2_t2v-A14B_study2
python make_gallery.py        --run-id wan2.2_t2v-A14B
python make_gallery_study2.py --run-id wan2.2_t2v-A14B_study2
```

InsightFace `buffalo_l` (~280 MB) auto-downloads to `~/.insightface/models/` on
first metrics run.

---

## Layout you should see after step 4

```
multi-shot-video/
├── baselines/                    # harness + metrics + configs (in repo)
│   ├── configs/                  # matrix*.yaml
│   ├── metrics/                  # face_engine, clip_faces, multiperson, prop, run_metrics
│   ├── models/                   # backbone adapters
│   ├── outputs/<run-id>/         # generated here (videos gitignored)
│   ├── run_matrix.py
│   ├── make_gallery*.py
│   └── make_contact_sheets.py
├── docs/                         # 01_, 02_, SUMMARY (in repo)
├── patches/                      # the two Wan2.2 patches (in repo)
├── Wan2.2/                       # upstream clone — NOT in repo, you cloned in step 3
│   └── weights/                  # downloaded in step 4
├── CLAUDE.md
├── BOOTSTRAP.md                  # this file
├── requirements-rig.txt
├── requirements-frozen.txt       # forensic; aarch64-specific, don't pip-install on x86
├── environment-frozen.yml        # forensic
└── download_weights.py
```

---

## Things that travel implicitly and shouldn't surprise you

- **Evaluation artifacts (the small ones) are in the repo**: per-case `meta.json`
  and `metrics.json`, run-level `manifest.csv` / `metrics_summary.csv` /
  `crossseed.json`, the `_review/` contact sheets (~36 MB), and the
  self-contained `gallery.html` files. The galleries' `<video>` tags will be
  broken until you re-generate clips, but everything else (metrics tables,
  contact sheets) is browsable as-is.
- **What's gitignored**: `Wan2.2/`, `HoloCine/`, `**/weights/`, `**/checkpoints/`,
  `*.mp4`, `**/frames/`, `**/frames_dense/`, `*.log`, `*.done`, `*.out`,
  `__pycache__/`. (See `.gitignore`.)

## Common gotchas

- **`import wan` requires a GPU** — `wan/modules/t5.py` calls
  `torch.cuda.current_device()` at import time. Run all smoke tests on a GPU
  node, never a CPU/login node.
- **`flash_attn` not installed → patch 01 required** or `import wan` will fail.
- **Decord on aarch64 / mismatched ffmpeg → patch 02** (optional on x86_64).
- **Don't downgrade numpy below 2.x** — the compiled stack
  (numba / sklearn / pandas / pyarrow / scipy) is built for numpy 2.x in this env.
