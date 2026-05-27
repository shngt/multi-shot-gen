# Wan2.2 baseline — evaluation methodology & protocol

*Phase 1 of the multi-shot video project. Last updated 2026-05-23.*

**Scope of this doc.** This is a *methods* note, not a tour of Wan2.2's qualities — the audience already knows how a strong T2V model behaves, so the known findings are compressed to a short confirmatory section at the end. What's worth your scrutiny is the **protocol**: how we controlled the matrix, how we made cross-run comparisons valid, the **quantitative identity instrument** we built (because the usual proxies mislead here), and the confounds we caught and corrected. The whole rig is **backbone-agnostic** so we can point it at the next model (LTX-Video, HoloCine, I2V-chaining) and get comparable numbers.

---

## 1. What we were actually measuring

We didn't set out to grade Wan2.2 in the abstract; we instrumented the four properties that **predict how hard the multi-shot problem will be on top of a given base model**:

- **intra-shot identity stability** — does a character hold within and across generations?
- **temporal / motion coherence**
- **prompt adherence** (esp. counts, sequences, staging instructions)
- **max usable duration before degradation**

Every design choice below is in service of measuring those four cleanly, in a way that transfers to other backbones.

---

## 2. Experimental design

**Single-variable axis sweeps.** One fixed operating point — **832×480, 16 fps, 49 frames, 40 steps, unipc, guide (3.0, 4.0)** — held constant so that *the axis under test is the only moving part*. Axes: motion, subject count, action complexity, background, camera, style, duration (17→121 f), plus a step/guidance sweep. A single fixed **anchor character** across the matrix so identity drift is attributable to the model, not prompt variation.

**Fixed seeds, explicit variance subset.** Default seed fixed; a designated subset re-run on **3 seeds** to separate seed variance from axis effects. Params are never silently changed between cases in a comparison.

**Two studies with controlled overlap.** Study 2 holds *everything* constant vs Study 1 (same operating point, harness, env) and changes exactly two things on purpose:
1. the **identity basis** — Study 1's anchor carries identity on a loud costume; Study 2's anchor (`anchor2`: short black hair, round glasses, chin scar, plain grey tee) deliberately rests identity on the **face**, with neutral wardrobe, to expose the face channel;
2. the **interaction structure** — 2–3-person scenes.

That controlled overlap is what lets us claim "face-fragility generalizes" rather than "the redhead drifted."

---

## 3. Validity & reproducibility controls

- **Deterministic drift gate.** Before trusting any Study 1 ↔ Study 2 comparison, we re-ran a Study 1 case *verbatim* in the Study 2 environment and required **bit-identical** output (achieved: **SSIM 1.0, MSE 0**). This is a precondition, not a result — if the env had drifted, every cross-study number would be confounded. Worth stealing as a gate for any multi-session study.
- **Config-driven, resumable matrix runner.** Each case is a `axis.variant[.sN]` entry in a YAML config; the runner skips already-generated clips, so reruns/extensions are idempotent and the matrix is fully declared in version-controllable configs.
- **Generation / metrics decoupling.** Generation runs on the GPU; the entire metrics stack runs **CPU-side** and offline against saved clips — so analysis is re-runnable without re-generating, and the metric code never touches the gen env.
- **Human cross-check.** An independent full-playback viewing corroborated/corrected the frame-sampled reads (it caught several — see §5).

---

## 4. The quantitative identity instrument (the main contribution)

**Why build it.** The default convenience metric — whole-frame CLIP similarity — **lies in this setting**: it scores the costume/scene and reports "consistent" while the face drifts to a different person. For an identity-driven project that's worse than no metric. So we measure the **face directly**.

**Stack.** InsightFace `buffalo_l` (SCRFD detection + ArcFace 512-d embedding + 3D-landmark head pose) via onnxruntime on CPU; open_clip ViT-B/32 for the prop check. Deliberately **model-agnostic** — same module runs unchanged on any backbone's output clips.

**What it reports, and what each signal is *for*:**

| Signal | Definition | Catches |
|---|---|---|
| **Cross-seed identity** | cosine between per-clip mean ArcFace embeddings, same prompt diff seeds | "same character" actually re-rolling into different people |
| **Intra-clip stability** | mean pairwise cosine across frames within a clip | drift *within* a single shot |
| **Ref-fidelity** | cosine vs a fixed reference frame | how far a manipulation (motion/light/turn) pushes identity |
| **Faces-per-frame coverage** | mean detected faces / # frames with all N | **serialization** — the model staging extra people away instead of melting them (a structural failure CLIP/identity can't see) |
| **Within / between identity** (multi-person) | agglomerative clustering on embeddings | character **swap** vs **collapse** vs clean individuation |
| **Yaw buckets** | ref-fidelity split frontal (<20°) vs profile | viewpoint dependence of identity |
| **Prop consistency** | CLIP cross-frame cosine + HSV color-mask detect-rate | coarse object persistence as a contrast to face |

**Reading the ArcFace scale.** For real faces ArcFace verifies *same person* at cosine ≳0.5 and *different* ≲0.3. On **generated** faces these are a proxy, so we **weight relative comparisons over absolutes**, always report `face_detect_rate`, treat **undetected faces as data, not failure**, and flag low-confidence measurements explicitly.

---

## 5. Confounds we controlled for (the part worth reviewing)

These are the methodological judgment calls — most of them corrections we made *because* the instrumentation disagreed with a first read:

- **Whole-frame CLIP measures costume, not face** → replaced with the direct ArcFace metric above. (The founding reason for §4.)
- **First/mid/last sampling is too coarse for temporal claims** → any sequencing/temporal assertion is backed by **dense N-frame strips**, not 3 frames. (This overturned an early "multi-step actions don't execute" misread — dense strips showed they *do* execute, just with unnatural fine motion.)
- **Low-coverage cosines are artifacts, not collapse.** When the model serializes faces (1 face/frame), between-identity cosine looks "confusable" — but that's one-face-per-frame clustering, not identity collapse. We gate these on `frames_with_expected_count` and **discount the number** rather than report it.
- **Staging confounds the variable under test.** Two cases where the model didn't render the intended scenario, which we **reclassified instead of reporting at face value**:
  - the "walk across the room" prompt rendered as an **in-place pivot** (centering bias) → reclassified as a pose-sweep, not a translation test;
  - the occlusion case had the subject **start already hidden** (no pre-occlusion segment) → marked **inconclusive** rather than reporting the (invalid) survival number.
- **Prompt-vs-model-bias disentanglement.** "It won't show two faces" could be our prompts. So we ran a **dedicated follow-up** with scenes whose geometry naturally faces the camera — isolating staging from a hard cap. (It was staging.)
- **Prompt-perturbation confound, flagged not hidden.** The lighting test changes a prompt clause, which changes the whole diffusion trajectory — so we report it as "relight-via-prompt perturbs identity," not as a clean lighting-only measurement.

---

## 6. Findings, in brief (mostly confirmatory for this audience)

Stated compactly since the team will expect most of these; the contribution is that they're now **measured**, not asserted.

- **Strong single-state renderer; graceful degradation** except under stacked stress (multi-subject + multi-action + camera move together → the one regime that actually melts).
- **Identity is coarse-robust / face-fragile, and it's quantified.** Costume/hair/silhouette transfer for free; the face does not. Cross-seed face cosine: **0.34 (Study 1 costume anchor) → 0.25 (Study 2 face anchor, easy static/frontal/bright case)** — both well under the ~0.5 same-person line. Motion, viewpoint, and relighting each independently drop ref-fidelity to **0.20–0.32**. **Text cannot hold a face.**
- **Multi-character serialization is staging-dependent, not a hard cap.** Camera-facing blocking → **3.0 faces/frame, all frames** (group photo, jogging toward camera); conversational/table geometry serializes (down to 1.2). Lever is the scene description; explicit "show both faces" is ignored.
- **Operating envelope:** reliable ≤49 f / 3 s, usable to 81 f / 5 s, degraded beyond the 81-f trained max. ~4 min / 3-s clip @ 40 steps; ~40 GB VRAM at 3 s (length, not 480p resolution, drives memory).

**Implication for Phase 2 (and the metric to beat):** identity must be injected through a **non-text, face-acting** channel (reference image / embedding / multi-shot-native model). Success criterion is concrete — **lift cross-shot face cosine from ~0.25 toward ≥0.5.**

---

## 7. Reusable assets for the next model

Everything here is built to re-point at LTX-Video, HoloCine, or I2V-chaining and produce **directly comparable** numbers:

- **Matrix configs + runner** — declarative axis sweeps, fixed operating point, resumable (`baselines/configs/*.yaml`, `run_matrix.py`).
- **Backbone-agnostic metrics module** — the §4 instrument, runs CPU-side on any model's clips (`baselines/metrics/`).
- **Drift-gate pattern** — bit-identical reproduction as a precondition for cross-run comparison.
- **Self-contained galleries** — `baselines/outputs/<run>/gallery.html` (offline-openable, inline clips + frame strips + filters).
- **Full reports:** capability map `docs/01_wan22_capabilities.md`; identity deep-dive + metrics `docs/02_wan22_study2.md`.
