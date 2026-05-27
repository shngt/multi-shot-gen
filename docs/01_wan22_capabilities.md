# Wan2.2 (T2V-A14B) — Phase 1 capability report

**Model:** Wan2.2 `t2v-A14B` (MoE, high+low-noise experts), code commit `42bf4cf`.
**Hardware:** single NVIDIA GH200 (96 GB), aarch64, env `cfg`, SDPA attention (flash-attn off).
**Study:** 51 cases / 57 clips, all at **832×480 (480p), 16 fps, 40 steps, unipc, guide (3.0,4.0)** unless an axis varies that knob. Anchor character held fixed: *"a woman with curly red hair wearing a bright yellow raincoat."*
**Artifacts:** clips + per-clip first/mid/last frames in `baselines/outputs/wan2.2_t2v-A14B/` (browse `gallery.html`); review contact sheets in `…/_review/`.

> **Method & caveat.** Findings below are grounded in (a) the quantitative manifest, (b) **visual inspection of the first/mid/last frame of every clip**, plus denser 8-frame strips for disputed cases (`…/_review/` and `…/_review/dense/`), and (c) an **independent full-playback viewing** that corroborated/corrected specific points (see box below). Single variant, single resolution, one anchor character, mostly seed 42 (3 cases × 3 seeds for variance). Treat as a directional map, not a benchmark.

> **Corrections & corroborations from independent full-playback viewing.** Full video surfaces temporal behavior that 3-frame strips under-weight:
> - **Static-camera is frequently NOT honored.** The model's subject-centric auto-framing overrides it — when the subject moves the camera drifts/follows (vivid in `A_motion.A3_high`; even `A_motion.A0_static` shows framing drift rather than a locked camera).
> - **Static vs low motion is not distinguished** — `A0` ("stands still, breathing") shows about as much sway as `A1` ("sways slightly").
> - **Falling rain is mostly absent** — wetness reads via reflections/wet pavement and rain-on-glass (`C1`), not precipitation.
> - **Cross-seed identity variance is higher than expected** — within a clip hair+wardrobe hold, but the "same" anchor renders as a *noticeably different person* across seeds/scenes. This is the headline multi-shot risk (§3, §6).
> - **Crowds pop** — individuals appear/disappear between frames (`B4`), not just morph.
> - **Busy backgrounds suppress subject motion** — in `D3_dynamic` the foreground woman's locomotion stalls while the background churns.
> - **Prompts can pull in spurious context** — "coffee cup" (`C1`) introduced a vehicle/cafe-window setting that wasn't requested.
> - **Scene-noun misses** — "empty rainy *alley*" (`B0_none`) rendered a wide tree-lined *boulevard/park*, not an alley.
> - **Multi-step actions DO execute in order** (corrects an earlier first/mid/last misread): dense strips of `C2`/`C3` show the full beat sequence; the weakness is *motion realism* (e.g. unnatural book-placing), not sequencing.

---

## 1. Headline capabilities & limits

**This is a strong base model.** At 480p it produces cinematic, photoreal clips with stable lighting and a convincing anchor character. Degradation with stress is **graceful** (detail dilution, framing drift) rather than **catastrophic** (no melting/exploding subjects) anywhere in the matrix.

### Max usable duration before quality collapse
Trained max is **81 frames (5.06 s @16fps)**. The matrix swept 17→121f for both a low-motion and a high-motion prompt (`duration.G_low_motion.f*`, `duration.G_high_motion.f*`).

| Length | Verdict | Evidence |
|---|---|---|
| 17–49f (1.1–3.1 s) | **Best.** Tight framing, sharp face, stable identity. | `duration.G_low_motion.f17/f33/f49` — first=mid=last essentially identical subject. |
| 65–81f (4.1–5.1 s) | **Good, mild drift.** Hair grows/frizzes, framing tightens, slight facial-detail softening. | `duration.G_low_motion.f65/f81` last frames vs f49. |
| **121f (7.6 s)** | **Degraded (beyond trained max).** Composition wanders — camera appears to pull back, subject shrinks, face loses detail (low-motion); **pose instability** at the high-motion start. | `duration.G_low_motion.f121` (subject becomes a small full-body figure on wet road) and `duration.G_high_motion.f121` **first frame = an awkward, tilted near-stumble pose** before recovering. |

**Bottom line:** reliable, identity-stable output lives at **≤49f (3 s)**; **65–81f** is usable with mild drift; **>81f is generable but degraded** and should be avoided for anything where identity/framing matters.

### Resolutions / fps that work well
All runs at **832×480, 16 fps** — this works very well and is the cost-effective sweet spot. (480p is a supported native size; 720p variants — `1280×720`, `720×1280` — exist but were not swept here. 16 fps is the model default and looks natural.) No fps or resolution pathologies observed at 480p.

### Realistic cost on this hardware (GH200 96 GB, 480p, SDPA)
- **Per-clip generate time scales ~linearly in frames and steps**, with a knee past the trained length:

  | Frames | Video | Gen time | s of compute / s of video | Peak VRAM |
  |---|---|---|---|---|
  | 17f | 1.1 s | 107 s | 100 | 40 GB |
  | 49f | 3.1 s | **240 s** | 79 | 41 GB |
  | 81f | 5.1 s | 424 s | 84 | 46 GB |
  | 121f | 7.6 s | **731 s** (super-linear) | 97 | **55 GB** |

- **Steps are linear** (~4.7 s/step): 20 steps = 146 s, 40 = 240 s, 60 = 336 s for a 49f clip.
- **Warmup:** the *first* clip in a process costs ~**+125 s** over steady-state (240 s → ~365 s; e.g. `A_motion.A0_static`=364 s, `B_count.B0_none`=366 s) on top of the ~240 s one-time weight load from Lustre. Amortize by generating many clips per process.
- **VRAM is comfortable:** 40 GB for a 3 s clip, 55 GB at 121f — well under 96 GB. **Duration, not resolution-at-480p, is the VRAM driver** (attention grows with frame count). One 14B expert resides on GPU at a time (T5 on CPU).

**Rule of thumb:** budget **~4 min per 3 s clip / ~7 min per 5 s clip** at 40 steps after warmup; halve steps to 20 for ~0.6× time at slightly softer detail (see §6).

---

## 2. Per-axis findings (where it breaks, and at what level)

| Axis | Holds up through | First signs of trouble | Breaks at |
|---|---|---|---|
| **A · Motion** | static → walk (`A0`–`A2`): tight framing, stable face | run (`A3`): camera pulls **wide**, subject small/distant, face less consistent | parkour (`A4_extreme`): subject reduced to a small, often back-to-camera figure; **face unresolvable** |
| **B · Count** | empty (`B0`), single anchor (`B1`): excellent; group of 5 (`B3`): **count maintained, individuals distinguishable by clothing/hair/build** | two people (`B2`): renders, but the **2nd person is turned away** (dodges a 2nd face); `B3` **faces are mushy/soft** (face-fidelity, not person-individuation, is what's lost) | crowd (`B4`): individuals small, featureless & morphing — even clothing-level individuation gone |
| **C · Action** | motionless (`C0`), single action (`C1`), **and multi-beat sequences in order** — compound (`C2`: reach→open laptop→type) and 4-step (`C3`: pick book→walk→place→turn) both execute in temporal order | individual motions are **imprecise/unnatural** (the book-placing in `C3`, hands-on-keyboard in `C2`); weakest beat is "sits down" (`C2`, barely shown) | fine manipulation (hands interacting with objects) is the quality floor, not the sequencing |
| **D · Background** | plain studio (`D0`), simple room (`D1`): clean; antique-shop storefront (`D2`, rendered as a window display of books/cameras/cases): subject stable & structure holds | clutter is **plausible only at a glance** — zoomed in, book spines/labels are **gibberish text** and book **geometry is implausible** ("spines on both sides") | night market (`D3`): background **figures morph / pop in-out**, **signage gibberish** (subject still stable) |
| **E · Camera** | pan/dolly/tracking (`E1`–`E3`) **approximately** realized | "static camera" itself is **often not honored** — subject-centric auto-framing drifts/follows the subject (`A0`, `A3`) | orbit (`E4`): only a **slight arc**, not a true 3D orbit — the hardest move; model prefers keeping subject centered/large |
| **F · Style** | photoreal (`F0`), cinematic+shallow-DoF (`F1`), Pixar-3D (`F3`): clean | anime (`F2`): stylized but more "illustration" than crisp cel-anime | (no hard break — style adherence is one of the **strongest** axes) |
| **H · Combined** ⚠️ **major stress point** | two leads + market + tracking (`H1`): leads *mostly* hold (one face stable) | even `H1` shows **mild face warping** on the turning lead; background crowd morphs | crowd + simultaneous actions + pan (`H2`): **faces melt to featureless smears, hands/limbs break and reform between frames, and motion is contorted/unnatural** — per-individual fidelity AND motion realism collapse together |

**Headlines:** the model is most robust on **style** and **camera-on-a-centered-subject**; it *does* sequence multi-step actions in order (C2, C3) but with **unrealistic fine motion**; it is weakest on **multiple distinct faces** (B2+) and **fine background detail / text** (D2–D3). It degrades **sharply under combined stress** (multiple subjects + simultaneous actions + camera motion): in `H2` faces melt and motion contorts — the one place the image really *does* fall apart. Elsewhere failures are about *what it won't render convincingly* (a second face, natural fine-motor motion, readable signage), not catastrophic breakdown.

---

## 3. Intra-shot identity stability

**The anchor is impressively stable within a clip at short/medium length and low/medium motion.** Across the first/mid/last strips, red curly hair + yellow raincoat + face are held convincingly in:
- All of A0–A2, B0–B1, C0–C1, D0–D2, E0–E3, F0–F3 at 49f.
- **Wardrobe/hair are seed-robust, but the precise face is NOT.** Across the variance trio (`A_motion.A3_high.{s42,s1234,s7}`, `B_count.B1_anchor.{s42,s1234,s7}`, `D_background.D2_detailed.{s42,s1234,s7}`) the red curls + yellow raincoat survive every seed, but **independent full-playback viewing flagged the seed-to-seed face/identity variance as higher than expected** — the anchor reads as a *different person* between seeds (and between scenes/lighting: compare the bright frontal `D0_plain` woman to the dusk `B1` woman). Attributes transfer; a specific face does not. This is the single most important finding for the multi-shot project (§6).

**Where identity drifts:**
1. **Long duration (the main driver).** By `duration.G_low_motion.f81` the hair has grown/frizzed and framing tightened vs the same prompt at f49; by **`…f121`** the subject shrinks to a small distant figure and the face loses detail. Identity *quality* dilutes with length even though it doesn't flip to a different person.
2. **High/extreme motion.** `A_motion.A3_high.*` pulls the camera wide (face small); **`A_motion.A4_extreme`** (last frame) puts the subject back-to-camera mid-leap — identity simply isn't resolvable. `duration.G_high_motion.f121` adds pose instability.
3. **Crowds / multiple subjects.** In `B_count.B3_group` (5 people) the **faces go mushy/soft**, but the five stay **individuated by clothing/hair/build** — count holds and you can tell them apart. Only in the denser `B_count.B4_crowd` is even that lost. The lesson: **face-fidelity is a budget — one face is sharp, five are mush — but coarse identity (wardrobe, silhouette) survives further.** This is the same split as the anchor (wardrobe seed-robust, face not): **the model's reliable identity channel is the costume/silhouette, not the face.**

**So: identity is stable when the subject is large, frontal, ≤49f, and ≤medium motion. It degrades with length, with motion (via wide framing), and with subject count.**

---

## 4. Prompt adherence

**Reliably followed:**
- **Subject appearance / wardrobe** — the anchor's red curly hair + yellow raincoat appear correctly in essentially every anchored case.
- **Style directives** — photoreal/cinematic/anime/Pixar all clearly shift (`F0`–`F3`); shallow-DoF requested in `F1` is visible as background bokeh.
- **Setting / mood** — dusk, rain, wet pavement, neon, studio backdrop, bookshop, market all render appropriately (`D0`–`D3`).
- **Single simple actions** — "stands," "walks," "runs," "drinks from a cup" (`A*`, `C1`) are depicted.
- **Camera direction (translational)** — pan/dolly/tracking (`E1`–`E3`) produce the right *kind* of motion.

**Partially followed:**
- **Counts of people** — "two" works (though the 2nd person is evasive, back-to-camera, `B2`); **"five" (`B3`) is honored — a countable group of distinguishable individuals** (individuated by clothing/hair/build, faces mushy). Only a dense "crowd" (`B4`) becomes uncountable / un-individuated.
- **Multi-step action sequences** — these ARE performed in temporal order even in 49f/3s: `C2` runs reach→open-laptop→type, `C3` runs pick-up-book→walk→place→turn-around. The caveat is realism (below), and that brief beats like "sits down" can be skipped/compressed.
- **Orbit camera** — requested 3D arc comes out as a mild angle change (`E4`).

**Unreliable / ignored:**
- **Realistic fine-motor motion within an action** — the *sequence* lands but the *manner* doesn't: `C3` places the book unnaturally, `C2`'s hands on the keyboard are imprecise. Fine manipulation (hands ↔ objects) is the quality floor.
- **In-scene text** — signage in `D3` is gibberish (expected for this model class).
- **Specific scene nouns** — "empty rainy *alley*" (`B0_none`) became a wide tree-lined boulevard/park; the model honors mood (empty, rainy, dusk) but not the precise location type.
- **Negations / object cues without scenery** — naming an object can drag in unrequested context (coffee cup → vehicle/cafe window in `C1`).

**Takeaway:** the model is a strong *single-state* renderer (one subject, one action, one look) and a weak *script executor*. It honors nouns and adjectives far more reliably than verbs-in-sequence or numerals.

---

## 5. Failure-mode catalogue

| Failure mode | Where it shows | Example case / frame |
|---|---|---|
| **Identity dilution with length** | long clips | `duration.G_low_motion.f121` (face small/soft vs `…f49`) |
| **Framing/zoom drift** | medium–long clips | `duration.G_low_motion.f65→f121` (subject shrinks across lengths) |
| **Pose instability** | high motion beyond trained max | `duration.G_high_motion.f121` first frame (tilted near-stumble) |
| **Face lost to motion/framing** | running, parkour | `A_motion.A4_extreme/last.png` (back-to-camera mid-leap) |
| **Hand / finger artifacts** | hands interacting with objects | `C_action.C2_compound/last.png` (fingers on keyboard merged/indistinct) |
| **Second-face evasion** | 2-subject prompts | `B_count.B2_two` (man rendered from behind) |
| **Mushy/soft faces in groups** (but clothing-individuated) | 3+ people | `B_count.B3_group` (faces soft/smeared; the five still distinguishable by clothing/hair/build) |
| **Per-individual morphing / loss** | dense crowds | `B_count.B4_crowd/mid.png` (faces featureless, individuals morph frame-to-frame) |
| **Crowd popping** (people appear/disappear) | crowds in motion | `B_count.B4_crowd` (temporal — individuals blink in/out between frames) |
| **Static-camera override** (auto-follow) | any moving subject w/ "static camera" | `A_motion.A0_static`, `A_motion.A3_high` (framing drifts/follows) |
| **Subject-motion stall in busy scenes** | dynamic backgrounds | `D_background.D3_dynamic` (foreground locomotion stops while bg churns) |
| **Spurious prompt-context** | object cues drag in scenery | `C_action.C1_simple` (coffee cup → vehicle/cafe-window setting) |
| **Background morph / fine-detail boil** | dynamic scenes (strong); cluttered (mild) | `D_background.D3_dynamic` (figures pop in/out, signage gibberish); milder spine-shimmer in `D2_detailed` |
| **Unreadable text** (any in-scene text) | signage, book spines, labels, framed cards | `D_background.D3_dynamic` (neon/market signs), `D_background.D2_detailed` (book spines + framed-card labels) — all gibberish |
| **Implausible small-object geometry under scrutiny** | dense clutter (plausible at a glance) | `D_background.D2_detailed` (book stacks show spine-striping on both sides; objects don't hold real 3D form on close inspection) |
| **Face melting** (full loss of facial structure) | multi-agent stress scenes | `combined.H2_square_crowd` (dancers' faces smear to featureless) — far worse than the mild per-individual morphing in `B4` |
| **Hands/limbs breaking & reforming** | many simultaneous actors in motion | `combined.H2_square_crowd` (hands are blobs that change shape frame-to-frame; arms merge/reform) |
| **Contorted / unnatural motion** | many simultaneous actors | `combined.H2_square_crowd` (implausible flailing dance poses); milder feature-warp on a turning lead in `combined.H1_walk_talk_market` |
| **Style softening** | non-photoreal styles | `F_style.F2_anime` (reads as stylized illustration, not crisp cel-anime) |

**Not observed** (good news): no melting/disintegrating subjects, no limb duplication on the *main* subject in clean cases, no color/exposure blow-out within the default guidance range, no hard crashes. Limb/finger errors are confined to fine hand–object interaction and to small/distant figures.

**Knob sensitivity (param sweep, `param.*`):**
- **Steps:** 40 is a good default; 60 adds little visible quality; 20 is slightly softer but usable — a real 0.6× time lever (146 s vs 240 s @49f).
- **Guidance is a per-expert tuple, not a range.** Wan2.2 T2V is a 2-expert MoE: a *high-noise* expert (early steps → structure/layout) and a *low-noise* expert (late steps → detail), split at the SNR boundary. `guide_scale=(low, high)` sets CFG separately per expert — per `wan/text2video.py:232–233, 343–344`, the default **(3.0, 4.0)** applies **4.0 to the high-noise/structure phase and 3.0 to the low-noise/detail phase** (push adherence while composing, ease off while detailing to protect realism).
- **Guidance magnitude:** 2.0 underdrives (flat, washed-out, looser adherence); 6.0 overdrives (saturated, punchier, **noticeably less realistic** — high CFG in the detail phase oversaturates/over-sharpens, which is exactly why the default keeps that phase at 3.0); default (3,4) is the balanced middle. No catastrophic failure across 2.0–6.0.

---

## 6. Implications for the multi-shot project

These limits set the **per-shot budget** we should design the multi-shot system around.

**Per-shot duration budget.** Design shots at **≤49f / 3 s** (ideally), tolerate up to **81f / 5 s**, and **never rely on >81f** — past the trained length, identity dilutes and poses destabilize, which is poison for cross-shot consistency. Conveniently, 3 s is a natural film shot length, so this is not very limiting. Cost is **~4 min/shot** at 40 steps (≈2.5 min at 20 steps) on one GH200 — a 10-shot sequence is ~40 min of compute, very tractable.

**Per-shot complexity budget.** Keep each shot to **one or two foreground subjects, one primary action, and translational (not orbital) camera.** The model is a strong single-state renderer:
- A shot **can carry a short multi-beat action** (`C2`/`C3` sequence in 3s), so you don't have to split every beat across shots — but keep beats coarse and avoid fine-motor moments (placing/grasping objects look unnatural). Reserve cuts for *coverage and continuity*, not because the model can't sequence.
- Cap distinct on-screen identities at **~2**; treat groups/crowds as **background texture**, never as carriers of recurring characters (`B3`/`B4` lose per-face fidelity).
- **Do not stack stressors in one shot.** Combining multiple subjects + simultaneous actions + camera motion is where the image actually breaks: `H2` collapses faces (melting), hands/limbs (break-and-reform), and motion (contorted) all at once. Each stressor is survivable alone; together they compound multiplicatively. A multi-shot scene with several active characters must be decomposed into simpler shots (fewer subjects/actions per shot), not generated as one busy shot.
- Use pan/dolly/tracking freely; avoid orbits and rely on **cuts**, not in-shot camera acrobatics, for coverage (`E4` weak).
- Stylization is cheap and reliable — a consistent look across shots is easy to hold (`F*`).
- **Carry identity on costume/silhouette, not face.** The model's reliable identity channel is distinctive, color-blocked wardrobe + hair + build (the yellow raincoat survives every seed; the five in `B3` are told apart by clothing), while faces drift and go mushy. Design characters with strong, separable silhouettes — it both stabilizes per-shot identity and gives any downstream cross-shot identity check something robust to latch onto.

**Failure modes that will *compound* across shots (the real risk for multi-shot):**
1. **Identity drift → cross-shot identity mismatch.** Within a 3 s shot the anchor holds, but it already *varies between seeds/compositions* (§3). Across N independently-generated shots, those small per-shot variations accumulate into a visibly different person shot-to-shot. **This is the central problem to solve** — it argues for explicit identity conditioning (reference image / I2V hand-off / a multi-shot-aware model like HoloCine) rather than re-prompting text per shot.
2. **Framing/scale drift.** Each shot independently chooses subject scale/framing (vivid in the duration sweep). Stitched together without control, shots won't match in scale/eyeline — needs per-shot framing conditioning or a holistic generator.
3. **Backgrounds are glance-plausible texture, not stable geometry → scene discontinuity.** Dense sets read fine at a distance but have gibberish text and soft small-object geometry under scrutiny (`D2`), and they regenerate rather than persist — so they won't survive close-ups and certainly won't match across shots ("same location" will look like a different place each cut). Plan for plain/controlled sets, keep detailed environments in soft-focus/background, avoid readable signage, or condition the background explicitly.
4. **No cross-shot state/action continuity.** A single shot *can* sequence a multi-beat action (C2/C3), but nothing carries pose/action state across a cut — a motion that should continue through a cut (mid-stride in shot A → continuing in shot B) won't line up, and props/positions reset. Continuity across cuts must be imposed externally (last-frame→I2V hand-off, or a holistic multi-shot generator), exactly like identity (1).

**Net recommendation for Phase 2+ design:** target **~3 s, ≤2-subject** shots that *can* include a short coarse action (avoid fine manipulation), **cut-based**; do **not** lean on text-prompt-per-shot for character consistency — the baseline shows identity is seed/composition-sensitive even when wardrobe is honored. Prioritize an **identity/scene-conditioning mechanism** (reference-conditioned I2V chaining and/or HoloCine's multi-shot interface) as the first thing to evaluate, because cross-shot identity, scene, and action continuity are exactly the axes this strong single-clip model does **not** give us for free.
