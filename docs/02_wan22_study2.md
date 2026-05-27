# Wan2.2 (T2V-A14B) — Study 2: face-channel identity + 2–3-person interaction

**Model:** Wan2.2 `t2v-A14B`, code commit `42bf4cf` (identical to Study 1).
**Hardware:** GH200 (gen), aarch64 CPU (metrics), env `cfg`, SDPA attention.
**Settings (held constant vs Study 1):** 832×480, 16 fps, 49 frames, 40 steps, unipc, guide (3.0,4.0), seeds {42,1234,7}, photoreal throughout.
**New anchor (`anchor2`):** *"a young man with short black hair, round glasses, and a small scar on his chin, wearing a plain grey t-shirt and jeans"* — identity deliberately rests on the **face**, not a loud costume; default bright evenly-lit interior (also flips lighting away from Study 1's dusk/rain).
**Run:** `baselines/outputs/wan2.2_t2v-A14B_study2/` (18 clips). **Metrics:** `baselines/metrics/` (InsightFace `buffalo_l` ArcFace 512-d via onnxruntime; CLIP ViT-B/32 for the prop). Per-clip `metrics.json`, augmented `manifest.csv`, `metrics_summary.csv`, `crossseed.json`.

> **Why quantitative metrics this round.** Study 1 showed whole-frame CLIP *lies* here — it scores the costume as "consistent" while the face drifts. Study 2 measures the face directly: ArcFace cosine between L2-normalized embeddings. **Reading the scale:** for real faces, ArcFace verifies *same person* at cosine ≳0.5 (commonly 0.6+ thresholds) and *different people* ≲0.3–0.4. On *generated* faces these are a proxy, so treat absolute values as approximate and weight **relative** comparisons; `face_detect_rate` is reported per clip and "no face" is data, not error. Borderline calls were corroborated against dense frames (`_review/`).

> **Drift check (gate).** `drift.S1_redhead_anchor` re-ran the Study 1 redhead-alone case verbatim: **SSIM = 1.0000, MSE = 0.0 — bit-identical** to the stored Study 1 clip. The environment is deterministic and unchanged, so every Study 1 ↔ Study 2 comparison below is valid.

---

## 1. Generalization verdict (headline)

**"Coarse-robust / face-fragile" is a general law, not a redhead-in-a-raincoat artifact — and stripping the costume exposes the face channel even more starkly.**

**Cross-seed face identity** (per-clip mean ArcFace embedding, cosine between seeds), same prompt, three seeds:

| Anchor | Condition | Cross-seed face cosine | Read |
|---|---|---|---|
| Redhead (Study 1, `B1_anchor`) | walk, dusk/rain | **0.343** | different people |
| **anchor2** (`variance.anchor2_static`) | **stand still, bright, frontal** | **0.246** | **more** different |

Both are far below the same-person range. anchor2 is *less* seed-stable than the redhead **despite easier conditions** (static/bright/frontal vs walking/dusk). Per-seed vs the reference (`ref.anchor2_static`, seed 42): s42 = 0.93 (≈ the reference clip itself — sanity ✓), **s1234 = 0.29, s7 = 0.16**. Visually (`_review/anchor2_variance.png`): all three are unmistakably "young man in a grey t-shirt" (coarse identity — wardrobe, build, hair — preserved) but **three different faces**; the requested round glasses and chin scar are not reliably rendered at all.

So removing the loud costume did **not** lower coarse stability (the grey shirt is always present) — it removed the crutch that made identity *look* preserved, revealing that the face itself is the fragile channel. **Text specifies a face; the model does not reproduce it across samples.**

---

## 2. The 2–3-person interaction regime: it breaks by face *serialization*, not melting

Study 1's crowds melted faces (H2). Study 2's narratively-realistic 2–3-person scenes fail a different, quieter way: **the model avoids committing to multiple simultaneous faces** — it stages extra people back-to-camera, in profile, or out of frame. The `faces_per_frame` coverage signal makes this measurable.

| Case | Staging | faces/frame | frames with all-N faces | what happens |
|---|---|---|---|---|
| **HB_similar_men** | symmetric handshake, both face-on | **2.0** | **16/16** | the one case it commits to two faces |
| **HA_prop_handoff** | hand book across table | 1.0–1.4 | 0–7/16 | woman staged **back-to-camera** → 2nd face dodged (`_review/HA_handoff.png`) |
| **HD_three_person** | gesture to two seated colleagues | 1.2 | **0/16** | colleagues turned/backgrounded; 3 faces never co-rendered |

- **HA** (`_review/HA_handoff.png`): the prompt **explicitly requests "both faces visible,"** yet in all three seeds the woman in the green sweater is staged in the foreground with her **back to the camera** while anchor2 faces across the table — the exact "second-face dodge" Study 1 saw in `B2_two`. This is a **hard prompt-adherence failure on an explicit instruction**, not merely a staging preference: you cannot prompt your way to two committed faces in an asymmetric two-person scene. Its raw between-identity cosines (s1234 = 0.61, s7 = 0.83) are **low-coverage artifacts** of one-face-per-frame clustering, *not* identity collapse — flagged by `frames_with_expected_count` = 0.
- **HB** (`_review/HB_similar_men.png`): the only clean two-face case (2.0 faces/frame, full coverage). The two deliberately-similar men stay **distinguishable but confusable**: between-identity cosine **0.27 / 0.48 / 0.27** across seeds — **s1234 = 0.48 is at the swap threshold**. Within-identity (each man's own face over time) is only 0.64–0.75, i.e. each face also drifts within the shot. They are rendered in profile and backlit, which is itself the model's way of softening the dual-face commitment.
- **HD**: 3 simultaneous committed faces essentially never occur — the meeting collapses to ~1 face (the speaker) with colleagues turned away.

**Net (revised by the follow-up below):** in *conversational/table geometries* the model serializes faces (HA across-table, HD seated, HB profile) and **ignores explicit "both faces visible" instructions** (HA). The failure is avoidance/serialization, more insidious than melting because each frame looks fine. **But this is scene-blocking-dependent, not a hard cap:**

### Follow-up — is the serialization a model bias or my staging? Mostly the staging.

Three 3-person scenes whose *geometry* naturally orients faces at the camera (no face-instruction added):

| case | scene | faces/frame | frames w/ all 3 | identity |
|---|---|---|---|---|
| `facing.FC_groupphoto` | posing for a group photo | **3.0** | **16/16** | 3 distinct (between 0.15), **stable** (within 0.94) |
| `facing.FA_jog` | jogging abreast **toward camera** | **3.0** | **16/16** | 3 distinct (between 0.40), drifts under motion (within 0.45) |
| `facing.FB_brunch` | brunch "in a row" at a table | 2.2 | 3/16 | table geometry still turns some away |

(`_review/facing.png`; vs HD meeting = 1.2, never 3.) **The model readily renders three simultaneous, distinct, frontal faces when the blocking faces the camera** (group photo, abreast-toward-camera). It serializes only when the scene's *natural* geometry points faces away or at each other — across-table handoff (HA), seated colleagues (HD), and even brunch "in a row" (FB, where it defaulted to the cinematic across-table arrangement with foreground backs despite the prompt). So the lever is **camera-facing blocking, chosen via the scene description** — not the number of people, and not a face-instruction (ignored, HA). Caveat: *visible ≠ identity-stable* — even with 3 faces shown, each drifts under motion (within 0.45) and is stable only when static (0.94).

---

## 3. Occlusion & viewpoint: the face does not survive

- **Occlusion (HC) — INCONCLUSIVE (the occlusion was not staged as intended).** The prompt asked anchor2 to *walk behind* a pillar and *re-emerge*, but the clip (`_review/HC_full16.png`) shows the subject **starting already hidden and simply emerging** from the pillar, then settling — there is **no pre-occlusion visible segment**. So the before/after split compares *early-emergence* (partial/turning, 3 faces) to *settled* (5 faces), not identity-before vs identity-after a mid-clip occlusion; the **0.48 cosine therefore does NOT validly measure occlusion survival** — discount it. The staging failure is itself the finding: the model **won't translate the subject toward/behind an occluder** (the same centering bias that turned the "walk" into a pivot, §3 above), so it dropped the "walk behind" beat. A clean occlusion test needs a clip that establishes the subject *before* the occluder; HC as generated can't do it.
- **Viewpoint (yaw buckets):** fidelity-to-reference is consistently higher frontal than profile but low under pose change either way — `single.anchor2_turn` 0.32 frontal / 0.21 profile; `single.anchor2_walk` 0.26 frontal / 0.19 profile. The profile→frontal turn does not "recover" the reference face on becoming frontal (0.32).
- **"Walk" rendered as an in-place pivot, not locomotion (a prompt-adherence carryover from Study 1).** With a static camera, `single.anchor2_walk` produced the subject *rotating in place* — yaw sweeps **+66° → frontal → −67°** (`_review/single_turn_walk.png`, subject stays frame-centered throughout) — instead of translating across the room. This is Study 1's subject-centric **centering bias**: the model keeps the subject centered and will not move them out of frame, so "walks across the room" collapses into a body rotation. Practically, this case is a *full pose sweep*, not translation.
- **Pose change alone resets the face:** holding the anchor and room fixed, that pose sweep drops ref-fidelity to **0.20** and intra-clip stability to **0.59** (vs ~0.90 standing still). Large yaw/pose change — whether from a turn or from "walking" that renders as a pivot — resets the face even with no translation and no scene change.

---

## 4. Prop persistence (HA red book)

The distinctive red hardcover is **present in every dense frame** (`red_detect_rate` = 1.0 across seeds) and **reasonably consistent** as the same object — CLIP cross-frame cosine **0.85 / 0.65 / 0.72** (s42/s1234/s7). So a salient, color-blocked prop persists better than a face does — consistent with the Study 1 theme that the model is reliable on coarse, color-blocked cues. **Confidence: low** (semi-automatic HSV-region + CLIP); the manual contact sheets (`_review/stress.HA_prop_handoff.*_prop_contactsheet.png`) are the ground truth and show the book held/handed without changing identity grossly, though page/detail wobble.

---

## 5. Lighting on identity (HE)

Holding **seed 42 fixed** and changing only the lighting clause (bright even → "dramatic warm side light, deep shadows"), the rendered face matches the bright-room reference at only **0.21** (`_review/HC_HD_HE.png` row 3 shows the half-shadowed face). HE's cross-seed is 0.21, about the same as the static baseline's 0.25 — i.e., relighting-via-prompt perturbs identity roughly as much as drawing a new seed does. **Caveat:** changing the prompt changes the whole diffusion trajectory, so this conflates "lighting" with prompt-perturbation sensitivity; the practical conclusion stands — **you cannot relight the same character through text and keep the face.**

---

## 6. Implications for the multi-shot project

1. **The identity channel the multi-shot mechanism must inject through is the face, and it must be non-text.** Study 2 proves text is insufficient: the *same prompt* yields cross-seed face cosine 0.25 (≈ different people), and the model won't even render the specified glasses/scar. A storyboard/text-per-shot approach cannot hold a character. The mechanism must inject a **reference-image / identity-embedding** condition (IP-Adapter-style, reference-conditioned I2V, or a model trained for it like HoloCine) — and it must act on the **face**, since wardrobe/silhouette already transfer for free.
2. **Cuts will reset identity.** The evidence is cross-seed (same prompt → 0.25) plus pose/motion resets (0.20–0.32): identity is unstable even within one prompt and scene. (The within-shot occlusion probe HC was *inconclusive* — the model didn't stage the occlusion, §3 — so it neither supports nor refutes this; the cross-seed and motion evidence already make the case.) A hard cut is a stronger discontinuity than a pose change or a new seed, so cross-shot face identity without explicit conditioning is hopeless — quantifying why Study 1's "cross-shot consistency is the open problem" conclusion holds.
3. **Per-shot face *visibility* is set by blocking, not a hard cap — but per-face *identity* is still the problem.** The model renders 3+ simultaneous distinct faces given **camera-facing blocking** (group photo / abreast-toward-camera: 3.0 faces/frame, 16/16); it serializes only in conversational/table geometries (across-table, seated, over-the-shoulder), and a face-instruction won't override that (HA ignores "both faces visible") — the fix is choosing camera-facing blocking **via the scene description**. So multi-character shots are feasible if you block them facing camera. The remaining problem is identity: even when all faces show, each drifts (within-identity 0.45 under motion, 0.94 only static) and pairs can be confusable (HB 0.27–0.48). **Use camera-facing group blocking to keep characters on-screen, but per-face identity still needs the injected conditioning from (1).**
4. **Motion, viewpoint, occlusion, and lighting each independently reset the face** (fidelity 0.2–0.48). A character who walks, turns, is briefly occluded, or moves into different light will not stay the same person. The conditioning mechanism must be **continuous and robust to pose/light**, not a one-shot init.
5. **Compounding across cuts:** every per-shot reset (seed, motion, occlusion, light) stacks across a sequence — a 6-shot scene re-rolls the protagonist's face ~6× from a distribution whose self-similarity is ~0.25. Without injected identity, the protagonist visibly changes shot-to-shot. This is the single highest-priority problem for the project, and Study 2 gives it a number to beat: **any candidate mechanism must lift cross-shot face cosine from ~0.25 toward the same-person range (≳0.5).**

---

## Appendix — key metrics (all 18 clips)

| case | kind | detect | ref-fid (mean) | intra-clip | between-id | notes |
|---|---|---|---|---|---|---|
| ref.anchor2_static | single | 1.00 | 0.89* | 0.90 | — | reference source |
| variance.anchor2_static.{42/1234/7} | single | 1.00 | 0.93/0.29/0.16 | 0.90/0.94/0.97 | — | **cross-seed 0.246** |
| single.anchor2_walk | single | 1.00 | 0.20 | 0.59 | — | "walk" rendered as in-place pivot (yaw +66°→−67°); pose sweep resets face |
| single.anchor2_turn | single | 1.00 | 0.27 | 0.62 | — | frontal 0.32 / profile 0.21 |
| stress.HC_occlusion | occlusion | 0.875 | 0.13 | 0.55 | — | occlusion NOT staged (subject starts hidden, just emerges) → 0.48 invalid as survival; **inconclusive** |
| stress.HB_similar_men.{42/1234/7} | 2-person | — | — | — | **0.32/0.48/0.27** | clean 2 faces/frame; s1234 borderline |
| stress.HA_prop_handoff.{42/1234/7} | 2-person+prop | — | — | — | (low-cov) | 2nd face dodged; red book rate 1.0, CLIP 0.85/0.65/0.72 |
| stress.HD_three_person | 3-person | — | — | — | (low-cov) | 1.2 faces/frame, never 3 |
| stress.HE_lighting.{42/1234/7} | single | 1.00 | 0.21/0.09/0.26 | 0.95 | — | relight ≠ same face; cross-seed 0.21 |
| facing.FC_groupphoto | 3-person | — | — | — | 0.15 | **3.0 faces/frame, 16/16** — camera-facing blocking → 3 stable distinct faces (within 0.94) |
| facing.FA_jog | 3-person | — | — | — | 0.40 | 3.0 faces/frame, 16/16 (toward camera); drifts under motion (within 0.45) |
| facing.FB_brunch | 3-person | — | — | — | 0.08 | 2.2 faces/frame — table geometry still serializes (defaulted to across-table backs) |

*ref-fidelity of the reference clip vs its own single reference frame. Cross-seed redhead baseline (Study 1 `B1_anchor` trio) = 0.343 for comparison.
