# Phase 9: final pipeline, error investigation, quality bar, FPS, retrieval and demo

Plan: `research/Sprint_Notes/Phase9_plan.md` (approved 2026-11-26). Executor: Claude Code on the lab PC (RTX 4000 Ada). All numbers come from scripts. Seed 42. Inference only.

## 0. Pre-registered protocol (committed before any Phase 9 number)

This section is committed before any Phase 9 result is computed.
- Allowed before this commit (they produce no metric): code, the MEVA clip download, and embedding runs.
- §0b fixes the final configuration after the development runs, and it is committed before the confirmation split is read.

### 0.1 Decisions (Abser, 2026-11-26)
| # | Setting | Value |
|---|---|---|
| D1 | Tracker | ByteTrack with the Phase 8 face term: cost (1 − λ)·(1 − IoU) + λ·(1 − cos), λ = 0.5. Applied when both faces have score ≥ 0.5 and native box height ≥ 32 px |
| D2 | Quality bar | A track (tracklet) whose **mean face height is below 23 px** gets no identity; it is shown as "low quality". Mean face height = the mean native box height of its usable faces (score ≥ 0.5, height ≥ 16 px; Phase 8 rule) |
| D2a | Expected coverage and action | Expected coverage on MEVID: about 74%. 23 px is the quarter cut of Phase 8: the 25th percentile of the mean face height of the 3,188 tracklets is 22.66 px, and 23 px keeps 73.7% (`scripts/phase9_prereg_numbers.py` → `outputs/video/phase9/prereg_numbers.json`, from Phase 8 outputs only). **Demo coverage floor: 60%.** Below 60%, the coverage is reported and the threshold is **not** retuned. The threshold also stays at 23 px when coverage is above 60% |
| D2b | Error statement | The report gives the error of the kept tracks at 23 px with its CI, and states plainly that it is still high if it is. MS1MV2 R1 at 23 px, from the Phase 8 outcomes: 39.5% of the kept tracklets wrong, against 50.5% overall |
| D3 | Aggregation rule | R4*: norm pooling, min-max, λ = 5 (`src/video/aggregate.py:r4s_np_star`). Quality q = MagFace (MS1MV2) raw norm. R2 and R1 are reported rows. **Fallback:** if R4* is below R2 on the development split with WebFace4M (paired 95% CI of R4* − R2 entirely below zero), R2 becomes the default |
| D4 | Backbone | AdaFace IR-101 WebFace4M, standalone checkpoint `models/caface/adaface_ir101_webface4m.ckpt`, through `src/recognizer.py`. Flip off: this is how the Phase 8 WebFace4M rows were made. The MagFace network stays, for q. **All Phase 9 WebFace4M features are re-embedded in `envs/video`** (`scripts/phase9_embed.py`: `wf_<tracklet>.npz`, `gallery_wf.npz`), because the Phase 8 features were made from crops warped by a different OpenCV (0.7, check 1) |
| D5 | Detector | SCRFD det_10g, official preprocessing, NMS 0.45. ChokePoint: `full1280`. MEVA: the mode per camera from `scripts/video_mode_calibrate.py` on the camera's calibration clip (0.6) |
| D6 | Open-set operating point | Threshold at FPIR 0.1 |
| D7 | Deferred | YouTube Faces usage terms, appendix T2, PaSC (access blocked by ISP and VPN filtering) |

### 0.2 MEVID split (Part B)
- **Data:** the 3,188 Phase 8 tracklets: eligible, of persons enrolled at the 48 px gallery bar.
- **Development:** tracklets of MEVID train-split persons (2,297 tracklets).
- **Confirmation:** tracklets of test-split persons (891 tracklets).
- **Gallery:** all 170 persons enrolled at 48 px, in both splits.
- **Confirmation access:** `scripts/mevid_errors.py` reads the confirmation tracklets only with `--confirm`. That flag is run once, after the §0b commit (acceptance check 6).
- **What is not held out:** Phase 8 used all of MEVID, so D3 and D4 were chosen with the confirmation persons in view. Only the Phase 9 fixes (0.4) are chosen without them.

### 0.3 Hypotheses (confirmation split, one look)
- **H1 (closed set):** Rank-1 of the frozen final configuration minus Rank-1 of the Phase 8 baseline (AdaFace MS1MV2, flip on, R1).
  - Paired per tracklet; the baseline is read from `outputs/video/mevid/results/closed_records_adaface_bar48.csv`.
  - Cluster bootstrap over persons, 1,000 draws, seed 42.
  - Supported if the 95% CI is above zero.
- **H2 (open set):** fold-averaged TPIR1 at FPIR 0.1 of the final configuration minus that of the baseline.
  - Folds: 5 folds of the confirmation persons that have an eligible tracklet (numpy `default_rng(42)` permutation, `array_split`). In fold k the held-out persons are removed from the gallery; train persons always stay enrolled.
  - Threshold per fold: the 0.9 quantile of the held-out tracklets' top-1 similarities (Phase 8 arithmetic).
  - Bootstrap: both configurations use the **same** person resamples (paired). The Phase 8 implementation drew them separately, which gave a wider, conservative CI. The paired form is used from Phase 9 on.
  - Supported if the 95% CI is above zero.
- **Secondary (confirmation; development rows reported too):**
  - coverage and error at 23 px, with CIs;
  - the error-vs-coverage curve over thresholds 16 to 48 px (step 1 px) and over rejected fractions 0 to 0.5 (step 0.01);
  - the residual-quality test (0.5).

### 0.4 Part B: error investigation and fixes (development split only)
**B1 baseline.** On development: single frame, R1, R2 and R4* with WebFace4M (q = MagFace norm), and the same rows with MS1MV2 for reference. The D3 fallback is applied here. The resulting rule is "the default".

**B2 decomposition** (descriptive, no test). Error of the default against:
- face height bins: 16–20, 20–24, 24–32, 32–48 and ≥ 48 px;
- yaw proxy y = |x_nose − (x_left eye + x_right eye)/2| / |x_right eye − x_left eye| (SCRFD 5-point order), tracklet mean, quartiles;
- Laplacian variance, quartiles;
- detector score, quartiles;
- camera;
- number of usable faces;
- the person's best gallery face height.

It also reports:
- the rank of the true identity among the 170 (share of errors with the true identity at ranks 2–5);
- the concentration of errors over persons (share of errors from the worst 10% of persons);
- the 10 most frequent (true, predicted) pairs.

**B3 visual audit.**
- **Sample:** 120 wrong tracklets with mean face height ≥ 23 px, drawn with numpy `default_rng(42)`, plus 40 correct ones from the same height range as controls. Shuffled, with outcomes hidden.
- **Sheet:** per tracklet, 5 evenly spaced face crops, the true person's gallery photo and the predicted person's gallery photo, unlabelled as "true" or "predicted". The sheet is local only.
- **Tags (several allowed):**
  - not a face or back of head;
  - profile (more than about 45°);
  - blur;
  - occlusion;
  - low light or IR;
  - tiny;
  - wrong person in the tracklet;
  - gallery mismatch (poor photo, or appearance change such as hair, glasses or hat);
  - look-alike;
  - nothing visible.
- **Labelers and agreement:** two team members label independently. Agreement is Cohen's kappa per tag.
- **Use:** the audit describes causes and does not select fixes.

**B4 fixes.** Fixed before any B1 number. All are inference only.

| Fix | Definition | Measured on |
|---|---|---|
| F1 frame filter | Before aggregation, drop faces with yaw proxy > 0.35 or detector score < 0.6. If fewer than 3 faces remain, the tracklet is used unfiltered | closed-set Rank-1 |
| F2 resolution-matched gallery | For each usable gallery face, the photo is resized (INTER_AREA) so that the face box height is 24 px and 32 px, then aligned with the scaled keypoints (`norm_crop`) and embedded. The template is the normalised mean of the native, 24 px and 32 px embeddings | closed-set Rank-1 |
| F3 flip | WebFace4M embeddings with the flip sum (probes and gallery) | closed-set Rank-1 |
| F4 fusion | Similarity = 0.5·cos(WebFace4M) + 0.5·cos(MS1MV2), each with the default rule | closed-set Rank-1 |
| F5 cohort normalisation | Probe score s' = s − mean of the probe's 10 highest cosines to a cohort of 2,000 TinyFace distractors (`Gallery_Distractor`, seeded, disjoint from the Part E padding set; resize-only, as Phases 1–3). It does not change the closed-set decision | open-set TPIR1 at FPIR 0.1 (5 folds of the development persons, built as in H2) |

**Adoption rule:**
- F1–F4: paired difference to the default, cluster bootstrap over persons (1,000 draws). A fix is adopted if the Bonferroni CI (level 1 − 0.05/4) is entirely above zero.
- F5: adopted if its 95% CI is above zero.
- F4 needs one more condition: the lab-PC end-to-end rate at 720p with both backbones must be at least 10 frames per second (the demo floor of Phase 8 §14.1), in the slowest detector mode that the calibration assigns to the demo cameras (`scripts/phase9_fps.py` → `fps_condition.json`). Otherwise it is reported but not adopted.
- The adopted fixes are combined and measured once on development. If the combination is below the best single adopted fix, only that fix is kept.
- §0b records the frozen configuration.

### 0.5 Residual-quality test (Abser's concern: height cannot see blur, pose or occlusion)
- **Data:** the tracklets kept by the 23 px bar.
- **Method:** the Phase 8 Part C test with the default configuration's errors. This is the area under the error-vs-rejected-fraction curve over 0–0.5, minus the random area, with a paired cluster bootstrap and Bonferroni over the signals.
- **Signals:** MagFace norm, mean yaw proxy (negated, so that higher is better), Laplacian variance, and mean face height (as the reference).
- **Order:** development first, then confirmation.
- **Outcome:** if the MagFace norm helps on both splits, a second gate is proposed to Abser for after Phase 9. It is not adopted in Phase 9.

### 0.6 Parts C–F
- **C. ChokePoint end-to-end** (the clips with ground truth and the Phase 6 detections; identity on the SC clips as in Phase 8 Part D). These are not held out; they show the final configuration works end to end.
  - Inputs: WebFace4M embeddings of every detection with score ≥ 0.5 (`embed_webface4m.npz` next to the Phase 6 `embed.npz`, same `det_id` order).
  - Tracker: the stress conditions S0–S5 of `scripts/video_tracker_stress.py`, with the face term on WebFace4M cosines (flip off; if F3 is adopted, only the identity templates use the flip).
  - Comparison arm: the Phase 8 configuration (MS1MV2, R1, MS1MV2 face term) on the same folds; paired per-clip difference over S0–S5, cluster bootstrap over clips.
  - Reported: IDF1, HOTA, ID switches; open-set track-identity accuracy at FPIR 0.1 (the Phase 8 Part D definition, `scripts/mevid_tracker_identity.py`), with tracks templated by the default rule; the share of tracks under the 23 px bar.
  - Rule: if IDF1 under S1–S3 with the WebFace4M face term is below the λ = 0 IDF1, this goes to Abser as a decision. λ is not retuned.
- **D. FPS at 720p.**
  - Frames: 300 frames of each MEVA demo clip, resized to 1280×720.
  - Settings: single stream, batch 1.
  - Stages: decode, detect (`full640`, `full1280`, `tiled`), align + WebFace4M, align + MS1MV2 (for F4), MagFace norm, track, aggregate, search. Median ms per frame, per face or per track; end-to-end ms per frame from the medians.
  - Devices: lab PC; T4 on Colab (Umar). If no T4 is available, the reason is stated.
- **E. Retrieval.**
  - FAISS `IndexFlatIP` against `IndexHNSWFlat` (M 32, efConstruction 200, efSearch 64).
  - Galleries: 10², 10³ and 10⁴ entries: the 170 MEVID templates, plus WebFace4M embeddings of seeded TinyFace distractors to fill up. For 10², 100 MEVID templates are chosen at random (seed 42).
  - Probes: all 3,188 tracklet templates of the frozen configuration (§0b).
  - Reported: Rank-1 against MEVID ground truth, agreement of the HNSW top-1 with the Flat top-1, and median query latency (batch 1, 1 thread).
- **F. MEVA demo.**
  - Clips: 8 cameras that have drop-5 clips and ≥ 50 eligible MEVID tracklets (G329, G330, G340, G505, G507, G508, G509, G639). For each camera, 2 clips are drawn with numpy `default_rng(42)` from the alphabetically sorted list: the first is the demo clip, the second the calibration clip. The list is in `outputs/video/phase9/meva_clips.txt` (SHA-256 of the files in `meva_sha256.txt`). The selection used only the S3 file listing.
  - Gallery: the 170 persons (MEVID front check-in photos, ≥ 48 px), templated as in the frozen configuration.
  - Open-set threshold: the mean over the 5 development folds of the FPIR 0.1 threshold of the frozen configuration (`frozen_config.json`, `demo_threshold`).
  - Detector mode per camera: `scripts/video_mode_calibrate.py` on the camera's calibration clip (rule: 5th percentile of face height ≥ 32 px → `full640`, else `tiled`). If the calibration frames contain no face: `tiled`.
  - Pipeline order: detect → embed (WebFace4M + MagFace norm for score ≥ 0.5) → ByteTrack with the face term → identify. Offline per clip.
  - Output: an annotated MP4 per clip (local only).
  - **Coverage, primary** (matched to the MEVID eligibility rule): among tracks with ≥ 5 usable faces (score ≥ 0.5, height ≥ 16 px), the share with mean usable-face height ≥ 23 px, against the 60% floor.
  - **Coverage, broad:** among all tracks with at least one face of score ≥ 0.5; a track with no usable face counts as below the bar.
  - Also reported per clip: counts of identified / unknown / low-quality tracks, and runtime per stage.
  - Qualitative check: one team member compares 30 seeded identified tracks with the check-in photos. MEVA has no face-identity labels, so this is not a measured accuracy.

### 0.7 Acceptance checks (`outputs/video/phase9_checks.json`; a failure is a STOP)
1. WebFace4M through `src/recognizer.py` (alias `adaface_wf4m`) is the network that made the Phase 8 `cf_*.npz` features: cosine > 0.9999 on 100 seeded MEVID faces **given identical crops**.
   - **Result before this commit (amended check).** As first written, the check compared crops re-made in `envs/video` with the Phase 8 features, and it failed: cosine minimum 0.948, median 0.99965.
   - **Cause.** `envs/caface` has OpenCV 5.1.0 and `envs/video` has 4.13.0. `norm_crop`'s warp of the same tiny chips differs by a mean of 0.13 grey levels (maximum 5).
   - **Model equivalence.** Given the crops made in `envs/caface`, the pipeline recognizer reproduces the Phase 8 features: cosine minimum 0.9999996.
   - **Consequence.** The network is the same; the crops differ. Phase 9 therefore re-embeds every WebFace4M feature through the pipeline path (0.1, D4). The Phase 8 WebFace4M rows stand as reported, with this caveat.
   - The numbers above come from a first diagnostic run. The amended check is run formally by `scripts/phase9_checks.py --check 1a` (`envs/caface`) and `--check 1` (`envs/video`).
2. The pipeline set to the Phase 6/7 switches (MS1MV2, R1, λ 0, no bar) reproduces the Phase 7 ChokePoint tracker table byte for byte, and `FaceEmbedder` with its defaults gives exactly the stored Phase 6 embeddings and MagFace norms on 100 seeded ChokePoint faces.
3. The pipeline's track templates equal `src/video/aggregate.py` on cached tracklets.
4. The identity is withheld exactly when the mean face height is below 23 px (unit test).
5. The FAISS Flat top-1 equals exact NumPy search for every probe.
6. The development and confirmation persons are disjoint, and `git log` shows the §0b commit before the confirmation result files.
7. CPU reruns are byte-identical; a demo rerun on one clip gives identical tracks.

### 0.8 Limitations stated in advance
- D3 and D4 were chosen on all of MEVID (0.2).
- MEVID tracklets come from MEVID's own tracking, and its faces are body-chip crops.
- The MEVA demo clips come from the same actors and cameras as MEVID, and they have no identity labels.
- ChokePoint is not held out.
- TinyFace distractors are low-resolution crops, so the large-gallery retrieval table measures speed and approximation more than realistic confusion.

## 0b. Frozen configuration (committed before the confirmation split is read)

Computed on the development split only (2,297 tracklets of 99 train-split persons; `scripts/mevid_errors.py --stage dev` and `--stage combine`). Tables: `outputs/video/mevid/phase9/dev_*.csv`, `dev_summary.json`.

- **D3 fallback applies.** With WebFace4M, R4* is below R2: Rank-1 0.6295 vs 0.6569, R4* − R2 = −0.0274 (95% CI −0.0405 to −0.0155). By the rule in 0.1, **R2 is the default rule**. With MS1MV2, R4* is still the best rule (0.4737 vs R2 0.4567, R1 0.4458), as in Phase 8: the advantage of R4* does not carry over to the stronger backbone.
- **No fix is adopted** (Bonferroni CIs over F1–F4; 95% CI for F5). Paired differences to the default (WebFace4M R2, Rank-1 0.6569):
  - F1 frame filter: −0.0122 (Bonferroni CI −0.0240 to −0.0004): worse.
  - F2 resolution-matched gallery: +0.0070 (−0.0070 to +0.0207): no clear effect.
  - F3 flip: −0.0044 (−0.0156 to +0.0061): no clear effect.
  - F4 fusion with MS1MV2: −0.0610 (−0.0804 to −0.0425): worse. The speed condition is therefore not needed.
  - F5 cohort normalisation, open-set TPIR1 at FPIR 0.1: 0.3725 vs 0.4945, −0.1219 (−0.1428 to −0.0870): worse.
- **Frozen configuration** (`outputs/video/mevid/phase9/frozen_config.json`): AdaFace IR-101 WebFace4M, flip off, native gallery templates, rule R2 with the MagFace norm as weight, no frame filter, no fusion, no cohort normalisation, quality bar 23 px, FPIR 0.1. Demo threshold (mean of the 5 development-fold thresholds): 0.26899.
- **Development numbers seen before this commit** (they do not change the configuration):
  - error 34.3% overall;
  - at 23 px, 1,598 of 2,297 tracklets kept, with 24.4% error among them;
  - B5 on development: all four signals help within the kept tracklets; the MagFace norm most (area difference −0.0262, Bonferroni CI −0.0358 to −0.0172), face height −0.0148.
- **Exploratory observation, not part of any test:** the mean detector score separates errors strongly in B2 (error 64.5% in its lowest quartile, 14.3% in its highest). It was not among the pre-registered B5 signals and is not used in Phase 9.
- **Checks so far:** 1 (amended), 3, 4 and 5 pass (`outputs/video/phase9_checks.json`).
- **Audit:** the 160-tracklet sheet (`outputs/video/mevid/audit/sheet.csv`) goes to two labelers now. The key stays out of git until both label files exist.

## 1. Summary
- **Final configuration** (frozen in §0b from the development split): AdaFace IR-101 **WebFace4M**, rule **R2** (MagFace-norm weighted mean), quality bar **23 px**, open set at FPIR 0.1, ByteTrack with the face term (λ 0.5).
  - R2 replaced R4* by the pre-registered fallback: on WebFace4M, R4* is below R2 (−0.0274, CI −0.0405 to −0.0155). R4* is better only on the weaker MS1MV2 backbone.
- **Both confirmation hypotheses are supported** (891 tracklets of 52 test-split persons, read once after the §0b commit):
  - H1, closed-set Rank-1: 0.6207 (Phase 8 MS1MV2 R1) → 0.7340, +0.1134 (CI +0.0838 to +0.1511).
  - H2, open-set TPIR1 at FPIR 0.1: 0.5424 → 0.6326, +0.0902 (CI +0.0708 to +0.1342).
- **Error investigation.**
  - Error rises steeply as faces get smaller: 60% at 16–20 px, 17% at ≥ 48 px (development).
  - It also rises with low detector score, blur, few usable faces, and on two cameras (339 and 424).
  - 38% of errors have the true identity at rank 2–5 (near misses); 37% have it beyond rank 20.
  - None of the five pre-registered fixes helped. Frame filtering, fusion with MS1MV2 and cohort normalisation made results worse. The error reduction in Phase 9 comes from the backbone change.
- **Quality bar at 23 px:**

  | Split | Tracklets kept | Error of kept tracklets |
  |---|---|---|
  | Confirmation | 84.2% | 18.0% (CI 11.0–28.1) |
  | Development | 69.6% | 24.4% (CI 20.3–29.3) |

  - The error is lower than Phase 8 (39.5% at the same bar) but still high: about one kept track in five is misidentified.
  - The error-vs-coverage curve is not monotone. Error is lowest at 28–32 px (about 14.6%) and rises again for the largest faces, so the operating point is a policy choice.
- **Abser's concern is confirmed.** Within the tracklets the bar keeps, face height no longer predicts errors on the confirmation split. The MagFace norm does on both splits (confirmation: −0.0378, Bonferroni CI −0.0591 to −0.0191), and yaw and blur do too. A second gate on the MagFace norm is proposed for after Phase 9 (§0.5); it is not adopted here.
- **ChokePoint end-to-end (not held out):** the face term on WebFace4M behaves like the MS1MV2 one. ByteTrack IDF1 under S1–S3 is 0.754 / 0.780 / 0.801, against 0.733 / 0.558 / 0.242 without the face term, so no decision is needed. Open-set track identity matches the Phase 8 configuration (+0.0036, CI +0.00005 to +0.0106); both are at ceiling because ChokePoint faces are large, and none falls under the 23 px bar.
- **Frame rate (lab PC, 720p, batch 1):**
  - **Pre-registered measurement:** 49 fps in `full640`, 14 fps in `full1280` and 9.4 fps in `tiled` (the mode calibration gives all 8 MEVA cameras). On that number the pipeline is just under the 10 fps demo floor. A Colab T4 gave 25.2 / 12.4 / 10.4 fps.
  - **The pre-registered numbers understate the lab PC.** The script runs the three detector modes in turn on every frame. On the lab PC's onnxruntime, every change of input shape costs extra GPU time: the network call takes 46 instead of 18 ms in `full1280`, and 70 instead of 22 ms in `tiled`.
  - **One mode per stream, as the pipeline runs:** detection takes 15 / 45 / 58 ms per frame, and end to end at the demo's face density the rate is **37 / 17 / 14 fps**. That is above the floor (diagnostic, §7).
  - **Ruled out:** contention, and the two-cuDNN setup.
- **Retrieval:** at 10⁴ entries, HNSW returns the same top-1 as exact search for 91.6% of probes and queries in 0.21 ms instead of 0.54 ms (batch 1, one thread). At 10² and 10³ it is exact or nearly so (100% and 99.1%). Low-resolution TinyFace padding lowers Rank-1 as the gallery grows, as stated in §0.8.
- **MEVA demo (8 cameras, 72,000 frames):** 171 face tracks; 62 identified, 62 unknown, 47 low quality. Primary coverage is 81.6% pooled, and no clip is below the 60% floor. The offline rate is 10.4 fps pooled. Identity on MEVA is qualitative: no labels exist. In the 30-track check, a person found no obvious mismatch (24 same, 6 unsure), but at these face sizes the check is weak.

## 2. What was built
- `configs/video.yaml` block `final`; WebFace4M alias `adaface_wf4m` (`recognizer_arch`, `recognizer_flip`).
- `src/video/embed.py` (alias, `quality=False`), `src/video/pipeline.py` (named embed output), `src/video/identify.py` (template → bar → search → label), `src/video/index.py` (FAISS Flat/HNSW).
- `scripts/phase9_embed.py` (WebFace4M re-embedding in `envs/video`, the resolution-matched gallery, TinyFace cohort and padding), `scripts/mevid_errors.py` (Part B, gated confirmation), `scripts/mevid_audit.py` (B3), `scripts/phase9_chokepoint.py` (Part C), `scripts/phase9_fps.py` (Part D), `scripts/phase9_retrieval.py` (Part E), `scripts/video_demo.py` (Part F), `scripts/phase9_checks.py`, `scripts/phase9_report_tables.py`, `scripts/phase9_prereg_numbers.py`.
- `scripts/video_tracker_stress.py --lam 0.5 --backbone webface4m`.

## 3. Acceptance checks
All results are in `outputs/video/phase9_checks.json`.

| Check | Status | Notes |
|---|---|---|
| 1 | pass (amended before the §0 commit, §0.7) | Same network given identical crops: cosine ≥ 0.9999995. |
| 2 | pass | The λ = 0 tracker table equals Phase 7 byte for byte (SHA-256 5097c822…). The default embedder gives the stored Phase 6 embeddings and MagFace norms exactly on 100 seeded ChokePoint faces. |
| 3 | pass | Pipeline templates equal `aggregate.py` (R2), 50 of 50. |
| 4 | pass | Quality-bar unit test. |
| 5 | pass | FAISS Flat equals exact search, synthetic and on the 3,188 real probes at every gallery size. |
| 6 | pass | Persons are disjoint (99 development, 52 confirmation). The §0b commit (frozen configuration) precedes the commit of the confirmation results (f6acb17). |
| 7 | pass | Byte-identical reruns: development stage, confirmation recomputed into a temporary folder, retrieval (apart from timings), and the demo tracks and labels for G507. |

Check 2's first formal run failed (75 of 100 faces identical). The check embedded each face alone, while the pipeline embeds all faces of a frame together, and the batch size changes the last bits on the GPU (cosine ≥ 0.9999998). With the pipeline's batch, all 100 are identical. The check was corrected; the pipeline code was not changed.

## 4. Part B: error investigation (development split)
- **B1.** WebFace4M single-frame Rank-1 is 0.4372; R1 0.6522, R2 0.6569, R4* 0.6295. MS1MV2 reference: single 0.2923, R1 0.4458, R2 0.4567, R4* 0.4737. The fallback test is in §0b.
- **B2.** Error of the default (34.3% overall) by:
  - face height: 60.0% (16–20 px), 46.4% (20–24), 36.4% (24–32), 25.1% (32–48), 16.9% (≥ 48);
  - Laplacian variance quartiles: 49.0% → 20.0%;
  - detector score quartiles: 64.5% → 14.3%;
  - usable faces: 55.7% (5–12) → 20.4% (39–50).
  
  Other patterns:
  - The yaw proxy is U-shaped: lowest error in its second quartile, highest in its fourth.
  - Persons with larger gallery faces have more errors (30.4% → 41.5% by quartile of the best gallery face height). A resolution gap between gallery and probe is a plausible cause, but F2, which aimed at it, did not help clearly.
  - Two cameras stand out: 339 (83.8%) and 424 (70.9%).
  - 29.8% of errors come from the worst 10% of persons.
  - One confusion pattern recurs: predicted person 230 appears in 5 of the 10 most frequent confusions.
- **B3 audit** (`outputs/video/mevid/audit/`: `agreement.csv`, `taxonomy.csv`, both labellers' files, `key.csv`).
  - **Labellers:** Raghib and Umar, independently, all 160 tracklets: 120 wrong decisions with mean face height ≥ 23 px and 40 correct controls, shuffled and blind. The third file, `labels_abser.csv`, is empty and is not used.
  - **Cohen's kappa:**
    - good (≥ 0.6) for occlusion (0.87), nothing visible (0.66), not a face (0.64) and profile (0.60);
    - moderate for blur (0.43);
    - poor for low light or IR (0.17) and gallery mismatch (0.07), which the labellers read differently, so these two are not interpreted;
    - "tiny" was never used (kappa 1.0 trivially): the sample is above the 23 px bar by design.
  - **Tag shares** (a tag counts when both labellers set it), wrong decisions (n = 120) against correct controls (n = 40):

    | Tag | Wrong | Correct |
    |---|---|---|
    | profile | 42.5% | 37.5% |
    | blur | 34.2% | 20.0% |
    | occlusion | 8.3% | 2.5% |
    | not a face | 6.7% | 0% |
    | low light | 5.0% | 0% |
    | nothing visible | 2.5% | 0% |

  - **Reading.**
    - Pose and blur are common in this low-resolution footage whether the decision was right or wrong. What separates the errors is more **blur**, **occlusion** and **non-faces** (back of head, hair). This matches B5, where the MagFace norm, the yaw proxy and the Laplacian predict errors among the kept tracklets.
  - **Two tags reconciled after labelling** (no relabelling):
    - **look alike** is defined only when A and B show different people, which is never the case for a correct control (A and B are then the same person). It is therefore reported on the **120 errors only**: Raghib set it 0 times and Umar 2 times, raw agreement 118 / 120 (98.3%); kappa is not informative for so rare a tag. The ticks on controls (the overall kappa 0.76 and the 70% share) are an artefact of the photo layout and are not used. The reading: the true and the predicted person look clearly different, so the errors are **not** confusions between similar-looking people. They come from probe faces that carry too little identity.
    - **wrong person in tracklet** is **dropped**. Its guide definition merged two meanings: the crops switch between people, or the crops show someone other than both photos. The labels cannot separate them, and the tag is set about as often for errors (Raghib 59, Umar 55 of 120) as for controls (20 and 14 of 40). Whether MEVID tracklets themselves mix people was not checked.
    - Only 2.5% of errors show nothing visible to explain them.
    - Shares only, without CIs (descriptive, §0.4). With 40 controls, the wrong-vs-correct differences are indicative, not tested.
- **B4 fixes.** None adopted (§0b). Two of them hurt:
  - The frame filter removed informative faces.
  - Cohort normalisation with low-resolution TinyFace crops lowered the score of exactly the hard, low-resolution probes.
- **B5 (development):** all four signals help within the kept tracklets; the MagFace norm most.

## 5. Confirmation (test-split persons, one look)
- H1 and H2 as in the summary.
- **Coverage at 23 px:** 84.2% (CI 78.6–88.7), above the expected ~74% from Phase 8. The confirmation split has fewer very small faces: the 25th percentile of mean face height is 26.7 px there, against 21.6 px on development (means 38.2 and 39.1 px). The threshold stays at 23 px (D2a).
- **Error of the kept tracklets:** 18.0% (CI 11.0–28.1), against 26.6% over all confirmation tracklets.
- **Curve:**

  | Threshold | Coverage | Error of kept tracklets |
  |---|---|---|
  | 16 px | 100% | 26.6% |
  | 20 px | 90.7% | 22.2% |
  | 23 px | 84.2% | 18.0% |
  | 28 px | 72.1% | 14.6% |
  | 32 px | 61.2% | 14.7% |
  | 40 px | 36.6% | 18.7% |
  | 48 px | 25.5% | 21.1% |

  Raising the bar beyond 28–32 px makes things worse. The largest faces are near the camera and steeper in pose (B2 yaw pattern).
- **B5 (confirmation):** the MagFace norm helps (−0.0378), yaw proxy (−0.0282) and Laplacian (−0.0177) also help; face height does not (−0.0113, Bonferroni CI −0.0286 to +0.0103).

## 6. Part C: ChokePoint end-to-end
- **Face term on WebFace4M cosines** (λ 0.5, ByteTrack; `outputs/video/phase9/tracker_face/lam0.5_webface4m/summary.csv`):

  | Condition | IDF1, WebFace4M face term | IDF1, MS1MV2 face term (Phase 8) | IDF1, λ = 0 |
  |---|---|---|---|
  | S0 | 0.706 | 0.706 | 0.706 |
  | S1 | 0.754 | 0.754 | 0.733 |
  | S2 | 0.780 | 0.784 | 0.558 |
  | S3 | 0.801 | 0.806 | 0.242 |
  | S4 | 0.681 | 0.682 | 0.682 |
  | S5 | 0.652 | 0.653 | 0.652 |

  ID switches per clip stay near zero under S1–S3. The §0.6 rule needs no decision.
- **Open-set track identity at FPIR 0.1** (SC clips, 5 rotated folds; same folds as Phase 8 Part D): final configuration (WebFace4M, R2, WebFace4M face term) against Phase 8 (MS1MV2, R1, MS1MV2 face term).
  - Identical under S0–S4 (0.864 to 0.898).
  - Under S5, 0.884 against 0.863.
  - Paired per-clip difference over S0–S5: +0.0036 (CI +0.00005 to +0.0106, 24 clips).
  - ChokePoint stays at ceiling for both backbones (large faces). No ChokePoint track falls under the 23 px bar.

## 7. Part D: frame rate
- **Per-stage medians, lab PC** (`fps_labpc_per_clip.csv`, 300 frames per clip at 720p):

  | Stage | Median time |
  |---|---|
  | Decode and resize | 4–6 ms per frame |
  | Detect, `full640` | 14–23 ms per frame |
  | Detect, `full1280` | 62–71 ms per frame |
  | Detect, `tiled` | 97–120 ms per frame |
  | Align + WebFace4M | 5–16 ms per face |
  | Align + MS1MV2 (flip) | 10–32 ms per face |
  | MagFace norm | 5–16 ms per face |
  | ByteTrack with the face term | 0.1–0.8 ms per frame |
  | Aggregate | under 0.1 ms per track |
  | Search | under 0.1 ms per track |

  Per-face costs fall as more faces share a batch.
- **End to end** (pre-registered, from the medians): 49.3 fps (`full640`), 14.3 fps (`full1280`), 9.4 fps (`tiled`). Adding MS1MV2 (F4) changes almost nothing here, because 5 of the 8 clips have almost no faces in their first 300 frames.
- **Sensitivity row (not pre-registered):** at the demo's face density (0.36 faces per frame), 37.2 / 13.0 / 8.8 fps with WebFace4M, and 28.3 / 11.7 / 8.2 fps with both backbones.
- **F4 speed condition:** not met (9.4 fps in `tiled`, under 10). F4 was already rejected on accuracy.
- **Caveat:** the lab-PC timings were taken while BitTorrent loaded disk D: (not stopped: it is not the team's to stop).
- **T4 (Colab, Umar; `fps_t4*.csv`):** 25.2 fps (`full640`), 12.4 fps (`full1280`), 10.4 fps (`tiled`); with MS1MV2 added, 24.1 / 12.1 / 10.1.
  - The T4 is slower than the lab PC in `full640` detection (about 15–33 against 14–23 ms per frame) and in decoding (Colab's CPU: 12–25 against 4–6 ms).
  - It is faster in the pre-registered `full1280` and `tiled` detection: tiled 68–126 against 97–120 ms per frame.
- **Diagnostic: why the lab PC looked slower than a T4** (not pre-registered; `scripts/phase9_fps_diag.py`, outputs `outputs/video/phase9/fps_diag_*.json`).
  - **Setup:** run on 1 December on the idle lab PC, with no other GPU job (Umar's guarantee: no process above 5% of the GPU); BitTorrent was still running. Frames: the first 300 frames of G507 and G330, at 720p.
  - **Measured:** each detection call split into the onnxruntime network call (GPU) and the CPU rest (resize, normalisation, box decoding and NMS at the 0.02 floor, tile merging).

  | Setup | `full640` total / GPU / CPU | `full1280` total / GPU / CPU | `tiled` total / GPU / CPU |
  |---|---|---|---|
  | Pipeline (torch first), one mode per run | 15.0 / 5.1 / 9.9 | 45.3 / 18.0 / 26.5 | 58.4 / 21.7 / 35.0 |
  | onnxruntime only (no torch, its own cuDNN 9.27), one mode per run | 13.5 / 5.6 / 7.9 | 41.1 / 19.7 / 21.4 | 61.5 / 23.8 / 35.5 |
  | onnxruntime only, cuDNN search "heuristic" | 14.9 / 6.1 / 8.4 | 42.4 / 19.6 / 22.9 | 56.8 / 23.1 / 33.5 |
  | Pipeline, **modes alternating on every frame** (as `phase9_fps.py`) | 15.6 / 8.1 / 7.9 | **68.9 / 45.9 / 22.4** | **105.1 / 69.8 / 33.4** |
  | Pipeline, modes alternating, "heuristic" | 14.0 / 6.8 / 8.2 | 67.2 / 45.2 / 22.0 | 94.5 / 64.0 / 34.9 |

  (all in ms per frame)
  - **Conclusion:** alternating the modes reproduces the pre-registered lab-PC rates: 14.5 and 9.5 fps, against 14.3 and 9.4. The extra cost is all in the GPU call, so it is not CPU contention.
  - **What it is not:**
    - the cuDNN setup: removing torch's cuDNN changes nothing;
    - cuDNN's algorithm search: heuristic is not faster.

    The remaining cause is onnxruntime 1.30's handling of a change of input shape between calls on this machine. Its internals were not examined further.
  - **Why the T4 suffered less:** Colab installed the current `onnxruntime-gpu`, for CUDA 12 on Linux, which handles the alternation better. Its rows come from the same alternating script, so the T4 and lab-PC rows are comparable with each other but understate both machines. A T4 rerun with one mode per stream was not done.
  - **Other findings:**
    - About 60% of detection time is CPU work: box decoding and a pure-Python NMS over every candidate above the 0.02 score floor. The GPU stays in a low-power state (P2–P5, about 0.8–1.7 of 3.1 GHz) because it gets work in short bursts. Vectorising the post-processing, or raising the candidate floor before NMS, is the obvious speed-up. It is documented only, not applied (§11, decision 4).
    - `envs/video` takes torch from the system Python (`--system-site-packages`, a documented choice in `MODEL_INVENTORY.md` §4), installed in the user site-packages (`%APPDATA%/Python/Python313/site-packages/torch`). This matters for reproducibility (§11).
  - **One mode per stream, end to end** (`fps_labpc_sensitivity.csv`, diagnostic rows: the diagnostic's detection times plus the measured decode, embedding and tracking medians): 50.7 / 20.0 / 15.8 fps on the first 300 frames, and **36.7 / 17.4 / 14.1 fps** at the demo's face density (0.36 faces per frame), for `full640` / `full1280` / `tiled`.
  - **For the demo:** the lab PC runs the `tiled` pipeline at about 14 fps, above the 10 fps floor. The pre-registered 9.4 fps stays in the tables as measured, with this explanation.

## 8. Part E: retrieval
- **Rank-1 against the MEVID identity:**
  - 10²: 0.435 for both indexes. Only 100 of the 170 persons are in the gallery, so probes of the other persons count as misses.
  - 10³: 0.429 (Flat) vs 0.422 (HNSW).
  - 10⁴: 0.361 vs 0.297.
- **HNSW top-1 agreement with Flat:** 100%, 99.1% and 91.6%.
- **Median query time:** 0.016 / 0.034 / 0.540 ms (Flat) vs 0.016 / 0.040 / 0.208 ms (HNSW).
- **Index build time at 10⁴:** 3.2 s (HNSW) vs 0.01 s (Flat).
- **Recommendation:** use exact Flat search up to about 10⁴ identities; the query time is negligible next to detection.

## 9. Part F: MEVA demo
- **Detector mode:** the calibration gives `tiled` for all 8 cameras (5th percentile of face height below 32 px).
- **Per clip** (`demo_summary/`):

  | Camera | Face tracks | Tracks with ≥ 5 usable faces | Coverage | Identified / unknown / low quality | Offline fps |
  |---|---|---|---|---|---|
  | G329 | 1 | 0 | n/a | 0 / 1 / 0 | 18.8 |
  | G330 | 58 | 39 | 61.5% | 2 / 23 / 33 | 11.5 |
  | G340 | 7 | 3 | 100% | 2 / 2 / 3 | 15.0 |
  | G505 | 5 | 3 | 66.7% | 2 / 2 / 1 | 12.4 |
  | G507 | 51 | 47 | 85.1% | 32 / 11 / 8 | 7.0 |
  | G508 | 12 | 11 | 100% | 2 / 10 / 0 | 11.0 |
  | G509 | 28 | 26 | 100% | 19 / 9 / 0 | 7.5 |
  | G639 | 9 | 7 | 71.4% | 3 / 4 / 2 | 8.8 |

  - **G329:** its 5 minutes show one face track. The clip was drawn by the seeded rule before any run.
  - **Pooled:** 81.6% coverage, no clip below the 60% floor (D2a), 10.4 fps offline.
- **Many tracks are "unknown".** MEVA shows people who are not in the 170-person MEVID gallery, so this is the expected behaviour of an open-set system. It is not a measured error rate.
- **Qualitative check** (`outputs/video/phase9/demo_check/`): 30 seeded identified tracks, each next to the predicted person's check-in photo, judged by one team member (file `labels_abser.csv`). Result: 24 same, 0 different, 6 unsure.
  - The labeller reports that the video faces were too small to tell people apart conclusively. When no clear difference was visible, the track was marked "same"; only the clearest uncertain cases were marked "unsure".
  - So the check shows only that **no obvious mismatch** was seen. It does not show that the 24 identities are correct, and it gives no estimate of the demo's accuracy (MEVA has no identity labels).
  - It agrees with the MEVID audit: at these face sizes even people struggle to judge identity.
- **Videos:** the annotated videos stay on the lab PC (`outputs/video/phase9/demo/`, gitignored).

## 10. Limitations
- D3 and D4 were chosen on all of MEVID in Phase 8. Only the Phase 9 fixes and the rule fallback were decided without the confirmation persons.
- The confirmation split has fewer very small faces than development, so its coverage is higher than expected; the 23 px threshold was not changed.
- MEVID tracklets come from MEVID's own tracking, and the faces are body-chip crops.
- ChokePoint is not held out.
- The MEVA demo has no identity labels.
- The retrieval padding uses low-resolution TinyFace crops.
- The detector-score observation is exploratory.

## 11. Decisions for Phase 10
1. **Final pipeline:** WebFace4M, R2, quality bar 23 px, ByteTrack with the face term (λ 0.5), FPIR 0.1, exact (Flat) search. This is the configuration for the Phase 10 thesis and demo.
2. **Second quality gate (Abser):** the MagFace norm predicts errors among the tracks the bar keeps, on both splits; face height does not on confirmation. If adopted, its threshold must be pre-registered on new data, or on development only, before any further test.
3. **Bar level:** confirmation error is lowest at 28–32 px (14.6%) and rises for the largest faces. Moving the bar now would be a data-driven change after the one look, so 23 px stays. A different bar needs new data.
4. **Speed:** the pre-registered measurement (9.4 fps in `tiled`) understates the lab PC. Run as the pipeline runs (one detector mode per stream), it reaches about 14 fps in `tiled`, above the 10 fps floor (§7 diagnostic). No change of mode is needed for the demo. Possible speed-ups, **documented only: none is applied in Phase 9**, and the pipeline and all reported numbers are unchanged:
   - vectorise the SCRFD post-processing (box decoding and the pure-Python NMS; about 60% of detection time is CPU work);
   - raise the candidate score floor before NMS (now 0.02, the WIDER FACE protocol value). This would change the detections and needs a check against the Phase 5 recall table first;
   - detect on every 2nd frame: the S1 stress condition keeps IDF1 at 0.754 with the face term;
   - a newer onnxruntime build, which may remove the shape-change overhead seen in the §7 diagnostic.

   Applying any of them is a decision for Abser, with a before/after check (detections identical, or a re-measured recall) in Phase 10.
   
   A Phase 10 rerun of `phase9_fps.py` with one mode per run would turn the diagnostic into the reported number.
5. **Exploratory lead for future work:** the detector score separates errors strongly (B2). It was not tested here.
6. **Environment maintenance for the Phase 10 reproduce-from-scratch check:**
   - `envs/video` has two cuDNN versions (torch cu126 and onnxruntime's cu13 9.27). The popup is suppressed (`src/video/detect.py`), and the diagnostic shows no speed effect.
   - torch comes from the system Python's user site-packages (`--system-site-packages`, documented); for a frozen reproduction, install torch inside `envs/video`.
   - The onnxruntime shape-change overhead is a reason to check a newer onnxruntime build.
7. **Still deferred:** YouTube Faces usage terms, appendix T2, PaSC (access blocked).

## 12. Result tables
<!-- TABLES:BEGIN -->

#### Pre-registration numbers (from Phase 8 outputs)

```
{
 "at_px": {
  "20": {
   "coverage": 0.8422208281053952,
   "error_kept_ms1mv2_r1": 0.4439478584729981
  },
  "21": {
   "coverage": 0.7986198243412798,
   "error_kept_ms1mv2_r1": 0.4230164964650432
  },
  "22": {
   "coverage": 0.7694479297365119,
   "error_kept_ms1mv2_r1": 0.4113330615572768
  },
  "23": {
   "coverage": 0.7365119196988708,
   "error_kept_ms1mv2_r1": 0.39480408858603067
  },
  "24": {
   "coverage": 0.7089084065244667,
   "error_kept_ms1mv2_r1": 0.3902654867256637
  }
 },
 "median_mean_face_height_px": 33.444500000000005,
 "n_tracklets": 3188,
 "overall_error_ms1mv2_r1": 0.5053324968632371,
 "p25_mean_face_height_px": 22.658
}
```

#### B1 and B4: rules and fixes on the development split

| part | backbone | rule | n_tracklets | n_persons | single_rank1 | rank1 | minus_single | ci_lo | ci_hi | note | fix | default_rank1 | minus_default | bonf_lo | bonf_hi | adopted | metric |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | wf | R1 | 2297.0 | 99.0 | 0.4372 | 0.6522 | 0.215 | 0.1974 | 0.2333 |  |  |  |  |  |  |  |  |
| B1 | wf | R2 | 2297.0 | 99.0 | 0.4372 | 0.6569 | 0.2197 | 0.2027 | 0.2376 |  |  |  |  |  |  |  |  |
| B1 | wf | R4* | 2297.0 | 99.0 | 0.4372 | 0.6295 | 0.1923 | 0.1756 | 0.2083 |  |  |  |  |  |  |  |  |
| B1 | ms1 | R1 | 2297.0 | 99.0 | 0.2923 | 0.4458 | 0.1535 | 0.1347 | 0.173 |  |  |  |  |  |  |  |  |
| B1 | ms1 | R2 | 2297.0 | 99.0 | 0.2923 | 0.4567 | 0.1644 | 0.1446 | 0.1855 |  |  |  |  |  |  |  |  |
| B1 | ms1 | R4* | 2297.0 | 99.0 | 0.2923 | 0.4737 | 0.1814 | 0.1597 | 0.2036 |  |  |  |  |  |  |  |  |
| B1 D3 fallback test | wf | R4* minus R2 |  |  |  |  | -0.0274 | -0.0405 | -0.0155 | fallback applies: True; default rule = R2 |  |  |  |  |  |  |  |
| B4 | wf | R2 |  |  |  | 0.6448 |  | -0.0223 | -0.0025 |  | F1_frame_filter | 0.6569 | -0.0122 | -0.024 | -0.0004 | False |  |
| B4 | wf | R2 |  |  |  | 0.6639 |  | -0.0041 | 0.0191 |  | F2_resmatched_gallery | 0.6569 | 0.007 | -0.007 | 0.0207 | False |  |
| B4 | wf | R2 |  |  |  | 0.6526 |  | -0.0124 | 0.0031 |  | F3_flip | 0.6569 | -0.0044 | -0.0156 | 0.0061 | False |  |
| B4 | wf | R2 |  |  |  | 0.596 |  | -0.0755 | -0.0462 |  | F4_fusion | 0.6569 | -0.061 | -0.0804 | -0.0425 | False (subject to the 10 fps condition, Part D) |  |
| B4 | wf | R2 |  |  |  | 0.3725 |  | -0.1428 | -0.087 |  | F5_cohort_norm | 0.4945 | -0.1219 |  |  | False | TPIR1@FPIR0.1 (5 folds of development persons) |

#### B2: error decomposition on the development split

| factor | level | n | error |
|---|---|---|---|
| mean face height (px) | 16-20 | 420 | 0.6 |
| mean face height (px) | 20-24 | 349 | 0.4642 |
| mean face height (px) | 24-32 | 363 | 0.3636 |
| mean face height (px) | 32-48 | 549 | 0.2514 |
| mean face height (px) | 48-up | 616 | 0.1688 |
| yaw proxy | (0.0197, 0.229] | 575 | 0.3652 |
| yaw proxy | (0.229, 0.54] | 574 | 0.2892 |
| yaw proxy | (0.54, 1.595] | 574 | 0.324 |
| yaw proxy | (1.595, 1602.05] | 574 | 0.3937 |
| Laplacian variance | (2.466, 16.967] | 575 | 0.4904 |
| Laplacian variance | (16.967, 30.545] | 574 | 0.399 |
| Laplacian variance | (30.545, 62.598] | 574 | 0.2822 |
| Laplacian variance | (62.598, 831.882] | 574 | 0.2004 |
| detector score | (0.507, 0.63] | 575 | 0.6452 |
| detector score | (0.63, 0.685] | 574 | 0.378 |
| detector score | (0.685, 0.738] | 574 | 0.2056 |
| detector score | (0.738, 0.875] | 574 | 0.1429 |
| usable faces | (4.999, 12.0] | 578 | 0.5571 |
| usable faces | (12.0, 24.0] | 585 | 0.3573 |
| usable faces | (24.0, 38.0] | 571 | 0.2487 |
| usable faces | (38.0, 50.0] | 563 | 0.2043 |
| best gallery face height (px) | (193.373, 247.716] | 585 | 0.3043 |
| best gallery face height (px) | (247.716, 279.559] | 569 | 0.3093 |
| best gallery face height (px) | (279.559, 358.122] | 594 | 0.3468 |
| best gallery face height (px) | (358.122, 809.866] | 549 | 0.4153 |
| camera | 299 | 136 | 0.4412 |
| camera | 300 | 28 | 0.3214 |
| camera | 326 | 131 | 0.1145 |
| camera | 329 | 92 | 0.2826 |
| camera | 330 | 126 | 0.3889 |
| camera | 331 | 202 | 0.2624 |
| camera | 339 | 80 | 0.8375 |
| camera | 340 | 80 | 0.4625 |
| camera | 341 | 4 | 0.5 |
| camera | 419 | 198 | 0.1667 |
| camera | 420 | 355 | 0.2958 |
| camera | 421 | 334 | 0.3323 |
| camera | 423 | 18 | 0.1667 |
| camera | 424 | 79 | 0.7089 |
| camera | 505 | 59 | 0.1017 |
| camera | 506 | 196 | 0.5561 |
| camera | 508 | 170 | 0.2765 |
| camera | 509 | 4 | 0.0 |
| camera | 638 | 5 | 0.0 |

#### B2: summary (ranks, concentration, confusions, adoption)

```
{
 "adopted": {
  "F1_frame_filter": false,
  "F2_resmatched_gallery": false,
  "F3_flip": false,
  "F4_fusion": false,
  "F5_cohort_norm": false
 },
 "default_rule": "R2",
 "error": 0.34305616020896823,
 "fallback": true,
 "n_errors": 788,
 "n_tracklets": 2297,
 "share_errors_from_worst_10pct_persons": 0.2982233502538071,
 "share_errors_true_rank_2_to_5": 0.37944162436548223,
 "share_errors_true_rank_above_20": 0.3730964467005076,
 "top_confusions": [
  {
   "n": 22,
   "predicted": 69,
   "true": 15
  },
  {
   "n": 15,
   "predicted": 71,
   "true": 9
  },
  {
   "n": 15,
   "predicted": 201,
   "true": 49
  },
  {
   "n": 10,
   "predicted": 72,
   "true": 42
  },
  {
   "n": 9,
   "predicted": 230,
   "true": 82
  },
  {
   "n": 8,
   "predicted": 230,
   "true": 92
  },
  {
   "n": 8,
   "predicted": 99,
   "true": 2
  },
  {
   "n": 7,
   "predicted": 230,
   "true": 54
  },
  {
   "n": 7,
   "predicted": 230,
   "true": 57
  },
  {
   "n": 6,
   "predicted": 230,
   "true": 83
  }
 ]
}
```

#### B3: audit agreement (Cohen's kappa)

| tag | kappa | share_labeler1 | share_labeler2 |
|---|---|---|---|
| not_face_or_back | 0.6415 | 0.0938 | 0.0563 |
| profile | 0.602 | 0.475 | 0.55 |
| blur | 0.4329 | 0.4188 | 0.475 |
| occlusion | 0.8698 | 0.0813 | 0.075 |
| low_light_or_ir | 0.1677 | 0.0688 | 0.225 |
| tiny | 1.0 | 0.0 | 0.0 |
| wrong_person_in_tracklet | 0.4741 | 0.4938 | 0.4313 |
| gallery_mismatch | 0.0675 | 0.0312 | 0.2812 |
| look_alike | 0.7621 | 0.175 | 0.2562 |
| nothing_visible | 0.6571 | 0.025 | 0.0312 |

#### B3: audit taxonomy (both labelers agree)

| tag | wrong_n | wrong_share_both | correct_n | correct_share_both |
|---|---|---|---|---|
| not_face_or_back | 120 | 0.0667 | 40 | 0.0 |
| profile | 120 | 0.425 | 40 | 0.375 |
| blur | 120 | 0.3417 | 40 | 0.2 |
| occlusion | 120 | 0.0833 | 40 | 0.025 |
| low_light_or_ir | 120 | 0.05 | 40 | 0.0 |
| tiny | 120 | 0.0 | 40 | 0.0 |
| wrong_person_in_tracklet | 120 | 0.3333 | 40 | 0.325 |
| gallery_mismatch | 120 | 0.0167 | 40 | 0.025 |
| look_alike | 120 | 0.0 | 40 | 0.7 |
| nothing_visible | 120 | 0.025 | 40 | 0.0 |

#### B5: residual quality test, development

| dataset | signal | n_tracklets | n_persons | overall_error | auc | auc_random | auc_minus_random | ci_lo | ci_hi | bonf_lo | bonf_hi | exploratory | helps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MEVID development, kept by the 23 px bar | mean_magface_norm | 1598 | 98 | 0.2441 | 0.0958 | 0.122 | -0.0262 | -0.0334 | -0.0192 | -0.0358 | -0.0172 | False | True |
| MEVID development, kept by the 23 px bar | neg_yaw_proxy | 1598 | 98 | 0.2441 | 0.1094 | 0.122 | -0.0127 | -0.0191 | -0.0052 | -0.0213 | -0.0037 | False | True |
| MEVID development, kept by the 23 px bar | mean_laplacian_variance | 1598 | 98 | 0.2441 | 0.1119 | 0.122 | -0.0102 | -0.0173 | -0.0032 | -0.0192 | -0.0014 | False | True |
| MEVID development, kept by the 23 px bar | mean_face_height | 1598 | 98 | 0.2441 | 0.1072 | 0.122 | -0.0148 | -0.0215 | -0.0084 | -0.0229 | -0.0074 | False | True |

#### Combination on development and the frozen configuration (section 0b)

| config | rank1 |
|---|---|
| default | 0.6569 |

```
{
 "adopted_fixes": [],
 "bar_px": 23.0,
 "cohort_norm": false,
 "config": {
  "backbone": "wf",
  "filt": false,
  "flip": false,
  "fusion": false,
  "gallery": "native",
  "rule": "R2"
 },
 "demo_threshold": 0.268985657683095,
 "f4_fps_condition": null,
 "fpir": 0.1,
 "gallery_bar_px": 48
}
```

#### H1 and H2 on the confirmation split

| hypothesis | n_tracklets | n_persons | final | baseline | difference | ci_lo | ci_hi | supported |
|---|---|---|---|---|---|---|---|---|
| H1 closed-set Rank-1, final minus Phase 8 baseline (MS1MV2 R1) | 891 | 52 | 0.734 | 0.6206 | 0.1134 | 0.0838 | 0.1511 | True |
| H2 open-set TPIR1 at FPIR 0.1, final minus baseline (5 folds of confirmation persons, paired bootstrap) | 891 | 52 | 0.6326 | 0.5424 | 0.0902 | 0.0708 | 0.1342 | True |

#### Coverage and error at 23 px, confirmation

```
{
 "bar_px": 23.0,
 "coverage": 0.8417508417508418,
 "coverage_ci": [
  0.7857904659305144,
  0.8873393294610874
 ],
 "error_all": 0.265993265993266,
 "error_kept": 0.18,
 "error_kept_ci": [
  0.10983021825853992,
  0.2813306917739644
 ],
 "n_tracklets": 891,
 "split": "conf"
}
```

#### Coverage and error at 23 px, development

```
{
 "bar_px": 23.0,
 "coverage": 0.695690030474532,
 "coverage_ci": [
  0.6492335986376612,
  0.7460204875104302
 ],
 "error_all": 0.34305616020896823,
 "error_kept": 0.24405506883604505,
 "error_kept_ci": [
  0.20264245198813738,
  0.29296792669605914
 ],
 "n_tracklets": 2297,
 "split": "dev"
}
```

#### Error against coverage, confirmation

By pixel threshold:

| threshold_px | coverage | error_kept |
|---|---|---|
| 16.0 | 1.0 | 0.266 |
| 17.0 | 0.9921 | 0.2613 |
| 18.0 | 0.9697 | 0.2512 |
| 19.0 | 0.945 | 0.2411 |
| 20.0 | 0.9068 | 0.2215 |
| 21.0 | 0.8799 | 0.2079 |
| 22.0 | 0.8563 | 0.194 |
| 23.0 | 0.8418 | 0.18 |
| 24.0 | 0.8216 | 0.168 |
| 25.0 | 0.7924 | 0.1544 |
| 26.0 | 0.7722 | 0.1483 |
| 27.0 | 0.7475 | 0.1441 |
| 28.0 | 0.7205 | 0.1464 |
| 29.0 | 0.6947 | 0.147 |
| 30.0 | 0.661 | 0.1477 |
| 31.0 | 0.642 | 0.1468 |
| 32.0 | 0.6117 | 0.1468 |
| 33.0 | 0.5679 | 0.1561 |
| 34.0 | 0.5309 | 0.1628 |
| 35.0 | 0.4871 | 0.1705 |
| 36.0 | 0.4635 | 0.1719 |
| 37.0 | 0.4355 | 0.1804 |
| 38.0 | 0.413 | 0.1875 |
| 39.0 | 0.3794 | 0.1864 |
| 40.0 | 0.3659 | 0.1871 |
| 41.0 | 0.3502 | 0.1859 |
| 42.0 | 0.3367 | 0.19 |
| 43.0 | 0.3221 | 0.1916 |
| 44.0 | 0.3075 | 0.1934 |
| 45.0 | 0.3019 | 0.197 |
| 46.0 | 0.2884 | 0.1984 |
| 47.0 | 0.2705 | 0.2033 |
| 48.0 | 0.2548 | 0.2114 |

By rejected fraction (lowest mean face height first):

| rejected_fraction | coverage | error_kept |
|---|---|---|
| 0.0 | 1.0 | 0.266 |
| 0.05 | 0.95 | 0.242 |
| 0.1 | 0.9 | 0.217 |
| 0.15 | 0.85 | 0.1887 |
| 0.2 | 0.8 | 0.1585 |
| 0.25 | 0.75 | 0.1465 |
| 0.3 | 0.7 | 0.1474 |
| 0.35 | 0.65 | 0.1466 |
| 0.4 | 0.6 | 0.1477 |
| 0.45 | 0.55 | 0.1609 |
| 0.5 | 0.5 | 0.1682 |

#### Error against coverage, development

By pixel threshold:

| threshold_px | coverage | error_kept |
|---|---|---|
| 16.0 | 1.0 | 0.3431 |
| 17.0 | 0.9708 | 0.3363 |
| 18.0 | 0.9134 | 0.3136 |
| 19.0 | 0.8611 | 0.2983 |
| 20.0 | 0.8172 | 0.2856 |
| 21.0 | 0.7671 | 0.265 |
| 22.0 | 0.7357 | 0.2562 |
| 23.0 | 0.6957 | 0.2441 |
| 24.0 | 0.6652 | 0.2448 |
| 25.0 | 0.6382 | 0.2422 |
| 26.0 | 0.6143 | 0.2325 |
| 27.0 | 0.5877 | 0.2267 |
| 28.0 | 0.5703 | 0.2237 |
| 29.0 | 0.5533 | 0.2195 |
| 30.0 | 0.539 | 0.2165 |
| 31.0 | 0.5207 | 0.2107 |
| 32.0 | 0.5072 | 0.2077 |
| 33.0 | 0.488 | 0.2061 |
| 34.0 | 0.4728 | 0.2007 |
| 35.0 | 0.4576 | 0.2027 |
| 36.0 | 0.4406 | 0.2006 |
| 37.0 | 0.4275 | 0.2016 |
| 38.0 | 0.4084 | 0.1962 |
| 39.0 | 0.3936 | 0.187 |
| 40.0 | 0.3796 | 0.1835 |
| 41.0 | 0.364 | 0.1794 |
| 42.0 | 0.3465 | 0.1784 |
| 43.0 | 0.3287 | 0.1735 |
| 44.0 | 0.3178 | 0.1726 |
| 45.0 | 0.3095 | 0.173 |
| 46.0 | 0.2965 | 0.1703 |
| 47.0 | 0.2852 | 0.1725 |
| 48.0 | 0.2682 | 0.1688 |

By rejected fraction (lowest mean face height first):

| rejected_fraction | coverage | error_kept |
|---|---|---|
| 0.0 | 1.0 | 0.3431 |
| 0.05 | 0.95 | 0.328 |
| 0.1 | 0.9 | 0.3095 |
| 0.15 | 0.85 | 0.296 |
| 0.2 | 0.8 | 0.2791 |
| 0.25 | 0.75 | 0.26 |
| 0.3 | 0.7 | 0.2456 |
| 0.35 | 0.65 | 0.2436 |
| 0.4 | 0.6 | 0.2306 |
| 0.45 | 0.55 | 0.2199 |
| 0.5 | 0.5 | 0.208 |

#### B5: residual quality test, confirmation

| dataset | signal | n_tracklets | n_persons | overall_error | auc | auc_random | auc_minus_random | ci_lo | ci_hi | bonf_lo | bonf_hi | exploratory | helps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MEVID confirmation, kept by the 23 px bar | mean_magface_norm | 750 | 50 | 0.18 | 0.0522 | 0.09 | -0.0378 | -0.0552 | -0.0213 | -0.0591 | -0.0191 | False | True |
| MEVID confirmation, kept by the 23 px bar | neg_yaw_proxy | 750 | 50 | 0.18 | 0.0618 | 0.09 | -0.0282 | -0.0484 | -0.0127 | -0.0548 | -0.0099 | False | True |
| MEVID confirmation, kept by the 23 px bar | mean_laplacian_variance | 750 | 50 | 0.18 | 0.0723 | 0.09 | -0.0177 | -0.0348 | -0.003 | -0.04 | -0.0006 | False | True |
| MEVID confirmation, kept by the 23 px bar | mean_face_height | 750 | 50 | 0.18 | 0.0787 | 0.09 | -0.0113 | -0.0258 | 0.0045 | -0.0286 | 0.0103 | False | False |

#### Part A/C: ChokePoint tracker with the WebFace4M face term (IDF1, HOTA, ID switches)

| cond | tracker | IDF1 | HOTA | AssA | DetA | IDSW | n_tracks |
|---|---|---|---|---|---|---|---|
| S0 | botsort | 0.6993 | 0.4777 | 0.5133 | 0.4481 | 0.0 | 1863 |
| S0 | bytetrack | 0.7059 | 0.4844 | 0.5196 | 0.4549 | 0.0 | 1778 |
| S1 | botsort | 0.7124 | 0.5013 | 0.5525 | 0.4604 | 0.0278 | 4714 |
| S1 | bytetrack | 0.7539 | 0.529 | 0.5667 | 0.498 | 0.0 | 1687 |
| S2 | botsort | 0.7162 | 0.513 | 0.5751 | 0.4642 | 0.1111 | 4474 |
| S2 | bytetrack | 0.7799 | 0.5501 | 0.5855 | 0.5213 | 0.0 | 1566 |
| S3 | botsort | 0.7108 | 0.525 | 0.6081 | 0.462 | 0.625 | 3642 |
| S3 | bytetrack | 0.8008 | 0.5709 | 0.6082 | 0.5415 | 0.0139 | 1404 |
| S4 | botsort | 0.6738 | 0.4497 | 0.4823 | 0.4225 | 0.3194 | 2094 |
| S4 | bytetrack | 0.6809 | 0.4558 | 0.4877 | 0.4291 | 0.0972 | 1793 |
| S5 | botsort | 0.6449 | 0.4178 | 0.4474 | 0.3931 | 0.8194 | 2357 |
| S5 | bytetrack | 0.6521 | 0.423 | 0.4518 | 0.399 | 0.1667 | 1815 |

#### Part C: ChokePoint open-set track identity, final against Phase 8 configuration

| cond | accuracy_final | accuracy_phase8 | scored_tracks_final | scored_tracks_phase8 | tracks_below_bar_final | tracks_below_bar_phase8 |
|---|---|---|---|---|---|---|
| S0 | 0.8637 | 0.8637 | 403 | 403 | 0 | 0 |
| S1 | 0.8981 | 0.8981 | 432 | 432 | 0 | 0 |
| S2 | 0.8981 | 0.8981 | 432 | 432 | 0 | 0 |
| S3 | 0.8981 | 0.8981 | 432 | 433 | 0 | 0 |
| S4 | 0.8635 | 0.8636 | 405 | 406 | 0 | 0 |
| S5 | 0.8843 | 0.8625 | 404 | 397 | 0 | 0 |

#### Part C: paired per-clip difference

```
{
 "ci95": [
  4.5928865373307604e-05,
  0.0106027303457859
 ],
 "mean_diff_final_minus_phase8": 0.003608747862220083,
 "n_clips": 24,
 "rule_final": "R2"
}
```

#### Part D: frame rate at 720p, lab PC (end to end)

| device | mode | backbones | median_ms_per_frame | fps |
|---|---|---|---|---|
| NVIDIA RTX 4000 Ada Generation | full640 | WebFace4M | 20.27 | 49.33 |
| NVIDIA RTX 4000 Ada Generation | full640 | WebFace4M + MS1MV2 (F4) | 20.74 | 48.21 |
| NVIDIA RTX 4000 Ada Generation | full1280 | WebFace4M | 70.09 | 14.27 |
| NVIDIA RTX 4000 Ada Generation | full1280 | WebFace4M + MS1MV2 (F4) | 70.41 | 14.2 |
| NVIDIA RTX 4000 Ada Generation | tiled | WebFace4M | 106.73 | 9.37 |
| NVIDIA RTX 4000 Ada Generation | tiled | WebFace4M + MS1MV2 (F4) | 106.73 | 9.37 |

#### Part D: per-stage medians, lab PC

| clip | frames | faces_per_frame | tracks | ms_decode_resize | ms_detect_full640 | ms_detect_full1280 | ms_detect_tiled | ms_embed_wf4m_face | ms_embed_ms1_face | ms_magface_face | ms_track | ms_aggregate_track | ms_search_track | device |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2018-05-14.17-05-00.17-10-00.admin.G329.r13.avi | 300 | 0.0 | 0 | 5.82 | 14.36 | 64.83 | 100.61 |  |  |  | 0.1 |  |  | NVIDIA RTX 4000 Ada Generation |
| 2018-05-18.12-15-00.12-20-00.school.G330.r13.avi | 300 | 2.29 | 13 | 6.24 | 22.52 | 70.7 | 120.38 | 9.51 | 18.64 | 9.02 | 0.79 | 0.05 | 0.02 | NVIDIA RTX 4000 Ada Generation |
| 2018-05-18.15-05-07.15-10-07.bus.G340.r13.avi | 300 | 0.0 | 0 | 3.83 | 14.0 | 65.49 | 102.44 |  |  |  | 0.11 |  |  | NVIDIA RTX 4000 Ada Generation |
| 2018-05-18.10-40-01.10-45-01.bus.G505.r13.avi | 300 | 0.14 | 1 | 4.06 | 14.34 | 64.61 | 103.1 | 15.53 | 32.3 | 16.05 | 0.11 | 0.09 | 0.05 | NVIDIA RTX 4000 Ada Generation |
| 2018-05-18.12-45-00.12-50-00.bus.G507.r13.avi | 300 | 5.39 | 10 | 4.09 | 17.17 | 64.18 | 102.3 | 4.93 | 10.07 | 4.7 | 0.77 | 0.06 | 0.02 | NVIDIA RTX 4000 Ada Generation |
| 2018-05-18.11-55-01.12-00-00.school.G508.r13.avi | 300 | 0.0 | 0 | 5.32 | 14.83 | 63.95 | 101.5 |  |  |  | 0.11 |  |  | NVIDIA RTX 4000 Ada Generation |
| 2018-05-18.14-10-00.14-15-00.school.G509.r13.avi | 300 | 0.05 | 0 | 4.04 | 14.32 | 63.19 | 99.53 | 12.96 | 28.07 | 13.56 | 0.12 |  |  | NVIDIA RTX 4000 Ada Generation |
| 2018-05-16.18-00-01.18-05-01.school.G639.r13.avi | 300 | 0.0 | 0 | 3.72 | 15.9 | 62.14 | 97.4 |  |  |  | 0.06 |  |  | NVIDIA RTX 4000 Ada Generation |

#### Part D: sensitivity, lab PC at the demo's face density (not pre-registered)

| mode | backbones | faces_per_frame_demo | median_ms_per_frame | fps |
|---|---|---|---|---|
| full640 | WebFace4M | 0.361 | 26.915 | 37.154 |
| full640 | WebFace4M + MS1MV2 (F4) | 0.361 | 35.347 | 28.291 |
| full1280 | WebFace4M | 0.361 | 76.717 | 13.035 |
| full1280 | WebFace4M + MS1MV2 (F4) | 0.361 | 85.148 | 11.744 |
| tiled | WebFace4M | 0.361 | 114.216 | 8.755 |
| tiled | WebFace4M + MS1MV2 (F4) | 0.361 | 122.648 | 8.153 |
| full640 | WebFace4M, one mode per stream (diagnostic), first 300 frames | 0.025 | 19.712 | 50.73 |
| full640 | WebFace4M, one mode per stream (diagnostic), demo face density | 0.361 | 27.281 | 36.656 |
| full1280 | WebFace4M, one mode per stream (diagnostic), first 300 frames | 0.025 | 50.002 | 19.999 |
| full1280 | WebFace4M, one mode per stream (diagnostic), demo face density | 0.361 | 57.571 | 17.37 |
| tiled | WebFace4M, one mode per stream (diagnostic), first 300 frames | 0.025 | 63.148 | 15.836 |
| tiled | WebFace4M, one mode per stream (diagnostic), demo face density | 0.361 | 70.717 | 14.141 |

#### Part D: frame rate at 720p, T4 (end to end)

| device | mode | backbones | median_ms_per_frame | fps |
|---|---|---|---|---|
| Tesla T4 | full640 | WebFace4M | 39.61 | 25.24 |
| Tesla T4 | full640 | WebFace4M + MS1MV2 (F4) | 41.48 | 24.11 |
| Tesla T4 | full1280 | WebFace4M | 80.53 | 12.42 |
| Tesla T4 | full1280 | WebFace4M + MS1MV2 (F4) | 82.75 | 12.08 |
| Tesla T4 | tiled | WebFace4M | 96.49 | 10.36 |
| Tesla T4 | tiled | WebFace4M + MS1MV2 (F4) | 98.89 | 10.11 |

#### Part D: per-stage medians, T4

| clip | frames | faces_per_frame | tracks | ms_decode_resize | ms_detect_full640 | ms_detect_full1280 | ms_detect_tiled | ms_embed_wf4m_face | ms_embed_ms1_face | ms_magface_face | ms_track | ms_aggregate_track | ms_search_track | device |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2018-05-14.17-05-00.17-10-00.admin.G329.r13.avi | 300 | 0.0 | 0 | 24.69 | 16.63 | 56.13 | 70.93 |  |  |  | 0.23 |  |  | Tesla T4 |
| 2018-05-18.12-15-00.12-20-00.school.G330.r13.avi | 300 | 2.29 | 13 | 17.57 | 33.46 | 77.42 | 126.32 | 8.7 | 16.59 | 8.34 | 1.76 | 0.14 | 0.06 | Tesla T4 |
| 2018-05-18.15-05-07.15-10-07.bus.G340.r13.avi | 300 | 0.0 | 0 | 15.05 | 17.23 | 61.87 | 77.23 |  |  |  | 0.27 |  |  | Tesla T4 |
| 2018-05-18.10-40-01.10-45-01.bus.G505.r13.avi | 300 | 0.14 | 1 | 18.34 | 16.08 | 56.54 | 73.68 | 18.76 | 34.26 | 15.72 | 0.29 | 0.3 | 0.19 | Tesla T4 |
| 2018-05-18.12-45-00.12-50-00.bus.G507.r13.avi | 300 | 5.39 | 10 | 18.75 | 24.37 | 62.35 | 82.3 | 6.62 | 14.68 | 7.78 | 1.75 | 0.31 | 0.08 | Tesla T4 |
| 2018-05-18.11-55-01.12-00-00.school.G508.r13.avi | 300 | 0.0 | 0 | 19.39 | 16.32 | 57.08 | 72.53 |  |  |  | 0.25 |  |  | Tesla T4 |
| 2018-05-18.14-10-00.14-15-00.school.G509.r13.avi | 300 | 0.05 | 0 | 19.34 | 18.27 | 61.32 | 81.32 | 19.92 | 34.59 | 15.54 | 0.3 |  |  | Tesla T4 |
| 2018-05-16.18-00-01.18-05-01.school.G639.r13.avi | 300 | 0.0 | 0 | 11.52 | 15.42 | 54.47 | 67.58 |  |  |  | 0.14 |  |  | Tesla T4 |

#### Part D: the F4 speed condition

```
{
 "at_least_10_fps_with_both_backbones": false,
 "calibration_modes": {
  "G329": "tiled",
  "G330": "tiled",
  "G340": "tiled",
  "G505": "tiled",
  "G507": "tiled",
  "G508": "tiled",
  "G509": "tiled",
  "G639": "tiled"
 },
 "fps_both_backbones_by_mode": {
  "full1280": 14.202201285957862,
  "full640": 48.212648641606314,
  "tiled": 9.369601501709644
 },
 "modes_used": [
  "tiled"
 ],
 "rule": "F4 adopted only if the lab-PC end-to-end rate at 720p with both backbones is >= 10 fps in the slowest detector mode the calibration assigns to the demo cameras (section 0.4)"
}
```

#### Part E: retrieval, FAISS Flat against HNSW

| gallery_size | index | n_probes | rank1 | build_s | median_query_ms | p95_query_ms | hnsw_top1_agrees_with_flat |
|---|---|---|---|---|---|---|---|
| 100 | flat | 3188 | 0.43476 | 0.00011 | 0.0049 | 0.0051 |  |
| 100 | hnsw | 3188 | 0.43476 | 0.02312 | 0.016 | 0.0168 | 1.0 |
| 1000 | flat | 3188 | 0.42942 | 0.00137 | 0.0338 | 0.0391 |  |
| 1000 | hnsw | 3188 | 0.42158 | 0.06012 | 0.0404 | 0.04707 | 0.9909 |
| 10000 | flat | 3188 | 0.36136 | 0.01533 | 0.5148 | 0.89261 |  |
| 10000 | hnsw | 3188 | 0.29737 | 1.81897 | 0.1088 | 0.16542 | 0.91593 |

#### Part F: detector mode per MEVA camera (calibration)

```
{
 "G329": "tiled",
 "G330": "tiled",
 "G340": "tiled",
 "G505": "tiled",
 "G507": "tiled",
 "G508": "tiled",
 "G509": "tiled",
 "G639": "tiled"
}
```

#### Part F: MEVA demo per clip

| clip | camera | mode | frames | face_tracks | tracks_5_usable | coverage_primary | coverage_broad | below_60pct_floor | identified | unknown | low_quality | fps_offline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2018-05-14.17-05-00.17-10-00.admin.G329.r13 | G329 | tiled | 9000 | 1 | 0 |  | 1.0 | False | 0 | 1 | 0 | 18.832 |
| 2018-05-16.18-00-01.18-05-01.school.G639.r13 | G639 | tiled | 9000 | 9 | 7 | 0.714 | 0.7777777777777778 | False | 3 | 4 | 2 | 8.761 |
| 2018-05-18.10-40-01.10-45-01.bus.G505.r13 | G505 | tiled | 9001 | 5 | 3 | 0.667 | 0.8 | False | 2 | 2 | 1 | 12.354 |
| 2018-05-18.11-55-01.12-00-00.school.G508.r13 | G508 | tiled | 8954 | 12 | 11 | 1.0 | 1.0 | False | 2 | 10 | 0 | 10.974 |
| 2018-05-18.12-15-00.12-20-00.school.G330.r13 | G330 | tiled | 9009 | 58 | 39 | 0.615 | 0.43103448275862066 | False | 2 | 23 | 33 | 11.48 |
| 2018-05-18.12-45-00.12-50-00.bus.G507.r13 | G507 | tiled | 9001 | 51 | 47 | 0.851 | 0.8431372549019608 | False | 32 | 11 | 8 | 7.008 |
| 2018-05-18.14-10-00.14-15-00.school.G509.r13 | G509 | tiled | 9000 | 28 | 26 | 1.0 | 1.0 | False | 19 | 9 | 0 | 7.452 |
| 2018-05-18.15-05-07.15-10-07.bus.G340.r13 | G340 | tiled | 9006 | 7 | 3 | 1.0 | 0.5714285714285714 | False | 2 | 2 | 3 | 14.966 |
| all 8 clips (pooled) |  |  | 71971 | 171 | 136 | 0.816 |  | False | 62 | 62 | 47 | 10.388 |

#### Part F: qualitative check of 30 identified demo tracks (one labeler)

| n | same | different | unsure | labeler |
|---|---|---|---|---|
| 30 | 24 | 0 | 6 | labels_abser.csv |

#### Acceptance checks

- `check1_webface4m_recognizer_vs_phase8_features`: {"crop_pixel_diff_max": 5, "crop_pixel_diff_mean": 0.13432158801020408, "envs_video_crops_cosine_median": 0.9996527433395386, "envs_video_crops_cosine_min": 0.9482802748680115, "n_faces": 100, "note": "network check on identical crops (section 0.7, amended before the section 0 commit); the OpenCV difference is why Phase 9 re-embeds WebFace4M in envs/video", "opencv_envs_caface": "5.1.0", "opencv_envs_video": "4.13.0"
- `check2_phase6_7_switches_reproduce`: {"default_embedder_identical_faces": 100, "lambda0_byte_identical": true, "lambda0_per_clip_sha256": "5097c822846692c8476c9dca7551d0e1428c4585fe900725178dc5ca48f2ad3a", "n_faces": 100, "passed": true, "phase7_per_clip_sha256": "5097c822846692c8476c9dca7551d0e1428c4585fe900725178dc5ca48f2ad3a"}
- `check3_pipeline_templates_equal_aggregate`: {"identical": 50, "n_tracklets": 50, "passed": true, "rule": "R2"}
- `check4_quality_bar_unit_test`: {"cases_passed": true, "n_random": 10000, "passed": true, "random_heights_withheld_iff_below_23px": true}
- `check5_faiss_flat_equals_exact_search`: {"note": "the Part E probes are checked again in scripts/phase9_retrieval.py", "passed": true, "synthetic_100": true, "synthetic_1000": true, "synthetic_10000": true}
- `check5_faiss_flat_equals_exact_search_real_probes`: {"passed": true, "per_gallery_size": {"100": true, "1000": true, "10000": true}}
- `check6_split_disjoint_and_0b_before_confirmation`: {"confirmation_results_first_commit": 1796110868, "disjoint": true, "frozen_config_first_commit": 1795676261, "n_conf_persons": 52, "n_conf_tracklets": 891, "n_dev_persons": 99, "n_dev_tracklets": 2297, "order_ok": true, "passed": true}
- `check7_reruns_identical`: {"confirmation_identical": true, "demo_labels_identical": true, "demo_tracks_identical": true, "dev_stage_identical": true, "passed": true, "retrieval_identical_except_timings": true}

<!-- TABLES:END -->

**STOP: Phase 9 ends here for the supervisor review.**
