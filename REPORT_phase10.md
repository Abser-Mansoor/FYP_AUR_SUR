# Phase 10: consolidated report of FYP I

**Identity-Preserving Adaptive Surveillance Restoration and Recognition Pipeline**

- **Team:** Abser Mansoor (leader), Raghib Rizwan Rabbani, Muhammad Umar.
- **Supervisor:** Dr. Kamran Ali.
- **Plan:** `research/Sprint_Notes/Phase10_plan.md`.
- **Use:** this report consolidates Phases 0–9 for the thesis. It runs no new experiment. Every number is quoted from the phase reports (`REPORT_phase0.md` to `REPORT_phase9.md`, `REPORT_extra_sr_asymmetry.md`), which take their numbers from script outputs in `outputs/`. The section numbers of those reports are given in brackets so each claim can be traced.
- **New in Phase 10:** the reproduce-from-scratch check (§8).

## 1. Problem and objectives
Surveillance cameras see faces that are small (often 16–48 px), blurred, dark and turned away. Face recognizers trained on large, aligned photos lose most of their accuracy on such faces. The project asked two questions:
1. **Restoration (Objective 1):** can super-resolution or other restoration recover identity from these faces before recognition, without inventing identities?
2. **Recognition in video (Objective 2):** can a video pipeline (detect, align, embed, track, aggregate the frames of a track, match against a gallery) recognise people reliably on real low-resolution surveillance footage, and say when it cannot?

The answer to (1) is **no** for every method tested (§5, §6). The answer to (2) is a working pipeline with measured accuracy, a quality bar that withholds unreliable identities, and an honest account of its remaining error (§7).

## 2. How the work was done
- **Inference only.** No model was trained or fine-tuned. All weights come from official sources and are checked by SHA-256 (`MODEL_INVENTORY.md`).
- **Pre-registration.** From Phase 4 on, each phase wrote its protocol, its hypotheses and its decision rules into §0 of its report and committed them before computing the numbers they govern. Phase 9 also froze its final configuration (§0b) before reading its confirmation split once.
- **Statistics.** 95% confidence intervals from paired cluster bootstraps (1,000 draws, seed 42) over identities, with Bonferroni correction where several comparisons share a family.
- **Every number from a script.** Tables are injected into the reports by scripts, never typed. Failures are logged as results.
- **Acceptance checks** in every phase: embedding identity across code paths, determinism, byte-identical reruns, regression against the previous phase.
- **One device per reported number.** Lab PC (RTX 4000 Ada), Raghib's laptop (Quadro RTX 3000) for Phase 4, Colab T4 for the Phase 5 detector study and the Phase 9 T4 timings.

## 3. Data and models
| Data | Use | Phases |
|---|---|---|
| TinyFace | closed-set identification of tiny faces (gallery + 153,428 distractors) | 1–4 |
| QMUL-SurvFace | open-set identification and verification of surveillance faces | 1–4 |
| LFW | high-resolution sanity check; synthetic degradation checks | 0, 3, 4 |
| WIDER FACE | detector study | 5 |
| ChokePoint | surveillance video with eye ground truth; tracker and pipeline tests | 5–9 |
| YouTube Faces | video verification (aggregation) | 6–7 |
| MEVID / MEVA | real low-resolution surveillance video of consented actors (CC BY 4.0, Davila et al., WACV 2023); held-out open set, final evaluation, demo | 8–9 |

| Model | Role |
|---|---|
| ArcFace, AdaFace (MS1MV2), MagFace, CurricularFace | recognizers, Phases 1–8; the MagFace raw norm is used as a quality value |
| AdaFace IR-101 **WebFace4M** | final backbone (Phase 9) |
| Bicubic, Real-ESRGAN, InvSR, TADSR, OSDFace | super-resolution arms (Phase 3) |
| CLAHE, gamma, unsharp, Zero-DCE++, NAFNet (+ gated variants) | non-generative restoration arms (Phase 4) |
| SCRFD det_10g, RetinaFace | face detectors (Phase 5; SCRFD chosen) |
| ByteTrack, BoT-SORT | trackers (vendored), with a face-aware association term (Phase 8) |
| CAFace | learned aggregator (Phase 7 arm) |

## 4. Chapter A: recognizer calibration and stratification (Phases 0–2)
- **The earlier evaluation code was correct** (Phase 0 §5). Re-scoring the old cached embeddings with a line-by-line port of the official MATLAB protocols gave identical Rank-k, TPIR and AUC values. The four recognizers score 99.8–99.9% on high-resolution LFW. The low accuracy is a property of the data, not a bug.
- **Zero-shot baseline, resize-only** (Phase 1 §1):
  - TinyFace Rank-1 is 24.5–27.5%;
  - SurvFace TPIR20 at FPIR 0.3 is 2.6–4.1%;
  - SurvFace verification AUC is 0.66–0.69.
- **Alignment matters most.** A diagnostic arm with 5-point alignment lifts TinyFace Rank-1 from about 25% to 67–70% for every model (Phase 1 §4). Missing alignment, not missing pixels, is the main cause of the weak resize-only baseline. On SurvFace, where only 41–51% of images could be aligned, the gain is small.
- **Stratification** (Phase 2 §1, §11): all 413,965 crops were binned by luminance and sharpness.
  - The **dark bin** is harder than size-matched random subsets for every recognizer.
  - The plain **low-sharpness bin** is valid on TinyFace (Rank-1 0.29–0.35 for sharp faces against 0.11–0.13 for low-sharpness ones), but on SurvFace it mostly tracks crop size.
  - A **size-controlled sharpness bin** and a strict 10% dark bin fixed that and became the subsets for the restoration tests.

## 5. Chapter B: super-resolution (Phase 3, negative result)
- **Setup** (Phase 3 §1): five arms (bicubic, Real-ESRGAN, InvSR, TADSR, OSDFace) on one identity-stratified evaluation subset of 22,898 crops, scored with all four recognizers against direct feed.
- **Only OSDFace improves TinyFace Rank-1** for all three non-leaky recognizers, and only when probe **and** gallery are restored identically.
  - Restoring only the probes, the realistic setting, is worse than direct feed for every arm: paired Rank-1 change −0.057 to −0.099, all CIs below zero (§9b).
  - OSDFace also changes embeddings more than any other arm, and its outputs often show a different person (§6).
- **LFW check:** against sharp gallery images at 10 px, no arm recovers identity beyond plain bicubic interpolation, and OSDFace falls below it (§9c).
- **The rest:**
  - InvSR makes recognition worse at both settings.
  - Real-ESRGAN gives no gain and hurts two recognizers.
  - TADSR is marginal.
  - Bicubic equals direct feed.
  - Nothing clearly improves SurvFace open-set identification.
- **Conclusion:** generative super-resolution was closed as a negative result (supervisor brief, 2026-10-20). It does not recover identity from real tiny faces, and it risks inventing identities, which is unacceptable for a recognition system.
- **Extra study: why the SR penalty differs between SurvFace and TinyFace** (`REPORT_extra_sr_asymmetry.md` §1). The difference is largely a protocol artefact.
  - On a common scale, the absolute Rank-1 change caused by restoration is about the same on both datasets (TinyFace −0.052, SurvFace −0.057).
  - Restoration raises impostor similarity more than genuine similarity on both: it makes faces look more alike (H4; Spearman 0.77–1.00 across the 12 groups).
  - In 3 of 4 variants, MagFace's norm rises while genuine similarity falls (H7), so the quality value can be fooled by restoration.

## 6. Chapter C: non-generative restoration (Phase 4, closed) and the gate
- **Question** (Phase 4 §0, pre-registered stop rule): does any low-light or deblur method give a probes-only TinyFace Rank-1 gain with a 95% CI above zero for at least 2 of the 3 non-leaky recognizers?
- **Verdict: restoration is closed** (§1). None of 6 arms and 2 gated variants gives a gain whose CI is above zero for any non-leaky recognizer, with or without Bonferroni.
  - Mean probes-only gains run from −0.0003 (deblur gate) to −0.0436 (CLAHE).
  - CLAHE, Zero-DCE++ and NAFNet have CIs entirely below zero.
  - No arm helps in the dark or low-sharpness bins either.
- **Synthetic vs real:** NAFNet does recover identity on synthetic Gaussian blur in LFW (cross-AUC +0.073 to +0.092, 3 of 3), yet it lowers recognition on the real TinyFace and SurvFace probes, where the degradation is not Gaussian blur. Low-light methods do not help even on synthetic darkness.
- **Gate (Objective 1 closure):** the pipeline keeps an optional restoration stage, off by default. Phase 8 reported the gate as tested and closed by the Phase 4 stop rule, with no further run (Phase 8 §10).

## 7. Chapter D: the video recognition pipeline (Phases 5–9)

### 7.1 Detector (Phase 5)
- **Choice:** SCRFD det_10g with the official WIDER preprocessing, selected by a pre-registered rule: best small-face recall within a 100 ms T4 budget (§1).
  - `full1280` has pooled recall 0.763 on 16–32 px faces at 88.3 ms.
  - `tiled` is within the tie margin (0.761, 96.0 ms).
- **Small faces are the weak point of every detector.** For the chosen configuration on WIDER val, recall is 0.20 below 10 px, 0.55 at 10–16 px, 0.73 at 16–24 px and 0.82 at 24–32 px.
- **Validation:** after fixing our preprocessing, the WIDER AP sanity gate passes (hard AP 82.42 against 82.80 published).
- **Mode per camera:** upscaling hurts large faces (YouTube Faces crops: `full1280` 5.0% against `full640` 98.1%; Phase 6 §8), so the detector mode is chosen per camera from a calibration clip (Phase 7 decision). On the MEVA cameras every calibration gives `tiled` (Phase 9).

### 7.2 Pipeline and trackers (Phase 6)
- **The path:** frames → SCRFD → 5-point alignment → embedding (+ MagFace norm) → ByteTrack / BoT-SORT → TrackEval. It ran on 78 ChokePoint clips (181,599 frames); all acceptance checks pass (§1, §3).
- **Trackers:** HOTA about 0.49–0.50 and IDF1 about 0.70–0.71 for both, within each other's CIs.
- **False positives:** the 56,571 unmatched detections were audited by three labellers (Fleiss' kappa 0.86). 85% (CI 77–91%) are real faces that the eye annotation does not cover, and 13% are reflections or images of faces. MOTA understates the detector.
- **Single frames at native size are at ceiling** on ChokePoint (Rank-1 0.9987–0.9998), so the later tests used degraded probes and harder data.

### 7.3 Aggregating the frames of a track (Phase 7)
- **Combining frames helps where single frames fail.**
  - ChokePoint at 12 px: single frame 0.835 against the plain mean 0.933, +0.098 (CI +0.071 to +0.125); the same on predicted tracks.
  - YouTube Faces: +0.0090 (CI +0.0063 to +0.0117) from a 95.7% start.
- On this synthetic degradation the plain mean (R1) was the best rule, and CAFace's learned aggregator did not beat the mean of its own features.
- **Tracker stress test:** ByteTrack holds up better at reduced frame rates (IDF1 +0.048, CI +0.035 to +0.061).

### 7.4 Held-out open set on real faces: MEVID (Phase 8)
- **Data:** 3,188 eligible tracklets of 151 enrolled persons. Gallery: the actors' check-in photos (§1).
- **Both pre-registered hypotheses supported (AdaFace MS1MV2):**
  - closed-set Rank-1: single frame 0.347 against tracklet template 0.495, **+0.147 (CI +0.133 to +0.164)**;
  - open set, TPIR1 at FPIR 0.1: 0.329 against 0.374, **+0.045 (+0.002 to +0.092)**.
- **Real faces differ from synthetic ones:**
  - the MagFace-norm-weighted rules beat the plain mean: R4* +0.0235, R2 +0.0091 (Bonferroni CIs above zero);
  - the MagFace norm and the face height predict errors: rejecting the lowest-quality half lowers error from 50.5% to about 34.5%.
  
  Phase 7's synthetic results had shown neither. **Real low-resolution data must decide design choices.**
- **Face-aware tracker term:** an embedding term in the association cost (λ 0.5) keeps tracks together at low frame rates. At every 10th frame, IDF1 rises from 0.24 to 0.81 (ByteTrack). By the pre-registered rule ByteTrack stays the default.
- **Backbone:** the WebFace4M backbone is much stronger on real low-resolution faces (exploratory: Rank-1 0.675 against 0.495).

### 7.5 Final pipeline, error investigation and demo (Phase 9)
- **Final configuration** (frozen on the development split, §0b):
  - **AdaFace IR-101 WebFace4M**;
  - **R2**: the MagFace-norm-weighted mean. R4* lost to R2 on WebFace4M by the pre-registered fallback;
  - **quality bar 23 px**: a track whose mean face height is below it gets no identity ("low quality");
  - **ByteTrack with the face term**;
  - **open-set threshold at FPIR 0.1**;
  - **exact FAISS search**.
- **Confirmation on 52 held-out MEVID persons, read once** (§5):

  | Measure | Phase 8 baseline | Final pipeline | Difference (95% CI) |
  |---|---|---|---|
  | Closed-set Rank-1 | 0.621 | **0.734** | +0.113 (+0.084 to +0.151) |
  | Open-set TPIR1 at FPIR 0.1 | 0.542 | **0.633** | +0.090 (+0.071 to +0.134) |
  | Kept by the 23 px bar | | 84.2% of tracklets | |
  | Error of the kept tracklets | | **18.0%** (11.0–28.1) | |

- **Where the error comes from** (§4):
  - It rises steeply as faces shrink: 60% at 16–20 px, 17% at 48 px or more.
  - It also rises with low detector score, blur, few usable faces, and on two cameras.
  - **None of five inference-only fixes helped:** frame filtering, a resolution-matched gallery, flip averaging, backbone fusion, cohort normalisation. The gain comes from the backbone.
  - **Two-labeller audit of 120 errors:** compared with correct decisions, errors show more blur, occlusion and non-faces. They are not confusions between similar-looking people: the true and predicted persons look clearly different. The probe faces simply carry too little identity.
- **Quality:** among the tracks the bar keeps, the MagFace norm still predicts errors and face height no longer does. A MagFace second gate is proposed (not adopted).
- **Error vs coverage:** the curve is not monotone. Error is lowest at a 28–32 px bar (about 14.6%) and rises for the largest faces, so the operating point is a policy choice.
- **ChokePoint end to end:** the face term works with WebFace4M as with MS1MV2 (IDF1 at reduced frame rates 0.75–0.80 against 0.24–0.73 without it). Track identity is at ceiling.
- **Speed (720p, one detector mode per stream):** about 37 / 17 / 14 fps for `full640` / `full1280` / `tiled` on the lab PC.
  - The pre-registered measurement (49 / 14 / 9.4 fps) alternated modes on every frame. That costs onnxruntime extra GPU time on each shape change and understates the machine (§7 diagnostic).
  - A Colab T4 gave 25.2 / 12.4 / 10.4 fps with the same alternating script.
  - About 60% of detection time is CPU post-processing (box decoding and NMS).
- **Retrieval:** exact (Flat) search is fast enough up to about 10⁴ identities. HNSW at 10⁴ is 2.6 times faster per query but agrees with exact search on only 91.6% of top-1 results.
- **Demo on MEVA** (8 cameras, 72,000 frames): 171 face tracks; 62 identified, 62 unknown, 47 low quality. Coverage is 81.6%, and no clip is below the pre-registered 60% floor. MEVA has no identity labels; a person found no obvious mismatch in 30 identified tracks, but at these face sizes that check is weak.

### 7.6 What the final system does
```
video → SCRFD (mode per camera) → 5-point alignment → WebFace4M embedding + MagFace norm
      → ByteTrack with the face-aware cost → per track: usable faces (score ≥ 0.5, ≥ 16 px)
      → mean face height < 23 px ? "low quality"
      → R2 template → FAISS search over the gallery → cosine ≥ threshold (FPIR 0.1) ? identity : "unknown"
```
Restoration is not in the path (closed in Phases 3–4).

## 8. Reproduce-from-scratch check (Phase 10)
**Protocol** (`research/Sprint_Notes/Phase10_plan.md`; `scripts/phase10_repro_check.py` → `outputs/video/phase10_repro_check.json`):
1. A fresh `git clone` of `main` at 467e2d4, unmodified, in `D:\FYP_repro`.
2. Datasets, model weights and Python environments are linked in, since none is in git.
3. The ChokePoint ground truth is regenerated from the dataset archive by `scripts/video_chokepoint_gt.py`.
4. ChokePoint clip P1E_S1_C1 (2,292 frames, 1,902 detections, 1,719 embedded faces) is rerun end to end: detection, both trackers, the MS1MV2 embedding with MagFace norm, luminance and Laplacian (Phase 6), and the WebFace4M embedding (Phase 9).

**Result: passed.** The clean checkout reproduces every stored output of the clip byte for byte (`passed: true`).

| Comparison | Result |
|---|---|
| Regenerated ground truth (`chokepoint_eyes.csv`) against the stored file | byte-identical |
| Detections (boxes, scores, keypoints, frame indices) against the stored file of 2026-11-10 | identical (the stored file predates the `unreadable` field, which only the new one has) |
| Tracks of ByteTrack and BoT-SORT (`tracks.csv`) against the stored file | byte-identical |
| MS1MV2 embeddings, MagFace norms, luminance, Laplacian, WebFace4M embeddings against the stored files | identical, bit for bit |
| The same against the main repository rerun in the same environment | identical, bit for bit |

**Found and fixed on the way: drift in the shared environment.**
- **First comparison:** the embeddings did **not** match the stored ones (cosine median 0.9999, minimum 0.970), although detections and tracks did.
- **Cause:** `envs/video` had OpenCV 4.13.0 when every result was produced. `outputs/video/phase9_checks.json`, check 1, records `opencv_envs_video` 4.13.0 on 2026-11-26, and check 2 on 2026-12-01 still reproduced the stored embeddings. On 2026-12-01 at 12:55, `opencv-python` 5.1.0 was installed into `envs/video` with pip (not by Claude), most likely to get the labelling windows of the Phase 9 audit working: the system copy of OpenCV 4.13.0 is the headless build. OpenCV 5.1 warps the small aligned crops slightly differently, the effect Phase 9 found between `envs/caface` and `envs/video` (Phase 9 §0.7, check 1).
- **Fix (2026-12-03, at Umar's request):** `opencv-python==4.13.0.92` was installed into `envs/video`. It is the same version and build as the system copy that produced the results, with window support, so the labelling tools keep working.
- **After the fix:** the main repository reproduces the stored embeddings exactly, the clone's embedding stage was rerun, and every comparison above is identical.
- **Reported numbers are unaffected.** All Phase 1–9 results predate the 5.1 install; only the later Phase 9 speed diagnostic ran under it, and it measures time, not crops.

## 9. Limitations
- **No standard large surveillance benchmark** (IJB-S, BRIAR): access was not available. ChokePoint is small (29 identities in the identity tests), and its 12/16 px probes are synthetic.
- **MEVID:**
  - Its tracklets come from MEVID's own tracking and its faces are body-chip crops.
  - The final configuration's backbone and rule were chosen with all MEVID persons in view (Phase 8); only the Phase 9 fixes and the rule fallback were decided without the confirmation persons.
  - The check-in photos are probably from the recording days, so the gallery-to-probe time gap is short.
- **The MEVA demo has no identity labels;** its identity output is qualitative.
- **About one kept track in five is still misidentified** on the confirmation split. Faces below about 24 px remain largely unrecognisable.
- **Environment drift:** the shared `envs/video` was changed once after the results (OpenCV 5.1 installed on 2026-12-01). The reproduce check caught it, and OpenCV 4.13.0.92 was restored (§8). An unrecorded package change can break exact reproduction.
- **Speed:** the pre-registered speed figure understates the lab PC (§7.5). The environment has two cuDNN versions, and it takes torch from the system Python's user site-packages (`--system-site-packages`, documented in `MODEL_INVENTORY.md` §4).
- **Audit and demo check:**
  - Two audit tags were reconciled after labelling: "look alike" is reported on errors only, and "wrong person in tracklet" is dropped as ambiguous.
  - The demo check defaulted to "same" when no difference was visible.

## 10. Future work (FYP II)
1. **Quality:** a MagFace-norm second gate, with its threshold pre-registered on new data; the detector score as a further quality signal (exploratory lead in Phase 9).
2. **Speed (documented, not applied):**
   - vectorise the SCRFD post-processing;
   - raise the candidate floor before NMS, after a recall check;
   - detect on every 2nd frame (the face term keeps IDF1 at 0.754);
   - try a newer onnxruntime build;
   - rerun `phase9_fps.py` with one mode per stream.
3. **Data:** a consented campus recording with identity labels (appendix T2, blocked by consent and approval), and access to IJB-S, PaSC or YouTube Faces usage terms (blocked by network filtering).
4. **Description-based search with vision-language models** (planned in Phase 6): text-to-person retrieval when the face is unusable. VLM output would be descriptive only, never identity evidence, because of the hallucination risk that closed super-resolution.
5. **Environment:**
   - keep OpenCV at 4.13.0.92 in `envs/video` (restored 2026-12-03, §8);
   - isolate torch inside `envs/video` and align the cuDNN packages;
   - write the environment's exact package list to the repository, so a change like the 2026-12-01 OpenCV upgrade is visible.

## 11. Where to find things
| Topic | Report | Key outputs |
|---|---|---|
| Baseline, post-mortem | `REPORT_phase0.md`, `REPORT_phase1.md` | `outputs/results/` |
| Stratification | `REPORT_phase2.md` | `outputs/stratify/` |
| Super-resolution | `REPORT_phase3.md`, `REPORT_extra_sr_asymmetry.md` | `outputs/sr/` |
| Non-generative restoration | `REPORT_phase4.md` | `outputs/enhance/results/` |
| Detector | `REPORT_phase5.md` | `outputs/video/detstudy_v2/` |
| Pipeline, trackers | `REPORT_phase6.md` | `outputs/video/pipeline/`, `tracker_eval/`, `studyC/` |
| Aggregation | `REPORT_phase7.md` | `outputs/video/agg7/` |
| MEVID open set | `REPORT_phase8.md` | `outputs/video/mevid/results/` |
| Final pipeline, demo | `REPORT_phase9.md` | `outputs/video/mevid/phase9/`, `outputs/video/phase9/` |
| Reproduce check | this report, §8 | `outputs/video/phase10_repro_check.json` |

Plans for every phase are in `research/Sprint_Notes/`. Project state and rules are in `CONTEXT.md`, and models with their hashes and licences in `MODEL_INVENTORY.md`.

**FYP I ends here.**
