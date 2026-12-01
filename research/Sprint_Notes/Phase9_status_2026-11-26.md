# Phase 9 status on 2026-11-26 (to continue on Tuesday)

Written by Claude on the lab PC for whoever continues Phase 9: Umar, or Claude in a new session. Plan: `Phase9_plan.md`. Report so far: `REPORT_phase9.md`. It contains §0 and §0b (both committed and pushed), plus a body draft with `<<...>>` placeholders.

The PC is on until 15:30 on Wednesday 2026-11-26. BitTorrent (not ours) keeps disk D: saturated, which makes jobs that read many small files 3–5 times slower.

## Done
- **§0 committed:** afffa7c ("Phase 9 Pre Registration").
- **§0b committed:** ee9534f ("Phase 9 development and error exploration"), with the frozen configuration: WebFace4M, R2 (the D3 fallback), no fix adopted, 23 px bar, FPIR 0.1, demo threshold 0.26899.
- **Confirmation, run once:** `outputs/video/mevid/phase9/conf_*`. Both hypotheses are supported.
  - H1: +0.1134 (CI +0.0838 to +0.1511).
  - H2: +0.0902 (CI +0.0708 to +0.1342).
  - These files are **not committed yet**. They go into the final commit, which keeps check 6's order: §0b before the confirmation results.
- **Part E retrieval:** `outputs/video/phase9/retrieval.csv`.
- **Checks passing:** 1 (amended), 3, 4, 5 and 5 on the real probes.
- **Embeddings:**
  - MEVID WebFace4M (`emb/wf_*.npz`), the gallery (`gallery_wf.npz`) and TinyFace (`outputs/video/phase9/tinyface_wf.npz`) are complete.
  - ChokePoint WebFace4M: 29 of 78 clips (72 ground-truth clips plus 6 crowded clips, all kept in scope).
- **MEVA:** 16 clips in `Dataset/MEVA/`, SHA-256 in `outputs/video/phase9/meva_sha256.txt`.
- **Drive:** `FYP_SR_SHARED/phase9_fps/webface4m.zip` (WebFace4M weights for the T4 run). The notebook, code zip and manifest are not uploaded yet.

## Running when the PC shut down (resumable)
- `outputs/video/phase9/chain5.cmd`: the camera calibration (`video_demo.py --calibrate`), then the 8 demo clips (`video_demo.py --all`). Each clip caches detect and embed, so a rerun skips finished stages. A clip whose `demo_summary/<clip>.json` exists is complete.
- `outputs/video/phase9/chain6.cmd` (queued after chain5): items 2–5 below. Each step skips finished work. On Tuesday, rerun the steps that have no output yet, in this order.

## State at 15:06
- **Calibration:** done (`calibration_modes.json`): all 8 cameras get `tiled`.
- **Demo:** 7 of 8 clips done (`demo_summary/`). G639 was still running.
  - Its detection had finished (`demo/<clip>/detections.npz`); embedding and rendering had not.
  - On Tuesday, finish it alone (detect is cached):
    `envs\video\Scripts\python.exe scripts\video_demo.py --video Dataset/MEVA/2018-05-16.18-00-01.18-05-01.school.G639.r13.avi --mode tiled`
  - Then create `outputs/video/phase9/demo.done` and start `outputs/video/phase9/chain6.cmd`: ChokePoint embedding, check 2, the WebFace4M tracker run, Part C, lab-PC FPS.
- **ChokePoint WebFace4M:** still 29 of 78.

## To do, in order (one GPU job at a time)
1. Finish the demo: `envs\video\Scripts\python.exe scripts\video_demo.py --all`. Calibration is cached in `outputs/video/phase9/calibration/`.
2. Finish the ChokePoint embedding (all 78 clips):
   `envs\video\Scripts\python.exe scripts\run_video.py --stage embed --crowded --recognizers adaface_wf4m --no-quality --embed-name embed_webface4m`
3. `envs\video\Scripts\python.exe scripts\phase9_checks.py --check 2`
4. `envs\video\Scripts\python.exe scripts\video_tracker_stress.py --lam 0.5 --backbone webface4m`, then `scripts\phase9_chokepoint.py` (Part C, CPU).
5. Lab-PC FPS: `envs\video\Scripts\python.exe scripts\phase9_fps.py`. Run it with the disk as quiet as possible. If BitTorrent is still running, state in the report that the lab-PC frame rates were measured under background disk load.
6. T4 run:
   - Build `code_phase9.zip` (`src/`, `scripts/phase9_fps.py`, `configs/video.yaml`, `outputs/video/phase9/meva_*.txt`) and a `MANIFEST.json` with the SHA-256 of `models/detector/det_10g.onnx`, `models/weights/adaface_ir101_ms1mv2.ckpt`, `models/weights/magface_iresnet100_MS1MV2.pth` and `models/caface/adaface_ir101_webface4m.ckpt`.
   - Generate the notebook with `python scripts/phase9_make_t4_notebook.py <path>/phase9_fps_colab.ipynb`.
   - Put all of it into the new Drive folder `phase9_fps/`. Never overwrite an existing Drive file.
   - Umar runs it on a Colab T4 and copies the results to `outputs/video/phase9/fps_t4*.csv`.
7. Audit: Umar and one teammate label the 160 montages (`outputs/video/mevid/audit/montages/`, local only) into `labels_<name>.csv`. Then run `scripts\mevid_audit.py --agreement labels_a.csv labels_b.csv`, and commit `key.csv` by removing its line from `.gitignore`.
8. Qualitative demo check: one team member compares 30 seeded identified demo tracks with the check-in photos.
9. Check 6 (`--check 6`) after the confirmation files are committed, and check 7 (CPU reruns byte-identical; one demo clip rerun).
10. Fill the `<<...>>` placeholders in `REPORT_phase9.md`, run `scripts\phase9_report_tables.py`, update `CONTEXT.md` (§3, §4, §11; new dated Drive copy), and give Umar the final git commands. Claude does not commit.

## Fixed on 2026-11-26: cuDNN popup
"python.exe - Entry Point Not Found" boxes for `cudnn_engines_tensor_ir64_9.dll` blocked the calibration jobs until someone clicked OK.
- **Cause:** two cuDNN versions in `envs/video`: torch cu126 (loaded first) and onnxruntime-gpu's `nvidia-cudnn-cu13` 9.27. The new 1080p shapes make cuDNN load one more sub-library from the other version.
- **Fix:** `src/video/detect.py` sets the Windows error mode (`SetErrorMode`), so the load fails silently and cuDNN uses its other engines, as after clicking OK.
- **Check:** 15 of 15 ChokePoint frames are detected identically to the Phase 6 detections.
- **Not done:** realigning the cuDNN packages mid-phase, which could change results.

## Findings to carry into the report
- **R4* vs R2:** R4* loses to R2 on WebFace4M, but still wins on MS1MV2.
- **Fixes:** none of F1–F5 helped. F1, F4 and F5 hurt.
- **Error by face height:** from 60% at 16–20 px down to 17% at 48 px or more (development).
- **Confirmation at 23 px:** 84.2% of tracklets kept, 18.0% of them wrong.
- **Error-vs-coverage curve:** lowest at 28–32 px, higher again for the largest faces.
- **Residual quality:** among the kept tracklets, the MagFace norm still predicts errors on both splits, and face height does not on confirmation. A second gate is proposed for Abser.
- **Exploratory:** the detector score separates errors strongly.
- **Check 1:** OpenCV 5.1 (`envs/caface`) and 4.13 (`envs/video`) warp tiny faces differently. This is why WebFace4M was re-embedded in `envs/video`.
