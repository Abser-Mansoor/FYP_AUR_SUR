# Phase 9 Part D: frame rate on a Colab T4 (runbook)

Written by Claude on the lab PC for Umar, 2026-12-01. Protocol: `REPORT_phase9.md` §0.6 D. The lab-PC run is done (`outputs/video/phase9/fps_labpc*.csv`). This run gives the T4 row; the two devices are never pooled.

## Files on the Drive
These are in a new folder, `FYP_SR_SHARED/phase9_fps/`. Nothing else was touched.
- `phase9_fps_colab.ipynb`: the notebook.
- `code_phase9.zip`: `src/`, `scripts/phase9_fps.py`, `configs/video.yaml` and the MEVA clip list with its SHA-256 values.
- `webface4m.zip`: the WebFace4M weights.
- `MANIFEST.json`: the SHA-256 of the 4 weight files and of the code zip.

The detector comes from `phase5/detectors.zip`, and MS1MV2 and MagFace from `bundle/recognizers.zip`. Both are already on the Drive. The notebook downloads the 8 MEVA demo clips (about 0.9 GB) directly from the public MEVA bucket and checks their SHA-256.

## What you do
1. Open `phase9_fps/phase9_fps_colab.ipynb` from the Drive in Colab. The account must see `FYP_SR_SHARED` in My Drive.
2. Go to Runtime, then Change runtime type, choose **T4 GPU**, then Run all. It takes about 15–25 minutes.
3. When the last cell prints `exit code 0`, the results are in `phase9_fps/results/` (`fps_t4.csv`, `fps_t4_per_clip.csv`, `DONE`). Tell Claude on the lab PC, or copy the two CSV files to `outputs/video/phase9/`.
4. The notebook stops by itself if:
   - the GPU is not a T4;
   - a weight file differs from the lab PC's;
   - a clip's checksum differs;
   - the detector falls back to the CPU.
   
   If it stops, copy the message to the team chat. Do not try to fix it.

## What to expect
The lab PC gives these rates at 720p, single stream, batch 1:

| Mode | Lab PC |
|---|---|
| `full640` | about 49 fps |
| `full1280` | about 14 fps |
| `tiled` | about 9.4 fps |

All demo cameras use `tiled`. A T4 is slower, so `tiled` will probably be well under 10 fps there. That is a result, not a fault.
