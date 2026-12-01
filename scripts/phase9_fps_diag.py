"""Phase 9 Part D diagnostic (not pre-registered): why is SCRFD slower on the lab PC (RTX 4000 Ada) than on a Colab T4 in full1280 and tiled?

    envs/video/Scripts/python.exe scripts/phase9_fps_diag.py --setup pipeline   # as the pipeline runs: torch imported first (its CUDA 12 cuDNN), Windows error mode set
    envs/video/Scripts/python.exe scripts/phase9_fps_diag.py --setup ort_only   # onnxruntime alone (its own CUDA 13 cuDNN 9.27), no torch in the process
    envs/video/Scripts/python.exe scripts/phase9_fps_diag.py --setup ort_only --algo heuristic   # the same with cuDNN algorithm search 'HEURISTIC' instead of the default 'EXHAUSTIVE'

Frames: the first 300 frames of demo clips G507 (busy) and G330, resized to 1280 x 720 as in scripts/phase9_fps.py; 20 warm-up frames per mode first.
Per mode (full640, full1280, tiled): median ms per frame of the whole detect_mode call, of the onnxruntime sess.run calls inside it (GPU, synchronous), and the rest
(CPU: resize, normalise, box decoding, NMS at the 0.02 floor, tile merging). Also recorded: the cuDNN / CUDA DLLs loaded in the process, the providers of the session,
GPU clocks before and after, onnxruntime and (if loaded) torch versions. Output: outputs/video/phase9/fps_diag_<setup>[_<algo>].json.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ap = argparse.ArgumentParser()
ap.add_argument("--setup", choices=["pipeline", "ort_only"], required=True)
ap.add_argument("--algo", choices=["exhaustive", "heuristic"], default="exhaustive")
ap.add_argument("--interleave", action="store_true", help="run the three modes in turn on every frame, as scripts/phase9_fps.py does (input shape changes on every call)")
a = ap.parse_args()
if a.setup == "pipeline":
    import torch  # noqa: F401  the pipeline's order: torch (CUDA 12 cuDNN) before onnxruntime
else:  # keep torch (and its CUDA 12 cuDNN) out of the process: src/video/detect.py imports torch only for the load order and for RetinaFace, not for SCRFD
    import types
    sys.modules["torch"] = types.ModuleType("torch")
import ctypes  # noqa: E402
ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)  # no blocking loader popup in either setup

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime  # noqa: E402
import psutil  # noqa: E402
import yaml  # noqa: E402

N, WARM, W, H = 300, 20, 1280, 720
CLIPS = ["2018-05-18.12-45-00.12-50-00.bus.G507.r13.avi", "2018-05-18.12-15-00.12-20-00.school.G330.r13.avi"]


def gpu():
    q = "clocks.sm,clocks.mem,power.draw,utilization.gpu,pstate,temperature.gpu"
    return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()


def build():
    cfg = yaml.safe_load(open(ROOT / "configs/video.yaml"))
    from src.video import detect as D
    det = D.SCRFDDetector(ROOT / cfg["detectors"]["scrfd"], thresh=cfg["detect_thresh"], nms=cfg["scrfd"]["nms"], preprocess=cfg["scrfd"]["preprocess"])
    if a.algo == "heuristic":  # rebuild the session with a different cuDNN convolution algorithm search
        so = onnxruntime.SessionOptions()
        so.log_severity_level = 3
        det.det.sess = onnxruntime.InferenceSession(str(ROOT / cfg["detectors"]["scrfd"]), sess_options=so,
                                                    providers=[("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"])
    return D, det


def frames(p):
    cap, out = cv2.VideoCapture(str(p)), []
    while len(out) < N:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
    cap.release()
    return out


def main():
    gpu_before = gpu()
    D, det = build()
    sess = det.det.sess
    real_run = sess.run
    acc = []

    def timed_run(*args, **kw):
        t = time.perf_counter()
        r = real_run(*args, **kw)
        acc.append(time.perf_counter() - t)
        return r
    det.det.sess = type("S", (), {"run": staticmethod(timed_run), "get_providers": sess.get_providers})()
    fr = [f for c in CLIPS for f in frames(ROOT / "Dataset/MEVA" / c)]
    res = {}
    if a.interleave:
        modes = ("full640", "full1280", "tiled")
        for f in fr[:WARM]:
            for m in modes:
                D.detect_mode(det, f, m)
        T = {m: ([], []) for m in modes}
        for f in fr:
            for m in modes:
                acc.clear()
                t = time.perf_counter()
                D.detect_mode(det, f, m)
                T[m][0].append(1000 * (time.perf_counter() - t))
                T[m][1].append(1000 * sum(acc))
        for m in modes:
            tot, run = np.array(T[m][0]), np.array(T[m][1])
            res[m] = dict(frames=len(tot), ms_total=float(np.median(tot)), ms_sess_run=float(np.median(run)), ms_cpu_rest=float(np.median(tot - run)), fps_detect_only=float(1000 / np.median(tot)))
            print(m, {k: round(v, 2) for k, v in res[m].items()}, flush=True)
    for mode in (() if a.interleave else ("full640", "full1280", "tiled")):
        for f in fr[:WARM]:
            D.detect_mode(det, f, mode)
        tot, run, n_calls = [], [], []
        for f in fr:
            acc.clear()
            t = time.perf_counter()
            D.detect_mode(det, f, mode)
            tot.append(1000 * (time.perf_counter() - t))
            run.append(1000 * sum(acc))
            n_calls.append(len(acc))
        tot, run = np.array(tot), np.array(run)
        res[mode] = dict(frames=len(tot), ms_total=float(np.median(tot)), ms_sess_run=float(np.median(run)), ms_cpu_rest=float(np.median(tot - run)),
                         sess_run_calls_per_frame=float(np.mean(n_calls)), fps_detect_only=float(1000 / np.median(tot)))
        print(mode, {k: round(v, 2) for k, v in res[mode].items()}, flush=True)
    dlls = sorted({Path(m.path).name for m in psutil.Process().memory_maps() if any(k in m.path.lower() for k in ("cudnn", "cudart", "cublas"))})
    dll_dirs = sorted({str(Path(m.path).parent) for m in psutil.Process().memory_maps() if "cudnn" in m.path.lower()})
    out = dict(setup=a.setup, algo=a.algo, onnxruntime=onnxruntime.__version__, torch=getattr(sys.modules.get("torch"), "__version__", None),
               providers=sess.get_providers(), gpu_before=gpu_before, gpu_after=gpu(), cpu_percent_during=psutil.cpu_percent(interval=1.0),
               loaded_cuda_dlls=dlls, cudnn_dirs=dll_dirs, results=res, note="not pre-registered; diagnostic for REPORT_phase9.md section 7")
    f = ROOT / "outputs/video/phase9" / f"fps_diag_{a.setup}{'' if a.algo == 'exhaustive' else '_' + a.algo}{'_interleaved' if a.interleave else ''}.json"
    f.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "results"}, indent=1))


main()
