"""Writes phase9_fps_colab.ipynb (Phase 9 Part D on a Colab T4)."""
import json
import sys

cells = [
    ("markdown", "# Phase 9 Part D: frame rate at 720p on a T4\nRun all. The notebook stops by itself if something is wrong; copy the message to the team chat and do not try to fix it."),
    ("code", """import subprocess, sys, os, json, hashlib, shutil, zipfile
def sh(c, tail=None):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip().splitlines()
    print("\\n".join(out[-tail:] if tail else out))
    if r.returncode != 0:
        raise SystemExit(f"STOP: command failed: {c}")
gpu = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
print("GPU:", gpu)
if "T4" not in gpu:
    raise SystemExit("STOP: this runtime is not a T4. Runtime > Change runtime type > T4 GPU, then Run all again.")"""),
    ("code", """from google.colab import drive
drive.mount("/content/drive")
SH = "/content/drive/MyDrive/FYP_SR_SHARED"
J = SH + "/phase9_fps"
man = json.load(open(J + "/MANIFEST.json"))
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()
os.makedirs("/content/w", exist_ok=True)
for z in (J + "/code_phase9.zip", SH + "/phase5/detectors.zip", SH + "/bundle/recognizers.zip", J + "/webface4m.zip"):
    print("unzip", z); zipfile.ZipFile(z).extractall("/content/w")
os.chdir("/content/w")
for p, h in man["weights_sha256"].items():
    if sha(p) != h:
        raise SystemExit(f"STOP: {p} differs from the lab PC copy")
print("weights verified")"""),
    ("code", """sh("pip -q install onnxruntime-gpu faiss-cpu pyyaml", tail=3)
sys.path.insert(0, "/content/w")
import torch, yaml
from src.video.pipeline import build_detector
det = build_detector(yaml.safe_load(open("configs/video.yaml")))
prov = det.det.sess.get_providers()
print("detector session providers:", prov, "| torch", torch.__version__)
if prov[0] != "CUDAExecutionProvider":
    raise SystemExit("STOP: the detector does not run on the GPU (ONNX Runtime fell back to the CPU)")
del det"""),
    ("code", """os.makedirs("/content/meva", exist_ok=True)
want = {l.split()[1]: l.split()[0] for l in open("outputs/video/phase9/meva_sha256.txt").read().splitlines() if l.strip()}
want = {k.lstrip("*"): v for k, v in want.items()}
demo = [l.split()[2] for l in open("outputs/video/phase9/meva_clips.txt").read().splitlines() if l.startswith("demo")]
for f in demo:
    p = "/content/meva/" + f
    if not os.path.exists(p):
        sh(f"curl -s -f --retry 3 -o {p} https://mevadata-public-01.s3.amazonaws.com/drop-5-mevid/{f}")
    if sha(p) != want[f]:
        raise SystemExit(f"STOP: {f} checksum differs")
print("clips verified:", len(demo))"""),
    ("code", """sh("python scripts/phase9_fps.py --clips-dir /content/meva --device-tag t4", tail=40)
os.makedirs(J + "/results", exist_ok=True)
for f in ("fps_t4.csv", "fps_t4_per_clip.csv"):
    shutil.copy("outputs/video/phase9/" + f, J + "/results/" + f)
open(J + "/results/DONE", "w").write(gpu)
print("exit code 0")"""),
]
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(accelerator="GPU", kernelspec=dict(name="python3", display_name="Python 3"), colab=dict(gpuType="T4")),
          cells=[dict(cell_type=t, metadata={}, source=src, **({"outputs": [], "execution_count": None} if t == "code" else {})) for t, src in cells])
json.dump(nb, open(sys.argv[1], "w"), indent=1)
print("written", sys.argv[1])
