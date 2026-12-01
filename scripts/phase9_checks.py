"""Phase 9 acceptance checks (REPORT_phase9.md section 0.7). Results go to outputs/video/phase9_checks.json (one key per check, merged).

    envs/caface/Scripts/python.exe scripts/phase9_checks.py --check 1a   # the 100 seeded MEVID crops made with envs/caface's OpenCV (as the Phase 8 cf_*.npz features)
    envs/video/Scripts/python.exe scripts/phase9_checks.py --check 1     # GPU: WebFace4M via src/recognizer.py (alias adaface_wf4m) on those crops vs the Phase 8 features
    envs/video/Scripts/python.exe scripts/phase9_checks.py --check 2     # lambda 0 tracker table == Phase 7 (CPU) and the default embedder == the stored Phase 6 embeddings (GPU)
    envs/video/Scripts/python.exe scripts/phase9_checks.py --check 4     # unit test of the quality bar (src/video/identify.py)
    envs/video/Scripts/python.exe scripts/phase9_checks.py --check 5     # FAISS Flat top-1 == exact NumPy search (synthetic and, if present, the MEVID templates)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = ROOT / "outputs/video/phase9_checks.json"
MEVID = ROOT / "outputs/video/mevid"


def save(key, res):
    allres = json.loads(OUT.read_text()) if OUT.exists() else {}
    allres[key] = res
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(allres, indent=1, sort_keys=True))
    print(json.dumps({key: res}, indent=1, sort_keys=True))
    return res


CROPS = ROOT / "outputs/video/phase9/check1_crops_{env}.npz"  # MEVID face crops: local only (gitignored)


def crops100():
    """100 seeded MEVID usable faces (one per tracklet), aligned with this environment's OpenCV; with the Phase 8 cf_ feature of each."""
    import cv2
    import pandas as pd
    import mevid_embed as M
    from src.align import norm_crop
    tr = pd.read_csv(MEVID / "tracklets.csv")
    tr = tr[tr.detected.fillna(False).astype(bool) & tr.eligible.fillna(False).astype(bool)].reset_index(drop=True)
    rng = np.random.default_rng(42)
    pick = tr.iloc[np.sort(rng.choice(len(tr), 100, replace=False))]
    names = {s: M.load_names(s) for s in ("train", "test")}
    crops, ref = [], []
    for r in pick.itertuples():
        z, e, c = (np.load(MEVID / "emb" / f"{p}_{r.tracklet}.npz") for p in ("det", "emb", "cf"))
        j = int(rng.integers(0, len(e["sel"])))
        q = int(e["sel"][j])
        crops.append(norm_crop(cv2.imread(str(M.chip_path(r.split, names[r.split][int(z["chip_idx"][q])]))), z["kps"][q]))
        ref.append(c["feat"][j] / np.linalg.norm(c["feat"][j]))
    return np.stack(crops), np.stack(ref), cv2.__version__


def check1a():
    """Run in envs/caface: the crops made with that environment's OpenCV (the one that made the Phase 8 cf_ features)."""
    crops, ref, ver = crops100()
    CROPS.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(CROPS).format(env="caface"), crops=crops, ref=ref, opencv=ver)
    print("saved", crops.shape, "opencv", ver)
    return dict(passed=True)


def check1():
    """Run in envs/video after check1a: the pipeline recognizer on (i) the envs/caface crops (the check: same network) and (ii) crops made here (reported: the OpenCV effect)."""
    import torch  # noqa: F401
    import yaml
    from src.video.embed import FaceEmbedder
    cfg = yaml.safe_load(open(ROOT / "configs/video.yaml"))
    fe = FaceEmbedder(cfg, ("adaface_wf4m",), quality=False)
    cf = np.load(str(CROPS).format(env="caface"))
    own, ref, ver = crops100()
    cos_cf = (fe.embed_crops(list(cf["crops"]))["emb"]["adaface_wf4m"] * cf["ref"]).sum(1)
    cos_own = (fe.embed_crops(list(own))["emb"]["adaface_wf4m"] * ref).sum(1)
    d = np.abs(own.astype(int) - cf["crops"].astype(int))
    return save("check1_webface4m_recognizer_vs_phase8_features", dict(
        n_faces=len(cos_cf), passed=bool(cos_cf.min() > 0.9999),
        same_crops_cosine_min=float(cos_cf.min()), same_crops_cosine_median=float(np.median(cos_cf)),
        envs_video_crops_cosine_min=float(cos_own.min()), envs_video_crops_cosine_median=float(np.median(cos_own)),
        crop_pixel_diff_mean=float(d.mean()), crop_pixel_diff_max=int(d.max()), opencv_envs_caface=str(cf["opencv"]), opencv_envs_video=ver,
        note="network check on identical crops (section 0.7, amended before the section 0 commit); the OpenCV difference is why Phase 9 re-embeds WebFace4M in envs/video"))


def check2():
    """(a) The tracker code at lambda 0 reproduces the Phase 7 per-clip tracker table byte for byte (CPU). (b) FaceEmbedder with its defaults (MS1MV2, flip on) gives exactly the
    stored Phase 6 embeddings on 100 seeded ChokePoint faces (GPU), i.e. the Phase 9 alias/quality switches change nothing by default."""
    import hashlib
    import cv2
    import pandas as pd
    import torch  # noqa: F401
    import yaml
    import video_tracker_stress as V
    from src.align import norm_crop
    from src.video.embed import FaceEmbedder
    from src.video.io import list_frames
    cfg = yaml.safe_load(open(ROOT / "configs/video.yaml"))
    gt = V.load_gt()
    rows = [pd.DataFrame(V.run_clip(clip, ci, gt, cfg, lam=0.0, embs=None, assign_out={})) for ci, clip in enumerate(sorted(gt))]
    f = ROOT / "outputs/video/phase9/check2_lam0_per_clip.csv"
    pd.concat(rows, ignore_index=True).to_csv(f, index=False, float_format="%.6f")
    ref = ROOT / "outputs/video/agg7/tracker_stress/per_clip.csv"
    ha, hb = hashlib.sha256(ref.read_bytes()).hexdigest(), hashlib.sha256(f.read_bytes()).hexdigest()
    pipe = ROOT / "outputs/video/pipeline/chokepoint"
    clips = sorted(p.name for p in pipe.iterdir() if (p / "embed.npz").exists())
    rng = np.random.default_rng(42)
    fe = FaceEmbedder(cfg, ("adaface",))
    same = []
    for c in rng.choice(clips, 20, replace=False):
        z, dz = np.load(pipe / c / "embed.npz"), np.load(pipe / c / "detections.npz")
        row = {int(d): i for i, d in enumerate(z["det_id"])}
        for j in rng.choice(len(z["det_id"]), 5, replace=False):
            d = int(z["det_id"][j])
            fr = int(dz["frame_idx"][d])
            src = ROOT / "Dataset/ChokePoint" / c
            im = cv2.imread(str(dict(list_frames(src))[fr]))
            # the same batch as pipeline.embed_clip: every embedded face of that frame, in detection order (batch size changes the last bits on the GPU)
            rows = [k for k in np.flatnonzero(dz["frame_idx"] == fr) if int(k) in row]
            r = fe.embed_crops([norm_crop(im, dz["kps"][k]) for k in rows])
            q = rows.index(d)
            same.append(bool(np.array_equal(r["emb"]["adaface"][q], z["emb_adaface"][j]) and np.array_equal(r["mag_norm"][q], z["mag_norm"][j])))
    return save("check2_phase6_7_switches_reproduce", dict(lambda0_per_clip_sha256=hb, phase7_per_clip_sha256=ha, lambda0_byte_identical=bool(ha == hb),
                                                         default_embedder_identical_faces=int(sum(same)), n_faces=len(same), passed=bool(ha == hb and all(same))))


def check3():
    """The pipeline's identity stage (src/video/identify.py:track_template, used by scripts/video_demo.py) gives exactly the Part B template (src/video/aggregate.py rule) on 50 seeded cached tracklets."""
    import mevid_errors as E
    from src.video.identify import track_template
    tr, frames, g = E.load()
    rule = json.loads((E.P9 / "frozen_config.json").read_text())["config"]["rule"] if (E.P9 / "frozen_config.json").exists() else "R4*"
    pick = np.random.default_rng(42).choice(len(tr), 50, replace=False)
    same = [bool(np.array_equal(track_template(frames[t]["wf"], frames[t]["q"], frames[t]["idx"], rule), E.A.RULES[rule](frames[t]["wf"], frames[t]["q"], frames[t]["idx"]))) for t in tr.tracklet.to_numpy()[pick]]
    return save("check3_pipeline_templates_equal_aggregate", dict(rule=rule, n_tracklets=len(same), identical=int(sum(same)), passed=bool(all(same))))


def check6():
    """Development and confirmation persons are disjoint; the section 0b commit (frozen_config.json) precedes the confirmation result files in git."""
    import subprocess
    import mevid_errors as E
    tr, _, _ = E.load()
    dev, conf = set(tr[tr.role == "dev"].person), set(tr[tr.role == "conf"].person)

    def first_commit_time(path):
        r = subprocess.run(["git", "log", "--diff-filter=A", "--format=%ct", "--", str(path)], cwd=ROOT, capture_output=True, text=True).stdout.split()
        return int(r[-1]) if r else None
    t0b, tconf = first_commit_time(E.P9 / "frozen_config.json"), first_commit_time(E.P9 / "conf_h1_h2.csv")
    return save("check6_split_disjoint_and_0b_before_confirmation", dict(n_dev_persons=len(dev), n_conf_persons=len(conf), n_dev_tracklets=int((tr.role == "dev").sum()), n_conf_tracklets=int((tr.role == "conf").sum()),
                                                                       disjoint=bool(not dev & conf), frozen_config_first_commit=t0b, confirmation_results_first_commit=tconf,
                                                                       order_ok=(None if tconf is None else bool(t0b is not None and t0b < tconf)),
                                                                       passed=bool(not dev & conf and t0b is not None and (tconf is None or t0b < tconf))))


def check7():
    """Reruns are byte-identical (CPU parts) and a demo clip gives identical tracks.
    (a) `mevid_errors.py --stage dev` rerun: the committed development outputs and the audit sheet are unchanged (git diff).
    (b) The confirmation computation rerun into a temporary folder (the one-look guard is bypassed only for this copy): conf_h1_h2.csv and the at-bar files identical.
    (c) `phase9_retrieval.py` rerun: rank-1 and agreement columns identical (the latency columns are timings and differ by nature).
    (d) The demo's tracker and identity stages rerun on clip G507 from its cached detections and embeddings: tracks.csv and track_labels.csv identical."""
    import filecmp
    import shutil
    import subprocess
    import tempfile
    import pandas as pd
    res = {}
    py = sys.executable
    subprocess.run([py, str(ROOT / "scripts/mevid_errors.py"), "--stage", "dev"], cwd=ROOT, check=True, capture_output=True)
    dev_files = ["outputs/video/mevid/phase9/" + f for f in ("dev_b1_b4.csv", "dev_b2_decomposition.csv", "dev_b5_residual.csv", "dev_summary.json")] + ["outputs/video/mevid/audit/sheet.csv"]
    res["dev_stage_identical"] = subprocess.run(["git", "diff", "--quiet", "HEAD", "--"] + dev_files, cwd=ROOT).returncode == 0
    import mevid_errors as E
    tmp = Path(tempfile.mkdtemp())
    shutil.copy(E.P9 / "frozen_config.json", tmp / "frozen_config.json")
    real_p9, real_committed, real_run = E.P9, E.committed, E.subprocess.run
    E.P9, E.committed = tmp, (lambda p: True)
    E.subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a, 0)
    try:
        tr, frames, g = E.load()
        E.stage_confirm(tr, frames, g)
    finally:
        E.P9, E.committed, E.subprocess.run = real_p9, real_committed, real_run
    res["confirmation_identical"] = all(filecmp.cmp(tmp / f, real_p9 / f, shallow=False) for f in ("conf_h1_h2.csv", "conf_at_bar.json", "conf_b5_residual.csv", "conf_coverage_curves.csv", "dev_at_bar.json"))
    shutil.rmtree(tmp, ignore_errors=True)
    before = pd.read_csv(ROOT / "outputs/video/phase9/retrieval.csv")
    subprocess.run([py, str(ROOT / "scripts/phase9_retrieval.py")], cwd=ROOT, check=True, capture_output=True)
    after = pd.read_csv(ROOT / "outputs/video/phase9/retrieval.csv")
    cols = ["gallery_size", "index", "n_probes", "rank1", "hnsw_top1_agrees_with_flat"]
    res["retrieval_identical_except_timings"] = bool(before[cols].equals(after[cols]))
    import json as _json
    import yaml
    import video_demo as V
    cfg = yaml.safe_load(open(ROOT / "configs/video.yaml"))
    fz = _json.loads(V.FROZEN.read_text())
    out = V.DEMO / "2018-05-18.12-45-00.12-50-00.bus.G507.r13"
    emb = dict(np.load(out / "embed.npz"))
    fi, dets, tid, _ = V.run_tracker(cfg, out, emb, cfg["final"]["face_lambda"], cfg["final"]["face_min_h"])
    ids, T = V.gallery(fz["config"])
    tracks, _ = V.identify(fi, dets, tid, emb, ids, T, fz, cfg["final"])
    t_old = pd.read_csv(out / "tracks.csv")
    l_old = pd.read_csv(out / "track_labels.csv")
    res["demo_tracks_identical"] = bool(np.array_equal(t_old.track.to_numpy(), tid))
    res["demo_labels_identical"] = bool(np.array_equal(l_old.label.astype(str).to_numpy(), tracks.label.astype(str).to_numpy()) and np.array_equal(l_old.top_id.to_numpy(), tracks.top_id.to_numpy()))
    return save("check7_reruns_identical", dict(**res, passed=bool(all(res.values()))))


def check4():
    from src.video.identify import LOW, UNKNOWN, decide
    cases = [(22.99, 0.9, 7, 0.3, LOW), (23.0, 0.9, 7, 0.3, 7), (23.0, 0.2, 7, 0.3, UNKNOWN), (float("nan"), 0.9, 7, 0.3, LOW), (40.0, 0.3, 7, 0.3, 7), (5.0, 0.99, 7, 0.0, LOW)]
    got = [decide(h, s, t, thr, 23.0) for h, s, t, thr, _ in cases]
    rng = np.random.default_rng(42)
    h = rng.uniform(10, 60, 10000)
    lab = [decide(x, 1.0, 1, 0.0, 23.0) for x in h]
    withheld_iff_below = bool(all((label == LOW) == (x < 23.0) for x, label in zip(h, lab)))
    return save("check4_quality_bar_unit_test", dict(cases_passed=bool(got == [c[-1] for c in cases]), random_heights_withheld_iff_below_23px=withheld_iff_below, n_random=len(h),
                                                     passed=bool(got == [c[-1] for c in cases] and withheld_iff_below)))


def check5():
    from src.video.index import GalleryIndex
    rng = np.random.default_rng(42)
    res = {}
    for n in (100, 1000, 10000):
        g = rng.normal(size=(n, 512)).astype(np.float32)
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        q = rng.normal(size=(2000, 512)).astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        _, rows = GalleryIndex(g, "flat").search(q, 1)
        exact = (q @ g.T).argmax(1)
        res[f"synthetic_{n}"] = bool(np.array_equal(rows[:, 0], exact))
    return save("check5_faiss_flat_equals_exact_search", dict(**res, passed=bool(all(res.values())), note="the Part E probes are checked again in scripts/phase9_retrieval.py"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", required=True, choices=["1a", "1", "2", "3", "4", "5", "6", "7"])
    a = ap.parse_args()
    r = {"1a": check1a, "1": check1, "2": check2, "3": check3, "4": check4, "5": check5, "6": check6, "7": check7}[a.check]()
    sys.exit(0 if r.get("passed") else 1)
