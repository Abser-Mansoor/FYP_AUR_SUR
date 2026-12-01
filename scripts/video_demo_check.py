"""Phase 9 Part F qualitative check (REPORT_phase9.md section 0.6 F): 30 seeded identified demo tracks against the MEVID check-in photos.

    envs/video/Scripts/python.exe scripts/video_demo_check.py --sheet       # sheet + one montage per track (montages LOCAL ONLY: MEVA/MEVID images, in the gitignored demo folder)
    envs/video/Scripts/python.exe scripts/video_demo_check.py --summary labels_<name>.csv

Montage: up to 5 evenly spaced faces of the track (frame crop around the box with 20% margin, 112 px high), then the best usable front check-in photo face of the
predicted person. The labeler writes same / different / unsure per track. This is a qualitative check: MEVA has no face-identity labels, so it is not a measured accuracy.
Outputs: outputs/video/phase9/demo_check/{sheet.csv, labels_TEMPLATE.csv, summary.csv} (tracked); montages in outputs/video/phase9/demo/_check_montages/ (gitignored).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
P9 = ROOT / "outputs/video/phase9"
OUT = P9 / "demo_check"
MONT = P9 / "demo" / "_check_montages"
N = 30


def sheet():
    from mevid_audit import face_crop
    import mevid_embed as ME
    rows = []
    for d in sorted((P9 / "demo").iterdir()):
        f = d / "track_labels.csv"
        if not f.exists() or d.name.endswith("_smoke") or d.name.startswith("_"):
            continue
        t = pd.read_csv(f)
        t = t[~t.label.isin(["low quality", "unknown"])]
        rows += [dict(clip=d.name, track=int(r.track), top_id=int(r.top_id), sim=float(r.sim), mean_h=float(r.mean_h)) for r in t.itertuples()]
    allt = pd.DataFrame(rows)
    pick = allt.iloc[np.sort(np.random.default_rng(42).choice(len(allt), min(N, len(allt)), replace=False))].reset_index(drop=True)
    pick.insert(0, "check_id", [f"D{i:02d}" for i in range(len(pick))])
    OUT.mkdir(parents=True, exist_ok=True)
    MONT.mkdir(parents=True, exist_ok=True)
    pick.to_csv(OUT / "sheet.csv", index=False, float_format="%.4f")
    pd.DataFrame(dict(check_id=pick.check_id, verdict="", comment="")).to_csv(OUT / "labels_TEMPLATE.csv", index=False)
    gf = pd.read_csv(ROOT / "outputs/video/mevid/gallery_faces.csv")
    best = gf[gf.usable48].sort_values("face_h", ascending=False).groupby("person").head(1).set_index("person")
    tiles = {r.check_id: [] for r in pick.itertuples()}
    for clip, grp in pick.groupby("clip"):  # one pass over each clip's video
        tk = pd.read_csv(P9 / "demo" / clip / "tracks.csv")
        want = {}
        for r in grp.itertuples():
            t = tk[(tk.track == r.track) & (tk.score >= 0.5)].reset_index(drop=True)
            for x in t.iloc[np.unique(np.round(np.linspace(0, len(t) - 1, min(5, len(t)))).astype(int))].itertuples():
                want.setdefault(int(x.frame), []).append((r.check_id, np.array([x.x1, x.y1, x.x2, x.y2])))
        cap, idx, last = cv2.VideoCapture(str(ROOT / "Dataset/MEVA" / f"{clip}.avi")), 0, max(want)
        while idx <= last:
            ok, fr = cap.read()
            if not ok:
                break
            for cid, box in want.get(idx, []):
                tiles[cid].append(face_crop(fr, box))
            idx += 1
        cap.release()
    for r in pick.itertuples():
        b = best.loc[r.top_id]
        g = face_crop(cv2.imread(str(ME.PHOTOS / b.file)), np.array([b.x1, b.y1, b.x2, b.y2]))
        cv2.imwrite(str(MONT / f"{r.check_id}.png"), np.concatenate(tiles[r.check_id] + [np.pad(g, ((0, 0), (12, 0), (0, 0)))], axis=1))
    print("sheet:", len(pick), "of", len(allt), "identified tracks ->", OUT, "; montages ->", MONT)


def summary(f):
    lab = pd.read_csv(OUT / f)
    v = lab.verdict.str.strip().str.lower().value_counts()
    s = pd.DataFrame([dict(n=len(lab), same=int(v.get("same", 0)), different=int(v.get("different", 0)), unsure=int(v.get("unsure", 0)), labeler=f)])
    s.to_csv(OUT / "summary.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--summary")
    a = ap.parse_args()
    sheet() if a.sheet else summary(a.summary)
