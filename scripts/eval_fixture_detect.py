#!/usr/bin/env python3
"""
Label a recording of the tibial fixture with SAM2, and score the fixture
runner's detector (fp_realsense_tibial_fixture.detect_fixture) against the labels.

    PY=~/miniforge3/envs/tv/bin/python
    $PY scripts/eval_fixture_detect.py sam  data/recordings/d405_20261118_145636
    $PY scripts/eval_fixture_detect.py eval data/recordings/d405_20261118_145636

sam   keyframes from data/fixture_sam_keyframes_<recording date>.json (or
      --keyframes): a box around the fixture every ~30 frames, and the frames
      where it is out of view. From each keyframe SAM2 tracks it forward to the
      next and backward to the one before (perception/train_box_yolo.sam_pass);
      a frame is labelled where the two agree (IoU >= 0.85), or both find
      nothing ("empty"). Writes data/fixture_sam/<recording>/: one PNG mask per
      labelled frame (every 2nd frame) and status.json.
eval  the detector on every labelled frame, with the recording's depth if it
      has any (else colour only: no size gate, no depth-cut rungs): found
      (mask IoU with the label >= 0.5), wrong (a region elsewhere), missed;
      the IoU; anything found in the empty frames; the rungs used; the time.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS = os.path.join(ROOT, "data", "fixture_sam")
LABELLED = ("key", "agree", "single")


def runner():
    sys.path.insert(0, os.path.join(ROOT, "third_party", "FoundationPose"))
    import fp_realsense_tibial_fixture as FX
    return FX


def read_frames(rec):
    cap = cv2.VideoCapture(os.path.join(rec, "colour.mp4"))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            return frames
        frames.append(f)


def keyframes_path(rec, given):
    if given:
        return given
    meta = json.load(open(os.path.join(rec, "meta.json")))
    day = meta["created"].split()[0].replace("-", "")
    return os.path.join(ROOT, "data", f"fixture_sam_keyframes_{day}.json")


def sam(a):
    sys.path.insert(0, os.path.join(ROOT, "perception"))
    from train_box_yolo import AGREE_IOU, SAM_MODEL, sam_pass
    rec = os.path.abspath(a.recording)
    K = json.load(open(keyframes_path(rec, a.keyframes)))
    every = int(K.get("every", 2))
    kf = {int(k): v for k, v in K["keyframes"].items()}
    frames = read_frames(rec)
    tmp = tempfile.mkdtemp()
    files = {}
    for i in range(0, len(frames), every):
        files[i] = os.path.join(tmp, f"{i:06d}.jpg")
        cv2.imwrite(files[i], frames[i], [cv2.IMWRITE_JPEG_QUALITY, 97])
    grid, keys = sorted(files), sorted(kf)
    fwd, bwd, keym = {}, {}, {}
    t0 = time.time()
    try:
        for n, k in enumerate(keys):
            nxt = keys[n + 1] if n + 1 < len(keys) else grid[-1]
            prv = keys[n - 1] if n > 0 else 0
            seq = list(range(k, nxt + 1, every))
            for f, m in zip(seq, sam_pass([files[f] for f in seq], kf[k], SAM_MODEL)):
                (keym if f == k else fwd)[f] = m
            seq = list(range(k, prv - 1, -every))
            for f, m in zip(seq, sam_pass([files[f] for f in seq], kf[k], SAM_MODEL)):
                bwd[f] = m
            print(f"[sam] keyframe {k}: {time.time() - t0:.0f} s", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out = os.path.join(LABELS, os.path.basename(rec.rstrip("/")))
    os.makedirs(out, exist_ok=True)
    status, counts = {}, {}
    for f in grid:
        x, y = fwd.get(f, "none"), bwd.get(f, "none")
        if f in keys:
            m = keym.get(f)
            st = "key" if m is not None else "key_empty"
        elif isinstance(x, str) or isinstance(y, str):
            m = y if isinstance(x, str) else x
            st = "single" if m is not None else "single_empty"
        elif x is None and y is None:
            st, m = "empty", None
        elif x is None or y is None:
            st, m = "disagree", None
        else:
            iou = ((x > 0) & (y > 0)).sum() / max(((x > 0) | (y > 0)).sum(), 1)
            st, m = ("agree" if iou >= AGREE_IOU else "disagree"), x
        status[f] = st
        counts[st] = counts.get(st, 0) + 1
        if st in LABELLED and m is not None:
            cv2.imwrite(os.path.join(out, f"{f:06d}.png"), m)
    json.dump(status, open(os.path.join(out, "status.json"), "w"))
    print(f"[sam] {out}: {counts}")


def evaluate(a):
    FX = runner()
    cfg = FX.build_parser().parse_args([])
    import trimesh
    geom = FX.FixtureGeometry(trimesh.load(cfg.mesh, force="mesh"), cfg.pocket)
    rec = os.path.abspath(a.recording)
    lab_dir = os.path.join(LABELS, os.path.basename(rec.rstrip("/")))
    st = {int(k): v for k, v in json.load(open(os.path.join(lab_dir, "status.json"))).items()
          if not k.startswith("_")}
    meta, K, W, H, cap, depth, scale = FX.open_recording(rec)
    frames = read_frames(rec)
    print(f"{os.path.basename(rec)}: " + ("depth too" if depth is not None else
                                          "COLOUR ONLY (no size gate, no depth-cut rungs)"))
    found = wrong = missed = fp = n_empty = 0
    ious, times, rungs, bad = [], [], {}, []
    for f, s in sorted(st.items()):
        if s not in LABELLED + ("empty",) or f >= len(frames):
            continue
        rgb = cv2.cvtColor(frames[f], cv2.COLOR_BGR2RGB)
        dm = None if depth is None else depth[f].astype(np.float32) * scale
        t = time.perf_counter()
        mask, info = FX.detect_fixture(rgb, dm, K, geom, cfg)
        times.append(time.perf_counter() - t)
        if s == "empty":
            n_empty += 1
            if mask is not None:
                fp += 1
                bad.append((f, "found in an empty frame"))
            continue
        lab = cv2.imread(os.path.join(lab_dir, f"{f:06d}.png"), cv2.IMREAD_GRAYSCALE)
        lab = FX.fill_holes(lab) > 0                     # labels sometimes leave the pocket out
        if mask is None:
            missed += 1
            bad.append((f, f"missed ({int(lab.sum())} px in view): {info['reason']}"))
            continue
        iou = float(((mask > 0) & lab).sum() / max(((mask > 0) | lab).sum(), 1))
        rungs[info["level"]] = rungs.get(info["level"], 0) + 1
        if iou < 0.5:
            wrong += 1
            bad.append((f, f"wrong region (IoU {iou:.2f})"))
        else:
            found += 1
            ious.append(iou)
    n = found + wrong + missed
    iou = np.array(ious or [np.nan])
    t = np.array(times) * 1000
    print(f"  fixture in view in {n} labelled frames: found in {found} ({found / max(n, 1):.1%}), "
          f"a wrong region in {wrong}, nothing in {missed}")
    print(f"  mask IoU with the label: median {np.nanmedian(iou):.3f}, p5 {np.nanpercentile(iou, 5):.3f}")
    print(f"  no fixture in view in {n_empty} frames: something found in {fp}")
    print(f"  rungs {dict(sorted(rungs.items()))}; {np.median(t):.1f} ms median, "
          f"{np.percentile(t, 95):.1f} ms p95")
    for f, why in bad if a.verbose else []:
        print(f"    frame {f}: {why}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sam", help="label a recording with SAM2")
    s.add_argument("recording")
    s.add_argument("--keyframes", help="keyframe JSON (default: by the recording's date)")
    e = sub.add_parser("eval", help="score the detector against the labels")
    e.add_argument("recording")
    e.add_argument("-v", "--verbose", action="store_true", help="list every miss")
    a = ap.parse_args()
    (sam if a.cmd == "sam" else evaluate)(a)


if __name__ == "__main__":
    main()
