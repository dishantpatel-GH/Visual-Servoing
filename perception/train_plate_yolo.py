#!/usr/bin/env python3
"""
YOLO segmentation model for the tibial base plate -- the search-stage detector
of third_party/FoundationPose/fp_realsense_tibial_plate.py (--yolo).

    PY=~/miniforge3/envs/tv/bin/python
    $PY perception/train_plate_yolo.py sam                    # label the recordings (SAM2)
    $PY perception/train_plate_yolo.py build                  # the dataset
    $PY perception/train_plate_yolo.py train --split heldout  # trained on 150723 only
    $PY perception/train_plate_yolo.py eval --weights runs/plate_yolo/heldout/weights/best.pt
    $PY perception/train_plate_yolo.py train --split all      # the model to deploy
                                                              # -> perception/assets/plate_yolo26n_seg.pt

Why a model: in the brighter room of the 2026-11-03 recordings (a green mat,
the plate on a black block, white foam, grey cloth and a beige dome around
it) the white foam, the cloth and the dome are as light and grey as the
plate, and the strong light cuts the plate's floor into pieces along its
machining rings. The colour + edge detector (detect_plate) picked the plate in
51% of the labelled frames of 154201, something else in 37%, nothing in 11%.
Rules on depth (flat, plate-sized in mm, bounded by its block) still picked
cloth or foam in 12-15% of frames, tuned on one half and tested on the other.

Labels: SAM2, from the plate's box read off gridded keyframes every 100
frames (data/plate_sam_keyframes_20261103.json). From each keyframe SAM2
tracks the plate forward to the next and backward to the one before; a frame
is labelled only if the two masks agree (IoU >= 0.85). Plus crops of the
frames away from the plate as "no plate" images: both recordings show the
plate throughout.

  d405_20261103_154201  colour + depth, 1325 frames: the depth recording
  d405_20261103_150723  colour only, 880 frames

Splits are by whole recording: "heldout" trains on 150723 and tests on
154201; "all" trains on both, for deployment.

Needs ultralytics 8.4+ (YOLO26) and a matplotlib built for NumPy 2 (see
train_box_yolo.py: a venv over tv with matplotlib upgraded).
"""

import argparse
import glob
import json
import os
import shutil
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_box_yolo import (AGREE_IOU, SAM_MODEL, link_or_copy, mask_polygon,  # noqa: E402
                            neg_crop, sam_pass, write_label)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORDINGS = os.path.join(ROOT, "data", "recordings")
SAM_KEYFRAMES = os.path.join(ROOT, "data", "plate_sam_keyframes_20261103.json")
SAM_OUT = os.path.join(ROOT, "data", "plate_sam")
DATA = os.path.join(ROOT, "data", "plate_yolo_seg")
RUNS = os.path.join(ROOT, "runs", "plate_yolo")
DEPLOY = os.path.join(ROOT, "perception", "assets", "plate_yolo26n_seg.pt")
HELDOUT_TEST = ("d405_20261103_154201",)


def frames_of(clip, every):
    """Every `every`-th colour frame of a recording, as JPEGs (made once)."""
    out = os.path.join(SAM_OUT, clip, "color")
    if not os.path.isdir(out) or not os.listdir(out):
        os.makedirs(out, exist_ok=True)
        cap = cv2.VideoCapture(os.path.join(RECORDINGS, clip, "colour.mp4"))
        i = -1
        while True:
            ok, im = cap.read()
            i += 1
            if not ok:
                break
            if i % every == 0:
                cv2.imwrite(os.path.join(out, f"{i:06d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return {int(os.path.basename(f)[:6]): f for f in glob.glob(os.path.join(out, "*.jpg"))}


def sam(args):
    """SAM2 masks from the keyframe boxes, forward and backward; kept where they agree."""
    kfs = json.load(open(SAM_KEYFRAMES))["clips"]
    for clip, kf in kfs.items():
        if args.clips and clip not in args.clips:
            continue
        files = frames_of(clip, args.every)
        grid = sorted(files)
        keys = sorted(int(k) for k in kf)
        fwd, bwd, keym = {}, {}, {}
        t0 = time.time()
        for n, k in enumerate(keys):
            nxt = keys[n + 1] if n + 1 < len(keys) else grid[-1]
            prv = keys[n - 1] if n > 0 else 0
            seq = list(range(k, nxt + 1, args.every))
            for f, m in zip(seq, sam_pass([files[f] for f in seq], kf[str(k)], SAM_MODEL)):
                if f == k:
                    keym[k] = m
                else:
                    fwd[f] = m
            seq = list(range(k, prv - 1, -args.every))
            for f, m in zip(seq, sam_pass([files[f] for f in seq], kf[str(k)], SAM_MODEL)):
                bwd[f] = m
            print(f"[sam] {clip} keyframe {k}: {time.time() - t0:.0f} s", flush=True)
        out = os.path.join(SAM_OUT, clip)
        status, counts = {}, {}
        for f in grid:
            a, b = fwd.get(f, "none"), bwd.get(f, "none")
            if f in keys:
                m = keym.get(f)
                st = "key" if m is not None else "key_empty"
            elif isinstance(a, str) or isinstance(b, str):
                m = b if isinstance(a, str) else a
                st = "single" if m is not None else "single_empty"
            elif a is None and b is None:
                st, m = "empty", None
            elif a is None or b is None:
                st, m = "disagree", None
            else:
                iou = ((a > 0) & (b > 0)).sum() / max(((a > 0) | (b > 0)).sum(), 1)
                st, m = ("agree" if iou >= AGREE_IOU else "disagree"), a
                status.setdefault("_iou", {})[f] = round(float(iou), 3)
            status[f] = st
            counts[st] = counts.get(st, 0) + 1
            if st in ("key", "agree", "single") and m is not None:
                cv2.imwrite(os.path.join(out, f"{f:06d}.png"), m)
        json.dump(status, open(os.path.join(out, "status.json"), "w"))
        print(f"[sam] {clip}: {counts}")


def build(args):
    if os.path.exists(DATA):
        shutil.rmtree(DATA)
    rng = np.random.default_rng(0)
    kfs = json.load(open(SAM_KEYFRAMES))["clips"]
    counts, sheet, names = {}, [], []
    for clip in kfs:
        st_path = os.path.join(SAM_OUT, clip, "status.json")
        if not os.path.exists(st_path):
            print(f"{clip}: no SAM2 labels yet (run `sam`)")
            continue
        status = {int(k): v for k, v in json.load(open(st_path)).items() if not k.startswith("_")}
        files = frames_of(clip, 2)
        names.append(clip)
        dirs = [os.path.join(DATA, k, s) for k in ("images", "labels") for s in (clip, clip + "_neg")]
        for d in dirs:
            os.makedirs(d, exist_ok=True)
        img_dir, neg_img, lab_dir, neg_lab = dirs[0], dirs[1], dirs[2], dirs[3]
        c = dict(plate=0, skipped=0, crops=0)
        for f, st in sorted(status.items()):
            if f % args.every or st not in ("key", "agree", "single"):
                c["skipped"] += st not in ("key", "agree", "single")
                continue
            poly = mask_polygon(cv2.imread(os.path.join(SAM_OUT, clip, f"{f:06d}.png"),
                                           cv2.IMREAD_GRAYSCALE))
            if poly is None:
                c["skipped"] += 1
                continue
            name = f"{clip[-6:]}_{f:06d}"
            link_or_copy(files[f], os.path.join(img_dir, name + ".jpg"))
            write_label(os.path.join(lab_dir, name + ".txt"), poly, 848, 480)
            c["plate"] += 1
            if rng.random() < args.neg_rate:
                crop = neg_crop(cv2.imread(files[f]), poly, rng)
                if crop is not None:
                    cv2.imwrite(os.path.join(neg_img, name + "_neg.jpg"), crop)
                    write_label(os.path.join(neg_lab, name + "_neg.txt"), None, 1, 1)
                    c["crops"] += 1
            if rng.random() < 0.05:
                sheet.append((files[f], poly, f"{clip[-6:]}:{f}"))
        counts[clip] = c
        print(f"{clip}: {c}")

    def yaml(name, train, test):
        with open(os.path.join(DATA, f"data_{name}.yaml"), "w") as fh:
            fh.write(f"path: {DATA}\n")
            fh.write("train:\n" + "".join(f"  - images/{d}\n" for d in train))
            fh.write("val:\n" + "".join(f"  - images/{d}\n" for d in test))
            fh.write("names:\n  0: tibial_plate\n")
    test = [c for c in HELDOUT_TEST if c in names]
    yaml("heldout", [d for s in names if s not in test for d in (s, s + "_neg")], test)
    yaml("all", [d for s in names for d in (s, s + "_neg")], test)
    json.dump(counts, open(os.path.join(DATA, "counts.json"), "w"), indent=1)
    tiles = []
    for jpg, poly, txt in sheet[:48]:
        im = cv2.imread(jpg)
        ov = im.copy()
        cv2.fillPoly(ov, [poly.astype(np.int32)], (0, 255, 0))
        im = cv2.resize(cv2.addWeighted(im, 0.6, ov, 0.4, 0), (283, 160))
        cv2.putText(im, txt, (4, 154), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(im)
    while tiles and len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    if tiles:
        cv2.imwrite(os.path.join(DATA, "labels_check.jpg"),
                    np.vstack([np.hstack(tiles[k:k + 6]) for k in range(0, len(tiles), 6)]))
    print(f"[build] {DATA} (labels_check.jpg to look at)")


def train(args):
    from ultralytics import YOLO
    model = YOLO(os.path.join(ROOT, "weights", args.model))
    model.train(data=os.path.join(DATA, f"data_{args.split}.yaml"), epochs=args.epochs,
                imgsz=args.imgsz, batch=args.batch, project=RUNS, name=args.split, exist_ok=True,
                patience=args.patience, seed=0, workers=4, degrees=5.0, plots=True, verbose=False)
    best = os.path.join(RUNS, args.split, "weights", "best.pt")
    print(f"[train] {best}")
    if args.split == "all":
        shutil.copy(best, DEPLOY)
        print(f"[train] deployed to {DEPLOY}")


def evaluate(args):
    """Per labelled frame of whole held-out recordings: found, in the wrong place, or missed."""
    from ultralytics import YOLO
    model = YOLO(args.weights)
    for clip in args.clips:
        files = frames_of(clip, 2)
        status = {int(k): v for k, v in json.load(open(os.path.join(SAM_OUT, clip, "status.json"))).items()
                  if not k.startswith("_")}
        e = dict(frames=0, found=0, wrong_place=0, missed=0, iou=[], ms=[], neg=0, false_alarm=0)
        rng = np.random.default_rng(1)
        for f, st in sorted(status.items()):
            if st not in ("key", "agree", "single"):
                continue
            im = cv2.imread(files[f])
            gt = cv2.imread(os.path.join(SAM_OUT, clip, f"{f:06d}.png"), cv2.IMREAD_GRAYSCALE) > 0
            t0 = time.perf_counter()
            r = model.predict(im, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
            e["ms"].append((time.perf_counter() - t0) * 1000)
            pm = np.zeros(gt.shape, np.uint8)
            if r.masks is not None and len(r.boxes):
                cv2.fillPoly(pm, [r.masks.xy[int(r.boxes.conf.argmax())].astype(np.int32)], 1)
            e["frames"] += 1
            if pm.any():
                iou = (gt & (pm > 0)).sum() / max((gt | (pm > 0)).sum(), 1)
                e["iou"].append(iou)
                e["found" if iou >= 0.5 else "wrong_place"] += 1
            else:
                e["missed"] += 1
            if rng.random() < 0.3:                   # the frame with the plate cut away
                poly = mask_polygon(gt.astype(np.uint8) * 255)
                crop = neg_crop(im, poly, rng) if poly is not None else None
                if crop is not None:
                    rr = model.predict(crop, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
                    e["neg"] += 1
                    e["false_alarm"] += bool(rr.masks is not None and len(rr.boxes))
        iou = np.array(e["iou"] or [np.nan])
        print(f"{clip}: {e['frames']} labelled frames: found {e['found']} ({e['found'] / max(e['frames'], 1):.1%}; "
              f"mask IoU median {np.median(iou):.2f}, p5 {np.percentile(iou, 5):.2f}), in the wrong place "
              f"{e['wrong_place']}, missed {e['missed']}; crops without the plate: {e['false_alarm']} false "
              f"alarms in {e['neg']}; {np.median(e['ms']):.1f} ms/frame")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sm = sub.add_parser("sam", help="label the recordings with SAM2 (before build)")
    sm.add_argument("--every", type=int, default=2)
    sm.add_argument("--clips", nargs="*", help="only these recordings (default all)")
    b = sub.add_parser("build")
    b.add_argument("--every", type=int, default=2, help="use every Nth frame")
    b.add_argument("--neg-rate", type=float, default=0.4,
                   help="share of labelled frames that also give a no-plate crop")
    t = sub.add_parser("train")
    t.add_argument("--split", choices=("heldout", "all"), default="heldout")
    t.add_argument("--model", default="yolo26n-seg.pt")
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--patience", type=int, default=15)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--batch", type=int, default=16)
    v = sub.add_parser("eval")
    v.add_argument("--weights", required=True)
    v.add_argument("--clips", nargs="+", default=list(HELDOUT_TEST))
    v.add_argument("--conf", type=float, default=0.5)
    v.add_argument("--imgsz", type=int, default=640)
    a = p.parse_args()
    {"sam": sam, "build": build, "train": train, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
