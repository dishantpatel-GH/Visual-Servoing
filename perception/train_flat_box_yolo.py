#!/usr/bin/env python3
"""
YOLO segmentation model for the flat box (28.5 x 26.4 x 9.5 cm, white cardboard
like the old 38.5 x 24.5 x 21 cm box) -- the detector of
third_party/FoundationPose/fp_realsense_flat_box.py.

    PY=~/miniforge3/envs/tv/bin/python      # training: a venv over tv (see below)
    $PY perception/train_flat_box_yolo.py sam                    # label the captures (SAM2)
    $PY perception/train_flat_box_yolo.py build                  # the dataset
    $PY perception/train_flat_box_yolo.py train --split heldout  # 145920 held out
    $PY perception/train_flat_box_yolo.py eval --weights runs/flat_box_yolo/heldout/weights/best.pt
    $PY perception/train_flat_box_yolo.py train --split all      # the model to deploy
                                                                 # -> perception/assets/flat_box_yolo26n_seg.pt

The captures (data/captures/box_20261117/, hard links of
~/Downloads/foundation_captures_nov17/captures_Nov17/; the G1 head camera):
  145244  the box on the white desk among clutter, pushed, turned, stood on end
  145741  on a flight case, picked up, dropped on the floor, carried
  145920  a sunlit floor with hard shadows, picked up and carried

The old box's model (perception/assets/box_yolo26n_seg.pt) on them, every frame
at confidence 0.5: the box in 89% / 78% / 38% of the frames. Right on the desk;
on the flight case its mask spilt onto the white tissue paper now and then; on
the sunlit floor it missed the box in about half the frames and twice took the
white curved object at the left edge for it. So this model starts from it
and is trained on the new box.

Labels: SAM2 from a box per keyframe every 100 frames
(data/flat_box_sam_keyframes_20261117.json -- proposed from the old model
where it was confident, every one checked on gridded frames, the rest read off
the grid). From each keyframe SAM2 tracks the box forward to the next and
backward to the one before; a frame is labelled only if the two masks agree
(IoU >= 0.85), or both find nothing (the box out of view: a "no box" frame).
Plus crops of the frames away from the box as "no box" images.

Splits are by whole capture: "heldout" trains on 145244 and 145741 and tests
on 145920 (the sunlit floor, a scene neither shows); "all" trains on all
three, for deployment. The "_mix" splits add the old box's whole dataset
(data/box_yolo_seg/: ten recordings of the same kind of box -- desks, an
office chair, floors in sun and shade, flight cases).

2026-11-27: one more capture (data/captures/box_20261127/, hard links of
~/Downloads/foundation_captures_nov27 4/; the head camera, 3540 frames): the box
on a black block and on a dark green mat, close to the camera -- often cut
off by the image edge, half of it or more out of view -- with hands on it
and a black bag beside it, and the floor with no box. The model above found
it in 93.5% of the frames with the whole box in view, 61.5% of those with it
cut off, and 24.5% of the last stretch (all cut off). Keyframes
(data/flat_box_sam_keyframes_20261127.json): that model's box where it was
sure (>= 0.8) and right, read off gridded frames where it missed (21).
SAM2: 1665 of 1770 frames labelled, 89 with no box. It is one recording, so
its last stretch (TEST_FROM: frames 2650 on) is the test: "nov27_heldout_mix"
trains on everything else, "nov27_all_mix" on all of it, for deployment --
both fine-tuned from the deployed model (train --model). nov27_heldout_mix
(11 epochs): the box found in all 445 labelled held-out frames (all cut off;
mask IoU 0.98), 99.6-100% in the rest and in the 11-17 captures; its false
alarms on crops without the box (9 of 137 held out) are 1-px slivers, under
the runner's --min-px. nov27_all_mix (10 epochs) is deployed since
2026-11-28; the 11-18 model is kept as flat_box_yolo26n_seg_20261118.pt.

Needs ultralytics 8.4+ (YOLO26) and a matplotlib built for NumPy 2: the tv env's
matplotlib is built for NumPy 1, so train from a venv over tv
(python -m venv --system-site-packages; pip install "matplotlib>=3.9").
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
# One keyframe file per capture day; each names its capture root.
SAM_KEYFRAME_FILES = [os.path.join(ROOT, "data", f"flat_box_sam_keyframes_{day}.json")
                      for day in ("20261117", "20261127")]
SAM_OUT = os.path.join(ROOT, "data", "flat_box_sam")
DATA = os.path.join(ROOT, "data", "flat_box_yolo_seg")
RUNS = os.path.join(ROOT, "runs", "flat_box_yolo")
BASE = os.path.join(ROOT, "perception", "assets", "box_yolo26n_seg.pt")   # the old box's model
DEPLOY = os.path.join(ROOT, "perception", "assets", "flat_box_yolo26n_seg.pt")
HELDOUT_TEST = ("session_20261117_145920",)
# The 2026-11-27 session is one recording, so its test part is the stretch from
# this frame on: the box cut off by the bottom edge, hands on it, a black bag
# beside it. build() puts those frames in <clip>_test; the nov27_* splits test on it.
TEST_FROM = {"session_20261127_152123": 2650}
LABELLED = ("key", "agree", "single")


def frames_of(root, clip, every=2):
    files = sorted(glob.glob(os.path.join(ROOT, root, clip, "color", "*.jpg")))
    return {int(os.path.basename(f)[:6]): f for f in files if int(os.path.basename(f)[:6]) % every == 0}


def clips():
    """{clip: (capture root, keyframes)} over every keyframe file."""
    out = {}
    for path in SAM_KEYFRAME_FILES:
        if os.path.exists(path):
            K = json.load(open(path))
            for clip, kf in K["clips"].items():
                out[clip] = (K["root"], kf)
    return out


def sam(args):
    """SAM2 masks from the keyframe boxes, forward and backward; kept where they agree."""
    for clip, (root, kf) in clips().items():
        if args.clips and clip not in args.clips:
            continue
        files = frames_of(root, clip, args.every)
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
        os.makedirs(out, exist_ok=True)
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
            if st in LABELLED and m is not None:
                cv2.imwrite(os.path.join(out, f"{f:06d}.png"), m)
        json.dump(status, open(os.path.join(out, "status.json"), "w"))
        print(f"[sam] {clip}: {counts}", flush=True)


def build(args):
    if os.path.exists(DATA):
        shutil.rmtree(DATA)
    rng = np.random.default_rng(0)
    counts, sheet, names, tests = {}, [], [], []
    for clip, (root, _) in clips().items():
        st_path = os.path.join(SAM_OUT, clip, "status.json")
        if not os.path.exists(st_path):
            print(f"{clip}: no SAM2 labels yet (run `sam`)")
            continue
        status = {int(k): v for k, v in json.load(open(st_path)).items() if not k.startswith("_")}
        files = frames_of(root, clip, 2)
        names.append(clip)
        img_dir, neg_img, lab_dir, neg_lab = (os.path.join(DATA, k, s) for k in ("images", "labels")
                                              for s in (clip, clip + "_neg"))
        for d in (img_dir, neg_img, lab_dir, neg_lab):
            os.makedirs(d, exist_ok=True)
        if clip in TEST_FROM:
            tests.append(clip + "_test")
            for k in ("images", "labels"):
                os.makedirs(os.path.join(DATA, k, clip + "_test"), exist_ok=True)
        c = dict(box=0, empty=0, skipped=0, crops=0)
        for f, st in sorted(status.items()):
            if f % args.every:
                continue
            poly = None
            if st in LABELLED:
                poly = mask_polygon(cv2.imread(os.path.join(SAM_OUT, clip, f"{f:06d}.png"),
                                               cv2.IMREAD_GRAYSCALE))
                if poly is None:
                    c["skipped"] += 1
                    continue
            elif st != "empty":
                c["skipped"] += 1
                continue
            name = f"{clip[-6:]}_{f:06d}"
            if clip in TEST_FROM and f >= TEST_FROM[clip]:      # the test stretch, apart
                link_or_copy(files[f], os.path.join(DATA, "images", clip + "_test", name + ".jpg"))
                write_label(os.path.join(DATA, "labels", clip + "_test", name + ".txt"), poly, 848, 480)
                c["test"] = c.get("test", 0) + 1
                continue
            link_or_copy(files[f], os.path.join(img_dir, name + ".jpg"))
            write_label(os.path.join(lab_dir, name + ".txt"), poly, 848, 480)
            c["box" if poly is not None else "empty"] += 1
            if poly is not None and rng.random() < args.neg_rate:
                crop = neg_crop(cv2.imread(files[f]), poly, rng)
                if crop is not None:
                    cv2.imwrite(os.path.join(neg_img, name + "_neg.jpg"), crop)
                    write_label(os.path.join(neg_lab, name + "_neg.txt"), None, 1, 1)
                    c["crops"] += 1
            if rng.random() < 0.03 or poly is None and rng.random() < 0.3:
                sheet.append((files[f], poly, f"{clip[-6:]}:{f}"))
        counts[clip] = c
        print(f"{clip}: {c}")

    def yaml(name, train, test):
        with open(os.path.join(DATA, f"data_{name}.yaml"), "w") as fh:
            fh.write(f"path: {DATA}\n")
            fh.write("train:\n" + "".join(f"  - {d if os.path.isabs(d) else 'images/' + d}\n" for d in train))
            fh.write("val:\n" + "".join(f"  - images/{d}\n" for d in test))
            fh.write("names:\n  0: box\n")
    test = [c for c in HELDOUT_TEST if c in names]
    yaml("heldout", [d for s in names if s not in test for d in (s, s + "_neg")], test)
    yaml("all", [d for s in names for d in (s, s + "_neg")], test)
    # "mix": the old box's whole dataset too (perception/train_box_yolo.py build) -- the
    # same kind of white box in ten more scenes, which the two indoor captures lack.
    old = os.path.join(ROOT, "data", "box_yolo_seg", "images")
    if os.path.isdir(old):
        olds = [os.path.join(old, d) for d in sorted(os.listdir(old))]
        yaml("heldout_mix", olds + [d for s in names if s not in test for d in (s, s + "_neg")], test)
        yaml("all_mix", olds + [d for s in names for d in (s, s + "_neg")], test)
        # The 2026-11-27 session's last stretch held out (TEST_FROM), and everything
        # with it for deployment.
        rest = olds + [d for s in names for d in (s, s + "_neg")]
        yaml("nov27_heldout_mix", rest, tests)
        yaml("nov27_all_mix", rest + tests, tests)
    json.dump(counts, open(os.path.join(DATA, "counts.json"), "w"), indent=1)
    tiles = []
    for jpg, poly, txt in sheet[:60]:
        im = cv2.imread(jpg)
        if poly is not None:
            ov = im.copy()
            cv2.fillPoly(ov, [poly.astype(np.int32)], (0, 255, 0))
            im = cv2.addWeighted(im, 0.6, ov, 0.4, 0)
        im = cv2.resize(im, (283, 160))
        cv2.putText(im, txt + ("" if poly is not None else " no box"), (4, 154),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(im)
    while tiles and len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    if tiles:
        cv2.imwrite(os.path.join(DATA, "labels_check.jpg"),
                    np.vstack([np.hstack(tiles[k:k + 6]) for k in range(0, len(tiles), 6)]))
    print(f"[build] {DATA} (labels_check.jpg to look at)")


def train(args):
    from ultralytics import YOLO
    model = YOLO(args.model)
    model.train(data=os.path.join(DATA, f"data_{args.split}.yaml"), epochs=args.epochs,
                imgsz=args.imgsz, batch=args.batch, project=RUNS, name=args.split, exist_ok=True,
                patience=args.patience, seed=0, workers=4, degrees=5.0, plots=True, verbose=False)
    best = os.path.join(RUNS, args.split, "weights", "best.pt")
    print(f"[train] {best}")
    if "all" in args.split.split("_"):
        if os.path.exists(DEPLOY):                 # keep the model it replaces
            day = time.strftime("%Y%m%d", time.localtime(os.path.getmtime(DEPLOY)))
            keep = DEPLOY.replace(".pt", f"_{day}.pt")
            if not os.path.exists(keep):
                shutil.copy(DEPLOY, keep)
                print(f"[train] the previous model kept as {keep}")
        shutil.copy(best, DEPLOY)
        print(f"[train] deployed to {DEPLOY}")


def evaluate(args):
    """Per labelled frame of whole held-out captures: found, in the wrong place, missed;
    and false alarms on the frames without the box and on crops away from it."""
    from ultralytics import YOLO
    model = YOLO(args.weights)
    roots = clips()
    for clip in args.clips:
        files = frames_of(roots[clip][0], clip, 2)
        status = {int(k): v for k, v in json.load(open(os.path.join(SAM_OUT, clip, "status.json"))).items()
                  if not k.startswith("_")}
        if clip in TEST_FROM and args.part != "all":   # the held-out stretch, or the rest
            cut = TEST_FROM[clip]
            status = {f: v for f, v in status.items() if (f >= cut) == (args.part == "test")}
        e = dict(frames=0, found=0, wrong_place=0, missed=0, iou=[], ms=[], empty=0, empty_alarm=0,
                 neg=0, false_alarm=0, cut=0, cut_found=0)
        rng = np.random.default_rng(1)
        for f, st in sorted(status.items()):
            if st not in LABELLED and st != "empty":
                continue
            im = cv2.imread(files[f])
            t0 = time.perf_counter()
            r = model.predict(im, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
            e["ms"].append((time.perf_counter() - t0) * 1000)
            pm = np.zeros(im.shape[:2], np.uint8)
            if r.masks is not None and len(r.boxes):
                cv2.fillPoly(pm, [r.masks.xy[int(r.boxes.conf.argmax())].astype(np.int32)], 1)
            if st == "empty":
                e["empty"] += 1
                e["empty_alarm"] += bool(pm.any())
                continue
            gt = cv2.imread(os.path.join(SAM_OUT, clip, f"{f:06d}.png"), cv2.IMREAD_GRAYSCALE) > 0
            e["frames"] += 1
            cut = bool(gt[:2].any() or gt[-2:].any() or gt[:, :2].any() or gt[:, -2:].any())
            e["cut"] += cut                                  # the box runs off the image
            if pm.any():
                iou = (gt & (pm > 0)).sum() / max((gt | (pm > 0)).sum(), 1)
                e["iou"].append(iou)
                e["found" if iou >= 0.5 else "wrong_place"] += 1
                e["cut_found"] += cut and iou >= 0.5
            else:
                e["missed"] += 1
            if rng.random() < 0.3:
                poly = mask_polygon(gt.astype(np.uint8) * 255)
                crop = neg_crop(im, poly, rng) if poly is not None else None
                if crop is not None:
                    rr = model.predict(crop, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
                    e["neg"] += 1
                    e["false_alarm"] += bool(rr.masks is not None and len(rr.boxes))
        iou = np.array(e["iou"] or [np.nan])
        print(f"{clip}: {e['frames']} labelled frames: found {e['found']} "
              f"({e['found'] / max(e['frames'], 1):.1%}; mask IoU median {np.median(iou):.2f}, p5 "
              f"{np.percentile(iou, 5):.2f}), in the wrong place {e['wrong_place']}, missed {e['missed']}; "
              f"frames without the box: {e['empty_alarm']} false alarms in {e['empty']}; crops without "
              f"it: {e['false_alarm']} in {e['neg']}; {np.median(e['ms']):.1f} ms/frame")
        print(f"   cut off by the image edge: found in {e['cut_found']} of {e['cut']} "
              f"({e['cut_found'] / max(e['cut'], 1):.1%}); whole in view: found in "
              f"{e['found'] - e['cut_found']} of {e['frames'] - e['cut']} "
              f"({(e['found'] - e['cut_found']) / max(e['frames'] - e['cut'], 1):.1%})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sm = sub.add_parser("sam", help="label the captures with SAM2 (before build)")
    sm.add_argument("--every", type=int, default=2)
    sm.add_argument("--clips", nargs="*", help="only these sessions (default all)")
    b = sub.add_parser("build")
    b.add_argument("--every", type=int, default=2, help="use every Nth frame")
    b.add_argument("--neg-rate", type=float, default=0.3,
                   help="share of labelled frames that also give a no-box crop")
    t = sub.add_parser("train")
    t.add_argument("--split", choices=("heldout", "all", "heldout_mix", "all_mix", "nov27_heldout_mix",
                                       "nov27_all_mix"), default="heldout")
    t.add_argument("--model", default=BASE, help="start from (default: the old box's model)")
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--patience", type=int, default=15)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--batch", type=int, default=16)
    v = sub.add_parser("eval")
    v.add_argument("--weights", required=True)
    v.add_argument("--clips", nargs="+", default=list(HELDOUT_TEST))
    v.add_argument("--part", choices=("all", "test", "train"), default="all",
                   help="for a clip in TEST_FROM: only its held-out stretch, or only the rest")
    v.add_argument("--conf", type=float, default=0.5)
    v.add_argument("--imgsz", type=int, default=640)
    a = p.parse_args()
    {"sam": sam, "build": build, "train": train, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
