#!/usr/bin/env python3
"""
YOLO segmentation model for the white cardboard box -- an optional detector for
third_party/FoundationPose/fp_realsense_box.py (--yolo).

    PY=~/miniforge3/envs/tv/bin/python
    $PY perception/train_box_yolo.py sam                    # label the 2026-10-28 clips (SAM2)
    $PY perception/train_box_yolo.py build                  # dataset from all recordings
    $PY perception/train_box_yolo.py train --split heldout  # 3 recordings held out
    $PY perception/train_box_yolo.py eval --weights runs/box_yolo/heldout/weights/best.pt
    $PY perception/train_box_yolo.py train --split all      # the model to deploy
                                                            # -> perception/assets/box_yolo26n_seg.pt

Every label is what is SEEN of the box: a hand in front of it is not box.

The 2026-10-27 recordings (data/captures/box_20261027/, the box on a table),
per frame (every --every-th):
  - the box tracker's published pose (data/replays/box_session_*/telemetry.jsonl,
    every one checked to be on the box): the outline of the 38.5 x 24.5 x 22 cm
    box, clipped to the image, less where the depth shows something in front
    of it (visible_part);
  - no pose, but the box in view (the 2 frames before each first
    registration; session 143534, 504-589, where the camera turns away and the
    box slides out of the frame and back): the depth detector's mask, or --
    when only a corner is left, too small for it -- what stands 3-45 cm above
    the table at the image edge, if 400 px or more (edge_box). Checked frame
    by frame at full size on that stretch;
  - the box out of view (143534, frames 558-563 -- the only ones; a corner is
    in view in all the others, down to a few hundred pixels): no box;
  - frames none of these settles are left out;
  - plus crops of table, clutter and hands away from the box, as "no box"
    images -- the recordings hold only 6 frames without the box.

The 2026-10-28 clips (~/Videos/box_tracker_clips_20261028/recordings/: the
box on an office chair, the floor in sun and shadow, flight cases, carried --
where the depth detector, which needs a table under the box, found it in
0-49% of the frames): SAM2 masks (`sam`). The box was boxed by hand in 4-6
keyframes a clip (data/box_sam_keyframes_20261028.json); SAM2 tracks it from
each keyframe forward to the next and backward to the one before, so each
frame between two keyframes gets two masks made independently, and is
labelled only if they agree (IoU >= 0.85) -- 3200 of 3260 frames -- or are both
empty. Checked on contact sheets of every clip; where the tracker had
published a pose, its outline matched the SAM2 mask (IoU median 0.89),
except in 100 frames where the tracker's pose was itself misplaced.

Needs ultralytics 8.4+ (YOLO26) and a matplotlib built for NumPy 2. The tv
env's matplotlib 3.7.5 is built for NumPy 1 and fails to import next to its
NumPy 2.2.6, so training there needs `pip install -U matplotlib` first (or a
venv over tv: python -m venv --system-site-packages, then install matplotlib).

Held out (trained on the other 7 recordings, 2026-10-28):
  143534  the box found in 724 of 738 frames with it in view, mask IoU median
          0.98; the 14 others show only a corner of it at the image edge
  143659  165 of 165, IoU median 0.99
  145530  the sunlit floor, a scene no training recording shows: 819 of 880
          (93%), IoU median 0.96 (p5 0.76); 4 in the wrong place, 57 missed
  no false alarm in 337 images without the box (3 frames, 334 crops) at
  confidence 0.5. The model trained on the 2026-10-27 recordings alone had
  found the box in about a quarter of 145530's frames.

Splits are by whole recording, never by frame -- neighbouring frames are near
copies. "heldout" tests on 143534 (the box leaving the frame and coming
back), 143659 and clip 145530 (the sunlit floor, a scene no other recording
shows) and trains on the rest; "all" trains on everything, for deployment, and
its test numbers are not a measure of anything.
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FPDIR = os.path.join(ROOT, "third_party", "FoundationPose")
CAPTURES = os.path.join(ROOT, "data", "captures", "box_20261027")
REPLAYS = os.path.join(ROOT, "data", "replays")
DATA = os.path.join(ROOT, "data", "box_yolo_seg")
RUNS = os.path.join(ROOT, "runs", "box_yolo")
DEPLOY = os.path.join(ROOT, "perception", "assets", "box_yolo26n_seg.pt")
HALF = np.array([0.1925, 0.1225, 0.11])          # the box mesh's half extents (with bulge)
SESSIONS = ("143432", "143508", "143534", "143634", "143659", "143717")
HELDOUT_TEST = ("143534", "143659")
ABSENT = {"143534": range(558, 564)}             # no box in view (checked frame by frame)
# The 2026-10-28 clips (box on a chair, the floor, flight cases; sun and shadow),
# labelled with SAM2 from the keyframe boxes in this file:
SAM_KEYFRAMES = os.path.join(ROOT, "data", "box_sam_keyframes_20261028.json")
SAM_OUT = os.path.join(ROOT, "data", "box_yolo_sam")
SAM_MODEL = os.path.join(ROOT, "weights", "sam2.1_b.pt")
NEW_TEST = ("c145530",)                          # held out: the sunlit floor
AGREE_IOU = 0.85                                 # forward and backward SAM2 masks must agree


def box_lib():
    sys.path.insert(0, FPDIR)
    argv, sys.argv = sys.argv, [sys.argv[0]]
    import fp_realsense_box as B
    sys.argv = argv
    return B


def silhouette_polygon(T, K, W, H, B):
    """The box outline under pose T, clipped to the image: (N, 2) float or None."""
    C = (T[:3, :3] @ B.fp.box_corners(HALF).T + T[:3, 3:4]).T
    if (C[:, 2] < 0.05).any():
        return None
    uv = ((C @ K.T)[:, :2] / C[:, 2:3]).astype(np.float32)
    hull = cv2.convexHull(uv.reshape(-1, 1, 2))
    rect = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32).reshape(-1, 1, 2)
    area, poly = cv2.intersectConvexConvex(hull, rect)
    if area < 400 or poly is None:
        return None
    return poly.reshape(-1, 2)


def edge_box(f, B, cfg, near, min_px=400):
    """
    The box's corner at the image edge, by depth: of the components standing
    3-45 cm above the table, touching the border and mostly white, the one
    nearest `near` (where the box was labelled last), as a mask -- or None.
    For frames where only a corner is in view, too small for detect_box. The
    nearest, not the biggest: a person and a bottle also touch the border.
    """
    valid = (f.depth_m > cfg.z_min) & (f.depth_m < cfg.z_max)
    P = B.back_project(f.depth_m, f.K)
    for n, d, frac in B.iter_planes(P, valid, k=3, tol=cfg.plane_tol):
        if frac >= cfg.min_table and B.table_like(n, cfg):
            break
    else:
        return None
    h = P @ n + d
    raised = ((h > cfg.raise_min) & (h < cfg.raise_max) & valid).astype(np.uint8)
    raised = cv2.morphologyEx(raised, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    k, lab, st, _ = cv2.connectedComponentsWithStats(raised, 8)
    H, W = raised.shape
    best, best_d = None, np.inf
    for j in range(1, k):
        x, y, w, hh, a = st[j]
        on_edge = x <= 1 or y <= 1 or x + w >= W - 1 or y + hh >= H - 1
        if not on_edge or a < min_px:
            continue
        m = (lab == j).astype(np.uint8) * 255
        if B.white_fraction(f.bgr, m, cfg.white_s_max, cfg.white_v_min) < cfg.min_white:
            continue
        dist = np.linalg.norm(np.argwhere(m > 0).mean(0)[::-1] - near)
        if dist < best_d:
            best, best_d = m, dist
    return best


def mask_polygon(mask, min_piece=0.03):
    """
    One polygon for a mask. A hand across the box can cut what is seen of it in
    two; pieces of at least `min_piece` of the area are joined to the biggest by
    a 1 px bridge, so the label stays one box (YOLO's format has one polygon an
    instance).
    """
    m = (mask > 0).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    cs = sorted(cs, key=cv2.contourArea, reverse=True)
    if cv2.contourArea(cs[0]) < 400:
        return None
    keep = [c for c in cs if cv2.contourArea(c) >= min_piece * cv2.contourArea(cs[0])]
    if len(keep) > 1:
        m = np.zeros_like(m)
        cv2.drawContours(m, keep, -1, 1, -1)
        main = keep[0].reshape(-1, 2)
        for c in keep[1:]:
            c = c.reshape(-1, 2)
            d = np.linalg.norm(main[::4, None].astype(float) - c[None, ::4], axis=2)
            i, j = np.unravel_index(int(d.argmin()), d.shape)
            cv2.line(m, tuple(int(v) for v in main[::4][i]), tuple(int(v) for v in c[::4][j]), 1, 2)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cs = [max(cs, key=cv2.contourArea)]
    return cv2.approxPolyDP(cs[0], 2.0, True).reshape(-1, 2).astype(np.float32)


def visible_part(T, K, depth_m, poly, B, tol=0.02):
    """
    The pose's outline less what is in front of the box (a hand): the depth is
    over `tol` nearer than the box's surface there. The SAM2 labels of the new
    clips are what is seen of the box; this makes the pose labels the same.
    """
    H, W = depth_m.shape
    sil = np.zeros((H, W), np.uint8)
    cv2.fillPoly(sil, [np.round(poly).astype(np.int32)], 1)
    vs, us = np.nonzero(sil)
    pred = B.fp.ray_box_depth(K, T, HALF, us.astype(float), vs.astype(float))
    meas = depth_m[vs, us]
    front = (meas > 0.05) & np.isfinite(pred) & (meas < pred - tol)
    if front.sum() < 0.05 * len(us):
        return poly                                 # (almost) all of it seen
    sil[vs[front], us[front]] = 0
    sil = cv2.morphologyEx(sil, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return mask_polygon(sil)


def write_label(path, poly, W, H):
    with open(path, "w") as f:
        if poly is not None:
            xy = (poly / [W, H]).clip(0, 1).ravel()
            f.write("0 " + " ".join(f"{v:.5f}" for v in xy) + "\n")


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy(src, dst)


def neg_crop(img, poly, rng, margin=25, min_w=220, min_h=160):
    """The largest strip of the image clear of the box (+margin), or None."""
    H, W = img.shape[:2]
    x0, y0 = poly.min(0) - margin
    x1, y1 = poly.max(0) + margin
    cand = [(0, 0, int(x0), H), (int(x1), 0, W, H), (0, 0, W, int(y0)), (0, int(y1), W, H)]
    cand = [(a, b, c, d) for a, b, c, d in cand if c - a >= min_w and d - b >= min_h]
    if not cand:
        return None
    a, b, c, d = max(cand, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
    return img[b:d, a:c]


def build(args):
    B = box_lib()
    cfg = B.build_parser().parse_args([])
    if os.path.exists(DATA):
        shutil.rmtree(DATA)
    rng = np.random.default_rng(0)
    counts = {}
    sheet = []
    for sid in SESSIONS:
        cap_dir = os.path.join(CAPTURES, f"session_20261027_{sid}")
        tel = {}
        for line in open(os.path.join(REPLAYS, f"box_session_20261027_{sid}", "telemetry.jsonl")):
            r = json.loads(line)
            tel[r["frame"]] = r
        rp = B.Replay(cap_dir)
        img_dir, lab_dir = (os.path.join(DATA, k, sid) for k in ("images", "labels"))
        nimg_dir, nlab_dir = (os.path.join(DATA, k, sid + "_neg") for k in ("images", "labels"))
        for d in (img_dir, lab_dir, nimg_dir, nlab_dir):
            os.makedirs(d, exist_ok=True)
        c = dict(pose=0, detector=0, edge=0, empty=0, skipped=0, crops=0)
        last_c = None                                 # centre of the last box labelled
        for i in range(0, rp.n, args.every):
            r = tel.get(i)
            jpg = rp.colour[i]
            W, H = rp.W, rp.H
            poly, src = None, None
            if r is not None and r["valid"]:
                T = np.array(r["T_cam_obj"])
                poly, src = silhouette_polygon(T, rp.K, W, H, B), "pose"
                if poly is not None:
                    rp.order, rp.pos = [i], 0
                    poly = visible_part(T, rp.K, rp.read().depth_m, poly, B)
            elif i in ABSENT.get(sid, ()):
                src = "empty"
            else:
                rp.order, rp.pos = [i], 0
                f = rp.read()
                m, _ = B.detect_box(f.bgr, f.depth_m, f.K, B.DIMS, cfg)
                if m is not None:
                    poly, src = mask_polygon(m), "detector"
                elif sid in ABSENT and last_c is not None:   # the stretch the box leaves by
                    m = edge_box(f, B, cfg, last_c)
                    if m is not None:
                        poly, src = mask_polygon(m), "edge"
            if src is None or (src != "empty" and poly is None):
                c["skipped"] += 1
                continue
            if poly is not None:
                last_c = poly.mean(0)
            name = f"{sid}_{i:06d}"
            link_or_copy(jpg, os.path.join(img_dir, name + ".jpg"))
            write_label(os.path.join(lab_dir, name + ".txt"), poly, W, H)
            c[src] += 1
            if src == "pose" and rng.random() < args.neg_rate:
                crop = neg_crop(cv2.imread(jpg), poly, rng)
                if crop is not None:
                    cv2.imwrite(os.path.join(nimg_dir, name + "_neg.jpg"), crop)
                    write_label(os.path.join(nlab_dir, name + "_neg.txt"), None, 1, 1)
                    c["crops"] += 1
            if rng.random() < 24.0 / (rp.n / args.every) or src != "pose" and rng.random() < 0.3:
                sheet.append((jpg, poly, f"{sid}:{i} {src}"))
        counts[sid] = c
        print(f"{sid}: {c}")

    def yaml(name, train, test):
        p = os.path.join(DATA, f"data_{name}.yaml")
        with open(p, "w") as f:
            f.write(f"path: {DATA}\n")
            f.write("train:\n" + "".join(f"  - images/{d}\n" for d in train))
            f.write("val:\n" + "".join(f"  - images/{d}\n" for d in test))
            f.write("names:\n  0: box\n")
        return p
    new = build_sam_clips(args, rng, counts, sheet)
    test = list(HELDOUT_TEST) + [c for c in NEW_TEST if c in new]
    every = list(SESSIONS) + new
    tr = [s for s in every if s not in test]
    yaml("heldout", [d for s in tr for d in (s, s + "_neg")], test)
    yaml("all", [d for s in every for d in (s, s + "_neg")], test)
    json.dump(counts, open(os.path.join(DATA, "counts.json"), "w"), indent=1)

    # A contact sheet of labels, to look at before training on them.
    tiles = []
    for jpg, poly, txt in sheet[:60]:
        im = cv2.imread(jpg)
        if poly is not None:
            ov = im.copy()
            cv2.fillPoly(ov, [poly.astype(np.int32)], (0, 255, 0))
            im = cv2.addWeighted(im, 0.6, ov, 0.4, 0)
        im = cv2.resize(im, (283, 160))
        cv2.putText(im, txt, (4, 154), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(im)
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(os.path.join(DATA, "labels_check.jpg"),
                np.vstack([np.hstack(tiles[k:k + 6]) for k in range(0, len(tiles), 6)]))
    print(f"[build] {DATA} (labels_check.jpg to look at)")


def sam_pass(frames, bbox, model):
    """SAM2 from a box on frames[0] through the rest, in order: masks (uint8) or None."""
    import tempfile
    from ultralytics.models.sam import SAM2VideoPredictor
    tmp = tempfile.mkdtemp()
    vid = os.path.join(tmp, "pass.avi")
    H, W = cv2.imread(frames[0]).shape[:2]
    w = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"MJPG"), 15, (W, H))
    for f in frames:
        w.write(cv2.imread(f))
    w.release()
    pred = SAM2VideoPredictor(overrides=dict(conf=0.25, task="segment", mode="predict", imgsz=1024,
                                             model=model, save=False, verbose=False))
    out = []
    for r in pred(source=vid, bboxes=[bbox], stream=True):
        m = np.zeros((H, W), np.uint8)
        if r.masks is not None and len(r.masks.data):
            md = r.masks.data[0].cpu().numpy()
            if md.shape != (H, W):
                md = cv2.resize(md.astype(np.float32), (W, H)) > 0.5
            m[md > 0] = 255
        out.append(m if m.sum() >= 400 * 255 else None)
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def sam(args):
    """
    Label the 2026-10-28 clips with SAM2: from every keyframe box it tracks the
    box forward to the next keyframe and backward to the one before, so every
    frame between two keyframes gets two masks made independently -- kept only
    if they agree (IoU >= AGREE_IOU), or are both empty (the box out of view).
    Past the first and last keyframe there is one pass ("single"). Writes
    SAM_OUT/<clip>/<frame>.png and SAM_OUT/<clip>/status.json.
    """
    if not os.path.exists(SAM_MODEL):
        os.makedirs(os.path.dirname(SAM_MODEL), exist_ok=True)
        cwd = os.getcwd()
        os.chdir(os.path.dirname(SAM_MODEL))      # ultralytics downloads into the cwd
        from ultralytics import SAM
        SAM(os.path.basename(SAM_MODEL))
        os.chdir(cwd)
    K = json.load(open(SAM_KEYFRAMES))
    for clip, kf in K["clips"].items():
        if args.clips and clip not in args.clips:
            continue
        files = sorted(glob.glob(os.path.join(K["root"], clip, "raw", "color", "*.jpg")))
        grid = list(range(0, len(files), args.every))
        keys = sorted(int(k) for k in kf)
        fwd, bwd, keym = {}, {}, {}
        t0 = time.time()
        for n, k in enumerate(keys):
            nxt = keys[n + 1] if n + 1 < len(keys) else grid[-1]
            prv = keys[n - 1] if n > 0 else 0
            seq = list(range(k, nxt + 1, args.every))
            for f, m in zip(seq, sam_pass([files[f] for f in seq], kf[str(k)], SAM_MODEL)):
                if f == k:
                    keym[k] = m                       # the prompted frame
                else:
                    fwd[f] = m
            seq = list(range(k, prv - 1, -args.every))
            for f, m in zip(seq, sam_pass([files[f] for f in seq], kf[str(k)], SAM_MODEL)):
                bwd[f] = m
            print(f"[sam] {clip} keyframe {k}: {time.time() - t0:.0f} s")
        out = os.path.join(SAM_OUT, clip)
        os.makedirs(out, exist_ok=True)
        status = {}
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
            if st in ("key", "agree", "single") and m is not None:
                cv2.imwrite(os.path.join(out, f"{f:06d}.png"), m)
        json.dump(status, open(os.path.join(out, "status.json"), "w"))
        counts = {}
        for f in grid:
            counts[status[f]] = counts.get(status[f], 0) + 1
        print(f"[sam] {clip}: {counts}")


def build_sam_clips(args, rng, counts, sheet):
    """Add the SAM2-labelled clips: frames agreed on, frames both passes see empty."""
    if not os.path.exists(SAM_KEYFRAMES):
        return []
    K = json.load(open(SAM_KEYFRAMES))
    names = []
    for clip in K["clips"]:
        st_path = os.path.join(SAM_OUT, clip, "status.json")
        if not os.path.exists(st_path):
            continue
        status = {int(k): v for k, v in json.load(open(st_path)).items() if not k.startswith("_")}
        sid = "c" + clip[-6:]
        names.append(sid)
        img_dir, lab_dir = (os.path.join(DATA, k, sid) for k in ("images", "labels"))
        nimg_dir, nlab_dir = (os.path.join(DATA, k, sid + "_neg") for k in ("images", "labels"))
        for d in (img_dir, lab_dir, nimg_dir, nlab_dir):
            os.makedirs(d, exist_ok=True)
        c = dict(sam=0, empty=0, skipped=0, crops=0)
        for f, st in sorted(status.items()):
            jpg = os.path.join(K["root"], clip, "raw", "color", f"{f:06d}.jpg")
            poly = None
            if st in ("key", "agree", "single"):
                png = os.path.join(SAM_OUT, clip, f"{f:06d}.png")
                poly = mask_polygon(cv2.imread(png, cv2.IMREAD_GRAYSCALE)) if os.path.exists(png) else None
                if poly is None:
                    c["skipped"] += 1
                    continue
                src = "sam"
            elif st == "empty":
                src = "empty"
            else:
                c["skipped"] += 1
                continue
            name = f"{sid}_{f:06d}"
            link_or_copy(jpg, os.path.join(img_dir, name + ".jpg"))
            write_label(os.path.join(lab_dir, name + ".txt"), poly, 848, 480)
            c[src] += 1
            if src == "sam" and rng.random() < args.neg_rate:
                crop = neg_crop(cv2.imread(jpg), poly, rng)
                if crop is not None:
                    cv2.imwrite(os.path.join(nimg_dir, name + "_neg.jpg"), crop)
                    write_label(os.path.join(nlab_dir, name + "_neg.txt"), None, 1, 1)
                    c["crops"] += 1
            if rng.random() < 0.02:
                sheet.append((jpg, poly, f"{sid}:{f} {src}"))
        counts[sid] = c
        print(f"{sid}: {c}")
    return names


def train(args):
    from ultralytics import YOLO
    base = os.path.join(ROOT, "weights", args.model)
    if not os.path.exists(base):
        os.makedirs(os.path.dirname(base), exist_ok=True)
        cwd = os.getcwd()
        os.chdir(os.path.dirname(base))           # ultralytics downloads into the cwd
        YOLO(args.model)
        os.chdir(cwd)
    model = YOLO(base)
    model.train(data=os.path.join(DATA, f"data_{args.split}.yaml"), epochs=args.epochs,
                imgsz=args.imgsz, batch=args.batch, project=RUNS, name=args.split, exist_ok=True,
                patience=args.patience, seed=0, workers=4, degrees=5.0, plots=True, verbose=False)
    best = os.path.join(RUNS, args.split, "weights", "best.pt")
    print(f"[train] {best}")
    if args.split == "all":
        shutil.copy(best, DEPLOY)
        print(f"[train] deployed to {DEPLOY}")


def evaluate(args):
    """Per frame, on whole held-out recordings: is the box found, where it is."""
    from ultralytics import YOLO
    model = YOLO(args.weights)
    res = {}
    for sid in args.sessions:
        lab_dir = os.path.join(DATA, "labels", sid)
        files = sorted(glob.glob(os.path.join(lab_dir, "*.txt")))
        e = dict(frames=0, with_box=0, found=0, wrong_place=0, missed=0, empty=0, false_alarm=0,
                 iou=[], ms=[])
        for lf in files:
            jpg = lf.replace(os.sep + "labels" + os.sep, os.sep + "images" + os.sep)[:-4] + ".jpg"
            im = cv2.imread(jpg)
            H, W = im.shape[:2]
            gt = np.zeros((H, W), np.uint8)
            txt = open(lf).read().split()
            if txt:
                cv2.fillPoly(gt, [(np.array(txt[1:], float).reshape(-1, 2) * [W, H]).astype(np.int32)], 1)
            t0 = time.perf_counter()
            r = model.predict(im, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
            e["ms"].append((time.perf_counter() - t0) * 1000)
            pm = np.zeros((H, W), np.uint8)
            if r.masks is not None and len(r.boxes):
                k = int(r.boxes.conf.argmax())
                cv2.fillPoly(pm, [r.masks.xy[k].astype(np.int32)], 1)
            e["frames"] += 1
            if gt.any():
                e["with_box"] += 1
                if pm.any():
                    iou = (gt & pm).sum() / max((gt | pm).sum(), 1)
                    e["iou"].append(iou)
                    e["found" if iou >= 0.5 else "wrong_place"] += 1
                else:
                    e["missed"] += 1
            else:
                e["empty"] += 1
                e["false_alarm"] += bool(pm.any())
        res[sid] = e
        iou = np.array(e["iou"] or [np.nan])
        print(f"{sid}: {e['frames']} frames; box in {e['with_box']}: found {e['found']} "
              f"(mask IoU median {np.median(iou):.2f}, p5 {np.percentile(iou, 5):.2f}), in the wrong "
              f"place {e['wrong_place']}, missed {e['missed']}; no box in {e['empty']}: false "
              f"alarms {e['false_alarm']}; {np.median(e['ms']):.1f} ms/frame")
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--every", type=int, default=2, help="use every Nth frame")
    b.add_argument("--neg-rate", type=float, default=0.25,
                   help="share of labelled frames that also give a no-box crop")
    sm = sub.add_parser("sam", help="label the 2026-10-28 clips with SAM2 (before build)")
    sm.add_argument("--every", type=int, default=2)
    sm.add_argument("--clips", nargs="*", help="only these clips (default all)")
    t = sub.add_parser("train")
    t.add_argument("--split", choices=("heldout", "all"), default="heldout")
    t.add_argument("--model", default="yolo26n-seg.pt")
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--patience", type=int, default=15)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--batch", type=int, default=16)
    v = sub.add_parser("eval")
    v.add_argument("--weights", required=True)
    v.add_argument("--sessions", nargs="+", default=list(HELDOUT_TEST) + list(NEW_TEST))
    v.add_argument("--conf", type=float, default=0.5)
    v.add_argument("--imgsz", type=int, default=640)
    a = p.parse_args()
    {"build": build, "sam": sam, "train": train, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
