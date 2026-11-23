#!/usr/bin/env python3
"""
FoundationPose tracker for the tibial base plate's FIXTURE: the black
3D-printed block (88.75 x 68.29 x 20 mm) whose pocket takes the plate's stem.

Same architecture as fp_realsense_direct.py (the cube runner), whose pose
gates, recorder and payload schema this reuses, and found the same way: by
colour. The cube is the green thing in view; the fixture is the BLACK thing on
the green mat.

    python fp_realsense_tibial_fixture.py                       # live, the wrist D405 over USB
    python fp_realsense_tibial_fixture.py --serial 260322270850 # pick the camera if two are plugged in
    python fp_realsense_tibial_fixture.py --record-raw          # also keep colour + depth
    python fp_realsense_tibial_fixture.py --replay ../../data/recordings/d405_20261118_145636
    python fp_realsense_tibial_fixture.py --selftest            # no camera, no GPU

Keys live: 'r' record, 'n' re-register, 'q' quit.

What it publishes: the HOLE's pose
----------------------------------
T_cam_obj is the pose of the hole the plate's stem goes into -- the target for
inserting it -- in this frame (stored as T_hole in the pocket file by
perception/make_tibial_fixture_assets.py):
    origin  on the hole's axis, where it meets the block's top face: the
            centre of the round end of the opening (a cylinder of 8.000 mm
            radius; the stem's is 7.500)
    +Z      along the hole's axis, out of it: insert along -Z. The axis is NOT
            the block's vertical: it leans 3.000 deg, its top towards +Y, so
            going straight down would drift ~0.9 mm across the 17 mm
    +Y      from the fins towards the round end
    +X      across the fins (the hole is mirror-symmetric about x = 0)
The plate runner (fp_realsense_tibial_plate.py) publishes T_cam_stem_tip, the
tip of the plate's stem in the same axes: the stem is the same 3-deg cylinder,
so seated the tip lies on this axis 17.00 mm down it with equal axes. To insert:
bring T_cam_stem_tip onto T_cam_obj, then move 17.0 mm along -Z.

The whole block is tracked, not the hole alone: the hole is 26 x 16 mm and the
plate covers it while going in, while the block stays in view. The hole is
placed on the tracked block by the CAD.

Also in the payload, T_cam_plate_seated: where the plate's own CAD frame sits
when seated (the fixture was drawn in the PLATE's CAD frame, so that is the
frame FoundationPose tracks -- origin 22 mm above the top face, at the tray's
centre). The fixture's outline is the same turned 180 deg about Z; only the
off-centre pocket (y = -2.2 to +13.8 mm) breaks that, and the plate's fins only
go in one way, so the pocket decides the pose (pocket_verdict, below). No
symmetry is declared to FoundationPose and `snapped` is always False.

Finding it: black on the green mat
----------------------------------
Measured on data/recordings/d405_20261118_145636 (the right wrist D405, 742
frames: the fixture on the green mat from ~12 to ~60 cm, lit and in the robot's
shadow, leaving the view and coming back), against SAM2 labels of the fixture
in 334 frames and of nothing in 33 (scripts/eval_fixture_detect.py):

  greenness, G - max(R, B), is the cue. The mat reads 12+ (p5) even in the
  robot's deepest shadow -- RGB (0, 38, 25) there, (29, 102, 80) lit. The
  fixture reads 0 (median), 7 (p90), 9 (p99): RGB (14, 20, 14) in shadow, where
  it picks up the mat's green, to (88, 84, 81) lit. Saturation is NOT the cue:
  in shadow the fixture's S is as high as the mat's. Under 10 keeps 99% of the
  fixture's pixels.

  What else is not green: the gripper's fingers and the room beyond the mat
  (one region along the top edge), glare on the glossy mat, and patches of the
  mat in deep shadow whose greenness dips just under 10. detect_fixture takes
  the not-green components and keeps one that is compact (solidity >= 0.85,
  fills >= 60% of its rotated box), does not touch the top edge, is not glare
  (median value <= 110, p90 <= 200), and is clearly less green than the ring
  around it (by >= 8: the fixture 13-19, shadowed mat 3). Glare sometimes
  joins the fixture's far edge, so the cut is retried down a ladder (RUNGS):
  glare (value >= 130) taken out, then openings that break thin necks, then a
  cut along depth edges (live only), then a watershed split for when the
  fixture's far edge touches the fingers at close range.

  Colour only (no depth on that recording, so no size gate): the fixture found
  in 318 of 334 labelled frames (95.2%), its mask's IoU with the label median
  0.96 (p5 0.89), never anything else, nothing found in the 33 frames without
  it. The 16 misses: 11 with the fixture mostly out of view at the bottom edge
  (under 3.7k px), 5 at ~12 cm where it touches the fingers and the watershed
  split did not free it -- the depth-edge rung is for those, untested. ~6 ms
  a frame (median), 38 ms p95.

  Live the size gate also applies: the blob's area against the block's top
  face (6061 mm^2) scaled by (f/z)^2 at the blob's median depth; seen from
  above to 70 deg of tilt the block projects 0.75-1.15x of that.

Registration: few hypotheses, because the fixture lies flat
-----------------------------------------------------------
The mat's normal is measured around the blob (fp_realsense_direct.estimate_up,
the cube's table fit), and the fixture lies flat on it, so only its turn about
the normal is unknown. yaw_hypotheses projects the block at 5 deg steps of that
turn, scores each outline against the blob's (IoU), and registers the best
--fast-hypotheses (6: three turns, each with its 180 deg twin, which has the
same outline). If the mat cannot be fitted, or the short list is rejected, the
next attempt uses FoundationPose's whole grid of rotations facing the camera
(~150, --facing-max), as the plate runner does.

Then, before the pose is believed:
  pocket_verdict   the pose as returned against the pose turned 180 deg about
                   Z: the measured depth over both pockets' footprints, against
                   the depth each predicts (the pocket as a stack of sections,
                   march_pocket). Where one predicts the ~17 mm hole and the
                   other flat top, the right one fits to noise and the wrong one
                   by a hole's depth. Turned when the turned pose fits clearly
                   better (--pocket-ratio and --pocket-margin-mm). Robust to no
                   depth inside the hole: the flat top where the WRONG pose puts
                   the hole decides it on its own.
  assess_pose      the cube's depth gates against the block's convex hull, and
                   the colour gate: >= 70% of the VISIBLE silhouette black
                   (greenness under 12). Over the labelled frames the true
                   outline read >= 96% black in 99% of them; a pose slid onto the
                   mat reads near 0. The ring-relief gate is off: across an
                   89 mm block seen at a slant the ring's near side is nearer
                   than the block's centre and its far side farther, so it reads
                   the tilt, not the step (the plate runner's reason). What it is
                   for -- a pose lying in a same-coloured surface -- the colour
                   gate does here: the surface is green.
  on the blob      the pose's outline must overlap the detected blob (IoU >=
                   --min-blob-iou).
  top side up      its +Z must not point away from the camera (--facing-max),
                   registered or tracked: a box fits its outline upside down,
                   and with the plate seated in it nothing else tells (seen on
                   d405_20261103_154201).
  lying flat       its +Z within --max-tilt of the mat's normal, when measured.

Tracking
--------
track_one() every frame, the same depth and colour gates every frame -- the
colour gate is the per-frame identity check, and it ignores pixels with
something in front of them (the gripper, the plate being placed), as the
depth gates do. A frame failing because the pose is OFF the fixture (depth
disagrees, or not black) puts the tracker back on the last good pose
(--no-reanchor to stop that); --lost-after bad frames in a row and it searches
again. Every --pocket-every frames pocket_verdict runs on the tracked pose and,
after --pocket-votes in a row, turns it (8-24 ms a check, 60 to 15 cm). It has
to: a tracked pose turned 180 deg passes every other gate. While anything
covers the hole -- the plate's stem coming down into it -- it makes no call
and the pose is kept as it is: a plugged hole reads as flat top, which is what
the turned pose predicts, and before that rule the check turned the fixture
7 times in one approach on the robot (2026-11-18). The HUD then says "hole
covered: which-way-round held", and the payload's pocket.held is true.

NOT tuned yet: every depth threshold, the pocket check and the size gate. The
recording has colour only, so registration, the pocket check and tracking have
only run on synthetic frames (synthetic_frame: the measured colours, the CAD's
depth). That checks the wiring, not the thresholds: in the container, four
poses at 25-50 cm and 40-60 deg of tilt registered from the 6 lying-flat
hypotheses in 0.17 s (2.3 s from the 150 of the facing grid) to within 1.1 mm
and 0.6 deg, the right way round every time; tracked through 15 frames of 3 mm
and 1 deg each to within 1.2 mm and 0.7 deg; and forced 180 deg round, the
pocket check said turn every time. Record with depth -- record_d405.py --depth,
or this runner's --record-raw -- and replay before trusting it on the robot.
"""

import json
import os
import re
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp_realsense_direct as fp
from fp_realsense_direct import (ROOT, make_T, fill_holes, assess_pose, estimate_up,
                                 draw_projected_axes, put, Recorder)
# The generic convex-hull Shape builder lives in the screw runner, where it was
# first needed; it is object-agnostic.
from fp_realsense_screw import hull_shape, describe
# Overwrites FoundationPose's pose_last (undoing its mesh centring), so a pose
# found the wrong way round can be turned before tracking goes on from it.
from fp_realsense_liner_fixture import apply_pose
# Keeps the registration rotations whose +Z faces the camera.
from fp_realsense_tibial_plate import prune_hypotheses

DEFAULT_MESH = f"{ROOT}/perception/assets/tibial_fixture.ply"
DEFAULT_POCKET = f"{ROOT}/perception/assets/tibial_fixture_pocket.npz"
TARGET = "tibial_fixture"

# 180 deg about the CAD Z axis. The block is centred on x = y = 0, so this maps
# it onto itself -- all but the pocket.
TURN = np.diag([-1.0, -1.0, 1.0, 1.0])

# The detector's ladder, tried in order until a candidate passes every gate:
# (take out glare, opening radius px, watershed split px, cut along depth edges).
# The first rung finds the fixture in 301 of the 318 labelled frames it is found
# in; the glare cut and the openings 17 more (glare joined to its far edge);
# the splits free it from the fingers at close range (1 frame, colour only).
RUNGS = ((False, 2, 0, False), (True, 2, 0, False), (True, 6, 0, False),
         (True, 14, 0, False), (False, 2, 0, True), (True, 6, 0, True),
         (False, 2, 25, False), (False, 2, 40, False))


# ==============================================================================
# Colour: black against the green mat
# ==============================================================================

def greenness(rgb):
    """G - max(R, B), int16 -- RGB channel order. The mat 12+ (p5), the fixture 0 (median)."""
    c = np.asarray(rgb).astype(np.int16)
    return c[..., 1] - np.maximum(c[..., 0], c[..., 2])


def black_mask(rgb, dom_max, v_max=256):
    """Not green (greenness under dom_max), and optionally darker than v_max. uint8 0/255."""
    m = greenness(rgb) < dom_max
    if v_max < 256:
        m &= np.asarray(rgb).max(axis=2) < v_max
    return m.astype(np.uint8) * 255


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def depth_edges(depth_m, cfg):
    """Pixels within 2 px of a depth step bigger than --depth-cut-mm, both sides measured."""
    d = depth_m.astype(np.float32)
    valid = (d > cfg.z_min) & (d < cfg.z_max)
    k = np.ones((5, 5), np.uint8)
    hi = cv2.dilate(np.where(valid, d, 0.0).astype(np.float32), k)
    lo = cv2.erode(np.where(valid, d, 1e3).astype(np.float32), k)
    return valid & (hi - lo > cfg.depth_cut_mm / 1000.0)


# ==============================================================================
# Geometry
# ==============================================================================

class FixtureGeometry:
    """
    What the gates and checks need of the fixture, in its CAD frame (metres):
      dims, centre      the block's extents and centre (0, 0, -32 mm)
      corners           its 8 corners; top_area its top face (m^2)
      hull              the convex Shape the cube's depth gates use (the block)
      pocket            the stack of sections from make_tibial_fixture_assets.py:
                        z levels, inside[k, iy, ix], grid origin and step
      pocket_loop       the pocket's outline on the top face, (N, 3)
      T_hole            the hole's frame (what is published), 4x4; hole_radius
    """

    def __init__(self, mesh, pocket_path=DEFAULT_POCKET, hull_planes=64):
        V = np.asarray(mesh.vertices, float)
        lo, hi = V.min(0), V.max(0)
        self.lo, self.hi = lo, hi
        self.dims, self.centre = hi - lo, (lo + hi) / 2
        self.z_top = float(hi[2])
        self.corners = np.array([[x, y, z] for x in (lo[0], hi[0])
                                 for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        self.top_area = float(self.dims[0] * self.dims[1])
        self.hull = hull_shape(V, hull_planes)
        P = np.load(pocket_path)
        self.pz, self.pin = np.asarray(P["z"], float), np.asarray(P["inside"], bool)
        self.porigin, self.pstep = float(P["origin"]), float(P["step"])
        assert abs(float(P["z_top"]) - self.z_top) < 1e-6, "pocket stack is for another mesh"
        cnts = cv2.findContours(self.pin[0].astype(np.uint8), cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_NONE)[0]
        c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
        self.pocket_loop = np.column_stack([self.porigin + c * self.pstep,
                                            np.full(len(c), self.z_top)])
        if "T_hole" not in P:
            raise SystemExit(f"{pocket_path} has no hole frame: rebuild it with "
                             f"perception/make_tibial_fixture_assets.py")
        self.T_hole = np.asarray(P["T_hole"], float)
        self.hole_radius = float(P["hole_radius"])

    def describe(self):
        ys = self.pocket_loop[:, 1]
        o = self.T_hole[:3, 3] * 1000
        return (f"block {np.round(self.dims * 1000, 1)} mm, top face at z = "
                f"{self.z_top * 1000:.0f} mm; pocket {(self.z_top - self.pz[-1]) * 1000:.1f} mm "
                f"deep, y {ys.min() * 1000:.1f} to {ys.max() * 1000:.1f} mm; hole axis at "
                f"({o[0]:.1f}, {o[1]:.1f}) mm, leaning "
                f"{np.degrees(np.arccos(self.T_hole[2, 2])):.2f} deg")


def march_pocket(o, d, z_top, zs, inside, origin, step):
    """
    Where rays meet the top face or, through the pocket's opening, its walls or
    floor. o, d (N, 3) in the object frame; returns the ray parameter s (the
    camera depth when d's camera-z is 1), NaN for rays not going down. The
    pocket is the stack of sections zs / inside (make_tibial_fixture_assets.py);
    a ray that leaves the hole between two sections meets the wall midway (on
    the CAD, rays at up to 45 deg into the hole land within 1 mm of the mesh's
    ray cast for 97.7%; the rest graze the rim).
    """
    o, d = np.asarray(o, float), np.asarray(d, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        s_top = (z_top - o[:, 2]) / d[:, 2]
    down = (d[:, 2] < -1e-9) & (s_top > 0)
    s, prev = s_top.copy(), s_top.copy()
    alive = down.copy()
    n = inside.shape[1]
    for k, zk in enumerate(zs):
        if not alive.any():
            break
        with np.errstate(divide="ignore", invalid="ignore"):
            sk = (zk - o[:, 2]) / d[:, 2]
        p = o + np.nan_to_num(sk)[:, None] * d
        ix = np.round((p[:, 0] - origin) / step).astype(np.int64)
        iy = np.round((p[:, 1] - origin) / step).astype(np.int64)
        inb = alive & (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        hole = np.zeros(len(o), bool)
        hole[inb] = inside[k, iy[inb], ix[inb]]
        stop = alive & ~hole
        s[stop] = s_top[stop] if k == 0 else 0.5 * (prev[stop] + sk[stop])
        alive &= hole
        prev = sk
    if alive.any():
        s[alive] = ((zs[-1] - o[:, 2]) / d[:, 2])[alive]
    s[~down] = np.nan
    return s


def fixture_depth(K, T, geom, us, vs, pocket=True):
    """Depth of the fixture's top face -- pocket included, or with pocket=False
    the plane of the top face as if there were none -- at these pixels; NaN
    where the ray does not land on the top face."""
    dcam = (np.linalg.inv(K) @ np.stack([us, vs, np.ones_like(us)], 0).astype(float)).T
    R, t = T[:3, :3], T[:3, 3]
    o = np.broadcast_to(-R.T @ t, dcam.shape)
    d = dcam @ R                                     # camera rays in the object frame
    with np.errstate(divide="ignore", invalid="ignore"):
        s_top = (geom.z_top - o[:, 2]) / d[:, 2]
        p = o + s_top[:, None] * d
    if pocket:
        s = march_pocket(o, d, geom.z_top, geom.pz, geom.pin, geom.porigin, geom.pstep)
    else:
        s = np.where((d[:, 2] < -1e-9) & (s_top > 0), s_top, np.nan)
    off = ((p[:, 0] < geom.lo[0]) | (p[:, 0] > geom.hi[0])
           | (p[:, 1] < geom.lo[1]) | (p[:, 1] > geom.hi[1]))
    s[off] = np.nan
    return s


def project(K, T, P):
    """(N, 3) object points -> (N, 2) pixels and their camera depths."""
    C = (T[:3, :3] @ np.asarray(P, float).T + T[:3, 3:4]).T
    return (C @ K.T)[:, :2] / C[:, 2:3], C[:, 2]


def outline_mask(K, T, geom, W, H):
    """The block's silhouette under T as a full-frame bool mask."""
    m = np.zeros((H, W), bool)
    sil = geom.hull.silhouette(K, T, W, H)
    if sil is not None and sil[0].size:
        roi, x0, y0, _ = sil
        m[y0:y0 + roi.shape[0], x0:x0 + roi.shape[1]] = roi > 0
    return m


# ==============================================================================
# Detection
# ==============================================================================

def _components(raw, split):
    """Connected components, or watershed regions split at necks narrower than 2 x split px."""
    if not split:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
        return labels, stats[:, cv2.CC_STAT_AREA]
    dist = cv2.distanceTransform(raw, cv2.DIST_L2, 5)
    core = (dist > split).astype(np.uint8)
    _, mk = cv2.connectedComponents(core)
    mk = mk.astype(np.int32) + 1                        # 1 = background
    mk[(raw > 0) & (core == 0)] = 0                     # to be flooded
    ws = cv2.watershed(cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR), mk)
    labels = np.where((raw > 0) & (ws > 1), ws - 1, 0).astype(np.int32)
    return labels, np.bincount(labels.ravel())


def detect_fixture(rgb, depth_m, K, geom, cfg, avoid=()):
    """
    SEARCH-stage detector, the cube runner's contract: (mask uint8 or None,
    info) -- one region, holes filled, and info["reason"] saying why not.
    `depth_m` may be None (a colour-only --replay): no size gate, no depth cut.
    `avoid` is (u, v, radius_px) circles where a registration was recently
    rejected.
    """
    H, W = rgb.shape[:2]
    info = dict(reason="no dark region", area=0, level=-1, z=0.0, depth_frac=0.0,
                area_ratio=0.0, solidity=0.0, fill=0.0, contrast=0.0, border=False)
    g = greenness(rgb)
    V = np.asarray(rgb).max(axis=2)
    f = 0.5 * (K[0, 0] + K[1, 1])
    cut = None
    if depth_m is not None and cfg.depth_cut_mm > 0:
        cut = depth_edges(depth_m, cfg)
    ring_k = disk(cfg.contrast_ring)

    for level, (glare, open_r, split, use_cut) in enumerate(RUNGS):
        if use_cut and cut is None:
            continue
        raw = ((g < cfg.dark_dom) & (V < (cfg.glare_v if glare else 256))).astype(np.uint8) * 255
        if use_cut:
            raw[cut] = 0
        raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, disk(2))
        if open_r >= 8:                     # big openings at half resolution: 4x cheaper
            small = cv2.resize(raw, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
            small = cv2.morphologyEx(small, cv2.MORPH_OPEN, disk(open_r // 2))
            raw &= cv2.resize(small, (W, H), interpolation=cv2.INTER_NEAREST)
        else:
            raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, disk(open_r))
        labels, areas = _components(raw, split)
        if len(areas) <= 1:
            continue
        for idx in 1 + np.argsort(-areas[1:])[:cfg.max_candidates]:
            area = int(areas[idx])
            info.update(area=area, level=level)
            if area < cfg.min_area:
                info["reason"] = f"dark region too small ({area} px < {cfg.min_area})"
                break                                    # the rest are smaller still
            comp = (labels == idx).astype(np.uint8) * 255
            cnt = max(cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
                      key=cv2.contourArea)
            pts = cnt.reshape(-1, 2)
            if (pts[:, 1] <= 1).mean() > cfg.max_top:
                info["reason"] = "touches the top edge (the gripper, or the room beyond the mat)"
                continue
            info["border"] = bool((pts[:, 0] <= 1).any() or (pts[:, 0] >= W - 2).any()
                                  or (pts[:, 1] >= H - 2).any())
            hull_a = cv2.contourArea(cv2.convexHull(cnt))
            info["solidity"] = area / max(hull_a, 1.0)
            if info["solidity"] < cfg.solidity_min:
                info["reason"] = f"ragged (solidity {info['solidity']:.2f} < {cfg.solidity_min:g})"
                continue
            _, (rw, rh), _ = cv2.minAreaRect(cnt)
            info["fill"] = area / max(rw * rh, 1.0)
            if info["fill"] < cfg.fill_min:
                info["reason"] = f"not box-like (fills {info['fill']:.0%} of its rotated box)"
                continue
            sel = comp > 0
            v_med, v_90 = float(np.median(V[sel])), float(np.percentile(V[sel], 90))
            if v_med > cfg.max_median_v or v_90 > cfg.max_p90_v:
                info["reason"] = f"glare, not black (value median {v_med:.0f}, p90 {v_90:.0f})"
                continue
            ring = (cv2.dilate(comp, ring_k) > 0) & ~sel
            if ring.sum() >= 50:
                info["contrast"] = float(np.median(g[ring]) - np.median(g[sel]))
                if info["contrast"] < cfg.min_green_contrast:
                    info["reason"] = (f"mat in shadow, not the fixture (only {info['contrast']:.0f} "
                                      f"less green than around it)")
                    continue
            ys, xs = np.nonzero(sel)
            cx, cy = float(xs.mean()), float(ys.mean())
            if any((cx - au) ** 2 + (cy - av) ** 2 < ar ** 2 for au, av, ar in avoid):
                info["reason"] = "recently rejected here"
                continue
            mask = fill_holes(comp)
            if depth_m is not None:
                d = depth_m[mask > 0]
                good = (d > cfg.z_min) & (d < cfg.z_max)
                info["depth_frac"] = float(good.mean()) if d.size else 0.0
                if info["depth_frac"] < cfg.min_depth_frac:
                    info["reason"] = f"no depth on the region ({info['depth_frac']:.0%})"
                    continue
                z = float(np.median(d[good]))
                info["z"] = z
                info["area_ratio"] = int((mask > 0).sum()) / (geom.top_area * (f / z) ** 2)
                if not (cfg.area_lo <= info["area_ratio"] <= cfg.area_hi):
                    info["reason"] = (f"wrong size for {z * 100:.0f} cm "
                                      f"({info['area_ratio']:.2f}x the top face)")
                    continue
            info["reason"] = "ok"
            return mask, info
    return None, info


# ==============================================================================
# Registration
# ==============================================================================

def mat_up(depth_m, K, mask, cfg):
    """The mat's normal around the blob (towards the camera), or None."""
    m = (mask > 0).astype(np.uint8) * 255
    d = depth_m[m > 0]
    d = d[(d > cfg.z_min) & (d < cfg.z_max)]
    if d.size < 20:
        return None, dict(ok=False, reason="no depth on the blob")
    ys, xs = np.nonzero(m)
    c = np.linalg.inv(K) @ np.array([xs.mean(), ys.mean(), 1.0]) * float(np.median(d))
    # The visible surface's median point is the top face or a side: 0-20 mm up.
    up, info = estimate_up(depth_m, K, m, cfg, cube_centre=c, height_range=(-0.005, 0.035))
    return (up if info["ok"] else None), info


def yaw_hypotheses(mask, depth_m, K, geom, up, k, step_deg=5.0, sep_deg=25.0):
    """
    Registration rotations for a fixture lying flat: +Z along the mat's normal,
    turned about it at step_deg; each turn's projected block outline is scored
    against the blob's (IoU, both convex hulls, centroids aligned unless the blob
    touches the frame edge), and the best k turns at least sep_deg apart are
    returned -- ((k, 4, 4), their IoUs), or None. A turn and its 180 deg twin
    have the same outline, so they come in pairs; FoundationPose and then
    pocket_verdict choose between them.
    """
    H, W = mask.shape[:2]
    cnts = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE)[0]
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    blob = cv2.convexHull(cnt).astype(np.float32)
    a_blob = cv2.contourArea(blob)
    x, y, w, h = cv2.boundingRect(cnt)
    edge = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
    d = depth_m[mask > 0]
    d = d[(d > 0.03) & (d < 2.0)]
    if d.size < 20 or a_blob < 1:
        return None
    # FoundationPose's own guess for the centre: the box centre's ray, median depth.
    P0 = np.linalg.inv(K) @ np.array([x + w / 2.0, y + h / 2.0, 1.0]) * float(np.median(d))
    mb = cv2.moments(blob)
    c_blob = np.array([mb["m10"], mb["m01"]]) / mb["m00"]
    up = np.asarray(up, float) / np.linalg.norm(up)
    e1 = np.cross(up, [1.0, 0.0, 0.0])
    if np.linalg.norm(e1) < 0.3:
        e1 = np.cross(up, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    frame = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    yaws = np.deg2rad(np.arange(0.0, 360.0, step_deg))
    Rs, ious = [], []
    for psi in yaws:
        xa = np.cos(psi) * e1 + np.sin(psi) * e2
        R = np.column_stack([xa, np.cross(up, xa), up])
        Rs.append(R)
        C = (R @ geom.corners.T).T + (P0 - R @ geom.centre)
        if (C[:, 2] <= 0.01).any():
            ious.append(0.0)
            continue
        uv = ((C @ K.T)[:, :2] / C[:, 2:3]).astype(np.float32)
        hull = cv2.convexHull(uv)
        if edge:
            _, hull = cv2.intersectConvexConvex(hull, frame)
            if hull is None or len(hull) < 3:
                ious.append(0.0)
                continue
        else:
            mh = cv2.moments(hull)
            hull = (hull.reshape(-1, 2) - [mh["m10"] / mh["m00"], mh["m01"] / mh["m00"]]
                    + c_blob).astype(np.float32)
        inter, _ = cv2.intersectConvexConvex(hull.reshape(-1, 1, 2), blob)
        a = cv2.contourArea(hull.reshape(-1, 1, 2))
        ious.append(float(inter / max(a + a_blob - inter, 1e-6)))
    ious = np.array(ious)
    pick = []
    for i in np.argsort(-ious):
        if len(pick) >= k:
            break
        if all(abs((np.degrees(yaws[i] - yaws[j]) + 180) % 360 - 180) >= sep_deg for j in pick):
            pick.append(i)
    out = np.tile(np.eye(4), (len(pick), 1, 1))
    out[:, :3, :3] = np.array([Rs[i] for i in pick])
    return out, ious[pick]


def pocket_verdict(T, K, depth_m, geom, cfg):
    """
    Which way round: the pose as it is, or turned 180 deg about Z (TURN), which
    fits the block's outline exactly as well. Returns (turn, as_is_mm,
    turned_mm, n_px, covered) with turn True / False, or None when it cannot be
    called: too little depth, or the hole COVERED -- `covered` is the fraction
    of the pixels over the two pockets with something more than
    --pocket-front-mm in front of the top face.

    That last rule is what keeps the pose while the plate goes in. A stem over
    or in the hole fills the hole's pixels with depth at or above the top face
    -- what the turned pose predicts there -- so the turned pose fits better
    and, unchecked, the check turned the fixture 180 deg every time the plate
    came down (2026-11-18, 7 turns in one approach). So beyond
    --pocket-max-covered the check makes no call and the caller keeps the pose
    it has: FoundationPose's tracking cannot turn the block 180 deg by itself,
    so a pose found the right way round while the hole was in view stays so.
    Below it, the pixels with something in front are left out.

    The pixels are those over either pose's pocket (padded) where the two
    predict depths more than --pocket-informative-mm apart: one predicts the
    hole, the other flat top. Each pose is scored by the median of |measured -
    predicted| (clipped at --pocket-clip-mm) there, after the best of a few
    shifts along its Y (+-pocket_shift_mm; a pose FoundationPose refined the
    wrong way round may have slid towards the hole). The scale needs no noise
    threshold, and a ratio keeps its meaning across range (the liner's
    flip_verdict, which learned both on the robot). No depth inside the hole --
    the D405 often cannot see into it -- leaves the flat top where the wrong
    pose puts the hole, which decides it alone.
    """
    nan = float("nan")
    H, W = depth_m.shape[:2]
    Tt = T @ TURN
    uv = []
    for TT in (T, Tt):
        p, z = project(K, TT, geom.pocket_loop)
        if (z <= 0.01).any():
            return None, nan, nan, 0, nan
        uv.append(p)
    uv = np.vstack(uv)
    pad = cfg.pocket_pad_mm / 1000.0 * K[0, 0] / max(T[2, 3], 0.05)
    x0, y0 = np.floor(uv.min(0) - pad).astype(int)
    x1, y1 = np.ceil(uv.max(0) + pad).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None, nan, nan, 0, nan
    stride = max(1, int(np.sqrt((x1 - x0) * (y1 - y0) / cfg.pocket_max_px)))
    vv, uu = np.mgrid[y0:y1:stride, x0:x1:stride]
    uu, vv = uu.ravel().astype(float), vv.ravel().astype(float)
    z = depth_m[vv.astype(int), uu.astype(int)]
    ok = (z > cfg.z_min) & (z < cfg.z_max)
    uu, vv, z = uu[ok], vv[ok], z[ok]
    if len(z) < cfg.pocket_min_px:
        return None, nan, nan, int(len(z)), nan
    # Something in front of the top face over the pockets: the stem, the plate,
    # the fingers. The top face's plane is the same for both poses.
    flat = fixture_depth(K, T, geom, uu, vv, pocket=False)
    on = np.isfinite(flat)
    front = on & (z < flat - cfg.pocket_front_mm / 1000)
    covered = float(front.sum() / max(on.sum(), 1))
    if covered > cfg.pocket_max_covered:
        return None, nan, nan, 0, covered
    uu, vv, z = uu[~front], vv[~front], z[~front]
    pa, pb = fixture_depth(K, T, geom, uu, vv), fixture_depth(K, Tt, geom, uu, vv)
    tells = np.isfinite(pa) & np.isfinite(pb) & (np.abs(pa - pb) > cfg.pocket_informative_mm / 1000)
    n = int(tells.sum())
    if n < cfg.pocket_min_px:
        return None, nan, nan, n, covered
    uu, vv, z = uu[tells], vv[tells], z[tells]
    clip = cfg.pocket_clip_mm / 1000

    def score(TT):
        best = np.inf
        for dy in (-cfg.pocket_shift_mm, 0.0, cfg.pocket_shift_mm):
            p = fixture_depth(K, TT @ make_T(np.eye(3), [0.0, dy / 1000, 0.0]), geom, uu, vv)
            r = np.where(np.isfinite(p), np.minimum(np.abs(z - p), clip), clip)
            best = min(best, float(np.median(r)))
        return best

    a, b = score(T), score(Tt)
    turn = b < cfg.pocket_ratio * a and a - b > cfg.pocket_margin_mm / 1000
    return bool(turn), a * 1000, b * 1000, n, covered


def pocket_covered(pocket, cfg):
    """Whether pocket_verdict made no call because the hole was covered."""
    return bool(np.isfinite(pocket[4]) and pocket[4] > cfg.pocket_max_covered)


def pocket_text(pocket, cfg, as_is="as tracked"):
    """pocket_verdict's result for the HUD and the log."""
    turn, a, b, _, cov = pocket
    if turn is None:
        return (f"hole covered ({cov:.0%}): which-way-round held" if pocket_covered(pocket, cfg)
                else "pocket: too little depth to tell")
    return f"pocket {a:.1f} mm {as_is}, {b:.1f} turned"


def check_pose(T, K, depth_m, rgb, geom, cfg, black, mask=None, up=None):
    """
    The gates for a pose, registered or tracked: its top must face the camera,
    then assess_pose, then (registered) on the blob and lying flat.

    The first is there because the block fits its own outline upside down too,
    and with its top hidden -- the plate seated in it -- nothing else tells
    them apart: on d405_20261103_154201, seen at a shallow angle with the
    mat's normal not measurable in the clutter, a registration came back
    upside down (the hole on the bottom face) and passed every other gate. A
    fixture on a table always shows the camera its top side, so +Z must not
    point away from the camera: camera-z component at most --facing-max.
    """
    q = assess_pose(T, K, depth_m, rgb, geom.dims / 2, cfg, shape=geom.hull,
                    appearance=black, appearance_label="black", object_label="fixture")
    if T[2, 2] > cfg.facing_max:
        q.update(ok=False, reason=f"upside down (its top faces away from the camera: "
                                  f"{T[2, 2]:+.2f} > {cfg.facing_max:+.2f})")
    q["blob_iou"], q["tilt"] = float("nan"), float("nan")
    if mask is not None:
        H, W = mask.shape[:2]
        sil, blob = outline_mask(K, T, geom, W, H), mask > 0
        q["blob_iou"] = float((sil & blob).sum() / max((sil | blob).sum(), 1))
    if up is not None:
        q["tilt"] = float(np.degrees(np.arccos(np.clip(T[:3, 2] @ up, -1.0, 1.0))))
    if q["ok"] and q["blob_iou"] < cfg.min_blob_iou:
        q.update(ok=False, reason=f"off the detected fixture (outline IoU {q['blob_iou']:.2f})")
    elif q["ok"] and q["tilt"] > cfg.max_tilt:
        q.update(ok=False, reason=f"not lying flat ({q['tilt']:.0f} deg from the mat's normal)")
    return q


def register_fixture(estimator, grid, rgb, depth_m, depth_fp, K, mask, geom, cfg, black,
                     fast=True):
    """
    One registration attempt. Returns a dict: ok, T, reason, q, pocket
    (turn, as_is_mm, turned_mm, n_px), turned, up_info, n_hyp, fast, seconds.
    `grid` is the facing grid as prune_hypotheses left it; the estimator's
    rot_grid is put back to it whatever happens.
    """
    t0 = time.perf_counter()
    up, up_info = mat_up(depth_m, K, mask, cfg)
    sel = None
    if fast and cfg.fast_hypotheses > 0 and up is not None:
        sel = yaw_hypotheses(mask, depth_m, K, geom, up, cfg.fast_hypotheses, cfg.yaw_step)
    try:
        if sel is not None:
            import torch
            estimator.rot_grid = torch.as_tensor(sel[0], device=grid.device, dtype=grid.dtype)
        n_hyp = len(estimator.rot_grid)
        T = estimator.register(K=K, rgb=rgb, depth=depth_fp, ob_mask=(mask > 0),
                               iteration=cfg.reg_iters)
    finally:
        estimator.rot_grid = grid
    pocket, turned = (None, float("nan"), float("nan"), 0, float("nan")), False
    if not cfg.no_pocket:
        pocket = pocket_verdict(T, K, depth_m, geom, cfg)
        if pocket[0]:
            T, turned = T @ TURN, True
            apply_pose(estimator, T)
    q = check_pose(T, K, depth_m, rgb, geom, cfg, black, mask, up)
    if not q["ok"]:
        estimator.pose_last = None
    return dict(ok=q["ok"], T=T, reason=q["reason"], q=q, pocket=pocket, turned=turned,
                up_info=up_info, n_hyp=n_hyp, fast=sel is not None,
                seconds=time.perf_counter() - t0)


def track_fixture(estimator, rgb, depth_m, depth_fp, K, geom, cfg, black):
    """
    One tracked frame: (T, q, wrong). wrong=True when the evidence says the pose
    is on something else -- not merely hidden -- so the caller should put the
    tracker back on its last good pose rather than refine from this one.
    """
    T = estimator.track_one(rgb=rgb, depth=depth_fp, K=K, iteration=cfg.fp_iters)
    q = check_pose(T, K, depth_m, rgb, geom, cfg, black)
    wrong = not q["ok"] and q["reason"].startswith(("depth disagrees", "not black", "upside down"))
    return T, q, wrong


# ==============================================================================
# Drawing
# ==============================================================================

def draw_fixture(img, K, T, geom, colour):
    """The block's 12 edges and the pocket's outline."""
    uv, z = project(K, T, geom.corners)
    if np.any(z <= 0.01):
        return
    uv = np.round(uv).astype(np.int32)
    for i in range(8):
        for j in range(i + 1, 8):
            if np.count_nonzero(geom.corners[i] != geom.corners[j]) == 1:
                cv2.line(img, tuple(uv[i]), tuple(uv[j]), colour, 2, cv2.LINE_AA)
    p, z = project(K, T, geom.pocket_loop)
    if np.all(z > 0.01):
        cv2.polylines(img, [np.round(p).astype(np.int32)], True, colour, 1, cv2.LINE_AA)


def draw_hole(img, K, T_cam_hole, geom, depth=0.017):
    """The published pose: the hole's round end and its axis down into it
    (yellow), and its X/Y/Z axes from the opening's centre."""
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    P = np.column_stack([geom.hole_radius * np.cos(a), geom.hole_radius * np.sin(a), np.zeros_like(a)])
    p, z = project(K, T_cam_hole, np.vstack([P, [[0, 0, 0], [0, 0, -depth]]]))
    if np.any(z <= 0.01):
        return
    p = np.round(p).astype(np.int32)
    cv2.polylines(img, [p[:-2]], True, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.line(img, tuple(p[-2]), tuple(p[-1]), (0, 255, 255), 2, cv2.LINE_AA)
    draw_projected_axes(img, K, T_cam_hole, 0.025)
    cv2.circle(img, tuple(p[-2]), 3, (0, 255, 255), -1, cv2.LINE_AA)


# ==============================================================================
# CLI
# ==============================================================================

def build_parser():
    """The cube runner's parser with the fixture's asset and gates as defaults."""
    p = fp.build_parser()
    p.description = __doc__
    p.set_defaults(
        mesh=DEFAULT_MESH,
        symmetry="",          # none: the pocket breaks the block's symmetry
        max_px=2500,          # the hull depth model costs planes x pixels per frame
        min_area=1200,        # px; the fixture's top face is ~1200 px at 1 m
        # Ring relief off: across an 89 mm block at a slant it reads the tilt;
        # the colour gate does its job here (see the docstring).
        min_relief=-np.inf,
        # Black (greenness under --black-dom) over the visible silhouette. On the
        # labelled frames the true outline read >= 96% in 99%, the mat ~0%.
        min_green=0.70,
        # Blob area / (top face area x (f/z)^2): 0.75-1.15 for a whole block seen
        # from above to 70 deg; less when cut by the frame edge.
        area_lo=0.35, area_hi=1.6,
    )
    for a in p._actions:
        if a.dest == "mesh":
            a.help = "fixture mesh, metres, CAD frame (perception/make_tibial_fixture_assets.py)"
        elif a.dest == "symmetry":
            a.help = "optional symmetry file; the fixture has none, and none is the default"
        elif a.dest == "no_symmetry":
            a.help = "ignored: the fixture declares no symmetry anyway"
        elif a.dest == "area_lo":
            a.help = "x the fixture's top face area at the blob's depth"
        elif a.dest == "min_green":
            a.help = "black (see --black-dom) fraction of the fixture's VISIBLE silhouette"
        elif a.dest in ("hue_lo", "hue_hi", "green_dom", "morph", "reject_border"):
            a.help = "unused here (the cube's green detector)"

    p.add_argument('--pocket', default=DEFAULT_POCKET,
                   help="the pocket's section stack (perception/make_tibial_fixture_assets.py)")
    p.add_argument('--serial', default=None,
                   help="RealSense serial number to open (default: the first camera found)")

    g = p.add_argument_group("fixture: detection (black on the green mat)")
    g.add_argument('--dark-dom', type=int, default=10,
                   help="a pixel is not-green when G - max(R, B) is under this. Keeps 99%% "
                        "of the fixture's pixels; the mat reads 12+ even in deep shadow")
    g.add_argument('--black-dom', type=int, default=12,
                   help="the same, for the colour gate on a pose (--min-green)")
    g.add_argument('--glare-v', type=int, default=130,
                   help="on the glare rungs, pixels this bright are taken out")
    g.add_argument('--max-candidates', type=int, default=6, help="largest N regions tried per rung")
    g.add_argument('--max-top', type=float, default=0.05,
                   help="largest fraction of a region's outline on the top image edge")
    g.add_argument('--solidity-min', type=float, default=0.85,
                   help="area / convex hull area (the fixture: 0.96 median)")
    g.add_argument('--fill-min', type=float, default=0.60,
                   help="area / rotated bounding box area (the fixture: 0.81 median)")
    g.add_argument('--max-median-v', type=int, default=110,
                   help="median value; glare on the mat is brighter (the fixture: <= 76)")
    g.add_argument('--max-p90-v', type=int, default=200, help="p90 value; glare's cores saturate")
    g.add_argument('--min-green-contrast', type=float, default=8.0,
                   help="median greenness of the ring around a region minus its own (the "
                        "fixture 13-19, shadowed mat ~3)")
    g.add_argument('--contrast-ring', type=int, default=12, help="px, that ring's width")
    g.add_argument('--depth-cut-mm', type=float, default=15.0,
                   help="depth steps bigger than this split regions on the depth-cut rungs "
                        "(live only); 0 disables")
    g.add_argument('--reject-memory', type=float, default=3.0,
                   help="s a rejected registration's location is skipped by the detector")

    g = p.add_argument_group("fixture: registration")
    g.add_argument('--facing-max', type=float, default=0.05,
                   help="+Z's camera-z component at most this (negative = towards the camera): "
                        "the fallback grid keeps only such rotations, and a pose beyond it is "
                        "upside down and rejected (check_pose). 0.3 let an upside-down "
                        "registration through at a shallow view")
    g.add_argument('--all-hypotheses', action='store_true',
                   help="the fallback grid is FoundationPose's whole one, upside down included")
    g.add_argument('--fast-hypotheses', type=int, default=6,
                   help="register with this many rotations lying flat on the mat, turned to "
                        "fit the blob's outline (yaw_hypotheses); after a rejected attempt the "
                        "next uses the facing grid. 0 = always the facing grid")
    g.add_argument('--yaw-step', type=float, default=5.0, help="deg between the turns tried")
    g.add_argument('--min-blob-iou', type=float, default=0.60,
                   help="the registered outline's IoU with the detected region")
    g.add_argument('--max-tilt', type=float, default=25.0,
                   help="deg the registered +Z may be from the mat's normal, when measured")

    g = p.add_argument_group("fixture: which way round (pocket_verdict)")
    g.add_argument('--no-pocket', action='store_true', help="never check or turn the pose")
    g.add_argument('--pocket-every', type=int, default=10, help="check every N tracked frames")
    g.add_argument('--pocket-votes', type=int, default=2,
                   help="consecutive checks preferring the turned pose before it is turned")
    g.add_argument('--pocket-ratio', type=float, default=0.6,
                   help="turned when its residual is under this x the pose's...")
    g.add_argument('--pocket-margin-mm', type=float, default=1.5, help="...and smaller by this")
    g.add_argument('--pocket-informative-mm', type=float, default=4.0,
                   help="pixels where the two poses' depths differ by more than this decide")
    g.add_argument('--pocket-clip-mm', type=float, default=20.0, help="residuals clipped at this")
    g.add_argument('--pocket-shift-mm', type=float, default=4.0,
                   help="each pose is also tried shifted this far along its Y, both ways")
    g.add_argument('--pocket-pad-mm', type=float, default=4.0, help="around the pockets' outlines")
    g.add_argument('--pocket-min-px', type=int, default=30, help="fewer deciding pixels: no call")
    g.add_argument('--pocket-max-px', type=int, default=2500, help="pixels sampled at most")
    g.add_argument('--pocket-front-mm', type=float, default=4.0,
                   help="a pixel this much in front of the top face has something over the "
                        "hole (the stem, the plate, the fingers)")
    g.add_argument('--pocket-max-covered', type=float, default=0.05,
                   help="above this fraction of such pixels over the pockets, no call is made "
                        "and the pose is kept as it is (the plate going in)")

    g = p.add_argument_group("fixture: tracking")
    g.add_argument('--no-reanchor', action='store_true',
                   help="keep refining from a pose found to be off the fixture, instead of "
                        "putting the tracker back on the last good one")

    g = p.add_argument_group("fixture: replay (no camera, no GPU)")
    g.add_argument('--replay', metavar="DIR",
                   help="run the detector over a recording (colour.mp4 + meta.json, and "
                        "depth_u16.raw if it has one) and write a review video")
    g.add_argument('--replay-out', help="review video path (default: inside DIR)")
    g.add_argument('--replay-every', type=int, default=1, help="use every Nth frame")
    return p


# ==============================================================================
# Replay: the detector over a recording, no camera and no GPU
# ==============================================================================

def open_recording(run):
    """(meta, K, W, H, cv2.VideoCapture, depth memmap or None, depth scale)."""
    meta = json.load(open(os.path.join(run, "meta.json")))
    W, H = int(meta["width"]), int(meta["height"])
    K = np.asarray(meta["K"], float)
    depth, scale = None, meta.get("depth_scale")
    dpath = os.path.join(run, "depth_u16.raw")
    if os.path.exists(dpath) and scale:
        depth = np.memmap(dpath, np.uint16, "r").reshape(-1, H, W)
    return meta, K, W, H, cv2.VideoCapture(os.path.join(run, "colour.mp4")), depth, scale


def replay(args, geom):
    run = args.replay
    meta, K, W, H, cap, depth, scale = open_recording(run)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = args.replay_out or os.path.join(run, "fixture_detect_review.mp4")
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"),
                         float(meta.get("fps", 30)) / max(args.replay_every, 1), (W, H))
    if not vw.isOpened():
        raise SystemExit(f"cannot write {out}; pass --replay-out <path>")
    print(f"[replay] {run}: {n} frames, "
          + (f"depth {depth.shape[0]} frames" if depth is not None else
             "COLOUR ONLY -- no size gate and no depth-cut rungs (record with depth to "
             "replay the whole detector)"))
    hits, levels, reasons, times, i = [], {}, {}, [], -1
    while True:
        ok, bgr = cap.read()
        i += 1
        if not ok:
            break
        if i % max(args.replay_every, 1):
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        dm = None if depth is None or i >= len(depth) else depth[i].astype(np.float32) * scale
        t = time.perf_counter()
        mask, info = detect_fixture(rgb, dm, K, geom, args)
        times.append(time.perf_counter() - t)
        hits.append(mask is not None)
        if mask is not None:
            levels[info["level"]] = levels.get(info["level"], 0) + 1
            bgr[mask > 0] = (0.45 * bgr[mask > 0] + 0.55 * np.array([255, 0, 255])).astype(np.uint8)
        else:
            r = re.sub(r"[-+]?\d+(\.\d+)?", "#", info["reason"].split(" (")[0])
            reasons[r] = reasons.get(r, 0) + 1
        put(bgr, f"frame {i}  {'FOUND' if mask is not None else 'not found'}: {info['reason']}",
            0, (0, 255, 0) if mask is not None else (0, 165, 255))
        put(bgr, f"rung {info['level']}  solidity {info['solidity']:.2f}  fill {info['fill']:.2f}  "
                 f"contrast {info['contrast']:.0f}  "
                 + (f"size {info['area_ratio']:.2f}x at {info['z'] * 100:.0f} cm"
                    if info["z"] else "size unchecked"), 1)
        vw.write(bgr)
    vw.release()
    hits = np.array(hits, bool)
    gap = run_ = 0
    for h in hits:
        run_ = 0 if h else run_ + 1
        gap = max(gap, run_)
    t = np.array(times) * 1000
    print(f"[replay] found in {hits.mean():.1%} of {len(hits)} frames; longest gap {gap} "
          f"frames; rungs {dict(sorted(levels.items()))}")
    if reasons:
        print("[replay] when not found: " + ", ".join(
            f"{k} x{v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])))
    print(f"[replay] detector {np.median(t):.1f} ms median, {np.percentile(t, 95):.1f} ms p95")
    print(f"[replay] review video: {out}")


# ==============================================================================
# Self-test: geometry, detector and checks on synthetic scenes; no camera, no GPU
# ==============================================================================

def synthetic_frame(K, T, geom, W=848, H=480, pocket_depth=True, noise=0.0, seed=0):
    """
    rgb, depth (metres) of the fixture at pose T on the green mat, in colours
    measured on the recording: lit and in the robot's shadow (x > 500), with the
    gripper along the top edge and a glare spot on the mat. pocket_depth=False
    leaves the inside of the hole without depth, as the D405 often does. For the
    self-test's logic checks only -- no threshold here is tuned on it.
    """
    vs, us = np.mgrid[0:H, 0:W]
    us, vs = us.ravel().astype(float), vs.ravel().astype(float)
    R, t = T[:3, :3], T[:3, 3]
    dcam = (np.linalg.inv(K) @ np.stack([us, vs, np.ones_like(us)])).T
    o, dd = -R.T @ t, dcam @ R
    z_mat = (geom.lo[2] - o[2]) / dd[:, 2]                      # the mat: the block's bottom plane
    z_blk = geom.hull.depth(K, T, us, vs)
    z_top = fixture_depth(K, T, geom, us, vs)
    on_top = (np.isfinite(z_top) & np.isfinite(z_blk)
              & (np.abs(z_blk - (geom.z_top - o[2]) / dd[:, 2]) < 1e-6))
    if pocket_depth:
        z_blk = np.where(on_top, z_top, z_blk)
    else:
        z_blk = np.where(on_top & (z_top - z_blk > 0.002), 0.0, z_blk)
    blk = np.isfinite(z_blk)
    depth = np.where(blk, z_blk, z_mat).reshape(H, W)
    if noise:
        rng = np.random.default_rng(seed)
        depth = np.where(depth > 0, depth + rng.normal(0, noise, depth.shape), 0.0)
    rgb = np.empty((H * W, 3), np.uint8)
    rgb[:] = (7, 73, 53)
    rgb[(us > 500)] = (0, 38, 25)                               # the robot's shadow on the mat
    rgb[blk] = (49, 49, 46)
    rgb[blk & (us > 500)] = (14, 20, 14)
    rgb = rgb.reshape(H, W, 3)
    rgb[:60, 250:600] = (30, 30, 32)                            # the gripper along the top edge
    cv2.circle(rgb, (120, 380), 22, (235, 240, 238), -1)        # glare on the mat
    cv2.circle(rgb, (120, 380), 30, (120, 130, 125), 6)
    return rgb, depth.astype(np.float32)


def with_stem(depth, K, T_cam_hole, tip_h, tray_r=0.0, stem_r=0.0075, stem_len=0.033, seed=0):
    """
    depth with the plate coming down onto the hole: its stem (a cylinder on the
    hole's axis, the tip tip_h above the opening -- negative is inside) and,
    tray_r > 0, its tray as a disc on top of the stem. A dense point cloud
    z-buffered into the image. Self-test only.
    """
    rng = np.random.default_rng(seed)
    n = 200000
    a, h = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, stem_len, n)
    P = [np.column_stack([stem_r * np.cos(a), stem_r * np.sin(a), tip_h + h])]
    if tray_r > 0:
        rr, b = tray_r * np.sqrt(rng.uniform(0, 1, n)), rng.uniform(0, 2 * np.pi, n)
        P.append(np.column_stack([rr * np.cos(b), rr * np.sin(b), np.full(n, tip_h + stem_len)]))
    C = (T_cam_hole[:3, :3] @ np.vstack(P).T + T_cam_hole[:3, 3:4]).T
    uv = np.round((C @ K.T)[:, :2] / C[:, 2:3]).astype(int)
    H, W = depth.shape
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H) & (C[:, 2] > 0.01)
    zb = np.full((H, W), 1e3, np.float32)
    np.minimum.at(zb, (uv[ok, 1], uv[ok, 0]), C[ok, 2].astype(np.float32))
    zb = cv2.erode(zb, np.ones((3, 3), np.uint8), iterations=2)   # fill the gaps between points
    return np.where(zb < 1e2, np.minimum(depth, zb), depth).astype(np.float32)


def selftest():
    import trimesh
    from scipy.spatial.transform import Rotation as Rt
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")

    cfg = build_parser().parse_args([])
    mesh = trimesh.load(DEFAULT_MESH, force="mesh")
    geom = FixtureGeometry(mesh, cfg.pocket)
    print(f"[selftest] {geom.describe()}")
    check("block 88.75 x 68.29 x 20 mm, top face at z = -22 mm",
          np.allclose(geom.dims * 1000, (88.75, 68.29, 20.0), atol=0.1)
          and abs(geom.z_top + 0.022) < 1e-5)
    check("the convex hull is the block (8 corners)", len(geom.hull.points) == 8)
    ys = geom.pocket_loop[:, 1]
    check("the pocket is off-centre towards +Y (what makes it decide the turn)",
          ys.min() > -0.004 and ys.max() > 0.012, f"y {ys.min() * 1000:.1f}..{ys.max() * 1000:.1f} mm")
    o, Rh = geom.T_hole[:3, 3], geom.T_hole[:3, :3]
    lean = np.degrees(np.arccos(np.clip(Rh[2, 2], -1, 1)))
    check("the hole frame: origin on the top face at the round end's centre, its axis leaning "
          "3 deg with the top towards +Y",
          abs(o[2] - geom.z_top) < 1e-6 and abs(o[0]) < 2e-4 and 0.005 < o[1] < 0.0065
          and 2.95 < lean < 3.05 and Rh[1, 2] > 0 and np.allclose(Rh.T @ Rh, np.eye(3), atol=1e-9)
          and np.linalg.det(Rh) > 0, f"({o[0] * 1000:.2f}, {o[1] * 1000:.2f}) mm, {lean:.2f} deg")

    # --- colour, on colours measured on the recording ---
    fixture_rgb = np.array([[[14, 20, 14], [49, 49, 46], [88, 84, 81]]], np.uint8)
    mat_rgb = np.array([[[0, 38, 25], [7, 73, 53], [29, 102, 80]]], np.uint8)
    check("fixture colours (shadow, median, lit) read black",
          (black_mask(fixture_rgb, cfg.dark_dom) > 0).all())
    check("mat colours (deep shadow, median, lit) do not", (black_mask(mat_rgb, cfg.dark_dom) == 0).all())

    # --- the pocket march against straight-down rays ---
    o = np.array([[0.0, 0.007, 0.1], [0.0, -0.007, 0.1], [0.03, 0.0, 0.1]])
    d = np.array([[0.0, 0.0, -1.0]] * 3)
    s = march_pocket(o, d, geom.z_top, geom.pz, geom.pin, geom.porigin, geom.pstep)
    check("a ray down the pocket's round end reaches its floor, ~17.3 mm below the top",
          abs((s[0] - (0.1 - geom.z_top)) - 0.0173) < 0.0015, f"{(s[0] - 0.1 + geom.z_top) * 1000:.1f} mm")
    check("...the same spot turned 180 deg (y = -7 mm) is flat top, as is the top beside it",
          abs(s[1] - (0.1 - geom.z_top)) < 1e-6 and abs(s[2] - (0.1 - geom.z_top)) < 1e-6)

    # --- a synthetic scene: the wrist camera 35 cm from the fixture, 50 deg down ---
    W, H = 848, 480
    K = np.array([[436.4, 0, 422.4], [0, 435.1, 245.5], [0, 0, 1.0]])
    tilt = np.deg2rad(50.0)
    up_cam = np.array([0.0, -np.sin(tilt), -np.cos(tilt)])          # mat normal, camera frame

    def pose(yaw_deg, dist=0.35, shift=(0.0, 0.0)):
        e1 = np.array([1.0, 0.0, 0.0])
        e2 = np.cross(up_cam, e1)
        a = np.deg2rad(yaw_deg)
        xa = np.cos(a) * e1 + np.sin(a) * e2
        R = np.column_stack([xa, np.cross(up_cam, xa), up_cam])
        c = np.array([shift[0], shift[1], dist])                    # block centre
        return make_T(R, c - R @ geom.centre)

    def render(T, pocket_depth=True, noise=0.0, seed=0):
        return synthetic_frame(K, T, geom, W, H, pocket_depth, noise, seed)

    T0 = pose(20.0)
    rgb, depth = render(T0)
    mask, info = detect_fixture(rgb, depth, K, geom, cfg)
    sil = outline_mask(K, T0, geom, W, H)
    iou = ((mask > 0) & sil).sum() / max(((mask > 0) | sil).sum(), 1) if mask is not None else 0.0
    check("detector finds the fixture, not the gripper or the glare", iou > 0.9,
          f"IoU {iou:.2f}, {info['reason']}, size {info['area_ratio']:.2f}x")
    check("its size is the block's at that range", 0.6 < info["area_ratio"] < 1.3,
          f"{info['area_ratio']:.2f}x")
    rgb_far, _ = render(T0)
    small = rgb_far.copy()
    small[:] = (7, 73, 53)
    cv2.rectangle(small, (400, 300), (440, 330), (40, 40, 40), -1)   # a small black thing on the mat
    m2, info2 = detect_fixture(small, depth * 0 + 0.35, K, geom, cfg)
    check("a small black thing at the fixture's range fails the size gate", m2 is None,
          info2["reason"])
    m3, info3 = detect_fixture(rgb, None, K, geom, cfg)
    check("colour only (no depth) still finds it", m3 is not None and info3["z"] == 0.0)

    up, up_info = mat_up(depth, K, mask, cfg)
    ang = np.degrees(np.arccos(np.clip(up @ up_cam, -1, 1))) if up is not None else 180.0
    check("the mat's normal is measured around it", ang < 2.0, f"{ang:.2f} deg off, {up_info['reason']}")

    hyp = yaw_hypotheses(mask, depth, K, geom, up, cfg.fast_hypotheses, cfg.yaw_step)
    err = [min(fp.geodesic_angle(R[:3, :3] @ T0[:3, :3].T), fp.geodesic_angle(R[:3, :3] @ (T0 @ TURN)[:3, :3].T))
           for R in hyp[0]]
    check(f"the {len(hyp[0])} yaw hypotheses start within 6 deg of it (or its 180 deg twin)",
          np.degrees(min(err)) < 6.0 and np.degrees(err[0]) < 6.0,
          f"best {np.degrees(min(err)):.1f} deg, first {np.degrees(err[0]):.1f} deg, IoU {hyp[1][0]:.2f}")
    exact = [fp.geodesic_angle(R[:3, :3] @ T0[:3, :3].T) for R in hyp[0]]
    check("...and the right way round is among them", np.degrees(min(exact)) < 6.0)

    Th = T0 @ geom.T_hole                                           # what is published
    (uh,), (zh,) = project(K, Th, [[0.0, 0.0, 0.0]])
    loop, _ = project(K, T0, geom.pocket_loop)
    in_open = cv2.pointPolygonTest(loop.astype(np.float32).reshape(-1, 1, 2),
                                   (float(uh[0]), float(uh[1])), False) > 0
    seen = float(depth[int(round(uh[1])), int(round(uh[0]))]) - zh
    check("the published origin lands in the opening, and the camera looks down into the hole there",
          in_open and seen > 0.003, f"measured {seen * 1000:.1f} mm beyond the origin")
    img = rgb.copy()
    draw_fixture(img, K, T0, geom, (0, 255, 0))
    draw_hole(img, K, Th, geom)
    check("the overlay draws", (img != rgb).any())

    black = lambda patch: black_mask(patch, cfg.black_dom)
    for name, d_ in (("with depth in the pocket", render(T0, True, 0.0008)[1]),
                     ("with NO depth in the pocket", render(T0, False, 0.0008)[1])):
        v_ok = pocket_verdict(T0, K, d_, geom, cfg)
        v_bad = pocket_verdict(T0 @ TURN, K, d_, geom, cfg)
        check(f"pocket check keeps the right pose and turns the wrong one, {name}",
              v_ok[0] is False and v_bad[0] is True,
              f"as is {v_ok[1]:.1f} vs turned {v_ok[2]:.1f} mm; wrong one {v_bad[1]:.1f} vs {v_bad[2]:.1f} mm")
    slid = (T0 @ TURN) @ make_T(np.eye(3), [0.0, -0.004, 0.0])
    v = pocket_verdict(slid, K, render(T0, True, 0.0008)[1], geom, cfg)
    check("...also when the wrong pose has slid 4 mm towards the hole", v[0] is True,
          f"{v[1]:.1f} vs {v[2]:.1f} mm")
    Tf = pose(20.0, dist=0.8)
    _, df = render(Tf, True, 0.003)
    v_ok, v_bad = pocket_verdict(Tf, K, df, geom, cfg), pocket_verdict(Tf @ TURN, K, df, geom, cfg)
    check("at 80 cm with 3 mm depth noise it is never called the wrong way",
          v_ok[0] is not True and v_bad[0] is not False,
          f"right: {v_ok[0]} ({v_ok[3]} px), wrong: {v_bad[0]}")

    # The plate going in. On the robot the stem filling the hole looked like flat
    # top -- the turned pose's prediction -- and the check turned the fixture.
    Tc = pose(200.0, dist=0.16, shift=(0.0, 0.02))       # close, round end towards the camera
    dc = render(Tc, True, 0.0005)[1]
    Thc = Tc @ geom.T_hole
    held, never, cov = True, True, []
    for tray in (0.0, 0.03):
        for tip in (0.020, 0.005, -0.003, -0.010):
            dd = with_stem(dc, K, Thc, tip, tray)
            v_ok, v_bad = pocket_verdict(Tc, K, dd, geom, cfg), pocket_verdict(Tc @ TURN, K, dd, geom, cfg)
            never &= v_ok[0] is not True
            held &= v_ok[0] is None and v_bad[0] is None and pocket_covered(v_ok, cfg)
            cov.append(v_ok[4])
    check("the plate coming down (stem tip 20 mm above the hole to 10 mm in, with and without "
          "its tray): no call, the pose held, the right one never turned", held and never,
          f"covered {min(cov):.0%}-{max(cov):.0%} of the pixels over the pockets")
    dd = with_stem(dc, K, Thc, 0.060)
    v_ok, v_bad = pocket_verdict(Tc, K, dd, geom, cfg), pocket_verdict(Tc @ TURN, K, dd, geom, cfg)
    check("...and with the stem still 60 mm up it decides as usual",
          v_ok[0] is False and v_bad[0] is True, f"covered {v_ok[4]:.0%}")

    q = check_pose(T0, K, depth, rgb, geom, cfg, black, mask, up)
    check("the true pose passes every gate", q["ok"],
          f"{q['reason']}; support {q['support']:.0%}, black {q['green']:.0%}, IoU {q['blob_iou']:.2f}")
    q = check_pose(T0 @ TURN, K, depth, rgb, geom, cfg, black, mask, up)
    check("...and so does the turned one (only the pocket check tells them apart)", q["ok"], q["reason"])
    T_mat = T0.copy()
    T_mat[:3, 3] += T0[:3, :3] @ np.array([0.0, 0.0, -0.02])         # sunk into the mat
    T_mat[:3, 3] += np.cross(up_cam, [1.0, 0.0, 0.0]) * 0.10         # beside the fixture
    q = check_pose(T_mat, K, depth, rgb, geom, cfg, black)
    check("a pose on the mat beside it is rejected", not q["ok"], q["reason"])
    T_up = T0.copy()
    T_up[:3, 3] += up_cam * 0.03
    q = check_pose(T_up, K, depth, rgb, geom, cfg, black)
    check("a pose floating 3 cm above it is rejected", not q["ok"], q["reason"])
    R_tip = Rt.from_rotvec(np.deg2rad(40) * np.array([1.0, 0, 0])).as_matrix()
    T_tip = make_T(R_tip @ T0[:3, :3], T0[:3, 3])
    q = check_pose(T_tip, K, depth, rgb, geom, cfg, black, mask, up)
    check("a pose tipped 40 deg is rejected", not q["ok"], q["reason"])
    Rx = np.diag([1.0, -1.0, -1.0])                                  # upside down, about the centre
    T_flip = T0 @ make_T(Rx, geom.centre - Rx @ geom.centre)
    q = check_pose(T_flip, K, depth, rgb, geom, cfg, black)
    check("an upside-down pose (same outline, hole on the bottom) is rejected", not q["ok"]
          and q["reason"].startswith("upside down"), q["reason"])
    occ = depth.copy()
    occ[:, :420] = np.where(sil[:, :420], 0.15, occ[:, :420])        # the gripper in front of half
    q = check_pose(T0, K, occ, rgb, geom, cfg, black)
    check("the true pose with something in front of ~half of it stays valid", q["ok"],
          f"{q['reason']}, occluded {q['occluded']:.0%}")

    print("PASS" if ok else "FAIL")
    return ok


# ==============================================================================
# Live
# ==============================================================================

def main():
    args = build_parser().parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)

    import trimesh
    mesh = trimesh.load(args.mesh, force="mesh")
    geom = FixtureGeometry(mesh, args.pocket)
    if args.replay:
        replay(args, geom)
        return

    import pyrealsense2 as rs
    import zmq
    from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor
    import nvdiffrast.torch as dr

    syms = np.load(args.symmetry) if args.symmetry else None
    print(f"[Model] tibial fixture: {geom.describe()}")
    print("[Model] T_cam_obj = the HOLE: origin on its axis at the top face, +Z out of it "
          "(insert along -Z), +Y towards its round end; T_cam_plate_seated = the plate's frame seated")
    print(f"[Model] gates: {describe(geom.hull)}; ring relief off; "
          f"{'no symmetry' if syms is None else f'{len(syms)} symmetries from {args.symmetry}'}")
    black = lambda patch: black_mask(patch, args.black_dom)

    print("[Camera] Connecting to RealSense...")
    pipeline, config = rs.pipeline(), rs.config()
    if args.serial:
        config.enable_device(args.serial)
    config.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)
    dev = profile.get_device()
    depth_scale = dev.first_depth_sensor().get_depth_scale()
    print(f"[Camera] {dev.get_info(rs.camera_info.name)} {dev.get_info(rs.camera_info.serial_number)} "
          f"connected. Depth scale {depth_scale:.6f}")

    print("[FoundationPose] Loading models...")
    estimator = FoundationPose(
        model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
        symmetry_tfs=syms, scorer=ScorePredictor(), refiner=PoseRefinePredictor(),
        debug=0, glctx=dr.RasterizeCudaContext())
    if not args.all_hypotheses:
        kept, total = prune_hypotheses(estimator, args.facing_max)
        print(f"[FoundationPose] {kept} of {total} registration hypotheses kept for the "
              f"fallback (top facing the camera; --all-hypotheses for all)")
    grid = estimator.rot_grid
    if args.fast_hypotheses > 0:
        print(f"[FoundationPose] registering with {args.fast_hypotheses} rotations lying flat on "
              f"the mat first, the {len(grid)} above if that is rejected")

    print(f"[ZMQ] Binding publisher to tcp://0.0.0.0:{args.port}")
    socket = zmq.Context().socket(zmq.PUB)
    socket.bind(f"tcp://0.0.0.0:{args.port}")

    state, T_co = "SEARCH", None
    good_streak = bad_streak = seq = n_tracked = 0
    q = dict(reason="", ok=False)
    det_info = dict(reason="waiting for frames", area=0, level=-1, z=0.0, area_ratio=0.0,
                    solidity=0.0, fill=0.0, contrast=0.0)
    pocket = (None, float("nan"), float("nan"), 0, float("nan"))
    rejects, last_reject = [], ("", 0.0)     # (u, v, radius_px, t_wall)
    T_anchor, n_reanchor = None, 0            # last pose that passed every check
    turn_votes, n_turned = 0, 0
    fast_next = True
    rec = None
    print("\n[Tracker] Running...  'r' start recording   'n' force re-registration"
          "   'q' quit   (Ctrl+C also stops and closes the recording)")

    try:
        while True:
            t_start = time.perf_counter()
            frames = pipeline.wait_for_frames()
            t_recv = time.time()
            aligned = align.process(frames)
            c, d = aligned.get_color_frame(), aligned.get_depth_frame()
            if not c or not d:
                continue
            t_capture = t_recv
            try:
                if c.get_frame_timestamp_domain() in (rs.timestamp_domain.global_time,
                                                      rs.timestamp_domain.system_time):
                    t_capture = c.get_timestamp() / 1000.0
            except Exception:
                pass

            intr = c.profile.as_video_stream_profile().get_intrinsics()
            cam_K = np.array([[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy],
                              [0.0, 0.0, 1.0]])
            bgr = np.asanyarray(c.get_data())
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            depth_u16 = np.asanyarray(d.get_data())
            depth_m = depth_u16.astype(np.float32) * depth_scale
            depth_fp = np.where((depth_m > args.z_min) & (depth_m < args.z_max), depth_m, 0.0)

            if rec is None and args.record_from_start:
                rec = Recorder(args.record_dir, args.record_fps,
                               (bgr.shape[1], bgr.shape[0]), args.record_raw,
                               cam_K, depth_scale)
                print(f"\n[Recorder] Recording to {rec.dir}   Ctrl+C to stop.")

            mask = None
            if state == "SEARCH":
                now = time.time()
                rejects = [r for r in rejects if now - r[3] < args.reject_memory]
                mask, det_info = detect_fixture(rgb, depth_m, cam_K, geom, args,
                                                avoid=[r[:3] for r in rejects])
                good_streak = good_streak + 1 if mask is not None else 0
                if mask is not None and good_streak >= args.confirm:
                    print(f"\n[FoundationPose] Registering the fixture (region {det_info['area']} px "
                          f"at {det_info['z'] * 100:.0f} cm, {det_info['area_ratio']:.2f}x size, "
                          f"rung {det_info['level']})...")
                    r = register_fixture(estimator, grid, rgb, depth_m, depth_fp, cam_K, mask,
                                         geom, args, black, fast=fast_next)
                    T_raw, q, pocket = r["T"], r["q"], r["pocket"]
                    # A rejected short list may mean the mat fit or the outline
                    # misled it: the facing grid next time, then the short list again.
                    fast_next = r["ok"] or not r["fast"]
                    how = (f"{r['n_hyp']} hypotheses" + (" (lying flat)" if r["fast"] else "")
                           + f", {r['seconds']:.2f} s")
                    pk = pocket_text(pocket, args, "as returned") + (
                        " -> TURNED 180 deg" if r["turned"] else "")
                    if r["ok"]:
                        T_co = T_anchor = T_raw
                        state, good_streak, bad_streak, turn_votes = "TRACK", 0, 0, 0
                        print(f"[FoundationPose] Registered from {how}. support {q['support']:.0%}, "
                              f"black {q['green']:.0%}, outline IoU {q['blob_iou']:.2f}, tilt "
                              f"{q['tilt']:.0f} deg; {pk}; dist "
                              f"{np.linalg.norm(T_co[:3, 3]) * 100:.1f} cm")
                    else:
                        good_streak = 0
                        ys, xs = np.nonzero(mask)
                        rejects.append((float(xs.mean()), float(ys.mean()),
                                        0.6 * float(max(np.ptp(xs), np.ptp(ys), 20)), time.time()))
                        last_reject = (r["reason"], time.time())
                        print(f"[FoundationPose] Registration rejected ({how}): {r['reason']}; {pk}"
                              + (f"; mat: {r['up_info']['reason']}" if not r["fast"] else "")
                              + ("; the facing grid next time" if not fast_next else ""))
            else:
                T_raw, q, wrong = track_fixture(estimator, rgb, depth_m, depth_fp, cam_K,
                                                geom, args, black)
                n_tracked += 1
                if q["ok"] and not args.no_pocket and n_tracked % max(args.pocket_every, 1) == 0:
                    pocket = pocket_verdict(T_raw, cam_K, depth_m, geom, args)
                    # Only consecutive clear views of the hole may turn it: a
                    # covered hole (the plate going in) or no call resets the count.
                    turn_votes = turn_votes + 1 if pocket[0] is True else 0
                    if turn_votes >= args.pocket_votes:
                        T_raw = T_raw @ TURN
                        apply_pose(estimator, T_raw)
                        turn_votes, n_turned = 0, n_turned + 1
                        print(f"\n[FoundationPose] Turned 180 deg: the pocket fits {pocket[2]:.1f} mm "
                              f"turned vs {pocket[1]:.1f} mm as tracked ({args.pocket_votes} checks).")
                if q["ok"]:
                    T_co = T_anchor = T_raw
                    bad_streak = 0
                else:
                    bad_streak += 1
                    if wrong and T_anchor is not None and not args.no_reanchor:
                        apply_pose(estimator, T_anchor)
                        n_reanchor += 1
                    if bad_streak >= args.lost_after:
                        print(f"\n[FoundationPose] Lost after {bad_streak} bad frames "
                              f"({q['reason']}); re-registering.")
                        estimator.pose_last = None
                        state, T_co, T_anchor, good_streak = "SEARCH", None, None, 0

            valid = bool(state == "TRACK" and q["ok"] and T_co is not None)
            T_hole = None if T_co is None else T_co @ geom.T_hole
            fin = lambda v: round(float(v), 2) if v is not None and np.isfinite(v) else None
            payload = {
                "valid": valid, "t_capture": t_capture, "t_send": time.time(),
                "seq": seq, "state": state, "target": TARGET,
                "frame": "hole",             # T_cam_obj: the hole; see the docstring
                "reason": q["reason"] if state == "TRACK" else det_info["reason"],
                "snapped": False,            # no symmetry, so never a relabelling
                # the last pocket check: residual as tracked / turned (mm), turns so far
                "pocket": {"as_is_mm": fin(pocket[1]), "turned_mm": fin(pocket[2]),
                           "px": int(pocket[3]), "covered": fin(pocket[4]),
                           "held": bool(pocket[0] is None and pocket_covered(pocket, args)),
                           "turned_back": n_turned},
                # quality["green"] carries the black fraction, keeping the schema
                "quality": {k: round(float(q.get(k, 0.0)), 4) for k in
                            ("support", "contradict", "occluded", "green",
                             "in_frame", "evidence", "depth_frac")},
            }
            if valid:
                payload["T_cam_obj"] = T_hole.tolist()             # the hole
                payload["T_cam_plate_seated"] = T_co.tolist()      # the plate's frame, seated
            socket.send_json(payload)
            seq += 1
            fps = 1.0 / max(time.perf_counter() - t_start, 1e-6)

            disp = None
            if not args.no_gui or rec is not None:
                disp = bgr.copy()
                if state == "TRACK" and T_co is not None:
                    colour = (0, 255, 0) if valid else (0, 165, 255)
                    draw_fixture(disp, cam_K, T_co, geom, colour)
                    draw_hole(disp, cam_K, T_hole, geom)
                    h = T_hole[:3, 3] * 1000
                    put(disp, f"TRACK fixture  {fps:4.1f} fps   hole at ({h[0]:+.0f}, {h[1]:+.0f}, "
                              f"{h[2]:.0f}) mm, {np.linalg.norm(h) / 10:.1f} cm", 0, colour)
                    put(disp, f"support {q['support']:4.0%}  occl {q['occluded']:4.0%}  "
                              f"evidence {q['evidence']:4.0%}  black {q['green']:4.0%}  "
                              f"inframe {q['in_frame']:4.0%}", 1)
                    put(disp, pocket_text(pocket, args)
                              + f"   turned x{n_turned}   back on last good pose x{n_reanchor}", 2)
                    if not valid:
                        put(disp, f"INVALID: {q['reason']}  (bad {bad_streak}/{args.lost_after})",
                            3, (0, 140, 255))
                else:
                    if mask is not None:
                        disp[mask > 0] = (0.45 * disp[mask > 0]
                                          + 0.55 * np.array([255, 0, 255])).astype(np.uint8)
                    put(disp, f"SEARCH fixture  {fps:4.1f} fps", 0, (0, 165, 255))
                    put(disp, det_info["reason"], 1,
                        (0, 255, 0) if det_info["reason"].startswith("ok") else (0, 165, 255))
                    put(disp, f"region {det_info['area']} px  solidity {det_info['solidity']:.2f}  "
                              f"fill {det_info['fill']:.2f}  contrast {det_info['contrast']:.0f}  "
                              f"size {det_info['area_ratio']:.2f}x  rung {det_info['level']}  "
                              f"confirm {good_streak}/{args.confirm}", 2, scale=0.5)
                    if time.time() - last_reject[1] < 4.0:
                        put(disp, f"rejected: {last_reject[0]}", 3, (0, 140, 255))
                if rec is not None:
                    cv2.circle(disp, (disp.shape[1] - 232, 20), 8, (0, 0, 255), -1)
                    for col, th in (((0, 0, 0), 3), ((0, 0, 255), 1)):
                        cv2.putText(disp, f"REC {rec.seconds:5.1f}s  {rec.frames:5d}f",
                                    (disp.shape[1] - 214, 27), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, col, th, cv2.LINE_AA)
                    rec.add(disp, payload, bgr, depth_u16)

            if not args.no_gui:
                cv2.imshow("Tibial Fixture Tracker", disp)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    break
                elif key == ord('r'):
                    if rec is None:
                        rec = Recorder(args.record_dir, args.record_fps,
                                       (bgr.shape[1], bgr.shape[0]), args.record_raw,
                                       cam_K, depth_scale)
                        print(f"\n[Recorder] Recording to {rec.dir}"
                              + ("  (raw colour + depth)" if args.record_raw else "")
                              + "   Ctrl+C to stop.")
                    else:
                        print(f"\n[Recorder] Already recording ({rec.frames} frames).")
                elif key == ord('n'):
                    estimator.pose_last = None
                    state, T_co, T_anchor = "SEARCH", None, None
                    good_streak = bad_streak = 0
                    print("\n[FoundationPose] Reset by operator.")

    except KeyboardInterrupt:
        pass
    finally:
        if rec is not None:
            d_, frames_, secs_ = rec.close()
            print(f"\n[Recorder] Saved {frames_} frames ({secs_:.1f} s) to {d_}")
            for f in sorted(os.listdir(d_)):
                mb = os.path.getsize(os.path.join(d_, f)) / 2 ** 20
                print(f"    {f:18s} {mb:8.1f} MB")
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
