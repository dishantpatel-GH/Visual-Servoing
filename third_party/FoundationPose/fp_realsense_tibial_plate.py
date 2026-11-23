#!/usr/bin/env python3
"""
FoundationPose tracker for the tibial base plate (MTUUX600, size 6).

Same architecture as fp_realsense_direct.py (the cube runner) and its
liner/fixture and screw siblings, whose generic pieces this imports: the
pose gates (assess_pose on a Shape), the convex-hull Shape (hull_shape), the
ZMQ payload schema and the Recorder. What it knows about the plate:

    the part   a polished, machined metal tray, 72 x 50 mm, kidney-shaped with
               a notch (cut-out) on one long side, and a 39 mm stem with two
               fins underneath. In use it sits in a black two-bar fixture with
               the stem between the bars, on a white table.
    the asset  perception/assets/tibial_plate_6.ply, built from the STEP by
               perception/make_tibial_plate_assets.py. It keeps the CAD frame:
                 origin   the centre of the tray's top face (rim top, z = 0)
                 +Z blue  out of the tray, away from the stem
                 +Y green away from the notch
                 +X red   completes the frame (the part is mirror-symmetric
                          about x = 0)
               T_cam_obj is published in exactly that frame. No rotation maps
               the plate onto itself, so there is no symmetry to declare and
               nothing to canonicalise: `snapped` is always False.
    the stem   T_cam_stem_tip is published too: the tip of the stem, the part
               that goes into the fixture's hole (stem_tip_frame, from the
               mesh). Origin the centre of the stem's flat bottom face, 39.0
               mm below the rim top; +Z up along the stem's axis, which leans
               3.000 deg from the tray's Z (top towards +Y); +X across the
               fins. The fixture runner (fp_realsense_tibial_fixture.py)
               publishes its hole in the same axes, and seated the tip lies on
               the hole's axis 17.00 mm down it: bring T_cam_stem_tip onto
               that hole pose, then move 17.0 mm along -Z. It is the tracked
               plate pose carried 39 mm down by the CAD, so a 1 deg error in
               the plate's tilt moves the tip ~0.7 mm.

Detection: why not colour
-------------------------
Measured on data/recordings/d405_20261023_121306/colour.mp4: the tray floor
reads RGB (137, 129, 125), HSV S~24 V~146, and the white table next to it
S~12 V~127 -- a few units apart in any colour space, and the table turns cyan
whenever the white balance drifts. A colour threshold cannot separate them.

What does separate them is the polished rim: a strong closed edge all the way
round. detect_plate() takes the light, unsaturated pixels, cuts them along
Canny edges, and keeps the component that is shaped like the plate: solid,
not too elongated, and with ONE deep notch. A scrap of table or a cable loop
has no such dent, or only a shallow one (0.10-0.11, against the plate's
0.17-0.36) -- but a white mouse can have one where its cable enters (read
0.39 in one frame), so the notch narrows the field rather than closing it.
Edge gaps let the
plate leak into the table, so the cut is retried down a ladder of RUNGS --
thicker edges, then a morphological opening that breaks thin necks, then a
heavier blur that ignores the machining rings on the floor. Usually what
comes out is the floor inside the rim, which is all FoundationPose needs: it
uses the mask only for the centre of its bounding box and the median depth
under it.

Then the size gate: the blob's area against the CAD's top outline (3013 mm^2)
scaled by (f/z)^2 at the blob's median depth. It rejects scraps of table
(~0.1x) and fragments of the floor, not a plate-sized white mouse (1.08-1.13x
measured at the plate's depth). It needs depth, so a colour-only --replay
cannot apply it and says so.

On the 1043 frames of that recording, colour only (--replay): the plate is
found in 96% of frames, the longest gap is 7 frames (0.2 s), 11 ms a frame.
Without the size gate some of those are not the plate -- of 24 sampled, a
wedge of table between the bars, the white mouse and a hand-held phone, plus
a few small fragments of the floor -- and those are what the size gate and
the registration check are for.

In a bright or cluttered room: --yolo
-------------------------------------
On the 2026-11-03 recordings (data/recordings/d405_20261103_*: a brighter
room, a green mat, the plate on a black block, white foam, grey cloth and a
beige dome around it) detect_plate fails: the foam, the cloth and the dome
are as light and grey as the plate, and the strong light cuts the plate's
floor into pieces along its machining rings. Of the 531 SAM2-labelled frames
of 154201 it picked the plate in 51%, something else in 37%, nothing in 11%.
Rules on depth (a flat surface, plate-sized in mm, bounded by its block) still
picked cloth or foam in 12-15% of frames.

--yolo finds the plate with a YOLO26n segmentation model instead
(perception/train_plate_yolo.py, trained on SAM2 masks of those recordings;
perception/assets/plate_yolo26n_seg.pt). Its mask -- the whole tray -- goes
through the same size gate, then the same registration and checks. Trained
on 150723 alone and tested on 154201: the plate found in all 531 labelled
frames, mask IoU median 0.93 (p5 0.86), never in the wrong place; 1 false
alarm in 165 images with the plate cut out; found in all 1325 frames through
--replay, the fast-motion ones SAM2 could not label included (checked by eye).
~10-13 ms a frame. Needs ultralytics 8.4+ (in the container:
PYTHONPATH=/tmp/ul84).

Registration from its mask (scripts/check_plate_registration.py, 36 labelled
frames of 154201): accepted at the first attempt in 23, every one on the
plate. The 13 refused were on the plate too, above all within ~15 cm (1 of
the 8 frames at 9-11 cm accepted): the rim check (rim 33-43% on image edges,
--min-outline 0.50) and the metal gate (the plate only ~48% metal there,
--min-green was 0.50, now 0.30). A refused place is retried at once rather
than skipped for --reject-memory s.

Registration check
------------------
register() always returns a pose. Before it is believed:

  verify_registration  the CAD rim, projected through the pose, must land on
                       the image's edges -- the whole rim, and separately its
                       notch, because the plate is nearly an oval: turned
                       180 deg, or fitted to an oval white mouse, it still
                       lines up along most of the rim (56-70%) and only the
                       notch gives it away. The pose is first snapped to the
                       edges within 8 mm / 8 deg (for scoring only), and so is
                       the pose turned 180 deg; if the turned one fits the
                       notch clearly better, FoundationPose had the plate the
                       wrong way round and the turned pose is used instead.
  assess_pose          the usual depth gates, against the convex hull of the
                       TRAY: the stem is inside the fixture and never seen,
                       and its hull would claim pixels that show the table.

Calibrated on the recording, with the CAD rim fitted to the edges of 8
frames: right poses given FoundationPose-sized errors (2-6 mm, 2-6 deg) were
accepted 88% of the time and never turned the wrong way; the same poses turned
round were turned back 69-100% of the time; poses on bare table (16) and on
wedges of table between the bars (5) were all rejected. Misses are mostly at
long range, where the notch is a few pixels wide. A rejected location is
skipped for --reject-memory seconds so the detector moves on.

KNOWN GAP: a plate-sized white object with a dent -- the mouse on the desk,
where its cable enters -- can get through. The plate outline fitted to it
passed the edge check in 1 of 4 views with the distance held at the true
depth (1 of 8 fitted freely), and its size passes the size gate. What should
stop it is assess_pose: the mouse is a 3 cm dome and the tray a flat slab,
so the depth will not support a plate on it -- but no depth of either has
been recorded, so that is untested. Keep such objects out of view until it is.

Registration speed. The cube registers from ~11 hypotheses because its 24
symmetries collapse FoundationPose's grid; the plate has no symmetry, so
its grid stays at 252, ~3 s. Two cuts bring it to ~0.35 s:
  --facing-max       only rotations with the tray facing the camera (150 of
                     252): no upside-down solutions, 3.2 GB of GPU, not 5.2
  --fast-hypotheses  of those, the 10 whose projected notch lies where the
                     blob's notch does (fast_hypotheses). The blob already says
                     which way the plate is turned in the image, so the 6
                     in-plane copies of each viewpoint collapse into one.
                     If verification rejects the result, the next attempt
                     uses all 150.

Tracking
--------
Every frame, the depth gates (assess_pose) AND track_identity: the rim must
still lie on image edges. The depth gates alone cannot tell the plate from
the table it stands near -- the tray is a 6.5 mm slab and the white table is
as light and grey as the plate, so a pose that slides onto the table fits
both (support 95-100%, metal 89-100%, seen live) -- but the table has no rim
(those poses put 0-16% of it on edges; the plate 54%+ even with 4 mm of
tracking error). When a frame fails because the pose is OFF the plate, the
tracker is put back on the last pose that passed (--no-reanchor to stop
that): with the plate still in view it is back the next frame instead of
after a re-registration. Occlusion is not held against the pose: rim points
with something nearer in front of them (a gripper, a hand) are left out of
the rim score, as occluded pixels are left out of the depth gates, so the
pose stays valid with up to ~half the plate covered; beyond --min-visible
it is not published, but not discarded either.

NOT tuned yet: every depth threshold. The D405 on polished metal returns
holes and spikes (record_d405.py --show-depth shows them), and no depth of
this plate has been recorded. The depth gates are the cube's defaults except
where the geometry rules them out (the ring-relief gate, see build_parser).
Record a run with --record-raw, then replay it:

    python fp_realsense_tibial_plate.py                       # live
    PYTHONPATH=/tmp/ul84 python fp_realsense_tibial_plate.py --yolo   # live, YOLO finds it
    python fp_realsense_tibial_plate.py --record-raw          # also keep colour + depth
    python fp_realsense_tibial_plate.py --replay data/recordings/vs_XXXX   # no GPU
    python fp_realsense_tibial_plate.py --selftest            # no camera or GPU

--replay runs the detector over a recording (this runner's --record-raw, or
record_d405.py's, with or without --depth) and writes plate_detect_review.mp4
next to it. Keys live: 'r' record, 'n' re-register, 'q' quit.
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
from fp_realsense_direct import ROOT, make_T, fill_holes, assess_pose, draw_projected_axes, put, Recorder
# The generic convex-hull Shape builder lives in the screw runner, where it was
# first needed; it is object-agnostic.
from fp_realsense_screw import hull_shape, describe
# Overwrites FoundationPose's pose_last (undoing its mesh centring), so a
# registration found the wrong way round can be turned before tracking starts.
from fp_realsense_liner_fixture import apply_pose

DEFAULT_MESH = f"{ROOT}/perception/assets/tibial_plate_6.ply"
DEFAULT_YOLO = f"{ROOT}/perception/assets/plate_yolo26n_seg.pt"   # perception/train_plate_yolo.py

# Heights in the CAD frame (metres), asserted by make_tibial_plate_assets.py.
Z_RIM, Z_FLOOR, Z_UNDER = 0.0, -0.0037, -0.0065

# (blur px, Canny low, Canny high, edge dilation px, opening radius px), tried
# in order until a candidate passes every gate. Found on the 1043-frame
# recording: the first two rungs alone find the plate in 23% of frames, the
# openings take it to 89% and the heavy blur to 94%.
RUNGS = ((5, 25, 70, 1, 0), (5, 25, 70, 2, 0), (5, 25, 70, 1, 5), (5, 25, 70, 2, 5),
         (5, 15, 45, 2, 5), (5, 25, 70, 2, 9), (5, 15, 45, 2, 9), (5, 15, 45, 3, 12),
         (11, 15, 40, 2, 5), (11, 10, 30, 2, 9))


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


# ==============================================================================
# Geometry, read off the mesh
# ==============================================================================

def _loops(edges):
    """Split boundary edges (N,2 vertex ids) into ordered closed loops."""
    nbr = {}
    for a, b in edges:
        nbr.setdefault(a, []).append(b)
        nbr.setdefault(b, []).append(a)
    if any(len(v) != 2 for v in nbr.values()):
        raise ValueError("rim boundary is not a set of simple loops")
    loops, seen = [], set()
    for start in nbr:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = nbr[cur][0] if nbr[cur][0] != prev else nbr[cur][1]
            if nxt == start:
                break
            loop.append(nxt)
            seen.add(nxt)
            prev, cur = cur, nxt
        loops.append(np.array(loop))
    return loops


def _shoelace(xy):
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1)))


class PlateGeometry:
    """
    What the detector, the gates and the registration check need from the mesh.

    rim_loops     ordered (N,3) polylines, metres: the outer and inner edges of
                  the rim's top face, at z = 0. Drawn on the HUD, and sampled
                  into rim_pts for outline_score().
    rim_normals   (N,3) unit vectors across the rim edge at each rim_pts point,
                  in the tray plane: the direction an image gradient there
                  should have.
    notch         (N,) bool, the rim_pts on the notch's walls -- the one stretch
                  of outline that tells the plate from an oval, and from itself
                  turned 180 deg.
    outline_area  m^2 enclosed by the outer loop -- the plate seen from above.
                  The detector's size gate scales this by (f/z)^2.
    hull          Shape: convex hull of the TRAY (everything above the
                  underside), for assess_pose. Not the whole part: the stem
                  hangs 33 mm below, inside the fixture, and its hull would
                  claim pixels that show the table or the bars.
    """

    def __init__(self, mesh, hull_planes=64, step=0.0005, notch_reach=0.004):
        V = np.asarray(mesh.vertices, float)
        n, c = mesh.face_normals, mesh.triangles_center
        top = np.nonzero((n[:, 2] > 0.99) & (np.abs(c[:, 2] - Z_RIM) < 5e-5))[0]
        if len(top) == 0:
            raise ValueError("no rim-top faces at z = 0: is this the tibial plate mesh "
                             "from make_tibial_plate_assets.py (CAD frame, metres)?")
        E = np.sort(mesh.faces[top][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        uniq, cnt = np.unique(E, axis=0, return_counts=True)
        loops = sorted(_loops(uniq[cnt == 1]), key=lambda L: -_shoelace(V[L, :2]))
        self.rim_loops = [V[L] for L in loops]
        self.outline_area = _shoelace(self.rim_loops[0][:, :2])
        pts, nrm = [], []
        for P in self.rim_loops:
            seg = np.roll(P, -1, axis=0) - P
            for p, s in zip(P, seg):
                k = max(int(np.ceil(np.linalg.norm(s) / step)), 1)
                pts.append(p + np.outer(np.arange(k) / k, s))
                nn = np.array([s[1], -s[0], 0.0]) / max(np.linalg.norm(s[:2]), 1e-12)
                nrm.append(np.tile(nn, (k, 1)))
        self.rim_pts, self.rim_normals = np.vstack(pts), np.vstack(nrm)

        # The notch is where the outline leaves its convex hull. Rasterise both
        # at 0.1 mm and take every rim point within notch_reach of that gap:
        # the outer loop's notch walls sit on it, the inner loop's a rim width in.
        px = 10000.0
        lo = self.rim_loops[0][:, :2].min(0) - 0.002
        to_px = lambda xy: np.round((xy - lo) * px).astype(np.int32)
        size = tuple(int(v) for v in np.ceil((self.rim_loops[0][:, :2].max(0) - lo
                                              + 0.002) * px)[::-1])
        outline, hullm = np.zeros(size, np.uint8), np.zeros(size, np.uint8)
        cv2.fillPoly(outline, [to_px(self.rim_loops[0][:, :2])], 255)
        cv2.fillPoly(hullm, [cv2.convexHull(to_px(self.rim_loops[0][:, :2]))], 255)
        gap = cv2.morphologyEx(cv2.subtract(hullm, outline), cv2.MORPH_OPEN, disk(5))
        dist = cv2.distanceTransform(255 - gap, cv2.DIST_L2, 5) / px
        q = np.clip(to_px(self.rim_pts[:, :2]), 0, np.array(size[::-1]) - 1)
        self.notch = dist[q[:, 1], q[:, 0]] <= notch_reach

        # The notch's lips: the two outline corners its mouth spans, i.e. the
        # convex-hull edge that bridges the deepest stretch of outline.
        P = self.rim_loops[0]
        hv = np.sort(cv2.convexHull(P[:, :2].astype(np.float32), returnPoints=False)[:, 0])
        best = (-1.0, 0, 0)
        for i, j in zip(hv, np.roll(hv, -1)):
            seg = P[i:j + 1] if j > i else np.vstack([P[i:], P[:j + 1]])
            ch = P[j, :2] - P[i, :2]
            n = np.array([-ch[1], ch[0]]) / max(np.linalg.norm(ch), 1e-12)
            depth = float(np.abs((seg[:, :2] - P[i, :2]) @ n).max())
            best = max(best, (depth, i, j))
        self.notch_lips = P[[best[1], best[2]]]

        tray = V[V[:, 2] >= Z_UNDER - 1e-4]
        self.hull = hull_shape(tray, hull_planes)
        self.extents = np.asarray(mesh.extents, float)
        self.T_stem, self.stem = stem_tip_frame(mesh)

    def describe(self):
        o = self.T_stem[:3, 3] * 1000
        return (f"rim: {len(self.rim_loops)} edge loops, {len(self.rim_pts)} check points "
                f"({int(self.notch.sum())} on the notch); top outline "
                f"{self.outline_area * 1e6:.0f} mm^2; tray hull "
                f"{np.round(self.hull.extents * 1000, 1)} mm; stem tip at ({o[0]:.1f}, "
                f"{o[1]:.1f}, {o[2]:.1f}) mm, stem r {self.stem['radius'] * 1000:.2f} mm "
                f"leaning {self.stem['lean_deg']:.2f} deg")


def stem_tip_frame(mesh):
    """
    The tip of the plate's stem as a frame in the CAD frame (4x4, metres) --
    published as T_cam_stem_tip, the thing to put into the fixture's hole:
      origin  the centre of the stem's flat bottom face, on the stem's axis
      +Z      along the stem's axis, up into the plate. The stem is not square
              to the tray: its axis leans 3.000 deg, the top towards +Y
      +X      the CAD's X, across the fins; +Y = Z x X, away from the notch
    The same axes as the fixture runner's hole frame (its hole is the same
    3-deg cylinder, 8.0 mm to this 7.5): seated, the tip lies on the hole's
    axis, 17.00 mm down it, with the axes equal
    (perception/make_tibial_fixture_assets.py checks this).

    The axis is a cylinder fitted to the mesh's vertices on the round back of
    the stem (16-34 mm below the rim, y > 6.5 mm: clear of the tray's fillet,
    the fins and the rounded tip): r 7.500 mm, leaning 3.000 deg, every vertex
    on it to under a micron. The bottom face is the down-facing faces square to
    it. Returns (T, info: radius, lean_deg, fit_mm, face_deg, length).
    """
    V = np.asarray(mesh.vertices, float)
    p0, axis, r, worst = fit_cylinder(V[(V[:, 2] < -0.016) & (V[:, 2] > -0.034) & (V[:, 1] > 0.0065)],
                                      0.0075)
    n, c, a = mesh.face_normals, mesh.triangles_center, mesh.area_faces
    bot = (n @ -axis > 0.995) & (c[:, 2] < -0.035)
    if bot.sum() < 10:
        raise ValueError("no flat stem bottom found: is this the tibial plate mesh?")
    nb = (n[bot] * a[bot, None]).sum(0)
    nb /= np.linalg.norm(nb)
    cb = (c[bot] * a[bot, None]).sum(0) / a[bot].sum()
    tip = p0 + axis * (nb @ (cb - p0)) / (nb @ axis)               # the axis meets the face
    x = np.array([1.0, 0.0, 0.0]) - axis[0] * axis
    x /= np.linalg.norm(x)
    T = make_T(np.column_stack([x, np.cross(axis, x), axis]), tip)
    return T, dict(radius=r, lean_deg=float(np.degrees(np.arccos(axis[2]))), fit_mm=worst * 1000,
                   face_deg=float(np.degrees(np.arccos(np.clip(-nb @ axis, -1, 1)))),
                   length=float((Z_UNDER - tip[2]) / axis[2]))     # tip to the tray's underside


def fit_cylinder(P, r0):
    """
    A cylinder through points P (N, 3) whose axis is near the Z axis: least
    squares on each point's distance to the axis minus the radius. Returns
    (a point on the axis at z = 0, unit axis pointing +Z, radius, worst
    |residual|). Also used by perception/make_tibial_fixture_assets.py for the
    fixture's hole, so the stem and the hole are measured the same way.
    """
    from scipy.optimize import least_squares
    P = np.asarray(P, float)
    c = P.mean(0)

    def axis_of(p):
        u = np.array([p[1], p[3], 1.0])
        return np.array([p[0], p[2], 0.0]), u / np.linalg.norm(u)

    def res(p):
        p0, u = axis_of(p)
        return np.linalg.norm(np.cross(P - p0, u), axis=1) - p[4]

    sol = least_squares(res, [c[0], 0.0, c[1] - 0.64 * r0, 0.0, r0])   # P: the back half
    p0, u = axis_of(sol.x)
    return p0, u, float(sol.x[4]), float(np.abs(sol.fun).max())


def project(K, T, P):
    """Pixel coordinates (N,2) and depth (N,) of object-frame points P."""
    Q = (T[:3, :3] @ np.asarray(P, float).T + T[:3, 3:4]).T
    z = Q[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (K @ (Q.T / z))[:2].T
    return uv, z


# ==============================================================================
# Appearance and detection
# ==============================================================================

def metal_mask(rgb, v_min, s_max):
    """
    Light and unsaturated: the plate, and unavoidably the white table too. Hue
    is not used -- on a grey surface it is noise. What this does reject is the
    black fixture, cables and the green cube, which is its job inside
    assess_pose (the plate silhouette measured 79-96% metal over 281 frames).
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return ((hsv[..., 2] > v_min) & (hsv[..., 1] < s_max)).astype(np.uint8) * 255


def shape_descriptors(mask):
    """
    solidity  area / convex hull area. CAD outline 0.95, floor 0.91
    aspect    long / short side of the rotated bounding box. CAD 1.44 face on;
              tilting the plate stretches or squeezes it
    notch     depth of the deepest dent in the outline / the short side.
              CAD 0.17 (outline) and 0.23 (floor); a convex blob reads ~0
    """
    cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not cnts:
        return dict(solidity=0.0, aspect=0.0, notch=0.0)
    c = max(cnts, key=cv2.contourArea)
    a, ha = cv2.contourArea(c), cv2.contourArea(cv2.convexHull(c))
    (_, (w, h), _) = cv2.minAreaRect(c)
    short = max(min(w, h), 1.0)
    # A 1 px simplification first: convexityDefects throws on the
    # self-touching contours a ragged mask produces.
    cs = cv2.approxPolyDP(c, 1.0, True)
    try:
        d = cv2.convexityDefects(cs, cv2.convexHull(cs, returnPoints=False))
    except cv2.error:
        d = None
    deep = 0.0 if d is None else float(d[:, 0, 3].max()) / 256.0
    return dict(solidity=a / max(ha, 1.0), aspect=max(w, h) / short, notch=deep / short)


def detect_plate(rgb, depth_m, K, geom, cfg, avoid=()):
    """
    SEARCH-stage detector. Same contract as the cube runner's detect_cube: one
    connected component or None, plus an info dict whose `reason` says why --
    for the candidate that got furthest through the gates, which is almost
    always the plate, rather than for whatever was tested last.

    depth_m may be None (a colour-only replay): the size gate is then skipped
    and info["size_checked"] is False.
    """
    H, W = rgb.shape[:2]
    f = 0.5 * (K[0, 0] + K[1, 1])
    metal = metal_mask(rgb, cfg.metal_v_min, cfg.metal_s_max)
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred, canny = {}, {}
    best, best_key = dict(reason="no light, unsaturated blob", area=0, level=-1, z=0.0,
                          depth_px=0, area_ratio=0.0, solidity=0.0, aspect=0.0, notch=0.0,
                          size_checked=depth_m is not None), (-1, 0)

    def note(stage, area, info, reason):
        nonlocal best, best_key
        if (stage, area) > best_key:
            best, best_key = dict(info, reason=reason), (stage, area)

    for level, (blur, lo, hi, dil, r) in enumerate(RUNGS):
        if blur not in blurred:
            blurred[blur] = cv2.GaussianBlur(grey, (blur, blur), 0)
        key = (blur, lo, hi)
        if key not in canny:
            canny[key] = cv2.Canny(blurred[blur], lo, hi)
        cand = cv2.bitwise_and(metal, cv2.bitwise_not(cv2.dilate(canny[key], disk(dil))))
        if r:
            cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, disk(r))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, 4)
        tried = 0
        for idx in 1 + np.argsort(-stats[1:, cv2.CC_STAT_AREA]):
            x, y, w, h, area = (int(v) for v in stats[idx, :5])
            info = dict(area=area, level=level, z=0.0, depth_px=0, area_ratio=0.0,
                        solidity=0.0, aspect=0.0, notch=0.0, size_checked=depth_m is not None)
            if area < cfg.min_area:
                note(0, area, info, f"blob too small ({area} px < {cfg.min_area})")
                break                                  # the rest are smaller still
            # Pieces of table touching the frame edge are often the biggest blobs
            # of all; skipping them must not use up --max-candidates.
            if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
                continue                               # the table, or cut off by the frame
            cx, cy = x + w / 2.0, y + h / 2.0
            if any((cx - au) ** 2 + (cy - av) ** 2 < ar ** 2 for au, av, ar in avoid):
                note(0, area, info, "recently rejected here")
                continue
            tried += 1
            if tried > cfg.max_candidates:
                break

            mask = fill_holes((labels == idx).astype(np.uint8) * 255)
            info.update(shape_descriptors(mask))
            if not cfg.solidity_lo <= info["solidity"] <= cfg.solidity_hi:
                note(1, area, info, f"wrong shape: solidity {info['solidity']:.2f} "
                                    f"(want {cfg.solidity_lo:g}-{cfg.solidity_hi:g})")
                continue
            if not cfg.aspect_lo <= info["aspect"] <= cfg.aspect_hi:
                note(1, area, info, f"wrong shape: {info['aspect']:.1f}:1 "
                                    f"(want {cfg.aspect_lo:g}-{cfg.aspect_hi:g})")
                continue
            if not cfg.notch_lo <= info["notch"] <= cfg.notch_hi:
                note(1, area, info, f"no notch ({info['notch']:.2f}, want "
                                    f"{cfg.notch_lo:g}-{cfg.notch_hi:g})")
                continue

            if depth_m is not None:
                d = depth_m[mask > 0]
                good = d[(d > cfg.z_min) & (d < cfg.z_max)]
                info["depth_px"] = int(good.size)
                if good.size < cfg.min_depth_px:
                    note(2, area, info, f"no depth on blob ({good.size} px < "
                                        f"{cfg.min_depth_px})")
                    continue
                z = float(np.median(good))
                info["z"] = z
                info["area_ratio"] = float(np.count_nonzero(mask)) / (
                    geom.outline_area * (f / z) ** 2)
                if not cfg.area_lo <= info["area_ratio"] <= cfg.area_hi:
                    note(3, area, info, f"wrong size for {z * 100:.0f} cm "
                                        f"({info['area_ratio']:.2f}x the plate)")
                    continue
            # The cut ate up to `dil` px off the blob; give them back.
            return cv2.dilate(mask, disk(dil + 1)), dict(info, reason="ok")
    return None, best


class PlateYolo:
    """
    The plate's YOLO segmentation model (perception/train_plate_yolo.py, --yolo):
    called on a BGR frame, [(mask uint8 0/255, confidence)], most confident
    first. Needs ultralytics; nothing else here does.
    """

    def __init__(self, path, conf=0.5, imgsz=640):
        import ultralytics
        if tuple(int(v) for v in ultralytics.__version__.split(".")[:2]) < (8, 4):
            raise SystemExit(
                f"--yolo needs ultralytics 8.4 or newer (the model is YOLO26); this Python has "
                f"{ultralytics.__version__} ({os.path.dirname(ultralytics.__file__)}). In the "
                f"FoundationPose container run:  PYTHONPATH=/tmp/ul84 python "
                f"fp_realsense_tibial_plate.py --yolo")
        from ultralytics import YOLO
        self.model, self.conf, self.imgsz = YOLO(path), conf, imgsz

    def __call__(self, bgr):
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        if r.masks is None or not len(r.boxes):
            return []
        out = []
        for k in np.argsort(-r.boxes.conf.cpu().numpy()):
            m = np.zeros(bgr.shape[:2], np.uint8)
            cv2.fillPoly(m, [np.round(r.masks.xy[k]).astype(np.int32)], 255)
            out.append((m, float(r.boxes.conf[k])))
        return out


def detect_plate_yolo(bgr, depth_m, K, geom, cfg, yolo, avoid=()):
    """
    detect_plate with the YOLO model finding the plate: the same (mask, info).
    The mask is the model's -- the whole tray, where detect_plate's is usually
    the floor inside the rim -- then the same size gate on the depth. A place
    registration rejected lately (`avoid`) goes after the other instances, not
    out: the model's plate is nearly always the plate, and a registration
    rejected there is worth trying again (on the 2026-11-03 recording a third
    of first attempts were right poses refused by the rim check), where the
    colour detector moved on to its next candidate.
    """
    f = 0.5 * (K[0, 0] + K[1, 1])
    blank = dict(reason="YOLO: no plate", area=0, level=-1, z=0.0, depth_px=0, area_ratio=0.0,
                 solidity=0.0, aspect=0.0, notch=0.0, size_checked=depth_m is not None, conf=0.0)
    best = blank

    def rejected_here(mask):
        ys, xs = np.nonzero(mask)
        return any((xs.mean() - au) ** 2 + (ys.mean() - av) ** 2 < ar ** 2 for au, av, ar in avoid)
    found = sorted(yolo(bgr), key=lambda mc: rejected_here(mc[0]))   # stable: by confidence within
    for mask, conf in found:
        ys, xs = np.nonzero(mask)
        info = dict(blank, area=int(len(xs)), conf=conf, **shape_descriptors(mask))
        if depth_m is not None:
            d = depth_m[mask > 0]
            good = d[(d > cfg.z_min) & (d < cfg.z_max)]
            info["depth_px"] = int(good.size)
            if good.size < cfg.min_depth_px:
                best = dict(info, reason=f"YOLO plate ({conf:.2f}) has no depth ({good.size} px)")
                continue
            z = float(np.median(good))
            info.update(z=z, area_ratio=len(xs) / (geom.outline_area * (f / z) ** 2))
            if not cfg.area_lo <= info["area_ratio"] <= cfg.area_hi:
                best = dict(info, reason=f"YOLO plate ({conf:.2f}) the wrong size for "
                                         f"{z * 100:.0f} cm ({info['area_ratio']:.2f}x)")
                continue
        return mask, dict(info, reason=f"ok (YOLO {conf:.2f})")
    return None, best


# ==============================================================================
# Registration check: does the CAD rim land on the image's edges?
# ==============================================================================

class EdgeMap:
    """
    The image's Canny edges (rung 0's), with the distance from every pixel to
    the nearest one and that edge's gradient direction.

    roi=(x0, y0, x1, y1) computes all of it on that window only -- what the
    per-frame identity check uses. Lookups outside the window count as "no
    edge near". max_px > 0 halves the resolution of a window bigger than that
    (the plate filling the frame at pre-grasp range, where its rim is large
    anyway): 14 ms -> ~4 ms worst case. Distances stay in full-size pixels.
    """

    def __init__(self, rgb, roi=None, max_px=0):
        H, W = rgb.shape[:2]
        x0, y0, x1, y1 = (0, 0, W, H) if roi is None else roi
        grey = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
        self.s = 0.5 if max_px and grey.size > max_px else 1.0
        if self.s != 1.0:
            grey = cv2.resize(grey, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA)
        grey = cv2.GaussianBlur(grey, (5, 5), 0)
        edges = cv2.Canny(grey, RUNGS[0][1], RUNGS[0][2])
        self.dist, lab = cv2.distanceTransformWithLabels(
            255 - edges, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)
        # DIST_LABEL_PIXEL numbers the zero pixels (the edges) 1.. in raster order.
        ev, eu = np.nonzero(edges)
        g = np.stack([gx[ev, eu], gy[ev, eu]], 1)
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
        self.grad = np.vstack([np.zeros((1, 2), np.float32), g.astype(np.float32)])
        if not len(ev):                       # no edges at all: everything is far
            self.dist = np.full(edges.shape, 1e6, np.float32)
        self.label = lab
        self.x0, self.y0 = x0, y0
        self.shape = (H, W)                   # of the whole image

    def hits(self, u, v, n_img, tol_px, cos_min):
        """Edge within tol_px of integer pixels (u, v), running along n_img's normal."""
        h, w = self.dist.shape
        cu, cv_ = u - self.x0, v - self.y0
        if self.s != 1.0:
            cu, cv_ = (np.round(cu * self.s).astype(int), np.round(cv_ * self.s).astype(int))
        inb = (cu >= 0) & (cu < w) & (cv_ >= 0) & (cv_ < h)
        cu, cv_ = np.where(inb, cu, 0), np.where(inb, cv_, 0)
        g = self.grad[self.label[cv_, cu]]
        return inb & (self.dist[cv_, cu] <= tol_px * self.s) & (
            np.abs(np.sum(g * n_img, axis=-1)) >= cos_min)


def rim_roi(T, K, geom, shape, margin):
    """Pixel window around the projected rim, or None if it is off the image."""
    uv, z = project(K, T, geom.rim_pts)
    uv = uv[(z > 1e-3) & np.isfinite(uv).all(axis=1)]
    if not len(uv):
        return None
    H, W = shape[:2]
    x0, y0 = np.floor(uv.min(0) - margin).astype(int)
    x1, y1 = np.ceil(uv.max(0) + margin).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    return (x0, y0, x1, y1) if x1 - x0 > 8 and y1 - y0 > 8 else None


def outline_score(T, K, geom, edges, tol_px, max_angle_deg=30.0, depth_m=None,
                  occl_tol=0.012, search_px=0, search_step=2):
    """
    (rim, notch, visible): the fractions of projected rim points -- all of
    them, and those on the notch -- that have an image edge within tol_px
    running the same way (gradient within max_angle_deg of the rim's own
    normal), counted over the VISIBLE rim points; and what fraction of the rim
    is visible: in frame and, when depth_m is given, not behind something
    nearer than the rim by more than occl_tol (a gripper, a hand). rim is NaN
    below 20 visible points, notch below 10.

    Both scores are needed. The polished rim makes strong edges against the
    table, the fixture and the floor alike, so the right pose scores high on
    `rim` whatever the background, and a pose somewhere else scores low. But
    the plate is close to an oval, so a pose turned 180 deg about its own axis,
    or fitted to an oval white mouse, still lines up along most of the outline
    -- the notch is where they differ, and it gets its own score.

    search_px > 0 also tries the rim shifted by up to that many pixels (in
    steps of search_step) and reports the best shift: a cheap stand-in for
    snap_to_edges that absorbs a tracker's few-pixel error.
    """
    H, W = edges.shape
    nan = float("nan")
    uv, z = project(K, T, geom.rim_pts)
    uv2, _ = project(K, T, geom.rim_pts + 0.001 * geom.rim_normals)
    ok = np.isfinite(uv).all(axis=1) & np.isfinite(uv2).all(axis=1) & (z > 1e-3)
    ok &= (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
    u = np.round(np.where(ok, uv[:, 0], 0)).astype(int)
    v = np.round(np.where(ok, uv[:, 1], 0)).astype(int)
    if depth_m is not None:
        d = depth_m[v, u]
        ok &= ~((d > 0) & (d < z - occl_tol))          # something in front of the rim
    visible = float(ok.mean())
    if ok.sum() < 20:
        return nan, nan, visible
    u, v, notch = u[ok], v[ok], geom.notch[ok]
    n_img = uv2[ok] - uv[ok]
    n_img /= np.maximum(np.linalg.norm(n_img, axis=1, keepdims=True), 1e-9)
    cos_min = np.cos(np.deg2rad(max_angle_deg))
    if search_px > 0:
        s = np.arange(-search_px, search_px + 1, search_step)
        du, dv = (a.ravel()[:, None] for a in np.meshgrid(s, s))
        hit = edges.hits(u[None] + du, v[None] + dv, n_img[None], tol_px, cos_min)
        hit = hit[int(np.argmax(hit.sum(axis=1)))]
    else:
        hit = edges.hits(u, v, n_img, tol_px, cos_min)
    return (float(hit.mean()), float(hit[notch].mean()) if notch.sum() >= 10 else nan,
            visible)


def turned(T):
    """The pose turned 180 deg about the plate's own +Z, through the tray-top
    centre: the outline lands almost on itself, the notch on the far side."""
    return np.asarray(T, float) @ np.diag([-1.0, -1.0, 1.0, 1.0])


def snap_to_edges(T, K, geom, edges, max_mm, max_deg):
    """
    The pose nearest T, within max_mm and max_deg, whose projected rim lies
    closest to the image's edges: the mean distance from each in-frame rim
    point to the nearest edge, clipped at 10 px, minimised by Powell.

    Used only to SCORE a registration, never published. Scoring FoundationPose's
    pose as returned conflates "wrong object" with "right object, 2 mm off":
    on 7 real frames, a 2 mm / 2 deg error alone dropped the rim score from
    62-93% to 52-70%, into the range a wedge of table between the fixture bars
    reached (29-37%). Snapping first scores the best nearby fit instead.
    The bounds keep it from wandering onto other edges or shrinking the rim
    onto one of them.
    """
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation
    H, W = edges.shape
    T = np.asarray(T, float)
    o = T[:3, 3]

    def pose(x):
        dR = Rotation.from_rotvec(np.deg2rad(x[:3])).as_matrix()
        return make_T(dR @ T[:3, :3], o + x[3:] / 1000.0)

    def cost(x):
        uv, z = project(K, pose(x), geom.rim_pts)
        inb = ((z > 1e-3) & (uv[:, 0] >= 0) & (uv[:, 0] < W - 1)
               & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1))
        if inb.sum() < 0.5 * len(uv):
            return 20.0
        d = edges.dist[np.round(uv[inb, 1]).astype(int), np.round(uv[inb, 0]).astype(int)]
        return float(np.minimum(d, 10.0).mean()) + 10.0 * (1.0 - inb.mean())

    b = [(-max_deg, max_deg)] * 3 + [(-max_mm, max_mm)] * 3
    r = minimize(cost, np.zeros(6), method="Powell", bounds=b,
                 options=dict(xtol=1e-3, ftol=1e-4, maxfev=3000))
    return pose(r.x), float(r.fun)


def verify_registration(T, K, geom, edges, cfg):
    """
    Is this the plate, and which way round? Returns (ok, T_out, reason, info).

    Both T and T turned 180 deg about +Z are snapped to the image edges and
    scored. If the turned pose puts the notch on the edges clearly better
    (by --notch-margin) it is the answer -- FoundationPose had the plate the
    wrong way round -- and T_out is the turned pose (unsnapped). Then the
    winner must put --min-outline of the whole rim, and --min-notch of the
    notch, on image edges, and beat the other way round at the notch by
    --notch-margin; a pose on something that is not the plate fails here,
    because no way round fits.

    Calibrated on real frames (the CAD rim fitted to the recording's edges):
    snapped right poses scored 62-93% of the rim and 58-100% of the notch;
    the same poses turned round 10-53% of the notch; a wedge of table between
    the fixture bars 29-37% of the rim.
    """
    T_s, _ = snap_to_edges(T, K, geom, edges, cfg.snap_mm, cfg.snap_deg)
    T_t, _ = snap_to_edges(turned(T), K, geom, edges, cfg.snap_mm, cfg.snap_deg)
    a = outline_score(T_s, K, geom, edges, cfg.outline_tol, cfg.edge_angle)
    b = outline_score(T_t, K, geom, edges, cfg.outline_tol, cfg.edge_angle)
    info = dict(rim=a[0], notch=a[1], turned_rim=b[0], turned_notch=b[1], turned=False)
    if min(a[2], b[2]) < 0.5:
        return False, T, "the rim is mostly out of frame, cannot verify", info
    if not (np.isfinite(a[1]) and np.isfinite(b[1])):
        return False, T, "the notch is out of frame, cannot verify", info
    T_out = T
    if b[1] > a[1] + cfg.notch_margin:
        T_out, info["turned"] = turned(T), True
        a, b = b, a
        info.update(rim=a[0], notch=a[1], turned_rim=b[0], turned_notch=b[1])
    if a[0] < cfg.min_outline:
        return False, T_out, (f"rim does not match the image edges ({a[0]:.0%} < "
                              f"{cfg.min_outline:.0%})"), info
    if a[1] < cfg.min_notch:
        return False, T_out, (f"notch does not match the image edges ({a[1]:.0%} < "
                              f"{cfg.min_notch:.0%})"), info
    if a[1] - b[1] < cfg.notch_margin:
        return False, T_out, (f"cannot tell which way round (notch {a[1]:.0%} vs "
                              f"{b[1]:.0%} turned)"), info
    return True, T_out, "ok", info


def track_identity(T, K, geom, rgb, depth_m, cfg):
    """
    Every tracked frame: is the pose still ON THE PLATE? Returns
    (ok, wrong, reason, (rim, notch, visible)).

    The depth gates cannot answer this. The tray is a 6.5 mm slab and the
    white table is as light and grey as the plate, so a pose that has slid
    onto the table fits its depth and its colour perfectly (support 95-100%,
    metal 89-100% in the two screenshots of exactly that). What the table does
    not have is the rim: those poses put 15% and 0% of it on image edges.

    Only the rim points nothing is in front of are counted, so a gripper or a
    hand over part of the plate does not count against it; a few pixels of
    tracking error are absorbed by the shifted search (--track-search-px).
    `wrong` is True when the pose is on something else (time to put the
    tracker back on its last good pose), False when the plate is merely too
    hidden to judge (--min-visible), which is not evidence against the pose.
    """
    nan3 = (float("nan"), float("nan"), 0.0)
    roi = rim_roi(T, K, geom, rgb.shape, cfg.track_search_px + 12)
    if roi is None:
        return False, False, "the plate is out of frame", nan3
    s = outline_score(T, K, geom, EdgeMap(rgb, roi, max_px=120_000), cfg.outline_tol,
                      cfg.edge_angle, depth_m, cfg.depth_tol, cfg.track_search_px)
    if s[2] < cfg.min_visible:
        return False, False, f"rim mostly hidden or out of frame ({s[2]:.0%} visible)", s
    if s[0] < cfg.track_min_rim:
        return False, True, (f"not on the plate: {s[0]:.0%} of the visible rim on image "
                             f"edges (< {cfg.track_min_rim:.0%})"), s
    return True, False, "ok", s


def notch_mouth(mask):
    """
    The blob's deepest dent, read as the plate's notch: (centroid uv, unit
    vector along the mouth from lip to lip, unit vector out of the mouth),
    or None if the blob has no dent.

    The lips are the dent's two hull corners -- sharp, and where they are does
    not depend on how much of the floor the blob covers. The bottom of the dent
    is not used except for which side is "out": the notch is a wide U with a
    flat bottom, so its deepest pixel sits at whichever corner is a pixel
    deeper, and aiming at it read the plate's turn 30-60 deg off on real frames.
    """
    cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    m = cv2.moments(c)
    if m["m00"] < 1.0:
        return None
    cen = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
    cs = cv2.approxPolyDP(c, 1.0, True)
    try:
        d = cv2.convexityDefects(cs, cv2.convexHull(cs, returnPoints=False))
    except cv2.error:
        return None
    if d is None:
        return None
    s, e, f, _ = d[int(np.argmax(d[:, 0, 3])), 0]
    a, b, far = (cs[k, 0].astype(float) for k in (s, e, f))
    chord = b - a
    n = np.linalg.norm(chord)
    if n < 3.0:
        return None
    chord /= n
    out = np.array([-chord[1], chord[0]])
    if out @ (far - 0.5 * (a + b)) > 0:          # the dent's bottom is inward
        out = -out
    return cen, chord, out


def _rot_about_optical_axis(theta):
    c, s = np.cos(theta), np.sin(theta)
    R = np.zeros((len(theta), 3, 3))
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1.0
    return R


def fast_hypotheses(grid, mask, depth_m, K, geom, k, dedupe_deg=12.0):
    """
    A short list of registration rotations, from what the detector already
    knows. Returns ((n,4,4) rotations, IoU of each with the blob) or None.

    FoundationPose's grid has to cover every in-plane rotation (6 per
    viewpoint, 60 deg apart) because it knows nothing about the object in the
    image. The blob's notch says which way the plate is turned in the image,
    so each grid rotation is turned about the optical axis until its projected
    notch mouth lies along the blob's, opening the same way; the 6 in-plane
    copies of a viewpoint then collapse into one. What is left (~25
    viewpoints) is ranked by how well the projected tray floor overlaps the
    blob, and the best k are registered -- the cube's 24 symmetries cut its
    grid to ~11 the same way. If the notch was misread, verify_registration
    rejects the result, and the caller falls back to the whole grid on the
    next attempt.
    """
    nm = notch_mouth(mask)
    if nm is None:
        return None
    (cu, cv_), chord_m, out_m = nm
    d = depth_m[mask > 0]
    d = d[(d > 0.03) & (d < 2.0)]
    if d.size < 20:
        return None
    t0 = np.linalg.inv(K) @ np.array([cu, cv_, 1.0]) * float(np.median(d))
    want = np.arctan2(chord_m[1], chord_m[0])
    lips = geom.notch_lips
    mid = lips.mean(0)
    out_obj = np.array([mid[0], mid[1], 0.0]) / max(np.linalg.norm(mid[:2]), 1e-9)

    def px(R, P):                                    # (N,3,3), (3,) -> (N,2)
        q = (t0[None] + R @ P) @ K.T
        return q[:, :2] / q[:, 2:3]

    R = np.asarray(grid, float)[:, :3, :3]
    for _ in range(2):                       # twice: perspective makes it inexact
        ch = px(R, lips[1]) - px(R, lips[0])
        th = want - np.arctan2(ch[:, 1], ch[:, 0])
        R = _rot_about_optical_axis(th) @ R
        o = px(R, mid + 0.01 * out_obj) - px(R, mid)
        flip = (o @ out_m) < 0                       # mouth opening the wrong way
        R[flip] = _rot_about_optical_axis(np.full(flip.sum(), np.pi)) @ R[flip]

    keep = []
    cos_min = np.cos(np.deg2rad(dedupe_deg))
    for i in range(len(R)):
        if all((np.trace(R[i] @ R[j].T) - 1) / 2 < cos_min for j in keep):
            keep.append(i)

    x, y, w, h = cv2.boundingRect((mask > 0).astype(np.uint8))
    pad = max(w, h)
    x0, y0 = x - pad, y - pad
    blob = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    blob[pad:pad + h, pad:pad + w] = mask[y:y + h, x:x + w] > 0
    floor = geom.rim_loops[1] if len(geom.rim_loops) > 1 else geom.rim_loops[0]
    ious = []
    for i in keep:
        uv, _ = project(K, make_T(R[i], t0), floor)
        mm = cv2.moments(uv.astype(np.float32))
        if abs(mm["m00"]) < 1.0:
            ious.append(0.0)
            continue
        uv = uv - [mm["m10"] / mm["m00"], mm["m01"] / mm["m00"]] + [cu, cv_] - [x0, y0]
        poly = np.zeros_like(blob)
        cv2.fillPoly(poly, [np.round(uv).astype(np.int32)], 1)
        inter = np.count_nonzero(poly & blob)
        ious.append(inter / max(np.count_nonzero(poly | blob), 1))
    order = np.argsort(ious)[::-1][:k]
    out = np.tile(np.eye(4), (len(order), 1, 1))
    out[:, :3, :3] = R[np.array(keep)[order]]
    return out, np.array(ious)[order]


def register_plate(estimator, grid, rgb, depth_m, depth_fp, K, mask, geom, cfg, metal,
                   fast=True):
    """
    One registration attempt, start to finish. Returns a dict:
      ok, T, reason, q (assess_pose), verify (verify_registration's info),
      n_hyp, fast (whether the short list was used), seconds.
    `grid` is the facing grid (torch, as prune_hypotheses left it); the
    estimator's rot_grid is put back to it afterwards whatever happens.
    """
    t_start = time.perf_counter()
    sel = None
    if fast and cfg.fast_hypotheses > 0:
        sel = fast_hypotheses(grid.cpu().numpy(), mask, depth_m, K, geom, cfg.fast_hypotheses)
    try:
        if sel is not None:
            import torch
            estimator.rot_grid = torch.as_tensor(sel[0], device=grid.device, dtype=grid.dtype)
        n_hyp = len(estimator.rot_grid)
        T = estimator.register(K=K, rgb=rgb, depth=depth_fp, ob_mask=(mask > 0),
                               iteration=cfg.reg_iters)
    finally:
        estimator.rot_grid = grid
    ok, why, vinfo = True, "ok", None
    if not cfg.no_verify:
        # First: is it the plate, and which way round? This may turn the pose
        # 180 deg, so the depth gates come after.
        ok, T_v, why, vinfo = verify_registration(T, K, geom, EdgeMap(rgb), cfg)
        if ok and vinfo["turned"]:
            T = T_v
            apply_pose(estimator, T)
    q = assess_pose(T, K, depth_m, rgb, geom.hull.extents / 2, cfg, shape=geom.hull,
                    appearance=metal, appearance_label="metal", object_label="plate")
    if ok and not q["ok"]:
        ok, why = False, q["reason"]
    if not ok:
        estimator.pose_last = None
    return dict(ok=ok, T=T, reason=why, q=q, verify=vinfo, n_hyp=n_hyp,
                fast=sel is not None, seconds=time.perf_counter() - t_start)


def track_plate(estimator, rgb, depth_m, depth_fp, K, geom, cfg, metal):
    """
    One tracked frame. Returns (T, q, outline, wrong): q is assess_pose's
    verdict with the identity check folded in, outline (rim, notch, visible)
    from track_identity, and wrong=True when the evidence says the pose is on
    something else -- not merely hidden -- so the caller should put the
    tracker back on its last good pose rather than refine from this one.
    """
    T = estimator.track_one(rgb=rgb, depth=depth_fp, K=K, iteration=cfg.fp_iters)
    q = assess_pose(T, K, depth_m, rgb, geom.hull.extents / 2, cfg, shape=geom.hull,
                    appearance=metal, appearance_label="metal", object_label="plate")
    ok_id, wrong_id, why_id, outline = track_identity(T, K, geom, rgb, depth_m, cfg)
    wrong = wrong_id or (not q["ok"] and q["reason"].startswith(("depth disagrees",
                                                                  "not metal")))
    if q["ok"] and not ok_id:
        q = dict(q, ok=False, reason=why_id)
    return T, q, outline, wrong


def prune_hypotheses(estimator, facing_max):
    """
    Keep the registration hypotheses whose +Z (out of the tray) points towards
    the camera, i.e. whose camera-z component is at most facing_max. The rest
    are the plate seen from underneath, which never happens in the fixture.
    Rotations are the same for FoundationPose's centred mesh as for ours.
    Works on a torch or numpy rot_grid. Returns (kept, total).
    """
    R = estimator.rot_grid[:, :3, :3]
    keep = R[:, 2, 2] <= facing_max
    total = len(keep)
    estimator.rot_grid = estimator.rot_grid[keep]
    return int(keep.sum()), total


def draw_rim(img, K, T, geom, colour):
    for P in geom.rim_loops:
        uv, z = project(K, T, P)
        if np.any(z <= 0.01):
            return
        cv2.polylines(img, [np.round(uv).astype(np.int32)], True, colour, 2, cv2.LINE_AA)


def draw_stem(img, K, T_cam_stem, geom):
    """T_cam_stem_tip: the stem's axis up to the tray (yellow), its radius at the
    tip, and the tip's X/Y/Z axes."""
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    r = geom.stem["radius"]
    P = np.column_stack([r * np.cos(a), r * np.sin(a), np.zeros_like(a)])
    uv, z = project(K, T_cam_stem, np.vstack([P, [[0, 0, 0], [0, 0, geom.stem["length"]]]]))
    if np.any(z <= 0.01):
        return
    uv = np.round(uv).astype(np.int32)
    cv2.polylines(img, [uv[:-2]], True, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.line(img, tuple(uv[-2]), tuple(uv[-1]), (0, 255, 255), 2, cv2.LINE_AA)
    draw_projected_axes(img, K, T_cam_stem, 0.02)
    cv2.circle(img, tuple(uv[-2]), 3, (0, 255, 255), -1, cv2.LINE_AA)


# ==============================================================================
# CLI
# ==============================================================================

def build_parser():
    """The cube runner's parser with the plate's asset and gates as defaults."""
    p = fp.build_parser()
    p.description = __doc__
    p.set_defaults(
        mesh=DEFAULT_MESH,
        symmetry="",          # none: no rotation maps the plate onto itself
        max_px=2500,          # the hull depth model costs planes x pixels per frame
        min_area=1200,        # px; the floor alone is ~1800 px at 50 cm
        # The ring-relief gate is off. It compares a ring just outside the
        # silhouette with the depth inside, which works for a compact cube. The
        # plate is 72 mm across and seen at a slant, so across its own width the
        # depth already spans +-18 mm at 45 deg: the ring's near side is closer
        # than the plate's centre and its far side farther, and the reading is
        # the tilt and the percentile, not whether the plate stands proud. The
        # job it does for the cube -- rejecting a pose lying in a same-coloured
        # table -- is done here by verify_registration: a pose on bare table
        # does not put the rim on the rim (at most 23% of it, measured).
        min_relief=-np.inf,
        # Over 281 frames the plate silhouette measured 79-96% metal (median
        # 96%); the black fixture is ~0%. In the bright 2026-11-03 room within
        # 12 cm only ~48% of it is (the polished rim and walls mirror the green
        # mat): 0.50 refused the right pose in 54% of those frames, 0.30 in 4%.
        # A pose slid onto the mat or the block still reads ~0%.
        min_green=0.30,
        # Blob area / (top outline area x (f/z)^2). The floor alone is 0.81x,
        # tilting multiplies by cos(tilt), and the blob halo adds a little.
        area_lo=0.30, area_hi=1.30,
    )
    for a in p._actions:
        if a.dest == "mesh":
            a.help = "plate mesh, metres, CAD frame (perception/make_tibial_plate_assets.py)"
        elif a.dest == "symmetry":
            a.help = "optional symmetry file; the plate has none, and none is the default"
        elif a.dest == "no_symmetry":
            a.help = "ignored: the plate declares no symmetry anyway"
        elif a.dest == "area_lo":
            a.help = "x the plate's top outline area at the blob's depth"
        elif a.dest == "min_green":
            a.help = "metal (light, unsaturated) fraction of the visible plate"

    g = p.add_argument_group("tibial plate: detection")
    g.add_argument('--metal-v-min', type=int, default=80, help="min HSV value of a plate pixel")
    g.add_argument('--metal-s-max', type=int, default=80,
                   help="max HSV saturation of a plate pixel (the floor reads ~24)")
    g.add_argument('--max-candidates', type=int, default=6,
                   help="largest N blobs tried per rung")
    g.add_argument('--solidity-lo', type=float, default=0.78)
    g.add_argument('--solidity-hi', type=float, default=0.96,
                   help="CAD outline 0.95, floor 0.91; a mouse read 0.98")
    g.add_argument('--aspect-lo', type=float, default=1.0)
    g.add_argument('--aspect-hi', type=float, default=3.2,
                   help="1.44 face on; 60 deg of tilt across the notch makes ~2.9")
    g.add_argument('--notch-lo', type=float, default=0.14,
                   help="deepest dent / short side. The plate read 0.17-0.36, a wedge "
                        "of table 0.10-0.11 (a white mouse 0.10, or 0.39 where its "
                        "cable makes a dent)")
    g.add_argument('--notch-hi', type=float, default=0.45)
    g.add_argument('--min-depth-px', type=int, default=150,
                   help="valid depth samples on a blob before its size is judged")

    g = p.add_argument_group("tibial plate: registration")
    g.add_argument('--hull-planes', type=int, default=64,
                   help="support directions of the tray hull depth model (plus the 6 axes)")
    g.add_argument('--facing-max', type=float, default=0.3,
                   help="keep registration hypotheses whose +Z has a camera-z component "
                        "at most this (negative = towards the camera)")
    g.add_argument('--all-hypotheses', action='store_true',
                   help="use FoundationPose's whole rotation grid, upside down included")
    g.add_argument('--no-verify', action='store_true',
                   help="accept any registration the depth gates pass")
    g.add_argument('--min-outline', type=float, default=0.50,
                   help="fraction of the projected rim (after snapping, see "
                        "verify_registration) that must land on image edges")
    g.add_argument('--min-notch', type=float, default=0.50,
                   help="the same, for the rim points on the notch")
    g.add_argument('--notch-margin', type=float, default=0.15,
                   help="the notch must fit this much better than with the plate turned "
                        "180 deg; turned is taken instead when IT wins by this much")
    g.add_argument('--outline-tol', type=float, default=4.0,
                   help="px from a rim point to an image edge that counts as on it")
    g.add_argument('--edge-angle', type=float, default=30.0,
                   help="deg the edge's direction may differ from the rim's")
    g.add_argument('--snap-mm', type=float, default=8.0,
                   help="how far the scoring snap may move the pose (mm)")
    g.add_argument('--snap-deg', type=float, default=8.0, help="...and turn it (deg)")
    g.add_argument('--fast-hypotheses', type=int, default=10,
                   help="register with this many rotations, turned so the notch lies "
                        "where the blob's does (fast_hypotheses), instead of the whole "
                        "facing grid (~150); after a rejected fast attempt the next one "
                        "uses the whole grid. On 25 real frames the nearest of the 10 was "
                        "3-18 deg from the truth in 22 (the whole grid: 7-25 deg), always "
                        "in the first 4. 0 = always the whole grid")
    g.add_argument('--reject-memory', type=float, default=3.0,
                   help="s a rejected registration's location is skipped by the detector")

    g = p.add_argument_group("tibial plate: tracking")
    g.add_argument('--track-min-rim', type=float, default=0.40,
                   help="every frame, this fraction of the VISIBLE rim must lie on image "
                        "edges, or the pose is not on the plate (track_identity). On 25 "
                        "real frames: poses moved 4-12 cm off the plate scored 31%% p95, "
                        "42%% p99; the plate with 2-4 mm / 2-4 deg of tracking error at "
                        "least 57%% (p5), with 6 mm / 6 deg 40%%")
    g.add_argument('--track-search-px', type=int, default=6,
                   help="px the rim may be shifted to find its edges, for tracking error")
    g.add_argument('--min-visible', type=float, default=0.35,
                   help="below this visible fraction of the rim (occluded or out of "
                        "frame) the pose cannot be vouched for and is not published")
    g.add_argument('--no-reanchor', action='store_true',
                   help="keep refining from a pose found to be off the plate, instead of "
                        "putting the tracker back on the last good one")

    g = p.add_argument_group("tibial plate: YOLO (the search in a bright or cluttered room)")
    g.add_argument('--yolo', metavar="WEIGHTS", nargs="?", const=DEFAULT_YOLO, default=None,
                   help="find the plate with the YOLO segmentation model instead of by colour "
                        "and edges (detect_plate); registration, its rim check and tracking "
                        "are the same. Without a path: "
                        + os.path.relpath(DEFAULT_YOLO, ROOT))
    g.add_argument('--yolo-conf', type=float, default=0.5, help="confidence a plate needs")
    g.add_argument('--yolo-imgsz', type=int, default=640)

    g = p.add_argument_group("tibial plate: replay (no camera, no GPU)")
    g.add_argument('--replay', metavar="DIR",
                   help="run the detector over a recording (colour.mp4 + meta.json, and "
                        "depth_u16.raw if it has one) and write a review video")
    g.add_argument('--replay-out', help="review video path (default: inside DIR)")
    g.add_argument('--replay-every', type=int, default=1, help="use every Nth frame")
    return p


# ==============================================================================
# Replay: the detector over a recording, no camera and no GPU
# ==============================================================================

def replay(args, geom, yolo=None):
    run = args.replay
    meta = json.load(open(os.path.join(run, "meta.json")))
    W, H = int(meta["width"]), int(meta["height"])
    K = np.asarray(meta["K"], float)
    depth, scale = None, meta.get("depth_scale")
    dpath = os.path.join(run, "depth_u16.raw")
    if os.path.exists(dpath) and scale:
        depth = np.memmap(dpath, np.uint16, "r").reshape(-1, H, W)
    cap = cv2.VideoCapture(os.path.join(run, "colour.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = args.replay_out or os.path.join(run, "plate_detect_review.mp4")
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"),
                         float(meta.get("fps", 30)) / max(args.replay_every, 1), (W, H))
    if not vw.isOpened():
        raise SystemExit(f"cannot write {out}; pass --replay-out <path>")
    print(f"[replay] {run}: {n} frames, "
          + (f"depth {depth.shape[0]} frames" if depth is not None else
             "COLOUR ONLY -- the size gate cannot run, so blobs of the wrong size are "
             "not rejected here (record with depth to replay the whole detector)"))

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
        mask, info = (detect_plate_yolo(bgr, dm, K, geom, args, yolo) if yolo is not None
                      else detect_plate(rgb, dm, K, geom, args))
        times.append(time.perf_counter() - t)
        hits.append(mask is not None)
        if mask is not None:
            levels[info["level"]] = levels.get(info["level"], 0) + 1
            bgr[mask > 0] = (0.45 * bgr[mask > 0] + 0.55 * np.array([0, 255, 0])).astype(np.uint8)
        else:
            r = re.sub(r"[-+]?\d+(\.\d+)?", "#", info["reason"].split(" (")[0])
            reasons[r] = reasons.get(r, 0) + 1
        put(bgr, f"frame {i}  {'FOUND' if mask is not None else 'not found'}: "
                 f"{info['reason']}", 0, (0, 255, 0) if mask is not None else (0, 165, 255))
        put(bgr, (f"YOLO {info.get('conf', 0.0):.2f}" if info["level"] < 0 else f"rung {info['level']}")
                 + f"  solidity {info['solidity']:.2f}  aspect "
                 f"{info['aspect']:.1f}  notch {info['notch']:.2f}  "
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
# Self-test: geometry and gates, no camera and no GPU
# ==============================================================================

def selftest():
    import trimesh
    from scipy.spatial.transform import Rotation as R
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")

    K = np.array([[436.37, 0, 422.44], [0, 435.14, 245.49], [0, 0, 1.0]])
    H, W = 480, 848
    cfg = build_parser().parse_args([])

    # --- the asset ------------------------------------------------------------
    mesh = trimesh.load(cfg.mesh, force="mesh")
    check("mesh in metres, CAD frame: 72 x 50 x 39.2 mm, rim top at z = 0",
          np.allclose(mesh.extents, [0.072, 0.050, 0.0392], atol=3e-4)
          and abs(mesh.bounds[1, 2]) < 5e-5, f"{np.round(mesh.extents * 1000, 1)} mm")
    check("watertight, coloured", mesh.is_watertight and mesh.visual.kind == "vertex")
    geom = PlateGeometry(mesh, cfg.hull_planes)
    check("rim edges found: an outer and an inner loop", len(geom.rim_loops) >= 2,
          geom.describe())
    check("top outline area matches the CAD (3013 mm^2)",
          abs(geom.outline_area * 1e6 - 3013) < 30, f"{geom.outline_area * 1e6:.0f} mm^2")
    check("tray hull: 72 x 50 x 6.5 mm, no stem",
          np.allclose(geom.hull.extents, [0.072, 0.050, 0.0065], atol=2e-4),
          f"{np.round(geom.hull.extents * 1000, 1)} mm")
    outer = geom.rim_loops[0]
    d = shape_descriptors(_raster(outer[:, :2] * [1, -1], 10000.0))
    check("CAD outline reads as the detector expects (solidity, aspect, notch)",
          cfg.solidity_lo <= d["solidity"] <= cfg.solidity_hi and
          cfg.aspect_lo <= d["aspect"] <= cfg.aspect_hi and
          cfg.notch_lo <= d["notch"] <= cfg.notch_hi,
          f"{d['solidity']:.2f}, {d['aspect']:.2f}:1, notch {d['notch']:.2f}")
    check("the notch is on -Y", outer[np.argmin(np.abs(outer[:, 0])), 1] < 0
          or np.any((np.abs(outer[:, 0]) < 0.002) & (outer[:, 1] < 0)))

    # --- the stem's tip (T_cam_stem_tip) -----------------------------------------
    st, Ts = geom.stem, geom.T_stem
    o, ax = Ts[:3, 3], Ts[:3, 2]
    check("stem: a 7.5 mm cylinder leaning 3 deg (top towards +Y), its flat end square to it",
          abs(st["radius"] - 0.0075) < 2e-5 and abs(st["lean_deg"] - 3.0) < 0.05
          and st["fit_mm"] < 0.01 and st["face_deg"] < 0.1 and ax[1] > 0,
          f"r {st['radius'] * 1000:.3f} mm, {st['lean_deg']:.3f} deg, fit {st['fit_mm'] * 1000:.1f} um")
    low = float(((np.asarray(mesh.vertices) - o) @ ax).min())     # nothing beyond the tip
    check("stem tip: on the axis at the end of the stem, ~39 mm below the rim, a proper frame",
          abs(o[0]) < 1e-5 and -0.0395 < o[2] < -0.0385 and low > -5e-5
          and np.allclose(Ts[:3, :3].T @ Ts[:3, :3], np.eye(3), atol=1e-9)
          and np.linalg.det(Ts[:3, :3]) > 0,
          f"({o[0] * 1000:.2f}, {o[1] * 1000:.2f}, {o[2] * 1000:.2f}) mm; nothing beyond it "
          f"(lowest {low * 1000:+.3f} mm along the axis)")
    pocket = os.path.join(ROOT, "perception", "assets", "tibial_fixture_pocket.npz")
    if os.path.exists(pocket):
        D = np.linalg.inv(np.load(pocket)["T_hole"]) @ Ts         # seated: the CAD frames agree
        ang = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
        check("seated in the fixture, the tip lies on the hole's axis, 17 mm down it, axes equal",
              ang < 0.05 and np.hypot(D[0, 3], D[1, 3]) < 5e-5 and abs(D[2, 3] + 0.017) < 2e-4,
              f"{ang:.3f} deg, {np.hypot(D[0, 3], D[1, 3]) * 1000:.3f} mm off, "
              f"{-D[2, 3] * 1000:.2f} mm down")

    # --- detection on a synthetic frame ----------------------------------------
    # Logic only: the thresholds were set on the real recording, not here.
    z = 0.30
    T = make_T(R.from_euler("x", 180, degrees=True).as_matrix(), [0.0, 0.0, z])  # face on

    def scene(T_, scale=1.0, notch=True, fixture=True):
        rgb = np.full((H, W, 3), (205, 208, 210), np.uint8)           # white table
        dep = np.full((H, W), z + 0.03, np.float32)
        if fixture:
            for v0 in (150, 330):
                cv2.rectangle(rgb, (180, v0), (680, v0 + 50), (25, 25, 25), -1)
        loops = [P * [scale, scale, 1] for P in geom.rim_loops]
        if not notch:                                           # same size, convex
            loops = [np.c_[0.036 * np.cos(t := np.linspace(0, 2 * np.pi, 200)),
                           0.025 * np.sin(t), np.zeros(200)] * [scale, scale, 1]]
        uv = [np.round(project(K, T_, P)[0]).astype(np.int32) for P in loops]
        cv2.fillPoly(rgb, [uv[0]], (160, 152, 148))                   # polished rim
        cv2.fillPoly(dep, [uv[0]], z)
        if len(uv) > 1:
            cv2.fillPoly(rgb, [uv[1]], (137, 129, 125))               # floor
        for u in uv:
            cv2.polylines(rgb, [u], True, (60, 60, 60), 2)            # rim edges
        return rgb, dep

    rgb, dep = scene(T)
    m, info = detect_plate(rgb, dep, K, geom, cfg)
    check("detects the plate in its fixture", m is not None and info["reason"] == "ok",
          f"{info['reason']}; size {info['area_ratio']:.2f}x, notch {info['notch']:.2f}")
    m2, i2 = detect_plate(*scene(T, notch=False), K, geom, cfg)
    check("rejects a plate-sized oval with no notch", m2 is None, i2["reason"])
    m3, i3 = detect_plate(*scene(T, scale=1.6), K, geom, cfg)
    check("rejects a plate-shaped blob 1.6x too big",
          m3 is None and "size" in i3["reason"], i3["reason"])
    m4, i4 = detect_plate(rgb, None, K, geom, cfg)
    check("colour-only replay: detects, and says the size went unchecked",
          m4 is not None and not i4["size_checked"])
    m5, i5 = detect_plate(rgb, np.zeros_like(dep), K, geom, cfg)
    check("no depth on the blob: refused, with the reason", m5 is None
          and "no depth" in i5["reason"], i5["reason"])
    if m is not None:
        ys, xs = np.nonzero(m)
        m6, i6 = detect_plate(rgb, dep, K, geom, cfg,
                              avoid=[(xs.mean(), ys.mean(), 60.0)])
        check("skips a location where a registration was just rejected",
              m6 is None and i6["reason"] == "recently rejected here", i6["reason"])

    # --- the YOLO path, with stand-ins for the model ---------------------------
    sil = np.zeros((H, W), np.uint8)
    cv2.fillPoly(sil, [np.round(project(K, T, geom.rim_loops[0])[0]).astype(np.int32)], 255)
    my, iy = detect_plate_yolo(rgb[..., ::-1], dep, K, geom, cfg, lambda im: [(sil, 0.9)])
    check("YOLO path: the model's mask, through the size gate",
          my is not None and iy["reason"].startswith("ok") and 0.9 < iy["area_ratio"] < 1.1,
          f"{iy['reason']}; size {iy['area_ratio']:.2f}x")
    big = cv2.resize(sil, None, fx=1.6, fy=1.6)[:H, :W]
    _, ib = detect_plate_yolo(rgb[..., ::-1], dep, K, geom, cfg, lambda im: [(big, 0.9)])
    check("YOLO path: a mask the wrong size for its depth is refused", "wrong size" in ib["reason"],
          ib["reason"])
    other = np.roll(sil, 300, axis=1)
    ys, xs = np.nonzero(sil)
    two = lambda im: [(sil, 0.9), (other, 0.6)]                # noqa: E731
    near_ = [(xs.mean(), ys.mean(), 60.0)]
    m_a, _ = detect_plate_yolo(rgb[..., ::-1], dep, K, geom, cfg, two, avoid=near_)
    m_b, _ = detect_plate_yolo(rgb[..., ::-1], dep, K, geom, cfg, lambda im: [(sil, 0.9)],
                               avoid=near_)
    check("YOLO path: a just-rejected place goes after the other instances, but is retried "
          "when it is the only one", m_a is not None and (m_a & other).any() and not (m_a & sil).any()
          and m_b is not None)
    m_n, i_n = detect_plate_yolo(rgb[..., ::-1], dep, K, geom, cfg, lambda im: [])
    check("YOLO path: no plate from the model, no plate", m_n is None, i_n["reason"])

    # --- the registration check ---------------------------------------------------
    # Thresholds were calibrated on real frames (see verify_registration); this
    # checks the mechanics on a drawn plate.
    em = EdgeMap(rgb)
    sc = lambda T_: outline_score(T_, K, geom, em, cfg.outline_tol, cfg.edge_angle)
    s_ok, s_turn = sc(T), sc(turned(T))
    check("true pose: rim and notch on the image edges",
          s_ok[0] >= 0.9 and s_ok[1] >= 0.9, f"rim {s_ok[0]:.0%}, notch {s_ok[1]:.0%}")
    check("turned 180 deg: the rim still mostly fits, the notch does not (why both count)",
          s_turn[0] >= cfg.min_outline and s_turn[1] < cfg.min_notch,
          f"rim {s_turn[0]:.0%}, notch {s_turn[1]:.0%}")
    check("turning is its own inverse and keeps the position",
          np.allclose(turned(turned(T)), T) and np.allclose(turned(T)[:3, 3], T[:3, 3]))
    rng = np.random.default_rng(1)
    v, w = rng.normal(size=3), rng.normal(size=3)
    T_err = make_T(R.from_rotvec(np.deg2rad(3.0) * v / np.linalg.norm(v)).as_matrix() @ T[:3, :3],
                   T[:3, 3] + 0.003 * w / np.linalg.norm(w))
    okv, Tv, why, vi = verify_registration(T_err, K, geom, em, cfg)
    check("registration 3 mm / 3 deg off: accepted, left as it is",
          okv and not vi["turned"] and np.allclose(Tv, T_err),
          f"{why}; rim {vi['rim']:.0%}, notch {vi['notch']:.0%} vs {vi['turned_notch']:.0%} turned")
    okt, Tt, why_t, vt = verify_registration(turned(T_err), K, geom, em, cfg)
    check("registered the wrong way round: accepted, turned back",
          okt and vt["turned"] and np.allclose(Tt, T_err), why_t)
    oval, _ = scene(T, notch=False)
    oko, _, why_o, _ = verify_registration(T, K, geom, EdgeMap(oval), cfg)
    check("a plate-sized oval with no notch is not the plate", not oko, why_o)
    moved = make_T(T[:3, :3], T[:3, 3] + [0.09, 0.0, 0.0])
    okm, _, why_m, _ = verify_registration(moved, K, geom, em, cfg)
    check("a pose 9 cm off, on bare table, is rejected", not okm, why_m)
    okf, _, why_f, _ = verify_registration(make_T(T[:3, :3], [0.3, 0, z]), K, geom, em, cfg)
    check("rim out of frame: no verdict rather than a guess",
          not okf and "out of frame" in why_f, why_f)

    # --- the per-frame identity check, and occlusion --------------------------------
    # Thresholds calibrated on real frames (see --track-min-rim); mechanics here.
    T_trk = make_T(T_err[:3, :3], T_err[:3, 3])                     # 3 mm / 3 deg off
    ok1, wr1, why1, s1 = track_identity(T_trk, K, geom, rgb, dep, cfg)
    check("tracking: a pose on the plate, a few mm off, is still the plate",
          ok1 and not wr1, f"{why1}; rim {s1[0]:.0%} of {s1[2]:.0%} visible")
    on_table = make_T(T[:3, :3], T[:3, 3] + [0.07, 0.04, 0.0])
    ok2, wr2, why2, s2 = track_identity(on_table, K, geom, rgb, dep, cfg)
    check("tracking: a pose slid onto the table is NOT the plate (the screenshot case)",
          not ok2 and wr2, f"{why2}")

    def occlude(frac):
        """A dark bar 12 cm from the camera across the left `frac` of the plate."""
        r, d_ = rgb.copy(), dep.copy()
        uv, _ = project(K, T, geom.rim_pts)
        x_cut = np.percentile(uv[:, 0], 100 * frac)
        x0 = int(uv[:, 0].min()) - 30
        r[:, x0:int(x_cut)] = (30, 30, 30)
        d_[:, x0:int(x_cut)] = 0.12
        return r, d_
    r40, d40 = occlude(0.4)
    ok3, wr3, why3, s3 = track_identity(T_trk, K, geom, r40, d40, cfg)
    check("tracking: 40% of the rim behind a gripper still vouches for the pose",
          ok3, f"{why3}; rim {s3[0]:.0%} of the {s3[2]:.0%} visible")
    q40 = assess_pose(T_trk, K, d40, r40, geom.hull.extents / 2, cfg, shape=geom.hull,
                      appearance=lambda p: metal_mask(p, cfg.metal_v_min, cfg.metal_s_max),
                      appearance_label="metal", object_label="plate")
    check("...and so do the depth gates (occluded pixels are not evidence against it)",
          q40["ok"], f"{q40['reason']}; occluded {q40['occluded']:.0%}")
    r80, d80 = occlude(0.8)
    ok4, wr4, why4, s4 = track_identity(T_trk, K, geom, r80, d80, cfg)
    check("tracking: 80% hidden is too little to vouch for, but not 'off the plate'",
          not ok4 and not wr4, why4)

    # --- notch-aligned registration hypotheses ---------------------------------------
    T_tilt = make_T((R.from_euler("x", 35, degrees=True) * R.from_euler("z", 25, degrees=True)
                     * R.from_euler("x", 180, degrees=True)).as_matrix(), [0.01, 0.0, z])
    rgb_t, dep_t = scene(T_tilt)
    m_t, _ = detect_plate(rgb_t, dep_t, K, geom, cfg)
    nm = None if m_t is None else notch_mouth(m_t)
    if nm is not None:
        lips = project(K, T_tilt, geom.notch_lips)[0]
        ch = (lips[1] - lips[0]) / np.linalg.norm(lips[1] - lips[0])
        o = project(K, T_tilt, [geom.notch_lips.mean(0) + [0, -0.01, 0]])[0][0] \
            - project(K, T_tilt, [geom.notch_lips.mean(0)])[0][0]
        check("the blob's notch mouth lies along the plate's, opening the same way",
              abs(ch @ nm[1]) > np.cos(np.deg2rad(10)) and o @ nm[2] > 0,
              f"{np.degrees(np.arccos(min(abs(ch @ nm[1]), 1.0))):.1f} deg")
    else:
        check("the blob's notch mouth lies along the plate's", False, "no blob / no notch")
    grid = np.stack([make_T(r, np.zeros(3)) for r in R.random(600, random_state=2).as_matrix()])
    grid = grid[grid[:, 2, 2] <= cfg.facing_max]
    sel = None if m_t is None else fast_hypotheses(grid, m_t, dep_t, K, geom,
                                                    cfg.fast_hypotheses)
    near = min(np.degrees(np.arccos(np.clip((np.trace(g[:3, :3].T @ T_tilt[:3, :3]) - 1) / 2,
                                            -1, 1))) for g in sel[0]) if sel else 180.0
    check(f"{cfg.fast_hypotheses} notch-aligned hypotheses from {len(grid)}: one is near "
          f"the truth", sel is not None and len(sel[0]) <= cfg.fast_hypotheses and near < 15,
          f"nearest {near:.1f} deg")

    # --- pose gates on the tray hull -----------------------------------------------
    uu, vv = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    pred = geom.hull.depth(K, T, uu.ravel(), vv.ravel()).reshape(H, W)
    dep_h = np.where(np.isfinite(pred), pred, z + 0.03).astype(np.float32)
    metal = lambda p: metal_mask(p, cfg.metal_v_min, cfg.metal_s_max)
    q = assess_pose(T, K, dep_h, rgb, geom.hull.extents / 2, cfg, shape=geom.hull,
                    appearance=metal, appearance_label="metal", object_label="plate")
    check("assess_pose accepts the true pose on the tray hull", q["ok"],
          f"{q['reason']}; support {q['support']:.0%}, metal {q['green']:.0%}")
    qb = assess_pose(make_T(T[:3, :3], T[:3, 3] + [0, 0, 0.03]), K, dep_h, rgb,
                     geom.hull.extents / 2, cfg, shape=geom.hull, appearance=metal,
                     appearance_label="metal", object_label="plate")
    check("...and rejects it 30 mm deeper", not qb["ok"], qb["reason"])
    check("ring-relief gate off, metal gate 30%",
          cfg.min_relief == -np.inf and cfg.min_green == 0.3)

    # --- registration hypotheses ---------------------------------------------------
    class _Est:
        rot_grid = np.stack([make_T(r, np.zeros(3)) for r in
                             R.random(400, random_state=0).as_matrix()])
    e = _Est()
    kept, total = prune_hypotheses(e, cfg.facing_max)
    check("hypotheses cut to the tray facing the camera, about half kept",
          np.all(e.rot_grid[:, 2, 2] <= cfg.facing_max) and 0.5 < kept / total < 0.75,
          f"{kept}/{total}")
    e2 = _Est()
    e2.rot_grid = np.stack([T, make_T(R.from_euler("x", 0, degrees=True).as_matrix(),
                                      T[:3, 3])])
    prune_hypotheses(e2, cfg.facing_max)
    check("face-on kept, upside down dropped",
          len(e2.rot_grid) == 1 and np.allclose(e2.rot_grid[0], T))

    print("\nSELFTEST " + ("PASSED" if ok else "FAILED"))
    return ok


def _raster(xy, px_per_m, pad=20):
    """Fill a 2D polygon (metres) into a mask, for shape checks on the CAD."""
    p = (xy - xy.min(0)) * px_per_m + pad
    img = np.zeros((int(p[:, 1].max()) + pad, int(p[:, 0].max()) + pad), np.uint8)
    cv2.fillPoly(img, [np.round(p).astype(np.int32)], 255)
    return img


# ==============================================================================
# Main
# ==============================================================================

def main():
    args = build_parser().parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)

    import trimesh
    mesh = trimesh.load(args.mesh, force="mesh")
    geom = PlateGeometry(mesh, args.hull_planes)
    yolo = None
    if args.yolo:
        yolo = PlateYolo(args.yolo, args.yolo_conf, args.yolo_imgsz)
        print(f"[YOLO] {args.yolo}: finds the plate (confidence >= {args.yolo_conf})")
    if args.replay:
        replay(args, geom, yolo)
        return

    import pyrealsense2 as rs
    import zmq
    from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor
    import nvdiffrast.torch as dr

    syms = np.load(args.symmetry) if args.symmetry else None
    print(f"[Model] tibial plate: {np.round(mesh.extents * 1000, 1)} mm, CAD frame "
          f"(origin on the tray top, +Z out of the tray, +Y away from the notch)")
    print(f"[Model] {geom.describe()}")
    print(f"[Model] gates: {describe(geom.hull)}; relief gate off; "
          f"{'no symmetry' if syms is None else f'{len(syms)} symmetries from {args.symmetry}'}")
    metal = lambda patch: metal_mask(patch, args.metal_v_min, args.metal_s_max)

    print("[Camera] Connecting to RealSense...")
    pipeline, config = rs.pipeline(), rs.config()
    config.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    print(f"[Camera] Connected. Depth Scale: {depth_scale:.6f}")

    print("[FoundationPose] Loading models...")
    estimator = FoundationPose(
        model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
        symmetry_tfs=syms, scorer=ScorePredictor(), refiner=PoseRefinePredictor(),
        debug=0, glctx=dr.RasterizeCudaContext())
    if not args.all_hypotheses:
        kept, total = prune_hypotheses(estimator, args.facing_max)
        print(f"[FoundationPose] {kept} of {total} registration hypotheses kept "
              f"(tray facing the camera; --all-hypotheses for all)")
    grid = estimator.rot_grid
    if args.fast_hypotheses > 0:
        print(f"[FoundationPose] registering with {args.fast_hypotheses} notch-aligned "
              f"hypotheses first, the {len(grid)} above if that is rejected")

    print(f"[ZMQ] Binding publisher to tcp://0.0.0.0:{args.port}")
    socket = zmq.Context().socket(zmq.PUB)
    socket.bind(f"tcp://0.0.0.0:{args.port}")

    state, T_co = "SEARCH", None
    good_streak = bad_streak = seq = 0
    q = dict(reason="", ok=False)
    det_info = dict(reason="waiting for frames", area=0, level=-1, z=0.0, depth_px=0,
                    area_ratio=0.0, solidity=0.0, aspect=0.0, notch=0.0)
    outline = (float("nan"), float("nan"), 0.0)   # (rim, notch, visible), see outline_score
    rejects, last_reject = [], ("", 0.0)     # (u, v, radius_px, t_wall)
    T_anchor, n_reanchor = None, 0            # last pose that passed every check
    fast_next = True                          # short hypothesis list on the next registration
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
                avoid = [r[:3] for r in rejects]
                mask, det_info = (detect_plate_yolo(bgr, depth_m, cam_K, geom, args, yolo, avoid)
                                  if yolo is not None else
                                  detect_plate(rgb, depth_m, cam_K, geom, args, avoid=avoid))
                good_streak = good_streak + 1 if mask is not None else 0
                if mask is not None and good_streak >= args.confirm:
                    print(f"\n[FoundationPose] Registering plate (blob {det_info['area']} px "
                          f"at {det_info['z'] * 100:.0f} cm, {det_info['area_ratio']:.2f}x "
                          f"size, notch {det_info['notch']:.2f})...")
                    r = register_plate(estimator, grid, rgb, depth_m, depth_fp, cam_K, mask,
                                       geom, args, metal, fast=fast_next)
                    T_raw, q, vinfo, why = r["T"], r["q"], r["verify"], r["reason"]
                    # A rejected short list means the notch was probably misread:
                    # the whole grid next time, then back to the short list.
                    fast_next = r["ok"] or not r["fast"]
                    how = (f"{r['n_hyp']} hypotheses"
                           + (" (notch-aligned)" if r["fast"] else "")
                           + f", {r['seconds']:.2f} s")
                    if vinfo is not None:
                        outline = (vinfo["rim"], vinfo["notch"], 1.0)
                        if r["ok"] and vinfo["turned"]:
                            print(f"[FoundationPose] It came back the wrong way round "
                                  f"(notch {vinfo['turned_notch']:.0%} on edges as returned, "
                                  f"{vinfo['notch']:.0%} turned 180 deg); turned it.")
                    if r["ok"]:
                        T_co = T_anchor = T_raw
                        state, good_streak, bad_streak = "TRACK", 0, 0
                        print(f"[FoundationPose] Registered from {how}. support "
                              f"{q['support']:.0%}, metal {q['green']:.0%}"
                              + (f", rim {vinfo['rim']:.0%} and notch {vinfo['notch']:.0%} "
                                 f"on image edges (turned round: {vinfo['turned_notch']:.0%})"
                                 if vinfo else ", not verified")
                              + f", dist {np.linalg.norm(T_co[:3, 3]) * 100:.1f} cm")
                    else:
                        good_streak = 0
                        ys, xs = np.nonzero(mask)
                        rejects.append((float(xs.mean()), float(ys.mean()),
                                        0.6 * float(max(np.ptp(xs), np.ptp(ys), 20)),
                                        time.time()))
                        last_reject = (why, time.time())
                        print(f"[FoundationPose] Registration rejected ({how}): {why}"
                              + ("; the whole grid next time" if not fast_next else ""))
            else:
                T_raw, q, outline, wrong = track_plate(estimator, rgb, depth_m, depth_fp,
                                                       cam_K, geom, args, metal)
                if q["ok"]:
                    T_co = T_anchor = T_raw
                    bad_streak = 0
                else:
                    bad_streak += 1
                    # Off the plate (not just hidden): refining from here would only
                    # carry the tracker further along the table, so put it back on
                    # the last pose that passed every check. While the plate stays
                    # in view, that is a recovery in one frame instead of a
                    # re-registration; while it is merely hidden, keep refining.
                    if wrong and T_anchor is not None and not args.no_reanchor:
                        apply_pose(estimator, T_anchor)
                        n_reanchor += 1
                    if bad_streak >= args.lost_after:
                        print(f"\n[FoundationPose] Lost after {bad_streak} bad frames "
                              f"({q['reason']}); re-registering.")
                        estimator.pose_last = None
                        state, T_co, T_anchor, good_streak = "SEARCH", None, None, 0

            valid = bool(state == "TRACK" and q["ok"] and T_co is not None)
            payload = {
                "valid": valid, "t_capture": t_capture, "t_send": time.time(),
                "seq": seq, "state": state, "target": "tibial_plate",
                "reason": q["reason"] if state == "TRACK" else det_info["reason"],
                "snapped": False,            # no symmetry, so never a relabelling
                # rim / notch on image edges, and the visible fraction; see outline_score
                "outline": {k: (round(float(v), 4) if np.isfinite(v) else None)
                            for k, v in zip(("rim", "notch", "visible"), outline)},
                # quality["green"] carries the metal fraction, keeping the schema
                "quality": {k: round(float(q.get(k, 0.0)), 4) for k in
                            ("support", "contradict", "occluded", "green",
                             "in_frame", "evidence", "depth_frac", "relief")},
            }
            if valid:
                payload["T_cam_obj"] = T_co.tolist()                         # the plate
                payload["T_cam_stem_tip"] = (T_co @ geom.T_stem).tolist()    # its stem's tip
            socket.send_json(payload)
            seq += 1
            fps = 1.0 / max(time.perf_counter() - t_start, 1e-6)

            if not args.no_gui or rec is not None:
                disp = bgr.copy()
                if state == "TRACK" and T_co is not None:
                    colour = (0, 255, 0) if valid else (0, 165, 255)
                    T_stem = T_co @ geom.T_stem
                    draw_rim(disp, cam_K, T_co, geom, colour)
                    draw_projected_axes(disp, cam_K, T_co, 0.03)
                    draw_stem(disp, cam_K, T_stem, geom)
                    s = T_stem[:3, 3] * 1000
                    put(disp, f"TRACK plate  {fps:4.1f} fps   dist "
                              f"{np.linalg.norm(T_co[:3, 3]) * 100:5.1f} cm   stem tip at "
                              f"({s[0]:+.0f}, {s[1]:+.0f}, {s[2]:.0f}) mm", 0, colour)
                    put(disp, f"support {q['support']:4.0%}  occl {q['occluded']:4.0%}  "
                              f"evidence {q['evidence']:4.0%}  metal {q['green']:4.0%}  "
                              f"inframe {q['in_frame']:4.0%}", 1)
                    fmt = lambda v: f"{v:4.0%}" if np.isfinite(v) else " n/a"
                    put(disp, f"rim on image edges {fmt(outline[0])} of the "
                              f"{fmt(outline[2]).strip()} visible (need "
                              f"{args.track_min_rim:.0%})   notch {fmt(outline[1])}   "
                              f"tilt {np.degrees(np.arccos(np.clip(-T_co[2, 2], -1, 1))):3.0f}"
                              f" deg   back on last good pose x{n_reanchor}", 2)
                    if not valid:
                        put(disp, f"INVALID: {q['reason']}  (bad {bad_streak}/"
                                  f"{args.lost_after})", 3, (0, 140, 255))
                else:
                    if mask is not None:
                        disp[mask > 0] = (0.45 * disp[mask > 0]
                                          + 0.55 * np.array([0, 255, 0])).astype(np.uint8)
                    put(disp, f"SEARCH plate  {fps:4.1f} fps", 0, (0, 165, 255))
                    put(disp, det_info["reason"], 1,
                        (0, 255, 0) if det_info["reason"].startswith("ok") else (0, 165, 255))
                    put(disp, f"blob {det_info['area']} px  solidity {det_info['solidity']:.2f}"
                              f"  aspect {det_info['aspect']:.1f}  notch {det_info['notch']:.2f}"
                              f"  size {det_info['area_ratio']:.2f}x  depth "
                              f"{det_info['depth_px']} px  "
                              + (f"YOLO {det_info.get('conf', 0.0):.2f}" if det_info["level"] < 0
                                 else f"rung {det_info['level']}")
                              + f"  confirm {good_streak}/{args.confirm}", 2, scale=0.5)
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
                cv2.imshow("Tibial Plate Tracker", disp)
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
