#!/usr/bin/env python3
"""
FoundationPose tracker for the modular acetabular liner and its fixture.

One file, two targets, picked with --target:

    liner     48 mm white cup, the 32 mm bore inside it ("Size_48_32")
    fixture   63 mm orange holder, a spherical socket the liner drops into

Both are bodies of revolution to within a 6-fold tread pattern (measured on the
CAD: identical under 60/120/180/240/300 deg, 0.9-1.3% of the surface mismatched
at 30 and 20 deg, so C6 and not C12, C18 or continuous). Six symmetry transforms
are declared to FoundationPose, which collapses the registration grid the way
the cube's 24 did.

Object frame published in T_cam_obj
-----------------------------------
  +Z (blue)   the part's axis of revolution, pointing OUT of the liner's dome
              and OUT of the fixture's socket. Its sign is the useful bit: it
              says which way up the part is lying, and FoundationPose can
              resolve it because a dome and a socket look nothing alike in depth.
  +X (red)    the camera's right, projected perpendicular to +Z
  +Y (green)  +Z x +X, i.e. away from the camera

The roll about +Z is taken from the CAMERA, not from the part. On a round part
that angle is not a property of the object worth chasing: VISUAL_SERVOING.md
section 4.2 calls this dropping an unobservable DoF rather than servoing it.
Two things follow. The gripper may approach from whatever direction suits the
arm, because x and y re-derive themselves as the wrist moves. And there is no
discrete branch to snap between, so none of the cube runner's symmetry
snapping, hysteresis or `snapped` handling is needed here -- the roll is a
continuous function of the camera pose. `snapped` is always False in the
payload, which keeps the cube's schema intact for the control loop.

No table plane is fitted either. The cube needed one to decide which of its
faces was up; here the axis comes straight from the pose and the roll from the
camera, so estimate_up() has nothing to contribute.

Detection is colour, measured off assets/liner-fixture/image/ rather than
guessed: the liner is desaturated (S~11, V~188, #bcbab4) and the fixture
strongly saturated orange (H~7, S~170, #d36746), both against a dark mat. Since
both parts are round, candidates are also gated on circularity, which is what
separates them from the gripper, a cable or a shadow.

    python fp_realsense_liner_fixture.py --target liner
    python fp_realsense_liner_fixture.py --target fixture --record-raw
    python fp_realsense_liner_fixture.py --selftest        # no camera or GPU
"""

import collections
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp_realsense_direct as fp
from fp_realsense_direct import (ROOT, make_T, reference_frame, clean_mask, fill_holes,
                                 assess_pose, draw_projected_axes, put, Recorder)
# The generic convex-hull Shape builder. It lives in the screw runner because
# that is where it was first needed and validated; it is object-agnostic.
from fp_realsense_screw import hull_shape, describe, draw_hull_outline

TARGETS = {
    "liner": dict(
        mesh=f"{ROOT}/perception/assets/liner.ply",
        syms=f"{ROOT}/perception/assets/liner_symmetry_tfs.npy",
        colour="white", up="dome",
        # desaturated and bright: hue is meaningless on white, so it is not used
        s_max=70, v_min=125),
    "fixture": dict(
        mesh=f"{ROOT}/perception/assets/fixture.ply",
        syms=f"{ROOT}/perception/assets/fixture_symmetry_tfs.npy",
        colour="orange", up="socket",
        h_lo=0, h_hi=20, h_wrap=165, s_min=80, v_min=70),
}


# ==============================================================================
# Appearance: white or orange, against a dark mat
# ==============================================================================

def white_mask(rgb, s_max, v_min):
    """
    Bright and unsaturated. Hue is deliberately unused: on a near-white surface
    it is numerical noise, so testing it would only throw away real liner pixels.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return ((hsv[..., 1] < s_max) & (hsv[..., 2] > v_min)).astype(np.uint8) * 255


def orange_mask(rgb, h_lo, h_hi, h_wrap, s_min, v_min):
    """
    Saturated orange-red. The band straddles the hue wrap at 0, so pixels above
    h_wrap count too -- the fixture photographs at H 4-10 but shadowed pixels
    slide round into the 170s.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (((h <= h_hi) & (h >= h_lo) | (h >= h_wrap)) & (s >= s_min)
            & (v >= v_min)).astype(np.uint8) * 255


# Strict first, loosened only if nothing passes the shape and size gates. One
# tuned constant is not enough: on the real mat a white threshold of V>110 floods
# from the liner into the background (103k px, circularity 0.17) while V>125
# gives the disc alone (20k px, 0.90). The ladder finds that edge per frame
# instead of hard-coding where it happens to fall under one set of lights.
WHITE_LADDER = (200, 175, 150, 125)      # v_min rungs
ORANGE_LADDER = (140, 110, 80)           # s_min rungs


def appearance_ladder(spec, cfg):
    """Masks from strictest to loosest. The detector walks these in order."""
    if spec["colour"] == "white":
        rungs = [v for v in WHITE_LADDER if v >= cfg.white_v_min] or [cfg.white_v_min]
        return [(lambda p, v=v: white_mask(p, cfg.white_s_max, v)) for v in rungs]
    rungs = [x for x in ORANGE_LADDER if x >= cfg.orange_s_min] or [cfg.orange_s_min]
    return [(lambda p, sm=sm: orange_mask(p, cfg.orange_h_lo, cfg.orange_h_hi,
                                          cfg.orange_h_wrap, sm, cfg.orange_v_min))
            for sm in rungs]


def appearance_fn(spec, cfg):
    """
    The single test assess_pose scores a pose with: the loosest rung of the
    ladder, so it counts every part pixel it can without reaching into the mat.
    """
    return appearance_ladder(spec, cfg)[-1]


# ==============================================================================
# Detection: one round blob of the right colour and size
# ==============================================================================

def detect_round(rgb, depth_m, K, shape, cfg, ladder):
    """
    SEARCH-stage detector. Same contract as the cube runner's detect_cube: one
    connected component or None, plus the reason for the HUD.

    Both parts are discs, so after the colour test the discriminator is
    circularity -- 4*pi*area / perimeter^2, which is 1.0 for a circle. The
    gripper, a cable and a shadow are all the wrong shape, and a blob that has
    merged with a neighbour is too. Size is checked against the hull's mean
    projected area scaled by (f/z)^2, the same rule the cube uses.
    """
    info = dict(reason="no candidate passed", area=0, level=-1, z=0.0,
                depth_frac=0.0, area_ratio=0.0, border=False, circ=0.0,
                depth_px=0)
    for level, mask_fn in enumerate(ladder):
        found, info = _detect_at(rgb, depth_m, K, shape, cfg, mask_fn, level)
        if found is not None:
            return found, info
    return None, info


def _detect_at(rgb, depth_m, K, shape, cfg, mask_fn, level):
    """One rung of the ladder: the largest few blobs of this mask, gated."""
    H, W = depth_m.shape[:2]
    info = dict(reason="", area=0, level=level, z=0.0, depth_frac=0.0,
                area_ratio=0.0, border=False, circ=0.0, depth_px=0)

    raw = clean_mask(mask_fn(rgb), cfg.morph)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
    if n <= 1:
        info["reason"] = f"no {cfg._colour} pixels"
        return None, info

    # Why the LARGEST candidate was refused is the useful thing to show: it is
    # the one that is almost always the part. Reporting whatever came last
    # meant a run where the real 48 000 px blob was dropped on depth read
    # "not round enough (0.26)" off some 1162 px speck, which pointed the
    # investigation at circularity when the mask was in fact perfect (0.87).
    biggest = None
    order = np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1
    for idx in order[:cfg.max_candidates]:
        area = int(stats[idx, cv2.CC_STAT_AREA])
        info.update(area=area)
        if area < cfg.min_area:
            info["reason"] = f"blob too small ({area} px < {cfg.min_area})"
            biggest = biggest or dict(info)
            break                                   # the rest are smaller still

        mask = fill_holes((labels == idx).astype(np.uint8) * 255)

        # A fraction AND an absolute count. The white liner is blown out and
        # textureless, so the D405's stereo returns depth on well under half of
        # it -- measured 30-47% across a whole run, straddling the old 30%
        # floor. That silently discarded the correct 48 000 px blob and left the
        # HUD showing whatever small candidate came next, which is what made the
        # part appear to come and go. What a registration needs is enough depth
        # SAMPLES, and 12% of a blob that size is still several thousand.
        d = depth_m[mask > 0]
        good = (d > cfg.z_min) & (d < cfg.z_max)
        info["depth_frac"] = float(good.mean()) if d.size else 0.0
        info["depth_px"] = int(good.sum())
        if (info["depth_frac"] < cfg.min_depth_frac
                or info["depth_px"] < cfg.min_depth_px):
            info["reason"] = (f"no depth on blob ({info['depth_frac']:.0%}, "
                              f"{info['depth_px']} px)")
            biggest = biggest or dict(info)
            continue
        z = float(np.median(d[good]))
        info["z"] = z

        cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        per = cv2.arcLength(max(cnts, key=cv2.contourArea), True)
        info["circ"] = float(4 * np.pi * area / max(per * per, 1e-9))
        if info["circ"] < cfg.min_circularity:
            info["reason"] = (f"not round enough ({info['circ']:.2f} < "
                              f"{cfg.min_circularity:.2f})")
            biggest = biggest or dict(info)
            continue

        f = 0.5 * (K[0, 0] + K[1, 1])
        expect = shape.area_ref * (f / z) ** 2
        info["area_ratio"] = area / expect
        if not (cfg.area_lo <= info["area_ratio"] <= cfg.area_hi):
            info["reason"] = (f"wrong size for {z*100:.0f} cm "
                              f"({info['area_ratio']:.2f}x expected)")
            biggest = biggest or dict(info)
            continue

        x, y, w, h = (stats[idx, cv2.CC_STAT_LEFT], stats[idx, cv2.CC_STAT_TOP],
                      stats[idx, cv2.CC_STAT_WIDTH], stats[idx, cv2.CC_STAT_HEIGHT])
        info["border"] = bool(x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1)
        if info["border"] and cfg.reject_border:
            info["reason"] = "part touches the image border"
            biggest = biggest or dict(info)
            continue

        info["reason"] = "ok"
        return mask, info

    return None, (biggest or info)

    if not info["reason"]:
        info["reason"] = "no candidate passed"
    return None, info


# ==============================================================================
# The published frame: axis from the part, roll from the camera
# ==============================================================================

def axis_frame(T_raw, right_cam=(1.0, 0.0, 0.0)):
    """
    Keep FoundationPose's position and its axis of revolution; replace the roll
    about that axis with the camera's.

    The mesh is built with +z out of the dome (liner) or out of the socket
    (fixture), so T_raw's third column already carries the up/down sense. Only
    the rotation about it is discarded, and that is the DoF a C6 round part does
    not meaningfully have. reference_frame() does the orthogonalisation and
    handles the degenerate case where the axis lines up with the camera's right.
    """
    axis = T_raw[:3, :3] @ np.array([0.0, 0.0, 1.0])
    return make_T(reference_frame(axis, right_cam), T_raw[:3, 3])


def smooth_axis(prev, T_raw, ema):
    """
    Low-pass the axis of revolution across frames.

    Everything we publish hangs off this one direction: the roll is built by
    projecting the camera's right onto the plane normal to it, so a degree of
    axis noise moves all three drawn axes, which is why they flicker more than
    the pose really does. The axis is also the worst-constrained part of the
    pose for a flat round part seen near head-on -- tilt trades against depth.

    A sign change is a genuine flip, not noise, so it resets rather than
    averaging the two through a 90 deg nonsense pose on the way.
    """
    axis = T_raw[:3, :3] @ np.array([0.0, 0.0, 1.0])
    if prev is None or axis @ prev <= 0.0 or ema >= 1.0:
        return axis / max(np.linalg.norm(axis), 1e-9)
    axis = ema * axis + (1.0 - ema) * prev
    return axis / max(np.linalg.norm(axis), 1e-9)


def outer_radius(mesh):
    """The part's outer radius in metres -- both are bodies of revolution."""
    return float(np.linalg.norm(np.asarray(mesh.vertices)[:, :2], axis=1).max())


def flipped_pose(T):
    """The same pose turned over. Right-multiplying by a rotation keeps t."""
    Rx = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0],
                   [0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    return np.asarray(T, float) @ Rx


def mesh_depth(T, mesh, K, uu, vv):
    """Depth the posed mesh would show at these pixels; NaN where it misses."""
    d = (np.linalg.inv(K) @ np.stack([uu, vv, np.ones_like(uu)])).T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    posed = mesh.copy()
    posed.apply_transform(T)
    loc, idx, _ = posed.ray.intersects_location(np.zeros_like(d), d,
                                                multiple_hits=False)
    pred = np.full(len(d), np.nan)
    pred[idx] = loc[:, 2]
    return pred


def flip_verdict(T, mesh, K, depth_m, r_out, cfg):
    """
    Which way up the part is, by comparing the measured depth against the posed
    MESH as it stands and turned over. Returns (should_flip, as_posed,
    turned_over), with should_flip None when the evidence is too thin to call.

    Three things here are load-bearing, and each one was a bug first.

    It scores against the mesh, not the convex hull the other gates use. The
    hull cannot answer this: it erases the fixture's socket entirely (its hull
    is a plain cylinder, symmetric end to end) and spreads the liner's dome too
    thinly to see. Against the mesh the two ends really are different shapes --
    93% of the liner's surface and 33% of the fixture's moves when turned over.

    It removes the MEDIAN residual before thresholding. Without that the test
    gets the answer backwards every single time: the refiner has already slid
    the wrong pose along the line of sight until the mesh sits on the surface
    it can see, so the comparison is not "right pose versus wrong pose" but
    "wrong pose, fitted, versus right pose, 29 mm out of place" -- and the
    fitted wrong one wins. Over 30 settled poses the raw test chose wrong 30
    times out of 30 and this one chose right 30 out of 30. Subtracting the
    median is a one-parameter fit of exactly that slide, and costs nothing.

    And it only reads pixels where the two hypotheses actually predict
    different depths. Everywhere else they are equally right, so those pixels
    carry no signal and only contribute noise -- which matters because they are
    the majority on the liner, where just 27% of the disc is informative.

    The score is a robust SCALE of the residuals (their median absolute
    deviation), not the fraction of them past a fixed threshold. The threshold
    version worked in simulation and failed on the robot, because a fixed
    threshold only separates while it sits above the noise and below the shape
    difference, and on real frames there is no such gap: the published pose
    fits the mesh to 1.5 mm typical but 4 mm at the tail, so a 4 mm threshold
    counted tail noise for BOTH hypotheses and the contrast collapsed from the
    2-3x seen in simulation to 1.07. The same 152 s of real frames score 2.22
    vs 2.85 mm as a scale -- a ratio of 1.39, and 1.65 on the frames the
    tracker was confident about. A scale has no threshold to misplace.

    The decision is a ratio rather than a fixed gap, so it holds its meaning as
    the depth noise changes with range and surface.
    """
    c = T[:3, 3]
    if c[2] <= 1e-3:
        return None, float("nan"), float("nan")
    rpx = cfg.flip_radius * r_out * K[0, 0] / c[2]
    uv = K @ (c / c[2])
    H, W = depth_m.shape[:2]
    g = np.arange(-rpx, rpx, cfg.flip_step)
    uu, vv = np.meshgrid(g + uv[0], g + uv[1])
    k = (((uu - uv[0]) ** 2 + (vv - uv[1]) ** 2 <= rpx * rpx)
         & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H))
    uu, vv = uu[k], vv[k]
    if uu.size < cfg.flip_min_px:
        return None, float("nan"), float("nan")
    z = depth_m[vv.astype(int), uu.astype(int)]
    k = (z > cfg.z_min) & (z < c[2] + cfg.flip_depth_window)
    uu, vv, z = uu[k], vv[k], z[k]
    if z.size < cfg.flip_min_px:
        return None, float("nan"), float("nan")

    pa = mesh_depth(T, mesh, K, uu, vv)
    pb = mesh_depth(flipped_pose(T), mesh, K, uu, vv)
    ok = np.isfinite(pa) & np.isfinite(pb)
    if ok.sum() < cfg.flip_min_px:
        return None, float("nan"), float("nan")
    z, pa, pb = z[ok], pa[ok], pb[ok]
    tells = np.abs(pa - pb) > cfg.flip_informative
    if tells.sum() < cfg.flip_min_px:
        return None, float("nan"), float("nan")

    ea = z - pa
    eb = z - pb
    a = float(np.median(np.abs(ea - np.median(ea))[tells]))
    b = float(np.median(np.abs(eb - np.median(eb))[tells]))
    if a <= 1e-6:
        return False, a, b
    return bool(b < cfg.flip_ratio * a), a, b


def apply_pose(estimator, T_cam_obj):
    """
    Overwrite FoundationPose's tracking pose from a pose in the output frame.

    track_one() only refines locally, so it can never turn a pose over by
    itself: left alone, a pose that starts upside down stays upside down for as
    long as the part is in view. pose_last is kept against the centred mesh, so
    the centring transform is undone here.
    """
    import torch
    tf = estimator.get_tf_to_centered_mesh()
    T = torch.as_tensor(np.asarray(T_cam_obj, float), dtype=tf.dtype,
                        device=tf.device)
    estimator.pose_last = (T @ torch.linalg.inv(tf)).reshape(
        estimator.pose_last.shape).to(estimator.pose_last.dtype)


def axis_tilt_deg(T, up_cam=(0.0, -1.0, 0.0)):
    """Angle of the published +Z from camera-up, for the HUD. Near 0 means the
    part is facing the camera's up direction; near 180 means it is upside down."""
    a = T[:3, 2] / max(np.linalg.norm(T[:3, 2]), 1e-9)
    return float(np.degrees(np.arccos(np.clip(a @ np.asarray(up_cam, float), -1, 1))))


# ==============================================================================
# CLI
# ==============================================================================

def build_parser():
    """The cube runner's parser with this pair's assets and gates as defaults."""
    p = fp.build_parser()
    p.description = __doc__
    p.set_defaults(
        max_px=2500,         # the hull depth model costs planes x pixels per frame
        depth_tol=0.012,
        # The ring-relief gate is off here, and deliberately. It compares a ring
        # 10 px outside the silhouette against the pose's own depth, which works
        # for a cube on a table -- its silhouette edge is the top face, 50 mm
        # proud of everything around it. Both of these parts instead REST ON
        # THEIR WIDEST POINT, so the ring lands on the mat at essentially the
        # silhouette's own depth and the measure has nothing to read: over a
        # 61 s run it sat at a median of 8 mm with a 10th percentile of -1 mm,
        # straddling any usable threshold. At the 4 mm it was set to, it was the
        # single largest cause of dropped frames, and it failed EVERY
        # registration attempt in that run (relief ~0 in all of them) -- the
        # "blob is there but there is no pose" case. The job it does for the
        # cube, rejecting a pose lying flat in the green table, is done here by
        # the colour test (white/orange against a dark mat, which measured
        # 99.9%) and by the flip test, which scores the pose against the mesh.
        min_relief=-np.inf,
        # The white liner is blown out and textureless, so the D405 returns
        # depth on only 30-47% of it; see the note in _detect_at.
        min_depth_frac=0.12,
        min_green=0.35,      # the colour test is weaker than the cube's green
        # Shape.area_ref is hull.area/4, a mean over viewing directions. A disc
        # seen face-on projects ~1.2x that, and the colour blob carries a halo,
        # so the honest nominal ratio is ~1.5 rather than 1.0 (measured 1.32 on
        # the fixture, 1.54 on the liner). Centre the window on that instead of
        # on 1.0, and let circularity -- 0.90/0.76 against 0.41 for a merged
        # blob -- do the discriminating.
        area_lo=0.30, area_hi=4.0,
    )
    for a in p._actions:
        if a.dest == "mesh":
            a.help = ("part mesh, metres, vertex colours "
                      "(perception/make_liner_fixture_assets.py)")
        elif a.dest == "symmetry":
            a.help = "the 6 rotations about the part's axis (C6), measured from the CAD"

    g = p.add_argument_group("target")
    g.add_argument('--target', choices=sorted(TARGETS), default="liner",
                   help="which part to track; sets the mesh, symmetry and colour test")

    g = p.add_argument_group("detection (round blob)")
    g.add_argument('--min-circularity', type=float, default=0.55,
                   help="4*pi*A/P^2 of the blob; 1.0 is a perfect circle. The liner "
                        "reads 0.90 and the fixture 0.63-0.76 (its rim and wall make an "
                        "oblique ellipse); a blob merged with a bar reads 0.41 and a "
                        "mask flooded into the mat 0.17, so this separates them")
    g.add_argument('--max-candidates', type=int, default=4,
                   help="largest N colour blobs to test before giving up this frame")
    g.add_argument('--flip-every', type=int, default=10,
                   help="frames between flip checks. Each costs ~20 ms (two mesh ray "
                        "casts) and the part only turns over when you turn it")
    # Scored against 1655 hand-labelled frames of a liner being turned over:
    # a 3-check window needing 2 reaches 89.2% with 12 flips applied, against
    # 91.6% with no debounce at all (but 24 flips) and 72.3% for the 5-of-4 this
    # started as. Heavier debouncing does not buy accuracy here -- the per-frame
    # check is already ~90%, so a long window only delays every correction.
    g.add_argument('--flip-window', type=int, default=3,
                   help="how many recent checks vote on which way up the part is")
    g.add_argument('--flip-votes', type=int, default=2,
                   help="votes out of --flip-window needed to turn the pose over")
    g.add_argument('--flip-radius', type=float, default=1.0,
                   help="radius of the disc the flip test reads, as a fraction of the "
                        "part's outer radius")

    g.add_argument('--flip-informative', type=float, default=0.008,
                   help="m by which the two ways up must predict different depths "
                        "before a pixel is allowed to vote; elsewhere they are equally "
                        "right and only add noise. 8 mm beat 3 and 5 mm on real "
                        "frames -- a bigger required difference picks the pixels "
                        "where the shape outweighs the depth noise")
    g.add_argument('--flip-ratio', type=float, default=0.95,
                   help="the turned-over pose must fit this much better than the "
                        "current one before it is believed, as a ratio of residual "
                        "scale. A ratio rather than a fixed gap, so it holds as the "
                        "depth noise changes with range and surface. 0.95, not the "
                        "0.80 the simulated margins suggested: on real frames the "
                        "two hypotheses sit far closer together than synthetic "
                        "depth implies, and 0.80 almost never fired")
    g.add_argument('--flip-step', type=float, default=3.0,
                   help="pixel stride of the flip test's sampling grid")
    g.add_argument('--flip-min-px', type=int, default=25,
                   help="informative depth samples the flip test needs to call it")
    g.add_argument('--flip-depth-window', type=float, default=0.40,
                   help="m behind the pose centre beyond which depth is background")
    g.add_argument('--min-depth-px', type=int, default=400,
                   help="valid depth samples a blob needs, alongside --min-depth-frac")
    g.add_argument('--no-flip-test', action='store_true',
                   help='never turn a pose over, however badly it fits')
    g.add_argument('--axis-ema', type=float, default=0.35,
                   help="smoothing on the published axis, 1.0 = none. The roll is "
                        "derived from it, so axis jitter shows up doubled in the axes")
    g.add_argument('--hull-planes', type=int, default=64,
                   help="support directions of the hull depth model (plus the 6 axes)")
    g.add_argument('--white-s-max', type=int, default=TARGETS["liner"]["s_max"],
                   help="liner: max saturation (photographs at S~11)")
    g.add_argument('--white-v-min', type=int, default=TARGETS["liner"]["v_min"],
                   help="liner: loosest brightness rung the ladder will try")
    g.add_argument('--orange-h-lo', type=int, default=TARGETS["fixture"]["h_lo"])
    g.add_argument('--orange-h-hi', type=int, default=TARGETS["fixture"]["h_hi"],
                   help="fixture: hue band, OpenCV 0-179 (photographs at H 4-10)")
    g.add_argument('--orange-h-wrap', type=int, default=TARGETS["fixture"]["h_wrap"],
                   help="fixture: hues above this also count, across the wrap at 0")
    g.add_argument('--orange-s-min', type=int, default=TARGETS["fixture"]["s_min"])
    g.add_argument('--orange-v-min', type=int, default=TARGETS["fixture"]["v_min"])
    return p


def resolve_target(args):
    """
    Fill the mesh, symmetry and colour defaults for --target unless the flag
    was given explicitly.
    """
    spec = dict(TARGETS[args.target])
    given = set(sys.argv[1:])
    if not {"--mesh"} & given:
        args.mesh = spec["mesh"]
    if not {"--symmetry"} & given:
        args.symmetry = spec["syms"]
    args._colour = spec["colour"]
    return spec


# ==============================================================================
# Self-test: geometry and gates, no camera and no GPU
# ==============================================================================

def selftest():
    import trimesh
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")

    K = np.array([[436.37, 0, 422.44], [0, 435.14, 245.49], [0, 0, 1.0]])
    H, W = 480, 848
    cfg = build_parser().parse_args(["--target", "liner"])

    # --- assets -------------------------------------------------------------
    for name, spec in sorted(TARGETS.items()):
        m = trimesh.load(spec["mesh"], force="mesh")
        syms = np.load(spec["syms"])
        check(f"{name}: mesh in metres, centred",
              m.extents.max() < 0.1 and np.allclose(m.bounds.mean(0), 0, atol=1e-6),
              f"{np.round(m.extents*1000,1)} mm")
        check(f"{name}: 6 symmetry transforms, all proper rotations",
              syms.shape == (6, 4, 4)
              and np.allclose(np.linalg.det(syms[:, :3, :3]), 1)
              and np.allclose(syms[:, :3, 3], 0))
        # Every declared symmetry must map the mesh onto itself -- and a rotation
        # that is NOT a symmetry must not. Comparing the two makes this immune to
        # sampling density: an absolute threshold on nearest-neighbour distance
        # just measures how sparse the point cloud is.
        from scipy.spatial import cKDTree
        from scipy.spatial.transform import Rotation as _R
        P = trimesh.sample.sample_surface(m, 120000)[0]
        tree = cKDTree(P)
        off = lambda M: float((tree.query(P @ np.asarray(M).T)[0] > 0.0005).mean())
        worst = max(off(s[:3, :3]) for s in syms)
        wrong = off(_R.from_rotvec([0, 0, np.deg2rad(30)]).as_matrix())
        check(f"{name}: the declared symmetries really are symmetries",
              worst < 0.01 and wrong > 5 * max(worst, 1e-4),
              f"declared {worst*100:.2f}% off vs {wrong*100:.2f}% at a non-symmetric 30 deg")

    liner = trimesh.load(TARGETS["liner"]["mesh"], force="mesh")
    fixture = trimesh.load(TARGETS["fixture"]["mesh"], force="mesh")
    check("liner is the smaller part, fixture the larger",
          liner.extents[0] < fixture.extents[0],
          f"{liner.extents[0]*1000:.0f} vs {fixture.extents[0]*1000:.0f} mm")
    # the fixture's socket must open along +z: material sits on the closed side
    zs = np.linspace(-fixture.extents[2]/2 + 2e-4, fixture.extents[2]/2 - 2e-4, 41)
    r = 0.25 * float(max(fixture.extents[:2]))
    solid = zs[fixture.contains(np.column_stack(
        [np.full_like(zs, r), np.zeros_like(zs), zs]))]
    check("fixture +z points out of the socket", solid.mean() < 0,
          f"material centred at z {solid.mean()*1000:+.1f} mm")

    shape = hull_shape(liner.vertices, cfg.hull_planes)
    check("hull Shape built for the liner", shape.kind == "hull" and shape.area_ref > 0,
          describe(shape))

    # --- the published frame ------------------------------------------------
    from scipy.spatial.transform import Rotation as R
    rng = np.random.default_rng(0)
    worst_ax, worst_pos = 0.0, 0.0
    for i in range(8):
        Ti = make_T(R.random(random_state=i).as_matrix(), rng.normal(0, 0.1, 3))
        Fi = axis_frame(Ti)
        worst_pos = max(worst_pos, float(np.abs(Fi[:3, 3] - Ti[:3, 3]).max()))
        worst_ax = max(worst_ax, float(np.degrees(np.arccos(np.clip(
            (Ti[:3, :3] @ [0, 0, 1.0]) @ Fi[:3, 2], -1.0, 1.0)))))
    check("over 8 random poses: position untouched, axis preserved",
          worst_pos < 1e-12 and worst_ax < 1e-3,
          f"worst {worst_pos*1e9:.1f} nm, {worst_ax*3600:.2f} arcsec")
    T = make_T(R.random(random_state=3).as_matrix(), np.array([0.01, 0.02, 0.25]))
    F = axis_frame(T)
    check("published +Z is the part's own axis",
          np.allclose(F[:3, 2], T[:3, :3] @ [0, 0, 1.0], atol=1e-9))
    check("published +X is the camera's right, perpendicular to +Z",
          abs(F[:3, 0] @ F[:3, 2]) < 1e-9 and F[0, 0] > 0)
    check("published frame is right-handed and orthonormal",
          abs(np.linalg.det(F[:3, :3]) - 1) < 1e-9
          and np.allclose(F[:3, :3].T @ F[:3, :3], np.eye(3), atol=1e-9))
    # rolling the part about its own axis must not move the published frame:
    # that is the whole point of taking the roll from the camera
    spun = make_T(T[:3, :3] @ R.from_rotvec([0, 0, 0.9]).as_matrix(), T[:3, 3])
    check("rolling the part about its axis leaves the published frame unchanged",
          np.allclose(axis_frame(spun), F, atol=1e-9))
    flip = make_T(T[:3, :3] @ R.from_rotvec([np.pi, 0, 0]).as_matrix(), T[:3, 3])
    check("flipping the part DOES flip the published +Z (up/down is kept)",
          axis_frame(flip)[:3, 2] @ F[:3, 2] < -0.99)

    # --- appearance ---------------------------------------------------------
    white = np.full((40, 40, 3), (188, 186, 180), np.uint8)
    orange = np.full((40, 40, 3), (211, 103, 70), np.uint8)
    mat = np.full((40, 40, 3), (28, 28, 30), np.uint8)
    wf = appearance_fn(TARGETS["liner"], cfg)
    of = appearance_fn(TARGETS["fixture"], cfg)
    check("white test fires on the liner's colour, not the mat",
          wf(white).mean() > 250 and wf(mat).mean() < 5)
    check("orange test fires on the fixture's colour, not the mat",
          of(orange).mean() > 250 and of(mat).mean() < 5)
    check("the two colour tests do not confuse the parts",
          wf(orange).mean() < 5 and of(white).mean() < 5)

    # --- detection on a synthetic scene -------------------------------------
    def scene(colour, radius, z=0.35):
        rgb = np.full((H, W, 3), (28, 28, 30), np.uint8)
        dep = np.full((H, W), 0.60, np.float32)
        cv2.circle(rgb, (W // 2, H // 2), radius, tuple(int(c) for c in colour), -1)
        cv2.circle(dep, (W // 2, H // 2), radius, z, -1)
        return rgb, dep

    for name, colour in (("liner", (188, 186, 180)), ("fixture", (211, 103, 70))):
        spec = TARGETS[name]
        mesh = trimesh.load(spec["mesh"], force="mesh")
        sh = hull_shape(mesh.vertices, cfg.hull_planes)
        z = 0.35
        rad = int(np.sqrt(sh.area_ref / np.pi) * K[0, 0] / z)
        c = build_parser().parse_args(["--target", name])
        resolve_target(c)
        rgb, dep = scene(colour, rad, z)
        m, info = detect_round(rgb, dep, K, sh, c, appearance_ladder(spec, c))
        check(f"{name}: detects a correctly sized disc", m is not None and info["reason"] == "ok",
              f"{info['reason']}  circ {info['circ']:.2f}  size {info['area_ratio']:.2f}x")
        rgb2, dep2 = scene(colour, int(rad * 2.4), z)
        m2, i2 = detect_round(rgb2, dep2, K, sh, c, appearance_ladder(spec, c))
        check(f"{name}: rejects a disc of the wrong size", m2 is None, i2["reason"])
        rgb3, dep3 = scene(colour, rad, z)
        cv2.rectangle(rgb3, (W // 2 - rad, H // 2 - 4), (W // 2 + 3 * rad, H // 2 + 4),
                      tuple(int(x) for x in colour), -1)
        cv2.rectangle(dep3, (W // 2 - rad, H // 2 - 4), (W // 2 + 3 * rad, H // 2 + 4), z, -1)
        m3, i3 = detect_round(rgb3, dep3, K, sh, c, appearance_ladder(spec, c))
        check(f"{name}: rejects a blob merged with a bar (circularity)",
              m3 is None or i3["reason"] != "ok", i3["reason"])

    # --- turning a pose over ------------------------------------------------
    rng = np.random.default_rng(0)

    def render_depth(m, T, noise=0.0, keep=1.0, pad=8):
        """Depth image of the mesh at T, by ray casting inside its bbox."""
        mm = m.copy()
        mm.apply_transform(T)
        uv = (K @ (mm.vertices.T / mm.vertices[:, 2]))[:2].T
        u0, v0 = np.floor(uv.min(0) - pad).astype(int)
        u1, v1 = np.ceil(uv.max(0) + pad).astype(int)
        uu, vv = np.meshgrid(np.arange(max(u0, 0), min(u1, W)),
                             np.arange(max(v0, 0), min(v1, H)))
        uu, vv = uu.ravel().astype(float), vv.ravel().astype(float)
        d = (np.linalg.inv(K) @ np.stack([uu, vv, np.ones_like(uu)])).T
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        loc, idx, _ = mm.ray.intersects_location(np.zeros_like(d), d,
                                                 multiple_hits=False)
        flat = np.full(len(d), np.nan)
        flat[idx] = loc[:, 2]
        g = np.isfinite(flat)
        uu, vv, z = uu[g].astype(int), vv[g].astype(int), flat[g]
        if noise:
            z = z + rng.normal(0, noise, z.size)
        if keep < 1.0:
            k = rng.random(z.size) < keep
            uu, vv, z = uu[k], vv[k], z[k]
        dep = np.zeros((H, W), np.float32)
        dep[vv, uu] = z
        return dep

    def settle(T0, m, dep, r_out, c):
        """
        Where the refiner leaves a wrong-way-up pose: slid along the line of
        sight until the mesh sits on the surface it can actually see, which is
        the pose that makes the residuals centre on zero. Testing against a
        pose that has NOT been slid is what hid this bug -- turning such a pose
        over in place leaves it ~29 mm out of position, so the CORRECT
        hypothesis loses and the test confidently returns the wrong answer,
        which is exactly what happened on the robot.
        """
        c0 = T0[:3, 3]
        rpx = c.flip_radius * r_out * K[0, 0] / c0[2]
        uv = K @ (c0 / c0[2])
        g = np.arange(-rpx, rpx, c.flip_step)
        uu, vv = np.meshgrid(g + uv[0], g + uv[1])
        k = (((uu - uv[0]) ** 2 + (vv - uv[1]) ** 2 <= rpx * rpx)
             & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H))
        uu, vv = uu[k], vv[k]
        z = dep[vv.astype(int), uu.astype(int)]
        k = (z > c.z_min) & (z < c0[2] + c.flip_depth_window)
        uu, vv, z = uu[k], vv[k], z[k]
        if z.size < c.flip_min_px:
            return T0.copy()
        pred = mesh_depth(T0, m, K, uu, vv)
        ok = np.isfinite(pred)
        if ok.sum() < c.flip_min_px:
            return T0.copy()
        T = T0.copy()
        T[2, 3] += float(np.median(z[ok] - pred[ok]))
        return T

    T = make_T(R.random(random_state=11).as_matrix(), np.array([0.01, -0.02, 0.19]))
    F = flipped_pose(T)
    check("turning a pose over keeps its position",
          np.allclose(F[:3, 3], T[:3, 3], atol=1e-12))
    check("turning a pose over reverses its axis", F[:3, 2] @ T[:3, 2] < -0.999)
    check("turning a pose over stays a rotation",
          abs(np.linalg.det(F[:3, :3]) - 1) < 1e-12
          and np.allclose(F[:3, :3].T @ F[:3, :3], np.eye(3), atol=1e-12))
    check("turning a pose over twice is the identity",
          np.allclose(flipped_pose(F), T, atol=1e-12))
    # it must turn about a diameter, not about the part's own axis, or the C6
    # symmetry would absorb it and nothing would change
    check("the turn is about a diameter, not the part's own axis",
          abs((F[:3, :3].T @ T[:3, :3])[2, 2] + 1) < 1e-12)
    centre = np.array([0.003, -0.004, 0.011])      # a mesh that is NOT centred
    tf = np.eye(4)
    tf[:3, 3] = -centre
    check("the pose_last round trip survives an off-centre mesh",
          np.allclose((T @ np.linalg.inv(tf)) @ tf, T, atol=1e-12))

    for name in ("liner", "fixture"):
        c = build_parser().parse_args(["--target", name])
        resolve_target(c)
        m = trimesh.load(c.mesh, force="mesh")
        r_out = outer_radius(m)
        # the flip has to be a real change in shape, or nothing could tell the
        # two ways up apart. Measured as the symmetry check is, and against the
        # part's OWN symmetries, so it reads as "far more different than a
        # rotation that changes nothing" rather than an absolute distance.
        from scipy.spatial import cKDTree as _KD
        P = trimesh.sample.sample_surface(m, 120000)[0]
        tree = _KD(P)
        off = lambda M: float((tree.query(P @ np.asarray(M).T)[0] > 0.0005).mean())
        same = max(off(sy[:3, :3]) for sy in np.load(c.symmetry))
        turned = off(flipped_pose(np.eye(4))[:3, :3])
        check(f"{name}: the two ways up are different shapes",
              turned > 0.10 and turned > 5 * max(same, 1e-4),
              f"turned over {turned*100:.1f}% off vs {same*100:.2f}% for its "
              f"own symmetries")

        worst_keep, worst_turn, bad = 1.0, 1.0, []
        for up in (True, False):
            for dist in (0.14, 0.22, 0.35):
                for tilt in (0, 25):
                    base = np.diag([1.0, -1.0, -1.0]) if up else np.eye(3)
                    Tt = make_T(R.from_rotvec([np.deg2rad(tilt), 0, 0]).as_matrix()
                                @ base, np.array([0.0, 0.0, dist]))
                    dep = render_depth(m, Tt, 0.0015, 0.40)
                    # a correct pose must be left alone; a stuck one must flip
                    for tag, T0 in (("correct", Tt), ("stuck", flipped_pose(Tt))):
                        Ts = settle(T0, m, dep, r_out, c)
                        turn, a, b = flip_verdict(Ts, m, K, dep, r_out, c)
                        want = tag == "stuck"
                        if want:
                            worst_turn = min(worst_turn, a - b)
                        else:
                            worst_keep = min(worst_keep, b - a)
                        if turn is not want:
                            bad.append(f"{tag} {dist*100:.0f}cm tilt {tilt} "
                                       f"{'up' if up else 'down'}: {a:.0%}/{b:.0%}")
        check(f"{name}: keeps a correct pose, turns over a stuck one",
              not bad, "; ".join(bad[:3]))
        check(f"{name}: both verdicts clear the decision ratio",
              min(worst_keep, worst_turn) > 0.0,
              f"keep {worst_keep*1000:+.2f} mm, turn {worst_turn*1000:+.2f} mm "
              f"(decides at a ratio of {c.flip_ratio:.2f})")
        # it must say "cannot tell" rather than guess when there is no depth
        turn, a, b = flip_verdict(make_T(np.eye(3), np.array([0.0, 0.0, 0.2])),
                                  m, K, np.zeros((H, W), np.float32), r_out, c)
        check(f"{name}: says 'cannot tell' when the disc has no depth",
              turn is None, f"turn={turn}")

    # --- the gates these parts need relaxed ---------------------------------
    for name in ("liner", "fixture"):
        c = build_parser().parse_args(["--target", name])
        resolve_target(c)
        check(f"{name}: ring-relief gate is off",
              c.min_relief == -np.inf, f"min_relief {c.min_relief}")
        check(f"{name}: depth gate passes a big blob with sparse depth",
              c.min_depth_frac <= 0.25 and c.min_depth_px <= 1000,
              f"{c.min_depth_frac:.0%} and {c.min_depth_px} px "
              f"(the liner measured 30-47% over a whole run)")

    # --- axis smoothing -----------------------------------------------------
    a0 = np.array([0.1, 0.0, -1.0]); a0 /= np.linalg.norm(a0)
    T0 = make_T(reference_frame(a0), np.zeros(3))
    sm = smooth_axis(None, T0, 0.35)
    check("smoothing starts at the first measurement, not at zero",
          np.allclose(sm, a0, atol=1e-9))
    # a noisy sequence about a fixed truth must settle nearer to it than the
    # raw frames do, or the smoothing is not buying anything
    rng = np.random.default_rng(0)
    raw_err = sm_err = 0.0
    for _ in range(60):
        a = a0 + rng.normal(0, 0.05, 3)
        a /= np.linalg.norm(a)
        sm = smooth_axis(sm, make_T(reference_frame(a), np.zeros(3)), 0.35)
        raw_err += np.degrees(np.arccos(np.clip(a @ a0, -1, 1)))
        sm_err += np.degrees(np.arccos(np.clip(sm @ a0, -1, 1)))
    check("smoothing cuts axis jitter at a steady pose",
          sm_err < 0.5 * raw_err, f"{sm_err/60:.2f} deg vs raw {raw_err/60:.2f} deg")
    flipped = smooth_axis(a0, make_T(reference_frame(-a0 + 1e-3), np.zeros(3)), 0.35)
    check("a sign change resets instead of averaging through 90 deg",
          flipped @ a0 < -0.99)
    check("--axis-ema 1.0 disables smoothing",
          np.allclose(smooth_axis(a0, T0, 1.0), a0, atol=1e-9))

    print("\nSELFTEST " + ("PASSED" if ok else "FAILED"))
    return ok


# ==============================================================================
# Main
# ==============================================================================

def main():
    args = build_parser().parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)

    import json
    import trimesh
    import pyrealsense2 as rs
    import zmq
    from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor
    import nvdiffrast.torch as dr

    spec = resolve_target(args)
    mesh = trimesh.load(args.mesh, force="mesh")
    shape = hull_shape(mesh.vertices, args.hull_planes)
    half_extents = shape.extents / 2.0
    appearance = appearance_fn(spec, args)        # assess_pose scores with this
    ladder = appearance_ladder(spec, args)        # the detector walks these
    syms = None if args.no_symmetry else np.load(args.symmetry)
    print(f"[Model] {args.target}: {np.round(shape.extents*1000, 1)} mm, "
          f"{spec['colour']}, +z out of the {spec['up']}, "
          f"depth tol {args.depth_tol*1000:.0f} mm")
    print(f"[Model] {describe(shape)}")
    print(f"[Model] {'symmetry NOT declared' if syms is None else f'{len(syms)} symmetries (C6)'}")
    how = ("OFF" if args.no_flip_test else
           f"every {args.flip_every} frames, {args.flip_votes}/{args.flip_window} "
           f"votes to turn over")
    r_out = outer_radius(mesh)
    print(f"[Model] flip check {how}   relief gate off "
          f"(both parts rest on their widest point)")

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

    print(f"[ZMQ] Binding publisher to tcp://0.0.0.0:{args.port}")
    socket = zmq.Context().socket(zmq.PUB)
    socket.bind(f"tcp://0.0.0.0:{args.port}")

    state, T_co, axis_s = "SEARCH", None, None
    good_streak = bad_streak = seq = 0
    flip_hist = collections.deque(maxlen=max(args.flip_window, 1))
    flip_fit = (float("nan"), float("nan"))
    q = dict(reason="", ok=False)
    det_info = dict(reason="waiting for frames", area=0, circ=0.0, z=0.0, area_ratio=0.0)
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
                mask, det_info = detect_round(rgb, depth_m, cam_K, shape, args, ladder)
                good_streak = good_streak + 1 if mask is not None else 0
                if mask is not None and good_streak >= args.confirm:
                    print(f"\n[FoundationPose] Registering {args.target} "
                          f"(blob {det_info['area']} px at {det_info['z']*100:.0f} cm, "
                          f"circularity {det_info['circ']:.2f})...")
                    T_raw = estimator.register(K=cam_K, rgb=rgb, depth=depth_fp,
                                               ob_mask=(mask > 0), iteration=args.reg_iters)
                    q = assess_pose(T_raw, cam_K, depth_m, rgb, half_extents, args,
                                    shape=shape, appearance=appearance,
                                    appearance_label=spec["colour"],
                                    object_label=args.target)
                    if q["ok"] and not args.no_flip_test:
                        # register() scores a grid of hypotheses, but the grid is
                        # collapsed by the C6 symmetry and the two ways up of a
                        # near-flat disc score closely, so settle it once here
                        # rather than starting a track that is wrong from frame 1.
                        turn, a, b = flip_verdict(T_raw, mesh, cam_K, depth_m,
                                                   r_out, args)
                        flip_fit = (a, b)
                        if turn:
                            T_raw = flipped_pose(T_raw)
                            apply_pose(estimator, T_raw)
                            flip_hist.clear()
                            print(f"[FoundationPose] Registered upside down "
                                  f"(fits the mesh to {a*1000:.1f} mm, vs "
                                  f"{b*1000:.1f} mm turned over); turned it over.")
                            q = assess_pose(T_raw, cam_K, depth_m, rgb,
                                            half_extents, args, shape=shape,
                                            appearance=appearance,
                                            appearance_label=spec["colour"],
                                            object_label=args.target)
                    if q["ok"]:
                        T_co, axis_s = axis_frame(T_raw), None
                        state, good_streak, bad_streak = "TRACK", 0, 0
                        print(f"[FoundationPose] Registered. support {q['support']:.0%}, "
                              f"{spec['colour']} {q['green']:.0%}, axis "
                              f"{axis_tilt_deg(T_co):.0f} deg from camera-up")
                    else:
                        good_streak = 0
                        print(f"[FoundationPose] Registration rejected: {q['reason']}")
            else:
                T_raw = estimator.track_one(rgb=rgb, depth=depth_fp, K=cam_K,
                                            iteration=args.fp_iters)
                q = assess_pose(T_raw, cam_K, depth_m, rgb, half_extents, args,
                                shape=shape, appearance=appearance,
                                appearance_label=spec["colour"],
                                object_label=args.target)
                if (q["ok"] and not args.no_flip_test
                        and seq % max(args.flip_every, 1) == 0):
                    turn, a, b = flip_verdict(T_raw, mesh, cam_K, depth_m,
                                               r_out, args)
                    flip_fit = (a, b)
                    if turn is not None:
                        flip_hist.append(turn)
                    if sum(flip_hist) >= args.flip_votes:
                        T_raw = flipped_pose(T_raw)
                        apply_pose(estimator, T_raw)   # recovers on the next frame
                        axis_s = None
                        flip_hist.clear()
                        print(f"\n[FoundationPose] Part turned over "
                              f"(fits the mesh to {a*1000:.1f} mm, vs {b*1000:.1f} mm "
                              f"the other way up); flipped the pose.")
                    q = assess_pose(T_raw, cam_K, depth_m, rgb, half_extents, args,
                                    shape=shape, appearance=appearance,
                                    appearance_label=spec["colour"],
                                    object_label=args.target)
                if q["ok"]:
                    axis_s = smooth_axis(axis_s, T_raw, args.axis_ema)
                    T_co = make_T(reference_frame(axis_s), T_raw[:3, 3])
                    bad_streak = 0
                else:
                    bad_streak += 1
                    if bad_streak >= args.lost_after:
                        print(f"\n[FoundationPose] Lost after {bad_streak} bad frames "
                              f"({q['reason']}); re-registering.")
                        estimator.pose_last = None
                        state, T_co, good_streak = "SEARCH", None, 0

            valid = bool(state == "TRACK" and q["ok"] and T_co is not None)
            payload = {
                "valid": valid, "t_capture": t_capture, "t_send": time.time(),
                "seq": seq, "state": state, "target": args.target,
                "reason": q["reason"] if state == "TRACK" else det_info["reason"],
                # the roll is camera-derived, so there is no branch to snap
                "snapped": False,
                "quality": {k: round(float(q.get(k, 0.0)), 4) for k in
                            ("support", "contradict", "occluded", "green",
                             "in_frame", "evidence", "depth_frac", "relief")},
            }
            if valid:
                payload["T_cam_obj"] = T_co.tolist()
            socket.send_json(payload)
            seq += 1
            fps = 1.0 / max(time.perf_counter() - t_start, 1e-6)

            if not args.no_gui or rec is not None:
                disp = bgr.copy()
                if state == "TRACK" and T_co is not None:
                    draw_hull_outline(disp, cam_K, T_co, shape,
                                      (0, 255, 0) if valid else (0, 165, 255))
                    draw_projected_axes(disp, cam_K, T_co, 0.03)
                    put(disp, f"TRACK {args.target}  {fps:4.1f} fps   "
                              f"dist {np.linalg.norm(T_co[:3,3])*100:5.1f} cm", 0,
                        (0, 255, 0) if valid else (0, 165, 255))
                    put(disp, f"support {q['support']:4.0%}  occl {q['occluded']:4.0%}  "
                              f"{spec['colour']} {q['green']:4.0%}  "
                              f"inframe {q['in_frame']:4.0%}", 1)
                    # T_co[2,2] is the camera-Z component of the part's own +Z:
                    # negative means +Z points back at the camera. The angle from
                    # camera-up that used to be shown here is a different
                    # question entirely -- it says where +Z sits in the IMAGE,
                    # not which way the part is facing -- and reading it as
                    # up/down is what made a dome-up liner report "dome away".
                    facing = "UP (toward the camera)" if T_co[2, 2] < 0 else \
                             "DOWN (away from the camera)"
                    put(disp, f"{spec['up']} is {facing}   "
                              f"+Z {axis_tilt_deg(T_co):3.0f} deg from camera-up   "
                              f"roll from camera", 2,
                        (0, 255, 0) if T_co[2, 2] < 0 else (0, 200, 255))
                    a, b = flip_fit
                    put(disp, "flip check off" if args.no_flip_test else
                              "flip check: too little depth to tell"
                              if not np.isfinite(a) else
                              f"mesh fit {a*1000:4.1f} mm as posed / "
                              f"{b*1000:4.1f} mm turned over"
                              + (f"   turn-over votes {sum(flip_hist)}/"
                                 f"{args.flip_votes}" if sum(flip_hist) else ""), 4)
                    if not valid:
                        put(disp, f"INVALID: {q['reason']}  "
                                  f"(bad {bad_streak}/{args.lost_after})", 3, (0, 140, 255))
                else:
                    if mask is not None:
                        disp[mask > 0] = (0.45 * disp[mask > 0]
                                          + 0.55 * np.array([0, 255, 0])).astype(np.uint8)
                    put(disp, f"SEARCH {args.target} ({spec['colour']})  {fps:4.1f} fps",
                        0, (0, 165, 255))
                    put(disp, det_info["reason"], 1,
                        (0, 255, 0) if det_info["reason"] == "ok" else (0, 165, 255))
                    put(disp, f"blob {det_info['area']} px   circ {det_info['circ']:.2f}   "
                              f"size {det_info['area_ratio']:.2f}x   "
                              f"depth {det_info['depth_frac']:.0%} "
                              f"({det_info['depth_px']} px)   "
                              f"rung {det_info['level']}   "
                              f"confirm {good_streak}/{args.confirm}", 2)
                if rec is not None:
                    cv2.circle(disp, (disp.shape[1] - 232, 20), 8, (0, 0, 255), -1)
                    for col, th in (((0, 0, 0), 3), ((0, 0, 255), 1)):
                        cv2.putText(disp, f"REC {rec.seconds:5.1f}s  {rec.frames:5d}f",
                                    (disp.shape[1] - 214, 27), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, col, th, cv2.LINE_AA)
                    rec.add(disp, payload, bgr, depth_u16)

            if not args.no_gui:
                cv2.imshow(f"Liner/Fixture Tracker - {args.target}", disp)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    break
                elif key == ord('r'):
                    if rec is None:
                        rec = Recorder(args.record_dir, args.record_fps,
                                       (bgr.shape[1], bgr.shape[0]), args.record_raw,
                                       cam_K, depth_scale)
                        print(f"\n[Recorder] Recording to {rec.dir}   Ctrl+C to stop.")
                    else:
                        print(f"\n[Recorder] Already recording ({rec.frames} frames).")
                elif key == ord('n'):
                    estimator.pose_last = None
                    state, T_co = "SEARCH", None
                    good_streak = bad_streak = 0
                    print("\n[FoundationPose] Reset by operator.")

    except KeyboardInterrupt:
        pass
    finally:
        if rec is not None:
            d_, frames_, secs_ = rec.close()
            print(f"\n[Recorder] Saved {frames_} frames ({secs_:.1f} s) to {d_}")
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
