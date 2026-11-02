#!/usr/bin/env python3
"""
FoundationPose tracker for the black M5 x 40 socket head cap screw.

Same architecture as fp_realsense_direct.py (the green cube runner), whose
generic pieces this imports: the pose gates (assess_pose on a Shape), the
support-plane fit (estimate_up), the ZMQ payload schema and the Recorder.
Everything the cube runner knows about its target is replaced here:

  detection  the screw is a DARK elongated blob on a lighter background
             (detect_dark): a brightness ladder, then shape gates -- length to
             width, fill of its rotated box -- then size against the mesh.
  geometry   the pose gates use the mesh's convex hull (hull_shape), not a
             box: silhouette from the hull vertices, depth from a support
             polytope of --hull-planes directions.
  roll       a body of revolution has no observable roll about its axis, so
             FoundationPose's roll drifts, and snapping it to symmetry
             branches only turns the drift into jumps (26 snaps in seconds,
             measured). canonicalise_axis rebuilds the frame every frame from
             two measured directions instead: the tracked axis and the table
             normal. Because of that, "up" is not carried through the tracked
             rotation (the cube runner does that) but held in camera
             coordinates between fits, and the table is re-fitted much closer
             in (--plane-min-dist 6 cm).

  identity   depth cannot tell a screw from a screw-sized piece of a black
             cable or the laptop's edge: both are ~5 mm proud of the table and
             agree with the hull within tolerance (measured: support 93-100%
             on all three). What does tell them apart is checked once, at
             registration (verify_registration): the pose rests on the fitted
             table (no plane -> no registration; axis within --max-lean of it),
             the dark width at the head end exceeds the shank's (a cable is
             uniform; this also catches a head/tip flip), and the pixels just
             past both ends are NOT dark (a cable or an edge continues). The
             detector also refuses candidates that are fragments of a larger
             dark region (--whole-object), and remembers where a registration
             was rejected for --reject-memory seconds so it moves on.

Object frame published in T_cam_obj:
  +Z (blue)   the screw axis, tip -> head (from the mesh, make_screw_mesh.py)
  +Y (green)  down into the table -- the approach direction of a top-down
              grasp, the role +Y has for the cube (where it points away from
              the camera)
  +X (red)    Y x Z, across the shank: the axis the jaws close along
Standing within --min-tilt of vertical, the roll comes from the camera's
viewing direction instead (+Y away from the camera, like the cube).

The ZMQ payload has the cube runner's schema; quality["green"] carries the
dark fraction here.

    python fp_realsense_screw.py                 # defaults: the M5 x 40 assets
    python fp_realsense_screw.py --selftest      # geometry checks, no camera/GPU
"""

import os
import sys
import time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp_realsense_direct as fp
from fp_realsense_direct import (ROOT, make_T, geodesic_angle, clean_mask, fill_holes, Shape,
                                 assess_pose, estimate_up, draw_projected_axes, put, Recorder)

DEFAULT_MESH = f"{ROOT}/perception/assets/m5x40_shcs_black.ply"
DEFAULT_SYMS = f"{ROOT}/perception/assets/m5x40_shcs_symmetry_tfs.npy"


# ==============================================================================
# Detection: a dark elongated blob
# ==============================================================================

def dark_mask(rgb, v_max):
    """
    Pixels darker than v_max on every channel: black-oxide steel on light
    foam. Brightness alone, deliberately -- near-black pixels have noisy hue
    and saturation, so a colour test would only throw away real screw pixels.
    """
    return (rgb.max(axis=2) < v_max).astype(np.uint8) * 255


def detect_dark(rgb, depth_m, K, shape, cfg, avoid=()):
    """
    SEARCH-stage detector. Same contract as the cube runner's detect_cube:
    one connected component or None, plus the reason for the HUD.

    Darkness is a weaker cue than green (shadows, the gripper and the frame
    edge are all dark somewhere), so candidates are also gated on shape: the
    screw is elongated and fills its rotated bounding box, a shadow is neither.
    Blobs touching the frame edge are skipped outright: a 45 mm screw fits the
    frame at any working range, so a clipped blob is not the screw. A candidate
    that grows by more than --whole-object at the loosest brightness is a
    fragment of something bigger (a cable under uneven light, the laptop's
    edge), not the screw. `avoid` is (u, v, radius_px) circles where a
    registration was recently rejected.
    """
    H, W = depth_m.shape[:2]
    info = dict(reason="", area=0, level=-1, z=0.0, depth_frac=0.0,
                area_ratio=0.0, border=False, aspect=0.0, solidity=0.0, whole=1.0)
    f = 0.5 * (K[0, 0] + K[1, 1])
    ladder = tuple(cfg.dark_v_max - step for step in (60, 40, 20, 0))   # strict first
    loose = clean_mask(dark_mask(rgb, ladder[-1]), cfg.morph)
    _, loose_labels, loose_stats, _ = cv2.connectedComponentsWithStats(loose, 8)

    for level, v_max in enumerate(ladder):
        raw = clean_mask(dark_mask(rgb, v_max), cfg.morph)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
        if n <= 1:
            info["reason"] = "no dark pixels"
            continue
        # Largest few first: the screw is normally the biggest dark thing that
        # is not touching the frame edge.
        order = 1 + np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:6]
        for idx in order:
            area = int(stats[idx, cv2.CC_STAT_AREA])
            info.update(area=area, level=level)
            if area < cfg.min_area:
                info["reason"] = f"blob too small ({area} px < {cfg.min_area})"
                break                                    # the rest are smaller still
            x, y, w, h = (stats[idx, cv2.CC_STAT_LEFT], stats[idx, cv2.CC_STAT_TOP],
                          stats[idx, cv2.CC_STAT_WIDTH], stats[idx, cv2.CC_STAT_HEIGHT])
            info["border"] = bool(x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1)
            if info["border"]:
                info["reason"] = "dark blob touches the image border"
                continue
            cx, cy = x + w / 2.0, y + h / 2.0
            if any((cx - au) ** 2 + (cy - av) ** 2 < ar ** 2 for au, av, ar in avoid):
                info["reason"] = "recently rejected here"
                continue
            comp = (labels == idx).astype(np.uint8) * 255
            cnts = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            _, (rw, rh), _ = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
            long_side, short_side = max(rw, rh), max(min(rw, rh), 1.0)
            info["aspect"] = long_side / short_side
            info["solidity"] = area / max(long_side * short_side, 1.0)
            if not (cfg.aspect_lo <= info["aspect"] <= cfg.aspect_hi):
                info["reason"] = (f"not elongated ({info['aspect']:.1f}:1, want "
                                  f"{cfg.aspect_lo:g}-{cfg.aspect_hi:g})")
                continue
            if info["solidity"] < cfg.solidity_min:
                info["reason"] = f"ragged blob (fills {info['solidity']:.0%} of its box)"
                continue
            under = loose_labels[comp > 0]
            lab = int(np.bincount(under).argmax()) if under.size else 0
            whole = int(loose_stats[lab, cv2.CC_STAT_AREA]) if lab > 0 else area
            info["whole"] = whole / max(area, 1)
            if whole > cfg.whole_object * area:
                info["reason"] = f"piece of a larger dark region (x{whole / area:.1f} at the loose level)"
                continue

            mask = fill_holes(comp)
            d = depth_m[mask > 0]
            good = (d > cfg.z_min) & (d < cfg.z_max)
            info["depth_frac"] = float(good.mean()) if d.size else 0.0
            if info["depth_frac"] < cfg.min_depth_frac:
                info["reason"] = f"no depth on blob ({info['depth_frac']:.0%})"
                continue
            z = float(np.median(d[good]))
            info["z"] = z

            # Apparent size against the mesh: the mean projected area of its
            # convex hull (Cauchy: surface area / 4) scaled to this distance.
            # Side-on the screw is ~1.0x of that, end-on ~0.25x.
            expect = shape.area_ref * (f / z) ** 2
            info["area_ratio"] = area / expect
            if not (cfg.area_lo <= info["area_ratio"] <= cfg.area_hi):
                info["reason"] = (f"wrong size for {z*100:.0f} cm "
                                  f"({info['area_ratio']:.2f}x expected)")
                continue
            info["reason"] = "ok"
            return mask, info

    return None, info


def verify_registration(T, K, rgb, shape, axis, up_cam, up_info, cfg):
    """
    Once, when a registration has passed the depth gates: is this the screw,
    or a screw-sized piece of something else? Depth cannot say -- a black
    cable and the laptop's edge both stand ~5 mm proud and fit the hull within
    tolerance. Three things the screw has and they do not:
      1. it rests on the table: a plane must have been fitted under it and
         the axis lies within --max-lean of that plane
      2. it has a head at the +axis end (as make_screw_mesh.py defines it):
         the dark width there exceeds the shank's by --head-ratio-min. A
         cable is uniform; a head at the wrong end means the tracker has it
         flipped, which is also fatal for a grasp
      3. it ends where the model ends: the pixels just past both ends must
         not be dark -- a cable or an edge continues
    Returns (ok, reason, info). Widths are metres at the object's depth.
    """
    info = dict(lean_deg=float("nan"), head_w=0.0, shank_w=0.0, end_dark=(0.0, 0.0))
    R, t = T[:3, :3], T[:3, 3]
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    z = R @ a
    if not cfg.no_plane_up:
        if not up_info.get("ok"):
            return False, f"no table plane under it ({up_info.get('reason', '?')})", info
        info["lean_deg"] = float(np.degrees(np.arcsin(np.clip(abs(z @ up_cam), 0.0, 1.0))))
        if info["lean_deg"] > cfg.max_lean:
            return False, f"leaning {info['lean_deg']:.0f} deg out of the table", info

    s = shape.points @ a
    s_min, s_max = float(s.min()), float(s.max())
    L = s_max - s_min
    r_max = float(np.linalg.norm(shape.points - np.outer(s, a), axis=1).max())
    view = t / max(np.linalg.norm(t), 1e-9)
    across = np.cross(z, view)                   # across the shank, in the image plane
    if np.linalg.norm(across) < 1e-6:
        return False, "pointing straight at the camera", info
    across /= np.linalg.norm(across)
    dark = dark_mask(rgb, cfg.dark_v_max)
    Hh, Ww = dark.shape

    def dark_frac(P):
        """Fraction of dark pixels under 3D camera-frame points; nan if off frame."""
        P = P[P[:, 2] > 1e-3]
        if len(P) == 0:
            return float("nan")
        uv = (K @ (P.T / P[:, 2]))[:2].T
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        inb = (u >= 0) & (u < Ww) & (v >= 0) & (v < Hh)
        if inb.sum() < 0.5 * len(P):
            return float("nan")
        return float((dark[v[inb], u[inb]] > 0).mean())

    step = 0.00025
    tt = np.arange(-2.5 * r_max, 2.5 * r_max + step / 2, step)

    def width_at(s0):
        P = t[None, :] + np.outer(np.full(len(tt), s0), z) + np.outer(tt, across)
        return dark_frac(P) * len(tt) * step

    head_w = np.median([width_at(s_max - f * L) for f in (0.03, 0.06, 0.09)])
    shank_w = np.median([width_at(s_min + f * L) for f in (0.20, 0.30, 0.40)])
    if not (np.isfinite(head_w) and np.isfinite(shank_w)):
        return False, "width samples run off the frame", info
    info.update(head_w=float(head_w), shank_w=float(shank_w))
    ratio = head_w / max(shank_w, 1e-6)
    mm = f"{head_w*1e3:.1f} vs {shank_w*1e3:.1f} mm"
    if ratio < 1.0 / cfg.head_ratio_min:
        return False, f"flipped: the head end is the narrow end ({mm})", info
    if ratio < cfg.head_ratio_min:
        return False, f"no head, uniform width ({mm}): a cable?", info

    gap, cap = 0.002, 0.006
    ss = np.arange(gap, gap + cap + 1e-9, 0.001)
    ww = np.arange(-r_max, r_max + 1e-9, 0.001)
    S, Wd = (m.ravel() for m in np.meshgrid(ss, ww))
    ends = []
    for s_end, sign in ((s_max, 1.0), (s_min, -1.0)):
        P = t[None, :] + np.outer(s_end + sign * S, z) + np.outer(Wd, across)
        ends.append(dark_frac(P))
    info["end_dark"] = (ends[0], ends[1])
    for name, frac in (("head", ends[0]), ("tip", ends[1])):
        if not np.isfinite(frac):
            return False, f"the {name} end runs off the frame", info
    if max(ends) > cfg.end_dark_max:
        which = "head" if ends[0] >= ends[1] else "tip"
        return False, (f"dark continues past the {which} end ({max(ends):.0%}): "
                       f"part of something longer"), info
    return True, "ok", info


# ==============================================================================
# Geometry: the convex hull of the mesh
# ==============================================================================

def hull_shape(vertices, n_dirs=64):
    """
    A Shape from the convex hull of any mesh. Depth comes from a support
    polytope: the hull's support function sampled on n_dirs Fibonacci-sphere
    directions plus the six axes. At 64 directions it overshoots the hull by
    under 2% of the object's size, and planes x pixels is far cheaper than
    triangles x pixels every frame.
    """
    from scipy.spatial import ConvexHull
    hull = ConvexHull(np.asarray(vertices, float))
    pts = hull.points[hull.vertices]
    i = np.arange(n_dirs) + 0.5
    phi, th = np.arccos(1 - 2 * i / n_dirs), np.pi * (1 + 5 ** 0.5) * i
    N = np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])
    N = np.vstack([N, np.eye(3), -np.eye(3)])
    h = (pts @ N.T).max(axis=0)                       # support function = plane offsets
    # Resting on a hull face puts the origin h_i above the table -- min h is the
    # nearest face, e.g. the screw lying tilted on its head rim and tip (3.1 mm);
    # max h is standing on end. 0.7 and 1.15 are margin for plane-fit error.
    return Shape("hull", pts, N, h, hull.area / 4.0,
                 (0.7 * float(h.min()), 1.15 * float(h.max())),
                 pts.max(axis=0) - pts.min(axis=0))


def describe(shape):
    lo, hi = shape.height_range
    return (f"convex hull: {len(shape.points)} vertices, {len(shape.offsets)} planes, "
            f"mean projected area {shape.area_ref*1e6:.0f} mm^2, rests "
            f"{lo*1000:.1f}-{hi*1000:.1f} mm above the table")


def draw_hull_outline(img, K, T_co, shape, color=(0, 255, 255)):
    """The projected hull outline -- what the pose gates measure against -- so
    the overlay hugs the screw instead of showing its 8 x 8 x 45 mm cuboid."""
    P = (T_co[:3, :3] @ shape.points.T + T_co[:3, 3:4]).T
    if np.any(P[:, 2] <= 0.01):
        return
    uv = (K @ (P.T / P[:, 2]))[:2].T.astype(np.float32)
    hull = cv2.convexHull(uv.reshape(-1, 1, 2)).astype(np.int32)
    cv2.polylines(img, [hull], True, color, 2, cv2.LINE_AA)


# ==============================================================================
# Roll: a body of revolution
# ==============================================================================

def symmetry_axis(syms, tol_deg=1.0):
    """
    The common axis of a symmetry group made of rotations about one line (the
    screw: 12 x 30 deg about +Z), as a unit vector in the object frame, or None
    when the rotations have different axes (the cube's 24). Sign: positive end.
    """
    axes = []
    for S in syms:
        if geodesic_angle(S) < np.deg2rad(0.5):
            continue                                        # identity
        w = np.array([S[2, 1] - S[1, 2], S[0, 2] - S[2, 0], S[1, 0] - S[0, 1]])
        if np.linalg.norm(w) < 1e-6:                        # 180 deg: column of S + I
            M = S + np.eye(3)
            w = M[:, int(np.argmax(np.linalg.norm(M, axis=0)))]
        w = w / np.linalg.norm(w)
        if w[int(np.argmax(np.abs(w)))] < 0:
            w = -w
        axes.append(w)
    if len(axes) < 2:
        return None
    if all(abs(a @ axes[0]) > np.cos(np.deg2rad(tol_deg)) for a in axes):
        return axes[0]
    return None


def canonicalise_axis(T, axis, up_cam, min_tilt_deg=15.0):
    """
    Roll labelling for a body of revolution -- the continuous-symmetry
    counterpart of the cube runner's canonicalise().

    The roll is not taken from the tracker at all. The frame is rebuilt from
    two measured directions, the tracker's symmetry axis (which end is the
    head IS observable) and the table normal; see the module docstring for
    the resulting +X/+Y/+Z. Returns (T_canon, roll_source), roll_source being
    "table" or, within min_tilt_deg of standing on end, "camera".
    """
    R = T[:3, :3]
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    z = R @ a
    ref, src = -np.asarray(up_cam, float), "table"
    if abs(ref @ z) > np.cos(np.deg2rad(min_tilt_deg)):
        ref, src = np.array([0.0, 0.0, 1.0]), "camera"
    y = ref - (ref @ z) * z
    y = y / max(np.linalg.norm(y), 1e-9)
    x = np.cross(y, z)
    # Object-frame basis (a1, a2, axis), right-handed, the identity for axis +Z.
    tmp = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    a1 = tmp - (tmp @ a) * a
    a1 = a1 / np.linalg.norm(a1)
    B = np.column_stack([a1, np.cross(a, a1), a])
    return make_T(np.column_stack([x, y, z]) @ B.T, T[:3, 3]), src


# ==============================================================================
# CLI
# ==============================================================================

def build_parser():
    """The cube runner's parser with the screw's assets and gates as defaults."""
    p = fp.build_parser()
    p.description = __doc__
    p.set_defaults(mesh=DEFAULT_MESH, symmetry=DEFAULT_SYMS,
                   min_relief=0.0025,      # 30% of the 8.3 mm head: it stands its own thickness proud
                   max_px=2500,            # the hull depth model costs planes x pixels per frame
                   plane_min_dist=0.06)    # the roll needs the table normal; the ring is foam close in
    for a in p._actions:
        if a.dest == "mesh":
            a.help = "screw mesh, metres, vertex colours (perception/make_screw_mesh.py)"
        elif a.dest == "symmetry":
            a.help = ("rotations about the screw axis (12 x 30 deg): registration "
                      "hypotheses, and via symmetry_axis() the roll convention")
    g = p.add_argument_group("screw")
    g.add_argument('--dark-v-max', type=int, default=105,
                   help="loosest brightness (max of R,G,B) a pixel may have to count as "
                        "dark; the ladder tries 60/40/20 below it first")
    g.add_argument('--aspect-lo', type=float, default=2.5,
                   help="dark blob length:width must be at least this (screw side-on ~5.4)")
    g.add_argument('--aspect-hi', type=float, default=12.0)
    g.add_argument('--solidity-min', type=float, default=0.5,
                   help="dark blob area / its rotated bounding box; rejects ragged shadow")
    g.add_argument('--hull-planes', type=int, default=64,
                   help="support directions of the hull depth model (plus the 6 axes)")
    g.add_argument('--min-tilt', type=float, default=15.0,
                   help="deg from vertical below which the roll reference switches from "
                        "the table normal to the camera")
    g.add_argument('--whole-object', type=float, default=1.6,
                   help="reject a candidate that grows by more than this factor at the "
                        "loosest brightness: a fragment of a cable or an edge")
    g = p.add_argument_group("registration verification (verify_registration)")
    g.add_argument('--no-verify', action='store_true', help="accept any pose the depth gates pass")
    g.add_argument('--max-lean', type=float, default=30.0,
                   help="deg the axis may rise out of the fitted table plane")
    g.add_argument('--head-ratio-min', type=float, default=1.2,
                   help="dark width at the head end / at the shank must be at least this "
                        "(the M5 head is 8.3 mm on a 4.9 mm shank, ~1.7)")
    g.add_argument('--end-dark-max', type=float, default=0.35,
                   help="max dark fraction in a 6 mm cap just past either end")
    g.add_argument('--reject-memory', type=float, default=2.0,
                   help="s a rejected registration's location is skipped by the detector")
    return p


# ==============================================================================
# Selftest
# ==============================================================================

def selftest():
    """Geometry checks that need neither a camera nor CUDA."""
    from scipy.spatial.transform import Rotation as Rt
    ok = True
    K = np.array([[430.0, 0, 424.0], [0, 430.0, 240.0], [0, 0, 1.0]])
    half = np.array([0.025, 0.025, 0.025])

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")

    # ---- the hull model against the cube runner's analytic box -------------
    cube_box, cube_hull = fp.box_shape(half, 0.05), hull_shape(fp.box_corners(half))
    gx, gy = np.meshgrid(np.arange(300, 550, 7), np.arange(120, 360, 7))
    gx, gy = gx.ravel().astype(float), gy.ravel().astype(float)
    T_h = make_T(Rt.from_euler("xyz", [20, -30, 15], degrees=True).as_matrix(),
                 np.array([0.01, -0.02, 0.25]))
    d_box, d_hull = cube_box.depth(K, T_h, gx, gy), cube_hull.depth(K, T_h, gx, gy)
    fin = np.isfinite(d_box)
    check("hull depth model reproduces the analytic box",
          fin.any() and np.array_equal(fin, np.isfinite(d_hull))
          and np.allclose(d_box[fin], d_hull[fin], atol=1e-6), f"{int(fin.sum())} hits")
    sb, sh = cube_box.silhouette(K, T_h, 848, 480), cube_hull.silhouette(K, T_h, 848, 480)
    check("hull silhouette equals the box silhouette",
          sb[1:3] == sh[1:3] and np.array_equal(sb[0], sh[0]) and abs(sb[3] - sh[3]) < 1e-12)
    check("hull mean projected area is Cauchy's S/4 (1.5 s^2 for a cube)",
          abs(cube_hull.area_ref - 1.5 * 0.05 ** 2) < 1e-12)

    # A screw-like body of revolution: 8.28 mm head, 4.87 mm high, on a 4.9 mm
    # shank, 44.87 mm overall, origin at mid-length like the real mesh.
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    rings = [(0.02244, 0.00414), (0.01757, 0.00414), (0.01757, 0.00245), (-0.02244, 0.0017)]
    screw = hull_shape(np.vstack([np.column_stack([r * np.cos(th), r * np.sin(th), np.full(48, z)])
                                  for z, r in rings]))
    check("screw hull: mean projected area ~230 mm^2, rests ~2-26 mm above the table",
          abs(screw.area_ref - 231e-6) < 15e-6 and 0.002 < screw.height_range[0] < 0.0035
          and 0.024 < screw.height_range[1] < 0.027,
          f"{screw.area_ref*1e6:.0f} mm^2, {screw.height_range[0]*1e3:.1f}-"
          f"{screw.height_range[1]*1e3:.1f} mm")

    cfg = build_parser().parse_args([])
    check("screw defaults: the M5 assets, 2.5 mm relief, 2500 px, table fits down to 6 cm",
          cfg.mesh == DEFAULT_MESH and cfg.symmetry == DEFAULT_SYMS and cfg.min_relief == 0.0025
          and cfg.max_px == 2500 and cfg.plane_min_dist == 0.06)

    # ---- the dark detector on synthetic frames -----------------------------
    z_s = 0.12
    dep_s = np.full((480, 848), z_s)

    def dark_rect(img, cx, cy, w_m, h_m, ang, val=28):
        box = cv2.boxPoints(((cx, cy), (w_m * 430 / z_s, h_m * 430 / z_s), ang))
        cv2.fillPoly(img, [np.round(box).astype(np.int32)], (val, val, val))

    frame = np.full((480, 848, 3), 215, np.uint8)
    dark_rect(frame, 420, 250, 0.045, 0.0055, 25)                  # the screw, side on
    m_s, i_s = detect_dark(frame, dep_s, K, screw, cfg)
    check("dark detector finds a screw-sized dark bar",
          m_s is not None and i_s["reason"] == "ok" and 0.7 < i_s["area_ratio"] < 1.5
          and 6 < i_s["aspect"] < 10,
          f"{i_s['reason']}, {i_s['area_ratio']:.2f}x, {i_s['aspect']:.1f}:1")
    frame2 = np.full((480, 848, 3), 215, np.uint8)
    dark_rect(frame2, 420, 250, 0.012, 0.012, 0)                   # a shadow, a knob
    m2, i2 = detect_dark(frame2, dep_s, K, screw, cfg)
    check("dark detector rejects a compact dark blob",
          m2 is None and i2["reason"].startswith("not elongated"), i2["reason"])
    frame3 = np.full((480, 848, 3), 215, np.uint8)
    dark_rect(frame3, 5, 250, 0.045, 0.0055, 90)                   # cut by the frame edge
    m3, i3 = detect_dark(frame3, dep_s, K, screw, cfg)
    check("dark detector skips blobs cut by the frame edge",
          m3 is None and "border" in i3["reason"], i3["reason"])
    frame4 = frame.copy()
    dark_rect(frame4, 200, 380, 0.05, 0.05, 0)                     # a bigger dark square
    m4, i4 = detect_dark(frame4, dep_s, K, screw, cfg)
    check("dark detector picks the screw past a larger dark blob",
          m4 is not None and i4["reason"] == "ok"
          and abs(float(np.nonzero(m4)[1].mean()) - 420) < 15, i4["reason"])
    T_s = make_T(Rt.from_euler("y", 90, degrees=True).as_matrix(), np.array([0.0, 0.0, z_s]))
    q_s = assess_pose(T_s, K, dep_s, frame, screw.extents / 2, cfg, shape=screw,
                      appearance=lambda p: dark_mask(p, cfg.dark_v_max), appearance_label="dark")
    check("pose gates run on the screw hull with the dark appearance test",
          q_s["n_px"] > 0 and q_s["in_frame"] > 0.99 and q_s["support"] > 0.9
          and q_s["reason"].startswith("flat"),          # a flat synthetic scene: no relief
          f"{q_s['reason']}; support {q_s['support']:.0%}, {q_s['n_px']} px")

    frame5 = np.full((480, 848, 3), 215, np.uint8)
    dark_rect(frame5, 300, 150, 0.25, 0.0055, 20, val=100)          # a cable, lit: dark only loosely
    dark_rect(frame5, 300, 150, 0.05, 0.0055, 20, val=28)           # its darker, screw-sized middle
    dark_rect(frame5, 500, 350, 0.045, 0.0055, -30, val=28)         # the screw, smaller than that piece
    m5, i5 = detect_dark(frame5, dep_s, K, screw, cfg)
    check("dark detector passes over a fragment of a longer cable and takes the screw",
          m5 is not None and i5["reason"] == "ok"
          and abs(float(np.nonzero(m5)[1].mean()) - 500) < 15, i5["reason"])
    m6, i6 = detect_dark(frame, dep_s, K, screw, cfg, avoid=[(420, 250, 60)])
    check("dark detector skips where a registration was just rejected",
          m6 is None and i6["reason"] == "recently rejected here", i6["reason"])

    # ---- registration verification -----------------------------------------
    ax0 = np.array([0.0, 0.0, 1.0])
    up_v = np.array([0.0, -0.94, -0.34]); up_v /= np.linalg.norm(up_v)     # camera pitched down
    R_ly = Rt.from_euler("y", 90, degrees=True).as_matrix()                # axis along camera +X
    T_ly = make_T(R_ly, np.array([0.0, 0.0, 0.15]))

    def paint(shape_, T_, val=28):
        img = np.full((480, 848, 3), 215, np.uint8)
        r, x0, y0, _ = shape_.silhouette(K, T_, 848, 480)
        img[y0:y0 + r.shape[0], x0:x0 + r.shape[1]][r > 0] = val
        return img

    fine = dict(ok=True, reason="ok")
    okv, why, vi = verify_registration(T_ly, K, paint(screw, T_ly), screw, ax0, up_v, fine, cfg)
    check("verification accepts the screw lying on the table",
          okv and vi["head_w"] > 1.2 * vi["shank_w"] and max(vi["end_dark"]) < 0.05
          and vi["lean_deg"] < 1.0,
          f"{why}; head {vi['head_w']*1e3:.1f} vs shank {vi['shank_w']*1e3:.1f} mm, "
          f"ends {vi['end_dark'][0]:.0%}/{vi['end_dark'][1]:.0%}")
    T_fl = make_T(R_ly @ Rt.from_euler("x", 180, degrees=True).as_matrix(), T_ly[:3, 3])
    okf, whyf, _ = verify_registration(T_fl, K, paint(screw, T_ly), screw, ax0, up_v, fine, cfg)
    check("verification catches a head/tip flip", not okf and whyf.startswith("flipped"), whyf)
    cable = hull_shape(fp.box_corners([0.0025, 0.0025, 0.15]))
    okc, whyc, _ = verify_registration(T_ly, K, paint(cable, T_ly), screw, ax0, up_v, fine, cfg)
    check("verification rejects a uniform cable through the same pose",
          not okc and ("uniform" in whyc or "continues past" in whyc), whyc)
    T_lean = make_T(Rt.from_euler("x", -45, degrees=True).as_matrix(), T_ly[:3, 3])
    okl, whyl, _ = verify_registration(T_lean, K, paint(screw, T_ly), screw, ax0,
                                       np.array([0.0, -1.0, 0.0]), fine, cfg)
    check("verification rejects a pose leaning 45 deg out of the table",
          not okl and whyl.startswith("leaning"), whyl)
    okn, whyn, _ = verify_registration(T_ly, K, paint(screw, T_ly), screw, ax0, up_v,
                                       dict(ok=False, reason="table not visible"), cfg)
    check("verification needs a table plane", not okn and whyn.startswith("no table"), whyn)

    # ---- roll for a body of revolution -------------------------------------
    check("cube symmetry group has no single axis", symmetry_axis(fp.cube_symmetries()) is None)
    screw_syms = [Rt.from_euler("z", 30 * k, degrees=True).as_matrix() for k in range(12)]
    ax = symmetry_axis(screw_syms)
    check("12 turns about +Z give the axis +Z", ax is not None and np.allclose(ax, [0, 0, 1], atol=1e-9))
    if os.path.exists(DEFAULT_SYMS):
        ax_file = symmetry_axis(fp.load_symmetries(DEFAULT_SYMS)[0])
        check("the shipped symmetry file is rotations about +Z",
              ax_file is not None and np.allclose(ax_file, [0, 0, 1], atol=1e-9))
    up = np.array([0.1, -0.95, -0.3]); up /= np.linalg.norm(up)
    R_s = Rt.from_euler("xyz", [10, 70, 25], degrees=True).as_matrix()
    T_s = make_T(R_s, np.array([0.02, 0.0, 0.15]))
    C1, src1 = canonicalise_axis(T_s, ax, up)
    T_rolled = make_T(R_s @ Rt.from_euler("z", 137, degrees=True).as_matrix(), T_s[:3, 3])
    C2, src2 = canonicalise_axis(T_rolled, ax, up)
    check("roll is rebuilt from axis and up: a 137 deg raw roll changes nothing",
          np.allclose(C1, C2, atol=1e-9) and src1 == src2 == "table")
    check("canonical frame keeps the tracker's axis, +Y into the table, +X level",
          np.allclose(C1[:3, 2], R_s[:, 2], atol=1e-9) and C1[:3, 1] @ up < 0
          and abs(C1[:3, 0] @ up) < 1e-9 and abs(np.linalg.det(C1[:3, :3]) - 1) < 1e-9)
    R_v = Rt.align_vectors([up], [[0, 0, 1]])[0].as_matrix()           # standing on end
    Cv, srcv = canonicalise_axis(make_T(R_v, T_s[:3, 3]), ax, up)
    check("a screw standing on end takes its roll from the camera instead",
          srcv == "camera" and abs(np.linalg.det(Cv[:3, :3]) - 1) < 1e-9
          and np.allclose(Cv[:3, 2], R_v[:, 2], atol=1e-9))

    print("\nSELFTEST " + ("PASSED" if ok else "FAILED"))
    return ok


# ==============================================================================
# Main loop -- the cube runner's, minus what it assumes about a cube
# ==============================================================================

def main():
    args = build_parser().parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)

    import trimesh
    import pyrealsense2 as rs
    import zmq
    from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor
    import nvdiffrast.torch as dr

    # 1. Mesh, hull, symmetry axis
    mesh = trimesh.load(args.mesh)
    half_extents = mesh.extents / 2.0
    shape = hull_shape(mesh.vertices, args.hull_planes)
    print(f"[Model] extents {mesh.extents[0]*1000:.1f} x {mesh.extents[1]*1000:.1f} "
          f"x {mesh.extents[2]*1000:.1f} mm | {describe(shape)}")
    syms3, syms4 = fp.load_symmetries(args.symmetry)
    sym_axis = symmetry_axis(syms3)
    if sym_axis is None:
        sys.exit(f"{args.symmetry} is not a set of rotations about one axis; this runner "
                 f"needs that to define the roll (see canonicalise_axis)")
    print(f"[Model] symmetry: {len(syms3)} rotations about {np.round(sym_axis, 3)} -> roll "
          f"rebuilt each frame from the table normal")
    if args.no_symmetry:
        print("[Model] symmetry NOT declared to FoundationPose: 252 hypotheses per registration")
        syms4 = None
    dark = lambda patch: dark_mask(patch, args.dark_v_max)     # the appearance test

    # 2. RealSense
    print("[Camera] Connecting to RealSense...")
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    print(f"[Camera] Connected. Depth Scale: {depth_scale:.6f}")

    # 3. FoundationPose
    print("[FoundationPose] Loading models...")
    estimator = FoundationPose(
        model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
        symmetry_tfs=syms4,
        scorer=ScorePredictor(), refiner=PoseRefinePredictor(),
        debug=0, glctx=dr.RasterizeCudaContext())

    # 4. ZMQ
    print(f"[ZMQ] Binding publisher to tcp://0.0.0.0:{args.port}")
    context = zmq.Context()
    socket = context.socket(zmq.PUB)
    socket.bind(f"tcp://0.0.0.0:{args.port}")

    state = "SEARCH"
    T_co = None
    up_cam, up_info = np.array([0.0, -1.0, 0.0]), dict(ok=False, reason="not fitted")
    good_streak = bad_streak = n_snaps = up_stale = up_votes = 0
    up_pending = None
    dist_m = 0.0
    rec = None
    seq = 0
    snapped, roll_src = False, "table"
    q = dict(reason="", ok=False)
    det_info = dict(reason="waiting for frames", area=0, level=-1)
    rng = np.random.default_rng(0)
    rejects = []                      # (u, v, radius_px, t_wall) of rejected registrations
    last_reject = ("", 0.0)

    def _ang(a, b):
        return np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0)))

    print("\n[Tracker] Running...  'r' start recording   'n' force re-registration"
          "   'q' quit   (Ctrl+C also stops and closes the recording)")

    try:
        while True:
            t_start = time.perf_counter()

            frames = pipeline.wait_for_frames()
            t_recv = time.time()
            aligned = align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            # Capture time: the sensor's own stamp when it shares the host clock.
            t_capture = t_recv
            try:
                if color_frame.get_frame_timestamp_domain() in (
                        rs.timestamp_domain.global_time,
                        rs.timestamp_domain.system_time):
                    t_capture = color_frame.get_timestamp() / 1000.0
            except Exception:
                pass

            intr = color_frame.profile.as_video_stream_profile().get_intrinsics()
            cam_K = np.array([[intr.fx, 0.0, intr.ppx],
                              [0.0, intr.fy, intr.ppy],
                              [0.0, 0.0, 1.0]])

            bgr = np.asanyarray(color_frame.get_data())
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            depth_u16 = np.asanyarray(depth_frame.get_data())
            depth_m = depth_u16.astype(np.float32) * depth_scale
            # Drop out-of-range depth so the tracker cannot latch onto background.
            depth_fp = np.where((depth_m > args.z_min) & (depth_m < args.z_max),
                                depth_m, 0.0)

            if rec is None and args.record_from_start:
                rec = Recorder(args.record_dir, args.record_fps,
                               (bgr.shape[1], bgr.shape[0]), args.record_raw,
                               cam_K, depth_scale)
                print(f"\n[Recorder] Recording to {rec.dir}   Ctrl+C to stop.")

            mask, snapped = None, False
            if state == "SEARCH":
                now = time.time()
                rejects = [r for r in rejects if now - r[3] < args.reject_memory]
                mask, det_info = detect_dark(rgb, depth_m, cam_K, shape, args,
                                             avoid=[r[:3] for r in rejects])
                good_streak = good_streak + 1 if mask is not None else 0

                if mask is not None and good_streak >= args.confirm:
                    print(f"\n[FoundationPose] Registering "
                          f"(blob {det_info['area']} px at {det_info['z']*100:.0f} cm)...")
                    T_raw = estimator.register(K=cam_K, rgb=rgb, depth=depth_fp,
                                               ob_mask=(mask > 0), iteration=args.reg_iters)
                    # register() always returns something -- it falls back to an
                    # identity pose at a guessed translation, so gate it.
                    q = assess_pose(T_raw, cam_K, depth_m, rgb, half_extents, args,
                                    shape=shape, appearance=dark, appearance_label="dark")
                    ok_reg, why, vinfo = q["ok"], q["reason"], {}
                    if q["ok"]:
                        if not args.no_plane_up:
                            up_cam, up_info = estimate_up(depth_m, cam_K, mask, args, rng,
                                                          cube_centre=T_raw[:3, 3],
                                                          height_range=shape.height_range)
                        if not args.no_verify:
                            # The depth gates cannot tell the screw from a cable
                            # or an edge; this can. See verify_registration.
                            ok_reg, why, vinfo = verify_registration(
                                T_raw, cam_K, rgb, shape, sym_axis, up_cam, up_info, args)
                    if ok_reg:
                        up_pending, up_votes, up_stale = None, 0, 0
                        T_co, roll_src = canonicalise_axis(T_raw, sym_axis, up_cam, args.min_tilt)
                        state, bad_streak, good_streak = "TRACK", 0, 0
                        print(f"[FoundationPose] Registered. support {q['support']:.0%}, "
                              f"dark {q['green']:.0%} | up from "
                              f"{'table plane' if up_info['ok'] else 'camera (' + up_info['reason'] + ')'}"
                              f" -> {np.round(up_cam, 3)} | roll from {roll_src}"
                              + (f" | head {vinfo['head_w']*1e3:.1f} mm vs shank "
                                 f"{vinfo['shank_w']*1e3:.1f} mm, past the ends "
                                 f"{vinfo['end_dark'][0]:.0%}/{vinfo['end_dark'][1]:.0%} dark, "
                                 f"lean {vinfo['lean_deg']:.0f} deg" if vinfo else ""))
                    else:
                        good_streak = 0
                        estimator.pose_last = None
                        ys, xs = np.nonzero(mask)
                        rejects.append((float(xs.mean()), float(ys.mean()),
                                        0.75 * float(max(np.ptp(xs), np.ptp(ys), 20)), time.time()))
                        last_reject = (why, time.time())
                        print(f"[FoundationPose] Registration rejected: {why}")

            else:  # TRACK
                T_raw = estimator.track_one(rgb=rgb, depth=depth_fp, K=cam_K,
                                            iteration=args.fp_iters)
                q = assess_pose(T_raw, cam_K, depth_m, rgb, half_extents, args,
                                shape=shape, appearance=dark, appearance_label="dark")
                if q["ok"]:
                    # "Up" is an EXTERNAL measurement, the table. Unlike the cube
                    # runner it is NOT carried through the tracked rotation: the
                    # roll in T_raw is arbitrary for a body of revolution, so up
                    # would spin about the axis with it. It is held in camera
                    # coordinates between fits, and re-fitted down to
                    # --plane-min-dist (6 cm), with the same outlier voting.
                    dist_m = float(np.linalg.norm(T_raw[:3, 3]))
                    if not args.no_plane_up and args.plane_every > 0 \
                            and seq % args.plane_every == 0 \
                            and dist_m >= args.plane_min_dist:
                        up_stale += 1
                        sil = shape.silhouette(cam_K, T_raw, depth_m.shape[1], depth_m.shape[0])
                        if sil is not None and sil[0].size:
                            m = np.zeros(depth_m.shape, np.uint8)
                            m[sil[2]:sil[2] + sil[0].shape[0],
                              sil[1]:sil[1] + sil[0].shape[1]] = sil[0]
                            n_up, up_info = estimate_up(depth_m, cam_K, m, args, rng,
                                                        cube_centre=T_raw[:3, 3],
                                                        height_range=shape.height_range)
                            if up_info["ok"]:
                                if _ang(n_up, up_cam) <= args.up_max_jump:
                                    up_cam = 0.5 * up_cam + 0.5 * n_up
                                    up_cam /= max(np.linalg.norm(up_cam), 1e-9)
                                    up_pending, up_votes, up_stale = None, 0, 0
                                else:
                                    # Believe a disagreeing normal only once several
                                    # fits agree with EACH OTHER.
                                    if up_pending is not None and \
                                            _ang(n_up, up_pending) <= args.up_max_jump:
                                        up_votes += 1
                                    else:
                                        up_pending, up_votes = n_up, 1
                                    up_stale += 1
                                    if up_votes >= args.up_confirm:
                                        print(f"\n[FoundationPose] table normal "
                                              f"re-acquired after {up_votes} agreeing fits "
                                              f"({_ang(up_pending, up_cam):.0f} deg away)")
                                        up_cam = up_pending
                                        up_pending, up_votes, up_stale = None, 0, 0
                            else:
                                up_stale += 1
                    T_co, src = canonicalise_axis(T_raw, sym_axis, up_cam, args.min_tilt)
                    # Only a change of roll reference steps the frame; it is flagged
                    # like the cube's snap so the controller resets its pose filter.
                    snapped = src != roll_src
                    roll_src = src
                    if snapped:
                        n_snaps += 1
                        print(f"\n[FoundationPose] roll reference switched to {src}")
                    bad_streak = 0
                else:
                    bad_streak += 1
                    if bad_streak >= args.lost_after:
                        print(f"\n[FoundationPose] Lost after {bad_streak} bad frames "
                              f"({q['reason']}); re-registering.")
                        # Clearing pose_last is the recovery: track_one() refines
                        # from it, so a drifted pose would otherwise persist forever.
                        estimator.pose_last = None
                        state, T_co = "SEARCH", None
                        good_streak = 0

            valid = bool(state == "TRACK" and q["ok"] and T_co is not None)
            payload = {
                "valid": valid,
                "t_capture": t_capture,
                "t_send": time.time(),
                "seq": seq,
                "state": state,
                "reason": q["reason"] if state == "TRACK" else det_info["reason"],
                "snapped": bool(snapped),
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
                    colour = (0, 255, 255) if valid else (0, 140, 255)
                    draw_hull_outline(disp, cam_K, T_co, shape, colour)
                    draw_projected_axes(disp, cam_K, T_co, 0.04)
                    put(disp, f"TRACK  {fps:4.1f} fps   dist {np.linalg.norm(T_co[:3,3])*100:5.1f} cm",
                        0, (0, 255, 0) if valid else (0, 165, 255))
                    relief_mm = q["relief"] * 1000
                    put(disp, f"support {q['support']:4.0%}  occl {q['occluded']:4.0%}  "
                              f"dark {q['green']:4.0%}  inframe {q['in_frame']:4.0%}  "
                              f"relief {relief_mm:4.0f} mm" if np.isfinite(relief_mm) else
                              f"support {q['support']:4.0%}  occl {q['occluded']:4.0%}  "
                              f"dark {q['green']:4.0%}  inframe {q['in_frame']:4.0%}", 1)
                    tilt = np.degrees(np.arccos(np.clip(float(T_co[:3, 2] @ up_cam), -1, 1)))
                    up_src = ("held" if dist_m < args.plane_min_dist else
                              ("stale x%d" % up_stale if up_stale else "measured"))
                    put(disp, f"roll from {roll_src}   switches {n_snaps}   axis vs up "
                              f"{tilt:3.0f} deg   up {up_src}" + ("   SWITCH" if snapped else ""),
                        2, (0, 255, 255) if snapped else (200, 200, 200))
                    if not valid:
                        put(disp, f"INVALID: {q['reason']}  (bad {bad_streak}/{args.lost_after})",
                            3, (0, 140, 255))
                else:
                    if mask is not None:
                        disp[mask > 0] = (0.45 * disp[mask > 0] +
                                          0.55 * np.array([0, 255, 0])).astype(np.uint8)
                    put(disp, f"SEARCH  {fps:4.1f} fps", 0, (0, 165, 255))
                    put(disp, f"{det_info['reason']}   blob {det_info['area']} px"
                              + (f"  dark level {det_info['level']}" if det_info['level'] >= 0 else ""),
                        1, (0, 255, 0) if det_info["reason"] == "ok" else (0, 165, 255))
                    put(disp, f"confirm {good_streak}/{args.confirm}"
                              + (f"   size {det_info['area_ratio']:.2f}x expected"
                                 if det_info.get("area_ratio") else ""), 2)
                    if time.time() - last_reject[1] < 4.0:
                        put(disp, f"rejected: {last_reject[0]}", 3, (0, 140, 255))

                if rec is not None:
                    cv2.circle(disp, (disp.shape[1] - 232, 20), 8, (0, 0, 255), -1)
                    cv2.putText(disp, f"REC {rec.seconds:5.1f}s  {rec.frames:5d}f",
                                (disp.shape[1] - 214, 27), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(disp, f"REC {rec.seconds:5.1f}s  {rec.frames:5d}f",
                                (disp.shape[1] - 214, 27), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (0, 0, 255), 1, cv2.LINE_AA)
                    rec.add(disp, payload, bgr, depth_u16)

            if not args.no_gui:
                cv2.imshow("Screw Tracker", disp)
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
                        print(f"\n[Recorder] Already recording ({rec.frames} frames); "
                              f"Ctrl+C stops it.")
                elif key == ord('n'):
                    estimator.pose_last = None
                    state, T_co = "SEARCH", None
                    good_streak = bad_streak = 0
                    print("\n[FoundationPose] Reset by operator.")

    except KeyboardInterrupt:
        pass
    finally:
        if rec is not None:
            d, frames, secs = rec.close()
            print(f"\n[Recorder] Saved {frames} frames ({secs:.1f} s) to {d}")
            for f in sorted(os.listdir(d)):
                mb = os.path.getsize(os.path.join(d, f)) / 2 ** 20
                print(f"    {f:18s} {mb:8.1f} MB")
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
