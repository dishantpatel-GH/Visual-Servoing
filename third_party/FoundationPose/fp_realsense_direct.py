#!/usr/bin/env python3
"""
Ultra-Low Latency FoundationPose Tracker for Visual Servoing.
Directly captures from RealSense via USB, bypassing ZMQ/JPEG overhead for input.
Publishes canonicalised 6D pose via ZMQ to the control loop.

Every published pose carries an honest `valid` flag. FoundationPose's track_one()
returns no confidence of its own, so validity is measured here against the two
things we independently know about the target: it is green, and it is a 50 mm
cube whose front surface must agree with the measured depth.

    SEARCH  green blob passes the detection gates for --confirm frames
            -> register() -> the result must itself pass the pose gates
    TRACK   track_one() every frame, gated the same way
            -> --lost-after consecutive bad frames drops back to SEARCH

Dropping back to SEARCH is what makes recovery possible: a poisoned pose_last
can only be cleared by re-registering.

Keys: 'r' start recording, 'n' force re-registration, 'q' quit. Ctrl+C also
stops cleanly and closes the recording.

    python fp_realsense_direct.py                 # normal run
    python fp_realsense_direct.py --record-raw    # also keep colour + depth
    python fp_realsense_direct.py --selftest      # geometry checks, no camera/GPU

The black M5 screw has its own runner, fp_realsense_screw.py, built from the
same pieces (Shape, assess_pose, estimate_up, Recorder) with a dark-blob
detector, convex-hull pose gates and a roll fixed from the table normal. The
hooks it uses -- assess_pose(shape=, appearance=), estimate_up(height_range=)
-- default to this file's cube behaviour.
"""

import os
import sys
import argparse
import json
import queue
import threading
import time
import numpy as np
import cv2

# Locate FoundationPose modules
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "third_party", "FoundationPose"))

# trimesh / torch / pyrealsense2 / zmq are imported inside main() so that
# --selftest runs anywhere, including outside the FoundationPose container.

DEFAULT_MESH = f"{ROOT}/perception/assets/cube_50mm_green.ply"
DEFAULT_SYMS = f"{ROOT}/perception/assets/cube_symmetry_tfs.npy"

# ==============================================================================
# Math & symmetry
# ==============================================================================

def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def cube_symmetries():
    """The 24 rotations of a cube: signed 3x3 permutation matrices with det=+1."""
    from itertools import permutations, product
    syms = []
    for perm in permutations(range(3)):
        for sign in product((1.0, -1.0), repeat=3):
            M = np.zeros((3, 3))
            for i, j in enumerate(perm):
                M[i, j] = sign[i]
            if abs(np.linalg.det(M) - 1.0) < 1e-6:
                syms.append(M)
    return syms


def load_symmetries(path):
    """(24,3,3) rotations plus the (24,4,4) form FoundationPose wants."""
    if path and os.path.exists(path):
        S4 = np.load(path).astype(np.float64)
        if S4.ndim == 3 and S4.shape[1:] == (4, 4):
            return [S4[i, :3, :3] for i in range(len(S4))], S4
    S3 = cube_symmetries()
    return S3, np.array([make_T(S, np.zeros(3)) for S in S3])


CUBE_SYMS, CUBE_SYMS_4X4 = load_symmetries(DEFAULT_SYMS)


def geodesic_angle(R):
    """Rotation angle of R, in radians."""
    return float(np.arccos(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)))


def reference_frame(up_cam, right_cam=(1.0, 0.0, 0.0)):
    """
    The camera-relative labelling we want the cube to carry:
      +Z (blue)  up, along the table normal
      +X (red)   to the camera's right
      +Y (green) completes the right-handed frame, pointing away from the camera

    Verified to reproduce data/teach/pregrasp_goal_cube.json to 0.13 deg, so the
    taught goal stays valid under this convention.
    """
    z = np.asarray(up_cam, float)
    z = z / max(np.linalg.norm(z), 1e-9)
    x = np.asarray(right_cam, float)
    x = x - np.dot(x, z) * z
    n = np.linalg.norm(x)
    # Degenerate only if the table normal is along camera +X; then pick any perpendicular.
    x = x / n if n > 1e-6 else np.cross(z, [0.0, 0.0, 1.0]) / max(
        np.linalg.norm(np.cross(z, [0.0, 0.0, 1.0])), 1e-9)
    return np.column_stack([x, np.cross(z, x), z])


def canonicalise(T, R_ref, R_prev=None, hysteresis=np.deg2rad(12.0), syms=CUBE_SYMS):
    """
    Relabel the cube's axes to the symmetry branch closest to `R_ref`.

    Re-evaluated every frame, so rotating the cube re-assigns which face is the
    front -- the gripper then always approaches the nearest face instead of
    orbiting to whichever face happened to be forward at registration. The old
    behaviour locked the labelling to the previous frame, so the axes rode
    around with the cube.

    Hysteresis keeps the previous branch unless another beats it by `hysteresis`.
    Without it a cube sitting near 45 deg would flip between two branches frame
    to frame, and a 90 deg goal jump at 30 Hz is a violent arm command.

    Returns (T_canon, snapped, angle_to_reference_rad).
    """
    R = T[:3, :3]
    angles = np.array([geodesic_angle(R @ S @ R_ref.T) for S in syms])
    best = int(np.argmin(angles))

    if R_prev is None:
        return make_T(R @ syms[best], T[:3, 3]), False, float(angles[best])

    # The branch that continues the previous labelling.
    cont = int(np.argmax([np.trace(R @ S @ R_prev.T) for S in syms]))
    if angles[cont] - angles[best] > hysteresis:
        pick, snapped = best, not np.allclose(syms[best], syms[cont])
    else:
        pick, snapped = cont, False
    return make_T(R @ syms[pick], T[:3, 3]), snapped, float(angles[pick])


# ==============================================================================
# Green cube detection
# ==============================================================================

# Strict first, relaxed only if nothing is found. Reported on the HUD so a
# detection that needed the loose end of the ladder is visible, not silent.
HSV_LADDER = ((60, 60), (45, 45), (35, 35), (25, 25))


def green_mask(rgb, h_lo, h_hi, s_min, v_min, dom=18):
    """
    HSV threshold OR'd with a green-dominance test in RGB.

    HSV alone loses specular highlights and washed-out faces under bright light
    because their saturation collapses; the dominance test keeps them. Both are
    floored on value so dark sensor noise cannot get through.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, np.array([h_lo, s_min, v_min], np.uint8),
                         np.array([h_hi, 255, 255], np.uint8))
    g = rgb[..., 1].astype(np.int16)
    other = np.maximum(rgb[..., 0], rgb[..., 2]).astype(np.int16)
    m_dom = ((g - other) > dom) & (g > v_min)
    return ((m > 0) | m_dom).astype(np.uint8) * 255


def clean_mask(mask, ksize=5):
    k = np.ones((ksize, ksize), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)


def fill_holes(mask):
    """Fill interior holes (highlights) without inflating an occluded outline."""
    cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    out = np.zeros_like(mask)
    if cnts:
        cv2.drawContours(out, cnts, -1, 255, cv2.FILLED)
    return out


def detect_cube(rgb, depth_m, K, cube_size, cfg):
    """
    Find the cube's mask for registration.

    Returns (mask uint8 or None, info dict). `info['reason']` says why a frame
    was rejected, which is the difference between "it won't detect my cube" and
    a number you can act on.

    Unlike a raw whole-image threshold, this returns exactly one connected
    component. FoundationPose seeds its translation from the bounding box and
    median depth of whatever mask it is handed, so a mask containing two green
    things points it at the midpoint of the two -- at nothing.
    """
    H, W = depth_m.shape[:2]
    info = dict(reason="", area=0, level=-1, z=0.0, depth_frac=0.0,
                area_ratio=0.0, border=False)

    for level, (s_min, v_min) in enumerate(HSV_LADDER):
        raw = green_mask(rgb, cfg.hue_lo, cfg.hue_hi, s_min, v_min, cfg.green_dom)
        raw = clean_mask(raw, cfg.morph)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
        if n <= 1:
            info["reason"] = "no green pixels"
            continue

        # Largest component only.
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = int(stats[idx, cv2.CC_STAT_AREA])
        info.update(area=area, level=level)
        if area < cfg.min_area:
            info["reason"] = f"blob too small ({area} px < {cfg.min_area})"
            continue

        mask = fill_holes((labels == idx).astype(np.uint8) * 255)

        # Depth must actually exist on the blob: FoundationPose is RGB-D.
        d = depth_m[mask > 0]
        good = (d > cfg.z_min) & (d < cfg.z_max)
        info["depth_frac"] = float(good.mean()) if d.size else 0.0
        if info["depth_frac"] < cfg.min_depth_frac:
            info["reason"] = f"no depth on blob ({info['depth_frac']:.0%})"
            continue
        z = float(np.median(d[good]))
        info["z"] = z

        # Apparent size must match a cube of this size at this distance. A cube
        # projects between 1.0x (face on) and sqrt(3)x (corner on) of (f*s/z)^2.
        f = 0.5 * (K[0, 0] + K[1, 1])
        expect = (f * cube_size / z) ** 2
        info["area_ratio"] = area / expect
        if not (cfg.area_lo <= info["area_ratio"] <= cfg.area_hi):
            info["reason"] = (f"wrong size for {z*100:.0f} cm "
                              f"({info['area_ratio']:.2f}x expected)")
            continue

        # Touching the frame edge is NORMAL at pre-grasp: at 9 cm a 50 mm cube
        # subtends ~390 px and the taught goal sits 22 mm below centre, so it runs
        # off the bottom. Rejecting on that alone made the cube unregisterable
        # exactly where it matters most. Truncation is judged properly by
        # assess_pose's --min-in-frame, which is scale-aware; this stays as an
        # opt-in for long range, where a clipped blob really is suspect.
        x, y, w, h = (stats[idx, cv2.CC_STAT_LEFT], stats[idx, cv2.CC_STAT_TOP],
                      stats[idx, cv2.CC_STAT_WIDTH], stats[idx, cv2.CC_STAT_HEIGHT])
        info["border"] = bool(x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1)
        if info["border"] and cfg.reject_border:
            info["reason"] = "cube touches the image border"
            continue

        info["reason"] = "ok"
        return mask, info

    return None, info


# ==============================================================================
# Support plane -> the up direction for canonicalisation
# ==============================================================================

def fit_plane_ransac(P, thresh=0.005, iters=80, rng=None):
    """Return (normal, inlier_fraction) for the dominant plane in P (N,3)."""
    if len(P) < 30:
        return None, 0.0
    rng = rng or np.random.default_rng(0)
    best_n, best_in = None, 0
    for _ in range(iters):
        i = rng.choice(len(P), 3, replace=False)
        a, b, c = P[i]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-9:
            continue
        n = n / ln
        cnt = int((np.abs((P - a) @ n) < thresh).sum())
        if cnt > best_in:
            best_in, best_n = cnt, n
    if best_n is None:
        return None, 0.0
    return best_n, best_in / len(P)


def estimate_up(depth_m, K, mask, cfg, rng=None, cube_centre=None, cube_size=0.05,
                height_range=None):
    """
    Fit the table the cube sits on and return its outward normal in camera
    coords -- i.e. true "up", independent of how the wrist camera is tilted.

    Only points in a ring around the cube and at a similar depth are used, so
    the gripper and the far background cannot hijack the fit.
    """
    fallback = np.array([0.0, -1.0, 0.0])  # camera -Y, the old assumption
    d = depth_m[mask > 0]
    d = d[(d > cfg.z_min) & (d < cfg.z_max)]
    if d.size == 0:
        return fallback, dict(ok=False, reason="no depth on cube", inliers=0.0)
    z_cube = float(np.median(d))

    k = np.ones((cfg.plane_ring, cfg.plane_ring), np.uint8)
    ring = (cv2.dilate(mask, k) > 0) & (mask == 0)
    ring &= (depth_m > z_cube - cfg.plane_band) & (depth_m < z_cube + cfg.plane_band)
    vs, us = np.nonzero(ring)
    if len(us) < 200:
        return fallback, dict(ok=False, reason="table not visible", inliers=0.0)

    rng = rng or np.random.default_rng(0)
    if len(us) > 3000:
        sel = rng.choice(len(us), 3000, replace=False)
        us, vs = us[sel], vs[sel]
    z = depth_m[vs, us]
    P = np.stack([(us - K[0, 2]) * z / K[0, 0],
                  (vs - K[1, 2]) * z / K[1, 1], z], axis=1)

    n, frac = fit_plane_ransac(P, cfg.plane_tol, rng=rng)
    if n is None or frac < cfg.plane_min_inliers:
        return fallback, dict(ok=False, reason=f"plane fit weak ({frac:.0%})",
                              inliers=float(frac), height=float("nan"))
    # Orient the normal away from the table, towards the camera at the origin.
    if np.dot(n, P.mean(axis=0)) > 0:
        n = -n

    info = dict(ok=True, reason="ok", inliers=float(frac), height=float("nan"))
    if cube_centre is not None:
        # The cube RESTS on this plane, so its centre must sit about half a cube
        # above it. Any plane that merely faces the camera -- a gripper jaw
        # beside the cube, the background, the cube's own front face -- puts the
        # centre at roughly zero height and is rejected here. That is what stops
        # a jaw entering the ring from redefining which way is up, at any range.
        d_off = -float(np.median(P @ n))
        h = float(np.asarray(cube_centre, float) @ n + d_off)
        info["height"] = h
        if height_range is None:
            lo, hi = cfg.up_height_lo * cube_size, cfg.up_height_hi * cube_size
            want = f"{0.5*cube_size*1000:.0f}"
        else:                                   # (lo, hi) m from the object's hull
            lo, hi = height_range
            want = f"{lo*1000:.0f}-{hi*1000:.0f}"
        if not (lo <= h <= hi):
            info.update(ok=False, reason=f"not the support surface (cube centre "
                                         f"{h*1000:+.0f} mm above it, want {want})")
            return fallback, info
    return n, info


# ==============================================================================
# Pose quality -- the validity signal FoundationPose does not provide
# ==============================================================================

def box_corners(half_extents):
    hx, hy, hz = half_extents
    return np.array([[sx * hx, sy * hy, sz * hz]
                     for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


def cube_silhouette(K, T_co, half_extents, W, H):
    """Silhouette of the box with these half extents -- the cube path."""
    return shape_silhouette(K, T_co, box_corners(half_extents), W, H)


def shape_silhouette(K, T_co, points, W, H):
    """
    Rasterise the image silhouette of a convex object given its vertices.

    A cube is convex, so its silhouette is exactly the convex hull of its eight
    projected corners -- no renderer needed. The same holds for the convex hull
    of any mesh, which is what fp_realsense_screw.py passes in.

    Returns (roi_mask, x0, y0, in_frame_fraction) or None if it is behind the camera.
    """
    P = (T_co[:3, :3] @ np.asarray(points, float).T + T_co[:3, 3:4]).T
    if np.any(P[:, 2] <= 1e-3):
        return None
    uv = (K @ (P.T / P[:, 2]))[:2].T.astype(np.float32)

    hull = cv2.convexHull(uv.reshape(-1, 1, 2))
    area_total = cv2.contourArea(hull)
    if area_total < 1e-6:
        return None

    # Visible fraction from an exact convex-convex intersection. Comparing a
    # rasterised pixel count against an analytic polygon area instead would mix
    # two conventions and let in_frame exceed 1.0, biasing the truncation gate
    # towards accepting cubes that are partly outside the image.
    rect = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32).reshape(-1, 1, 2)
    inter_area = cv2.intersectConvexConvex(hull, rect)[0]
    in_frame = float(np.clip(inter_area / area_total, 0.0, 1.0))

    x, y, w, h = cv2.boundingRect(hull)
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 0), np.uint8), x0, y0, 0.0

    roi = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(roi, (hull.reshape(-1, 2) - [x0, y0]).astype(np.int32), 255)
    return roi, x0, y0, in_frame


def ray_box_depth(K, T_co, half_extents, us, vs):
    """
    Depth of the cube's front surface at each pixel, by ray-box intersection.
    Exact, vectorised, and the reference the measured depth is compared against.
    """
    Kinv = np.linalg.inv(K)
    d = (Kinv @ np.stack([us, vs, np.ones_like(us)], 0).astype(np.float64)).T
    R, t = T_co[:3, :3], T_co[:3, 3]
    o = -R.T @ t                 # ray origin in the object frame
    e = d @ R                    # ray directions in the object frame
    h = np.asarray(half_extents, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / e
        t1, t2 = (-h - o) * inv, (h - o) * inv
        t_near = np.nanmax(np.minimum(t1, t2), axis=1)
        t_far = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = (t_near <= t_far) & (t_near > 0)
    return np.where(hit, t_near, np.nan)   # d[:,2] == 1, so t_near is the depth


def ray_shape_depth(K, T_co, normals, offsets, us, vs):
    """
    Depth of a convex polytope's front surface at each pixel. The polytope is
    {x : n_i . x <= h_i} in the object frame; a ray enters it at the largest
    entry-plane parameter and leaves at the smallest exit-plane parameter.
    ray_box_depth is the six-plane special case of this.
    """
    Kinv = np.linalg.inv(K)
    d = (Kinv @ np.stack([us, vs, np.ones_like(us)], 0).astype(np.float64)).T
    R, t = T_co[:3, :3], T_co[:3, 3]
    o = -R.T @ t                                     # ray origin, object frame
    # float32 and explicit masked copies: this is planes x pixels every frame,
    # the depth is compared at millimetre tolerance, and np.max(where=) is 10x
    # slower than the copies (measured).
    e = (d @ R).astype(np.float32)                   # ray directions, object frame
    D = e @ np.asarray(normals.T, np.float32)        # (pixels, planes)
    ho = (offsets - o @ normals.T).astype(np.float32)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        S = ho / D
    entry, exit_ = D < 0, D > 0
    t_near = np.where(entry, S, np.float32(-np.inf)).max(axis=1)
    t_far = np.where(exit_, S, np.float32(np.inf)).min(axis=1)
    parallel_outside = (~entry & ~exit_ & (ho < 0)).any(axis=1)
    hit = (t_near <= t_far) & (t_near > 0) & ~parallel_outside
    return np.where(hit, t_near, np.nan).astype(np.float64)   # d[:,2] == 1: t_near is the depth


class Shape:
    """
    The convex outer model the pose gates measure against.

    kind 'box'   the exact box of the mesh extents -- the cube. Silhouette from
                 its 8 corners, depth from the analytic ray-box test: the
                 behaviour this file always had.
    kind 'hull'  the convex hull of any mesh (fp_realsense_screw.py builds it).
                 Silhouette from the hull vertices; depth from a support
                 polytope of plane normals/offsets.
    area_ref     m^2 a SEARCH size gate scales by (f/z)^2.
    height_range m the mesh origin sits above the surface it rests on, for
                 estimate_up; None means the cube's --up-height-lo/hi x size rule.
    """
    def __init__(self, kind, points, normals, offsets, area_ref, height_range, extents,
                 half_extents=None):
        self.kind, self.points = kind, np.asarray(points, float)
        self.normals, self.offsets = np.asarray(normals, float), np.asarray(offsets, float)
        self.area_ref, self.height_range = float(area_ref), height_range
        self.extents, self.half_extents = np.asarray(extents, float), half_extents

    def silhouette(self, K, T_co, W, H):
        return shape_silhouette(K, T_co, self.points, W, H)

    def depth(self, K, T_co, us, vs):
        if self.kind == "box":
            return ray_box_depth(K, T_co, self.half_extents, us, vs)
        return ray_shape_depth(K, T_co, self.normals, self.offsets, us, vs)


def box_shape(half_extents, cube_size=None):
    h = np.asarray(half_extents, float)
    size = float(np.mean(2 * h)) if cube_size is None else float(cube_size)
    return Shape("box", box_corners(h), np.vstack([np.eye(3), -np.eye(3)]),
                 np.concatenate([h, h]), size ** 2, None, 2 * h, half_extents=h)


def assess_pose(T_co, K, depth_m, rgb, half_extents, cfg, shape=None,
                appearance=None, appearance_label="green", object_label="cube"):
    """
    Score a pose against the depth image and the green mask.

    support    fraction of surface pixels whose measured depth matches
    contradict fraction where we see straight through where the cube should be
    occluded   fraction where something sits in front (the gripper) -- not
               evidence against the pose, so it is excluded from the ratio,
               which is what keeps this usable during a grasp

    `shape` (a Shape) replaces the box built from half_extents, and
    `appearance` (rgb patch -> uint8 mask) replaces the green test; both
    default to the cube. The colour fraction is reported under "green"
    whichever test produced it, so the payload schema does not change.
    """
    H, W = depth_m.shape[:2]
    q = dict(ok=False, reason="", in_frame=0.0, evidence=0.0, support=0.0,
             contradict=0.0, occluded=0.0, green=0.0, depth_frac=0.0,
             relief=0.0, z=float(T_co[2, 3]), n_px=0)

    if not (cfg.z_min <= q["z"] <= cfg.z_max):
        q["reason"] = f"z={q['z']*100:.0f} cm out of range"
        return q

    if shape is None:                                 # the cube path
        shape = box_shape(half_extents)
    sil = shape.silhouette(K, T_co, W, H)
    if sil is None:
        q["reason"] = f"{object_label} behind the camera"
        return q
    roi, x0, y0, in_frame = sil
    q["in_frame"] = in_frame
    if in_frame < cfg.min_in_frame:
        q["reason"] = f"only {in_frame:.0%} of the {object_label} is in frame"
        return q

    ys, xs = np.nonzero(roi)
    if len(xs) < cfg.min_px:
        q["reason"] = f"{object_label} covers only {len(xs)} px"
        return q
    if len(xs) > cfg.max_px:                       # keep the cost bounded
        sel = np.linspace(0, len(xs) - 1, cfg.max_px).astype(int)
        ys, xs = ys[sel], xs[sel]
    us, vs = xs + x0, ys + y0
    q["n_px"] = len(us)

    pred = shape.depth(K, T_co, us, vs)
    meas = depth_m[vs, us]
    ok = np.isfinite(pred) & (meas > cfg.z_min) & (meas < cfg.z_max)
    q["depth_frac"] = float(ok.mean())
    if ok.sum() < cfg.min_px:
        q["reason"] = f"depth valid on only {q['depth_frac']:.0%} of the {object_label}"
        return q

    dz = meas[ok] - pred[ok]
    is_sup = np.abs(dz) <= cfg.depth_tol
    is_occ = dz < -cfg.depth_tol
    sup, con, occ = int(is_sup.sum()), int(np.sum(dz > cfg.depth_tol)), int(is_occ.sum())
    n = sup + con + occ
    q["support"] = sup / max(sup + con, 1)
    q["contradict"] = con / max(sup + con, 1)
    q["occluded"] = occ / max(n, 1)
    q["evidence"] = (sup + con) / max(n, 1)

    # Green over the VISIBLE part of the cube only. Pixels with something in
    # front of them (the gripper) are not expected to be green, so counting
    # them would make this collapse exactly when the hand closes in.
    visible = np.zeros(len(us), bool)
    visible[ok] = ~is_occ
    patch = rgb[y0:y0 + roi.shape[0], x0:x0 + roi.shape[1]]
    if patch.size and visible.any():
        gm = (appearance(patch) if appearance is not None else
              green_mask(patch, cfg.hue_lo, cfg.hue_hi, HSV_LADDER[-1][0],
                         HSV_LADDER[-1][1], cfg.green_dom))
        q["green"] = float((gm[ys[visible], xs[visible]] > 0).mean())

    # Relief: a real cube stands proud of whatever surrounds it. A pose lying in
    # a flat surface -- the green table top -- has none, whatever its colour and
    # however well its front face happens to fit the plane. Compared against a
    # high percentile of the surrounding ring so near clutter (the jaws) in part
    # of the ring cannot mask a genuine step.
    pad = cfg.relief_ring
    ry0, ry1 = max(y0 - pad, 0), min(y0 + roi.shape[0] + pad, H)
    rx0, rx1 = max(x0 - pad, 0), min(x0 + roi.shape[1] + pad, W)
    big = np.zeros((ry1 - ry0, rx1 - rx0), np.uint8)
    big[y0 - ry0:y0 - ry0 + roi.shape[0], x0 - rx0:x0 - rx0 + roi.shape[1]] = roi
    ring = (cv2.dilate(big, np.ones((2 * pad + 1,) * 2, np.uint8)) > 0) & (big == 0)
    d_ring = depth_m[ry0:ry1, rx0:rx1][ring]
    d_ring = d_ring[(d_ring > cfg.z_min) & (d_ring < cfg.z_max)]
    d_in = np.median(meas[ok][is_sup]) if sup >= 10 else np.median(meas[ok])
    if d_ring.size >= 30:
        q["relief"] = float(np.percentile(d_ring, cfg.relief_pct) - d_in)
    else:
        q["relief"] = float("inf")        # nothing around it to compare against

    if q["evidence"] < cfg.min_evidence:
        q["reason"] = f"no usable depth ({q['evidence']:.0%} of surface)"
    elif q["occluded"] > cfg.max_occluded:
        q["reason"] = f"{q['occluded']:.0%} of the {object_label} is behind the scene"
    elif q["support"] < cfg.min_support:
        q["reason"] = f"depth disagrees (support {q['support']:.0%})"
    elif q["relief"] < cfg.min_relief:
        q["reason"] = f"flat: stands only {q['relief']*1000:.0f} mm proud"
    elif q["green"] < cfg.min_green:
        q["reason"] = f"not {appearance_label} ({q['green']:.0%} of visible)"
    else:
        q["reason"], q["ok"] = "ok", True
    return q


# ==============================================================================
# Visualization
# ==============================================================================

def draw_projected_axes(img, K, T_co, scale=0.04, thickness=2):
    """Draw XYZ coordinate axes (+X red, +Y green, +Z blue)."""
    origin, R = T_co[:3, 3], T_co[:3, :3]
    pts_3d = np.vstack([origin, origin + R[:, 0] * scale,
                        origin + R[:, 1] * scale, origin + R[:, 2] * scale])
    if np.any(pts_3d[:, 2] <= 1e-3):
        return
    pts_2d = (K @ (pts_3d.T / pts_3d[:, 2]))[:2].T.astype(int)
    o, x, y, z = pts_2d
    cv2.line(img, tuple(o), tuple(x), (0, 0, 255), thickness, cv2.LINE_AA)
    cv2.line(img, tuple(o), tuple(y), (0, 255, 0), thickness, cv2.LINE_AA)
    cv2.line(img, tuple(o), tuple(z), (255, 0, 0), thickness, cv2.LINE_AA)


def draw_3d_bounding_box(img, K, T_co, half_extents, color=(0, 255, 255)):
    """Draws wireframe box matching the exact extents of the CAD model."""
    hx, hy, hz = half_extents
    corners = np.array([
        [-hx, -hy, -hz], [+hx, -hy, -hz], [+hx, +hy, -hz], [-hx, +hy, -hz],
        [-hx, -hy, +hz], [+hx, -hy, +hz], [+hx, +hy, +hz], [-hx, +hy, +hz]])
    pts_cam = (T_co[:3, :3] @ corners.T + T_co[:3, 3:4]).T
    if np.any(pts_cam[:, 2] <= 0.01):
        return
    pts_2d = (K @ (pts_cam.T / pts_cam[:, 2]))[:2].T.astype(int)
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                 (0, 4), (1, 5), (2, 6), (3, 7)]:
        cv2.line(img, tuple(pts_2d[i]), tuple(pts_2d[j]), color, 2, cv2.LINE_AA)


def put(img, text, row, color=(255, 255, 255), scale=0.55):
    cv2.putText(img, text, (14, 26 + 22 * row), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (14, 26 + 22 * row), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 1, cv2.LINE_AA)


# ==============================================================================
# Recording
# ==============================================================================

class Recorder:
    """
    Captures a run to disk: the annotated display as MP4, plus one telemetry
    line per frame so the video can be read against the numbers that produced it.

    --record-raw additionally stores the colour and 16-bit depth streams so the
    tracker can be re-run offline on the same frames. That is the expensive
    option: 848x480 depth is 814 kB/frame, ~24 MB/s, ~1.4 GB/minute.
    """

    def __init__(self, root, fps, size, raw=False, K=None, depth_scale=None):
        # Second-resolution timestamps collide when two runs start in the same
        # second, which silently mixes two recordings into one directory.
        base = os.path.join(root, time.strftime("vs_%Y%m%d_%H%M%S"))
        self.dir, k = base, 1
        while os.path.exists(self.dir):
            self.dir, k = f"{base}_{k}", k + 1
        os.makedirs(self.dir)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.display = cv2.VideoWriter(os.path.join(self.dir, "display.mp4"),
                                       fourcc, fps, size)
        if not self.display.isOpened():
            raise RuntimeError(f"could not open a video writer in {self.dir}")
        self.telemetry = open(os.path.join(self.dir, "telemetry.jsonl"), "w")
        self.colour = self.depth = None
        if raw:
            self.colour = cv2.VideoWriter(os.path.join(self.dir, "colour.mp4"),
                                          fourcc, fps, size)
            self.depth = open(os.path.join(self.dir, "depth_u16.raw"), "wb")
        # Every write goes out on its own thread. Inline, the mp4 writer spikes
        # to ~19 ms and a raw depth frame to ~23 ms whenever the filesystem
        # flushes; on top of FoundationPose's ~21 ms that drops frames. The
        # queue blocks rather than dropping, so the files never get gaps.
        self.max_queue = 0
        self._q = queue.Queue(maxsize=120)
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()
        self.frames, self.t0 = 0, time.time()
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(dict(created=time.strftime("%Y-%m-%d %H:%M:%S"),
                           fps=fps, width=size[0], height=size[1],
                           K=None if K is None else np.asarray(K).tolist(),
                           depth_scale=depth_scale, raw=bool(raw),
                           depth_dtype="uint16", depth_layout="frame-major, H*W per frame"),
                      f, indent=2)

    def _drain(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            disp, line, bgr, depth_bytes = item
            self.display.write(disp)
            self.telemetry.write(line)
            if bgr is not None:
                self.colour.write(bgr)
            if depth_bytes is not None:
                self.depth.write(depth_bytes)

    def add(self, disp, payload, bgr=None, depth_u16=None):
        # `disp` is freshly allocated each frame by the caller and is not touched
        # again after this, so it needs no copy. `bgr` and `depth_u16` alias
        # buffers librealsense recycles, so they do.
        self._q.put((disp, json.dumps(payload) + "\n",
                     None if self.colour is None or bgr is None else bgr.copy(),
                     None if self.depth is None or depth_u16 is None
                     else np.ascontiguousarray(depth_u16).tobytes()))
        self.max_queue = max(self.max_queue, self._q.qsize())
        self.frames += 1

    @property
    def seconds(self):
        return time.time() - self.t0

    def close(self):
        self._q.put(None)
        self._thread.join(timeout=60.0)
        self.display.release()
        if self.colour is not None:
            self.colour.release()
        if self.depth is not None:
            self.depth.close()
        self.telemetry.close()
        return self.dir, self.frames, self.seconds


# ==============================================================================
# Main pipeline
# ==============================================================================

def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mesh', default=DEFAULT_MESH)
    p.add_argument('--symmetry', default=DEFAULT_SYMS,
                   help="24 cube symmetries; cuts registration from 252 hypotheses to ~11")
    p.add_argument('--no-symmetry', action='store_true', help="disable (for comparison)")
    p.add_argument('--fp_iters', type=int, default=2, help="tracking refinement iterations")
    p.add_argument('--reg-iters', type=int, default=5, help="registration refinement iterations")
    p.add_argument('--port', type=int, default=5555)
    p.add_argument('--no-gui', action='store_true')

    g = p.add_argument_group("recording")
    g.add_argument('--record-dir', default=os.path.join(ROOT, "data", "recordings"),
                   help="recordings land in <dir>/vs_<timestamp>/")
    g.add_argument('--record-fps', type=float, default=30.0,
                   help="frame rate written into the video header")
    g.add_argument('--record-raw', action='store_true',
                   help="also store colour + 16-bit depth for offline replay "
                        "(~24 MB/s, ~1.4 GB per minute)")
    g.add_argument('--record-from-start', action='store_true',
                   help="begin recording immediately instead of waiting for 'r' "
                        "(needed with --no-gui, where there are no keypresses)")
    p.add_argument('--selftest', action='store_true',
                   help="run geometry checks without a camera or GPU")

    g = p.add_argument_group("state machine")
    g.add_argument('--confirm', type=int, default=3,
                   help="consecutive good detections before registering")
    g.add_argument('--lost-after', type=int, default=10,
                   help="consecutive bad poses before dropping back to SEARCH")

    g = p.add_argument_group("detection")
    g.add_argument('--hue-lo', type=int, default=30)
    g.add_argument('--hue-hi', type=int, default=100)
    g.add_argument('--green-dom', type=int, default=18,
                   help="G must exceed max(R,B) by this to count as green")
    g.add_argument('--morph', type=int, default=5)
    g.add_argument('--min-area', type=int, default=600, help="px")
    g.add_argument('--area-lo', type=float, default=0.35, help="x expected cube area")
    g.add_argument('--area-hi', type=float, default=2.5)
    g.add_argument('--min-depth-frac', type=float, default=0.30)
    g.add_argument('--reject-border', action='store_true',
                   help="refuse to register when the cube is cut off by the frame edge. "
                        "Off by default: at pre-grasp range the cube legitimately "
                        "overflows the frame, and --min-in-frame is the real gate.")

    g = p.add_argument_group("pose gates")
    g.add_argument('--z-min', type=float, default=0.05, help="m")
    g.add_argument('--z-max', type=float, default=1.20, help="m")
    g.add_argument('--depth-tol', type=float, default=0.012,
                   help="m; |measured - predicted| within this counts as support")
    g.add_argument('--min-in-frame', type=float, default=0.60)
    g.add_argument('--min-support', type=float, default=0.60)
    g.add_argument('--min-evidence', type=float, default=0.15,
                   help="fraction of the cube carrying usable depth evidence")
    g.add_argument('--max-occluded', type=float, default=0.50,
                   help="reject a pose mostly BEHIND the visible scene, i.e. buried "
                        "in the table -- this is what a green table top looks like")
    g.add_argument('--min-green', type=float, default=0.50,
                   help="green fraction of the cube's VISIBLE (non-occluded) pixels")
    g.add_argument('--min-relief', type=float, default=0.010,
                   help="m the cube must stand proud of its surroundings; 0 disables")
    g.add_argument('--relief-ring', type=int, default=10, help="px ring around the cube")
    g.add_argument('--relief-pct', type=float, default=60.0,
                   help="percentile of ring depth, robust to the jaws entering the ring")
    g.add_argument('--min-px', type=int, default=80)
    g.add_argument('--max-px', type=int, default=8000)

    g = p.add_argument_group("axis canonicalisation")
    g.add_argument('--snap-hysteresis', type=float, default=12.0,
                   help="deg another symmetry branch must win by before the axes re-snap")

    g = p.add_argument_group("support plane (up direction)")
    g.add_argument('--no-plane-up', action='store_true',
                   help="use camera -Y as up, the old behaviour")
    g.add_argument('--plane-every', type=int, default=3,
                   help="re-fit the table every N tracked frames (measured 5.5 ms per fit, "
                        "0.6 deg accurate at 9 cm); between fits the last measured normal "
                        "is held -- never the cube's own +Z, see main()")
    g.add_argument('--up-max-jump', type=float, default=40.0,
                   help="deg; a table normal further than this from the current one is "
                        "treated as an outlier and ignored")
    g.add_argument('--plane-min-dist', type=float, default=0.15,
                   help="m; below this the table is no longer re-fitted -- the ring "
                        "around the cube is jaw and background by then. Up is carried "
                        "forward through the tracked rotation instead.")
    g.add_argument('--up-height-lo', type=float, default=0.25,
                   help="x cube size; the cube centre must sit this far above a plane "
                        "for it to count as the surface the cube rests on (0.5 = exact)")
    g.add_argument('--up-height-hi', type=float, default=0.85)
    g.add_argument('--up-confirm', type=int, default=3,
                   help="consecutive table fits that agree with each other but not with "
                        "the held normal before the new one is believed -- this is what "
                        "lets a wrong +Z recover")
    g.add_argument('--plane-ring', type=int, default=45, help="dilation px around the cube")
    g.add_argument('--plane-band', type=float, default=0.10, help="m around the cube depth")
    g.add_argument('--plane-tol', type=float, default=0.005, help="m RANSAC inlier band")
    g.add_argument('--plane-min-inliers', type=float, default=0.50)
    return p


def selftest():
    """Geometry checks that need neither a camera nor CUDA."""
    from scipy.spatial.transform import Rotation as Rt
    ok = True
    K = np.array([[430.0, 0, 424.0], [0, 430.0, 240.0], [0, 0, 1.0]])
    half = np.array([0.025, 0.025, 0.025])
    cfg = build_parser().parse_args([])

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")

    S3, S4 = load_symmetries(DEFAULT_SYMS)
    check("symmetry group order 24", len(S3) == 24, f"got {len(S3)}")
    check("all det +1", all(abs(np.linalg.det(S) - 1) < 1e-9 for S in S3))
    check("4x4 form is pure rotation", np.allclose(S4[:, :3, 3], 0) and S4.shape == (24, 4, 4))

    rng = np.random.default_rng(0)
    T = make_T(Rt.random(random_state=3).as_matrix(), np.array([0.01, 0.02, 0.25]))

    up = np.array([0.0, -0.848, -0.530])
    R_ref = reference_frame(up)
    check("reference frame is a rotation",
          abs(np.linalg.det(R_ref) - 1) < 1e-9 and
          np.allclose(R_ref.T @ R_ref, np.eye(3), atol=1e-9))
    check("reference +Z is up and +Y points away from the camera",
          np.allclose(R_ref[:, 2], up / np.linalg.norm(up), atol=1e-9) and R_ref[2, 1] > 0)

    C = canonicalise(T, R_ref)[0]
    check("canonicalise idempotent", np.allclose(canonicalise(C, R_ref)[0], C, atol=1e-9))
    ang = np.degrees(np.arccos(np.clip(np.dot(C[:3, :3][:, 2], up), -1, 1)))
    check("canonicalise puts +Z within 55 deg of up", ang < 55, f"{ang:.1f} deg")
    flip = make_T(T[:3, :3] @ S3[7], T[:3, 3])
    check("canonicalise undoes an arbitrary symmetry flip",
          np.allclose(canonicalise(flip, R_ref)[0], C, atol=1e-9))

    # The reported issue: rotating the cube must re-assign which face is front.
    base = make_T(R_ref, np.array([0.0, 0.0, 0.20]))          # cube at the reference
    prev, hyst = base[:3, :3], np.deg2rad(12.0)
    yaws, snaps = [], 0
    for deg in range(0, 181, 5):                               # rotate about world up
        Rw = Rt.from_rotvec(np.deg2rad(deg) * (up / np.linalg.norm(up))).as_matrix()
        Tc, snapped, a = canonicalise(make_T(Rw @ R_ref, base[:3, 3]), R_ref, prev, hyst)
        prev = Tc[:3, :3]
        yaws.append(np.degrees(a))
        snaps += snapped
    check("rotating the cube keeps the front face within 45+hyst deg",
          max(yaws) <= 45 + 12 + 1e-6, f"worst {max(yaws):.1f} deg, {snaps} snaps")
    check("re-snaps rather than riding around with the cube", snaps >= 1, f"{snaps} snaps")

    # A WRONG +Z must be recoverable. Deriving the reference from the cube's own
    # +Z makes it agree with whatever state it is already in, so it never can be:
    # that measured 0/73 recovery over a full camera orbit. Hence the reference is
    # built from the externally measured table normal instead.
    upn = up / np.linalg.norm(up)
    def tilt_from_up(T):
        return np.degrees(np.arccos(np.clip(float(T[:3, 2] @ upn), -1.0, 1.0)))
    T_true = make_T(R_ref, np.array([0.0, 0.0, 0.20]))
    wrong = canonicalise(T_true, reference_frame(-upn))[0]          # +Z inverted
    check("an inverted +Z is genuinely wrong to begin with", tilt_from_up(wrong) > 90,
          f"{tilt_from_up(wrong):.0f} deg from up")
    self_ref = canonicalise(T_true, reference_frame(wrong[:3, 2]), wrong[:3, :3], hyst)[0]
    check("a reference taken from the cube CANNOT fix it (the old bug)",
          tilt_from_up(self_ref) > 90, f"{tilt_from_up(self_ref):.0f} deg from up")
    fixed = canonicalise(T_true, R_ref, wrong[:3, :3], hyst)[0]
    check("a reference taken from the TABLE does fix it",
          tilt_from_up(fixed) < 1.0, f"{tilt_from_up(fixed):.3f} deg from up")

    # ...and the up-vector update must actually let that happen in a running
    # loop, while a single garbage plane fit must not flip a correct frame.
    def up_track(start_wrong, bad_every=0):
        w = np.array([0.0, 0.0, 1.0])
        def cam(az):
            a, e = np.deg2rad(az), np.deg2rad(25.0)
            eye = 0.25 * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
            f = -eye / np.linalg.norm(eye)
            r = np.cross(f, w); r /= np.linalg.norm(r)
            return np.column_stack([r, np.cross(f, r), f]), eye
        def ang(a, b):
            return np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0)))
        R0, _ = cam(0.0)
        u = (-1.0 if start_wrong else 1.0) * (R0.T @ w)
        prev = canonicalise(make_T(R0.T, R0.T @ -cam(0.0)[1]), reference_frame(u))[0]
        pend, votes, first, flips = None, 0, None, 0
        for i, az in enumerate(range(0, 361, 2)):
            Rc, eye = cam(float(az))
            true_up = Rc.T @ w
            if i % cfg.plane_every == 0:
                n_up = Rc.T @ np.array([1.0, 0.0, 0.0]) if (
                    bad_every and i % bad_every == 0) else true_up
                if ang(n_up, u) <= cfg.up_max_jump:
                    u = 0.5 * u + 0.5 * n_up; u /= np.linalg.norm(u); pend, votes = None, 0
                else:
                    if pend is not None and ang(n_up, pend) <= cfg.up_max_jump:
                        votes += 1
                    else:
                        pend, votes = n_up, 1
                    if votes >= cfg.up_confirm:
                        u, pend, votes = pend, None, 0
            T = make_T(Rc.T, Rc.T @ -eye)
            Tc = canonicalise(T, reference_frame(u), prev[:3, :3], hyst)[0]
            prev = Tc
            t = ang(Rc @ Tc[:3, 2], w)
            if t < 5 and first is None:
                first = i
            if first is not None and t > 45:
                flips += 1
        return first, flips

    f_clean, _ = up_track(True)
    f_noisy, _ = up_track(True, bad_every=cfg.plane_every * 7)
    _, flips_ok = up_track(False, bad_every=cfg.plane_every * 7)
    check("a wrong +Z recovers in a running loop",
          f_clean is not None and f_clean <= 15, f"frame {f_clean}")
    check("it still recovers with 1-in-7 garbage plane fits",
          f_noisy is not None and f_noisy <= 25, f"frame {f_noisy}")
    check("garbage plane fits never flip a correct +Z", flips_ok == 0, f"{flips_ok} flips")

    # ... and must not chatter when the cube sits near the 45 deg boundary.
    prev, chatter = base[:3, :3], 0
    for i in range(200):
        deg = 45.0 + 1.5 * np.sin(i * 0.7)                      # dither across the boundary
        Rw = Rt.from_rotvec(np.deg2rad(deg) * (up / np.linalg.norm(up))).as_matrix()
        Tc, snapped, _ = canonicalise(make_T(Rw @ R_ref, base[:3, 3]), R_ref, prev, hyst)
        prev = Tc[:3, :3]
        chatter += snapped
    check("hysteresis stops chatter at the 45 deg boundary", chatter <= 1, f"{chatter} snaps")

    # ray-box depth against an analytic case: cube face-on at 0.30 m
    T0 = make_T(np.eye(3), np.array([0.0, 0.0, 0.30]))
    d = ray_box_depth(K, T0, half, np.array([424.0]), np.array([240.0]))
    check("ray-box centre depth = 0.275 m", abs(d[0] - 0.275) < 1e-9, f"{d[0]:.6f}")
    miss = ray_box_depth(K, T0, half, np.array([10.0]), np.array([10.0]))
    check("ray-box misses off-cube rays", np.isnan(miss[0]))

    roi, x0, y0, in_frame = cube_silhouette(K, T0, half, 848, 480)
    # A face-on cube's silhouette is set by its FRONT face, at z - h, not by z.
    side = 2 * 0.025 * K[0, 0] / (0.30 - 0.025)
    check("silhouette fully in frame", abs(in_frame - 1.0) < 1e-6, f"{in_frame:.6f}")
    check("silhouette area = front-face projection",
          abs(np.count_nonzero(roi) / side ** 2 - 1.0) < 0.06,
          f"{np.count_nonzero(roi)} px vs {side**2:.0f}")

    def brute_in_frame(T, W=848, H=480):
        """Independent check: rasterise the whole hull, count what lands inside."""
        c = np.array([[sx * 0.025, sy * 0.025, sz * 0.025]
                      for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        P = (T[:3, :3] @ c.T + T[:3, 3:4]).T
        uv = (K @ (P.T / P[:, 2]))[:2].T.astype(np.float32)
        hull = cv2.convexHull(uv.reshape(-1, 1, 2)).reshape(-1, 2)
        lo = np.floor(hull.min(0)).astype(int) - 2
        hi = np.ceil(hull.max(0)).astype(int) + 2
        canvas = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), np.uint8)
        cv2.fillConvexPoly(canvas, (hull - lo).astype(np.int32), 255)
        ys, xs = np.nonzero(canvas)
        us, vs = xs + lo[0], ys + lo[1]
        inside = np.count_nonzero((us >= 0) & (us < W) & (vs >= 0) & (vs < H))
        return inside / max(len(xs), 1)

    for name, T in (("centred", T0),
                    ("off the left edge",
                     make_T(np.eye(3), np.array([-K[0, 2] * 0.30 / K[0, 0], 0.0, 0.30]))),
                    ("off the top corner",
                     make_T(Rt.random(random_state=7).as_matrix(),
                            np.array([-0.26, -0.15, 0.30])))):
        a = cube_silhouette(K, T, half, 848, 480)[3]
        b = brute_in_frame(T)
        check(f"in_frame matches rasterisation, {name}", abs(a - b) < 0.02,
              f"analytic {a:.3f} vs raster {b:.3f}")

    check("silhouette rejects a cube behind the camera",
          cube_silhouette(K, make_T(np.eye(3), np.array([0, 0, -0.3])), half, 848, 480) is None)

    # a synthetic scene: correct pose accepted, shifted pose rejected
    H, W = 480, 848
    depth = np.zeros((H, W), np.float32)
    rgb = np.zeros((H, W, 3), np.uint8)
    ys, xs = np.nonzero(np.ones((H, W), np.uint8))
    pred = ray_box_depth(K, T0, half, xs.astype(float), ys.astype(float))
    on = np.isfinite(pred)
    depth[ys[on], xs[on]] = pred[on]
    depth[ys[~on], xs[~on]] = 0.60                      # table behind the cube
    rgb[ys[on], xs[on]] = (40, 200, 60)                 # green cube
    rgb[ys[~on], xs[~on]] = (120, 110, 105)             # grey table

    q = assess_pose(T0, K, depth, rgb, half, cfg)
    check("true pose accepted", q["ok"], f"support {q['support']:.2f} green {q['green']:.2f}")
    T_bad = make_T(np.eye(3), np.array([0.05, 0.0, 0.30]))
    qb = assess_pose(T_bad, K, depth, rgb, half, cfg)
    check("pose shifted 50 mm rejected", not qb["ok"], qb["reason"])
    T_far = make_T(np.eye(3), np.array([0.0, 0.0, 0.45]))
    qf = assess_pose(T_far, K, depth, rgb, half, cfg)
    check("pose 150 mm too far rejected", not qf["ok"], qf["reason"])

    # occlusion must not be mistaken for a wrong pose
    depth_occ = depth.copy()
    sel = on & (xs < 424)
    depth_occ[ys[sel], xs[sel]] = 0.20                  # gripper in front of half the cube
    qo = assess_pose(T0, K, depth_occ, rgb, half, cfg)
    check("half-occluded true pose still accepted", qo["ok"],
          f"occluded {qo['occluded']:.0%} support {qo['support']:.0%}")

    # The reported false positive: tracking a GREEN table with no cube present.
    # Colour cannot help, so both failure geometries are pinned separately.
    green_all = np.full((H, W, 3), 0, np.uint8); green_all[:] = (40, 200, 60)

    # (a) buried: the box is mostly behind the table surface, and the sliver that
    #     grazes the plane fits it well -- high support, high occlusion. This is
    #     the geometry in the photograph (support 99%, occl 73%).
    T_bur = make_T(Rt.from_euler("x", 55, degrees=True).as_matrix(),
                   np.array([-0.10, 0.0, 0.52]))
    d_plane = np.full((H, W), 0.48, np.float32)
    qb = assess_pose(T_bur, K, d_plane, green_all, half, cfg)
    check("buried-in-the-table pose rejected on occlusion",
          (not qb["ok"]) and qb["occluded"] > cfg.max_occluded,
          f"occl {qb['occluded']:.0%} support {qb['support']:.0%} "
          f"green {qb['green']:.0%} -> {qb['reason']}")

    # (b) coplanar: the box's front face lies exactly IN the plane. Perfectly
    #     consistent depth (support 100%, occl 0%) and perfectly green, so only
    #     relief can reject it -- nothing stands proud of anything.
    T_cop = make_T(np.eye(3), np.array([0.0, 0.0, 0.505]))
    qc = assess_pose(T_cop, K, d_plane, green_all, half, cfg)
    check("coplanar pose rejected on relief",
          (not qc["ok"]) and abs(qc["relief"]) < cfg.min_relief,
          f"support {qc['support']:.0%} occl {qc['occluded']:.0%} "
          f"green {qc['green']:.0%} relief {qc['relief']*1000:.1f} mm -> {qc['reason']}")

    # ...while a real cube standing on that same green table is still accepted.
    T_on = make_T(np.eye(3), np.array([0.0, 0.0, 0.30]))
    on_d = np.full((H, W), 0.42, np.float32)            # green table behind the cube
    pr = ray_box_depth(K, T_on, half, xs.astype(float), ys.astype(float))
    hit = np.isfinite(pr)
    on_d[ys[hit], xs[hit]] = pr[hit]
    qon = assess_pose(T_on, K, on_d, green_all, half, cfg)
    check("real cube on a green table still accepted", qon["ok"],
          f"relief {qon['relief']*1000:.0f} mm, green {qon['green']:.0%}")

    # A plane in the ring is the table only if the cube RESTS on it. A gripper jaw
    # beside the cube, or any camera-facing surface, leaves the cube centre at ~0
    # height above it. Without this check such a plane redefines which way is up,
    # and the axes flip -- at close range, or whenever a jaw covers part of the cube.
    uu2, vv2 = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    e1 = np.cross(upn, [1.0, 0.0, 0.0]); e1 /= np.linalg.norm(e1)
    R_co = np.column_stack([e1, np.cross(upn, e1), upn])

    def ring_plane(pn, through_front_face):
        ccen = np.array([0.0, 0.0, 0.20])
        pn = np.asarray(pn, float); pn = pn / np.linalg.norm(pn)
        p0 = ccen - 0.025 * (np.array([0.0, 0.0, 1.0]) if through_front_face else pn)
        ray = np.stack([(uu2 - K[0, 2]) / K[0, 0],
                        (vv2 - K[1, 2]) / K[1, 1], np.ones_like(uu2)], -1)
        t = -(-float(pn @ p0)) / (ray @ pn)
        dep = np.where((t > 0) & (t < 1.2), t, 0.0).astype(np.float32)
        pr = ray_box_depth(K, make_T(R_co, ccen), half,
                           uu2.ravel(), vv2.ravel()).reshape(H, W)
        hit = np.isfinite(pr) & ((dep <= 0) | (pr < dep))
        dep[hit] = pr[hit]
        return dep, hit.astype(np.uint8) * 255, ccen

    dt, mt, ct = ring_plane(upn, False)
    _, it = estimate_up(dt, K, mt, cfg, rng, cube_centre=ct, cube_size=0.05)
    check("the table the cube rests on is accepted",
          it["ok"] and abs(it["height"] - 0.025) < 0.006, f"height {it['height']*1000:+.1f} mm")
    df, mf, cf = ring_plane([0.0, 0.0, -1.0], True)
    _, iff = estimate_up(df, K, mf, cfg, rng, cube_centre=cf, cube_size=0.05)
    check("a camera-facing plane is rejected (a jaw cannot redefine up)",
          not iff["ok"], iff["reason"])

    # Approaching the cube must not flip +Z even when the fit goes bad close in.
    def approach(propagate, gate):
        u = upn.copy(); u_obj = R_co.T @ u
        prev = canonicalise(make_T(R_co, np.array([0.0, 0.0, 0.30])), reference_frame(u))[0]
        pend, votes, worst = None, 0, 0.0
        def a(p, q):
            return np.degrees(np.arccos(np.clip(float(p @ q), -1.0, 1.0)))
        for i, dist in enumerate(np.linspace(0.30, 0.09, 120)):
            if propagate:
                u = R_co @ u_obj; u /= np.linalg.norm(u)
            if i % cfg.plane_every == 0 and dist >= gate:
                n_up = upn if dist >= 0.15 else np.array([0.0, 0.0, -1.0])
                if a(n_up, u) <= cfg.up_max_jump:
                    u = 0.5 * u + 0.5 * n_up; u /= np.linalg.norm(u)
                    u_obj = R_co.T @ u; pend, votes = None, 0
                else:
                    if pend is not None and a(n_up, pend) <= cfg.up_max_jump:
                        votes += 1
                    else:
                        pend, votes = n_up, 1
                    if votes >= cfg.up_confirm:
                        u = pend; u_obj = R_co.T @ u; pend, votes = None, 0
            Tc = canonicalise(make_T(R_co, np.array([0.0, 0.0, dist])),
                              reference_frame(u), prev[:3, :3], hyst)[0]
            prev = Tc
            worst = max(worst, a(Tc[:3, 2], upn))
        return worst

    no_gate, gated = approach(False, 0.0), approach(True, cfg.plane_min_dist)
    check("a bad close-range fit WOULD flip +Z without the gate", no_gate > 45,
          f"{no_gate:.0f} deg")
    check("the distance gate plus carried-forward up keeps +Z correct", gated < 5,
          f"{gated:.1f} deg")

    # detection: one cube among distractors
    mask_ok, info = detect_cube(rgb, depth, K, 0.05, cfg)
    check("detects the cube", mask_ok is not None and info["reason"] == "ok", info["reason"])
    rgb2 = rgb.copy()
    rgb2[5:15, 5:15] = (40, 200, 60)                    # stray green speck
    mask2, info2 = detect_cube(rgb2, depth, K, 0.05, cfg)
    check("ignores a stray green speck",
          mask2 is not None and np.count_nonzero(mask2[0:20, 0:20]) == 0, info2["reason"])
    rgb3 = np.zeros_like(rgb); rgb3[:] = (120, 110, 105)
    m3, info3 = detect_cube(rgb3, depth, K, 0.05, cfg)
    check("rejects a scene with no cube", m3 is None, info3["reason"])

    # The taught pre-grasp pose must remain registerable. At 9.4 cm the cube runs
    # off the bottom of the frame, which a border rejection turns into "the cube
    # is not identified" exactly where the grasp happens.
    goal = os.path.join(ROOT, "data", "teach", "pregrasp_goal_cube.json")
    if os.path.exists(goal):
        import json as _json
        T_goal = np.array(_json.load(open(goal))["T_cam_obj_star"])
        r, gx, gy, gf = cube_silhouette(K, T_goal, half, 848, 480)
        on_edge = gx <= 1 or gy <= 1 or gx + r.shape[1] >= 847 or gy + r.shape[0] >= 479
        check("taught pre-grasp pose touches the frame edge (so the gate matters)",
              on_edge, f"bbox x[{gx},{gx+r.shape[1]}] y[{gy},{gy+r.shape[0]}]")
        check("taught pre-grasp pose passes --min-in-frame",
              gf >= cfg.min_in_frame, f"in_frame {gf:.2f} >= {cfg.min_in_frame}")
        check("border rejection is OFF by default", not cfg.reject_border)

    # a wall-sized green surface must fail the size gate, not register
    rgb4 = np.zeros_like(rgb); rgb4[:] = (40, 200, 60)
    d4 = np.full((H, W), 0.30, np.float32)
    m4, info4 = detect_cube(rgb4, d4, K, 0.05, cfg)
    check("rejects a green wall on apparent size", m4 is None, info4["reason"])

    # plane fit recovers a known normal
    rngp = np.random.default_rng(1)
    n_true = np.array([0.0, -0.85, -0.53]); n_true /= np.linalg.norm(n_true)
    pts = rngp.normal(0, 0.1, (800, 3))
    pts -= np.outer(pts @ n_true - 0.3, n_true)
    n_fit, frac = fit_plane_ransac(pts, 0.005, 120, rngp)
    if n_fit is not None and np.dot(n_fit, n_true) < 0:
        n_fit = -n_fit
    check("RANSAC plane normal within 2 deg",
          n_fit is not None and np.degrees(np.arccos(np.clip(np.dot(n_fit, n_true), -1, 1))) < 2.0,
          f"inliers {frac:.0%}")


    # recording must capture every frame on every stream, and two runs started
    # in the same second must not silently share a directory
    import tempfile, shutil
    tmp = tempfile.mkdtemp(prefix="fp_rec_")
    try:
        rec = Recorder(tmp, 30.0, (848, 480), raw=True, K=K, depth_scale=0.001)
        d16 = np.zeros((480, 848), np.uint16)
        for i in range(12):
            rec.add(np.zeros((480, 848, 3), np.uint8), {"seq": i},
                    np.zeros((480, 848, 3), np.uint8), d16 + i)
        path, frames, _ = rec.close()
        cap = cv2.VideoCapture(os.path.join(path, "display.mp4"))
        got = 0
        while cap.read()[0]:
            got += 1
        cap.release()
        lines = sum(1 for _ in open(os.path.join(path, "telemetry.jsonl")))
        back = np.fromfile(os.path.join(path, "depth_u16.raw"), dtype=np.uint16)
        check("recording captures every frame on every stream",
              got == lines == frames == 12 and back.size == 12 * 480 * 848,
              f"video {got}, telemetry {lines}, depth {back.size // (480 * 848)}")
        check("recorded depth is byte-exact",
              int(back.reshape(12, 480, 848)[7, 0, 0]) == 7)
        a, b = Recorder(tmp, 30.0, (64, 64)), Recorder(tmp, 30.0, (64, 64))
        distinct = a.dir != b.dir
        a.close(); b.close()
        check("two recordings in the same second get separate directories", distinct)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\nSELFTEST " + ("PASSED" if ok else "FAILED"))
    return ok


def main():
    args = build_parser().parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)

    import trimesh
    import pyrealsense2 as rs
    import zmq
    from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor
    import nvdiffrast.torch as dr

    # 1. Mesh and symmetry
    mesh = trimesh.load(args.mesh)
    half_extents = mesh.extents / 2.0
    cube_size = float(np.mean(mesh.extents))
    print(f"[Model] Cube size: {mesh.extents[0]*1000:.1f} x {mesh.extents[1]*1000:.1f} "
          f"x {mesh.extents[2]*1000:.1f} mm")

    syms3, syms4 = load_symmetries(None if args.no_symmetry else args.symmetry)
    if args.no_symmetry:
        print("[Model] symmetry NOT declared: 252 hypotheses, ~3.8 s and ~6.2 GB per registration")
        syms4 = None
    else:
        print(f"[Model] {len(syms4)} symmetries declared -> ~11 hypotheses per registration")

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
    T_co = T_co_prev = None
    up_cam, up_info = np.array([0.0, -1.0, 0.0]), dict(ok=False, reason="not fitted")
    good_streak = bad_streak = n_snaps = up_stale = up_votes = 0
    up_pending = up_obj = None
    dist_m = 0.0
    rec = None
    seq = 0
    snapped, branch_ang = False, 0.0
    hysteresis = np.deg2rad(args.snap_hysteresis)
    q = dict(reason="", ok=False)
    det_info = dict(reason="waiting for frames", area=0, level=-1)
    rng = np.random.default_rng(0)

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

            # Capture time: the sensor's own stamp when it shares the host clock,
            # otherwise the moment the frame landed. Never earlier than capture,
            # which is what the old `time.time()` before wait_for_frames() gave.
            t_capture = t_recv
            try:
                # global_time is librealsense's host-clock-aligned domain and is
                # what the SDK reports by default; system_time is also host time.
                # hardware_clock is the camera's own and is NOT comparable.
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
                mask, det_info = detect_cube(rgb, depth_m, cam_K, cube_size, args)
                good_streak = good_streak + 1 if mask is not None else 0

                if mask is not None and good_streak >= args.confirm:
                    print(f"\n[FoundationPose] Registering "
                          f"(blob {det_info['area']} px at {det_info['z']*100:.0f} cm)...")
                    T_raw = estimator.register(K=cam_K, rgb=rgb, depth=depth_fp,
                                               ob_mask=(mask > 0), iteration=args.reg_iters)
                    # register() always returns something -- it falls back to an
                    # identity pose at a guessed translation. Accepting that is how
                    # the tracker used to lock onto nothing and never recover.
                    q = assess_pose(T_raw, cam_K, depth_m, rgb, half_extents, args)
                    if q["ok"]:
                        if not args.no_plane_up:
                            up_cam, up_info = estimate_up(depth_m, cam_K, mask, args, rng,
                                                          cube_centre=T_raw[:3, 3],
                                                          cube_size=cube_size)
                        up_obj = T_raw[:3, :3].T @ up_cam
                        up_pending, up_votes, up_stale = None, 0, 0
                        T_co, _, _ = canonicalise(T_raw, reference_frame(up_cam),
                                                  None, hysteresis, syms3)
                        T_co_prev = T_co
                        state, bad_streak, good_streak = "TRACK", 0, 0
                        print(f"[FoundationPose] Registered. support {q['support']:.0%}, "
                              f"green {q['green']:.0%} | up from "
                              f"{'table plane' if up_info['ok'] else 'camera (' + up_info['reason'] + ')'}"
                              f" -> {np.round(up_cam, 3)}")
                    else:
                        good_streak = 0
                        print(f"[FoundationPose] Registration rejected: {q['reason']}")

            else:  # TRACK
                T_raw = estimator.track_one(rgb=rgb, depth=depth_fp, K=cam_K,
                                            iteration=args.fp_iters)
                q = assess_pose(T_raw, cam_K, depth_m, rgb, half_extents, args)
                if q["ok"]:
                    # "Up" must come from an EXTERNAL measurement -- the table --
                    # never from the cube's own current +Z. Deriving it from the
                    # cube makes the reference agree with whatever state it is
                    # already in, so a wrong +Z can never be corrected: measured
                    # 0/73 recovery over a full camera orbit. Between fits we hold
                    # the last measured normal rather than substituting the cube's.
                    if not args.no_plane_up and up_obj is not None:
                        # Carry "up" in the OBJECT frame and push it back through the
                        # tracked rotation each frame. The cube is static, so this
                        # follows camera motion exactly and needs no new fit -- which
                        # matters because close in, the ring around the cube is jaw
                        # and background rather than table. It is not circular: up_obj
                        # comes from a table fit, and T_raw is the tracker's own
                        # output, independent of which symmetry branch we label with.
                        up_cam = T_raw[:3, :3] @ up_obj
                        up_cam /= max(np.linalg.norm(up_cam), 1e-9)

                    dist_m = float(np.linalg.norm(T_raw[:3, 3]))
                    if not args.no_plane_up and args.plane_every > 0 \
                            and seq % args.plane_every == 0 \
                            and dist_m >= args.plane_min_dist:
                        up_stale += 1
                        sil = cube_silhouette(cam_K, T_raw, half_extents,
                                              depth_m.shape[1], depth_m.shape[0])
                        if sil is not None and sil[0].size:
                            m = np.zeros(depth_m.shape, np.uint8)
                            m[sil[2]:sil[2] + sil[0].shape[0],
                              sil[1]:sil[1] + sil[0].shape[1]] = sil[0]
                            n_up, up_info = estimate_up(depth_m, cam_K, m, args, rng,
                                                        cube_centre=T_raw[:3, 3],
                                                        cube_size=cube_size)
                            if up_info["ok"]:
                                def _ang(a, b):
                                    return np.degrees(np.arccos(
                                        np.clip(float(a @ b), -1.0, 1.0)))
                                if _ang(n_up, up_cam) <= args.up_max_jump:
                                    up_cam = 0.5 * up_cam + 0.5 * n_up
                                    up_cam /= max(np.linalg.norm(up_cam), 1e-9)
                                    up_obj = T_raw[:3, :3].T @ up_cam
                                    up_pending, up_votes, up_stale = None, 0, 0
                                else:
                                    # Disagrees with what we hold. Believe it only once
                                    # several fits agree with EACH OTHER: one wild fit
                                    # must not flip the frame, but a consistent new
                                    # measurement has to be able to, or a wrong +Z can
                                    # never be corrected.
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
                                        up_obj = T_raw[:3, :3].T @ up_cam
                                        up_pending, up_votes, up_stale = None, 0, 0
                            else:
                                up_stale += 1
                    T_co, snapped, branch_ang = canonicalise(
                        T_raw, reference_frame(up_cam),
                        None if T_co_prev is None else T_co_prev[:3, :3],
                        hysteresis, syms3)
                    if snapped:
                        n_snaps += 1
                        print(f"\n[FoundationPose] axes re-snapped to the nearest face "
                              f"({np.degrees(branch_ang):.0f} deg to reference)")
                    T_co_prev = T_co
                    bad_streak = 0
                else:
                    bad_streak += 1
                    if bad_streak >= args.lost_after:
                        print(f"\n[FoundationPose] Lost after {bad_streak} bad frames "
                              f"({q['reason']}); re-registering.")
                        # Clearing pose_last is the recovery: track_one() refines
                        # from it, so a drifted pose would otherwise persist forever.
                        estimator.pose_last = None
                        state, T_co, T_co_prev = "SEARCH", None, None
                        good_streak = 0

            valid = bool(state == "TRACK" and q["ok"] and T_co is not None)
            payload = {
                "valid": valid,
                "t_capture": t_capture,
                "t_send": time.time(),
                "seq": seq,
                "state": state,
                "reason": q["reason"] if state == "TRACK" else det_info["reason"],
                # The axes relabel themselves to the nearest cube face. That is a
                # relabelling, not a measurement change, but it steps the goal by
                # up to 90 deg -- the controller must reset any pose filter on it.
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
                    draw_3d_bounding_box(disp, cam_K, T_co, half_extents, colour)
                    draw_projected_axes(disp, cam_K, T_co, 0.04)
                    put(disp, f"TRACK  {fps:4.1f} fps   dist {np.linalg.norm(T_co[:3,3])*100:5.1f} cm",
                        0, (0, 255, 0) if valid else (0, 165, 255))
                    relief_mm = q["relief"] * 1000
                    put(disp, f"support {q['support']:4.0%}  occl {q['occluded']:4.0%}  "
                              f"green {q['green']:4.0%}  inframe {q['in_frame']:4.0%}  "
                              f"relief {relief_mm:4.0f} mm" if np.isfinite(relief_mm) else
                              f"support {q['support']:4.0%}  occl {q['occluded']:4.0%}  "
                              f"green {q['green']:4.0%}  inframe {q['in_frame']:4.0%}", 1)
                    tilt = np.degrees(np.arccos(np.clip(float(T_co[:3, 2] @ up_cam), -1, 1)))
                    up_src = ("carried" if dist_m < args.plane_min_dist else
                              ("stale x%d" % up_stale if up_stale else "measured"))
                    put(disp, f"face {np.degrees(branch_ang):2.0f} deg off reference  "
                              f"snaps {n_snaps}   +Z vs up {tilt:3.0f} deg   up {up_src}"
                              + ("   SNAP" if snapped else ""), 2,
                        (0, 255, 255) if snapped else
                        ((0, 140, 255) if tilt > 45 else (200, 200, 200)))
                    if not valid:
                        put(disp, f"INVALID: {q['reason']}  (bad {bad_streak}/{args.lost_after})",
                            3, (0, 140, 255))
                else:
                    if mask is not None:
                        disp[mask > 0] = (0.45 * disp[mask > 0] +
                                          0.55 * np.array([0, 255, 0])).astype(np.uint8)
                    put(disp, f"SEARCH  {fps:4.1f} fps", 0, (0, 165, 255))
                    put(disp, f"{det_info['reason']}   blob {det_info['area']} px"
                              + (f"  hsv level {det_info['level']}" if det_info['level'] >= 0 else ""),
                        1, (0, 255, 0) if det_info["reason"] == "ok" else (0, 165, 255))
                    put(disp, f"confirm {good_streak}/{args.confirm}"
                              + (f"   size {det_info['area_ratio']:.2f}x expected"
                                 if det_info.get("area_ratio") else ""), 2)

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
                cv2.imshow("Direct USB Tracker", disp)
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
                    state, T_co, T_co_prev = "SEARCH", None, None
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
