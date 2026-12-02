#!/usr/bin/env python3
"""
eval_depth_filter.py -- measure what cuRobo's FilterDepth does to REAL head
D435i depth, on a capture from scripts/capture_head_cam.py.

    ~/miniforge3/envs/curobo/bin/python scripts/eval_depth_filter.py \
        data/head_cam_real/fixture_848.npz
    ... --sweep        # vary the two parameters that matter

Why these metrics
-----------------
"The depth looks smoother" is not a reason to filter. The only thing that
matters is whether the obstacle the planner sees sits where the real obstacle
sits, so every number here is tied to that:

  noise       plane-fit RMS and frame-to-frame std on the table. This is the
              noise that fuses into a thicker-than-real surface.
  dropped     how many pixels the filter throws away, and whether they are at
              depth discontinuities (flying pixels, good) or scattered over
              flat surfaces (real data being destroyed, bad).
  object      the fixture block's height above the table, and how many points
              survive on it. A bilateral filter that smears across the
              block's edge makes the block shorter, and a short obstacle is
              an obstacle the planner clips. This is the safety check: the
              filter must not lower it.
  surface     where the ESDF's zero crossing lands relative to the true table
              plane. Positive = the mapped surface floats ABOVE the real one,
              toward the camera, which costs clearance.

Ground truth is geometric, not a simulator: a table is flat, and RANSAC finds
it. No MuJoCo and no extrinsics are needed, so this runs on a bare capture.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------

def backproject(depth_m, K):
    """HxW metres -> HxWx3 camera-frame points. Invalid pixels become NaN."""
    h, w = depth_m.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32),
                       np.arange(h, dtype=np.float32))
    z = depth_m.astype(np.float32)
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    pts = np.dstack([x, y, z])
    pts[z <= 0] = np.nan
    return pts


def fit_plane_ransac(pts, iters=400, tol=0.006, seed=0):
    """Dominant plane of an Nx3 cloud -> (normal, d, inlier_mask), n.p + d = 0."""
    rng = np.random.default_rng(seed)
    n = len(pts)
    best = (None, None, None, -1)
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        a, b, c = pts[idx]
        nrm = np.cross(b - a, c - a)
        ln = np.linalg.norm(nrm)
        if ln < 1e-9:
            continue
        nrm = nrm / ln
        d = -float(nrm @ a)
        inl = np.abs(pts @ nrm + d) < tol
        k = int(inl.sum())
        if k > best[3]:
            best = (nrm, d, inl, k)
    nrm, d, inl, _ = best
    # Least-squares refit on the inliers, which is what actually sets accuracy.
    q = pts[inl]
    cen = q.mean(axis=0)
    _, _, vt = np.linalg.svd(q - cen, full_matrices=False)
    nrm = vt[-1] / np.linalg.norm(vt[-1])
    d = -float(nrm @ cen)
    if nrm[2] > 0:          # point the normal back toward the camera
        nrm, d = -nrm, -d
    return nrm, d, np.abs(pts @ nrm + d) < tol


def edge_magnitude(depth_m):
    """Max 4-neighbour |difference| per pixel, invalid neighbours ignored."""
    d = depth_m
    big = np.full_like(d, np.nan)
    big[d > 0] = d[d > 0]
    out = np.zeros_like(d)
    for sh, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
        nb = np.roll(big, sh, axis=ax)
        diff = np.abs(big - nb)
        out = np.fmax(out, np.nan_to_num(diff, nan=0.0))
    return out


# --------------------------------------------------------------------------
# ESDF probing
# --------------------------------------------------------------------------

def esdf_lookup(vg, pts):
    """Batched nearest-voxel signed distance for an Nx3 cloud in grid frame."""
    import torch

    f = vg.feature_tensor
    while f.dim() > 3:
        f = f[0]
    f = f.detach().cpu().numpy()
    vs = float(vg.voxel_size)
    pose = vg.pose
    centre = (pose[:3].detach().cpu().numpy().astype(float)
              if torch.is_tensor(pose) else np.asarray(pose[:3], float))
    dims = np.array(f.shape)
    lo = centre - (dims - 1) * vs / 2.0
    idx = np.rint((np.asarray(pts, float) - lo) / vs).astype(int)
    ok = np.all((idx >= 0) & (idx < dims), axis=1)
    out = np.full(len(pts), np.nan)
    j = idx[ok]
    out[ok] = f[j[:, 0], j[:, 1], j[:, 2]]
    return out


def occupied_centres(vg):
    """Centres of every voxel at or inside a surface, in grid frame."""
    import torch

    f = vg.feature_tensor
    while f.dim() > 3:
        f = f[0]
    f = f.detach().cpu().numpy()
    vs = float(vg.voxel_size)
    pose = vg.pose
    centre = (pose[:3].detach().cpu().numpy().astype(float)
              if torch.is_tensor(pose) else np.asarray(pose[:3], float))
    dims = np.array(f.shape)
    lo = centre - (dims - 1) * vs / 2.0
    idx = np.argwhere(f <= 0)
    return lo + idx * vs


def zero_crossing_offsets(vg, plane_pts, normal, span=0.06, step=0.002):
    """
    Where the ESDF surface sits relative to the true plane, in mm.

    Walks from span in front of the plane to span behind it along -normal
    (the normal points at the camera, so -normal goes into the table) and
    finds the first sign change. Positive means the mapped surface is in
    FRONT of the real one, i.e. toward the camera, i.e. clearance lost.
    """
    taps = np.arange(span, -span - 1e-9, -step)           # front -> back
    vals = np.stack([esdf_lookup(vg, plane_pts + normal * t) for t in taps])
    out = np.full(plane_pts.shape[0], np.nan)
    prev = vals[0]
    prev_t = taps[0]
    for t, v in zip(taps[1:], vals[1:]):
        cross = np.isfinite(prev) & np.isfinite(v) & (prev > 0) & (v <= 0)
        hit = cross & np.isnan(out)
        if hit.any():
            # linear interpolation between the two taps
            frac = prev[hit] / np.maximum(prev[hit] - v[hit], 1e-9)
            out[hit] = prev_t + (t - prev_t) * frac
        prev, prev_t = np.where(np.isfinite(v), v, prev), t
    return out * 1000.0


# --------------------------------------------------------------------------
# one configuration
# --------------------------------------------------------------------------

def build_esdf(depth_m, K, centre, filter_on, filter_kw, esdf_mod):
    """TSDF+ESDF from one frame with the camera at the origin. Returns (vg, ms)."""
    t0 = time.time()
    m = esdf_mod.HeadCamEsdf(
        depth_m.shape, offset=np.zeros(3),
        centre=tuple(centre), depth_filter=filter_on,
        filter_kw=filter_kw)
    m.integrate(depth_m, K, np.eye(4))
    vg = m.voxel_grid()
    import torch
    torch.cuda.synchronize()
    return m, vg, (time.time() - t0) * 1000.0


def evaluate(depth_raw, depth_flt, valid_flt, K, table_mask, normal, d,
             obj_mask):
    """Scalar metrics comparing one filtered frame against its raw original."""
    r = {}
    vr = depth_raw > 0
    vf = depth_flt > 0
    r["valid_raw_pct"] = 100.0 * vr.mean()
    r["valid_flt_pct"] = 100.0 * vf.mean()
    dropped = vr & ~vf
    r["dropped_px"] = int(dropped.sum())
    r["dropped_pct_of_valid"] = 100.0 * dropped.sum() / max(vr.sum(), 1)

    # Were the dropped pixels at depth steps? 20 mm is the filter's own
    # adaptive threshold at 1 m, so it is the fair line to score against.
    em = edge_magnitude(depth_raw)
    if dropped.any():
        r["dropped_at_edges_pct"] = 100.0 * (em[dropped] > 0.020).mean()
    else:
        r["dropped_at_edges_pct"] = float("nan")

    # Noise, measured only where BOTH are valid, so this isolates smoothing
    # from the pixels the filter simply deleted.
    both = table_mask & vr & vf
    pr = backproject(depth_raw, K)[both]
    pf = backproject(depth_flt, K)[both]
    r["plane_rms_raw_mm"] = 1000.0 * float(np.sqrt(np.mean((pr @ normal + d) ** 2)))
    r["plane_rms_flt_mm"] = 1000.0 * float(np.sqrt(np.mean((pf @ normal + d) ** 2)))
    r["table_px"] = int(both.sum())

    # The safety check: does the block stay as tall, and as populated?
    ob = obj_mask & vr & vf
    if ob.sum() > 50:
        hr = (backproject(depth_raw, K)[ob] @ normal + d) * 1000.0
        hf = (backproject(depth_flt, K)[ob] @ normal + d) * 1000.0
        r["obj_h_raw_mm"] = float(np.percentile(hr, 90))
        r["obj_h_flt_mm"] = float(np.percentile(hf, 90))
        r["obj_px_raw"] = int((obj_mask & vr).sum())
        r["obj_px_flt"] = int((obj_mask & vf).sum())
    return r


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capture", help="npz from scripts/capture_head_cam.py")
    p.add_argument("--frames", type=int, default=10,
                   help="frames used for the temporal-noise number")
    p.add_argument("--sweep", action="store_true",
                   help="vary flying_pixel_threshold and bilateral_sigma_depth")
    p.add_argument("--no-esdf", action="store_true",
                   help="skip the mapper, just score the depth images")
    p.add_argument("--obj-height", type=float, nargs=2, default=(0.015, 0.120),
                   help="height band above the table that counts as 'the "
                        "object', in metres")
    args = p.parse_args()

    from teleop import curobo_esdf as CE

    z = np.load(args.capture, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    K = z["K"]
    scale = meta["depth_scale"]
    stack = z["depth"].astype(np.float32) * scale
    h, w = stack.shape[1:]
    print("%s: %d frames of %dx%d, %s on USB %s, captured %s"
          % (os.path.basename(args.capture), stack.shape[0], w, h,
             meta["model"], meta["usb"], meta["captured_utc"]))

    depth0 = stack[0]

    # --- the table, from raw depth, once. Every config is scored against it.
    pts = backproject(depth0, K)
    flat = pts.reshape(-1, 3)
    finite = np.isfinite(flat[:, 2])
    sub = flat[finite]
    sel = np.random.default_rng(0).choice(len(sub), min(20000, len(sub)),
                                          replace=False)
    normal, d, _ = fit_plane_ransac(sub[sel])
    resid = flat @ normal + d
    table_mask = (np.abs(resid) < 0.008).reshape(h, w) & (depth0 > 0)
    # fit_plane_ransac points the normal back at the camera, so a point above
    # the table has a POSITIVE signed distance. Verified against the raw depth:
    # the fixture block reads 0.572 m where the table beside it reads 0.610 m,
    # and +(p.n+d) is +20 mm there against +0.9 mm on bare table.
    height = resid.reshape(h, w)
    obj_mask = ((height > args.obj_height[0]) & (height < args.obj_height[1])
                & (depth0 > 0))
    print("table plane: %d px inliers (%.0f%% of valid), normal %s"
          % (table_mask.sum(), 100 * table_mask.sum() / (depth0 > 0).sum(),
             np.round(normal, 3)))
    print("object band %.0f-%.0f mm above it: %d px\n"
          % (1000 * args.obj_height[0], 1000 * args.obj_height[1],
             obj_mask.sum()))

    configs = [("raw (no filter)", None)]
    if args.sweep:
        for fp in (0.3, 0.5, 0.7):
            configs.append(("flying=%.1f  sigma_d=10mm" % fp,
                            dict(CE.DEPTH_FILTER, flying_pixel_threshold=fp)))
        for sd in (0.005, 0.010, 0.050, 0.100):
            configs.append(("flying=0.5  sigma_d=%.0fmm" % (1000 * sd),
                            dict(CE.DEPTH_FILTER, bilateral_sigma_depth=sd)))
        configs.append(("cuRobo defaults",
                        dict(flying_pixel_threshold=0.5,
                             bilateral_kernel_size=5,
                             bilateral_sigma_spatial=10.0,
                             bilateral_sigma_depth=0.1)))
    else:
        configs.append(("FilterDepth (ours)", dict(CE.DEPTH_FILTER)))

    centre = np.nanmean(flat[finite], axis=0)
    rows = []
    for name, fkw in configs:
        if fkw is None:
            dflt, vflt = depth0.copy(), depth0 > 0
            tf = 0.0
        else:
            flt = CE.make_depth_filter((h, w), **fkw)
            t0 = time.time()
            dflt, vflt = CE.filter_depth_np(depth0, flt=flt)
            import torch
            torch.cuda.synchronize()
            tf = (time.time() - t0) * 1000.0
            for _ in range(3):      # steady state, not first-call JIT
                t0 = time.time()
                CE.filter_depth_np(depth0, flt=flt)
                torch.cuda.synchronize()
                tf = min(tf, (time.time() - t0) * 1000.0)

        r = evaluate(depth0, dflt, vflt, K, table_mask, normal, d, obj_mask)
        r["name"] = name
        r["filter_ms"] = tf

        # temporal noise, same mask, same frames
        n = min(args.frames, stack.shape[0])
        if fkw is None:
            seq = stack[:n]
        else:
            flt2 = CE.make_depth_filter((h, w), **fkw)
            seq = np.stack([CE.filter_depth_np(stack[i], flt=flt2)[0]
                            for i in range(n)])
        allv = np.all(seq > 0, axis=0) & table_mask
        r["temporal_std_mm"] = (1000.0 * float(np.median(seq[:, allv].std(axis=0)))
                                if allv.sum() > 100 else float("nan"))

        if not args.no_esdf:
            m, vg, ms = build_esdf(depth0, K, centre, fkw is not None,
                                   fkw or {}, CE)
            r["occupied_voxels"] = m.occupied_voxel_count()
            r["esdf_ms"] = ms

            # Free space the map wrongly calls solid. The real objects are
            # identical in every config, so the DIFFERENCE between raw and
            # filtered in this band is exactly the phantom geometry the
            # filter removed -- no object segmentation needed.
            oc = occupied_centres(vg)
            hgt = oc @ normal + d
            r["corridor_voxels"] = int(((hgt > 0.060) & (hgt < 0.400)).sum())
            tp = backproject(dflt if fkw else depth0, K)[table_mask & (dflt > 0)]
            tp = tp[np.random.default_rng(1).choice(
                len(tp), min(500, len(tp)), replace=False)]
            off = zero_crossing_offsets(vg, tp, normal)
            good = np.isfinite(off)
            r["surf_offset_mm"] = float(np.median(off[good])) if good.any() else float("nan")
            r["surf_spread_mm"] = float(off[good].std()) if good.any() else float("nan")
            del m, vg
        rows.append(r)

    # --- report
    hdr = ("%-26s | %5s %5s | %5s %5s | %6s %6s | %6s | %5s"
           % ("config", "RMS", "tStd", "drop%", "@edge", "objH", "objPx",
              "surf", "ms"))
    print(hdr)
    print("%-26s | %5s %5s | %5s %5s | %6s %6s | %6s | %5s"
          % ("", "mm", "mm", "", "%", "mm", "", "mm", ""))
    print("-" * len(hdr))
    for r in rows:
        print("%-26s | %5.2f %5.2f | %5.1f %5.0f | %6.1f %6d | %6s | %5.2f"
              % (r["name"], r["plane_rms_flt_mm"], r["temporal_std_mm"],
                 r["dropped_pct_of_valid"], r["dropped_at_edges_pct"],
                 r.get("obj_h_flt_mm", float("nan")),
                 r.get("obj_px_flt", 0),
                 "n/a" if "surf_offset_mm" not in r
                 else "%+.1f" % r["surf_offset_mm"],
                 r["filter_ms"]))
    print("-" * len(hdr))
    print("RMS   plane-fit residual on the table, filtered depth")
    print("tStd  median per-pixel std over %d consecutive frames" % args.frames)
    print("drop% / @edge   pixels removed, and the share of those that sat on "
          "a >20 mm depth step")
    print("objH  90th-pct height of the fixture block above the table "
          "(raw: %.1f mm) -- must not fall" % rows[0].get("obj_h_raw_mm", float("nan")))
    print("objPx surviving pixels on the block (raw: %d)"
          % rows[0].get("obj_px_raw", 0))
    print("surf  ESDF zero crossing vs the true plane; + is toward the camera")
    if not args.no_esdf:
        base = rows[0]["corridor_voxels"]
        print("\nESDF: occupied voxels, and how many sit in free space "
              "60-400 mm above the table")
        print("  %-26s %9s %9s %9s" % ("", "occupied", "corridor", "vs raw"))
        for r in rows:
            print("  %-26s %9d %9d %9s"
                  % (r["name"], r["occupied_voxels"], r["corridor_voxels"],
                     "--" if r is rows[0]
                     else "%+d" % (r["corridor_voxels"] - base)))
        print("  (the real objects are the same in every row, so the 'vs raw' "
              "column\n   is the phantom geometry the filter removed)")


if __name__ == "__main__":
    main()
