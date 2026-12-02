#!/usr/bin/env python3
"""
Side-by-side A/B of the two obstacle models over identical scenes.

Both runs use the same seed, so trial N is the same fixture pose, the same
yaw and the same props in both. Both use the same sphere buffer. The only
variable is how the head camera's depth becomes obstacles:

    boxes  teleop/approach_scene.obstacle_boxes  -- fit cuboids to voxels
    esdf   teleop/curobo_esdf.HeadCamEsdf        -- cuRobo's native TSDF/ESDF

`real_clearance_mm` is the number that matters: an independent MuJoCo sweep of
the planned trajectory against the true meshes, which knows nothing about
either obstacle model.

    python scripts/compare_ab.py data/approach_ab/boxes_buf25 data/approach_ab/esdf_buf25
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load(d):
    f = Path(d) / "summary.json"
    if not f.exists():
        sys.exit("no summary.json in %s -- did that run finish?" % d)
    return {r["tag"]: r for r in json.loads(f.read_text())}


def num(r, key, default=float("nan")):
    v = r.get(key, default)
    return float(v) if v is not None else float("nan")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a", help="directory of run A (boxes)")
    p.add_argument("b", help="directory of run B (esdf)")
    args = p.parse_args()

    A, B = load(args.a), load(args.b)
    tags = [t for t in A if t in B]
    if not tags:
        sys.exit("the two runs share no trial tags")
    tags.sort(key=lambda t: (int(t.split("_")[0].replace("trial", "")), t))

    print("A = %s   (boxes)" % args.a)
    print("B = %s   (esdf)\n" % args.b)

    hdr = ("%-14s | %-19s | %-19s | %-15s" %
           ("trial", "A boxes", "B esdf", "same pose?"))
    print(hdr)
    print("%-14s | %-9s %-9s | %-9s %-9s | %-15s"
          % ("", "clear mm", "obst s", "clear mm", "obst s", "rng/az/el"))
    print("-" * len(hdr))

    ca, cb, sa, sb, same = [], [], [], [], 0
    for t in tags:
        a, b = A[t], B[t]
        a_clear, b_clear = num(a, "real_clearance_mm"), num(b, "real_clearance_mm")
        # Obstacle-build cost: the cuboid fit is not separately timed, so use
        # the ESDF's own measurement against the known ~1.9 s cuboid fit.
        a_obst = num(a, "boxes_s", float("nan"))
        b_obst = num(b, "esdf_s", float("nan"))
        key_a = (round(num(a, "range_mm")), round(num(a, "azimuth_deg")),
                 round(num(a, "elevation_deg")))
        key_b = (round(num(b, "range_mm")), round(num(b, "azimuth_deg")),
                 round(num(b, "elevation_deg")))
        agree = key_a == key_b
        same += int(agree)

        ca.append(a_clear)
        cb.append(b_clear)
        sa.append(num(a, "seconds"))
        sb.append(num(b, "seconds"))

        print("%-14s | %+9.1f %9s | %+9.1f %9.2f | %-15s"
              % (t, a_clear,
                 "n/a" if np.isnan(a_obst) else "%.2f" % a_obst,
                 b_clear, b_obst,
                 "yes" if agree else "%s vs %s" % (key_a, key_b)))

    ca, cb = np.array(ca), np.array(cb)
    ok = np.isfinite(ca) & np.isfinite(cb)

    print("-" * len(hdr))
    print("\nverified clearance against MuJoCo's real meshes")
    for name, v in (("A boxes", ca), ("B esdf", cb)):
        f = v[np.isfinite(v)]
        if not f.size:
            continue
        print("  %-8s min %+6.1f   median %+6.1f   max %+6.1f   all positive: %s"
              % (name, f.min(), np.median(f), f.max(), bool((f > 0).all())))
    if ok.any():
        d = cb[ok] - ca[ok]
        print("  esdf - boxes: mean %+.1f mm, worst %+.1f mm" % (d.mean(), d.min()))

    print("\nsees the plate:  A %d/%d   B %d/%d"
          % (sum(bool(A[t].get("sees_plate")) for t in tags), len(tags),
             sum(bool(B[t].get("sees_plate")) for t in tags), len(tags)))
    print("planned ok:      A %d/%d   B %d/%d"
          % (sum(bool(A[t].get("ok")) for t in tags), len(tags),
             sum(bool(B[t].get("ok")) for t in tags), len(tags)))
    print("same pose chosen: %d/%d" % (same, len(tags)))
    print("wall clock/trial: A %.0f s   B %.0f s"
          % (np.nanmean(sa), np.nanmean(sb)))

    missed_a = [t for t in tags if A[t].get("props_unseen")]
    missed_b = [t for t in tags if B[t].get("props_unseen")]
    print("props the depth missed:  A %s   B %s"
          % (missed_a or "none", missed_b or "none"))


if __name__ == "__main__":
    main()
