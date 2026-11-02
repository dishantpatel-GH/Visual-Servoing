#!/usr/bin/env python3
"""
Find the pinch TCP for the Inspire FTP right hand holding the tibial base plate.

The TCP is the midpoint between the thumb and index pads, so it depends on how
far the fingers are curled, and the curl is set by the part: the pads have to
open far enough to go around it.

Two things make this less obvious than it sounds.

The opening is NOT monotonic in index curl. From a flat hand it narrows to a
minimum and then WIDENS again as the index tip swings past the thumb, so most
target openings have several solutions and some of them are crossed fingers that
cannot grip anything. Those are rejected here by the pad normals: the thumb pad
faces +Z of its own frame and the index pad faces -Y of its, and when the
fingers cross, both flip sign.

Among the poses that remain, the one chosen is the one where the pads most
directly FACE each other. A pinch that meets the part at an angle slides; the
opening alone does not capture that, and two configurations with identical
opening can differ a lot in how squarely they would hold.

    python inspire_tibial/find_tcp.py
    python inspire_tibial/find_tcp.py --span 50 --clearance 8
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hand_kinematics import Hand, THUMB_TIP, INDEX_TIP, WRIST, PALM   # noqa: E402

# tibial base plate, from the mesh the FoundationPose runner checks:
# 72 x 50 x 39.2 mm, rim top at z = 0
PLATE = dict(length=0.072, width=0.050, height=0.0392)


def pad_frames(h, tr, tc, ic):
    q = h.resolve({"right_thumb_1_joint": tr, "right_thumb_2_joint": tc,
                   "right_index_1_joint": ic})
    return h.fk(THUMB_TIP, q, WRIST), h.fk(INDEX_TIP, q, WRIST), q


def evaluate(h, tr, tc, ic):
    """(opening, opposition, crossed) for one curl pair."""
    Tt, Ti, _ = pad_frames(h, tr, tc, ic)
    a, b = Tt[:3, 3], Ti[:3, 3]
    d = b - a
    opening = float(np.linalg.norm(d))
    if opening < 1e-6:
        return opening, -1.0, True
    u = d / opening
    nt = float(Tt[:3, 2] @ u)        # thumb pad normal is +Z, should point at index
    ni = float(Ti[:3, 1] @ u)        # index pad normal is -Y, so +Y should point away
    crossed = not (nt > 0.0 and ni > 0.0)
    return opening, float(nt * ni), crossed


def solve(h, target, tol=0.0015, n=241, curl_ratio=0.0):
    """
    Best opposed curl pair whose opening is within tol of target.

    curl_ratio requires index_curl >= curl_ratio * thumb_curl. Without it the
    optimiser prefers a curled thumb against an almost straight index, because
    that happens to square the pads best -- but it is the wrong shape for a part
    this size. The thumb wants to stay extended as a flat backing surface while
    the index wraps, which is what a hand does with a 72 mm object, and it keeps
    the thumb clear of the approach. Opposition pays a little for it.
    """
    tr = h.joints["right_thumb_1_joint"]["upper"]      # opposition pinned at max
    tcs = np.linspace(0, h.joints["right_thumb_2_joint"]["upper"], n)
    ics = np.linspace(0, h.joints["right_index_1_joint"]["upper"], n)
    best = None
    for tc in tcs:
        for ic in ics:
            if curl_ratio and ic < curl_ratio * tc:
                continue
            o, opp, crossed = evaluate(h, tr, tc, ic)
            if crossed or abs(o - target) > tol:
                continue
            if best is None or opp > best[2]:
                best = (tc, ic, opp, o)
    return tr, best


def report(h, tr, tc, ic, title):
    Tt, Ti, q = pad_frames(h, tr, tc, ic)
    p, R = h.tcp(tr, tc, ic)
    o, opp, crossed = evaluate(h, tr, tc, ic)
    print(f"\n--- {title} ---")
    print(f"  thumb opposition {np.degrees(tr):6.1f} deg   (max)")
    print(f"  thumb curl       {np.degrees(tc):6.1f} deg   -> thumb_3 "
          f"{np.degrees(q['right_thumb_3_joint']):.1f}, thumb_4 "
          f"{np.degrees(q['right_thumb_4_joint']):.1f}")
    print(f"  index curl       {np.degrees(ic):6.1f} deg   -> index_2 "
          f"{np.degrees(q['right_index_2_joint']):.1f}")
    print(f"  opening          {o*1000:6.1f} mm        opposition {opp:+.3f}"
          f"{'   CROSSED' if crossed else ''}")
    print(f"  thumb pad  (wrist frame)  {np.round(Tt[:3,3]*1000,1)} mm")
    print(f"  index pad  (wrist frame)  {np.round(Ti[:3,3]*1000,1)} mm")
    print(f"  TCP        (wrist frame)  {np.round(p*1000,1)} mm")
    print(f"  TCP axes: +X approach, +Y closes thumb->index, +Z = X x Y")
    for row, nm in zip(R.T, "XYZ"):
        print(f"      {nm}  {np.round(row,4)}")
    return dict(thumb_rot=float(tr), thumb_curl=float(tc), index_curl=float(ic),
                opening_m=float(o), opposition=float(opp),
                thumb_pad_wrist=Tt[:3, 3].tolist(), index_pad_wrist=Ti[:3, 3].tolist(),
                tcp_wrist=p.tolist(), tcp_R_wrist=R.tolist(),
                joints={k: float(v) for k, v in q.items()
                        if k.startswith(("right_thumb", "right_index"))})


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--span", type=float, default=PLATE["length"] * 1000,
                    help="the plate dimension the pinch spans, mm. Default is the "
                         "72 mm length; pass 50 to pinch across the width instead")
    ap.add_argument("--clearance", type=float, default=10.0,
                    help="mm of extra opening at pre-grasp, so the hand can go "
                         "around the part before closing")
    ap.add_argument("--squeeze", type=float, default=2.0,
                    help="mm the pads close PAST the part at grasp, for grip")
    ap.add_argument("--curl-ratio", type=float, default=2.0,
                    help="require index curl >= this x thumb curl, so the index "
                         "wraps and the thumb stays a flat backing surface")
    ap.add_argument("--out", default=os.path.join(HERE, "tcp.json"))
    args = ap.parse_args()

    h = Hand()
    span = args.span / 1000.0
    print(f"Inspire FTP right hand, tibial base plate "
          f"{PLATE['length']*1000:.0f} x {PLATE['width']*1000:.0f} x "
          f"{PLATE['height']*1000:.1f} mm")
    print(f"pinch spans {args.span:.0f} mm; pre-grasp opens "
          f"{args.clearance:.0f} mm wider, grasp closes {args.squeeze:.0f} mm past")

    out = {"urdf": h.path, "plate_mm": {k: v * 1000 for k, v in PLATE.items()},
           "span_mm": args.span, "poses": {}}
    for name, target in (("pre_grasp", span + args.clearance / 1000.0),
                         ("grasp", span - args.squeeze / 1000.0)):
        tr, best = solve(h, target, curl_ratio=args.curl_ratio)
        if best is None:
            print(f"\n--- {name} ---\n  no opposed pose reaches "
                  f"{target*1000:.1f} mm; the hand cannot open that far "
                  f"without crossing the fingers")
            continue
        tc, ic, opp, o = best
        out["poses"][name] = report(h, tr, tc, ic, f"{name}  (target {target*1000:.1f} mm)")

    if len(out["poses"]) == 2:
        a = np.array(out["poses"]["pre_grasp"]["tcp_wrist"])
        b = np.array(out["poses"]["grasp"]["tcp_wrist"])
        print(f"\n  TCP moves {np.linalg.norm(b-a)*1000:.1f} mm between pre-grasp and "
              f"grasp: {np.round((b-a)*1000,1)} mm")
        print("  (the TCP is not a fixed point on the hand -- it travels as the "
              "fingers close, so a servo target has to name which pose it means)")
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
