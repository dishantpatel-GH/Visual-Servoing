#!/usr/bin/env python3
"""
Replay a raw recording through the liner/fixture flip check, and score it
against the orientation the part was actually in.

Why this exists: the flip check has now been wrong three times in a row in a
way simulation did not catch, because synthetic depth is clean, dense and
unbiased, and the D405 on a blown-out white liner is none of those. This runs
the real check over real frames whose answer we know, so the question stops
being "does it work in simulation" and becomes "how often is it right, and at
what settings".

Record one run per orientation, with the part never moved:

    python third_party/FoundationPose/fp_realsense_liner_fixture.py \\
        --target liner --record-raw --record-from-start
    # move the arm around the part for ~30 s, vary the distance, then Ctrl+C

Then:

    python scripts/replay_flip.py data/recordings/vs_XXXX --truth up
    python scripts/replay_flip.py data/recordings/vs_YYYY --truth down --sweep

If the part was turned over partway through one recording, score each stretch
separately with --from-frame/--to-frame.

--truth is where the part really was: "up" means the dome (liner) or the socket
(fixture) faced the camera.
"""

import argparse
import json
import os
import sys

import numpy as np
import trimesh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "FoundationPose"))
import fp_realsense_liner_fixture as lf     # noqa: E402


def load(run):
    """meta, telemetry rows, and a memory-mapped depth stack."""
    with open(os.path.join(run, "meta.json")) as f:
        meta = json.load(f)
    if not meta.get("raw"):
        raise SystemExit(
            f"{run} has no raw streams -- it was recorded without --record-raw, "
            "so only the annotated video exists and the depth is gone. "
            "Re-record with --record-raw.")
    rows = [json.loads(l) for l in open(os.path.join(run, "telemetry.jsonl"))]
    H, W = meta["height"], meta["width"]
    depth = np.memmap(os.path.join(run, "depth_u16.raw"), dtype=np.uint16,
                      mode="r").reshape(-1, H, W)
    K = np.array(meta["K"], float)
    return meta, rows, depth, K


def best_over_roll(T, mesh, K, depth_m, r_out, cfg, n_roll):
    """
    The flip verdict, searching over roll about the part's own axis.

    The pose in the telemetry has had its roll replaced by the camera's, so it
    is not the pose FoundationPose produced -- it can sit up to 30 deg off in
    roll, which moves the parts of the mesh that are not bodies of revolution.
    Both parts are C6, so sweeping 60 deg covers every distinct roll.
    """
    best = None
    for th in np.linspace(0.0, np.pi / 3.0, n_roll, endpoint=False):
        c, s = np.cos(th), np.sin(th)
        Rz = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        turn, a, b = lf.flip_verdict(T @ Rz, mesh, K, depth_m, r_out, cfg)
        if turn is None:
            continue
        if best is None or min(a, b) < min(best[1], best[2]):
            best = (turn, a, b)
    return best if best is not None else (None, float("nan"), float("nan"))


def score(rows, depth, K, mesh, r_out, cfg, scale, truth_up, n_roll, limit=None,
          idx=None):
    """(published correct, corrected correct, undecided, n) over valid frames."""
    pub = cor = und = n = 0
    for i in (idx if idx is not None else range(len(rows))):
        r = rows[i]
        if limit and n >= limit:
            break
        if not r.get("valid") or i >= len(depth):
            continue
        T = np.array(r["T_cam_obj"], float)
        d = depth[i].astype(np.float32) * scale
        turn, a, b = best_over_roll(T, mesh, K, d, r_out, cfg, n_roll)
        n += 1
        # the published sense: +Z toward the camera means dome/socket up
        up_now = T[2, 2] < 0
        pub += (up_now == truth_up)
        if turn is None:
            und += 1
            cor += (up_now == truth_up)          # nothing changes
        else:
            cor += ((not up_now if turn else up_now) == truth_up)
    return pub, cor, und, n


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="a recording directory made with --record-raw")
    p.add_argument("--target", choices=sorted(lf.TARGETS), default="liner")
    p.add_argument("--truth", choices=("up", "down"), required=True,
                   help="where the part actually was, for the whole recording")
    # Frames, not seconds. The capture stalls whenever the raw writer blocks --
    # 53% of the wall clock in the recording this was built against -- so wall
    # time and video time are different clocks and neither is worth guessing at.
    # A frame number means the same thing in the video, the depth file and the
    # telemetry.
    p.add_argument("--from-frame", dest="f_from", type=int, default=None,
                   help="only score from this frame on")
    p.add_argument("--to-frame", dest="f_to", type=int, default=None,
                   help="only score up to this frame. Use these to score one "
                        "stretch at a time when the part was turned over partway "
                        "through a recording")
    p.add_argument("--rolls", type=int, default=6,
                   help="rolls tried per hypothesis; both parts are C6")
    p.add_argument("--limit", type=int, default=400,
                   help="frames to score, 0 for all")
    p.add_argument("--sweep", action="store_true",
                   help="also grid over the flip-check settings")
    args = p.parse_args()

    meta, rows, depth, K = load(args.run)
    cfg = lf.build_parser().parse_args(["--target", args.target])
    lf.resolve_target(cfg)
    mesh = trimesh.load(cfg.mesh, force="mesh")
    r_out = lf.outer_radius(mesh)
    truth_up = args.truth == "up"
    valid = sum(bool(r.get("valid")) for r in rows)
    t = [r["t_capture"] for r in rows]
    print(f"{args.run}\n  {len(rows)} frames, {valid} with a pose, "
          f"{len(depth)} depth frames, target {args.target}, truth {args.truth}\n"
          f"  {len(rows)/30:.1f} s of video (fixed 30 fps) over "
          f"{t[-1]-t[0]:.1f} s of wall clock -- frame numbers are the only "
          f"clock that means one thing")
    if valid == 0:
        raise SystemExit("  no frames carried a pose; nothing to score")

    # sample evenly across the whole run, not the first N frames: a recording
    # is usually one long approach and the first N would be one distance only
    live = [i for i, r in enumerate(rows)
            if r.get("valid") and i < len(depth)
            and (args.f_from is None or i >= args.f_from)
            and (args.f_to is None or i <= args.f_to)]
    if not live:
        raise SystemExit("  no frames in that window carried a pose")
    idx = (live if not args.limit or len(live) <= args.limit else
           [live[j] for j in np.linspace(0, len(live) - 1, args.limit).astype(int)])
    pub, cor, und, n = score(rows, depth, K, mesh, r_out, cfg, meta["depth_scale"],
                             truth_up, args.rolls, None, idx)
    if n == 0:
        raise SystemExit("  no frames scored")
    print(f"\n  as published      {pub:4d}/{n} = {pub/n:5.1%}")
    print(f"  after flip check  {cor:4d}/{n} = {cor/n:5.1%}   "
          f"({und} undecided, left as they were)")

    if not args.sweep:
        return
    print(f"\n  sweep over {n} frames "
          f"(radius / informative mm / ratio -> correct)")
    best = []
    for radius in (0.55, 0.70, 0.85, 1.00):
        for inf in (0.003, 0.005, 0.008, 0.012):
            for ratio in (0.70, 0.80, 0.85, 0.90, 0.95):
                cfg.flip_radius = radius
                cfg.flip_informative, cfg.flip_ratio = inf, ratio
                _, c, u, m = score(rows, depth, K, mesh, r_out, cfg,
                                   meta["depth_scale"], truth_up,
                                   args.rolls, None, idx)
                if m:
                    best.append((c / m, u / m, radius, inf, ratio))
    best.sort(reverse=True)
    for acc, uf, radius, inf, ratio in best[:12]:
        print(f"    {radius:.2f}R  {inf*1000:5.1f}  {ratio:.2f}  ->  "
              f"{acc:5.1%}  ({uf:4.0%} undecided)")


if __name__ == "__main__":
    main()
