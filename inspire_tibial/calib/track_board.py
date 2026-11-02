#!/usr/bin/env python3
"""
Look at the printed board with the wrist D405 and say whether it is good enough
to calibrate against.

This exists so that a bad print, bad lighting or a soft focus is found in ten
seconds of looking at a window, rather than an hour later in the hand-eye
residuals where it is indistinguishable from a mounting error. It only looks.
It records nothing and moves nothing.

What to drive at while watching it: fill a good part of the frame, keep all 24
corners, and keep the reprojection under about half a pixel. Glare on the paper
is the usual culprit -- a semi-gloss sheet under a ceiling light will drop
corners on whichever half is shining.

    python inspire_tibial/calib/track_board.py
    python inspire_tibial/calib/track_board.py --image some_photo.png
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import board as B                                            # noqa: E402

AXIS_M = 0.04


def verdict(ids, reproj, trust_pose=True):
    """
    A blunt readout, so 'is this good enough' is not left to the eye.

    trust_pose=False when the intrinsics were invented rather than read off the
    camera. The reprojection error is then meaningless and must not be judged:
    a plane seen by a real camera is an 8-DOF homography, while PnP with a fixed
    K has 6, so a guessed focal length alone throws several pixels of residual
    at a flawless detection. Reporting that as POOR would be the tool lying
    about the board, which is worse than having no verdict.
    """
    n = 0 if ids is None else len(ids)
    full = (B.SQUARES_X - 1) * (B.SQUARES_Y - 1)
    if reproj is None:
        return "NO BOARD", (60, 60, 230)
    if not trust_pose:
        return (("CORNERS OK", (80, 220, 80)) if n >= full - 2
                else ("CORNERS LOW", (60, 200, 230)))
    if n >= full - 2 and reproj < 0.5:
        return "GOOD", (80, 220, 80)
    if n >= 12 and reproj < 1.0:
        return "MARGINAL", (60, 200, 230)
    return "POOR", (60, 60, 230)


def annotate(bgr, K, dist, fps=None, trust_pose=True):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    T, corners, ids, reproj = B.detect(gray, K, dist)
    out = bgr.copy()
    if corners is not None and len(corners):
        cv2.aruco.drawDetectedCornersCharuco(out, corners, ids, (0, 255, 0))
    tag, colour = verdict(ids, reproj, trust_pose)
    lines = [f"{tag}   corners {0 if ids is None else len(ids)}"
             f"/{(B.SQUARES_X-1)*(B.SQUARES_Y-1)}"]
    if T is not None:
        rvec = cv2.Rodrigues(T[:3, :3])[0]
        cv2.drawFrameAxes(out, K, dist, rvec, T[:3, 3], length=AXIS_M, thickness=2)
        tilt = float(np.degrees(np.arccos(np.clip(abs(T[2, 2]), -1, 1))))
        lines.append(f"dist {np.linalg.norm(T[:3,3])*1000:6.1f} mm   "
                     f"tilt {tilt:4.1f} deg   reproj {reproj:.3f} px")
    if fps is not None:
        lines.append(f"{fps:4.1f} fps")
    for i, text in enumerate(lines):
        y = 30 + 26 * i
        for c, th in (((0, 0, 0), 4), (colour if i == 0 else (235, 235, 235), 1)):
            cv2.putText(out, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, c, th,
                        cv2.LINE_AA)
    return out, T, ids, reproj


def from_image(path, K=None):
    bgr = cv2.imread(path)
    if bgr is None:
        sys.exit(f"cannot read {path}")
    h, w = bgr.shape[:2]
    trust = K is not None
    if K is None:
        f = 1.2 * max(w, h)
        K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])
    out, T, ids, reproj = annotate(bgr, K, np.zeros(5), trust_pose=trust)
    print(B.describe())
    print(f"corners {0 if ids is None else len(ids)}"
          f"/{(B.SQUARES_X-1)*(B.SQUARES_Y-1)}   "
          f"verdict {verdict(ids, reproj, trust)[0]}")
    if trust:
        print(f"reproj {'n/a' if reproj is None else f'{reproj:.3f} px'}"
              + (f",  distance {np.linalg.norm(T[:3,3])*1000:.1f} mm"
                 if T is not None else ""))
    else:
        print(f"reproj {'n/a' if reproj is None else f'{reproj:.3f} px'} "
              f"-- NOT meaningful, no intrinsics given; pass --fx/--fy/--cx/--cy "
              f"to judge pose quality from a file")
    cv2.imwrite("/tmp/track_board_check.png", out)
    print("wrote /tmp/track_board_check.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", help="check a saved photo instead of the camera")
    ap.add_argument("--width", type=int, default=848)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    for k in ("fx", "fy", "cx", "cy"):
        ap.add_argument(f"--{k}", type=float,
                        help="intrinsics for --image, so the pose can be trusted")
    args = ap.parse_args()

    if args.image:
        K = None
        if all(getattr(args, k) is not None for k in ("fx", "fy", "cx", "cy")):
            K = np.array([[args.fx, 0, args.cx], [0, args.fy, args.cy], [0, 0, 1.0]])
        return from_image(args.image, K)

    import pyrealsense2 as rs
    print(B.describe())
    print("connecting to the D405 ...")
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8,
                      args.fps)
    profile = pipe.start(cfg)
    try:
        intr = (profile.get_stream(rs.stream.color).as_video_stream_profile()
                .get_intrinsics())
        K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.0]])
        dist = np.array(intr.coeffs, float)
        print(f"intrinsics fx {intr.fx:.1f} fy {intr.fy:.1f} "
              f"ppx {intr.ppx:.1f} ppy {intr.ppy:.1f}")
        print("q or ESC to quit")
        while True:
            t0 = time.perf_counter()
            frames = pipe.wait_for_frames()
            cf = frames.get_color_frame()
            if not cf:
                continue
            bgr = np.asanyarray(cf.get_data())
            out, _, _, _ = annotate(bgr, K, dist, 1.0 / (time.perf_counter() - t0))
            cv2.imshow("board check (q to quit)", out)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        pipe.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
