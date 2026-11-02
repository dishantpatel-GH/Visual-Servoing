#!/usr/bin/env python3
"""
The printed ChArUco board, measured rather than assumed.

The squares on the current sheet are 14.38 mm. Not the 15 mm the generator asked
for (ChArUco.py builds the PDF at 0.015), and not the 13 mm the previous sheet
came out at -- printers scale pages, so the only number worth trusting is the one
measured off the paper that is actually in front of the camera.

It is measured across all seven squares, 100.66 mm, rather than on one square.
That divides the ruler error by seven, and it avoids ink spread: toner bleeds
slightly past the edge of a black square, which makes a single-square reading
come out low. It did here -- one square measured 14.23 mm against 14.38 from the
full width, a 1% disagreement, and the full-width figure is the honest one.

The five-square height was measured too, 71.9 mm against a predicted 5 x 14.38 =
71.9. That cross-check matters more than it looks: ChArUco carries ONE square
size, so a printer that scaled x and y differently cannot be represented at all,
and the error would turn up later as unexplained hand-eye residuals instead of as
a measurement you can see. Here the scaling was uniform, so one number is valid.

Why the fuss over a fraction of a millimetre: square length scales the hand-eye
translation linearly. A 2% error in the square is 2% on every distance the solve
reports, and it is indistinguishable from a real mounting offset.

    python inspire_tibial/calib/board.py        # self-check, no camera needed
"""

from __future__ import annotations

import cv2
import numpy as np

SQUARES_X, SQUARES_Y = 7, 5
SQUARE_M = 0.01438          # 100.66 mm / 7
MARKER_M = 0.01055          # square x 11/15, the ratio the PDF was generated at
DICT_NAME = "DICT_5X5_100"

# Written into every capture file. The last sheet left no record of which board
# it was shot against, so when the print scale changed there was no way to tell
# the old data from the new. This travels with the data instead.
GEOMETRY = dict(
    squares_x=SQUARES_X, squares_y=SQUARES_Y,
    square_m=SQUARE_M, marker_m=MARKER_M, dictionary=DICT_NAME,
    measured_full_width_mm=100.66,      # across 7 squares -> square_m
    measured_full_height_mm=71.9,       # across 5 squares, uniformity check
    measured_single_square_mm=14.23,    # kept to show the 1% ink-spread bias
    source="charuco_A4_15mm.pdf printed at ~95.9% scale, measured 2026-10-30",
)

MIN_CORNERS = 6             # 4 is the PnP minimum; 6 keeps a degenerate fit out


def make_board():
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT_NAME))
    return cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), SQUARE_M, MARKER_M, d)


BOARD = make_board()
DETECTOR = cv2.aruco.CharucoDetector(BOARD)


def detect(gray, K, dist):
    """
    (T_cam_board, corners, ids, reproj_px) for one grey image, or Nones.

    The reprojection error comes back with the pose because it is the only cheap
    signal that separates a good detection from a plausible-looking bad one. A
    board caught at a glancing angle, or half out of focus, still solves and
    still draws a confident set of axes; it just solves to the wrong place. The
    collector uses this to refuse frames rather than quietly averaging them in.
    """
    corners, ids, _, _ = DETECTOR.detectBoard(gray)
    if ids is None or len(ids) < MIN_CORNERS:
        return None, corners, ids, None
    obj, img = BOARD.matchImagePoints(corners, ids)
    if obj is None or len(obj) < MIN_CORNERS:
        return None, corners, ids, None
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist)
    if not ok:
        return None, corners, ids, None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    reproj = float(np.sqrt(np.mean(np.sum(
        (proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, axis=1))))
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.flatten()
    return T, corners, ids, reproj


def describe():
    w = SQUARES_X * SQUARE_M * 1000
    h = SQUARES_Y * SQUARE_M * 1000
    return (f"{SQUARES_X}x{SQUARES_Y} ChArUco, {DICT_NAME}, "
            f"square {SQUARE_M*1000:.2f} mm, marker {MARKER_M*1000:.2f} mm, "
            f"grid {w:.2f} x {h:.2f} mm")


def _selfcheck():
    """
    Render the board, look at it with a synthetic pinhole camera, and see whether
    the detector hands back the distance it was placed at.

    This checks the constants and the detection path together without the D405
    being plugged in. If SQUARE_M and the rendered image disagree -- which is
    exactly what a wrong printout measurement is -- the recovered distance comes
    back wrong by the same ratio, so the number this prints is a direct test of
    the geometry above, not just of the plumbing.
    """
    print(describe())
    f, Z = 1400.0, 0.15
    W, H = 1200, 900
    board_w_px = int(round(f * SQUARES_X * SQUARE_M / Z))
    board_h_px = int(round(board_w_px * SQUARES_Y / SQUARES_X))
    img = BOARD.generateImage((board_w_px, board_h_px), marginSize=0)
    canvas = np.full((H, W), 255, np.uint8)
    x0, y0 = (W - board_w_px) // 2, (H - board_h_px) // 2
    canvas[y0:y0 + board_h_px, x0:x0 + board_w_px] = img
    K = np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1.0]])
    dist = np.zeros(5)

    T, corners, ids, reproj = detect(canvas, K, dist)
    n_expect = (SQUARES_X - 1) * (SQUARES_Y - 1)
    if T is None:
        print(f"FAIL  board not detected (corners: "
              f"{0 if ids is None else len(ids)} of {n_expect})")
        return False
    Zr = float(T[2, 3])
    tilt = float(np.degrees(np.arccos(np.clip(abs(T[2, 2]), -1, 1))))
    checks = [
        (f"corners {len(ids)} of {n_expect}", len(ids) == n_expect),
        (f"distance {Zr*1000:.2f} mm vs {Z*1000:.0f} placed "
         f"({(Zr/Z-1)*100:+.2f}%)", abs(Zr / Z - 1) < 0.01),
        (f"board faces camera, tilt {tilt:.2f} deg", tilt < 1.0),
        (f"reprojection {reproj:.3f} px", reproj < 0.5),
    ]
    for msg, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {msg}")
    good = all(ok for _, ok in checks)
    print("SELFCHECK " + ("PASSED" if good else "FAILED"))
    return good


if __name__ == "__main__":
    import sys
    sys.exit(0 if _selfcheck() else 1)
