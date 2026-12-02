#!/usr/bin/env python3
"""
FoundationPose tracker for the flat box: white cardboard, 28.5 x 26.4 x 9.5 cm.

The whole pipeline is fp_realsense_box.py's -- the 38.5 x 24.5 x 21 cm box's,
where every step is documented: finding the box (by depth on a table, or
--yolo), registration from box_hypotheses, the checks that the pose is on the
box (outline relief, YOLO mask overlap, the white test), the axes labelled
against the first registration (switching only after 180 deg turns),
occlusion tolerance, --replay, the ZMQ payload. Only the box: the table's
edges are not looked for and the payload has no "table". This file gives it
the flat box instead:

    the asset    perception/assets/flat_box_285x264x95.ply (+ _symmetry_tfs.npy,
                 the 4 rotations of a box), from perception/make_box_assets.py
                 --dims 0.285 0.264 0.095 --bulge 0.002 --rgb 136 130 127.
                 Origin at the centre; +X along the 28.5 cm side, +Y along the
                 26.4 cm side, +Z through the big (28.5 x 26.4) faces.
    the model    perception/assets/flat_box_yolo26n_seg.pt (--yolo), from
                 perception/train_flat_box_yolo.py
    replays      data/replays/flat_box_<recording>/

    python fp_realsense_flat_box.py --yolo                          # live (D405/D435 over USB)
    python fp_realsense_flat_box.py --yolo --zmq tcp://192.168.123.164:5555   # the head camera
    python fp_realsense_flat_box.py --yolo --replay ../../data/captures/box_20261117/session_20261117_145244
    python fp_realsense_flat_box.py --selftest

Measured on the 2026-11-17 captures (data/captures/box_20261117/, head
camera), the box segmented and its height and top face measured on the desk
plane by depth, in 70 frames of 145244:

    lying on a big face    9.3 cm tall, top face 28.3-29.0 x 25.6-25.9 cm
    on its long edge       26.3 cm tall, top face 28.0-28.4 x 8.5-8.9 cm
    on its short edge      28.3 cm tall, top face 25.8-26.2 x 8.9-9.5 cm

so the dimensions given are right (unlike the old box's, where 29 cm was
38.5). The big faces bulge ~2 mm at the centre, the narrow ones are flat
(0.3 mm). Colour: RGB (136, 130, 127) on the desk -- (176, 172, 167) in the
brighter flight-case room, (92, 88, 78) in the sunlit floor's shadows.

The two long sides differ by only 2.1 cm (28.5 vs 26.4), so a pose turned
90 deg about Z -- the long sides swapped -- fits the outline and nearly all of
the depth too, and FoundationPose can return it: on 145244 a re-registration
on YOLO's mask while a hand stood the box up came back so, and was tracked so
for 380 frames. The box runner now checks every registration, and every
--verify-every tracked frames, against the pose turned (--turn-check, on by
itself for a box this square; turned_better): on depth alone the swapped
pose fits 0.2-0.7 mm worse, every time. With it, X lies along the long side
in all 427 poses lying flat on 145244 whose top face could be measured
(46 swapped before), 29 of 31 on 145741, 57 of 59 on 145920.

YOLO (perception/train_flat_box_yolo.py): trained on the three captures and
the 38.5 cm box's ten recordings, which the two indoor captures alone did not
generalise without -- tested on the sunlit floor with it held out, the box was
found in 96.5% of frames against 90% (and 38% for the old box's model), and
false alarms on images without it fell from 236 to 85 of 336. Those that
remain (a big curved white surface, sunlit floor seen in a window) spread far
wider in 3D than the box can; every instance is tried and those are skipped
(--yolo-max-spread).

Replayed with --yolo (scripts/eval_flat_box_replay.py, against the SAM2
labels): a pose in 99% of the frames with the box in view on the desk (outline
IoU with the label median 0.93), 94% on the flight case (0.90), never
misplaced, never with no box in view. Beyond ~1.1 m the depth error of the
head camera outgrows the 1.5 cm tolerance (21 mm at 1.35 m in the sun), so the
tolerance grows with z^2 there (--depth-tol-z2).

The table's edges are not looked for: only the box.

Partly in view (2026-11-27 head-camera session, data/captures/box_20261127/):
close to the head camera the box runs off the image edge in most frames. The
11-18 model found it there in 24.5% of the held-out frames cut by the edge;
fine-tuned on the session's SAM2 labels (train_flat_box_yolo.py, frames from
2650 held out), in 100%. With that model and the box runner's completed
centres (complete_centres), the replay gave a pose in 99% of the frames with
the box in view (79% before), 100% of the held-out stretch (53%), never
misplaced, never with no box in view, X on the long side in all 284 poses
lying flat whose top face could be read. The 11-17 captures as before: 99%
on the desk, 94% on the flight case, 63% on the sunlit floor (64%), never
misplaced. Real frames cropped to a share of the box in frame register right
but for at most one per side at 50% and 40%; at 30%, 11 of 13 from below,
15 of 16 from the left, 11 of 11 from the right, the wrong ones the long
sides swapped, 12-26 mm off (the table in fp_realsense_box.py's
docstring); below that the pose can be 12-16 cm off,
so the box must be 30% in frame (--min-in-frame 0.3, the box runner's 0.35).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp_realsense_box as B  # noqa: E402

B.DEFAULT_MESH = f"{B.ROOT}/perception/assets/flat_box_285x264x95.ply"
B.DEFAULT_SYMS = f"{B.ROOT}/perception/assets/flat_box_285x264x95_symmetry_tfs.npy"
B.DEFAULT_YOLO = f"{B.ROOT}/perception/assets/flat_box_yolo26n_seg.pt"
B.DIMS = np.array([0.285, 0.264, 0.095])          # nominal, without the 2 mm bulge
B.REPLAY_NAME = "flat_box"
B.__doc__ = __doc__

_box_parser = B.build_parser


def build_parser():
    """The box runner's parser, with the flat box's defaults where they differ."""
    import argparse
    p = _box_parser()
    # Only the box: the table's edges are not looked for, and the payload has no
    # "table" (the box runner's --no-table).
    p.set_defaults(no_table=True,
                   # registered right down to 30% in frame; at 20% 4 of 13 were 12-16 cm off
                   # (scripts/eval_flat_box_cutoff.py)
                   min_in_frame=0.3)
    for a in p._actions:
        if a.dest == "mesh":
            a.help = "flat box mesh, metres, vertex colours (perception/make_box_assets.py)"
        elif a.dest == "no_table" or a.dest.startswith("table_") or a.dest == "floor_below_camera":
            a.help = argparse.SUPPRESS
    p._action_groups = [g for g in p._action_groups if not g.title.startswith("box: the table")]
    return p


B.build_parser = build_parser

if __name__ == "__main__":
    B.main()
