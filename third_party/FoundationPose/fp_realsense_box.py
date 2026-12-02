#!/usr/bin/env python3
"""
FoundationPose tracker for the white cardboard box (38.5 x 24.5 x 21 cm).

Same architecture as fp_realsense_direct.py (the cube runner), whose generic
pieces this imports: the box Shape and pose gates (assess_pose), the axis
canonicalisation (canonicalise), the ZMQ payload schema and the Recorder.
What it knows about the box:

    the part   a white corrugated box, 38.5 x 24.5 x 21 cm -- measured on the
               recordings; 29 x 24.5 x 21 was given, but the long side read
               37.3-39.0 cm in every frame (perception/make_box_assets.py).
               Its taped flap faces bulge ~5 mm, which the mesh models.
    the asset  perception/assets/box_385x245x210.ply, origin at the centre,
               +X along the long side, +Y the short side, +Z the height (out
               of the flaps). A box has 4 rotational symmetries (D2), declared
               to FoundationPose.

Nothing is published that is not the box
----------------------------------------
A pose is published (valid) only when, in that frame,
  - the cube's gates pass: the depth fits a 38.5 x 24.5 x 21 cm box where the
    box is seen (support), it is not mostly see-through or buried, it stands
    proud of its surroundings (relief) and it looks white;
  - its outline stands out from what is behind it (outline_relief): beyond a
    real box's edge the table falls away; beyond the face of a pose lying in
    the table, the table carries on. This was the missing check. In session
    143534 a pose sunk into the bare table -- its depth fitting (it was the
    table), as white as the box -- was published for 580 frames: while the
    box was out of the frame but for a corner (542-574; wholly out at
    558-563) and on long after it came back;
  - at registration, it lies on the box the detector found (mask_agreement).
Every --verify-every frames while tracking the detector runs again, and a box
it finds away from the track is registered and, if that passes, replaces
the track. A frame whose pose fails as wrong puts the tracker back on the
last good pose. Nothing is drawn on the display that is not published.

Detection: depth, because colour cannot
---------------------------------------
The box and the table measure the same colour, RGB (132, 132, 135) against
(136, 137, 135). What separates them is that the box stands 21-38 cm proud of
the table. detect_box() fits the table (the biggest plane that can be one --
table_like: its normal points up the image, not sideways; the 2nd or 3rd
plane when the box's own face is bigger), takes what stands 3-45 cm above it,
and keeps the biggest piece whose top is as high as one of the box's sides,
and which is light and unsaturated. The height also says which side is up.
Without table_like, a box side or the table's edge taken as the table made
the floor, cables or a hand "21 cm tall" in 6 of 1116 frames checked; with
it, none of the 1068 detections there is off the box.

Or with YOLO (--yolo, optional) -- for a box that is not on a table
---------------------------------------------------------------------
The depth detector needs a table under the box. On the 2026-10-28 clips -- the
box on an office chair, on the floor, on flight cases, carried -- it found it
in 0-49% of the frames, and the pose it then published was half off the box
for 100 frames. --yolo finds the box with a YOLO26n segmentation model
instead (perception/assets/box_yolo26n_seg.pt, trained by
perception/train_box_yolo.py on all ten recordings; masks are what is SEEN of
the box) and checks every pose against it:

  - searching: YOLO's mask is the detection; the table, if one is in view,
    still gives "up" and registration's hypotheses (FoundationPose's own grid
    when the box is not resting on it, ~1.5 s);
  - every --yolo-every (2) frames, and at registration: the pose's outline,
    less what is in front of the box, must overlap YOLO's mask by IoU
    --yolo-min-iou (0.75; correct poses scored 0.80-0.99, misplaced ones
    0.62-0.69 -- yolo_iou). Below it the pose is not published, and the box is
    registered again on the mask; the new pose replaces the old if it passes;
  - the white test is off (--yolo-keep-white to keep it): in shade the box
    measured 6-48% "white" and the test kept dropping the pose. YOLO's mask is
    the appearance test.

Every depth check still applies, so a YOLO mistake can cost a registration,
not publish a pose. Needs `pip install ultralytics` (8.4+, for YOLO26); without
--yolo nothing imports it.

Run with a model that had not seen those clips' scene where marked (held out),
scored against SAM2 masks (scripts/eval_box_clips.py):

    clip      where the box is            live, no YOLO          --yolo
    145312    table, office chair, floor  49%, 59 misplaced      97%, 0 misplaced
    145717    on a flight case            0%                     99%, 0 misplaced
    145832    flight cases, carried       0%                     100%, 0 misplaced
    145530    sunlit floor (held out)     10%, 18 misplaced      15%, 0 misplaced

(% = frames with the box in view that got a pose; "misplaced" = IoU with the
SAM2 mask under 0.7.) On 145530 YOLO found the box in 1203 frames, but in
direct sun the camera's depth hardly shows it -- the floor reads through it --
so FoundationPose cannot fit it and the checks refuse the pose. That is the
camera's limit, not the detector's.

Registration: from geometry, ~10 hypotheses like the cube
---------------------------------------------------------
A box resting on a table has one axis along the table's normal, and the
height above the table says which (21, 24.5 or 38.5 cm). The top face's
outline in the table plane gives the yaw. box_hypotheses() builds those
rotations directly -- a dozen at most, against FoundationPose's 252 -- and
the centre from the top face; FoundationPose refines and scores them, in
0.2-0.5 s. With nothing to build them from (the top face hidden), its own
grid is used.

Half of it out of view: close to the head camera the box often runs off the
image edge. Each hypothesis then starts at its own centre, completed from the
part of the top face in view (complete_centres): along each side, an end of
the face at the image edge is the image's, the other end is the box's, and
the centre is half the box's length from that one (register_poses: the same
refine and score, one starting pose each). FoundationPose's own guess -- the
middle of what is seen -- is half the box's length off for a box half in
view (77 mm for the flat box, 127 mm for this one, synthetic, 42-44% in
frame; completed: 1 mm). The turn comes from the face's own edges then, not
minAreaRect, which squares up to the cut (edge_yaw). --no-complete for the
old way. A box lying flat on something raised (a block, a lid) stands taller
above the table than any of its sides; the top face is then flat and fits one
of its faces (raised_axis), and the centre is half the box below the top.

What stays wrong with little of the box in view is the flat box with its long
sides swapped (2.1 cm apart): the top face seen then fits both. A top face
seen wider than the side the pose puts across it refuses the registration
(top_face_too_wide, face_overhang, --face-tol) -- only where that face is
read right: the box resting on it, the pose lying on it, and the face no
bigger than the box's (in direct sun the depth on the box is noise). Refining
both turns and keeping the better depth fit made it worse (11 of 22 wrong cut
from the left), so it is a check, not a choice. On 24 real frames of the flat
box cropped to a share in frame (scripts/eval_flat_box_cutoff.py, the flat
box's --min-in-frame 0.3), poses accepted and how many of them wrong (over
20 mm or 10 deg off the whole frame's registration):

    in frame       50%       40%       30%       20%
    from below   1 of 23   1 of 23   2 of 13   3 of 3
    from left    1 of 23   1 of 22   1 of 16   0 of 0
    from right   0 of 19   0 of 17   0 of 11   0 of 0

every wrong one down to 30% a long-side swap 12-26 mm off. At 20% from below
the pose was 12-16 cm off -- placed so that over 30% of it seems in frame,
which is why the in-frame limit does not catch it. While tracking, the swap
check (turned_better) runs again every --verify-every frames as more of the
box comes into view.

Occlusion
---------
Pixels with something in front of the box -- a hand, the gripper -- count
neither for nor against the pose, in every check, so up to --max-occluded
(85%) of it may be hidden. When FoundationPose is pulled off the box anyway,
the last good pose is checked against the frame and published if it still
fits. With a synthetic arm 15 cm in front of the box sweeping across it on
two recordings, the pose was published in every tracked frame with up to
65-68% of the box covered, within 1-8 mm and 2.3 deg (p95) of the unoccluded
run's; at 82-85% covered it was dropped -- the thin strips left could no
longer confirm it -- and registered again once the arm uncovered the box.

The published axes
------------------
Of the box's 4 equivalent labellings, the first registration publishes the
one nearest +Z up, +X to the camera's right, with the vertical axis pointing
UP when the box lies on a side. From then on the axes stay on the box until
it has turned 135 deg from that first pose, and then take the other
labelling (label_axes): turning the box 90 deg turns the axes with it;
turning it 180 deg -- after which a box looks the same -- brings back the
first axes, as a cube's do after 90 deg. Rolled onto another face, the box's
vertical axis may therefore point down, until it is rolled on round. Session
143717 (the box picked up and turned over by hand ~10 times): 2 switches,
both while it was turned ~180 deg; the camera-referenced rule switched 7 times, and published
-Y and -X up when the box lay on its side.

"Up" (the payload's up_cam) is the table's normal, measured every
--plane-every frames from the whole frame with the box left out (scene_up),
or from the plane the box rests on when no table is in view (table_under),
and held fixed in between -- never carried with the box, which a hand may be
turning.

The table and its edges (the payload's "table")
------------------------------------------------
How close can the robot come to the table the box stands on? From the depth
and the box's pose -- no model to train: what makes an edge is geometric.

  - The table: the plane the box's lowest face lies in, refined on the depth
    around the box (table_edges). Not the floor: a surface --floor-below-camera
    (1.07 m) or more below the camera is the floor, and gets no table.
  - Its edges: where the table's outermost pixels meet a drop -- the line of
    sight past the edge falling to the floor, at least --table-drop (20 cm)
    below, across the band with no depth the D435 leaves at an edge (up to
    14 px). Where the table meets something above it (the box, cables, a
    hand) it is only hidden, and no edge is drawn. Straight lines are fitted
    in the table plane; each must run 10 cm, be covered along 60% of its
    length and have the table on one side and the drop on the other.
  - Kept on the table (TableMemory): measured every --table-every (5)
    frames, and carried every frame by how the camera moved -- by the box's
    pose while the box stands still (drift-free), by the scene around it
    (optical flow + PnP) while it is moved. So an edge stays where the table
    is when the box is pushed, lifted or turned, and stays known out of view
    -- the near edge too, after it has left the view as the robot walks up.
    Forgotten when the box is put on the floor, or lifted with no scene to
    go by. Published only while the latest check found the box standing on
    the table.

payload["table"] (camera frame, metres; null when there is no table; absent with
--no-table):
    plane         [nx, ny, nz, d]: n . X + d = 0, n up; d = the camera's height
                  above the table
    edges         per edge: p0, p1 (its ends, on the plane), outward (unit,
                  in the plane, off the table), dist (from the camera's foot on
                  the table plane to the edge's line; + when the camera is off
                  the table past it), dist_edge (to the nearest point of the
                  edge), seen (measured in the latest check, else held), hits
    nearest_edge  the smallest dist_edge
    carried_by    "box" (it stood still since the last check), "scene" (it was
                  moved), "box?" (too little scene texture to tell)
The display draws edges seen now in red, held ones in orange, labelled
"dist / dist_edge".

On the recordings (2026-11-02; scripts/eval_box_table_edges.py and
scripts/check_box_table_edges_follow.py), the box on the white table
(2026-10-27, and the first 480 frames of clip 145312): the table and at least
one edge were published in 96-99% of the frames with a pose (99% in 143717,
where the box is picked up and turned; 96% in 145312). An edge lies 0-5 mm
inside the table edge seen in the colour image (median; p10-p90 -11..+11 px).
Against the scene (measured apart, from ORB features) an edge moved 1.3-1.8 mm
from frame to frame (median; p95 under 6.5 mm, over 1 cm in under 1.5% of
readings); while the box was moved over 1.5 cm by hand, the edges went with it
in 1-2% of readings (28% before they were carried every frame). With the box
on the floor -- 145312 from frame 1300, the sunlit 145530 -- no table in any
frame. A chair seat and flight-case tops are raised surfaces too, and get
edges where a drop is seen (15-33% of the frames). ~8 ms a frame: 19.7 fps
against 23.3 without (--no-table), 143717. It takes tables to be
rectangular, and an edge it has never seen (one that never had a drop beside
it in view) it cannot know.

Replayed on all six recordings (19 fps including reading and writing): a pose
published in 99.4-99.9% of the frames of five of them; in 143534 in 96% --
none from 504 to 589, while under 35% of the box was in view: sliding out of
the frame, a corner only (542-574), nothing of it (558-563). None off the box.

Camera: the recordings come from the robot's head camera (a D435i, depth in
mm, aligned to colour) via its ZMQ broadcaster, and were saved WITHOUT
intrinsics. The focal length was recovered from them -- the table and the
box faces must be square to each other -- as 617 px (frames: 613-624); the
principal point is assumed central. --K overrides it. Live sources carry
their own intrinsics.

    python fp_realsense_box.py --replay data/captures/box_20261027/session_20261027_143534
    python fp_realsense_box.py --replay <session> --detect-only    # CPU, no FoundationPose
    python fp_realsense_box.py --zmq tcp://192.168.123.164:5555    # the head camera, live
    python fp_realsense_box.py                                     # a RealSense on USB
    python fp_realsense_box.py --zmq tcp://192.168.123.164:5555 --yolo   # find it with YOLO
    python fp_realsense_box.py --selftest                          # no camera, no GPU

--replay writes display.mp4 and telemetry.jsonl to data/replays/box_<session>/
and shows them as it goes (--no-gui to only write). It reads this capture
format (color/*.jpg, depth/*.png in mm, frames.csv, meta.json) and the
runners' own --record-raw folders. Keys: 'n' re-register, 'r' record,
space pause (replay), 'q' quit.
"""

import glob
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp_realsense_direct as fp
from fp_realsense_direct import (ROOT, make_T, reference_frame, canonicalise, load_symmetries,
                                 box_shape, assess_pose, draw_3d_bounding_box,
                                 draw_projected_axes, put, Recorder)
# Overwrites FoundationPose's pose_last (undoing its mesh centring).
from fp_realsense_liner_fixture import apply_pose

DEFAULT_MESH = f"{ROOT}/perception/assets/box_385x245x210.ply"
DEFAULT_SYMS = f"{ROOT}/perception/assets/box_385x245x210_symmetry_tfs.npy"
DEFAULT_YOLO = f"{ROOT}/perception/assets/box_yolo26n_seg.pt"
DIMS = np.array([0.385, 0.245, 0.21])          # nominal, without the flap bulge
REPLAY_NAME = "box"                             # --replay writes data/replays/<this>_<recording>
# The head camera's colour intrinsics at 848x480, recovered from the box
# recordings (see the module docstring); only used when a source has none.
HEAD_K = (617.0, 617.0, 424.0, 240.0)


def K_from(fx, fy, cx, cy):
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


# ==============================================================================
# Frame sources: RealSense on USB, the robot's ZMQ broadcaster, a recording
# ==============================================================================

class Frame:
    __slots__ = ("bgr", "depth_m", "depth_u16", "K", "t_capture", "index", "depth_scale")

    def __init__(self, bgr, depth_m, K, t_capture, index=-1, depth_u16=None, depth_scale=0.001):
        self.bgr, self.depth_m, self.K, self.t_capture = bgr, depth_m, K, t_capture
        self.index, self.depth_scale = index, depth_scale
        self.depth_u16 = depth_u16 if depth_u16 is not None else np.round(
            depth_m / depth_scale).clip(0, 65535).astype(np.uint16)


class RealSenseSource:
    """A RealSense on this machine's USB, colour + aligned depth at 848x480."""

    def __init__(self, fps=30):
        import pyrealsense2 as rs
        self.rs = rs
        self.pipeline, config = rs.pipeline(), rs.config()
        config.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, fps)
        config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, fps)
        profile = self.pipeline.start(config)
        self.align = rs.align(rs.stream.color)
        self.scale = profile.get_device().first_depth_sensor().get_depth_scale()
        self.name = "RealSense (USB)"

    def read(self):
        rs = self.rs
        while True:
            fr = self.align.process(self.pipeline.wait_for_frames())
            c, d = fr.get_color_frame(), fr.get_depth_frame()
            if c and d:
                break
        t = time.time()
        try:
            if c.get_frame_timestamp_domain() in (rs.timestamp_domain.global_time,
                                                  rs.timestamp_domain.system_time):
                t = c.get_timestamp() / 1000.0
        except Exception:
            pass
        i = c.profile.as_video_stream_profile().get_intrinsics()
        u16 = np.asanyarray(d.get_data())
        return Frame(np.asanyarray(c.get_data()), u16.astype(np.float32) * self.scale,
                     K_from(i.fx, i.fy, i.ppx, i.ppy), t, depth_u16=u16, depth_scale=self.scale)

    def close(self):
        self.pipeline.stop()


class ZmqSource:
    """
    The robot's camera broadcaster: pickled dicts with 'image' (JPEG; a depth
    colour map may be concatenated on the right, cropped off), 'depth_raw'
    (uint16) and 'intrinsics' {fx, fy, ppx, ppy, depth_scale} -- the protocol
    live_fp_client.py speaks. Unpickling runs code from the sender, so point
    this only at the robot's own broadcaster.
    """

    def __init__(self, addr):
        import zmq
        self.sock = zmq.Context().socket(zmq.SUB)
        self.sock.setsockopt(zmq.CONFLATE, 1)            # newest frame only
        self.sock.setsockopt_string(zmq.SUBSCRIBE, "")
        self.sock.connect(addr)
        self.name = f"ZMQ {addr}"

    def read(self):
        import pickle
        while True:
            msg = pickle.loads(self.sock.recv())
            jpg, d, intr = msg.get("image"), msg.get("depth_raw"), msg.get("intrinsics")
            if jpg is None or d is None or intr is None:
                continue
            bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)[:, :d.shape[1]]
            scale = float(intr.get("depth_scale", 0.001))
            u16 = np.asarray(d, np.uint16)
            return Frame(bgr, u16.astype(np.float32) * scale,
                         K_from(intr["fx"], intr["fy"], intr["ppx"], intr["ppy"]),
                         time.time(), depth_u16=u16, depth_scale=scale)

    def close(self):
        self.sock.close()


class Replay:
    """
    A recording, frame by frame. Two layouts:
      capture   color/*.jpg + depth/*.png (16-bit, mm) + frames.csv + meta.json,
                as data/captures/box_20261027/ -- no intrinsics in it, so
                --K or HEAD_K
      raw       colour.mp4 + depth_u16.raw + meta.json (with K, depth_scale), a
                runner's --record-raw
    """

    def __init__(self, path, K=None, start=0, stop=None, every=1):
        self.path = path.rstrip("/")
        meta = json.load(open(os.path.join(self.path, "meta.json")))
        self.W, self.H = int(meta.get("width", 848)), int(meta.get("height", 480))
        if os.path.isdir(os.path.join(self.path, "color")):
            self.kind = "capture"
            self.colour = sorted(glob.glob(os.path.join(self.path, "color", "*.jpg")))
            self.n = len(self.colour)
            self.scale = 0.001
            t = {}
            fcsv = os.path.join(self.path, "frames.csv")
            if os.path.exists(fcsv):
                for line in open(fcsv).read().splitlines()[1:]:
                    p = line.split(",")
                    t[int(p[0])] = float(p[2])
            self.t = t
        else:
            self.kind = "raw"
            self.cap = cv2.VideoCapture(os.path.join(self.path, "colour.mp4"))
            self.scale = float(meta["depth_scale"])
            self.depth = np.memmap(os.path.join(self.path, "depth_u16.raw"), np.uint16,
                                   "r").reshape(-1, self.H, self.W)
            self.n = min(len(self.depth), int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if K is not None:
            self.K, self.K_src = K_from(*K), "--K"
        elif meta.get("K") is not None:
            self.K, self.K_src = np.asarray(meta["K"], float), "the recording"
        elif meta.get("intrinsics"):
            i = meta["intrinsics"]
            self.K, self.K_src = K_from(i["fx"], i["fy"], i["ppx"], i["ppy"]), "the recording"
        elif any(os.path.exists(c) for c in self._camera_json()):
            # newer captures (2026-11-27 on) keep the colour intrinsics in a
            # camera.json next to their sessions
            c = json.load(open(next(c for c in self._camera_json() if os.path.exists(c))))["K_color"]
            self.K, self.K_src = K_from(c["fx"], c["fy"], c["cx"], c["cy"]), "camera.json"
        else:
            self.K = K_from(*HEAD_K) * [[self.W / 848], [self.H / 480], [1.0]]
            self.K_src = "the head-camera estimate (none in the recording)"
        self.order = list(range(start, self.n if stop is None else min(stop, self.n),
                                max(every, 1)))
        self.pos = 0
        self.name = f"replay {os.path.basename(self.path)}"
        self.fps = float(meta.get("fps", 30.0)) / max(every, 1)

    def _camera_json(self):
        return (os.path.join(self.path, "camera.json"),
                os.path.join(os.path.dirname(self.path), "camera.json"))

    def read(self):
        if self.pos >= len(self.order):
            return None
        i = self.order[self.pos]
        self.pos += 1
        if self.kind == "capture":
            bgr = cv2.imread(self.colour[i])
            u16 = cv2.imread(self.colour[i].replace(os.sep + "color" + os.sep,
                                                    os.sep + "depth" + os.sep)
                             .replace(".jpg", ".png"), cv2.IMREAD_UNCHANGED)
            t = self.t.get(i, i / 30.0)
        else:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            bgr = self.cap.read()[1]
            u16 = np.asarray(self.depth[i])
            t = i / 30.0
        return Frame(bgr, u16.astype(np.float32) * self.scale, self.K, t, index=i,
                     depth_u16=u16, depth_scale=self.scale)

    def close(self):
        if self.kind == "raw":
            self.cap.release()


# ==============================================================================
# The table, and the box standing on it
# ==============================================================================

def back_project(depth_m, K):
    H, W = depth_m.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return np.stack([(u - K[0, 2]) * depth_m / K[0, 0],
                     (v - K[1, 2]) * depth_m / K[1, 1], depth_m], -1)


def iter_planes(P, valid, k=3, step=4, iters=150, tol=0.008, seed=0, n_score=2000):
    """
    Up to k planes, biggest first (sequential RANSAC on every step-th pixel),
    yielded one at a time so a caller that finds what it wants in the first
    stops paying for the rest: (n, d, inlier fraction) with n . X + d = 0 and
    n pointing towards the camera. Hypotheses are scored on a fixed random
    2000 of the points and only the winner on all of them -- 10x faster than
    scoring all 25k (50 -> 5 ms a plane), the same planes. Deterministic (fixed
    seed), so the same frame gives the same answer.
    """
    rng = np.random.default_rng(seed)
    pts = P[::step, ::step][valid[::step, ::step]]
    alive = np.ones(len(pts), bool)
    for _ in range(k):
        idx = np.flatnonzero(alive)
        if len(idx) < 300:
            return
        Q = pts[idx]
        S = Q[rng.choice(len(Q), min(n_score, len(Q)), replace=False)]
        tri = Q[rng.integers(0, len(Q), (iters, 3))]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        ln = np.linalg.norm(n, axis=1)
        ok = ln > 1e-9
        n, tri = n[ok] / ln[ok, None], tri[ok]
        dist = np.abs((S[None] - tri[:, :1]) @ n[..., None])[..., 0]   # (iters, n_score)
        best = int(np.argmax((dist < tol).sum(1)))
        inl = np.abs((Q - tri[best, 0]) @ n[best]) < tol
        c = Q[inl].mean(0)
        nn = np.linalg.svd(Q[inl] - c, full_matrices=False)[2][2]
        inl = np.abs((Q - c) @ nn) < tol                 # with the refined plane
        if nn @ c > 0:
            nn = -nn                                    # towards the camera
        yield nn, -float(nn @ c), float(inl.sum()) / len(pts)
        alive[idx[inl]] = False



def top_height(h, lo, hi, bin_m=0.005, keep=0.3):
    """
    Height of the blob's top: the highest well-populated height. A box's top
    face is a big plateau in the height histogram; a hand or a phone held above
    it is a thin scatter. Taking the highest bin with at least `keep` of the
    biggest bin's count reads the box (21.5 cm) where the 95th percentile read
    the hand (34 cm). Seen only from the side, every height up to the top is
    about equally common, and this still lands on the top edge.
    """
    cnt, edges = np.histogram(h, bins=np.arange(lo, hi + bin_m, bin_m))
    cnt = np.convolve(cnt, np.ones(3) / 3, mode="same")
    ok = np.flatnonzero(cnt >= keep * cnt.max())
    return float(edges[ok[-1]] + bin_m / 2) if len(ok) else float(np.percentile(h, 95))


def white_fraction(bgr, mask, s_max, v_min):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return float(((hsv[..., 1] < s_max) & (hsv[..., 2] > v_min))[mask > 0].mean())


def table_like(n, cfg):
    """
    Could a plane with this normal (camera frame, towards the camera) be the
    table? Its normal must point up the image (--table-min-up) and lean less
    than --table-max-lean sideways in it -- the head camera does not roll.
    A wall, the table's front edge or one of the box's own sides, taken as the
    table, made the floor, cables, a hand and a strip of table "21 cm tall":
    6 false detections in 1116 frames of the recordings (every 5th), their
    planes' normals pointing down the image or leaning 62-180 deg in it (the
    box held tilted: 62-74); in the 942 true ones they pointed 0.26-0.81 up it
    and leaned 2-9 deg. With this test: no false detection in those frames.
    """
    if -n[1] < cfg.table_min_up:
        return False
    if np.hypot(n[0], n[1]) > 0.2 and \
            np.degrees(np.arctan2(abs(n[0]), -n[1])) > cfg.table_max_lean:
        return False
    return True


def scene_up(depth_m, K, exclude, cfg):
    """
    The table's normal from the whole frame, the box (`exclude`) left out:
    (n or None, reason). The biggest table_like plane holding --min-table of
    the depth -- the table, or the floor, which is parallel to it.
    """
    valid = (depth_m > cfg.z_min) & (depth_m < cfg.z_max) & ~exclude
    if valid.sum() < 2000:
        return None, "too little depth around the box"
    P = back_project(depth_m, K)
    for n, d, frac in iter_planes(P, valid, k=3, tol=cfg.plane_tol, seed=1):
        if frac < cfg.min_table:
            break
        if table_like(n, cfg):
            return n, "ok"
    return None, "no table in view"


def detect_box(bgr, depth_m, K, dims, cfg):
    """
    SEARCH-stage detector: (mask or None, info). info carries the support
    plane (n, d), the box's top height, which axis is vertical, and the reason
    -- for the candidate that got furthest -- when nothing passed.
    """
    valid = (depth_m > cfg.z_min) & (depth_m < cfg.z_max)
    info = dict(reason="no depth", area=0, top=0.0, axis=-1, white=0.0, plane=None, z=0.0)
    if valid.sum() < 2000:
        return None, info
    P = back_project(depth_m, K)
    best = (-1, 0)
    for n, d, frac in iter_planes(P, valid, k=cfg.planes, tol=cfg.plane_tol):
        if frac < cfg.min_table:
            break
        if not table_like(n, cfg):
            continue
        h = P @ n + d
        raised = ((h > cfg.raise_min) & (h < cfg.raise_max) & valid).astype(np.uint8)
        raised = cv2.morphologyEx(raised, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        k, lab, st, _ = cv2.connectedComponentsWithStats(raised, 8)
        for j in (1 + np.argsort(-st[1:, cv2.CC_STAT_AREA]))[:3]:
            area = int(st[j, cv2.CC_STAT_AREA])
            cand = dict(info, area=area, plane=(n, d))
            if area < cfg.min_area:
                if (0, area) > best:
                    best, info = (0, area), dict(cand, reason=f"too small ({area} px)")
                break
            m = (lab == j)
            top = top_height(h[m], cfg.raise_min, cfg.raise_max)
            ax = int(np.argmin(np.abs(dims - top)))
            cand.update(top=top, axis=ax, z=float(np.median(depth_m[m])))
            if abs(dims[ax] - top) > cfg.top_tol:
                if (1, area) > best:
                    best, info = (1, area), dict(
                        cand, reason=f"stands {top * 100:.0f} cm tall: no side of the box is")
                continue
            cand["white"] = white_fraction(bgr, m, cfg.white_s_max, cfg.white_v_min)
            if cand["white"] < cfg.min_white:
                if (2, area) > best:
                    best, info = (2, area), dict(
                        cand, reason=f"not white ({cand['white']:.0%})")
                continue
            return m.astype(np.uint8) * 255, dict(cand, reason="ok")
    if best == (-1, 0):
        info["reason"] = "nothing stands on a table"
    return None, info


class BoxYolo:
    """
    The box's YOLO segmentation model (perception/train_box_yolo.py, --yolo):
    called on a BGR frame, (mask uint8 0/255 of the most confident box or
    None, its confidence); instances() gives every box it sees, most
    confident first. Needs ultralytics; nothing else here does.
    """

    def __init__(self, path, conf=0.5, imgsz=640):
        from ultralytics import YOLO
        self.model, self.conf, self.imgsz = YOLO(path), conf, imgsz
        self.name = os.path.basename(path)

    def instances(self, bgr):
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        if r.masks is None or not len(r.boxes):
            return []
        out = []
        for k in np.argsort(-r.boxes.conf.cpu().numpy()):
            m = np.zeros(bgr.shape[:2], np.uint8)
            cv2.fillPoly(m, [np.round(r.masks.xy[k]).astype(np.int32)], 255)
            out.append((m, float(r.boxes.conf[k])))
        return out

    def __call__(self, bgr):
        inst = self.instances(bgr)
        return inst[0] if inst else (None, 0.0)


def yolo_instances(yolo, bgr):
    """Every box the model sees, most confident first (a plain callable: its one)."""
    if hasattr(yolo, "instances"):
        return yolo.instances(bgr)
    m, c = yolo(bgr)
    return [] if m is None else [(m, c)]


def mask_spread(mask, depth_m, K, cfg):
    """
    How far the mask's points lie from their middle, in 3D: the 95th
    percentile distance from their median (m), or None without depth. The
    box's points can lie no further apart than its diagonal; on the
    2026-11-17 captures the flat box's masks spread 0.46 diagonals (median),
    96% under 1.0, while the model's false alarms there -- a big curved white
    surface, sunlit floor seen in a window -- spread 2.8 (median), 98% over 1.0
    (1.5: 97% / 79%). The 38.5 cm box's SAM2 masks on the 2026-10-28 clips: 0.43-
    0.49 (median), none over 1.0 -- except in direct sun (145530), 17%, up to
    1.4, where the depth hardly shows the box and registration fails anyway.
    Over the limit only means the search tries the next instance, or the next
    frame.
    """
    sel = (mask > 0) & (depth_m > cfg.z_min) & (depth_m < cfg.z_max)
    if sel.sum() < 100:
        return None
    v, u = np.nonzero(sel)
    z = depth_m[v, u]
    P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
    return float(np.percentile(np.linalg.norm(P - np.median(P, 0), axis=1), 95))


def raised_axis(P, h, top, n, dims, flat_tol=0.008, size_tol=0.04):
    """
    The vertical axis of a box lying flat on something raised (a block, a
    case), whose top is no box side's height above the table: or -1. The
    points near the top (P, h their heights) must be a horizontal face --
    their heights spread under flat_tol (a box held tilted has none) -- and
    the face's outline (minAreaRect in the table plane) must fit the box's
    face across that axis, within size_tol. Of the axes it fits, the one
    with the biggest face: the box lying on its broadest side, which a face
    wider than the box's thinnest side leaves the only choice for the flat
    box.
    """
    sel = h > top - 0.015
    if sel.sum() < 200 or np.std(h[sel]) > flat_tol:
        return -1
    e1 = np.cross(n, [1.0, 0.0, 0.0])
    if np.linalg.norm(e1) < 0.1:
        e1 = np.cross(n, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    (_, (w, l), _) = cv2.minAreaRect(np.stack([P[sel] @ e1, P[sel] @ e2], 1).astype(np.float32))
    big, small = max(w, l), min(w, l)
    fits = []
    for k in range(3):
        a, b = sorted((dims[i] for i in range(3) if i != k), reverse=True)
        if big <= a + size_tol and small <= b + size_tol:
            fits.append((a * b, k))
    return max(fits)[1] if fits else -1


def detect_box_yolo(bgr, depth_m, K, dims, cfg, yolo, pre=None):
    """
    detect_box with the YOLO model finding the box: the same (mask, info).
    The mask is the model's. The table -- for "up" and for registration's
    hypotheses -- is the biggest table_like plane off the mask, and the box's
    top height above it says which axis is vertical. When that height is no
    side of the box (it is held up, or tilted), axis is -1 and registration
    uses FoundationPose's own grid.

    Every box the model sees is tried, most confident first: one without depth,
    or spread wider in 3D than the box can be (--yolo-max-spread, mask_spread),
    gives way to the next -- a false alarm the model is surer of does not hide
    the box. `pre`: the model's output already in hand, a list of (mask, conf)
    or one pair.
    """
    blank = dict(reason="YOLO: no box", area=0, top=0.0, axis=-1, white=0.0, plane=None, z=0.0,
                 conf=0.0, spread=0.0)
    cands = yolo_instances(yolo, bgr) if pre is None else (
        pre if isinstance(pre, list) else ([] if pre[0] is None else [pre]))
    valid = (depth_m > cfg.z_min) & (depth_m < cfg.z_max)
    info, m = blank, None
    for m_k, conf in cands:          # most confident first; the first that can be the box
        info = dict(blank, conf=conf, area=int((m_k > 0).sum()),
                    white=white_fraction(bgr, m_k, cfg.white_s_max, cfg.white_v_min))
        if ((m_k > 0) & valid).sum() < cfg.min_px:
            info["reason"] = f"YOLO box ({conf:.2f}) has no depth"
            continue
        sp = mask_spread(m_k, depth_m, K, cfg)
        info["spread"] = sp or 0.0
        if cfg.yolo_max_spread > 0 and sp is not None and \
                sp > cfg.yolo_max_spread * float(np.linalg.norm(dims)):
            info["reason"] = (f"YOLO box ({conf:.2f}) spreads {sp * 100:.0f} cm, more than "
                              f"the box can")
            continue
        m = m_k
        break
    if m is None:
        return None, info
    sel = (m > 0) & valid
    info["z"] = float(np.median(depth_m[sel]))
    P = back_project(depth_m, K)
    off = valid & ~(cv2.dilate(m, UP_EXCLUDE) > 0)
    for n, d, frac in iter_planes(P, off, k=3, tol=cfg.plane_tol, seed=1):
        if frac < cfg.min_table:
            break
        if table_like(n, cfg):
            info["plane"] = (n, d)
            h = P[sel] @ n + d
            top = top_height(h, cfg.raise_min, cfg.raise_max)
            ax = int(np.argmin(np.abs(dims - top)))
            info["top"] = top
            if abs(dims[ax] - top) <= cfg.top_tol:
                info["axis"] = ax
            else:
                ax = raised_axis(P[sel], h, top, n, dims)
                if ax >= 0:
                    info.update(axis=ax, raised=True)
            break
    info["reason"] = f"ok (YOLO {conf:.2f})"
    return m, info


# ==============================================================================
# Is the pose on the box? Checks the cube's gates do not make
# ==============================================================================

def depth_residual(T, K, depth_m, half, mask):
    """
    How well a box pose explains the depth: the mean of |predicted - measured|
    (each clipped at 3 cm) over the pose's silhouette and `mask` together. A
    pixel the pose covers but something nearer hides (off the mask) is left
    at 0 -- no evidence either way; one the mask covers but the pose misses
    counts the full 3 cm.
    """
    H, W = depth_m.shape
    sel = (mask | silhouette_mask(T, K, half, W, H)) & (depth_m > 0.1)
    v, u = np.nonzero(sel)
    if not len(u):
        return np.inf
    pred = fp.ray_box_depth(K, T, half, u.astype(float), v.astype(float))
    meas = depth_m[v, u]
    r = np.where(np.isfinite(pred), np.abs(pred - meas), 0.03)
    r = np.where(~mask[v, u] & np.isfinite(pred) & (meas < pred - 0.03), 0.0, r)
    return float(np.mean(np.minimum(r, 0.03)))


def turned_better(T, K, depth_m, dims, mask):
    """
    For a box whose two long sides are nearly equal (the flat box: 28.5 and
    26.4 cm), a pose turned 90 deg about Z -- the long sides swapped -- fits
    the outline and most of the depth nearly as well, and FoundationPose can
    return it (2026-11-17, 145244: a re-registration in a hand came back so
    and was tracked so for 380 frames). Try the swap: turned, shifted by up to
    half the difference along X and Y (so it sits where the swapped box
    would). Returns (better pose or None, residual as is, residual turned) --
    depth_residual, metres. On that recording the swapped poses fit 0.2-0.7 mm
    worse than their turned copies in 22 of 22 frames; right poses 0.6-1.6 mm
    better in 53 of 53.
    """
    half = dims / 2
    m = mask > 0
    r0 = depth_residual(T, K, depth_m, half, m)
    Rz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    d = (dims[0] - dims[1]) / 2
    best, rb = None, np.inf
    for dx in (-d, 0.0, d):
        for dy in (-d, 0.0, d):
            T2 = T.copy()
            T2[:3, :3] = T[:3, :3] @ Rz
            T2[:3, 3] = T[:3, 3] + T[:3, :3] @ np.array([dx, dy, 0.0])
            r = depth_residual(T2, K, depth_m, half, m)
            if r < rb:
                best, rb = T2, r
    return (best if rb < r0 else None), r0, rb


def silhouette_mask(T_co, K, half, W, H):
    """Full-frame bool mask of the pose's silhouette (clipped to the image)."""
    m = np.zeros((H, W), bool)
    sil = box_shape(half).silhouette(K, T_co, W, H)
    if sil is not None and sil[0].size:
        roi, x0, y0, _ = sil
        m[y0:y0 + roi.shape[0], x0:x0 + roi.shape[1]] = roi > 0
    return m


def _face_hits(K, T_co, half, us, vs):
    """
    Where each pixel's ray meets the box: (depth or nan, the hit face's outward
    normal and the hit point, both in the camera frame).
    """
    d = (np.linalg.inv(K) @ np.stack([us, vs, np.ones_like(us)], 0).astype(np.float64)).T
    R, t = T_co[:3, :3], T_co[:3, 3]
    o, e = -R.T @ t, d @ R                             # ray origin / directions, box frame
    h = np.asarray(half, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / e
        t1, t2 = (-h - o) * inv, (h - o) * inv
        tmin = np.nan_to_num(np.minimum(t1, t2), nan=-np.inf)
        t_near = tmin.max(1)
        t_far = np.nan_to_num(np.maximum(t1, t2), nan=np.inf).min(1)
    face = tmin.argmax(1)
    hit = (t_near <= t_far) & (t_near > 0)
    p = o + t_near[:, None] * e
    sign = np.sign(p[np.arange(len(p)), face])
    return np.where(hit, t_near, np.nan), (R[:, face] * sign).T, d * t_near[:, None]


def outline_relief(T_co, K, depth_m, half, cfg, up_cam=None):
    """
    How much of the pose's outline stands out from what is behind it:
    dict(n=usable samples, step=how many show a step, frac=step / n).

    A box's silhouette is the convex hull of its 8 projected corners. Every
    --outline-spacing px along it, a pixel --outline-offset px inside and one
    as far outside are read. Inside, the depth must fit the pose (it is the
    box's face there); outside, it is compared with where that face would be
    if it went on past the edge. A real box's face ends at its outline -- the
    table or floor behind is centimetres further: a step. A pose sunk into a
    table so that its top face lies in it, or lying on any flat patch, has
    faces that go on: the measured surface continues them, no step.

    On the recordings that pose -- session 143534, 580 frames -- passed every
    one of the cube's gates: depth matched (it was the table), the table is as
    white as the box, and the relief ring, on a table sloping away from the
    camera, still read 2 cm. Comparing with the face's continuation, not with
    the depth just inside, is what keeps a table seen at a slant -- whose
    depth grows 3 cm over 16 px -- from passing as a step.

    Along the edges a box rests on there is no step either -- the table
    carries on from the face -- so with `up_cam` known, samples within
    --outline-base of the box's lowest point are skipped: counted, they made a
    box standing on end, its top out of the frame, score as flat as the
    sunk pose. Samples where something is in front of the box (a hand), where
    the inside does not fit the pose, where the outside is nearer than the
    face's continuation (something beside it) and where the face is seen
    edge-on say nothing either, nor do those off the image -- so occlusion and
    the frame edge cost samples, not score.
    """
    H, W = depth_m.shape
    out = dict(n=0, step=0, frac=0.0)
    C = (T_co[:3, :3] @ fp.box_corners(half).T + T_co[:3, 3:4]).T
    if (C[:, 2] < cfg.z_min).any():
        return out
    uv = (C @ K.T)[:, :2] / C[:, 2:3]
    hull = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    if len(hull) < 3:
        return out
    centre = hull.mean(0)
    pts, nrm = [], []
    for a, b in zip(hull, np.roll(hull, -1, 0)):
        L = np.linalg.norm(b - a)
        if L < 2.0:
            continue
        t = (b - a) / L
        n = np.array([t[1], -t[0]])
        if ((a + b) / 2 - centre) @ n < 0:
            n = -n                                         # outwards
        m = max(int(L / cfg.outline_spacing), 1)
        s = (np.arange(m) + 0.5) / m
        pts.append(a + s[:, None] * (b - a))
        nrm.append(np.repeat(n[None], m, 0))
    if not pts:
        return out
    pts, nrm = np.vstack(pts), np.vstack(nrm)
    pin = np.round(pts - cfg.outline_inside * nrm).astype(int)
    pout = np.round(pts + cfg.outline_offset * nrm).astype(int)
    on = ((pin >= 0) & (pin < [W, H]) & (pout >= 0) & (pout < [W, H])).all(1)
    pin, pout = pin[on], pout[on]
    if not len(pin):
        return out
    din = depth_m[pin[:, 1], pin[:, 0]].astype(np.float64)
    dout = depth_m[pout[:, 1], pout[:, 0]].astype(np.float64)
    pred, n_face, X_face = _face_hits(K, T_co, half, pin[:, 0].astype(float),
                                      pin[:, 1].astype(float))
    r_out = (np.linalg.inv(K) @ np.stack([pout[:, 0], pout[:, 1], np.ones(len(pout))],
                                          0).astype(np.float64)).T
    nr = np.einsum("ij,ij->i", n_face, r_out)
    with np.errstate(divide="ignore", invalid="ignore"):
        d_ext = np.einsum("ij,ij->i", n_face, X_face) / nr    # the face, continued
    use = ((din > cfg.z_min) & (dout > cfg.z_min) & np.isfinite(pred)
           & (np.abs(din - pred) <= cfg.outline_occluder)    # inside is the pose's face
           & (nr < -0.05) & (d_ext > 0))                     # face not seen edge-on
    if up_cam is not None:                                   # not along the base
        use &= X_face @ up_cam > (C @ up_cam).min() + cfg.outline_base
    gap = (dout - d_ext)[use]
    step = int((gap > cfg.outline_step).sum())
    flush = int((np.abs(gap) <= cfg.outline_step).sum())
    n = step + flush
    return dict(n=n, step=step, frac=step / max(n, 1))


def assess_box(T_co, K, depth_m, rgb, half, cfg, shape, white, need_outline=False,
               up_cam=None):
    """
    The cube's gates (assess_pose) plus the outline: q with q["outline"] (the
    fraction, or -1 when too little of the outline could be read). An outline
    that cannot be read -- the box filling the frame, hands all round it --
    fails only when need_outline (registration); while tracking, a pose that
    passed it before keeps passing until it can be read again.
    """
    # The head camera's depth error grows as z^2 (and more in the sun): from ~1.1 m
    # the fixed --depth-tol would refuse right poses (see --depth-tol-z2).
    tol = max(cfg.depth_tol, getattr(cfg, "depth_tol_z2", 0.0) * float(T_co[2, 3]) ** 2)
    cfg_q = cfg if tol == cfg.depth_tol else argparse.Namespace(**dict(vars(cfg), depth_tol=tol))
    q = assess_pose(T_co, K, depth_m, rgb, half, cfg_q, shape=shape, appearance=white,
                    appearance_label="white", object_label="box")
    q["depth_tol"] = tol
    o = outline_relief(T_co, K, depth_m, half, cfg, up_cam)
    decided = o["n"] >= cfg.outline_min_n
    q["outline"] = o["frac"] if decided else -1.0
    if q["ok"] and decided and o["frac"] < cfg.min_outline:
        q["ok"] = False
        q["reason"] = f"flat outline: {o['frac']:.0%} of its edge stands out"
    elif q["ok"] and not decided and need_outline:
        q["ok"] = False
        q["reason"] = f"outline unreadable ({o['n']} samples)"
    return q


def mask_agreement(T_co, K, half, mask):
    """
    (share of the pose's in-frame silhouette on the detected blob, share of
    the blob under the silhouette). Hands holding the box are in the blob, so
    the second drops while they are; the first does not.
    """
    H, W = mask.shape
    S, M = silhouette_mask(T_co, K, half, W, H), mask > 0
    inter = float((S & M).sum())
    return inter / max(float(S.sum()), 1.0), inter / max(float(M.sum()), 1.0)


def yolo_iou(T_co, K, depth_m, half, ymask, cfg, step=2, tol=0.02):
    """
    IoU of what the pose says is seen of the box -- its silhouette less where
    something is over `tol` in front of it (a hand) -- with the YOLO model's
    mask, which is what is seen of the box (the model was trained on that). On
    every `step`-th pixel: ~3 ms. On the 2026-10-28 clips, of 893 published
    poses, the 828 where the box was (IoU >= 0.8 with SAM2's mask) scored
    0.80-0.99 against YOLO's mask, and the 15 misplaced ones -- in direct sun,
    where the depth hardly shows the box -- 0.62-0.69. Without YOLO the
    tracker published a pose half off the box for 100 frames (0.46-0.54).
    """
    H, W = depth_m.shape
    S = silhouette_mask(T_co, K, half, W, H)[::step, ::step]
    Y = ymask[::step, ::step] > 0
    vs, us = np.nonzero(S)
    if len(us):
        U, V = us * step, vs * step
        pred = fp.ray_box_depth(K, T_co, half, U.astype(float), V.astype(float))
        meas = depth_m[V, U]
        front = (meas > cfg.z_min) & np.isfinite(pred) & (meas < pred - tol)
        S[vs[front], us[front]] = False
    return float((S & Y).sum()) / max(float((S | Y).sum()), 1.0)


# ==============================================================================
# The table the box stands on, and its edges
# ==============================================================================

def table_edges(depth_m, K, T_co, up_cam, half, cfg):
    """
    The edges of the table under the box, from depth, in one frame:
    dict(plane=(n, d) or None, h_box=box centre height above it, lines=[...],
    on=, below= (masks at 1/--table-step resolution), reason=).

    The plane is the one the box's lowest face lies in (the pose and "up"),
    refined on the depth around the box. Each pixel is then ON it (within
    max(--table-on-tol, 0.008 z^2)), clearly BELOW it (--table-below: the floor
    past an edge), above it (the box, things on the table, people) or unread.
    A table edge is where the table's outermost pixels meet BELOW: there the
    surface ends and the line of sight drops to the floor, at least
    --table-drop below (median). Where the table meets
    something ABOVE it -- the box, cables, a hand -- it is only hidden, not
    ending, and no edge is drawn. Straight lines are fitted (sequential RANSAC)
    to those pixels in the table plane, and each kept only if it runs
    --table-min-len, is covered along 60% of its length (2 cm bins, split at
    8 cm gaps) and has the table on one side and the drop on the other. Each
    line: P0, P1 (camera frame, on the plane), out (unit, in the plane, pointing
    off the table), length.

    On the 2026-10-27 recordings the line lies 2-3 px (~5 mm at 1 m) inside the
    edge seen in the colour image; in the box's frame it moved 2-5 mm between
    frames while the box stood still. ~13 ms.
    """
    out = dict(plane=None, h_box=0.0, lines=[], on=None, below=None, D=None, box=None, reason="")
    step = max(int(cfg.table_step), 1)
    up = np.asarray(up_cam, float) / np.linalg.norm(up_cam)
    C = (T_co[:3, :3] @ fp.box_corners(half).T + T_co[:3, 3:4]).T
    h0 = float((C @ up).min())                       # the box's lowest point along up
    D = depth_m[::step, ::step]
    Ks = K.copy()
    Ks[:2] /= step
    P = back_project(D, Ks)
    valid = (D > cfg.z_min) & (D < cfg.z_max)
    box = cv2.dilate(silhouette_mask(T_co, Ks, half, D.shape[1], D.shape[0]).astype(np.uint8),
                     np.ones((9, 9), np.uint8)) > 0
    h = P @ up - h0
    sel = valid & ~box & (np.abs(h) < 0.03)
    if sel.sum() < 200:
        out["reason"] = "too little table around the box"
        return out
    Q = P[sel]
    for _ in range(2):                               # least squares, then without outliers
        c = Q.mean(0)
        n = np.linalg.svd(Q - c, full_matrices=False)[2][2]
        n = n if n @ up > 0 else -n
        Q = Q[np.abs((Q - c) @ n) < 0.01]
        if len(Q) < 100:
            out["reason"] = "the table around the box is not flat"
            return out
    d = -float(n @ c)
    out["plane"], out["h_box"] = (n, d), float(n @ T_co[:3, 3] + d)
    h = P @ n + d
    on = valid & (np.abs(h) < np.maximum(cfg.table_on_tol, 0.008 * D * D)) & ~box
    below = valid & (h < -cfg.table_below)
    out["on"], out["below"], out["D"], out["box"] = on, below, D, box
    rim = on & (cv2.erode(on.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
    # Next to the drop -- across the band with no depth the camera leaves at
    # the edge, up to 14 px wide on the recordings (it hid the front edge).
    edge = rim & (cv2.dilate(below.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
    m = max(12 // step, 1)                           # the depth is unreliable at the image border
    edge[:m], edge[-m:], edge[:, :m], edge[:, -m:] = False, False, False, False

    e1 = np.cross(n, [1.0, 0.0, 0.0])
    if np.linalg.norm(e1) < 0.1:
        e1 = np.cross(n, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)

    def to2(X):
        X = X - np.outer(X @ n + d, n)
        return np.stack([X @ e1, X @ e2], 1)

    U = to2(P[edge])
    U_on = to2(P[on][::7])
    rays, h_rays = P[below][::7], h[below][::7]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_hit = -d / (rays @ n)                      # where the sight line crosses the table level
    ok_hit = np.isfinite(t_hit) & (t_hit > 0)
    U_drop, h_drop = to2(rays[ok_hit] * t_hit[ok_hit, None]), h_rays[ok_hit]
    rng = np.random.default_rng(0)
    alive = np.ones(len(U), bool)
    min_pts, tol, band = 30, 0.015, 0.15
    for _ in range(5):
        idx = np.flatnonzero(alive)
        if len(idx) < min_pts:
            break
        Uu = U[idx]
        ab = Uu[rng.integers(0, len(Uu), (200, 2))]          # 200 candidate lines at once
        v = ab[:, 1] - ab[:, 0]
        L = np.linalg.norm(v, axis=1)
        keep = L > 0.05
        if not keep.any():
            break
        ab, v = ab[keep], v[keep] / L[keep, None]
        nrm = np.stack([-v[:, 1], v[:, 0]], 1)
        S = Uu[::max(len(Uu) // 1500, 1)]                     # scored on <= ~1500 points
        counts = (np.abs(((S[None] - ab[:, :1]) * nrm[:, None]).sum(-1)) < tol).sum(1)
        j = int(np.argmax(counts))
        best = np.abs((Uu - ab[j, 0]) @ nrm[j]) < tol
        if best.sum() < min_pts:
            break
        alive[idx[best]] = False
        pts = Uu[best]
        c2 = pts.mean(0)
        v = np.linalg.svd(pts - c2, full_matrices=False)[2][0]
        nr = np.array([-v[1], v[0]])
        t = np.sort((pts - c2) @ v)
        pieces = []
        for seg in np.split(t, np.flatnonzero(np.diff(t) > 0.08) + 1):
            if len(seg) < min_pts or seg[-1] - seg[0] < cfg.table_min_len:
                continue
            cover = len(np.unique(((seg - seg[0]) / 0.02).astype(int))) / (
                int((seg[-1] - seg[0]) / 0.02) + 1)
            if cover < 0.6:
                continue

            def near(Ux):
                s_, o = (Ux - c2) @ v, (Ux - c2) @ nr
                return (s_ >= seg[0]) & (s_ <= seg[-1]) & (np.abs(o) < band) & (np.abs(o) > 0.01), o
            m_on, o_on = near(U_on)
            m_dr, o_dr = near(U_drop)
            so, sd = o_on[m_on], o_dr[m_dr]
            if len(so) < 10 or len(sd) < 5 or np.mean(np.sign(so)) * np.mean(np.sign(sd)) > -0.6:
                continue                             # not table one side, drop the other
            if np.median(h_drop[m_dr]) > -cfg.table_drop:
                continue                             # no surface far below: not an edge
            pieces.append((seg[0], seg[-1], -np.sign(np.mean(np.sign(so)))))
        if not pieces:
            continue
        t0, t1, s = min(p[0] for p in pieces), max(p[1] for p in pieces), pieces[0][2]
        o2 = s * nr
        p0, p1 = c2 + t0 * v, c2 + t1 * v
        out["lines"].append(dict(
            P0=p0[0] * e1 + p0[1] * e2 - d * n, P1=p1[0] * e1 + p1[1] * e2 - d * n,
            out=o2[0] * e1 + o2[1] * e2, length=float(t1 - t0)))
    out["reason"] = "ok"
    return out


def edge_distances(P0, P1, out_dir, plane):
    """
    From the camera's foot on the table plane (the plane's nearest point to
    the camera) to an edge: (signed distance to its line, + = the camera is
    off the table past this edge; distance to the nearest point of the edge).
    """
    n, d = plane
    foot = -d * np.asarray(n)
    signed = float((foot - P0) @ out_dir)
    v = P1 - P0
    L2 = float(v @ v)
    t = 0.0 if L2 < 1e-12 else float(np.clip((foot - P0) @ v / L2, 0.0, 1.0))
    return signed, float(np.linalg.norm(foot - (P0 + t * v)))


def is_floor(plane, cfg):
    """
    Is this surface the floor? The camera is its d above it (n . 0 + d); the
    head camera stands --floor-below-camera or more above the floor and less
    above any table. Depth alone cannot always tell: a polished floor mirrors
    the room into a convincing surface 0.5-0.9 m "below" it, with "edges".
    """
    return cfg.floor_below_camera > 0 and plane[1] >= cfg.floor_below_camera


def resting_on(T_co, plane, dims, cfg):
    """Is the box standing on this plane: one axis within --rest-max-tilt of its
    normal, and the centre that half-side above it (3 cm)?"""
    n, d = plane
    a = np.abs(T_co[:3, :3].T @ n)
    k = int(np.argmax(a))
    return bool(a[k] >= np.cos(np.deg2rad(cfg.rest_max_tilt))
                and abs(float(n @ T_co[:3, 3] + d) - dims[k] / 2) < 0.03)


def _lift(p, depth, K):
    """Pixels (n, 2) to camera-frame points, with a 3x3 median of the depth; and
    which have a usable depth (0.1-3 m)."""
    u, v = np.round(p[:, 0]).astype(int), np.round(p[:, 1]).astype(int)
    H, W = depth.shape
    ok = (u >= 1) & (u < W - 1) & (v >= 1) & (v < H - 1)
    z = np.zeros(len(p))
    z[ok] = np.median(np.stack([depth[v[ok] + dv, u[ok] + du]
                                for dv in (-1, 0, 1) for du in (-1, 0, 1)]), 0)
    return (np.stack([(p[:, 0] - K[0, 2]) * z / K[0, 0], (p[:, 1] - K[1, 2]) * z / K[1, 1], z], 1),
            (z > 0.1) & (z < 3.0))


def _project(M, P, K):
    X = P @ M[:3, :3].T + M[:3, 3]
    return np.stack([K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2], K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]], 1)


class TableMemory:
    """
    The table's edges, kept from check to check: they stay known when they
    leave the view (the near edge does as the robot walks up), and they stay
    on the table when the box is moved.

    The camera moves -- the robot walks, and the G1's head sways 3 mm a frame
    (median; 10 mm p99) even standing -- and the box may be moved by hand (up
    to 70 mm a frame on the recordings). Every frame, the edges are carried
    from the last check by how the camera moved since, measured two ways:
      - by the box's pose (the box standing still on the table): drift-free;
      - by the scene around the box: points picked at the check (the box and a
        margin left out, lifted with the depth), followed by optical flow
        (checked forwards and backwards), and the camera's motion fitted to
        them by PnP-RANSAC -- so hands and whatever else moved are outvoted.
    Where the box's motion puts those points where the flow found them
    (median within --table-agree-px), the box stood still: the box's measure
    is used. Where it does not, the box was moved and the scene's is used: the
    edges stay where the table is. With too few points to measure the scene,
    the box's is used: between checks only while the box has moved under
    3 cm and 5 deg since the last (else they are held where it put them), at
    a check only if the box then stands on the table (else they are
    forgotten).

    Each measurement of an edge already held (outward direction within
    10 deg, offset within --table-match) is averaged in; one not held is
    added, and supersedes any held edge facing within 15 deg of it (tables
    are taken to be rectangular: one edge a side; a line neither parallel nor
    square to the edges held is left out). All are forgotten when
    measurements stop agreeing with them (an edge at another offset twice
    running; only lines neither parallel nor square to those held, twice
    running; the table plane moved over 10 deg or 3 cm) and when the box is
    on the floor.
    """

    _LK = dict(winSize=(21, 21), maxLevel=3,
               criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))

    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.edges, self.plane = [], None          # camera frame, at the last check
        self.T_ref = None                           # the box's pose at the last check
        self.P3 = self.pts = None                   # scene points: 3D at the check, 2D now
        self.gray, self._last = None, None          # the last frame followed
        self.M, self.mode, self.err_box, self.M_scene = np.eye(4), "box", None, None
        self.forgot = ""                            # why the edges were last forgotten
        self.odd = 0                                # checks running that saw only odd edges

    def anchor(self, T_co, frame, box_mask):
        """Make this frame the reference: the box's pose, and scene points to follow."""
        self.gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
        self.T_ref, self.M, self._last = T_co.copy(), np.eye(4), frame
        keep = cv2.dilate(box_mask.astype(np.uint8), np.ones((31, 31), np.uint8)) == 0
        p = cv2.goodFeaturesToTrack(self.gray, 300, 0.01, 7, mask=keep.astype(np.uint8) * 255)
        self.P3 = self.pts = None
        if p is not None:
            p = p.reshape(-1, 2)
            P, ok = _lift(p, frame.depth_m, frame.K)
            if ok.sum() >= 12:
                self.pts, self.P3 = p[ok].astype(np.float32), P[ok]

    def follow(self, T_co, frame):
        """
        How the camera moved since the last check (see the class doc), for this
        frame: sets M (X_now = M X_check), mode ("box", "scene"; "box?" when
        the scene could not be measured) and err_box (px). ~4 ms.
        """
        if self.T_ref is None or frame is self._last:
            return
        self._last = frame
        gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
        M_box = T_co @ np.linalg.inv(self.T_ref)
        self.M, self.mode, self.err_box, self.M_scene = M_box, "box?", None, None
        if self.pts is not None and len(self.pts) >= 12:
            p1, s1, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.pts.reshape(-1, 1, 2),
                                                 None, **self._LK)
            p0, s2, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, p1, None, **self._LK)
            good = (s1.ravel() == 1) & (s2.ravel() == 1) \
                & (np.linalg.norm(p0.reshape(-1, 2) - self.pts, axis=1) < 1.0)
            self.pts, self.P3 = p1.reshape(-1, 2)[good], self.P3[good]
            if len(self.pts) >= 12:
                ok, rv, tv, inl = cv2.solvePnPRansac(
                    self.P3.astype(np.float64), self.pts.astype(np.float64), frame.K, None,
                    iterationsCount=100, reprojectionError=2.0, confidence=0.999,
                    flags=cv2.SOLVEPNP_EPNP)
                if ok and inl is not None and len(inl) >= max(12, 0.35 * len(self.pts)):
                    i = inl.ravel()
                    self.M_scene = M_scene = make_T(cv2.Rodrigues(rv)[0], tv.ravel())
                    self.err_box = float(np.median(np.linalg.norm(
                        _project(M_box, self.P3[i], frame.K) - self.pts[i], axis=1)))
                    if self.err_box < self.cfg.table_agree_px:
                        self.mode = "box"
                    else:
                        self.M, self.mode = M_scene, "scene"
        self.gray = gray

    @staticmethod
    def _apply(M, edge):
        R, t = M[:3, :3], M[:3, 3]
        return dict(edge, P0=R @ edge["P0"] + t, P1=R @ edge["P1"] + t, out=R @ edge["out"])

    @staticmethod
    def _plane_apply(M, plane):
        n, d = plane
        n2 = M[:3, :3] @ n
        return n2, float(d - n2 @ M[:3, 3])

    def _held_M(self):
        """M as it stands now; held at the check when the scene is not measured and the
        box has moved (it is in a hand: its motion is not the camera's)."""
        M = self.M
        if self.mode == "box?" and (np.linalg.norm(M[:3, 3]) > 0.03
                                    or fp.geodesic_angle(M[:3, :3]) > np.deg2rad(5)):
            return np.eye(4)
        return M

    def update(self, T_co, meas, frame, box_mask):
        """
        One check: carry what is held to now, then fold in `meas` (a
        table_edges() result with the box standing on its plane), or None.
        """
        self.follow(T_co, frame)
        if self.T_ref is not None and self.plane is not None:
            if meas is None and self.mode == "box?":
                self._forget("off the table, no scene to go by")
            else:                                    # standing on it: "box?" trusts the box
                self.edges = [self._apply(self.M, E) for E in self.edges]
                self.plane = self._plane_apply(self.M, self.plane)
        self.anchor(T_co, frame, box_mask)
        if meas is None:
            return
        n, d = meas["plane"]
        if self.plane is not None:
            n0, d0 = self.plane
            if n @ n0 < np.cos(np.deg2rad(10)) or abs(d - d0) > 0.03:
                self._forget(f"the table plane moved ({np.degrees(np.arccos(np.clip(n @ n0, -1, 1))):.0f} deg, "
                             f"{abs(d - d0) * 100:.0f} cm)")
        lines = meas["lines"]
        if lines:
            # A line neither parallel nor square to the table (the edge held longest,
            # or the longest seen) is something else (143634: a 15 cm one a metre off,
            # every few checks): left out -- unless only such lines are seen, twice
            # running (another table).
            ref = (max(self.edges, key=lambda E: E["hits"]) if self.edges
                   else max(lines, key=lambda L: L["length"]))["out"]
            odd = [np.sin(np.deg2rad(10)) < abs(L["out"] @ ref) < np.cos(np.deg2rad(10))
                   for L in lines]
            if any(odd) and all(odd):
                self.odd += 1
                if self.odd >= 2:
                    self._forget("only edges neither parallel nor square to those held, "
                                 "twice running")
                else:
                    lines = []
            else:
                self.odd = 0
                lines = [L for L, o in zip(lines, odd) if not o]
        moved = False
        for E in self.edges:
            E["seen"] = False
        for L in lines:
            for E in self.edges:
                if E["out"] @ L["out"] > np.cos(np.deg2rad(10)):
                    if abs((L["P0"] - E["P0"]) @ E["out"]) < self.cfg.table_match:
                        self._merge(E, L)
                    else:
                        E["conflicts"] += 1
                        moved |= E["conflicts"] >= 2
                    break
        if moved:
            self._forget("an edge measured elsewhere twice running")
        if self.plane is None:
            self.plane = (n, d)
        else:
            n0, d0 = self.plane
            m = n0 + 0.2 * (n - n0)
            self.plane = (m / np.linalg.norm(m), d0 + 0.2 * (d - d0))
        for L in lines:
            if not any(E["out"] @ L["out"] > np.cos(np.deg2rad(10)) for E in self.edges):
                self.edges.append(dict(P0=L["P0"].copy(), P1=L["P1"].copy(), out=L["out"].copy(),
                                       hits=1, conflicts=0, seen=True))
        # One edge a side: a held edge facing within 15 deg of one seen now is the same side.
        seen = [E for E in self.edges if E["seen"]]
        self.edges = seen + [E for E in self.edges if not E["seen"] and not any(
            E["out"] @ S["out"] > np.cos(np.deg2rad(15)) for S in seen)]

    def _forget(self, why=""):
        self.edges, self.plane, self.forgot, self.odd = [], None, why, 0

    @staticmethod
    def _merge(E, L):
        """Average a new measurement of an edge in: its line, and the extent seen."""
        a = 0.3
        o = E["out"] + a * (L["out"] - E["out"])
        o /= np.linalg.norm(o)
        shift = a * float((L["P0"] - E["P0"]) @ E["out"])
        e_dir = E["P1"] - E["P0"]
        e_dir /= max(np.linalg.norm(e_dir), 1e-9)
        ts = [0.0, float((E["P1"] - E["P0"]) @ e_dir),
              float((L["P0"] - E["P0"]) @ e_dir), float((L["P1"] - E["P0"]) @ e_dir)]
        base = E["P0"] + shift * E["out"]
        E.update(P0=base + min(ts) * e_dir, P1=base + max(ts) * e_dir, out=o,
                 hits=E["hits"] + 1, conflicts=0, seen=True)

    def in_camera(self, T_co=None, min_hits=2):
        """The held edges now (camera frame, as follow() last carried them), with the
        camera's distances to them."""
        if self.plane is None:
            return None, []
        M = self._held_M()
        plane = self._plane_apply(M, self.plane)
        res = []
        for E in self.edges:
            if E["hits"] < min_hits:
                continue
            E2 = self._apply(M, E)
            signed, near = edge_distances(E2["P0"], E2["P1"], E2["out"], plane)
            res.append(dict(P0=E2["P0"], P1=E2["P1"], out=E2["out"], dist=signed, dist_edge=near,
                            seen=E["seen"], hits=E["hits"],
                            length=float(np.linalg.norm(E2["P1"] - E2["P0"]))))
        return plane, res


def draw_table_edges(img, K, lines):
    """Red: measured in the latest check; orange: held. Labelled with dist / dist_edge."""
    for L in lines:
        P0, P1 = L["P0"].copy(), L["P1"].copy()
        if P0[2] < 0.05 and P1[2] < 0.05:
            continue
        for A, B_ in ((P0, P1), (P1, P0)):           # cut where it passes behind the camera
            if A[2] < 0.05:
                A[:] = A + (0.05 - A[2]) / (B_[2] - A[2]) * (B_ - A)
        p = (K @ np.stack([P0, P1]).T).T
        p = p[:, :2] / p[:, 2:]
        col = (0, 0, 255) if L["seen"] else (0, 140, 255)
        a, b = tuple(int(v) for v in p[0]), tuple(int(v) for v in p[1])
        cv2.line(img, a, b, col, 3)
        m = ((p[0] + p[1]) / 2).astype(int)
        cv2.putText(img, f"{L['dist'] * 100:+.0f}/{L['dist_edge'] * 100:.0f}cm", (int(m[0]), int(m[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)


# ==============================================================================
# The published axes
# ==============================================================================

def _vertical_sign(R, up_cam):
    """+1 if the box axis nearest the vertical points up, -1 if down."""
    a = R.T @ up_cam
    return float(np.sign(a[int(np.argmax(np.abs(a)))]))


def label_axes(T_raw, R_ref, R_prev, hysteresis, syms, up_cam):
    """
    Which of the box's 4 equivalent labellings to publish: (T, snapped).

    Without R_prev (a registration): the labelling nearest R_ref, and among
    near-ties the one whose vertical axis points UP. A box on its side is
    90 deg from "+Z up" whether its vertical axis points up or down -- an exact
    tie the cube's rule settled at random (the recordings published -Y and -X
    up). With R_prev: the cube's canonicalise against R_ref with hysteresis.

    The runner passes R_ref = the labelling it published at the first
    registration -- not the camera's frame, as the cube does -- and a 90 deg
    hysteresis. So the axes ride with the box until it has turned 135 deg from
    where it was first seen, and then take the other labelling, which is then
    within 45 deg of the first: turning the box 90 deg turns the axes with it;
    turning it 180 deg -- which leaves a box looking the same -- brings back
    the same axes, as a cube's do after 90 deg. Against the camera's frame
    instead (the cube's rule, 24 deg hysteresis), a box first seen 60 deg
    from the camera's right switched after a 54 deg turn.
    """
    R = T_raw[:3, :3]
    if R_prev is not None:
        T, snapped, _ = canonicalise(T_raw, R_ref, R_prev, hysteresis, syms)
        return T, snapped
    ang = np.array([fp.geodesic_angle(R @ S @ R_ref.T) for S in syms])
    near = np.flatnonzero(ang <= ang.min() + np.deg2rad(5.0))
    best = max(near, key=lambda j: (_vertical_sign(R @ syms[j], up_cam), -ang[j]))
    return make_T(R @ syms[best], T_raw[:3, 3]), False


# ==============================================================================
# Registration hypotheses from the geometry
# ==============================================================================

def _frame_from(axis_v, v_vec, axis_h, h_vec):
    """Rotation whose column axis_v is v_vec and column axis_h is h_vec."""
    R = np.zeros((3, 3))
    R[:, axis_v], R[:, axis_h] = v_vec, h_vec
    k = 3 - axis_v - axis_h
    R[:, k] = np.cross(R[:, (k + 1) % 3], R[:, (k + 2) % 3])
    return R


def centre_height(info, dims, vert):
    """The box centre's height above the table: half its vertical side, or for a
    box lying on something raised (info["raised"]) half that side below its top."""
    return info["top"] - dims[vert] / 2.0 if info.get("raised") else dims[vert] / 2.0


def box_hypotheses(mask, depth_m, K, dims, info, yaw_jitter_deg=(0.0, -15.0, 15.0)):
    """
    Rotations (n,3,3) for a box resting on the detected table, and its centre
    (camera frame) when the top face is fully seen, else None.

    Vertical: the axis whose size matches the top's height (and the next
    best if that is within 3 cm). Horizontal: the top face's outline in the
    table plane (minAreaRect), its long edge taken as the longer remaining
    axis -- and, unless the outline matches the box's face within 4 cm, the
    other way round as well. Each yawed by yaw_jitter_deg. The box's own
    symmetries make the remaining sign choices irrelevant.
    """
    n, d = info["plane"]
    P = back_project(depth_m, K)
    h = P @ n + d
    m = (mask > 0) & (depth_m > 0)
    top = m & (h > info["top"] - 0.02)
    if top.sum() < 200:
        return None, None
    e1 = np.cross(n, [1.0, 0.0, 0.0])
    if np.linalg.norm(e1) < 0.1:
        e1 = np.cross(n, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    T2 = np.stack([P[top] @ e1, P[top] @ e2], 1).astype(np.float32)
    (cx, cy), (w, l), ang = cv2.minAreaRect(T2)
    a = np.deg2rad(ang)
    yaw = edge_yaw(top, P, e1, e2)
    if yaw is not None:
        # The image edge cuts the top face off: the cut is a straight side the
        # box does not have, and minAreaRect may square up to it. The face's
        # own edges (the outline away from the image border) give the turn.
        a = yaw
    dir_w = np.cos(a) * e1 + np.sin(a) * e2            # along the rect's first side (w)
    dir_l = np.cross(n, dir_w)
    long_dir, short_len, long_len = (dir_w, l, w) if w >= l else (dir_l, w, l)

    order = np.argsort(np.abs(dims - info["top"]))
    verts = [order[0]] + ([order[1]] if abs(dims[order[1]] - info["top"]) < 0.03 else [])
    if info.get("raised"):                         # lying flat on something (raised_axis)
        verts = [info["axis"]]
    Rs, centre = [], None
    for v in verts:
        hz = [i for i in range(3) if i != v]
        big, small = (hz[0], hz[1]) if dims[hz[0]] >= dims[hz[1]] else (hz[1], hz[0])
        full = abs(long_len - dims[big]) < 0.04 and abs(short_len - dims[small]) < 0.04
        pairs = [(big, long_dir)] + ([] if full else [(small, long_dir)])
        for ax_h, vec in pairs:
            for j in yaw_jitter_deg:
                c, s = np.cos(np.deg2rad(j)), np.sin(np.deg2rad(j))
                hv = c * vec + s * np.cross(n, vec)
                Rs.append(_frame_from(v, n, ax_h, hv))
        if full and v == verts[0]:
            centre = cx * e1 + cy * e2 + n * (-d + centre_height(info, dims, v))
    return np.array(Rs), centre


BORDER_PX = 6          # top-face pixels this close to the image edge are cut by it


def edge_yaw(top, P, e1, e2, border_px=BORDER_PX, min_px=40):
    """
    When the top face's mask reaches the image edge: the turn (rad, mod 90 deg)
    of its own edges in the table plane, from the outline with the stretch
    along the image border left out -- the direction of each piece of it,
    weighted by length, averaged on the 4-fold circle. None when the face is
    not cut off, or too little of its outline is left.
    """
    H, W = top.shape
    v, u = np.nonzero(top)
    if not ((u < border_px) | (u >= W - border_px) | (v < border_px) | (v >= H - border_px)).any():
        return None
    cnts = cv2.findContours(top.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not cnts:
        return None
    c = max(cnts, key=len).reshape(-1, 2)
    keep = ((c[:, 0] >= border_px) & (c[:, 0] < W - border_px)
            & (c[:, 1] >= border_px) & (c[:, 1] < H - border_px))
    if keep.sum() < min_px:
        return None
    Q = P[c[:, 1], c[:, 0]]
    xy = np.stack([Q @ e1, Q @ e2], 1)
    k = 4                                          # pieces a few pixels long: less noise
    seg = np.roll(xy, -k, axis=0) - xy
    ok = keep & np.roll(keep, -k) & (np.linalg.norm(seg, axis=1) > 1e-4) & (Q[:, 2] > 0)
    if ok.sum() < min_px // 2:
        return None
    th = np.arctan2(seg[ok, 1], seg[ok, 0])
    wgt = np.linalg.norm(seg[ok], axis=1)
    return float(np.angle(np.sum(wgt * np.exp(4j * th))) / 4.0)


def complete_centres(mask, depth_m, K, dims, info, Rs, border_px=BORDER_PX, tol=0.02):
    """
    The box's centre for each hypothesis Rs (n,3,3), from the part of its top
    face in view -- also when the image edge cuts the face off, which is how a
    box half in view looks. Along each of the hypothesis's two horizontal axes
    the face spans [lo, hi] (camera frame, in the table plane). When that is
    the box's full size the centre is in the middle. When it is short and one
    end of it lies on the image edge, that end is the image's, not the box's:
    the other end is a real edge and the centre is half the box's size from
    it. When neither end is (a hand over the face), the middle again. Height:
    half the vertical side above the table. Returns (n,3), or None when the top
    face is not seen.

    FoundationPose's own guess puts the centre at the middle of what is seen --
    for a box half off the image, half the box's length from where it is.
    """
    n, d = info["plane"]
    H, W = mask.shape[:2]
    P = back_project(depth_m, K)
    top = (mask > 0) & (depth_m > 0) & (P @ n + d > info["top"] - 0.02)
    if top.sum() < 200:
        return None
    v, u = np.nonzero(top)
    Q = P[v, u]
    at_edge = (u < border_px) | (u >= W - border_px) | (v < border_px) | (v >= H - border_px)
    out = []
    for R in Rs:
        vert = int(np.argmax(np.abs(R.T @ n)))
        c = n * (-d + centre_height(info, dims, vert))
        for k in (i for i in range(3) if i != vert):
            a = R[:, k] - (R[:, k] @ n) * n
            a /= np.linalg.norm(a)
            s = Q @ a
            lo, hi = np.percentile(s, [0.5, 99.5])
            half = dims[k] / 2.0
            ck = 0.5 * (lo + hi)
            if hi - lo < 2 * half - tol:
                cut_lo, cut_hi = at_edge[s < lo + 0.02].any(), at_edge[s > hi - 0.02].any()
                if cut_hi and not cut_lo:
                    ck = lo + half
                elif cut_lo and not cut_hi:
                    ck = hi - half
            c = c + ck * a
        out.append(c)
    return np.array(out)


def face_overhang(R, mask, depth_m, K, dims, info):
    """
    How far the top face in view runs past the box along a rotation's
    horizontal axes: max over the two of (its extent - the box's side), m;
    -inf when the top face is not seen. Positive means the rotation is
    impossible -- the face seen is wider than the side it puts there: the
    flat box with its long sides swapped (28.5 / 26.4 cm), which with under
    half of it in view fits the depth as well, shifted. Used through
    top_face_too_wide.
    """
    n, d = info["plane"]
    P = back_project(depth_m, K)
    top = (mask > 0) & (depth_m > 0) & (P @ n + d > info["top"] - 0.02)
    if top.sum() < 200:
        return -np.inf
    Q = P[top]
    vert = int(np.argmax(np.abs(R.T @ n)))
    over = -np.inf
    for k in (i for i in range(3) if i != vert):
        a = R[:, k] - (R[:, k] @ n) * n
        s = Q @ (a / np.linalg.norm(a))
        lo, hi = np.percentile(s, [0.5, 99.5])
        over = max(over, float(hi - lo - dims[k]))
    return over


def top_face_too_wide(R, mask, depth_m, K, dims, info, tol, max_tilt_deg=15.0, read_tol=0.04):
    """
    The top face seen is wider than the side R puts across it (face_overhang
    over tol): for the flat box mostly its long sides swapped, at 30% in view
    from below also a box on its long edge put 80-85 deg off. Returns that
    overhang (m), or None. Only where the face is read right:
      - the box rests on a face the geometry read (info["axis"], as
        box_hypotheses uses it) and R lies on that face. A box tilted or held
        up has no flat top; what reads as one there (a hand, the face beside
        it) was 9-46 cm wider than any side, and the check cost 145920 (flat
        box, sunlit floor) 64% -> 50% of its poses.
      - the face seen, as a rectangle, fits in that face (read_tol). In direct
        sun the depth on the box is noise and its top reads 33 x 60 cm for a
        38.5 x 24.5 face; the check cost the old box's 145530 40% -> 37%.
    """
    if info.get("plane") is None or info.get("top", 0) <= 0 or info.get("axis", -1) < 0:
        return None
    n, d = info["plane"]
    vert = int(np.argmax(np.abs(R.T @ n)))
    if vert != info["axis"] or abs(R[:, vert] @ n) < np.cos(np.deg2rad(max_tilt_deg)):
        return None
    P = back_project(depth_m, K)
    top = (mask > 0) & (depth_m > 0) & (P @ n + d > info["top"] - 0.02)
    if top.sum() < 200:
        return None
    e1 = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    Y = np.stack([P[top] @ e1, P[top] @ e2], 1)
    th = np.deg2rad(cv2.minAreaRect(Y.astype(np.float32))[2])
    ext = []
    for u in ([np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]):
        lo, hi = np.percentile(Y @ np.array(u), [0.5, 99.5])
        ext.append(hi - lo)
    face = sorted(dims[k] for k in range(3) if k != vert)
    if sorted(ext)[0] > face[0] + read_tol or sorted(ext)[1] > face[1] + read_tol:
        return None                                      # not the box's face: bad depth
    over = face_overhang(R, mask, depth_m, K, dims, info)
    return over if over > tol else None


def _refine(estimator, K, rgb, depth, ob_mask, poses, iteration):
    """FoundationPose's refiner on poses (n,4,4, the box's frame), as register()
    runs it: (refined, centred-mesh frame, torch; the filtered depth; the centring tf)."""
    from Utils import set_seed, erode_depth, bilateral_filter_depth, depth2xyzmap
    set_seed(0)
    depth = erode_depth(depth, radius=2, device='cuda')
    depth = bilateral_filter_depth(depth, radius=2, device='cuda')
    estimator.H, estimator.W = depth.shape[:2]
    estimator.K, estimator.ob_id, estimator.ob_mask = K, None, ob_mask
    tf = estimator.get_tf_to_centered_mesh()
    P = np.asarray(poses, np.float64) @ np.linalg.inv(tf.data.cpu().numpy().astype(np.float64))
    out, _ = estimator.refiner.predict(
        mesh=estimator.mesh, mesh_tensors=estimator.mesh_tensors, rgb=rgb, depth=depth, K=K,
        ob_in_cams=P.astype(np.float32), normal_map=None, xyz_map=depth2xyzmap(depth, K),
        glctx=estimator.glctx, mesh_diameter=estimator.diameter, iteration=iteration, get_vis=False)
    return out, depth, tf


def register_poses(estimator, K, rgb, depth, ob_mask, poses, iteration):
    """
    FoundationPose's register() with a starting pose per hypothesis -- its own
    starts every hypothesis at one guessed centre. `poses` (n,4,4) in the
    box's frame. Refined and scored exactly as register() does them; the best
    becomes the pose tracking starts from. Returns it (4x4, the box's frame).
    """
    import torch
    out, depth, tf = _refine(estimator, K, rgb, depth, ob_mask, poses, iteration)
    scores, _ = estimator.scorer.predict(
        mesh=estimator.mesh, rgb=rgb, depth=depth, K=K, ob_in_cams=out.data.cpu().numpy(),
        normal_map=None, mesh_tensors=estimator.mesh_tensors, glctx=estimator.glctx,
        mesh_diameter=estimator.diameter, get_vis=False)
    ids = torch.as_tensor(scores).argsort(descending=True)
    estimator.pose_last = out[ids[0]]
    estimator.best_id, estimator.poses, estimator.scores = ids[0], out[ids], scores[ids]
    return (out[ids[0]] @ tf).data.cpu().numpy()


def register_box(estimator, grid, frame, mask, info, dims, cfg):
    """
    One registration: geometry-built hypotheses when there are any, else
    FoundationPose's own grid. Returns (T as FoundationPose's mesh frame,
    n_hypotheses, seconds); the estimator's grid and translation guess are
    put back afterwards.
    """
    import torch
    t0 = time.perf_counter()
    rgb = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2RGB)
    depth_fp = np.where((frame.depth_m > cfg.z_min) & (frame.depth_m < cfg.z_max),
                        frame.depth_m, 0.0)
    Rs, centre = (None, None) if (cfg.no_geometry or info.get("plane") is None
                                  or info.get("axis", -1) < 0) else box_hypotheses(
        mask, frame.depth_m, frame.K, dims, info)
    C = None
    if Rs is not None and len(Rs) and not getattr(cfg, "no_complete", False):
        C = complete_centres(mask, frame.depth_m, frame.K, dims, info, Rs)
    if C is not None:
        # Each hypothesis starts at its own centre, completed from the top face
        # (complete_centres) -- the box half off the image included.
        G = np.tile(np.eye(4), (len(Rs), 1, 1))
        G[:, :3, :3], G[:, :3, 3] = Rs, C
        T = register_poses(estimator, frame.K, rgb, depth_fp, mask > 0, G, cfg.reg_iters)
        return T, len(G), time.perf_counter() - t0
    try:
        if Rs is not None and len(Rs):
            G = np.tile(np.eye(4), (len(Rs), 1, 1))
            G[:, :3, :3] = Rs
            estimator.rot_grid = torch.as_tensor(G, device=grid.device, dtype=grid.dtype)
        if centre is not None:
            # FoundationPose would put the box's centre on the surface it sees
            # (median depth); the top face says where the centre really is.
            estimator.guess_translation = lambda depth, mask, K: centre
        n_hyp = len(estimator.rot_grid)
        T = estimator.register(K=frame.K, rgb=rgb, depth=depth_fp, ob_mask=mask > 0,
                               iteration=cfg.reg_iters)
    finally:
        estimator.rot_grid = grid
        estimator.__dict__.pop("guess_translation", None)
    return T, n_hyp, time.perf_counter() - t0


# ==============================================================================
# CLI
# ==============================================================================

def build_parser():
    """The cube runner's parser with the box's asset and gates as defaults."""
    p = fp.build_parser()
    p.description = __doc__
    p.set_defaults(
        mesh=DEFAULT_MESH, symmetry=DEFAULT_SYMS,
        z_max=2.5,            # head camera: the box is seen from 0.4-1.5 m
        min_px=200,
        min_green=0.50,       # white fraction of the visible box; measured 88%
        # The box is big and the head camera close: it often runs off the
        # frame edge. The depth gates still have thousands of pixels then.
        min_in_frame=0.35,
        depth_tol=0.015,      # cardboard: the flaps bulge ~5 mm, the edges are soft
        relief_ring=12,
        min_area=4000,
        # The axes switch labelling once the box has turned 135 deg from the
        # pose first registered, i.e. another labelling is 90 deg nearer that
        # pose -- see label_axes. 90 deg turns never switch them, 180 deg
        # turns always do.
        snap_hysteresis=90.0,
        # A hand on the box hides much of it; the outline (outline_relief) is
        # what tells a buried pose from an occluded one here, so the share
        # behind something may go far above the cube's 50%. With a synthetic
        # arm over 65% of the box the pose stayed within 4-8 mm (p95) and was
        # published in every frame at 0.85; at 0.70, in 26-78%.
        max_occluded=0.85,
        # "up" is re-measured from the table, as the cube's is, so +Z recovers
        # after the box has been turned over and put down. The box spans
        # +-20 cm in depth, so the ring around it is taken over a wider band.
        plane_every=5, plane_band=0.30,
    )
    for a in p._actions:
        if a.dest == "mesh":
            a.help = "box mesh, metres, vertex colours (perception/make_box_assets.py)"
        elif a.dest == "symmetry":
            a.help = "the box's 4 rotations (D2)"
        elif a.dest == "min_green":
            a.help = "white fraction of the box's visible pixels"
        elif a.dest == "min_area":
            a.help = "px a raised blob needs to be the box"

    g = p.add_argument_group("box: source")
    g.add_argument('--replay', metavar="DIR",
                   help="run on a recording instead of a camera (capture folder or --record-raw)")
    g.add_argument('--zmq', metavar="ADDR",
                   help="read the robot's camera broadcaster, e.g. tcp://192.168.123.164:5555")
    g.add_argument('--K', type=float, nargs=4, metavar=("FX", "FY", "CX", "CY"),
                   help=f"intrinsics for a recording that has none (default {HEAD_K})")
    g.add_argument('--start', type=int, default=0, help="replay: first frame")
    g.add_argument('--stop', type=int, default=None, help="replay: frame to stop before")
    g.add_argument('--every', type=int, default=1, help="replay: use every Nth frame")
    g.add_argument('--replay-out', help="replay: output folder "
                                        "(default data/replays/box_<recording>)")
    g.add_argument('--detect-only', action='store_true',
                   help="replay: run the detector only, no FoundationPose (CPU)")

    g = p.add_argument_group("box: detection (detect_box)")
    g.add_argument('--planes', type=int, default=5,
                   help="biggest planes tried as the table, in turn. Close up, the box's "
                        "faces and the floor (often in two pieces) can all outsize the "
                        "visible table: it was the 5th in one frame")
    g.add_argument('--plane-fit-tol', dest="plane_tol", type=float, default=0.008)
    g.add_argument('--min-table', type=float, default=0.08,
                   help="fraction of the depth a plane must hold to be the table")
    g.add_argument('--raise-min', type=float, default=0.03, help="m above the table")
    g.add_argument('--raise-max', type=float, default=0.45)
    g.add_argument('--top-tol', type=float, default=0.03,
                   help="m between the blob's top and the nearest box side")
    g.add_argument('--min-white', type=float, default=0.50)
    g.add_argument('--white-s-max', type=int, default=70,
                   help="HSV saturation below which a pixel counts as white (box ~9)")
    g.add_argument('--white-v-min', type=int, default=90,
                   help="HSV value above which it does (the shaded sides reach down to ~90)")
    g.add_argument('--table-min-up', type=float, default=0.2,
                   help="how far up the image a plane's normal must point to be the table "
                        "(-camera-Y component; 0.26-0.81 on the head camera). -1 disables, "
                        "for a camera looking straight down")
    g.add_argument('--table-max-lean', type=float, default=30.0,
                   help="deg the table's normal may lean sideways in the image (2-9 on the "
                        "head camera; the box's own sides, taken as the table, 62-180)")

    g = p.add_argument_group("box: is the pose on the box (outline_relief, mask_agreement)")
    g.add_argument('--min-outline', type=float, default=0.12,
                   help="share of the pose's outline that must stand out from behind it "
                        "(true poses on the recordings: 5th percentile 0.45-0.97 per "
                        "session; the pose sunk into the table: 0-0.06)")
    g.add_argument('--outline-min-n', type=int, default=30,
                   help="usable outline samples needed to judge it")
    g.add_argument('--outline-spacing', type=float, default=4.0, help="px between samples")
    g.add_argument('--outline-inside', type=int, default=12,
                   help="px inside the outline the box's face is read")
    g.add_argument('--outline-offset', type=int, default=8,
                   help="px outside the outline the depth behind it is read")
    g.add_argument('--outline-base', type=float, default=0.04,
                   help="m above the box's lowest point below which outline samples are "
                        "skipped: the edges it rests on")
    g.add_argument('--outline-step', type=float, default=0.03,
                   help="m deeper outside than inside that counts as standing out")
    g.add_argument('--outline-occluder', type=float, default=0.02,
                   help="m nearer than the pose that counts as something in front of it")
    g.add_argument('--no-complete', action='store_true',
                   help="registration: start every hypothesis at one centre, FoundationPose's "
                        "guess or the whole top face's, instead of each at its own centre "
                        "completed from the top face (complete_centres) -- what lets a box half "
                        "off the image register")
    g.add_argument('--face-tol', type=float, default=0.012,
                   help="m the top face seen may run past the box's side across it: more, and "
                        "the registration is refused (face_overhang; under the flat box's "
                        "2.1 cm between its long sides)")
    g.add_argument('--min-on-blob', type=float, default=0.6,
                   help="registration: share of the new pose's silhouette that must lie on "
                        "the detected box")
    g.add_argument('--verify-every', type=int, default=10,
                   help="while tracking, run the detector every N frames; a box it finds "
                        "away from the tracked pose is registered, and replaces the track "
                        "if that registration passes. 0 disables")

    g = p.add_argument_group("box: YOLO (optional, needs ultralytics)")
    g.add_argument('--yolo', metavar="WEIGHTS", nargs="?", const=DEFAULT_YOLO, default=None,
                   help="find the box with the YOLO segmentation model instead of by depth -- "
                        "when searching and in the --verify-every checks; the pose checks "
                        "are the same. Without a path: " + os.path.relpath(DEFAULT_YOLO, ROOT))
    g.add_argument('--yolo-conf', type=float, default=0.5, help="confidence a box needs")
    g.add_argument('--yolo-imgsz', type=int, default=640)
    g.add_argument('--yolo-every', type=int, default=2,
                   help="while tracking, compare the pose with YOLO's mask every N frames "
                        "(yolo_iou); below --yolo-min-iou the pose is not published until it "
                        "matches again, and the box is registered again on YOLO's mask")
    g.add_argument('--yolo-min-iou', type=float, default=0.75,
                   help="IoU of the pose's visible outline with YOLO's mask a pose needs, "
                        "at registration and while tracking (2026-10-28 clips: poses where "
                        "they should be 0.80-0.99, misplaced ones 0.62-0.69)")
    g.add_argument('--yolo-max-spread', type=float, default=1.0,
                   help="x the box's diagonal a YOLO mask's points may spread (95th percentile "
                        "from their median, mask_spread) and still be tried as the box; 0 "
                        "tries them all. Only steers the search -- the pose is checked against "
                        "every instance")
    g.add_argument('--yolo-keep-white', action='store_true',
                   help="keep the white test with --yolo. Off by default: YOLO's mask is the "
                        "appearance test then, and it holds in shade, where the box "
                        "measured 6-48%% white and the white test dropped the pose")

    g = p.add_argument_group("box: the table's edges (table_edges, TableMemory)")
    g.add_argument('--no-table', action='store_true', help="do not look for the table's edges")
    g.add_argument('--table-every', type=int, default=5,
                   help="measure them every N tracked frames (the memory carries them between)")
    g.add_argument('--table-step', type=int, default=2, help="use every Nth depth pixel (2: ~13 ms)")
    g.add_argument('--table-on-tol', type=float, default=0.012,
                   help="m from the plane a pixel may be and count as table (grows as 0.008 z^2)")
    g.add_argument('--table-below', type=float, default=0.04,
                   help="m below the table a pixel must be to count as the drop past an edge")
    g.add_argument('--table-min-len', type=float, default=0.10, help="m an edge must run")
    g.add_argument('--table-drop', type=float, default=0.20,
                   help="m below the surface the drop past an edge must reach (median): the "
                        "floor read 68-81 cm below the table, 52-59 below a chair seat")
    g.add_argument('--floor-below-camera', type=float, default=1.07,
                   help="m below the camera beyond which the surface the box stands on is the "
                        "floor: no table, no edges. The G1 head camera stood 1.26-1.29 m above "
                        "the floor; tables were 0.52-0.59 m below it, a chair seat and flight "
                        "cases 0.60-0.87. 0 disables (another camera)")
    g.add_argument('--table-agree-px', type=float, default=4.0,
                   help="px (median) the box's motion since the last check may misplace the "
                        "scene points the optical flow followed, for the box to count as having "
                        "stood still (TableMemory)")
    g.add_argument('--table-match', type=float, default=0.04,
                   help="m a new measurement of an edge may differ and still be averaged in")

    g = p.add_argument_group("box: registration and tracking")
    g.add_argument('--no-geometry', action='store_true',
                   help="register from FoundationPose's own grid, not box_hypotheses")
    g.add_argument('--no-reanchor', action='store_true',
                   help="keep refining from a pose found to be wrong, instead of "
                        "putting the tracker back on the last good one")
    g.add_argument('--depth-tol-z2', type=float, default=0.012,
                   help="m per m^2: the depth gates' tolerance grows to this x z^2 where that is "
                        "more than --depth-tol (1.5 cm), i.e. beyond ~1.1 m. Right poses of the "
                        "flat box (2026-11-17): 70%% of the box within 4 mm of the depth at 0.6 m, "
                        "14 mm at 1.25 m indoors, 21 mm at 1.35 m in the sun, where 1.5 cm left "
                        "55%% support and refused them. 0: fixed")
    g.add_argument('--turn-check', choices=("auto", "on", "off"), default="auto",
                   help="check the pose against itself turned 90 deg about Z (the two long "
                        "sides swapped; turned_better) at every registration and every "
                        "--verify-every tracked frames. auto: when those sides are within 15%% "
                        "(the flat box's 28.5 and 26.4 cm, not the 38.5 x 24.5 cm box)")
    g.add_argument('--rest-max-tilt', type=float, default=20.0,
                   help="deg a box axis may lean off the fitted table for that table to "
                        "count as the one the box rests on (table_under)")
    return p


WRONG = ("depth disagrees", "flat:", "not white", "% of the box is behind", "flat outline")
UP_EXCLUDE = np.ones((41, 41), np.uint8)      # px round the box left out of scene_up


def table_under(T, K, depth_m, half, dims, cfg, rng):
    """
    The table normal under the box, measured -- or (None, reason).

    The cube runner's estimate_up on a ring around the box's silhouette, plus
    what makes it the surface the box RESTS on: one box axis within
    --rest-max-tilt of the normal, and the centre half that side above it.
    While the box is in someone's hands neither holds, so nothing is learnt
    from whatever plane is behind it.
    """
    H, W = depth_m.shape
    sil = box_shape(half).silhouette(K, T, W, H)
    if sil is None or not sil[0].size:
        return None, "box out of view"
    m = np.zeros((H, W), np.uint8)
    m[sil[2]:sil[2] + sil[0].shape[0], sil[1]:sil[1] + sil[0].shape[1]] = sil[0]
    n, info = fp.estimate_up(depth_m, K, m, cfg, rng, cube_centre=T[:3, 3],
                             height_range=(dims.min() / 2 - 0.03, dims.max() / 2 + 0.03))
    if not info["ok"]:
        return None, info["reason"]
    a = np.abs(T[:3, :3].T @ n)
    k = int(np.argmax(a))
    if a[k] < np.cos(np.deg2rad(cfg.rest_max_tilt)):
        return None, f"box tilted {np.degrees(np.arccos(a[k])):.0f} deg off the plane"
    if abs(info["height"] - dims[k] / 2) > 0.03:
        return None, f"centre {info['height'] * 100:.0f} cm above it, not {dims[k] * 50:.0f}"
    return n, "ok"


def appearance_fn(cfg):
    return lambda patch: ((lambda hsv: ((hsv[..., 1] < cfg.white_s_max)
                                        & (hsv[..., 2] > cfg.white_v_min)))(
        cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))).astype(np.uint8) * 255


# ==============================================================================
# The loop: one function for live and replay
# ==============================================================================

def run(args, source, estimator=None, grid=None, out_dir=None, yolo=None):
    """
    Detect, register, track and publish, on frames from `source`. With
    estimator None (--detect-only) only the detector runs.

    A pose is published (valid) only when, in that frame, it passes the cube's
    gates and the outline, and -- for the frame it was registered in -- lies
    on the box the detector found. Every --verify-every frames the detector
    runs again while tracking; a box it finds away from the track is
    registered, and replaces the track if that registration passes.
    """
    import trimesh
    mesh = trimesh.load(args.mesh, force="mesh")
    half = mesh.extents / 2.0
    shape = box_shape(half)
    syms3, _ = load_symmetries(args.symmetry)
    dims = DIMS if np.allclose(mesh.extents[:2], DIMS[:2], atol=1e-3) else np.array(
        [mesh.extents[0], mesh.extents[1], mesh.extents[2] - 0.01])
    white = appearance_fn(args)
    # Nearly square in its two long sides: check every registration, and every
    # --verify-every tracked frames, against the pose turned 90 deg (turned_better).
    square = args.turn_check == "on" or (args.turn_check == "auto" and dims[1] / dims[0] > 0.85)
    if square:
        print(f"[box] long sides {dims[0] * 100:.1f} and {dims[1] * 100:.1f} cm: each registration, "
              f"and every {args.verify_every} tracked frames, is checked against the pose with "
              f"them swapped")
    if yolo is not None and not args.yolo_keep_white:
        args.min_green = 0.0               # YOLO's mask is the appearance test (yolo_iou)
    hyst = np.deg2rad(args.snap_hysteresis)

    socket = None
    if source is not None and not isinstance(source, Replay):
        import zmq
        socket = zmq.Context().socket(zmq.PUB)
        socket.bind(f"tcp://0.0.0.0:{args.port}")
        print(f"[ZMQ] publishing poses on tcp://0.0.0.0:{args.port}")

    writer, tele = None, None
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        tele = open(os.path.join(out_dir, "telemetry.jsonl"), "w")

    # T_co the published pose, T_good the last raw pose that passed (the tracker
    # goes back to it after a wrong frame), R_label the labelling the axes are
    # kept near (label_axes), fixed at the first registration.
    st = dict(state="SEARCH", T_co=None, T_good=None, R_label=None, up_cam=None,
              up_pending=None, up_votes=0, up_src="not measured",
              next_verify=0, yolo_ok=True, last_iou=-1.0, next_yolo_reg=0)
    good = bad = seq = n_snaps = n_reanchor = n_held = 0
    table_mem = TableMemory(args)
    st.update(table_miss=0, table_why="not measured yet")
    rng = np.random.default_rng(0)

    def ang(a, b):
        return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))

    def detect(fr):
        if yolo is not None:
            return detect_box_yolo(fr.bgr, fr.depth_m, fr.K, dims, args, yolo)
        return detect_box(fr.bgr, fr.depth_m, fr.K, dims, args)

    def det_up(det):
        """Up for a detection: its table's normal, else the one held, else camera -Y."""
        if det.get("plane") is not None:
            return det["plane"][0]
        return st["up_cam"] if st["up_cam"] is not None else np.array([0.0, -1.0, 0.0])

    def register(fr, rgb, mask, det):
        """Register on a detection and check the result: (T_raw, q, message)."""
        T_raw, n_hyp, secs = register_box(estimator, grid, fr, mask, det, dims, args)
        turn_note = ""
        if square:
            T_t, r0, r1 = turned_better(T_raw, fr.K, fr.depth_m, dims, mask)
            if T_t is not None:
                T_raw = T_t
                apply_pose(estimator, T_raw)
                stats["turned"] += 1
                turn_note = f" (long sides swapped back: depth {r0 * 1000:.1f} -> {r1 * 1000:.1f} mm)"
        stats["registrations"] += 1
        stats["reg_seconds"].append(secs)
        q = assess_box(T_raw, fr.K, fr.depth_m, rgb, half, args, shape, white,
                       need_outline=True, up_cam=det_up(det))
        over = top_face_too_wide(T_raw[:3, :3], mask, fr.depth_m, fr.K, dims, det, args.face_tol) \
            if q["ok"] else None
        if over is not None:
            q = dict(q, ok=False, reason=f"the top face seen is {over * 100:.1f} cm wider than "
                                         f"the box across it")
        if "conf" in det:                  # YOLO's mask: what is seen of the box
            iou = yolo_iou(T_raw, fr.K, fr.depth_m, half, mask, args)
            q["yolo_iou"] = iou
            if q["ok"] and iou < args.yolo_min_iou:
                q = dict(q, ok=False, reason=f"off YOLO's box (IoU {iou:.2f})")
        else:                              # the raised blob: box, and hands on it
            on_blob, _ = mask_agreement(T_raw, fr.K, half, mask)
            if q["ok"] and on_blob < args.min_on_blob:
                q = dict(q, ok=False, reason=f"off the detected box ({on_blob:.0%} on it)")
        return T_raw, q, (f"{n_hyp} hypotheses, {secs:.2f} s: "
                          + ("ok" if q["ok"] else q["reason"]) + turn_note)

    def start_track(T_raw, up):
        st["up_cam"] = up / np.linalg.norm(up)
        st.update(up_pending=None, up_votes=0, up_src="measured (detection)")
        if st["R_label"] is None:          # the first registration: +Z up, +X right
            T_co, _ = label_axes(T_raw, reference_frame(st["up_cam"]), None, hyst, syms3,
                                 st["up_cam"])
            st["R_label"] = T_co[:3, :3].copy()
        else:
            T_co, _ = label_axes(T_raw, st["R_label"], None, hyst, syms3, st["up_cam"])
        st.update(T_co=T_co, T_good=T_raw, state="TRACK", yolo_ok=True,
                  next_verify=seq + max(args.verify_every, 1))

    q = dict(reason="", ok=False)
    det = dict(reason="waiting for frames", area=0, top=0.0, axis=-1, white=0.0, z=0.0)
    rec, paused, last_reg, last_verify = None, False, "", ""
    stats = dict(frames=0, valid=0, registrations=0, reg_seconds=[], detected=0,
                 verified=0, switched=0, turned=0)
    window = "Box Tracker" + (f" - {source.name}" if source is not None else "")
    try:
        while True:
            if not paused:
                t0 = time.perf_counter()
                fr = source.read()
                if fr is None:
                    break
                rgb = cv2.cvtColor(fr.bgr, cv2.COLOR_BGR2RGB)
                depth_fp = np.where((fr.depth_m > args.z_min) & (fr.depth_m < args.z_max),
                                    fr.depth_m, 0.0)
                mask, snapped = None, False
                if st["state"] == "SEARCH" or estimator is None:
                    mask, det = detect(fr)
                    stats["detected"] += mask is not None
                    good = good + 1 if mask is not None else 0
                    if estimator is not None and mask is not None and good >= args.confirm:
                        T_raw, q, last_reg = register(fr, rgb, mask, det)
                        print(f"[frame {fr.index}] registration from {last_reg}")
                        if q["ok"]:
                            start_track(T_raw, det_up(det))
                            good, bad = 0, 0
                        else:
                            estimator.pose_last, good = None, 0
                else:
                    T_raw = estimator.track_one(rgb=rgb, depth=depth_fp, K=fr.K,
                                                iteration=args.fp_iters)
                    if square and seq % max(args.verify_every, 1) == 0:
                        # Tracking never swaps the long sides back by itself.
                        sil = silhouette_mask(T_raw, fr.K, half, fr.depth_m.shape[1],
                                              fr.depth_m.shape[0]).astype(np.uint8) * 255
                        T_t, r0, r1 = turned_better(T_raw, fr.K, fr.depth_m, dims, sil)
                        st["turn_votes"] = st.get("turn_votes", 0) + 1 if T_t is not None else 0
                        if st["turn_votes"] >= 2:           # twice running, then swap
                            print(f"[frame {fr.index}] long sides swapped back (depth "
                                  f"{r0 * 1000:.1f} -> {r1 * 1000:.1f} mm)")
                            T_raw = T_t
                            apply_pose(estimator, T_raw)
                            stats["turned"] += 1
                            st["turn_votes"] = 0
                    q = assess_box(T_raw, fr.K, fr.depth_m, rgb, half, args, shape, white,
                                   up_cam=st["up_cam"])
                    if yolo is None and args.verify_every > 0 and seq >= st["next_verify"]:
                        # Is the box the detector sees the one being tracked?
                        st["next_verify"] = seq + args.verify_every
                        m_v, d_v = detect(fr)
                        stats["verified"] += 1
                        if m_v is None:
                            last_verify = f"frame {fr.index}: detector saw no box ({d_v['reason']})"
                        else:
                            on_blob, of_blob = mask_agreement(T_raw, fr.K, half, m_v)
                            last_verify = (f"frame {fr.index}: {on_blob:.0%} of the pose on the "
                                           f"detected box, {of_blob:.0%} of it covered")
                            if on_blob < 0.5 and of_blob < 0.3:
                                T_new, q_new, msg = register(fr, rgb, m_v, d_v)
                                print(f"[frame {fr.index}] the detector's box is not the "
                                      f"tracked one ({last_verify}); registered there: {msg}")
                                last_reg = msg
                                if q_new["ok"]:
                                    T_raw, q = T_new, q_new
                                    start_track(T_raw, det_up(d_v))
                                    stats["switched"] += 1
                                else:
                                    # Keep the track; look again later, not every check.
                                    apply_pose(estimator, T_raw)
                                    st["next_verify"] = seq + 3 * args.verify_every
                    if (not q["ok"] and not args.no_reanchor and st["T_good"] is not None
                            and any(w in q["reason"] for w in WRONG)):
                        # FoundationPose's pose is wrong -- typically pulled off
                        # the box by a hand in front of it. Put the tracker back
                        # on the last good pose, and publish that pose if it
                        # still fits this frame: a box held still behind a hand
                        # keeps its pose; one that has moved fails the gates.
                        apply_pose(estimator, st["T_good"])
                        n_reanchor += 1
                        q_g = assess_box(st["T_good"], fr.K, fr.depth_m, rgb, half, args,
                                         shape, white, up_cam=st["up_cam"])
                        if q_g["ok"]:
                            T_raw, q = st["T_good"], dict(q_g, reason="ok (last good pose)")
                            n_held += 1
                    if yolo is not None and seq % max(args.yolo_every, 1) == 0:
                        # Is the pose where YOLO sees the box? A pose on the box
                        # but misplaced passes the depth checks; it does not
                        # match the mask. Then register again on the mask, and
                        # take that pose if it passes everything.
                        # Every box it sees: the pose is checked against the one it
                        # matches best, so a false alarm the model is surer of
                        # does not fail a pose on the box.
                        inst = yolo_instances(yolo, fr.bgr)
                        stats["verified"] += 1
                        if not inst:
                            last_verify = f"frame {fr.index}: YOLO saw no box"
                        else:
                            st["last_iou"] = max(yolo_iou(T_raw, fr.K, fr.depth_m, half, m_k, args)
                                                 for m_k, _ in inst)
                            st["yolo_ok"] = st["last_iou"] >= args.yolo_min_iou
                            last_verify = (f"frame {fr.index}: pose vs YOLO's box IoU "
                                           f"{st['last_iou']:.2f}"
                                           + (f" (best of {len(inst)})" if len(inst) > 1 else ""))
                            if not st["yolo_ok"] and seq >= st["next_yolo_reg"]:
                                st["next_yolo_reg"] = seq + max(args.verify_every, 1)
                                m2, d2 = detect_box_yolo(fr.bgr, fr.depth_m, fr.K, dims, args,
                                                         yolo, pre=inst)
                                if m2 is not None:
                                    T_new, q_new, msg = register(fr, rgb, m2, d2)
                                    print(f"[frame {fr.index}] pose off YOLO's box ({last_verify});"
                                          f" registered on it: {msg}")
                                    last_reg = msg
                                    if q_new["ok"]:
                                        T_raw, q = T_new, q_new
                                        start_track(T_raw, det_up(d2))
                                        st["last_iou"] = q_new.get("yolo_iou", -1.0)
                                        stats["switched"] += 1
                                    else:
                                        apply_pose(estimator, T_raw)
                    if yolo is not None and q["ok"] and not st["yolo_ok"]:
                        q = dict(q, ok=False, reason=f"off YOLO's box (IoU {st['last_iou']:.2f})")
                    if q["ok"]:
                        # "up": the table's normal, measured every --plane-every
                        # frames from the whole frame with the box left out
                        # (scene_up) -- or, when no table is in view, from the
                        # plane the box rests on (table_under) -- and held fixed
                        # in between. It never rides with the box, which a hand
                        # may be turning. A fit near the held normal refines it;
                        # one far from it is believed after --up-confirm fits
                        # agree with each other.
                        up_cam = st["up_cam"]
                        if args.plane_every > 0 and seq % args.plane_every == 0:
                            excl = cv2.dilate(silhouette_mask(
                                T_raw, fr.K, half, fr.depth_m.shape[1],
                                fr.depth_m.shape[0]).astype(np.uint8), UP_EXCLUDE) > 0
                            n_up, why_up = scene_up(fr.depth_m, fr.K, excl, args)
                            src = "table"
                            if n_up is None:
                                n_up, why_up = table_under(T_raw, fr.K, fr.depth_m, half, dims,
                                                           args, rng)
                                src = "under the box"
                            if n_up is None:
                                st["up_src"] = f"held ({why_up})"
                            elif ang(n_up, up_cam) <= args.up_max_jump:
                                up_cam = up_cam + n_up
                                up_cam /= np.linalg.norm(up_cam)
                                st.update(up_pending=None, up_votes=0, up_src=f"measured ({src})")
                            else:
                                if st["up_pending"] is not None and \
                                        ang(n_up, st["up_pending"]) <= args.up_max_jump:
                                    st["up_votes"] += 1
                                else:
                                    st["up_pending"], st["up_votes"] = n_up, 1
                                st["up_src"] = (f"new table normal? "
                                                f"{st['up_votes']}/{args.up_confirm}")
                                if st["up_votes"] >= args.up_confirm:
                                    print(f"[frame {fr.index}] table normal re-acquired "
                                          f"({ang(st['up_pending'], up_cam):.0f} deg from "
                                          f"the held one)")
                                    up_cam = st["up_pending"]
                                    st.update(up_pending=None, up_votes=0,
                                              up_src="re-acquired")
                        st["up_cam"] = up_cam
                        T_co, snapped = label_axes(T_raw, st["R_label"], st["T_co"][:3, :3],
                                                   hyst, syms3, up_cam)
                        st["T_co"], st["T_good"] = T_co, T_raw
                        n_snaps += snapped
                        bad = 0
                        if not args.no_table:
                            table_mem.follow(T_co, fr)      # carry the edges to this frame
                        if not args.no_table and seq % max(args.table_every, 1) == 0:
                            # The table's edges (TableMemory): measured while the
                            # box stands on the table, carried from check to check
                            # by how the camera moved -- so they stay on the table
                            # when the box is moved, and known out of view.
                            tm = table_edges(fr.depth_m, fr.K, T_co, up_cam, half, args)
                            if tm["plane"] is not None and is_floor(tm["plane"], args):
                                table_mem.reset()   # the box is on the floor: no table
                                st.update(table_miss=1, table_why="the box is on the floor")
                            else:
                                standing = tm["plane"] is not None and resting_on(
                                    T_co, tm["plane"], dims, args)
                                table_mem.update(T_co, tm if standing else None, fr,
                                                 silhouette_mask(T_co, fr.K, half,
                                                                 fr.depth_m.shape[1],
                                                                 fr.depth_m.shape[0]))
                                st.update(table_miss=0, table_why="ok" if standing else (
                                    tm["reason"] if tm["plane"] is None
                                    else "the box is not standing on it"))
                    else:
                        bad += 1
                        if bad >= args.lost_after:
                            print(f"[frame {fr.index}] lost after {bad} bad frames "
                                  f"({q['reason']}); searching")
                            estimator.pose_last = None
                            st.update(state="SEARCH", T_co=None, T_good=None)
                            good = 0

                state, T_co, up_cam = st["state"], st["T_co"], st["up_cam"]
                valid = bool(estimator is not None and state == "TRACK" and q["ok"])
                stats["frames"] += 1
                stats["valid"] += valid
                payload = {
                    "valid": valid, "t_capture": fr.t_capture, "t_send": time.time(),
                    "seq": seq, "frame": fr.index, "state": state, "target": "box",
                    "reason": q["reason"] if state == "TRACK" else det["reason"],
                    "snapped": bool(snapped),
                    "quality": {k: round(float(q.get(k, 0.0)), 4) for k in
                                ("support", "contradict", "occluded", "green",
                                 "in_frame", "evidence", "depth_frac", "relief", "outline")},
                    "yolo_iou": round(float(st["last_iou"]), 3) if yolo is not None else None,
                }
                table_plane, table_lines = None, []
                if valid and not args.no_table and st["table_miss"] == 0:
                    table_plane, table_lines = table_mem.in_camera(T_co)
                    if not table_lines:              # a table is a surface with an edge seen
                        table_plane = None
                if valid:
                    payload["T_cam_obj"] = T_co.tolist()
                    payload["up_cam"] = np.round(up_cam, 5).tolist()   # the table's up
                    # The table's edges, camera frame, metres. dist: from the
                    # camera's foot on the table plane to the edge's line, + when
                    # the camera is off the table past it; dist_edge: to the
                    # nearest point of the edge. seen: measured in the latest
                    # check (else held from earlier ones, e.g. out of view now).
                    payload["table"] = None if table_plane is None else {
                        "plane": [round(float(v), 5) for v in table_plane[0]]
                                 + [round(float(table_plane[1]), 5)],
                        "edges": [{"p0": np.round(L["P0"], 4).tolist(),
                                   "p1": np.round(L["P1"], 4).tolist(),
                                   "outward": np.round(L["out"], 4).tolist(),
                                   "dist": round(L["dist"], 4),
                                   "dist_edge": round(L["dist_edge"], 4),
                                   "seen": bool(L["seen"]), "hits": int(L["hits"])}
                                  for L in table_lines],
                        "nearest_edge": round(min(L["dist_edge"] for L in table_lines), 4)
                                        if table_lines else None,
                        # how the edges were carried since the last check: "box"
                        # (it stood still), "scene" (it was moved), "box?" (no scene)
                        "carried_by": table_mem.mode,
                    }
                    if args.no_table:
                        payload.pop("table")        # --no-table: no table in the payload at all
                if socket is not None:
                    socket.send_json(payload)
                if tele is not None:
                    tele.write(json.dumps(payload) + "\n")
                seq += 1
                fps = 1.0 / max(time.perf_counter() - t0, 1e-6)

                disp = fr.bgr.copy()
                if state == "TRACK" and T_co is not None:
                    col = (0, 255, 0) if valid else (0, 165, 255)
                    if valid:
                        draw_table_edges(disp, fr.K, table_lines)
                        draw_3d_bounding_box(disp, fr.K, T_co, half, col)
                        draw_projected_axes(disp, fr.K, T_co, 0.12, 3)
                    put(disp, f"TRACK box  {fps:4.1f} fps  dist "
                              f"{np.linalg.norm(T_co[:3, 3]) * 100:5.1f} cm  frame {fr.index}",
                        0, col)
                    o = q.get("outline", -1.0)
                    put(disp, f"support {q['support']:4.0%}  occl {q['occluded']:4.0%}  "
                              f"outline {'n/a' if o < 0 else f'{o:.0%}'}  "
                              f"white {q['green']:4.0%}  inframe {q['in_frame']:4.0%}", 1)
                    put(disp, f"snaps {n_snaps}   up: {st['up_src']}   back on last good "
                              f"pose x{n_reanchor}", 2, scale=0.5)
                    if not valid:
                        put(disp, f"NOT PUBLISHED: {q['reason']}  (bad {bad}/{args.lost_after})",
                            3, (0, 140, 255))
                    elif last_verify:
                        put(disp, f"check: {last_verify}", 3, scale=0.45)
                    if valid and not args.no_table:
                        if table_lines:
                            nr = min(table_lines, key=lambda L: L["dist_edge"])
                            put(disp, f"table: {len(table_lines)} edge(s), "
                                      f"{sum(L['seen'] for L in table_lines)} in this check; "
                                      f"nearest {nr['dist_edge'] * 100:.0f} cm "
                                      f"(camera {'off' if nr['dist'] > 0 else 'over'} it by "
                                      f"{abs(nr['dist']) * 100:.0f} cm); carried by the "
                                      f"{'box' if table_mem.mode != 'scene' else 'scene'}",
                                  4, (0, 0, 255), 0.5)
                        else:
                            put(disp, f"table: none ({st['table_why'] if st['table_why'] != 'ok' else 'no edge with a drop to the floor seen yet'})",
                                4, scale=0.5)
                else:
                    if mask is not None:
                        disp[mask > 0] = (0.5 * disp[mask > 0]
                                          + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
                    put(disp, f"{'DETECT' if estimator is None else 'SEARCH'} box  {fps:4.1f}"
                              f" fps  frame {fr.index}", 0, (0, 165, 255))
                    put(disp, det["reason"], 1,
                        (0, 255, 0) if det["reason"] == "ok" else (0, 165, 255))
                    put(disp, f"blob {det['area']} px  top {det['top'] * 100:.1f} cm above the "
                              f"table  -> {'XYZ'[det['axis']] if det['axis'] >= 0 else '-'} up  "
                              f"white {det['white']:.0%}  confirm {good}/{args.confirm}", 2,
                        scale=0.5)
                    if last_reg:
                        put(disp, f"last registration: {last_reg}", 3, scale=0.5)
                if out_dir:
                    if writer is None:
                        writer = cv2.VideoWriter(os.path.join(out_dir, "display.mp4"),
                                                 cv2.VideoWriter_fourcc(*"mp4v"),
                                                 getattr(source, "fps", 30.0),
                                                 (disp.shape[1], disp.shape[0]))
                    writer.write(disp)
                if rec is not None:
                    rec.add(disp, payload, fr.bgr, fr.depth_u16)

            if not args.no_gui:
                cv2.imshow(window, disp)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    break
                elif key == ord(' ') and isinstance(source, Replay):
                    paused = not paused
                elif key == ord('n') and estimator is not None:
                    estimator.pose_last = None
                    st.update(state="SEARCH", T_co=None, T_good=None)
                    good, bad = 0, 0
                elif key == ord('r') and rec is None:
                    rec = Recorder(args.record_dir, args.record_fps,
                                   (fr.bgr.shape[1], fr.bgr.shape[0]), args.record_raw,
                                   fr.K, fr.depth_scale)
                    print(f"[Recorder] recording to {rec.dir}")
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
        if tele is not None:
            tele.close()
        if rec is not None:
            print(f"[Recorder] saved {rec.close()[0]}")
        if not args.no_gui:
            cv2.destroyAllWindows()
    stats.update(snaps=n_snaps, held=n_held)
    return stats


# ==============================================================================
# Self-test: no camera, no GPU
# ==============================================================================

def selftest():
    import tempfile
    import shutil
    import trimesh
    from scipy.spatial.transform import Rotation as R
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")

    cfg = build_parser().parse_args([])
    mesh = trimesh.load(cfg.mesh, force="mesh")
    bulge = (mesh.extents[2] - DIMS[2]) / 2
    check(f"mesh: {' x '.join(f'{v * 100:g}' for v in DIMS)} cm plus the flap bulge "
          f"({bulge * 1000:.0f} mm), watertight",
          np.allclose(mesh.extents[:2], DIMS[:2], atol=3e-4) and 0 <= bulge <= 0.006
          and mesh.is_watertight, f"{np.round(mesh.extents * 100, 2)} cm")
    S3, S4 = load_symmetries(cfg.symmetry)
    check("4 symmetry rotations (D2), all proper", len(S3) == 4 and all(
        abs(np.linalg.det(S) - 1) < 1e-9 for S in S3))

    # A synthetic scene: the box lying on a table seen from the head camera.
    W, H = 848, 480
    K = K_from(*HEAD_K)
    up_w = np.array([0.0, 0.0, 1.0])
    cam_R = R.from_euler("x", -125, degrees=True).as_matrix()        # looking down ~35 deg
    eye = np.array([0.0, -0.55, 0.55])

    def render(T_wo, dims, occlude=None):
        """Ray-cast the box and the table plane z=0 (world) into depth + colour."""
        u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
        d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
        d_w = d_cam @ cam_R.T
        t_tab = -eye[2] / d_w[..., 2]
        T_cw = make_T(cam_R.T, -cam_R.T @ eye)
        T_co = T_cw @ T_wo
        z_box = fp.ray_box_depth(K, T_co, dims / 2, u.ravel(), v.ravel()).reshape(H, W)
        z_tab = np.where(t_tab > 0, t_tab, np.inf)         # d_cam[...,2] == 1 so t is depth
        z = np.fmin(np.nan_to_num(z_box, nan=np.inf), z_tab)
        bgr = np.full((H, W, 3), (135, 137, 136), np.uint8)
        on_box = np.isfinite(z_box) & (z_box <= z_tab)
        bgr[on_box] = (135, 132, 132)
        if occlude is not None:
            z[occlude] = 0.25
            bgr[occlude] = (40, 60, 90)
        z[~np.isfinite(z)] = 0
        return bgr, z.astype(np.float32), T_co

    T_wo = make_T(R.from_euler("z", 25, degrees=True).as_matrix(), [0.05, 0.10, DIMS[2] / 2])
    bgr, dep, T_co = render(T_wo, DIMS)
    m, info = detect_box(bgr, dep, K, DIMS, cfg)
    check("detects the box lying on the table, Z up",
          m is not None and info["axis"] == 2 and abs(info["top"] - DIMS[2]) < 0.01,
          f"{info['reason']}, top {info['top'] * 100:.1f} cm")
    if m is not None:
        Rs, centre = box_hypotheses(m, dep, K, DIMS, info)
        near = min(np.degrees(np.arccos(np.clip((np.trace(S @ Rh.T @ T_co[:3, :3]) - 1) / 2,
                                                -1, 1))) for Rh in Rs for S in S3)
        check(f"{len(Rs)} geometric hypotheses, one within 2 deg of the truth (mod D2)",
              len(Rs) <= 12 and near < 2.0, f"nearest {near:.2f} deg")
        check("centre from the top face within 1 cm",
              centre is not None and np.linalg.norm(centre - T_co[:3, 3]) < 0.01,
              "" if centre is None else f"{np.linalg.norm(centre - T_co[:3, 3]) * 1000:.1f} mm")

        # The box half off the image (the head camera close to it): brought towards
        # the camera until under half of it is in frame, cut by the bottom edge.
        plane_c = (cam_R.T @ up_w, float(up_w @ eye))
        for y in np.arange(0.10, -0.40, -0.01):
            T_cut = make_T(R.from_euler("z", 25, degrees=True).as_matrix(), [0.05, y, DIMS[2] / 2])
            bgr_c, dep_c, T_cc = render(T_cut, DIMS)
            inf = fp.shape_silhouette(K, T_cc, fp.box_corners(DIMS / 2), W, H)[3]
            if inf < 0.45:
                break
        u_, v_ = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
        zb = fp.ray_box_depth(K, T_cc, DIMS / 2, u_.ravel(), v_.ravel()).reshape(H, W)
        vis = (np.isfinite(zb) & (np.abs(zb - dep_c) < 1e-6)).astype(np.uint8) * 255
        info_c = dict(plane=plane_c, top=DIMS[2], axis=2)
        Rs_c, _ = box_hypotheses(vis, dep_c, K, DIMS, info_c)
        err = [min(np.degrees(fp.geodesic_angle(S @ Rh.T @ T_cc[:3, :3])) for S in S3) for Rh in Rs_c]
        i_best = int(np.argmin(err))
        check(f"box {inf:.0%} in frame, cut by the image edge: a hypothesis within 3 deg "
              f"(the face's own edges give the turn)", err[i_best] < 3.0, f"{err[i_best]:.1f} deg")
        C = complete_centres(vis, dep_c, K, DIMS, info_c, Rs_c)
        v_, u_ = np.nonzero(vis)
        mid = np.linalg.inv(K) @ np.array([(u_.min() + u_.max()) / 2, (v_.min() + v_.max()) / 2, 1.0]) \
            * float(np.median(dep_c[vis > 0]))          # FoundationPose's own guess
        e_c = np.linalg.norm(C[i_best] - T_cc[:3, 3]) * 1000
        e_m = np.linalg.norm(mid - T_cc[:3, 3]) * 1000
        check("...its centre completed from the top face within 15 mm, where the middle of what is "
              "seen is far off", e_c < 15 and e_m > 50, f"completed {e_c:.0f} mm, middle {e_m:.0f} mm")
        Rz90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        o_t = face_overhang(T_cc[:3, :3], vis, dep_c, K, DIMS, info_c)
        o_s = face_overhang(T_cc[:3, :3] @ Rz90, vis, dep_c, K, DIMS, info_c)
        check("...the top face seen fits the true pose's sides, not the long sides swapped "
              "(face_overhang)", o_t <= cfg.face_tol < o_s,
              f"runs past them by {o_t * 100:.1f} cm, swapped {o_s * 100:.1f} cm")
        sw_t = top_face_too_wide(T_cc[:3, :3], vis, dep_c, K, DIMS, info_c, cfg.face_tol)
        sw_s = top_face_too_wide(T_cc[:3, :3] @ Rz90, vis, dep_c, K, DIMS, info_c, cfg.face_tol)
        sw_n = top_face_too_wide(T_cc[:3, :3] @ Rz90, vis, dep_c, K, DIMS, dict(info_c, axis=-1), cfg.face_tol)
        check("...the registration with the sides swapped is refused, the true one is not, and none "
              "where the geometry read no face it rests on (top_face_too_wide)",
              sw_t is None and sw_s is not None and sw_n is None, f"{sw_t}, {sw_s}, {sw_n}")

        # The box lying flat on a 10 cm block (2026-11-27 capture), and cut off too: its top
        # is no box side's height above the table, so the axis comes from the flat top.
        for y in np.arange(0.10, -0.40, -0.01):
            T_r = make_T(R.from_euler("z", 25, degrees=True).as_matrix(), [0.05, y, 0.10 + DIMS[2] / 2])
            bgr_r, dep_r, T_rc = render(T_r, DIMS)
            if fp.shape_silhouette(K, T_rc, fp.box_corners(DIMS / 2), W, H)[3] < 0.5:
                break
        uu, vv = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
        zr = fp.ray_box_depth(K, T_rc, DIMS / 2, uu.ravel(), vv.ravel()).reshape(H, W)
        vis_r = (np.isfinite(zr) & (np.abs(zr - dep_r) < 1e-6)).astype(np.uint8) * 255
        m_r, info_r = detect_box_yolo(bgr_r, dep_r, K, DIMS, cfg, None, pre=[(vis_r, 0.9)])
        ok_r = m_r is not None and info_r.get("raised") and info_r["axis"] == 2
        check("a box lying flat on a 10 cm block, half off the image: its vertical axis from its "
              "flat top", ok_r, f"top {info_r.get('top', 0) * 100:.1f} cm, axis {info_r.get('axis')}")
        if ok_r:
            Rs_r, _ = box_hypotheses(m_r, dep_r, K, DIMS, info_r)
            er = [min(np.degrees(fp.geodesic_angle(S @ Rh.T @ T_rc[:3, :3])) for S in S3) for Rh in Rs_r]
            C_r = complete_centres(m_r, dep_r, K, DIMS, info_r, Rs_r)
            e_r = np.linalg.norm(C_r[int(np.argmin(er))] - T_rc[:3, 3]) * 1000
            check("...a hypothesis within 3 deg, its completed centre within 15 mm",
                  min(er) < 3.0 and e_r < 15, f"{min(er):.1f} deg, {e_r:.0f} mm")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        def gates(T, d=dep, c=rgb, need=False):
            return assess_box(T, K, d, c, DIMS / 2, cfg, box_shape(DIMS / 2),
                              appearance_fn(cfg), need_outline=need, up_cam=cam_R.T @ up_w)

        q = gates(T_co, need=True)
        check("the true pose passes the gates, its outline stands out", q["ok"]
              and q["outline"] > 0.3, f"{q['reason']}; support {q['support']:.0%} outline "
                                      f"{q['outline']:.0%}")
        up_c = cam_R.T @ up_w
        # Sunk part way, the real box in front of the pose reads as an occluder,
        # and the occlusion tolerance lets it through: up to 8 cm of the 21 cm box,
        # ~7.6 cm of the 9.5 cm flat box (refinement pulls it back up onto the
        # depth). Deeper, the 21 cm box fails as standing too little proud (and
        # is put back on its last good pose); the flat box as too little seen.
        sink = min(0.15, 0.9 * DIMS[2])
        sunk = T_co.copy()
        sunk[:3, 3] -= up_c * sink
        qs = gates(sunk)
        check(f"a pose sunk {sink * 100:.0f} cm into the table fails",
              not qs["ok"] and (any(w in qs["reason"] for w in WRONG)
                                or "no usable depth" in qs["reason"]), qs["reason"])
        # Session 143534's false pose: on a bare stretch of table, sunk until its
        # top face lies in the table -- depth agrees, it is as white as the box.
        bgr_t, dep_t, _ = render(make_T(np.eye(3), [5.0, 5.0, -1.0]), DIMS)   # no box
        flush = T_co.copy()
        flush[:3, 3] -= up_c * DIMS[2]
        qf = gates(flush, dep_t, cv2.cvtColor(bgr_t, cv2.COLOR_BGR2RGB))
        check("a pose lying in a bare table (top face flush with it) fails on its outline",
              not qf["ok"] and "flat outline" in qf["reason"],
              f"{qf['reason']}; support {qf['support']:.0%}")
        on_b, of_b = mask_agreement(T_co, K, DIMS / 2, m)
        T_off = T_co.copy()
        T_off[:3, 3] += cam_R.T @ np.array([0.45, 0.0, 0.0])
        check("the true pose lies on the detected box, one 45 cm aside does not",
              on_b > 0.85 and of_b > 0.9 and mask_agreement(T_off, K, DIMS / 2, m)[0] < 0.2,
              f"{on_b:.0%} / {of_b:.0%}")
        # A hand (25 cm from the camera) over the middle of the box.
        sil = silhouette_mask(T_co, K, DIMS / 2, W, H)
        ys, xs = np.nonzero(sil)
        hand = np.zeros((H, W), bool)
        hand[ys.min():ys.max() + 1, int(np.percentile(xs, 20)):int(np.percentile(xs, 75))] = True
        bgr_h, dep_h, _ = render(T_wo, DIMS, occlude=hand)
        qh = gates(T_co, dep_h, cv2.cvtColor(bgr_h, cv2.COLOR_BGR2RGB))
        check(f"the true pose behind a hand covering {(hand & sil).sum() / sil.sum():.0%} of "
              f"it still passes", qh["ok"], f"{qh['reason']}; occluded {qh['occluded']:.0%}")
        # yolo_iou: YOLO's mask is what is seen of the box.
        seen = (sil & ~hand).astype(np.uint8) * 255
        T_half = T_co.copy()
        T_half[:3, 3] += cam_R.T @ np.array([DIMS[0] / 2, 0.0, 0.0])
        i_ok = yolo_iou(T_co, K, dep, DIMS / 2, sil.astype(np.uint8) * 255, cfg)
        i_hand = yolo_iou(T_co, K, dep_h, DIMS / 2, seen, cfg)
        i_off = yolo_iou(T_half, K, dep, DIMS / 2, sil.astype(np.uint8) * 255, cfg)
        check("yolo_iou: the true pose matches the box's mask, behind a hand too; one half "
              "a box aside does not", i_ok > 0.95 and i_hand > 0.9 and i_off < cfg.yolo_min_iou,
              f"{i_ok:.2f} / {i_hand:.2f} / {i_off:.2f}")

        # The published axes. FoundationPose may return any of the 4 labellings.
        Tc = label_axes(T_co @ make_T(np.diag([-1.0, 1, -1]), np.zeros(3)),
                        reference_frame(up_c), None, np.deg2rad(90), S3, up_c)[0]
        check("first registration: +Z up whichever D2 branch FoundationPose returned",
              Tc[:3, 2] @ up_c > 0.99)
        T_side = make_T(cam_R.T, -cam_R.T @ eye) @ make_T(
            R.from_euler("x", 90, degrees=True).as_matrix(), [0.0, 0.1, DIMS[1] / 2])
        ups = [_vertical_sign(label_axes(T_side @ make_T(S, np.zeros(3)), reference_frame(up_c),
                                         None, np.deg2rad(90), S3, up_c)[0][:3, :3], up_c)
               for S in S3]
        check("on its side, its vertical axis is published pointing UP, from any branch",
              all(u > 0 for u in ups), f"{ups}")

        def turn(axis_w, total, yaw0=0.0, step=3.0):
            """Turn the box by `total` deg about a world axis through its centre,
            feeding label_axes a random D2 branch each frame: (snaps at, final T)."""
            rr = np.random.default_rng(1)
            T_w0 = make_T(R.from_euler("z", yaw0, degrees=True).as_matrix(), T_wo[:3, 3])
            T_cw = make_T(cam_R.T, -cam_R.T @ eye)
            T0 = T_cw @ T_w0
            R_lab = label_axes(T0, reference_frame(up_c), None, np.deg2rad(90), S3, up_c)[0]
            prev, snaps = R_lab, []
            for a in np.arange(step, total + 1e-9, step):
                Rw = R.from_rotvec(np.deg2rad(a) * np.asarray(axis_w, float)).as_matrix()
                Tf = T_cw @ make_T(Rw @ T_w0[:3, :3], T_w0[:3, 3])
                Tf = Tf @ make_T(S3[rr.integers(4)], np.zeros(3))
                prev, sn = label_axes(Tf, R_lab[:3, :3], prev[:3, :3], np.deg2rad(90), S3, up_c)
                if sn:
                    snaps.append(round(float(a)))
            return snaps, prev, R_lab

        def same(A, B):
            return fp.geodesic_angle(A[:3, :3].T @ B[:3, :3]) < np.deg2rad(1.0)

        for name, axis in (("turned on the table", (0, 0, 1)), ("rolled over", (1, 0, 0))):
            s90, T90, T0l = turn(axis, 90)
            s180, T180, _ = turn(axis, 180)
            check(f"{name} 90 deg: the axes turn with it, no switch; 180 deg: one switch, "
                  f"back to the first axes",
                  not s90 and len(s180) == 1 and same(T180, T0l) and not same(T90, T0l),
                  f"switches at {s90} / {s180} deg")
        s, _, _ = turn((0, 0, 1), 90, yaw0=60.0)
        check("first seen 60 deg from the camera's right, turned 90 deg: no switch "
              "(the camera-referenced rule switched after 54)", not s, f"switches at {s}")
        rng = np.random.default_rng(0)
        n_t, why_t = table_under(T_co, K, dep, DIMS / 2, DIMS, cfg, rng)
        check("table re-fit: the box rests on it, normal = up",
              n_t is not None and n_t @ up_c > 0.999, why_t)
        T_lift = make_T(R.from_euler("x", 35, degrees=True).as_matrix() @ T_wo[:3, :3],
                        T_wo[:3, 3] + [0.0, 0.0, 0.12])            # tilted, 12 cm up, in hand
        bgr_l, dep_l, T_col = render(T_lift, DIMS)
        n_l, why_l = table_under(T_col, K, dep_l, DIMS / 2, DIMS, cfg, rng)
        check("...and nothing is learnt while the box is lifted and tilted", n_l is None, why_l)
        ex = cv2.dilate(silhouette_mask(T_col, K, DIMS / 2, W, H).astype(np.uint8),
                        UP_EXCLUDE) > 0
        n_s, why_s = scene_up(dep_l, K, ex, cfg)
        check("up from the whole frame, the box left out: the table's, while the box is "
              "lifted and tilted", n_s is not None and n_s @ up_c > 0.999, why_s)
        check("a plane leaning sideways in the image (a box side) is not a table",
              table_like(up_c, cfg) and not table_like(
                  R.from_euler("z", 60, degrees=True).as_matrix() @ up_c, cfg))

    T_st = make_T(R.from_euler("y", 90, degrees=True).as_matrix(), [0.0, 0.12, DIMS[0] / 2])
    bgr2, dep2, T_co2 = render(T_st, DIMS)
    m2, i2 = detect_box(bgr2, dep2, K, DIMS, cfg)
    check("standing on end: detected, X up", m2 is not None and i2["axis"] == 0,
          f"{i2['reason']}, top {i2['top'] * 100:.1f} cm")
    flat = np.zeros_like(dep)
    bgr_e, dep_e, _ = render(make_T(np.eye(3), [5.0, 5.0, -1.0]), DIMS)   # box out of view
    m3, i3 = detect_box(bgr_e, dep_e, K, DIMS, cfg)
    check("an empty table: no box", m3 is None, i3["reason"])
    small = np.array([0.10, 0.08, 0.06])
    m4, i4 = detect_box(*render(make_T(np.eye(3), [0.0, 0.1, 0.03]), small)[:2], K, DIMS, cfg)
    check("a smaller box on the table is not this box", m4 is None, i4["reason"])
    m5, _ = detect_box(bgr, flat, K, DIMS, cfg)
    check("no depth: no box", m5 is None)

    # The table's edges: a 1.2 x 0.8 m top 0.75 m above the floor, the box on it.
    TAB = (-0.6, 0.6, -0.3, 0.5)                      # x0, x1, y0, y1 (world, m)

    def render_table(T_wo, eye_):
        u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
        d_w = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)],
                       -1) @ cam_R.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t_tab = -eye_[2] / d_w[..., 2]
            t_fl = (-0.75 - eye_[2]) / d_w[..., 2]
        X = eye_ + t_tab[..., None] * d_w
        on_top = (t_tab > 0) & (X[..., 0] >= TAB[0]) & (X[..., 0] <= TAB[1]) \
            & (X[..., 1] >= TAB[2]) & (X[..., 1] <= TAB[3])
        T_co_ = make_T(cam_R.T, -cam_R.T @ eye_) @ T_wo
        z_box = fp.ray_box_depth(K, T_co_, DIMS / 2, u.ravel(), v.ravel()).reshape(H, W)
        z = np.fmin(np.nan_to_num(z_box, nan=np.inf),
                    np.fmin(np.where(on_top, t_tab, np.inf), np.where(t_fl > 0, t_fl, np.inf)))
        z[~np.isfinite(z)] = 0
        return z.astype(np.float32), T_co_

    def texture(eye_, z):
        """A colour image of the scene with a pattern fixed in the world (5 cm cells), for
        TableMemory's image-feature test of whether the camera moved."""
        u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
        Xw = eye_ + z[..., None] * (np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1],
                                              np.ones_like(u)], -1) @ cam_R.T)
        c = np.floor(Xw / 0.05).astype(np.int64)
        g = ((c[..., 0] * 73856093) ^ (c[..., 1] * 19349663) ^ (c[..., 2] * 83492791)) % 160 + 60
        return cv2.cvtColor(np.where(z > 0, g, 0).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    T_on = make_T(R.from_euler("z", 25, degrees=True).as_matrix(), [0.05, 0.10, DIMS[2] / 2])
    up_c = cam_R.T @ up_w
    front = cam_R.T @ np.array([0.0, -1.0, 0.0])       # the front edge's outward direction
    eye_far = np.array([0.0, -0.95, 0.55])              # 65 cm back from the front edge
    dep_t, T_ct = render_table(T_on, eye_far)
    tm = table_edges(dep_t, K, T_ct, up_c, DIMS / 2, cfg)
    fe = [L for L in tm["lines"] if L["out"] @ front > np.cos(np.deg2rad(3))]
    dist = edge_distances(fe[0]["P0"], fe[0]["P1"], fe[0]["out"], tm["plane"])[0] if fe else 0
    check("table edges: the front edge found, facing the camera, the camera 65 cm off it",
          len(fe) == 1 and abs(dist - 0.65) < 0.01 and resting_on(T_ct, tm["plane"], DIMS, cfg),
          f"{len(tm['lines'])} edge(s); front {dist * 100:.1f} cm")
    from types import SimpleNamespace

    def step(m_, T_wo, eye_, check_):
        """One frame: follow; on a check, measure and update."""
        dep_, T_ = render_table(T_wo, eye_)
        fr_ = SimpleNamespace(bgr=texture(eye_, dep_), depth_m=dep_, K=K)
        m_.follow(T_, fr_)
        if check_:
            tm_ = table_edges(dep_, K, T_, up_c, DIMS / 2, cfg)
            stand = tm_["plane"] is not None and resting_on(T_, tm_["plane"], DIMS, cfg)
            m_.update(T_, tm_ if stand else None, fr_, silhouette_mask(T_, K, DIMS / 2, W, H))
        _, held_ = m_.in_camera(T_)
        f_ = [L for L in held_ if L["out"] @ front > np.cos(np.deg2rad(5))]
        return (f_[0]["dist"] if f_ else None), (f_[0]["seen"] if f_ else None)

    def lerp_T(Ta, Tb, s_, yaw_a=25, yaw_b=25):
        return make_T(R.from_euler("z", yaw_a + (yaw_b - yaw_a) * s_, degrees=True).as_matrix(),
                      Ta[:3, 3] + (Tb[:3, 3] - Ta[:3, 3]) * s_)

    # Frames at 2.5 cm a frame (walking pace), a check every 5th, as --table-every.
    eye_near = np.array([0.0, -0.45, 0.55])             # 15 cm off the front edge
    mem = TableMemory(cfg)
    k = 0
    for _ in range(2):
        step(mem, T_on, eye_far, True)
    for i in range(1, 21):                              # walk up, until it is out of view
        k += 1
        d_up, seen_up = step(mem, T_on, eye_far + (eye_near - eye_far) * i / 20, k % 5 == 0)
    check("walked up until the front edge is out of view: still known, now 15 cm off",
          d_up is not None and not seen_up and abs(d_up - 0.15) < 0.015,
          f"held {d_up * 100:.1f} cm" if d_up is not None else "lost")
    T_slid = make_T(T_on[:3, :3], T_on[:3, 3] + [0.0, 0.15, 0.0])   # slid 15 cm back
    for i in range(1, 7):                               # the camera still, the box slid
        k += 1
        step(mem, lerp_T(T_on, T_slid, i / 6), eye_near, k % 5 == 0)
    for i in range(1, 21):                              # then walk back
        k += 1
        d_back, _ = step(mem, T_slid, eye_near + (eye_far - eye_near) * i / 20, k % 5 == 0)
    check("the box slid 15 cm, then walked back 50 cm: the front edge is 65 cm off again, "
          "not 80 -- it did not go with the box", d_back is not None and abs(d_back - 0.65) < 0.015,
          f"{d_back * 100:.1f} cm" if d_back is not None else "lost")

    # The camera still, the box pushed about: the edges are the table's, they stay --
    # every frame, between checks too.
    mem2 = TableMemory(cfg)
    for _ in range(2):
        step(mem2, T_on, eye_far, True)
    T_turn = make_T(R.from_euler("z", 55, degrees=True).as_matrix(), T_slid[:3, 3])  # +30 deg
    ds, modes = [], []
    for i in range(1, 13):                              # slid 15 cm, then turned 30 deg
        Tb = lerp_T(T_on, T_slid, i / 6) if i <= 6 else lerp_T(T_slid, T_turn, (i - 6) / 6, 25, 55)
        ds.append(step(mem2, Tb, eye_far, i % 5 == 0)[0])
        modes.append(mem2.mode)
    err = max(abs(d_ - 0.65) if d_ is not None else 1.0 for d_ in ds)
    check("the camera still, the box slid 15 cm and turned 30 deg: the front edge stays put "
          "(65 cm off) in every frame, it does not go with the box", err < 0.01
          and modes.count("scene") >= 10, f"worst {err * 100:.1f} cm off; carried by "
          f"{modes.count('scene')}/12 the scene")
    mem3 = TableMemory(cfg)                             # the box still: carried by the box
    for i in range(12):
        step(mem3, T_on, eye_far + np.array([0.004 * np.sin(i), 0.0, 0.003 * np.cos(i)]),
             i % 5 == 0)
    check("the box still, the camera swaying 4 mm: carried by the box's pose", mem3.mode == "box",
          f"{mem3.mode}, the box misplaces the scene by {mem3.err_box} px")
    # A short line at 40 deg to the table (something else, as in 143634) with the table's
    # edges: left out, the edges kept. Only such lines, twice running: another table.
    Rz = R.from_rotvec(np.deg2rad(40) * tm["plane"][0]).as_matrix()
    L_odd = dict(fe[0], out=Rz @ fe[0]["out"], P1=fe[0]["P0"] + Rz @ (fe[0]["P1"] - fe[0]["P0"]))
    fr_t = SimpleNamespace(bgr=texture(eye_far, dep_t), depth_m=dep_t, K=K)
    sil_t = silhouette_mask(T_ct, K, DIMS / 2, W, H)
    mem4 = TableMemory(cfg)
    for _ in range(3):
        mem4.update(T_ct, dict(tm, lines=tm["lines"] + [L_odd]), fr_t, sil_t)
    kept = len(mem4.edges) == len(tm["lines"]) and min(E["hits"] for E in mem4.edges) == 3
    for _ in range(2):
        mem4.update(T_ct, dict(tm, lines=[L_odd]), fr_t, sil_t)
    check("a stray line neither parallel nor square to the table is left out, the edges kept; "
          "only such lines twice running: a new table", kept and len(mem4.edges) == 1
          and mem4.edges[0]["out"] @ L_odd["out"] > 0.999, f"{len(mem4.edges)} edge(s) at the end")
    # On the floor: no table. A polished floor's reflection reads 0.3-0.9 m
    # "below" it beside the box, as irregular as what it mirrors (the recordings:
    # spread 0.22-0.39 m next to its boundary); that is not a drop past an edge.
    eye_fl = np.array([0.0, -1.0, 1.3])                # the head camera over the floor
    TAB_save, TAB = TAB, (-50.0, 50.0, -50.0, 50.0)    # the "table" is the whole floor
    dep_f, T_cf = render_table(T_on, eye_fl)
    TAB = TAB_save
    vv, uu = np.mgrid[0:H, 0:W]
    refl = (uu < 300) & (vv > 300) & (dep_f > 0)
    dep_f = dep_f.copy()
    dep_f[refl] = dep_f[refl] + 0.3 + 0.6 * np.abs(np.sin(uu[refl] / 7.0) * np.cos(vv[refl] / 5.0))
    tm_f = table_edges(dep_f, K, T_cf, up_c, DIMS / 2, cfg)
    check("standing on a polished floor 1.3 m below the camera: the floor, so no table -- "
          "whatever its reflection looks like", tm_f["plane"] is not None
          and is_floor(tm_f["plane"], cfg) and not is_floor(tm["plane"], cfg),
          f"{len(tm_f['lines'])} edge(s) in the reflection, camera {tm_f['plane'][1]:.2f} m "
          f"above the floor, {tm['plane'][1]:.2f} m above the table")
    T_up = make_T(T_on[:3, :3], T_on[:3, 3] + [0.0, 0.0, 0.12])     # lifted 12 cm
    dep_u, T_cu = render_table(T_up, eye_far)
    tm_u = table_edges(dep_u, K, T_cu, up_c, DIMS / 2, cfg)
    check("lifted off the table: not standing on it, so no edges are published",
          tm_u["plane"] is None or not resting_on(T_cu, tm_u["plane"], DIMS, cfg),
          tm_u["reason"])

    # The YOLO path, with a stand-in for the model returning the true outline.
    sil0 = silhouette_mask(T_co, K, DIMS / 2, W, H).astype(np.uint8) * 255
    my, iy = detect_box_yolo(bgr, dep, K, DIMS, cfg, lambda im: (sil0, 0.9))
    check("YOLO path: the model's mask, the table under it, Z up from the top height",
          my is not None and iy["plane"] is not None and iy["plane"][0] @ up_c > 0.999
          and iy["axis"] == 2 and abs(iy["top"] - DIMS[2]) < 0.01,
          f"{iy['reason']}, top {iy['top'] * 100:.1f} cm")
    m6, i6 = detect_box_yolo(bgr_e, dep_e, K, DIMS, cfg, lambda im: (None, 0.0))
    check("YOLO path: no box from the model, no box", m6 is None, i6["reason"])

    # A nearly square box (28.5 x 26.4 x 9.5 cm, the flat box), standing on its long
    # edge: the pose with the long sides swapped is found out, and turned back.
    sq = np.array([0.285, 0.264, 0.095])
    T_sq = make_T(R.from_euler("zx", [25, 90], degrees=True).as_matrix(), [0.0, 0.1, sq[1] / 2])
    _, dep_sq, T_csq = render(T_sq, sq)
    sil_sq = silhouette_mask(T_csq, K, sq / 2, W, H).astype(np.uint8) * 255
    Rz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    T_sw = T_csq.copy()
    T_sw[:3, :3] = T_csq[:3, :3] @ Rz
    T_sw[:3, 3] += T_csq[:3, :3] @ np.array([0.0, (sq[0] - sq[1]) / 2, 0.0])   # resting on the table
    T_ok, r_ok, r_ok_t = turned_better(T_csq, K, dep_sq, sq, sil_sq)
    T_back, r_sw, r_sw_t = turned_better(T_sw, K, dep_sq, sq, sil_sq)
    err = None if T_back is None else np.degrees(fp.geodesic_angle(
        min((T_back[:3, :3].T @ T_csq[:3, :3] @ S for S in S3),
            key=lambda M: fp.geodesic_angle(M))))
    check("long sides swapped (28.5 / 26.4 cm box on its edge): found and turned back; the right "
          "pose kept", T_ok is None and T_back is not None and err < 1.0
          and np.linalg.norm(T_back[:3, 3] - T_csq[:3, 3]) < 0.005,
          f"depth {r_ok * 1000:.1f} vs turned {r_ok_t * 1000:.1f} mm; swapped {r_sw * 1000:.1f} -> "
          f"{r_sw_t * 1000:.1f} mm" + (f", back within {err:.1f} deg" if err is not None else ""))
    # A false alarm the model is surer of: a stretch of table far wider than the box.
    sheet = np.zeros_like(sil0)
    sheet[H // 2:, 40:W - 40] = 255
    sheet[sil0 > 0] = 0
    sp_box, sp_sheet = mask_spread(sil0, dep, K, cfg), mask_spread(sheet, dep, K, cfg)

    class TwoBoxes:                               # the model's output, most confident first
        def instances(self, im):
            return [(sheet, 0.95), (sil0, 0.90)]
    m7, i7 = detect_box_yolo(bgr, dep, K, DIMS, cfg, TwoBoxes())
    check("YOLO path: a surer false alarm spread wider than the box can be gives way to the "
          "box", m7 is not None and (m7 > 0).sum() == (sil0 > 0).sum() and abs(i7["conf"] - 0.9) < 1e-6
          and sp_box < np.linalg.norm(DIMS) < sp_sheet,
          f"spread {sp_box * 100:.0f} / {sp_sheet * 100:.0f} cm, the box's diagonal "
          f"{np.linalg.norm(DIMS) * 100:.0f}")

    # Replay reads the capture layout
    tmp = tempfile.mkdtemp()
    try:
        os.makedirs(os.path.join(tmp, "color")); os.makedirs(os.path.join(tmp, "depth"))
        json.dump(dict(width=W, height=H), open(os.path.join(tmp, "meta.json"), "w"))
        with open(os.path.join(tmp, "frames.csv"), "w") as f:
            f.write("frame_index,wall_time_iso,monotonic_s,color_file,depth_file\n")
            for i in range(2):
                cv2.imwrite(os.path.join(tmp, "color", f"{i:06d}.jpg"), bgr)
                cv2.imwrite(os.path.join(tmp, "depth", f"{i:06d}.png"),
                            np.round(dep * 1000).astype(np.uint16))
                f.write(f"{i},x,{10.0 + i / 30:.4f},color/{i:06d}.jpg,depth/{i:06d}.png\n")
        rp = Replay(tmp)
        f0 = rp.read()
        check("replay reads a capture: mm depth, the head-camera K when none is given",
              f0 is not None and abs(float(np.median(f0.depth_m[dep > 0] - dep[dep > 0]))) < 1e-3
              and np.allclose(rp.K, K) and rp.read() is not None and rp.read() is None)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\nSELFTEST " + ("PASSED" if ok else "FAILED"))
    return ok


# ==============================================================================
# Main
# ==============================================================================

def main():
    args = build_parser().parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)

    if args.replay:
        source = Replay(args.replay, args.K, args.start, args.stop, args.every)
        print(f"[replay] {source.path}: {len(source.order)} of {source.n} frames "
              f"({source.kind}); intrinsics from {source.K_src}: fx {source.K[0, 0]:.1f} "
              f"fy {source.K[1, 1]:.1f} cx {source.K[0, 2]:.1f} cy {source.K[1, 2]:.1f}")
        out = args.replay_out or os.path.join(
            ROOT, "data", "replays", f"{REPLAY_NAME}_{os.path.basename(source.path)}"
            + ("_detect" if args.detect_only else "") + ("_yolo" if args.yolo else ""))
    else:
        source = ZmqSource(args.zmq) if args.zmq else RealSenseSource()
        out = None
        print(f"[camera] {source.name}")

    estimator = grid = None
    if not args.detect_only:
        import trimesh
        from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor
        import nvdiffrast.torch as dr
        mesh = trimesh.load(args.mesh, force="mesh")
        _, syms4 = load_symmetries(args.symmetry)
        print("[FoundationPose] Loading models...")
        estimator = FoundationPose(
            model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
            symmetry_tfs=syms4, scorer=ScorePredictor(), refiner=PoseRefinePredictor(),
            debug=0, glctx=dr.RasterizeCudaContext())
        grid = estimator.rot_grid
        print(f"[FoundationPose] {len(grid)} hypotheses in its own grid (4 symmetries); "
              f"registering from box_hypotheses (<=12) when the top face is seen")
    yolo = None
    if args.yolo:
        yolo = BoxYolo(args.yolo, args.yolo_conf, args.yolo_imgsz)
        print(f"[YOLO] {args.yolo}: finds the box (confidence >= {args.yolo_conf})")

    t0 = time.time()
    try:
        stats = run(args, source, estimator, grid, out, yolo)
    finally:
        source.close()
    secs = time.time() - t0
    n = max(stats["frames"], 1)
    print(f"\n[done] {stats['frames']} frames in {secs:.0f} s ({stats['frames'] / max(secs, 1e-6):.1f}"
          f" fps); detected in {stats['detected']} of the frames searched; "
          + ("" if estimator is None else
             f"valid pose in {stats['valid']} ({stats['valid'] / n:.0%}); "
             f"{stats['registrations']} registration(s)"
             + (f", {np.median(stats['reg_seconds']):.2f} s median"
                if stats["reg_seconds"] else "")
             + f"; axes switched {stats['snaps']}x; last good pose kept {stats['held']}x; "
               f"detector cross-checks {stats['verified']}, track replaced {stats['switched']}x; "
               f"long sides swapped back {stats.get('turned', 0)}x"))
    if out:
        print(f"[done] {out}/display.mp4 and telemetry.jsonl")


if __name__ == "__main__":
    main()
