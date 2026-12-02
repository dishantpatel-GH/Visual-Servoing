#!/usr/bin/env python3
"""
The tibial base plate's pose from the G1's HEAD camera: watch for --seconds
(30), average the poses, save them to a file other scripts read.

The scene is static, so one pose is wanted, not a stream: every valid pose of
the run is collected, the ones that disagree with the rest are dropped, and
the remaining are averaged (the translations' mean, the rotations' chordal
mean). The plate is found and tracked exactly as fp_realsense_tibial_plate.py
does it, always with --yolo (its YOLO model, registration, rim checks,
tracking and re-anchoring, through the same PlateTrack the combined runner
uses); only the camera differs.

The camera: robot/head_cam_server.py on the Jetson publishes the head D435i
(colour aligned to depth, its own intrinsics in every message), read here
with perception/head_cam_client.HeadCamReceiver.

    # on the robot: ~/camenv/bin/python head_cam_server.py
    python fp_headcam_tibial_plate.py                              # 30 s, then save
    python fp_headcam_tibial_plate.py --seconds 10 --no-gui
    python fp_headcam_tibial_plate.py --capture ../../data/head_cam_real/fixture_848   # offline
    python fp_headcam_tibial_plate.py --plate-args "--yolo-conf 0.4"

--capture runs on a scripts/capture_head_cam.py capture instead of the live
stream (<prefix>.npz + <prefix>_colour/), each frame once.

The file (--out, default data/poses/tibial_plate_head.json), JSON:
    T_cam_obj        4x4, the plate in the head camera's colour optical frame
                     (x right, y down, z forward; metres). The plate's CAD
                     frame, as fp_realsense_tibial_plate.py publishes it:
                     origin the tray's top-face centre, +Z out of the tray,
                     +Y away from the notch
    T_cam_stem_tip   4x4, the stem's tip, as that runner's T_cam_stem_tip
    position_mm      T_cam_obj's translation, in mm, for reading by eye
    stats            frames seen, valid poses, inliers kept, and their spread:
                     translation std per axis (mm), rotation rms (deg)
    camera           serial, intrinsics K, image size, the stream address
    created, seconds, source
It is written only when at least --min-inliers poses agree, so a failed run
never replaces a good file. load_pose(path) reads it back with numpy arrays.
Also written: <out>.jpg, the last frame with the averaged pose drawn on it.

Head-camera defaults that differ from the plate runner's (--plate-args
overrides them): --z-max 2.0 (the table is ~1 m from the head, beyond the
wrist camera's 1.2 m) and --min-area 300 (the plate is ~1100 px there).
"""

import argparse
import datetime
import glob
import json
import os
import shlex
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp_realsense_tibial_plate as PL
from fp_realsense_direct import ROOT, draw_projected_axes, put
from fp_realsense_tibial_plate_fixture import PlateTrack

sys.path.insert(0, ROOT)
DEFAULT_OUT = os.path.join(ROOT, "data", "poses", "tibial_plate_head.json")
HEAD_DEFAULTS = ["--z-max", "2.0", "--min-area", "300"]


# ==============================================================================
# Frame sources
# ==============================================================================

class HeadCam:
    """The live head D435i stream (robot/head_cam_server.py)."""

    def __init__(self, addr, timeout_ms=2000):
        from perception.head_cam_client import HeadCamReceiver
        self.rx = HeadCamReceiver(addr, timeout_ms=timeout_ms, conflate=True)
        self.addr, self.info = addr, None

    def read(self):
        """(bgr, depth in metres, K, t) of the newest frame, or None on timeout."""
        f = self.rx.recv()
        if f is None:
            return None
        if self.info is None:
            self.info = dict(serial=f["serial"], model=f["model"], usb=f["usb"],
                             size=[int(f["colour"].shape[1]), int(f["colour"].shape[0])],
                             aligned=f["aligned"], addr=self.addr)
            if not f["aligned"]:
                raise SystemExit("the head camera stream is not aligned (server run with "
                                 "--no-align): FoundationPose needs depth on the colour pixels")
        return (f["colour"], f["depth"].astype(np.float32) * f["depth_scale"], f["K"],
                f["t_host"])

    def close(self):
        self.rx.close()


class Capture:
    """A scripts/capture_head_cam.py capture: <prefix>.npz + <prefix>_colour/NNN.jpg."""

    def __init__(self, prefix):
        prefix = prefix[:-4] if prefix.endswith(".npz") else prefix
        d = np.load(prefix + ".npz", allow_pickle=True)
        self.depth, self.K, self.t = d["depth"], np.asarray(d["K"], float), d["t_host"]
        meta = json.loads(str(d["meta"]))
        self.scale = float(meta["depth_scale"])
        self.files = sorted(f for f in glob.glob(prefix + "_colour/[0-9][0-9][0-9].jpg"))
        if len(self.files) != len(self.depth):
            raise SystemExit(f"{prefix}: {len(self.depth)} depth frames but "
                             f"{len(self.files)} colour images")
        self.info = dict(serial=meta.get("serial"), model=meta.get("model"), usb=meta.get("usb"),
                         size=[int(self.depth.shape[2]), int(self.depth.shape[1])],
                         aligned=meta.get("aligned"), addr=f"capture {os.path.relpath(prefix, ROOT)}")
        self.i = -1

    def read(self):
        self.i += 1
        if self.i >= len(self.files):
            raise StopIteration
        return (cv2.imread(self.files[self.i]), self.depth[self.i].astype(np.float32) * self.scale,
                self.K, float(self.t[self.i]))

    def close(self):
        pass


# ==============================================================================
# Averaging
# ==============================================================================

def rot_angle_deg(R_ref, R):
    """Angles (deg) between R_ref (3,3) and each of R (N,3,3)."""
    c = (np.einsum("ij,nij->n", R_ref, R) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def average_pose(Ts, inlier_mm, inlier_deg):
    """
    One pose from many of a static object. The reference is the pose most of
    the others are close to (the medoid, distances scaled by the inlier
    bounds); poses farther than inlier_mm or inlier_deg from it are dropped --
    a registration that came back turned, the frames right after one -- and the
    rest averaged: the translations' mean, the rotations' chordal mean (the sum
    of the matrices projected back onto a rotation by SVD). Returns (T, info).
    """
    Ts = np.asarray(Ts, float)
    t, R = Ts[:, :3, 3], Ts[:, :3, :3]
    idx = np.linspace(0, len(Ts) - 1, min(len(Ts), 300)).astype(int)
    cost = [np.median(np.linalg.norm(t[idx] - t[i], axis=1) * 1000 / inlier_mm
                      + rot_angle_deg(R[i], R[idx]) / inlier_deg) for i in idx]
    ref = idx[int(np.argmin(cost))]
    d_mm = np.linalg.norm(t - t[ref], axis=1) * 1000
    d_deg = rot_angle_deg(R[ref], R)
    inl = (d_mm < inlier_mm) & (d_deg < inlier_deg)
    U, _, Vt = np.linalg.svd(R[inl].sum(0))
    R_mean = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R_mean, t[inl].mean(0)
    info = dict(valid_poses=int(len(Ts)), inliers=int(inl.sum()),
                translation_std_mm=[round(float(v), 3) for v in t[inl].std(0) * 1000],
                rotation_rms_deg=round(float(np.sqrt(np.mean(rot_angle_deg(R_mean, R[inl]) ** 2))), 3),
                dropped_max_mm=round(float(d_mm[~inl].max()), 1) if (~inl).any() else None,
                dropped_max_deg=round(float(d_deg[~inl].max()), 1) if (~inl).any() else None)
    return T, info


def load_pose(path=DEFAULT_OUT):
    """The saved file, with T_cam_obj and T_cam_stem_tip as 4x4 numpy arrays."""
    with open(path) as f:
        d = json.load(f)
    for k in ("T_cam_obj", "T_cam_stem_tip"):
        d[k] = np.asarray(d[k], float)
    d["camera"]["K"] = np.asarray(d["camera"]["K"], float)
    return d


# ==============================================================================
# Main
# ==============================================================================

def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--addr', default="tcp://192.168.123.164:5556",
                   help="robot/head_cam_server.py's stream")
    p.add_argument('--capture', metavar="PREFIX",
                   help="a scripts/capture_head_cam.py capture instead of the live stream")
    p.add_argument('--seconds', type=float, default=10.0, help="how long to collect poses")
    p.add_argument('--out', default=DEFAULT_OUT, help="the pose file written at the end")
    p.add_argument('--min-inliers', type=int, default=10,
                   help="fewer agreeing poses than this and nothing is written")
    p.add_argument('--inlier-mm', type=float, default=5.0,
                   help="a pose farther than this from the consensus is left out of the mean")
    p.add_argument('--inlier-deg', type=float, default=3.0, help="...or turned more than this")
    p.add_argument('--plate-args', default="",
                   help="options for fp_realsense_tibial_plate.py's parser, as one string "
                        "(--yolo is always on)")
    p.add_argument('--no-gui', action='store_true')
    return p


def main():
    args = build_parser().parse_args()
    cfg = PL.build_parser().parse_args(HEAD_DEFAULTS + ["--yolo"] + shlex.split(args.plate_args))

    import trimesh
    from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor
    import nvdiffrast.torch as dr
    mesh = trimesh.load(cfg.mesh, force="mesh")
    geom = PL.PlateGeometry(mesh, cfg.hull_planes)
    yolo = PL.PlateYolo(cfg.yolo, cfg.yolo_conf, cfg.yolo_imgsz)
    print(f"[plate] {geom.describe()}")
    print(f"[YOLO]  {cfg.yolo} (confidence >= {cfg.yolo_conf})")
    print("[FoundationPose] Loading models...")
    est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                         symmetry_tfs=None, scorer=ScorePredictor(), refiner=PoseRefinePredictor(),
                         debug=0, glctx=dr.RasterizeCudaContext())
    if not cfg.all_hypotheses:
        PL.prune_hypotheses(est, cfg.facing_max)
    plate = PlateTrack(cfg, geom, yolo, est)

    src = Capture(args.capture) if args.capture else HeadCam(args.addr)
    print(f"[camera] {src.info['addr'] if args.capture else args.addr}")

    poses, frames, t0, last, K = [], 0, None, None, None
    try:
        while True:
            try:
                fr = src.read()
            except StopIteration:
                break
            if fr is None:
                print("[camera] no frame for 2 s -- is head_cam_server.py running on the robot?")
                continue
            bgr, depth_m, K, _ = fr
            if t0 is None:
                t0 = time.time()
                print(f"[camera] {src.info['model']} {src.info['serial']}, {src.info['size'][0]}x"
                      f"{src.info['size'][1]}; collecting for {args.seconds:.0f} s")
            if not args.capture and time.time() - t0 > args.seconds:
                break
            frames += 1
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            depth_fp = np.where((depth_m > cfg.z_min) & (depth_m < cfg.z_max), depth_m, 0.0)
            plate.step(bgr, rgb, depth_m, depth_fp, K)
            if plate.valid:
                poses.append(plate.T.copy())
            last = bgr
            if not args.no_gui:
                disp = bgr.copy()
                if plate.state == "TRACK" and plate.T is not None:
                    c = (0, 255, 0) if plate.valid else (0, 165, 255)
                    PL.draw_rim(disp, K, plate.T, geom, c)
                    draw_projected_axes(disp, K, plate.T, 0.03)
                    PL.draw_stem(disp, K, plate.T @ geom.T_stem, geom)
                    put(disp, f"TRACK plate  {np.linalg.norm(plate.T[:3, 3]) * 100:.1f} cm"
                              + ("" if plate.valid else f"   INVALID: {plate.q['reason']}"), 0, c)
                else:
                    if plate.mask is not None:
                        disp[plate.mask > 0] = (0.45 * disp[plate.mask > 0]
                                                + 0.55 * np.array([0, 255, 0])).astype(np.uint8)
                    put(disp, f"SEARCH plate (YOLO): {plate.det['reason']}", 0, (0, 165, 255))
                left = "" if args.capture else f"{max(args.seconds - (time.time() - t0), 0):4.1f} s left   "
                put(disp, f"{left}{len(poses)} poses from {frames} frames", 1)
                cv2.imshow("Tibial plate from the head camera", disp)
                if (cv2.waitKey(1) & 0xFF) in (27, ord('q')):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
        cv2.destroyAllWindows()

    print(f"\n[pose] {len(poses)} valid poses from {frames} frames")
    if len(poses) < args.min_inliers:
        sys.exit(f"[pose] too few valid poses (< {args.min_inliers}); {args.out} not written")
    T, st = average_pose(poses, args.inlier_mm, args.inlier_deg)
    if st["inliers"] < args.min_inliers:
        sys.exit(f"[pose] only {st['inliers']} of {st['valid_poses']} poses agree within "
                 f"{args.inlier_mm} mm / {args.inlier_deg} deg (< {args.min_inliers}); "
                 f"{args.out} not written")
    T_stem = T @ geom.T_stem
    out = dict(
        object="tibial_plate",
        T_cam_obj=T.tolist(), T_cam_stem_tip=T_stem.tolist(),
        position_mm=[round(float(v), 2) for v in T[:3, 3] * 1000],
        stem_tip_mm=[round(float(v), 2) for v in T_stem[:3, 3] * 1000],
        frame="head camera colour optical frame (x right, y down, z forward), metres; the plate's "
              "CAD frame (origin the tray top-face centre, +Z out of the tray, +Y away from the notch)",
        stats=dict(st, frames=frames),
        camera=dict(src.info, K=np.asarray(K).tolist()),
        created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        seconds=args.seconds if not args.capture else None,
        source="third_party/FoundationPose/fp_headcam_tibial_plate.py",
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    if last is not None:
        img = last.copy()
        PL.draw_rim(img, K, T, geom, (0, 255, 0))
        draw_projected_axes(img, K, T, 0.03)
        PL.draw_stem(img, K, T_stem, geom)
        put(img, f"average of {st['inliers']} poses: ({out['position_mm'][0]:+.1f}, "
                 f"{out['position_mm'][1]:+.1f}, {out['position_mm'][2]:.1f}) mm", 0, (0, 255, 0))
        cv2.imwrite(os.path.splitext(args.out)[0] + ".jpg", img)
    print(f"[pose] {st['inliers']} of {st['valid_poses']} poses agree; spread "
          f"{st['translation_std_mm']} mm (std), {st['rotation_rms_deg']} deg (rms)")
    print(f"[pose] plate at {out['position_mm']} mm, stem tip at {out['stem_tip_mm']} mm "
          f"(head camera frame)")
    print(f"[pose] written: {args.out}")


if __name__ == "__main__":
    main()
