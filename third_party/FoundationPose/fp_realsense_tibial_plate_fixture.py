#!/usr/bin/env python3
"""
fp_realsense_tibial_plate.py and fp_realsense_tibial_fixture.py run together:
one camera, both trackers on every frame, one message, one window. Nothing is
added to either: each object goes through its own runner's code, with that
runner's tuned defaults --
    the plate     fp_realsense_tibial_plate.py, always with --yolo; publishes
                  the plate's pose and its stem tip's (T_cam_stem_tip)
    the fixture   fp_realsense_tibial_fixture.py; publishes the hole's pose
The two FoundationPose estimators share one scorer and one refiner network.

Speed: the two trackers step one after the other (in two threads they
corrupted each other's poses inside FoundationPose, measured), so what a frame
costs is mostly the two tracking passes on the GPU: the plate's ~25 ms, the
fixture's ~16 (it refines once a frame here, not twice -- see FIXTURE_FAST).
While the fixture is out of sight the plate keeps its rate: the fixture is then
looked for every --fixture-search-every frames.

    python fp_realsense_tibial_plate_fixture.py                      # live, the wrist D405 over USB
    python fp_realsense_tibial_plate_fixture.py --serial 260322270850
    python fp_realsense_tibial_plate_fixture.py --record-raw         # also keep colour + depth
    python fp_realsense_tibial_plate_fixture.py --selftest           # both runners' self-tests

Either runner's own options go through as one string:
    --plate-args "--yolo-conf 0.4"   --fixture-args "--pocket-every 5"

Keys: 'r' record, 'n' re-register both, 'q' quit.

The message (ZMQ PUB on --port, 5555): the plate runner's message, field for
field (valid, T_cam_obj = the plate, T_cam_stem_tip, ...), so
teleop/tibial_base_plate_VS.py reads it unchanged; and under "fixture" the
fixture runner's message (its own valid, T_cam_obj = the hole,
T_cam_plate_seated, pocket, ...). Both from the same frame.
"""

import argparse
import os
import shlex
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp_realsense_tibial_plate as PL
import fp_realsense_tibial_fixture as FX
from fp_realsense_direct import ROOT, Recorder, draw_projected_axes, put
from fp_realsense_liner_fixture import apply_pose


class PlateTrack:
    """The body of fp_realsense_tibial_plate.main's loop (YOLO search), one frame per step()."""

    def __init__(self, cfg, geom, yolo, estimator):
        self.cfg, self.geom, self.yolo, self.est = cfg, geom, yolo, estimator
        self.grid = estimator.rot_grid
        self.metal = lambda patch: PL.metal_mask(patch, cfg.metal_v_min, cfg.metal_s_max)
        self.reset()

    def reset(self):
        self.state, self.T, self.T_anchor = "SEARCH", None, None
        self.good = self.bad = self.n_reanchor = 0
        self.q = dict(reason="", ok=False)
        self.det = dict(reason="waiting for frames", area=0, level=-1, z=0.0, depth_px=0,
                        area_ratio=0.0, solidity=0.0, aspect=0.0, notch=0.0)
        self.outline = (float("nan"), float("nan"), 0.0)
        self.rejects, self.last_reject, self.fast_next, self.mask = [], ("", 0.0), True, None
        self.est.pose_last = None

    def step(self, bgr, rgb, depth_m, depth_fp, K):
        cfg, geom = self.cfg, self.geom
        self.mask = None
        if self.state == "SEARCH":
            now = time.time()
            self.rejects = [r for r in self.rejects if now - r[3] < cfg.reject_memory]
            self.mask, self.det = PL.detect_plate_yolo(bgr, depth_m, K, geom, cfg, self.yolo,
                                                       [r[:3] for r in self.rejects])
            self.good = self.good + 1 if self.mask is not None else 0
            if self.mask is not None and self.good >= cfg.confirm:
                print(f"\n[plate] Registering (blob {self.det['area']} px at "
                      f"{self.det['z'] * 100:.0f} cm, YOLO {self.det.get('conf', 0.0):.2f})...")
                r = PL.register_plate(self.est, self.grid, rgb, depth_m, depth_fp, K, self.mask,
                                      geom, cfg, self.metal, fast=self.fast_next)
                self.q, v = r["q"], r["verify"]
                self.fast_next = r["ok"] or not r["fast"]
                how = (f"{r['n_hyp']} hypotheses" + (" (notch-aligned)" if r["fast"] else "")
                       + f", {r['seconds']:.2f} s")
                if v is not None:
                    self.outline = (v["rim"], v["notch"], 1.0)
                if r["ok"]:
                    self.T = self.T_anchor = r["T"]
                    self.state, self.good, self.bad = "TRACK", 0, 0
                    print(f"[plate] Registered from {how}. support {self.q['support']:.0%}, metal "
                          f"{self.q['green']:.0%}"
                          + (f", rim {v['rim']:.0%} and notch {v['notch']:.0%} on image edges"
                             + (" (it came back turned 180 deg; turned it)" if v["turned"] else "")
                             if v else ", not verified")
                          + f", dist {np.linalg.norm(self.T[:3, 3]) * 100:.1f} cm")
                else:
                    self.good = 0
                    ys, xs = np.nonzero(self.mask)
                    self.rejects.append((float(xs.mean()), float(ys.mean()),
                                         0.6 * float(max(np.ptp(xs), np.ptp(ys), 20)), time.time()))
                    self.last_reject = (r["reason"], time.time())
                    print(f"[plate] Registration rejected ({how}): {r['reason']}"
                          + ("; the whole grid next time" if not self.fast_next else ""))
        else:
            T, self.q, self.outline, wrong = PL.track_plate(self.est, rgb, depth_m, depth_fp, K,
                                                            geom, cfg, self.metal)
            if self.q["ok"]:
                self.T = self.T_anchor = T
                self.bad = 0
            else:
                self.bad += 1
                if wrong and self.T_anchor is not None and not cfg.no_reanchor:
                    apply_pose(self.est, self.T_anchor)
                    self.n_reanchor += 1
                if self.bad >= cfg.lost_after:
                    print(f"\n[plate] Lost after {self.bad} bad frames ({self.q['reason']}); "
                          f"re-registering.")
                    self.reset()

    @property
    def valid(self):
        return bool(self.state == "TRACK" and self.q["ok"] and self.T is not None)

    def payload(self):
        """The plate runner's message, without its timestamps."""
        p = {"valid": self.valid, "state": self.state, "target": "tibial_plate",
             "reason": self.q["reason"] if self.state == "TRACK" else self.det["reason"],
             "snapped": False,
             "outline": {k: (round(float(v), 4) if np.isfinite(v) else None)
                         for k, v in zip(("rim", "notch", "visible"), self.outline)},
             "quality": {k: round(float(self.q.get(k, 0.0)), 4) for k in
                         ("support", "contradict", "occluded", "green", "in_frame", "evidence",
                          "depth_frac", "relief")}}
        if self.valid:
            p["T_cam_obj"] = self.T.tolist()
            p["T_cam_stem_tip"] = (self.T @ self.geom.T_stem).tolist()
        return p


class FixtureTrack:
    """The body of fp_realsense_tibial_fixture.main's loop, one frame per step()."""

    def __init__(self, cfg, geom, estimator):
        self.cfg, self.geom, self.est = cfg, geom, estimator
        self.grid = estimator.rot_grid
        self.black = lambda patch: FX.black_mask(patch, cfg.black_dom)
        self.n_turned = 0
        self.reset()

    def reset(self):
        self.state, self.T, self.T_anchor = "SEARCH", None, None
        self.good = self.bad = self.n_tracked = self.votes = self.n_reanchor = 0
        self.q = dict(reason="", ok=False)
        self.det = dict(reason="waiting for frames", area=0, level=-1, z=0.0, area_ratio=0.0,
                        solidity=0.0, fill=0.0, contrast=0.0)
        self.pocket = (None, float("nan"), float("nan"), 0, float("nan"))
        self.rejects, self.last_reject, self.fast_next, self.mask = [], ("", 0.0), True, None
        self.est.pose_last = None

    def step(self, rgb, depth_m, depth_fp, K):
        cfg, geom = self.cfg, self.geom
        self.mask = None
        if self.state == "SEARCH":
            now = time.time()
            self.rejects = [r for r in self.rejects if now - r[3] < cfg.reject_memory]
            self.mask, self.det = FX.detect_fixture(rgb, depth_m, K, geom, cfg,
                                                    [r[:3] for r in self.rejects])
            self.good = self.good + 1 if self.mask is not None else 0
            if self.mask is not None and self.good >= cfg.confirm:
                print(f"\n[fixture] Registering (region {self.det['area']} px at "
                      f"{self.det['z'] * 100:.0f} cm, {self.det['area_ratio']:.2f}x size)...")
                r = FX.register_fixture(self.est, self.grid, rgb, depth_m, depth_fp, K, self.mask,
                                        geom, cfg, self.black, fast=self.fast_next)
                self.q, self.pocket = r["q"], r["pocket"]
                self.fast_next = r["ok"] or not r["fast"]
                how = (f"{r['n_hyp']} hypotheses" + (" (lying flat)" if r["fast"] else "")
                       + f", {r['seconds']:.2f} s")
                pk = FX.pocket_text(self.pocket, cfg, "as returned") + (
                    " -> TURNED 180 deg" if r["turned"] else "")
                if r["ok"]:
                    self.T = self.T_anchor = r["T"]
                    self.state, self.good, self.bad, self.votes = "TRACK", 0, 0, 0
                    print(f"[fixture] Registered from {how}. support {self.q['support']:.0%}, "
                          f"black {self.q['green']:.0%}, outline IoU {self.q['blob_iou']:.2f}, "
                          f"tilt {self.q['tilt']:.0f} deg; {pk}; dist "
                          f"{np.linalg.norm(self.T[:3, 3]) * 100:.1f} cm")
                else:
                    self.good = 0
                    ys, xs = np.nonzero(self.mask)
                    self.rejects.append((float(xs.mean()), float(ys.mean()),
                                         0.6 * float(max(np.ptp(xs), np.ptp(ys), 20)), time.time()))
                    self.last_reject = (r["reason"], time.time())
                    print(f"[fixture] Registration rejected ({how}): {r['reason']}; {pk}"
                          + (f"; mat: {r['up_info']['reason']}" if not r["fast"] else "")
                          + ("; the facing grid next time" if not self.fast_next else ""))
        else:
            T, self.q, wrong = FX.track_fixture(self.est, rgb, depth_m, depth_fp, K, geom, cfg,
                                                self.black)
            self.n_tracked += 1
            if self.q["ok"] and not cfg.no_pocket and self.n_tracked % max(cfg.pocket_every, 1) == 0:
                self.pocket = FX.pocket_verdict(T, K, depth_m, geom, cfg)
                self.votes = self.votes + 1 if self.pocket[0] is True else 0
                if self.votes >= cfg.pocket_votes:
                    T = T @ FX.TURN
                    apply_pose(self.est, T)
                    self.votes, self.n_turned = 0, self.n_turned + 1
                    print(f"\n[fixture] Turned 180 deg: the pocket fits {self.pocket[2]:.1f} mm "
                          f"turned vs {self.pocket[1]:.1f} mm as tracked ({cfg.pocket_votes} checks).")
            if self.q["ok"]:
                self.T = self.T_anchor = T
                self.bad = 0
            else:
                self.bad += 1
                if wrong and self.T_anchor is not None and not cfg.no_reanchor:
                    apply_pose(self.est, self.T_anchor)
                    self.n_reanchor += 1
                if self.bad >= cfg.lost_after:
                    print(f"\n[fixture] Lost after {self.bad} bad frames ({self.q['reason']}); "
                          f"re-registering.")
                    n = self.n_turned
                    self.reset()
                    self.n_turned = n

    @property
    def valid(self):
        return bool(self.state == "TRACK" and self.q["ok"] and self.T is not None)

    def payload(self):
        """The fixture runner's message, without its timestamps."""
        fin = lambda v: round(float(v), 2) if v is not None and np.isfinite(v) else None
        pk = self.pocket
        p = {"valid": self.valid, "state": self.state, "target": FX.TARGET, "frame": "hole",
             "reason": self.q["reason"] if self.state == "TRACK" else self.det["reason"],
             "snapped": False,
             "pocket": {"as_is_mm": fin(pk[1]), "turned_mm": fin(pk[2]), "px": int(pk[3]),
                        "covered": fin(pk[4]),
                        "held": bool(pk[0] is None and FX.pocket_covered(pk, self.cfg)),
                        "turned_back": self.n_turned},
             "quality": {k: round(float(self.q.get(k, 0.0)), 4) for k in
                         ("support", "contradict", "occluded", "green", "in_frame", "evidence",
                          "depth_frac")}}
        if self.valid:
            p["T_cam_obj"] = (self.T @ self.geom.T_hole).tolist()
            p["T_cam_plate_seated"] = self.T.tolist()
        return p


def draw(disp, K, plate, fixture, fps):
    """Each runner's overlay and HUD lines, one above the other."""
    pc = (0, 255, 0) if plate.valid else (0, 165, 255)
    fc = (0, 255, 0) if fixture.valid else (0, 165, 255)
    if fixture.state == "TRACK" and fixture.T is not None:
        FX.draw_fixture(disp, K, fixture.T, fixture.geom, fc)
        FX.draw_hole(disp, K, fixture.T @ fixture.geom.T_hole, fixture.geom)
        h = (fixture.T @ fixture.geom.T_hole)[:3, 3] * 1000
        put(disp, f"TRACK fixture   hole at ({h[0]:+.0f}, {h[1]:+.0f}, {h[2]:.0f}) mm   black "
                  f"{fixture.q['green']:.0%}  occl {fixture.q['occluded']:.0%}"
                  + ("" if fixture.valid else f"   INVALID: {fixture.q['reason']}"), 2, fc)
        put(disp, FX.pocket_text(fixture.pocket, fixture.cfg) + f"   turned x{fixture.n_turned}", 3)
    else:
        if fixture.mask is not None:
            disp[fixture.mask > 0] = (0.45 * disp[fixture.mask > 0]
                                      + 0.55 * np.array([255, 0, 255])).astype(np.uint8)
        put(disp, f"SEARCH fixture: {fixture.det['reason']}  confirm {fixture.good}/"
                  f"{fixture.cfg.confirm}", 2, (0, 165, 255))
    if plate.state == "TRACK" and plate.T is not None:
        T_stem = plate.T @ plate.geom.T_stem
        PL.draw_rim(disp, K, plate.T, plate.geom, pc)
        draw_projected_axes(disp, K, plate.T, 0.03)
        PL.draw_stem(disp, K, T_stem, plate.geom)
        s = T_stem[:3, 3] * 1000
        put(disp, f"TRACK plate  {fps:4.1f} fps   dist {np.linalg.norm(plate.T[:3, 3]) * 100:5.1f} cm"
                  f"   stem tip at ({s[0]:+.0f}, {s[1]:+.0f}, {s[2]:.0f}) mm", 0, pc)
        put(disp, f"support {plate.q['support']:4.0%}  metal {plate.q['green']:4.0%}  rim "
                  + (f"{plate.outline[0]:.0%}" if np.isfinite(plate.outline[0]) else "n/a")
                  + ("" if plate.valid else f"   INVALID: {plate.q['reason']}"), 1)
    else:
        if plate.mask is not None:
            disp[plate.mask > 0] = (0.45 * disp[plate.mask > 0]
                                    + 0.55 * np.array([0, 255, 0])).astype(np.uint8)
        put(disp, f"SEARCH plate  {fps:4.1f} fps   YOLO: {plate.det['reason']}  confirm "
                  f"{plate.good}/{plate.cfg.confirm}", 0, (0, 165, 255))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--port', type=int, default=5555, help="ZMQ PUB port (the plate runner's)")
    p.add_argument('--serial', default=None, help="RealSense serial number (default: the first found)")
    p.add_argument('--no-gui', action='store_true')
    p.add_argument('--plate-args', default="",
                   help="options for fp_realsense_tibial_plate.py, as one string (--yolo is "
                        "always on; --yolo PATH for other weights)")
    p.add_argument('--fixture-args', default="",
                   help="options for fp_realsense_tibial_fixture.py, as one string")
    p.add_argument('--fixture-search-every', type=int, default=3,
                   help="while the plate is tracked and the fixture is not, look for the fixture "
                        "every Nth frame only: a search that finds nothing walks its whole ladder "
                        "(45-55 ms), which would halve the plate's rate")
    p.add_argument('--record-dir', default=os.path.join(ROOT, "data", "recordings"))
    p.add_argument('--record-fps', type=float, default=30.0)
    p.add_argument('--record-raw', action='store_true', help="also store colour + 16-bit depth")
    p.add_argument('--record-from-start', action='store_true')
    p.add_argument('--selftest', action='store_true', help="run both runners' self-tests")
    return p


# The fixture refines once a frame, not twice (its runner's --fp_iters 2); the
# plate keeps its 2. Measured on d405_20261103_154201 (replayed, every frame):
#   fixture alone   1 iteration: 16 ms a tracking step instead of 24, valid as
#                   often (37% vs 34% there), the same 4 registrations, the hole
#                   moving no more between frames; on synthetic frames with the
#                   true pose known, as accurate (0.6-0.9 mm either way)
#   plate alone     1 iteration: valid in 80% of frames instead of 88%, lost 5
#                   times instead of 2 -- so not for the plate
# Given first, so --fixture-args "--fp_iters 2" overrides it.
FIXTURE_FAST = ["--fp_iters", "1"]


def runner_configs(args):
    """Each runner's own configuration, with its own defaults; the plate always with --yolo."""
    cfg_p = PL.build_parser().parse_args(["--yolo"] + shlex.split(args.plate_args))
    cfg_f = FX.build_parser().parse_args(FIXTURE_FAST + shlex.split(args.fixture_args))
    return cfg_p, cfg_f


def main():
    args = build_parser().parse_args()
    if args.selftest:
        print("fp_realsense_tibial_plate.py:")
        a = PL.selftest()
        print("\nfp_realsense_tibial_fixture.py:")
        b = FX.selftest()
        sys.exit(0 if a and b else 1)

    import trimesh
    import pyrealsense2 as rs
    import zmq
    from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor
    import nvdiffrast.torch as dr

    cfg_p, cfg_f = runner_configs(args)
    pmesh = trimesh.load(cfg_p.mesh, force="mesh")
    fmesh = trimesh.load(cfg_f.mesh, force="mesh")
    pgeom = PL.PlateGeometry(pmesh, cfg_p.hull_planes)
    fgeom = FX.FixtureGeometry(fmesh, cfg_f.pocket)
    print(f"[plate]   {pgeom.describe()}")
    print(f"[fixture] {fgeom.describe()}")
    yolo = PL.PlateYolo(cfg_p.yolo, cfg_p.yolo_conf, cfg_p.yolo_imgsz)
    print(f"[YOLO]    {cfg_p.yolo}: finds the plate (confidence >= {cfg_p.yolo_conf})")

    print("[Camera] Connecting to RealSense...")
    pipeline, config = rs.pipeline(), rs.config()
    if args.serial:
        config.enable_device(args.serial)
    config.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)
    dev = profile.get_device()
    depth_scale = dev.first_depth_sensor().get_depth_scale()
    print(f"[Camera] {dev.get_info(rs.camera_info.name)} {dev.get_info(rs.camera_info.serial_number)} "
          f"connected. Depth scale {depth_scale:.6f}")

    print("[FoundationPose] Loading models (one scorer and refiner for both)...")
    scorer, refiner = ScorePredictor(), PoseRefinePredictor()
    est = []
    for mesh, cfg in ((pmesh, cfg_p), (fmesh, cfg_f)):
        e = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                           symmetry_tfs=None, scorer=scorer, refiner=refiner, debug=0,
                           glctx=dr.RasterizeCudaContext())
        if not cfg.all_hypotheses:
            PL.prune_hypotheses(e, cfg.facing_max)
        est.append(e)
    plate = PlateTrack(cfg_p, pgeom, yolo, est[0])
    fixture = FixtureTrack(cfg_f, fgeom, est[1])

    print(f"[ZMQ] Binding publisher to tcp://0.0.0.0:{args.port}")
    socket = zmq.Context().socket(zmq.PUB)
    socket.bind(f"tcp://0.0.0.0:{args.port}")

    rec, seq = None, 0
    print("\n[Tracker] Running...  'r' start recording   'n' re-register both   'q' quit")
    try:
        while True:
            t_start = time.perf_counter()
            frames = pipeline.wait_for_frames()
            t_recv = time.time()
            aligned = align.process(frames)
            c, d = aligned.get_color_frame(), aligned.get_depth_frame()
            if not c or not d:
                continue
            t_capture = t_recv
            try:
                if c.get_frame_timestamp_domain() in (rs.timestamp_domain.global_time,
                                                      rs.timestamp_domain.system_time):
                    t_capture = c.get_timestamp() / 1000.0
            except Exception:
                pass
            intr = c.profile.as_video_stream_profile().get_intrinsics()
            K = np.array([[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]])
            bgr = np.asanyarray(c.get_data())
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            depth_u16 = np.asanyarray(d.get_data())
            depth_m = depth_u16.astype(np.float32) * depth_scale

            plate.step(bgr, rgb, depth_m,
                       np.where((depth_m > cfg_p.z_min) & (depth_m < cfg_p.z_max), depth_m, 0.0), K)
            if (fixture.state == "TRACK" or plate.state != "TRACK"
                    or seq % max(args.fixture_search_every, 1) == 0):
                fixture.step(rgb, depth_m,
                             np.where((depth_m > cfg_f.z_min) & (depth_m < cfg_f.z_max), depth_m, 0.0), K)

            payload = plate.payload()
            payload.update(t_capture=t_capture, t_send=time.time(), seq=seq)
            payload["fixture"] = fixture.payload()
            socket.send_json(payload)
            seq += 1
            fps = 1.0 / max(time.perf_counter() - t_start, 1e-6)

            if rec is None and args.record_from_start:
                rec = Recorder(args.record_dir, args.record_fps, (bgr.shape[1], bgr.shape[0]),
                               args.record_raw, K, depth_scale)
                print(f"\n[Recorder] Recording to {rec.dir}   Ctrl+C to stop.")
            disp = None
            if not args.no_gui or rec is not None:
                disp = bgr.copy()
                draw(disp, K, plate, fixture, fps)
                if rec is not None:
                    cv2.circle(disp, (disp.shape[1] - 232, 20), 8, (0, 0, 255), -1)
                    for col, th in (((0, 0, 0), 3), ((0, 0, 255), 1)):
                        cv2.putText(disp, f"REC {rec.seconds:5.1f}s  {rec.frames:5d}f",
                                    (disp.shape[1] - 214, 27), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, col, th, cv2.LINE_AA)
                    rec.add(disp, payload, bgr, depth_u16)
            if not args.no_gui:
                cv2.imshow("Tibial Plate + Fixture Tracker", disp)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    break
                elif key == ord('r'):
                    if rec is None:
                        rec = Recorder(args.record_dir, args.record_fps,
                                       (bgr.shape[1], bgr.shape[0]), args.record_raw, K, depth_scale)
                        print(f"\n[Recorder] Recording to {rec.dir}"
                              + ("  (raw colour + depth)" if args.record_raw else "")
                              + "   Ctrl+C to stop.")
                    else:
                        print(f"\n[Recorder] Already recording ({rec.frames} frames).")
                elif key == ord('n'):
                    plate.reset()
                    fixture.reset()
                    print("\n[Tracker] Both reset by operator.")
    except KeyboardInterrupt:
        pass
    finally:
        if rec is not None:
            d_, frames_, secs_ = rec.close()
            print(f"\n[Recorder] Saved {frames_} frames ({secs_:.1f} s) to {d_}")
            for f in sorted(os.listdir(d_)):
                print(f"    {f:18s} {os.path.getsize(os.path.join(d_, f)) / 2 ** 20:8.1f} MB")
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
